/-!
# MODULE: native_qsa_score_mma
SOURCES: src/kernels/cuda/native_qsa_score.cu
Tensor-core style block scoring for QSA: 32 pooled rows per block, 2 warps split K=128,
partials combined through shared memory, Relu/sum/bias/tail bonus, broadcast to cells.
-/
set_option linter.unusedVariables false

namespace Ref.NativeQsaScore

/-- Indexer dims. -/ def D : Nat := 128
/-- Indexer heads. -/ def HEADS : Nat := 4
/-- Cells per pooled row. -/ def R : Nat := 4
/-- Pooled rows per block. -/ def ROWS : Nat := 32
/-- Warps per block. -/ def WARPS : Nat := 2
/-- Padded tile stride. -/ def STRIDE : Nat := 36
/-- Combine-buffer stride. -/ def COMBINE : Nat := 68

-- § launch contract

/-- The host's acceptance test. -/
def accepts (idxDim idxNHead idxBlock topK maxCells maxBlocks : Nat) (stream : Bool) : Prop :=
  stream = true ∧ idxDim = D ∧ idxNHead = HEADS ∧ idxBlock = R ∧
  1 ≤ maxCells ∧ topK = 2048 ∧ maxBlocks = maxCells / R + 1

/-- The device's step guard. -/
def stepOk (maxCells n full pos width : Nat) : Prop :=
  1 ≤ n ∧ n ≤ maxCells ∧ pos + 1 = n ∧ full = n / R ∧ width = min n 2051

/-- The step passes the device guard whenever it fits the capacity. -/
theorem fill_passes_guard (maxCells pos : Nat) (h : pos + 1 ≤ maxCells) :
    stepOk maxCells (pos + 1) ((pos + 1) / 4) pos (min (pos + 1) (2048 + 4 - 1)) :=
  ⟨by omega, h, by omega, rfl, rfl⟩

/-- Under the accepted capacity every valid step's last block `n_bid` is below `max_blocks`. -/
theorem full_lt_maxBlocks (idxDim h b topK maxCells maxBlocks n full pos width : Nat) (st : Bool)
    (ha : accepts idxDim h b topK maxCells maxBlocks st) (hs : stepOk maxCells n full pos width) : full < maxBlocks := by
  obtain ⟨-, -, -, -, hmc, -, hm⟩ := ha
  obtain ⟨-, hn2, -, hf, -⟩ := hs
  simp only [R] at *; omega

-- § row and column ownership

/-- The grid `ceil(max_blocks / 32)` gives every row `< max_blocks` to block `row/32`. -/
theorem row_owner (maxBlocks row : Nat) (h : row < maxBlocks) :
    row / ROWS < (maxBlocks + ROWS - 1) / ROWS ∧ row = row / ROWS * ROWS + row % ROWS := by
  have hRpos : 0 < ROWS := by simp [show ROWS = 32 from rfl]
  constructor
  · have hstep : (row + ROWS) / ROWS = row / ROWS + 1 := Nat.add_div_right row hRpos
    have hmono : (row + ROWS) / ROWS ≤ (maxBlocks + ROWS - 1) / ROWS :=
      Nat.div_le_div_right (by omega)
    linarith
  · linarith [Nat.div_add_mod row ROWS, Nat.mul_comm ROWS (row / ROWS)]

/-- The two A tiles cover a block's 32 rows once. -/
theorem a_tiles_cover (ρ : Nat) (h : ρ < ROWS) : ρ / 16 < 2 ∧ ρ = ρ / 16 * 16 + ρ % 16 := by
  have h1 := Nat.div_add_mod ρ 16
  have h2 := Nat.mod_lt ρ (show 0 < 16 from by norm_num)
  have hc := Nat.mul_comm 16 (ρ / 16)
  simp only [ROWS] at h
  exact ⟨by omega, by linarith⟩

/-- The K column a lane loads in iteration `it`. -/
def kCol (warp lane it : Nat) : Nat := (warp * 32 + lane) + 64 * it

/-- Every K column `< 128` is accumulated by exactly one `(warp < 2, lane < 32, it < 2)`. -/
theorem kCol_cover (c : Nat) (hc : c < D) :
    (c % 64) / 32 < WARPS ∧ c % 32 < 32 ∧ c / 64 < 2 ∧ kCol ((c % 64) / 32) (c % 32) (c / 64) = c := by
  simp only [kCol, D, WARPS] at *
  exact ⟨by omega, by omega, by omega, by omega⟩

/-- No column is accumulated twice. -/
theorem kCol_injective (w1 l1 i1 w2 l2 i2 : Nat) (hw1 : w1 < 2) (hw2 : w2 < 2) (hl1 : l1 < 32) (hl2 : l2 < 32)
    (he : kCol w1 l1 i1 = kCol w2 l2 i2) : w1 = w2 ∧ l1 = l2 ∧ i1 = i2 := by
  simp only [kCol] at he; exact ⟨by omega, by omega, by omega⟩

-- § shared-memory tiles

/-- Tile element stays in the warp's slice. -/
theorem tile_in_slice (i lane : Nat) (hi : i < 16) (hl : lane < 32) : i * STRIDE + lane < 16 * STRIDE := by
  simp only [STRIDE]; nlinarith

/-- The two warps' tiles are disjoint and fit the shared array. -/
theorem tiles_disjoint (warp i lane : Nat) (hw : warp < WARPS) (hi : i < 16) (hl : lane < 32) :
    warp * 16 * STRIDE ≤ warp * 16 * STRIDE + i * STRIDE + lane ∧
    warp * 16 * STRIDE + i * STRIDE + lane < (warp + 1) * 16 * STRIDE ∧
    (warp + 1) * 16 * STRIDE ≤ WARPS * 16 * STRIDE := by
  simp only [STRIDE, WARPS] at *
  exact ⟨by omega, by nlinarith, by omega⟩

/-- The C fragment's row for accumulator `l` of `lane`. -/
def fragRow (l lane : Nat) : Nat := 8 * (l / 2) + lane / 4

/-- The C fragment's column (head) for accumulator `l` of `lane`. -/
def fragCol (l lane : Nat) : Nat := 2 * (lane % 4) + l % 2

/-- The m16n8 fragment layout is a bijection. -/
theorem frag_bijective (l1 n1 l2 n2 : Nat) (hl1 : l1 < 4) (hl2 : l2 < 4) (hn1 : n1 < 32) (hn2 : n2 < 32)
    (hr : fragRow l1 n1 = fragRow l2 n2) (hc : fragCol l1 n1 = fragCol l2 n2) : l1 = l2 ∧ n1 = n2 := by
  simp only [fragRow, fragCol] at *; exact ⟨by omega, by omega⟩

/-- Fragment rows are below 16 and heads below 8. -/
theorem frag_bounds (l lane : Nat) (hl : l < 4) (hn : lane < 32) : fragRow l lane < 16 ∧ fragCol l lane < 8 := by
  simp only [fragRow, fragCol]; exact ⟨by omega, by omega⟩

/-- The combine index. -/
def combineIdx (h warp ia row : Nat) : Nat :=
  let inner : Nat := warp * ROWS + ia * 16 + row
  h * COMBINE + inner

/-- Combine writes stay in the `8 * 68` region. -/
theorem combine_bounds (h warp ia row : Nat) (hh : h < 8) (hw : warp < 2) (hia : ia < 2) (hr : row < 16) :
    combineIdx h warp ia row < 8 * COMBINE ∧ 8 * COMBINE ≤ WARPS * 16 * STRIDE := by
  simp only [combineIdx, COMBINE, ROWS, WARPS, STRIDE]
  exact ⟨by nlinarith, by norm_num⟩

/-- Warp 0 and warp 1 read their partials at the correct offsets. -/
theorem combine_pairs_warps (h ρ : Nat) (hρ : ρ < 32) :
    combineIdx h 0 (ρ / 16) (ρ % 16) = h * COMBINE + ρ ∧
    combineIdx h 1 (ρ / 16) (ρ % 16) = h * COMBINE + ROWS + ρ := by
  simp only [combineIdx, ROWS, COMBINE]
  constructor <;> (have := Nat.div_add_mod ρ 16; omega)

-- § score expression

/-- The reference's head sum. -/
def headSum (h0 h1 h2 h3 : Int) : Int := max h0 0 + max h1 0 + max h2 0 + max h3 0

/-- The head sum is non-negative before the bias. -/
theorem headSum_nonneg (h0 h1 h2 h3 : Int) : 0 ≤ headSum h0 h1 h2 h3 := by
  simp only [headSum]
  have := le_max_right h0 0; have := le_max_right h1 0
  have := le_max_right h2 0; have := le_max_right h3 0
  linarith

/-- Per head, the K split recombines: `0 + p0 + p1 = p0 + p1`. -/
theorem k_split_recombine (p0 p1 : Int) : 0 + p0 + p1 = p0 + p1 := by ring

/-- The tail bonus applies to the row `n_bid` of a non-aligned cache only. -/
def tailBonus (n full row : Nat) : Bool := decide (n % R ≠ 0) && decide (row = full)

/-- Rows before `n_bid` never get the bonus. -/
theorem tailBonus_full_rows (n full row : Nat) (h : row < full) : tailBonus n full row = false := by
  simp only [tailBonus, Bool.and_eq_false_iff]
  right; simp only [decide_eq_false_iff_not]; omega

/-- Row `row` writes cells `[4 row, min(4 row + 4, n))`. -/
theorem row_cells (n row i : Nat) (hlo : row * R ≤ i) (hhi : i < n ∧ i < (row + 1) * R) : i / R = row ∧ i < n := by
  obtain ⟨hn, hr⟩ := hhi; exact ⟨by simp only [R] at *; omega, hn⟩

-- § spans

/-- A byte span. -/
structure Span where
  p : Nat
  n : Nat

/-- The overlap test. -/
def overlaps (a b : Span) : Prop := b.p < a.p + a.n ∧ a.p < b.p + b.n

/-- Overlap is symmetric. -/
theorem overlaps_symm (a b : Span) : overlaps a b ↔ overlaps b a := by
  simp only [overlaps]; exact ⟨fun ⟨h1, h2⟩ => ⟨h2, h1⟩, fun ⟨h1, h2⟩ => ⟨h2, h1⟩⟩

/-- Spans that end before the other begins do not overlap. -/
theorem disjoint_of_ordered (a b : Span) (h : a.p + a.n ≤ b.p) : ¬ overlaps a b := by
  simp only [overlaps, not_and, not_lt]; intro _; omega

/-- A span is valid when non-null, 4-byte aligned and its end does not wrap. -/
def Span.valid (s : Span) (top : Nat) : Prop := s.n ≤ top - s.p ∧ s.p % 4 = 0 ∧ s.p ≠ 0

/-- A valid span's last byte is still addressable. -/
theorem span_end_bounded (s : Span) (top : Nat) (h : s.valid top) (hp : s.p ≤ top) : s.p + s.n ≤ top := by
  obtain ⟨hle, -, -⟩ := h; omega

end Ref.NativeQsaScore

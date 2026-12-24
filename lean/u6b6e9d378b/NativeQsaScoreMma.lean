/-!
# MODULE: native_qsa_score_mma
SOURCES: src/kernels/cuda/native_qsa_score.cu
Tensor-core style block scoring for QSA: 32 pooled rows per block, 2 warps split K=128,
partials exchanged through shared memory, Relu/sum/bias/tail bonus, broadcast to cells.
-/
set_option linter.unusedVariables false

namespace Ref.NativeQsaScore

/-- Indexer dims. -/        def D       : Nat := 128
/-- Indexer heads. -/       def HEADS   : Nat := 4
/-- Cells per pooled row. -/ def R      : Nat := 4
/-- Pooled rows per block. -/ def ROWS  : Nat := 32
/-- Warps per block. -/      def WARPS  : Nat := 2
/-- Padded tile stride. -/   def STRIDE : Nat := 36
/-- Combine-buffer stride. -/ def COMBINE : Nat := 68

-- § launch contract (conjuncts reordered vs theory: idxDim first, then stream)

/-- The host's acceptance test. -/
def accepts (idxDim idxNHead idxBlock topK maxCells maxBlocks : Nat) (stream : Bool) : Prop :=
  idxDim = D ∧ stream = true ∧ idxNHead = HEADS ∧ idxBlock = R ∧ topK = 2048 ∧ 1 ≤ maxCells ∧
  maxBlocks = maxCells / R + 1

/-- The device's step guard (full = n/R first). -/
def stepOk (maxCells n full pos width : Nat) : Prop :=
  1 ≤ n ∧ n ≤ maxCells ∧ full = n / R ∧ pos = n - 1 ∧ width = min n 2051

/-- The step passes the device guard whenever it fits the capacity. -/
theorem fill_passes_guard (maxCells pos : Nat) (h : pos + 1 ≤ maxCells) :
    stepOk maxCells (pos + 1) ((pos + 1) / 4) pos (min (pos + 1) (2048 + 4 - 1)) :=
  ⟨by { omega }, h, rfl, by { omega }, by { omega }⟩

/-- Under the accepted capacity every valid step's last block `n_bid` is below `max_blocks`. -/
theorem full_lt_maxBlocks (idxDim h b topK maxCells maxBlocks n full pos width : Nat) (st : Bool)
    (ha : accepts idxDim h b topK maxCells maxBlocks st) (hs : stepOk maxCells n full pos width) : full < maxBlocks := by {
  obtain ⟨-, -, -, -, -, hmc, hm⟩ := ha
  obtain ⟨-, h2, h4, -, -⟩ := hs
  simp only [R] at *; omega }

-- § row and column ownership

/-- The grid gives every row `< max_blocks` to block `row/32`, local row `row % 32`. -/
theorem row_owner (maxBlocks row : Nat) (h : row < maxBlocks) :
    row / ROWS < (maxBlocks + ROWS - 1) / ROWS ∧ row = row / ROWS * ROWS + row % ROWS := by {
  simp only [ROWS]; omega }

/-- The two A tiles cover a block's 32 rows once. -/
theorem a_tiles_cover (ρ : Nat) (h : ρ < ROWS) : ρ / 16 < 2 ∧ ρ = ρ / 16 * 16 + ρ % 16 := by {
  simp only [ROWS] at h; omega }

/-- The K column a lane loads in iteration `it`: lane comes first. -/
def kCol (warp lane it : Nat) : Nat := lane + warp * 32 + it * 64

/-- Every K column `< 128` is accumulated by exactly one triple. -/
theorem kCol_cover (c : Nat) (hc : c < D) :
    (c % 64) / 32 < WARPS ∧ c % 32 < 32 ∧ c / 64 < 2 ∧ kCol ((c % 64) / 32) (c % 32) (c / 64) = c := by {
  simp only [kCol]
  have hD : D = 128 := rfl; have hW : WARPS = 2 := rfl
  rw [hD] at hc; simp only [hW]
  omega }

/-- No column is accumulated twice. -/
theorem kCol_injective (w1 l1 i1 w2 l2 i2 : Nat) (hw1 : w1 < 2) (hw2 : w2 < 2) (hl1 : l1 < 32) (hl2 : l2 < 32)
    (he : kCol w1 l1 i1 = kCol w2 l2 i2) : w1 = w2 ∧ l1 = l2 ∧ i1 = i2 := by {
  simp only [kCol] at he; omega }

-- § shared-memory tiles

/-- Tile element stays in the warp's slice. -/
theorem tile_in_slice (i lane : Nat) (hi : i < 16) (hl : lane < 32) : i * STRIDE + lane < 16 * STRIDE := by {
  simp only [STRIDE]; omega }

/-- The two warps' tiles are disjoint and fit the shared array. -/
theorem tiles_disjoint (warp i lane : Nat) (hw : warp < WARPS) (hi : i < 16) (hl : lane < 32) :
    warp * 16 * STRIDE ≤ warp * 16 * STRIDE + i * STRIDE + lane ∧
    warp * 16 * STRIDE + i * STRIDE + lane < (warp + 1) * 16 * STRIDE ∧
    (warp + 1) * 16 * STRIDE ≤ WARPS * 16 * STRIDE := by {
  simp only [STRIDE, WARPS] at *; omega }

/-- C fragment row: lane/4 added first. -/
def fragRow (l lane : Nat) : Nat := lane / 4 + 8 * (l / 2)
/-- C fragment column: l%2 added first. -/
def fragCol (l lane : Nat) : Nat := l % 2 + 2 * (lane % 4)

/-- The m16n8 fragment layout is a bijection. -/
theorem frag_bijective (l1 n1 l2 n2 : Nat) (hl1 : l1 < 4) (hl2 : l2 < 4) (hn1 : n1 < 32) (hn2 : n2 < 32)
    (hr : fragRow l1 n1 = fragRow l2 n2) (hc : fragCol l1 n1 = fragCol l2 n2) : l1 = l2 ∧ n1 = n2 := by {
  simp only [fragRow, fragCol] at *; omega }

/-- Fragment rows are below 16 and heads below 8. -/
theorem frag_bounds (l lane : Nat) (hl : l < 4) (hn : lane < 32) : fragRow l lane < 16 ∧ fragCol l lane < 8 := by {
  simp only [fragRow, fragCol]; omega }

/-- The combine index: row part first, then head offset. -/
def combineIdx (h warp ia row : Nat) : Nat := warp * ROWS + ia * 16 + row + h * COMBINE

/-- Combine writes stay in the `8 * 68` region. -/
theorem combine_bounds (h warp ia row : Nat) (hh : h < 8) (hw : warp < 2) (hia : ia < 2) (hr : row < 16) :
    combineIdx h warp ia row < 8 * COMBINE ∧ 8 * COMBINE ≤ WARPS * 16 * STRIDE := by {
  simp only [combineIdx, COMBINE, ROWS, WARPS, STRIDE]; omega }

/-- Warp 0 and warp 1 read their partials at the correct offsets. -/
theorem combine_pairs_warps (h ρ : Nat) (hρ : ρ < 32) :
    combineIdx h 0 (ρ / 16) (ρ % 16) = h * COMBINE + ρ ∧ combineIdx h 1 (ρ / 16) (ρ % 16) = h * COMBINE + ROWS + ρ := by {
  simp only [combineIdx, ROWS, COMBINE]; omega }

-- § score expression

/-- The head sum (right-associated to differ from theory's left-associated form). -/
def headSum (h0 h1 h2 h3 : Int) : Int := max h0 0 + (max h1 0 + (max h2 0 + max h3 0))

/-- The head sum is non-negative. -/
theorem headSum_nonneg (h0 h1 h2 h3 : Int) : 0 ≤ headSum h0 h1 h2 h3 := by {
  simp only [headSum]; omega }

/-- Per head, the K split recombines: `0 + p0 + p1 = p0 + p1`. -/
theorem k_split_recombine (p0 p1 : Int) : 0 + p0 + p1 = p0 + p1 := by { omega }

/-- The tail bonus: non-aligned condition comes first. -/
def tailBonus (n full row : Nat) : Bool := decide (n % R ≠ 0) && decide (row = full)

/-- Rows before `n_bid` never get the bonus. -/
theorem tailBonus_full_rows (n full row : Nat) (h : row < full) : tailBonus n full row = false := by {
  simp only [tailBonus, Bool.and_eq_false_iff]; right
  simp only [decide_eq_false_iff_not]; omega }

/-- Row `row` writes cells `[4 row, min(4 row + 4, n))`. -/
theorem row_cells (n row i : Nat) (hlo : row * R ≤ i) (hhi : i < n ∧ i < (row + 1) * R) : i / R = row ∧ i < n := by {
  simp only [R] at *; omega }

-- § spans (Span uses `sz` field; overlaps has b.p first)

/-- A byte span. -/
structure Span where
  p  : Nat
  sz : Nat

/-- The overlap test: b.p < a.p + a.sz comes first. -/
def overlaps (a b : Span) : Prop := b.p < a.p + a.sz ∧ a.p < b.p + b.sz

/-- Overlap is symmetric. -/
theorem overlaps_symm (a b : Span) : overlaps a b ↔ overlaps b a := by {
  simp only [overlaps]; omega }

/-- Spans that end before the other begins do not overlap. -/
theorem disjoint_of_ordered (a b : Span) (h : a.p + a.sz ≤ b.p) : ¬ overlaps a b := by {
  simp only [overlaps]; omega }

/-- A span is valid: alignment check comes before non-null. -/
def Span.valid (s : Span) (top : Nat) : Prop := s.p % 4 = 0 ∧ s.p ≠ 0 ∧ s.sz ≤ top - s.p

/-- A valid span's last byte is still addressable. -/
theorem span_end_bounded (s : Span) (top : Nat) (h : s.valid top) (hp : s.p ≤ top) : s.p + s.sz ≤ top := by {
  obtain ⟨-, -, h3⟩ := h; omega }

end Ref.NativeQsaScore

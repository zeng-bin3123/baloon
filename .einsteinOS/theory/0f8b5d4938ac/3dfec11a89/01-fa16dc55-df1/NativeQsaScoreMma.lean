/-!
# MODULE: native_qsa_score_mma
SOURCES: src/kernels/cuda/native_qsa_score.cu
A tensor-core (m16n8k8 tf32) port of llama.cpp's mmf path for the QSA indexer score: each block takes 32
pooled rows, two warps split K = 128 into interleaved 32-wide halves, the partials are combined through
shared memory in the reference's fixed order, Relu'd per head, summed head 0..3, biased, and broadcast to
the row's 4 cells.

## Source semantics
* Only `idx_dim = 128`, 4 heads, 4 cells per block, `top_k = 2048`, `max_blocks = max_cells/4 + 1` and an
  explicit stream are accepted.
* The kernel trusts the step only if `1 ≤ n ≤ max_cells`, `pos = n - 1`, `n_bid = n / 4`, `width = min(n, 2051)`.
* Block `bx` handles rows `32 bx .. 32 bx + 31`, rows `> n_bid` are skipped; warp `w` accumulates K columns
  `[32w, 32w+32)` and `[32w+64, 32w+96)`.
* Shared tiles are padded to a 36-float stride; the C fragment `(l, lane)` lands at row `(l/2)*8 + lane/4`,
  column `(lane%4)*2 + l%2`, and the combine buffer uses stride 68.
* The score is `+0 + warp0 + warp1` per head, Relu, then `((h0+h1)+h2)+h3`, `+bias`, `+1e9` on a
  non-aligned tail row, written to cells `[4 row, min(4 row + 4, n))`.
* Spans must be non-null, 4-byte aligned, bounded and pairwise disjoint.

## Form template identifiers
native_qsa_score → `accepts`; score_kernel step guard → `stepOk`; K split → `kCol`; C fragment →
`fragRow`/`fragCol`; combine → `combineIdx`; head sum → `headSum`; Span/overlaps → `Span`/`overlaps`.
-/
set_option linter.unusedVariables false

namespace Strata.NativeQsaScore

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
  stream = true ∧ idxDim = D ∧ idxNHead = HEADS ∧ idxBlock = R ∧ topK = 2048 ∧ 1 ≤ maxCells ∧
  maxBlocks = maxCells / R + 1

/-- The device's step guard. -/
def stepOk (maxCells n full pos width : Nat) : Prop :=
  1 ≤ n ∧ n ≤ maxCells ∧ pos = n - 1 ∧ full = n / R ∧ width = min n 2051

/-- The step `qsa_step_fill` produces (top_k 2048, r 4) passes the device guard whenever it fits the capacity. -/
theorem fill_passes_guard (maxCells pos : Nat) (h : pos + 1 ≤ maxCells) :
    stepOk maxCells (pos + 1) ((pos + 1) / 4) pos (min (pos + 1) (2048 + 4 - 1)) := by
  unfold stepOk R; exact ⟨by omega, h, by omega, rfl, by omega⟩

/-- Under the accepted capacity every valid step's last block `n_bid` is below `max_blocks`. -/
theorem full_lt_maxBlocks (idxDim h b topK maxCells maxBlocks n full pos width : Nat) (st : Bool)
    (ha : accepts idxDim h b topK maxCells maxBlocks st) (hs : stepOk maxCells n full pos width) : full < maxBlocks := by
  obtain ⟨-, -, -, -, -, -, hm⟩ := ha; obtain ⟨-, h2, -, h4, -⟩ := hs
  simp only [R] at *; omega

-- § row and column ownership

/-- The grid `ceil(max_blocks / 32)` gives every row `< max_blocks` to block `row/32`, local row `row % 32`. -/
theorem row_owner (maxBlocks row : Nat) (h : row < maxBlocks) :
    row / ROWS < (maxBlocks + ROWS - 1) / ROWS ∧ row = row / ROWS * ROWS + row % ROWS := by
  simp only [ROWS]; omega

/-- The two A tiles (`ia < 2`) of 16 rows cover a block's 32 rows once. -/
theorem a_tiles_cover (ρ : Nat) (h : ρ < ROWS) : ρ / 16 < 2 ∧ ρ = ρ / 16 * 16 + ρ % 16 := by simp only [ROWS] at *; omega

/-- The K column a lane loads in iteration `it`: `32 warp + lane + 64 it`. -/
def kCol (warp lane it : Nat) : Nat := warp * 32 + lane + 64 * it

/-- Every K column `< 128` is accumulated by exactly one `(warp < 2, lane < 32, it < 2)`. -/
theorem kCol_cover (c : Nat) (hc : c < D) :
    (c % 64) / 32 < WARPS ∧ c % 32 < 32 ∧ c / 64 < 2 ∧ kCol ((c % 64) / 32) (c % 32) (c / 64) = c := by
  simp only [kCol, D, WARPS] at *; omega

/-- No column is accumulated twice. -/
theorem kCol_injective (w1 l1 i1 w2 l2 i2 : Nat) (hw1 : w1 < 2) (hw2 : w2 < 2) (hl1 : l1 < 32) (hl2 : l2 < 32)
    (he : kCol w1 l1 i1 = kCol w2 l2 i2) : w1 = w2 ∧ l1 = l2 ∧ i1 = i2 := by
  simp only [kCol] at he; omega

-- § shared-memory tiles

/-- Tile element `(i, lane)` at `i * 36 + lane` stays in the warp's `16 * 36` slice (the 4-float pad is unused). -/
theorem tile_in_slice (i lane : Nat) (hi : i < 16) (hl : lane < 32) : i * STRIDE + lane < 16 * STRIDE := by
  simp only [STRIDE]; omega

/-- The two warps' tiles are disjoint and fit the `2 * 16 * 36` shared array. -/
theorem tiles_disjoint (warp i lane : Nat) (hw : warp < WARPS) (hi : i < 16) (hl : lane < 32) :
    warp * 16 * STRIDE ≤ warp * 16 * STRIDE + i * STRIDE + lane ∧
    warp * 16 * STRIDE + i * STRIDE + lane < (warp + 1) * 16 * STRIDE ∧
    (warp + 1) * 16 * STRIDE ≤ WARPS * 16 * STRIDE := by
  simp only [STRIDE, WARPS] at *; omega

/-- The C fragment's row for accumulator `l` of `lane`. -/
def fragRow (l lane : Nat) : Nat := (l / 2) * 8 + lane / 4
/-- The C fragment's column (head) for accumulator `l` of `lane`. -/
def fragCol (l lane : Nat) : Nat := (lane % 4) * 2 + l % 2

/-- The m16n8 fragment layout is a bijection: every `(row < 16, head < 8)` comes from one `(l < 4, lane < 32)`. -/
theorem frag_bijective (l1 n1 l2 n2 : Nat) (hl1 : l1 < 4) (hl2 : l2 < 4) (hn1 : n1 < 32) (hn2 : n2 < 32)
    (hr : fragRow l1 n1 = fragRow l2 n2) (hc : fragCol l1 n1 = fragCol l2 n2) : l1 = l2 ∧ n1 = n2 := by
  simp only [fragRow, fragCol] at *; omega

/-- Fragment rows are below 16 and heads below 8 (heads 4..7 are the zero padding). -/
theorem frag_bounds (l lane : Nat) (hl : l < 4) (hn : lane < 32) : fragRow l lane < 16 ∧ fragCol l lane < 8 := by
  simp only [fragRow, fragCol]; omega

/-- The combine index `h * 68 + (warp*32 + ia*16 + row)`. -/
def combineIdx (h warp ia row : Nat) : Nat := h * COMBINE + (warp * ROWS + ia * 16 + row)

/-- Combine writes stay in the `8 * 68` region, which fits inside the reused tile array. -/
theorem combine_bounds (h warp ia row : Nat) (hh : h < 8) (hw : warp < 2) (hia : ia < 2) (hr : row < 16) :
    combineIdx h warp ia row < 8 * COMBINE ∧ 8 * COMBINE ≤ WARPS * 16 * STRIDE := by
  simp only [combineIdx, COMBINE, ROWS, WARPS, STRIDE]; omega

/-- Warp 0 reads its own partial at `h*68 + ρ` and warp 1's at `h*68 + 32 + ρ`, the same block row `ρ`. -/
theorem combine_pairs_warps (h ρ : Nat) (hρ : ρ < 32) :
    combineIdx h 0 (ρ / 16) (ρ % 16) = h * COMBINE + ρ ∧ combineIdx h 1 (ρ / 16) (ρ % 16) = h * COMBINE + ROWS + ρ := by
  simp only [combineIdx, ROWS, COMBINE]; omega

-- § score expression

/-- The reference's head sum, in its order: `((relu h0 + relu h1) + relu h2) + relu h3`. -/
def headSum (h0 h1 h2 h3 : Int) : Int := ((max h0 0 + max h1 0) + max h2 0) + max h3 0

/-- The head sum is non-negative before the bias. -/
theorem headSum_nonneg (h0 h1 h2 h3 : Int) : 0 ≤ headSum h0 h1 h2 h3 := by simp only [headSum]; omega

/-- Per head, the K split recombines into the full dot: `0 + p0 + p1 = p0 + p1`. -/
theorem k_split_recombine (p0 p1 : Int) : 0 + p0 + p1 = p0 + p1 := by omega

/-- The tail bonus applies to the row `n_bid` of a non-aligned cache only. -/
def tailBonus (n full row : Nat) : Bool := decide (row = full) && decide (n % R ≠ 0)

/-- Rows before `n_bid` never get the bonus. -/
theorem tailBonus_full_rows (n full row : Nat) (h : row < full) : tailBonus n full row = false := by
  simp [tailBonus]; omega

/-- Row `row` writes cells `[4 row, min(4 row + 4, n))`; under a valid step these are real cells. -/
theorem row_cells (n row i : Nat) (hlo : row * R ≤ i) (hhi : i < n ∧ i < (row + 1) * R) : i / R = row ∧ i < n := by
  simp only [R] at *; omega

-- § spans

/-- A byte span. -/
structure Span where
  p : Nat
  n : Nat

/-- The overlap test `x < y + n_b ∧ y < x + n_a`. -/
def overlaps (a b : Span) : Prop := a.p < b.p + b.n ∧ b.p < a.p + a.n

/-- Overlap is symmetric, so checking pairs `i < j` suffices. -/
theorem overlaps_symm (a b : Span) : overlaps a b ↔ overlaps b a := by
  simp only [overlaps]; omega

/-- Spans that end before the other begins do not overlap. -/
theorem disjoint_of_ordered (a b : Span) (h : a.p + a.n ≤ b.p) : ¬ overlaps a b := by
  simp only [overlaps]; omega

/-- A span is valid when non-null, 4-byte aligned and its end does not wrap. -/
def Span.valid (s : Span) (top : Nat) : Prop := s.p ≠ 0 ∧ s.p % 4 = 0 ∧ s.n ≤ top - s.p

/-- A valid span's last byte is still addressable. -/
theorem span_end_bounded (s : Span) (top : Nat) (h : s.valid top) (hp : s.p ≤ top) : s.p + s.n ≤ top := by
  obtain ⟨-, -, h3⟩ := h; omega

end Strata.NativeQsaScore

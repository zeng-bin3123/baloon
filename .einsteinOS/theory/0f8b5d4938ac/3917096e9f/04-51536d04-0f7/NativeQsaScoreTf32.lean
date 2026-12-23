/-!
# MODULE: native_qsa_score_tf32
SOURCES: src/kernels/cuda/native_qsa_score.cu
The pinned llama.cpp `mmf` port of the QSA indexer score: pooled rows × 4 indexer heads on TF32 `mma.m16n8k8`,
32 rows per CTA, 2 warps splitting the 128-dim K, then a per-row ReLU-per-head sum in the reference's order,
the tail bias, and a broadcast of each row's score onto its 4 cells.  This module proves the step contract,
the row/column/fragment tilings, the shared-memory bounds, the cell broadcast partition and the host checks.

## Source semantics
* Host: `idx_dim = 128, idx_n_head = 4, idx_block = 4, idx_top_k = 2048`, `1 ≤ max_cells ≤ INT32_MAX - 3`,
  `max_blocks = max_cells / 4 + 1`, explicit stream, aligned and pairwise-disjoint spans.
* Device: proceeds iff `1 ≤ n ≤ max_cells`, `pos = n - 1`, `full = n / 4`, `width = min(n, 2051)` —
  exactly `qsa_step_fill` with `top_k = 2048, r = 4` (`2051 = 2048 + 4 - 1`).
* CTA `x` scores rows `32x .. 32x+31`; a CTA whose first row is past `full` returns.
* Warp `w` accumulates columns `32w + lane` and `32w + lane + 64`.
* The mma C fragment `(warp, ia, l, lane)` lands at row `32 warp + 16 ia + 8 (l/2) + lane/4`, head
  `2 (lane % 4) + l % 2`, a bijection onto 64 rows × 8 (padded) heads.
* Score: per head `+0`, warp-0 partial, warp-1 partial, ReLU; then `((h0 + h1) + h2) + h3`, bias, `+1e9` iff
  `row = full ∧ n % 4 ≠ 0`, `+0`; written to cells `[4 row, min(n, 4 row + 4))`.

## Form template identifiers
D → `128`, HEADS → `4`, R → `4`, ROWS → `32`, STRIDE → `36`, COMBINE → `68`, step check → `deviceOk`,
qsa_step_fill → `stepFill`, column of a lane → `colOf`, fragment row/head → `fragRow`/`fragHead`,
row cell range → `cellLo`/`cellHi`, enable flag → `Flag`.
-/

namespace Strata.NativeQsaScore

set_option linter.unusedSimpArgs false

-- § step contract

/-- `[pos, n_kv, n_bid, width]`. -/
structure Step where
  pos : Nat
  nkv : Nat
  nbid : Nat
  width : Nat

/-- `qsa_step_fill` with `top_k = 2048`, `r = 4`. -/
def stepFill (pos : Nat) : Step := ⟨pos, pos + 1, (pos + 1) / 4, min (pos + 1) (2048 + 4 - 1)⟩

/-- The kernel's early-return test, negated. -/
def deviceOk (maxCells : Nat) (s : Step) : Prop :=
  1 ≤ s.nkv ∧ s.nkv ≤ maxCells ∧ s.pos = s.nkv - 1 ∧ s.nbid = s.nkv / 4 ∧ s.width = min s.nkv 2051

/-- The kernel's constant 2051 is `top_k + r - 1` for the pinned budget. -/
theorem width_const : 2048 + 4 - 1 = 2051 := by decide

/-- EVERY LAYER STEP IS SCORED: `qsa_step_fill` passes the device check whenever `pos + 1 ≤ max_cells`. -/
theorem stepFill_ok (pos maxCells : Nat) (h : pos + 1 ≤ maxCells) : deviceOk maxCells (stepFill pos) := by
  show 1 ≤ pos + 1 ∧ pos + 1 ≤ maxCells ∧ pos = pos + 1 - 1 ∧ (pos + 1) / 4 = (pos + 1) / 4 ∧
    min (pos + 1) (2048 + 4 - 1) = min (pos + 1) 2051
  omega

/-- An accepted step is a filled step. -/
theorem deviceOk_is_fill (maxCells : Nat) (s : Step) (h : deviceOk maxCells s) :
    s.nkv = (stepFill s.pos).nkv ∧ s.nbid = (stepFill s.pos).nbid ∧ s.width = (stepFill s.pos).width := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  show s.nkv = s.pos + 1 ∧ s.nbid = (s.pos + 1) / 4 ∧ s.width = min (s.pos + 1) (2048 + 4 - 1)
  refine ⟨by omega, ?_, ?_⟩
  · rw [h4, show s.pos + 1 = s.nkv by omega]
  · rw [h5, show s.pos + 1 = s.nkv by omega]

/-- The host capacities: `max_blocks = max_cells / 4 + 1`. -/
def hostOk (idxDim heads r topk maxCells maxBlocks : Nat) : Prop :=
  idxDim = 128 ∧ heads = 4 ∧ r = 4 ∧ topk = 2048 ∧ 1 ≤ maxCells ∧ maxCells ≤ 2147483647 - 3 ∧
  maxBlocks = maxCells / 4 + 1

/-- With the exact capacity every scored row (`row ≤ full`) is a pooled row `< max_blocks`. -/
theorem rows_in_capacity (maxCells maxBlocks n row : Nat) (hb : maxBlocks = maxCells / 4 + 1) (hn : n ≤ maxCells)
    (hr : row ≤ n / 4) : row < maxBlocks := by omega

/-- `max_cells ≤ INT32_MAX - 3` keeps every cell index `4 full + 3` inside `int`. -/
theorem cell_index_fits (maxCells n : Nat) (hm : maxCells ≤ 2147483647 - 3) (hn : n ≤ maxCells) :
    n / 4 * 4 + 3 ≤ 2147483647 := by omega

/-- The loop bound `(row + 1) * R` of the broadcast stays inside `int` for every `n` below the limit... -/
theorem loop_bound_fits (n : Nat) (hn : n < 2147483647 - 3) : (n / 4 + 1) * 4 ≤ 2147483647 := by omega

/-- ...but AT the limit `n = INT32_MAX - 3` it evaluates to `2^31`, one past `INT32_MAX`: the host bound is
one block too loose for the `int` expression `(row+1)*R` (the `i < n` test is evaluated first, so the
store itself stays in range, but the signed product overflows).  `INT32_MAX - 4` would be tight. -/
theorem loop_bound_at_limit : ((2147483647 - 3) / 4 + 1) * 4 = 2147483648 := by decide

-- § tilings

/-- `ceil(max_blocks / 32)` CTAs of 32 rows reach every row `< max_blocks`. -/
theorem cta_cover (maxBlocks row : Nat) (hr : row < maxBlocks) :
    row / 32 < (maxBlocks + 32 - 1) / 32 ∧ row / 32 * 32 + row % 32 = row := by omega

/-- A CTA whose first row is past `full` holds no scored row. -/
theorem cta_skip (x full lane : Nat) (h : x * 32 > full) : x * 32 + lane > full := by omega

/-- Column of (warp, lane, k-step). -/
def colOf (warp lane k : Nat) : Nat := warp * 32 + lane + k * 64

/-- The two warps × 32 lanes × 2 steps cover the 128 columns of K once. -/
theorem colOf_cover (w l k : Nat) (hw : w < 2) (hl : l < 32) (hk : k < 2) :
    colOf w l k < 128 ∧ colOf w l k / 64 = k ∧ colOf w l k % 64 / 32 = w ∧ colOf w l k % 32 = l := by
  unfold colOf; omega

/-- Row of a C-fragment element. -/
def fragRow (warp ia l lane : Nat) : Nat := warp * 32 + ia * 16 + l / 2 * 8 + lane / 4

/-- Head of a C-fragment element. -/
def fragHead (l lane : Nat) : Nat := lane % 4 * 2 + l % 2

/-- The fragment lands inside the 64 × 8 combine tile. -/
theorem frag_in_tile (w ia l lane : Nat) (hw : w < 2) (hi : ia < 2) (hl : l < 4) (hn : lane < 32) :
    fragRow w ia l lane < 64 ∧ fragHead l lane < 8 := by
  unfold fragRow fragHead; omega

/-- THE FRAGMENT MAP IS INJECTIVE: no two (warp, ia, l, lane) write the same (row, head), and since both
sides have 512 elements it is a bijection. -/
theorem frag_injective (w1 i1 l1 n1 w2 i2 l2 n2 : Nat) (hw1 : w1 < 2) (hi1 : i1 < 2) (hl1 : l1 < 4) (hn1 : n1 < 32)
    (hw2 : w2 < 2) (hi2 : i2 < 2) (hl2 : l2 < 4) (hn2 : n2 < 32)
    (er : fragRow w1 i1 l1 n1 = fragRow w2 i2 l2 n2) (eh : fragHead l1 n1 = fragHead l2 n2) :
    w1 = w2 ∧ i1 = i2 ∧ l1 = l2 ∧ n1 = n2 := by
  unfold fragRow fragHead at *; omega

/-- The combine buffer `shared[h * 68 + i]` fits inside the `2 * 16 * 36` floats of shared memory. -/
theorem combine_fits (h i : Nat) (hh : h < 8) (hi : i < 64) : h * 68 + i < 2 * 16 * 36 := by omega

/-- The two warp partials of row `lane` are at `i = lane` and `i = 32 + lane`. -/
theorem partials_distinct (lane : Nat) (hl : lane < 32) : lane ≠ 32 + lane ∧ 32 + lane < 64 := by omega

/-- A warp's 16 × 36 A/B staging tile fits in its half of shared memory. -/
theorem staging_fits (warp i lane : Nat) (hw : warp < 2) (hi : i < 16) (hl : lane < 36) :
    warp * 16 * 36 + i * 36 + lane < 2 * 16 * 36 := by omega

-- § the score

/-- ReLU. -/
def relu (x : Int) : Int := max x 0

/-- One head: `+0`, warp-0 partial, warp-1 partial, then ReLU. -/
def headVal (p0 p1 : Int) : Int := relu (0 + p0 + p1)

/-- The reference order: `((h0 + h1) + h2) + h3`. -/
def rowScore (h0 h1 h2 h3 : Int) : Int := ((h0 + h1) + h2) + h3

/-- Each head is non-negative after its ReLU. -/
theorem headVal_nonneg (p0 p1 : Int) : 0 ≤ headVal p0 p1 := by unfold headVal relu; omega

/-- The row score of ReLU'd heads is non-negative before bias. -/
theorem rowScore_nonneg (a b c d : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) :
    0 ≤ rowScore a b c d := by unfold rowScore; omega

/-- The tail bias condition. -/
def tailBias (row full n : Nat) : Bool := row == full && n % 4 != 0

/-- Only the incomplete tail row is biased. -/
theorem tailBias_only_tail (row full n : Nat) (h : tailBias row full n = true) : row = full ∧ n % 4 ≠ 0 := by
  unfold tailBias at h; simp at h; exact h

-- § cell broadcast

/-- First cell of a row. -/
def cellLo (row : Nat) : Nat := row * 4
/-- One past its last cell. -/
def cellHi (n row : Nat) : Nat := min n (row * 4 + 4)

/-- Every cell `i < n` is written by row `i / 4 ≤ full`, inside that row's range. -/
theorem cell_written_by (n i : Nat) (hi : i < n) :
    i / 4 ≤ n / 4 ∧ cellLo (i / 4) ≤ i ∧ i < cellHi n (i / 4) := by
  unfold cellLo cellHi; omega

/-- ...and by no other row. -/
theorem cell_unique_row (n i row : Nat) (h1 : cellLo row ≤ i) (h2 : i < cellHi n row) : row = i / 4 := by
  unfold cellLo cellHi at *; omega

/-- No row writes past `n`. -/
theorem cellHi_le (n row : Nat) : cellHi n row ≤ n := Nat.min_le_left _ _

-- § host spans and flag

/-- Span overlap. -/
def overlaps (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Overlap is symmetric: checking `i < j` pairs suffices. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn ↔ overlaps b bn a an := by unfold overlaps; omega

/-- The pooled span is `max_blocks * 128 * 4` bytes and the cells span `max_cells * 4`. -/
theorem span_sizes (maxBlocks maxCells : Nat) :
    maxBlocks * 128 * 4 = maxBlocks * 512 ∧ maxCells * 4 = 4 * maxCells := by omega

/-- The enable flag. -/
structure Flag where
  v : Bool

/-- `native_qsa_score_set_enabled` then `native_qsa_score_enabled` returns the value set. -/
theorem flag_roundtrip (f : Flag) (b : Bool) : ({ f with v := b } : Flag).v = b := rfl

end Strata.NativeQsaScore

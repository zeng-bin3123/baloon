/-!
# MODULE: qsa_block_select
SOURCES: src/kernels/cuda/qsa_select.cu
Block-granular QSA selection for a batch of queries: one warp scores each pooled block (the spare key for
the incomplete tail block), then one 256-thread block per query runs an 8-bit radix select over the block
scores, each block weighted by its cell count, and emits the selected cells in ascending order.

## Source semantics
* Fixed indexer geometry: 128 dims (4 per lane), 4 indexer heads, 4 cells per block.
* Score block `b = blockIdx.x * 8 + warp`; blocks `b > n_bid` or `b ≥ max_blocks` do nothing; block `n_bid`
  uses the spare (`dead`) key and gets `+1e9` when `n_kv % 4 ≠ 0`; Relu is per head.
* Block weight is 4 for `b < n_bid` and `n_kv - 4 n_bid` for the tail; the weights sum to `n_kv`.
* `n_kv ≤ width` selects everything (the identity, ascending).
* The radix select fixes the key 8 bits at a time from the top, picking at each stage the largest digit
  whose cumulative weighted count reaches `width`; `above` stays below `width`.
* Each thread takes `clamp(budget - eq_before, 0, eq)` equal cells; these clamps sum to `min(total_eq, budget)`.
* Emitted ids are `b * 4 + c` with `c < weight(b)`: distinct and below `n_kv`.

## Form template identifiers
block_scores_kernel → `scoreBlock`/`scoreOut`; block_topk_kernel → `weight`/`radixScan`/`myEq`;
order_key → (see qsa_cache_indexer_attention) ; qsa_block_topk → `capOk`.
-/
set_option linter.unusedVariables false

namespace Strata.QsaSelect

-- § geometry

/-- Indexer dims. -/ def IDX_DIM : Nat := 128
/-- Indexer heads. -/ def IDX_HEADS : Nat := 4
/-- Cells per block. -/ def R : Nat := 4
/-- Score warps per block. -/ def SCORE_WARPS : Nat := 8

/-- A lane reads 4 consecutive dims (one `float4`): 32 lanes cover the 128 dims exactly. -/
theorem lane_float4_cover (d : Nat) (hd : d < IDX_DIM) : d / 4 < 32 ∧ d = d / 4 * 4 + d % 4 := by
  simp only [IDX_DIM] at *; omega

-- § block scores

/-- The block a score warp handles. -/
def scoreBlock (bx warp : Nat) : Nat := bx * SCORE_WARPS + warp

/-- The grid `ceil(max_blocks / 8)` reaches every block `< max_blocks`, each from exactly one `(bx, warp)`. -/
theorem score_grid_cover (maxBlocks b : Nat) (hb : b < maxBlocks) :
    b / SCORE_WARPS < (maxBlocks + SCORE_WARPS - 1) / SCORE_WARPS ∧ scoreBlock (b / SCORE_WARPS) (b % SCORE_WARPS) = b := by
  simp only [scoreBlock, SCORE_WARPS]; omega

/-- A warp does work only for `b ≤ n_bid` and `b < max_blocks`. -/
def scoreActive (nBid maxBlocks b : Nat) : Bool := decide (b ≤ nBid) && decide (b < maxBlocks)

/-- Blocks past the completed count never write a score. -/
theorem score_inactive_past (nBid maxBlocks b : Nat) (h : nBid < b) : scoreActive nBid maxBlocks b = false := by
  simp [scoreActive]; omega

/-- The key a block is scored with: the spare key for the tail block, its pooled row otherwise. -/
def keyRow (nBid b : Nat) : Option Nat := if b = nBid then none else some b

/-- The tail block reads the spare (`dead`) key and every completed block its own pooled row. -/
theorem keyRow_spec (nBid b : Nat) : (b = nBid → keyRow nBid b = none) ∧ (b ≠ nBid → keyRow nBid b = some b) := by
  constructor <;> intro h <;> simp [keyRow, h]

/-- The output slot `qi * max_blocks + b`. -/
def scoreOut (maxBlocks qi b : Nat) : Nat := qi * maxBlocks + b

/-- Queries' score rows never overlap. -/
theorem scoreOut_injective (mb q1 b1 q2 b2 : Nat) (h1 : b1 < mb) (h2 : b2 < mb) (he : scoreOut mb q1 b1 = scoreOut mb q2 b2) :
    q1 = q2 ∧ b1 = b2 := by
  simp only [scoreOut] at he
  rcases Nat.lt_trichotomy q1 q2 with h | h | h
  · have : (q1 + 1) * mb ≤ q2 * mb := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; omega
  · have : (q2 + 1) * mb ≤ q1 * mb := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Relu per head makes the pre-bias block score non-negative. -/
theorem relu_sum_nonneg (d0 d1 d2 d3 : Int) : 0 ≤ max d0 0 + max d1 0 + max d2 0 + max d3 0 := by omega

/-- The tail bonus applies only to the tail block of a non-aligned cache. -/
def bonus (nKv nBid b : Nat) : Bool := decide (b = nBid) && decide (nKv % R ≠ 0)

/-- An aligned cache gives no block the bonus. -/
theorem bonus_aligned (nKv nBid b : Nat) (h : nKv % R = 0) : bonus nKv nBid b = false := by simp [bonus, h]

-- § weights

/-- Cells in block `b`. -/
def weight (nKv nBid b : Nat) : Nat := if b < nBid then R else nKv - nBid * R

/-- A finite sum over `b < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- The completed blocks hold `4 n_bid` cells. -/
theorem sum_full_blocks (nKv nBid : Nat) (m : Nat) (hm : m ≤ nBid) : sumN (weight nKv nBid) m = m * R := by
  induction m with
  | zero => simp [sumN]
  | succ m ih => simp only [sumN, ih (by omega), weight, show (if m < nBid then R else nKv - nBid * R) = R from by simp; omega, Nat.add_mul, Nat.one_mul]

/-- The weights of blocks `0..n_bid` sum to `n_kv`: every cell is counted once. -/
theorem weights_sum (nKv : Nat) : sumN (weight nKv (nKv / R)) (nKv / R + 1) = nKv := by
  simp only [sumN]; rw [sum_full_blocks nKv (nKv / R) (nKv / R) (Nat.le_refl _)]
  simp only [weight, Nat.lt_irrefl, ite_false, R]; omega

/-- Every block has at most 4 cells. -/
theorem weight_le (nKv : Nat) (b : Nat) : weight nKv (nKv / R) b ≤ R := by
  simp only [weight, R]; by_cases hb : b < nKv / 4 <;> simp [hb] <;> omega

/-- `n_kv ≤ width` takes the identity path: every cell, ascending. -/
def identityPath (nKv width : Nat) : Option (List Nat) := if nKv ≤ width then some (List.range nKv) else none

/-- The identity path emits `0, 1, …, n_kv - 1`. -/
theorem identity_ascending (nKv width : Nat) (h : nKv ≤ width) :
    identityPath nKv width = some (List.range nKv) := by simp [identityPath, h]

-- § radix select

/-- A key splits into four 8-bit digits, the stages `shift = 24, 16, 8, 0`. -/
theorem key_digits (k : Nat) (h : k < 2^32) :
    k = (k / 2^24) * 2^24 + ((k / 2^16) % 256) * 2^16 + ((k / 2^8) % 256) * 2^8 + k % 256 ∧ k / 2^24 < 256 := by
  omega

/-- Fixing all four digits fixes the key: the final `prefix` is a single threshold key. -/
theorem digits_determine (k p : Nat) (hk : k < 2^32) (hp : p < 2^32) (h1 : k / 2^24 = p / 2^24)
    (h2 : (k / 2^16) % 256 = (p / 2^16) % 256) (h3 : (k / 2^8) % 256 = (p / 2^8) % 256) (h4 : k % 256 = p % 256) :
    k = p := by omega

/-- Thread 0's digit scan: from `d` down, stop at the first digit whose cumulative count reaches `width`. -/
def radixScan (hist : Nat → Nat) (width : Nat) : Nat → Nat → Nat × Nat
  | 0, cum => (0, cum)
  | d + 1, cum => if width ≤ cum + hist (d + 1) then (d + 1, cum) else radixScan hist width d (cum + hist (d + 1))

/-- The scan keeps `above < width` and stops at a digit that reaches `width` (or at digit 0). -/
theorem radixScan_spec (hist : Nat → Nat) (width d cum : Nat) (hc : cum < width) :
    (radixScan hist width d cum).2 < width ∧
    ((radixScan hist width d cum).1 = 0 ∨ width ≤ (radixScan hist width d cum).2 + hist (radixScan hist width d cum).1) := by
  induction d generalizing cum with
  | zero => simp [radixScan]; exact hc
  | succ d ih =>
    simp only [radixScan]
    split
    · exact ⟨hc, Or.inr (by assumption)⟩
    · exact ih _ (by omega)

/-- Every digit above the chosen one was skipped because adding it kept the count below `width`. -/
theorem radixScan_skipped (hist : Nat → Nat) (width d cum : Nat) :
    cum ≤ (radixScan hist width d cum).2 := by
  induction d generalizing cum with
  | zero => simp [radixScan]
  | succ d ih => simp only [radixScan]; split
                 · exact Nat.le_refl _
                 · have := ih (cum + hist (d + 1)); omega

-- § equal-cell budget

/-- A thread's equal-cell share: `clamp(budget - eq_before, 0, eq)`. -/
def myEq (bud before eq : Nat) : Nat := min eq (bud - before)

/-- The shares never exceed the thread's own equal cells (`my_eq ≤ eq`). -/
theorem myEq_le (bud before eq : Nat) : myEq bud before eq ≤ eq := Nat.min_le_left _ _

/-- With `eq_before` the exclusive prefix, the shares sum to `min(total_eq, budget)`: exactly the budget when it fits. -/
theorem myEq_sum (eq : Nat → Nat) (bud T : Nat) :
    sumN (fun t => myEq bud (sumN eq t) (eq t)) T = min (sumN eq T) bud := by
  induction T with
  | zero => simp [sumN]
  | succ T ih => simp only [sumN]; rw [ih]; simp only [myEq]; omega

-- § emitted ids

/-- The id of cell `c` of block `b`. -/
def cellId (b c : Nat) : Nat := b * R + c

/-- Emitted ids are below `n_kv`. -/
theorem cellId_lt (nKv b c : Nat) (hb : b ≤ nKv / R) (hc : c < weight nKv (nKv / R) b) : cellId b c < nKv := by
  simp only [cellId, weight, R] at *; by_cases h : b < nKv / 4 <;> simp [h] at hc <;> omega

/-- Emitted ids are distinct. -/
theorem cellId_injective (b1 c1 b2 c2 : Nat) (h1 : c1 < R) (h2 : c2 < R) (he : cellId b1 c1 = cellId b2 c2) :
    b1 = b2 ∧ c1 = c2 := by simp only [cellId, R] at *; omega

/-- The cap must hold the largest possible width; the launcher refuses otherwise. -/
def capOk (cap widthMax : Nat) : Bool := decide (widthMax ≤ cap)

/-- A width within the maximum always fits an accepted cap. -/
theorem cap_fits (cap widthMax w : Nat) (hc : capOk cap widthMax = true) (hw : w ≤ widthMax) : w ≤ cap := by
  simp [capOk] at hc; omega

end Strata.QsaSelect

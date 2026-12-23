/-!
# MODULE: qsa_block_radix_select
SOURCES: src/kernels/cuda/qsa_select.cu
The batched block-level QSA selection: one score per indexer block (`block_scores_kernel`) and an 8-bit radix
select over the blocks, weighted by how many cells each block holds (`block_topk_kernel`), which then
expands each chosen block to its cells.  This module proves that the weighted block counts are exactly the
cell counts the cell-level `topk_512` uses, that the digit scan finds the right digit, that the per-thread
equal budget sums to `min(c_eq, budget)`, and that the expansion writes in-range, distinct cells.

## Source semantics
* Fixed indexer geometry: `IDX_DIM = 128`, `IDX_HEADS = 4`, `R = 4`; anything else is refused.
* Block `b ≤ n_bid` is scored against `pooled[b]`, except `b = n_bid`, which uses the spare (`dead`) row;
  the tail gets `+1e9` iff `n_kv % 4 ≠ 0`.  Warps past `n_bid` or `max_blocks` return.
* `weight(b) = 4` for `b < n_bid` and `n_kv - 4 n_bid` for the tail; the weights sum to `n_kv`.
* `n_kv ≤ width` selects everything: the identity, ascending.
* The radix select fixes one 8-bit digit per round from the top; in each round the scan from digit 255 down
  stops at the largest digit `d` with `cum + hist[d] ≥ width`, where `cum` counts cells strictly above.
* Each thread takes `my_eq = clamp(budget - eq_before, 0, eq)` equal cells; these sum to `min(c_eq, budget)`.
* Block `b` expands to cells `4b + c`, `c < weight(b)`, which are distinct and `< n_kv`.

## Form template identifiers
R → `r`(4), weight → `weight`, n_bid → `nbid`, spare row → `dead`, block key row → `keyRow`,
digit histogram → `hist`, digit scan → `scan`, sum over skipped digits → `above`,
per-thread equal take → `takeEq`, expansion → `cellOf`.
-/

namespace Strata.QsaSelect

set_option linter.unusedSimpArgs false

-- § geometry and scoring

/-- Cells per block. -/
def r : Nat := 4

/-- The geometry the host accepts. -/
def geometryOk (idxDim idxHeads idxBlock : Nat) : Prop := idxDim = 128 ∧ idxHeads = 4 ∧ idxBlock = r

/-- Lane `l < 32` reads float4 `[4l, 4l+4)`, covering the 128 indexer dims once. -/
theorem lane_float4_cover (l j : Nat) (hl : l < 32) (hj : j < 4) :
    l * 4 + j < 128 ∧ (l * 4 + j) / 4 = l ∧ (l * 4 + j) % 4 = j := by omega

/-- Block index `bx*8 + warp` over `ceil(max_blocks/8)` CTAs covers every `b < max_blocks`. -/
theorem score_grid_cover (maxBlocks b : Nat) (hb : b < maxBlocks) :
    b / 8 < (maxBlocks + 7) / 8 ∧ b / 8 * 8 + b % 8 = b ∧ b % 8 < 8 := by omega

/-- The row a block is scored against: the spare row for the incomplete block `n_bid`. -/
def keyRow (pooled : Nat → List Int) (dead : List Int) (nbid b : Nat) : List Int :=
  if b = nbid then dead else pooled b

/-- The incomplete block always reads the spare row. -/
theorem keyRow_tail (pooled : Nat → List Int) (dead : List Int) (nbid : Nat) :
    keyRow pooled dead nbid nbid = dead := by simp [keyRow]

/-- A completed block reads its own pooled row. -/
theorem keyRow_full (pooled : Nat → List Int) (dead : List Int) (nbid b : Nat) (h : b < nbid) :
    keyRow pooled dead nbid b = pooled b := by simp [keyRow]; omega

/-- ReLU. -/
def relu (x : Int) : Int := max x 0

/-- Head-ordered ReLU sum of the four head dots. -/
def headSum (d0 d1 d2 d3 : Int) : Int := relu d0 + relu d1 + relu d2 + relu d3

/-- The unbiased block score is non-negative. -/
theorem headSum_nonneg (d0 d1 d2 d3 : Int) : 0 ≤ headSum d0 d1 d2 d3 := by unfold headSum relu; omega

/-- The output index `qi * max_blocks + b` is unique per (query, block). -/
theorem out_index_injective (mb q1 b1 q2 b2 : Nat) (h1 : b1 < mb) (h2 : b2 < mb)
    (e : q1 * mb + b1 = q2 * mb + b2) : q1 = q2 ∧ b1 = b2 := by
  have d1 : (q1 * mb + b1) / mb = q1 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h1]; simp
  have d2 : (q2 * mb + b2) / mb = q2 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h2]; simp
  have m1 : (q1 * mb + b1) % mb = b1 := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h1]
  have m2 : (q2 * mb + b2) % mb = b2 := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h2]
  rw [e] at d1 m1
  exact ⟨d1.symm.trans d2, m1.symm.trans m2⟩

-- § block weights

/-- Cells held by block `b`. -/
def weight (nkv nbid b : Nat) : Nat := if b < nbid then r else nkv - nbid * r

/-- The tail's weight is `n_kv % 4`. -/
theorem weight_tail (nkv : Nat) : weight nkv (nkv / r) (nkv / r) = nkv % r := by
  unfold weight r; simp; omega

/-- The `+1e9` tail bias fires iff the tail block holds a cell. -/
theorem tail_bias_iff (nkv : Nat) : nkv % r ≠ 0 ↔ 0 < weight nkv (nkv / r) (nkv / r) := by
  rw [weight_tail]; omega

/-- Sum of weights of blocks `0 .. m-1`. -/
def wsum (nkv nbid : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => wsum nkv nbid m + weight nkv nbid m

/-- Completed blocks hold `4` cells each. -/
theorem wsum_full (nkv nbid m : Nat) (h : m ≤ nbid) : wsum nkv nbid m = m * r := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [wsum, ih (by omega), weight, if_pos (show m < nbid by omega), Nat.add_mul]; simp

/-- THE WEIGHTS SUM TO `n_kv`: blocks `0 .. n_bid` (the last possibly empty) hold every cell once. -/
theorem weights_sum_nkv (nkv : Nat) : wsum nkv (nkv / r) (nkv / r + 1) = nkv := by
  simp only [wsum]; rw [wsum_full _ _ _ (Nat.le_refl _), weight_tail]
  unfold r; omega

/-- Expansion target of the `c`-th cell of block `b`. -/
def cellOf (b c : Nat) : Nat := b * r + c

/-- Every expanded cell is a real cell: `4b + c < n_kv` for `c < weight(b)`, `b ≤ n_bid`. -/
theorem cellOf_lt (nkv b c : Nat) (hb : b ≤ nkv / r) (hc : c < weight nkv (nkv / r) b) : cellOf b c < nkv := by
  unfold cellOf weight r at *
  split at hc
  · omega
  · have : b = nkv / 4 := by omega
    subst this; omega

/-- Expanded cells are distinct across (block, slot). -/
theorem cellOf_injective (b1 c1 b2 c2 : Nat) (h1 : c1 < r) (h2 : c2 < r) (e : cellOf b1 c1 = cellOf b2 c2) :
    b1 = b2 ∧ c1 = c2 := by
  unfold cellOf r at *; omega

/-- The expanded cell of block `b` really belongs to block `b` (`(4b + c) / 4 = b`). -/
theorem cellOf_block (b c : Nat) (h : c < r) : cellOf b c / r = b := by unfold cellOf r at *; omega

-- § weighted counts equal cell counts

/-- `#{ j < n | p j }`. -/
def cnt (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => cnt p n + (if p n then 1 else 0)

/-- Inside one block, the cell count adds `t` copies of the block's verdict. -/
theorem cnt_within_block (p : Nat → Bool) (m t : Nat) (ht : t ≤ r) :
    cnt (fun j => p (j / r)) (m * r + t) = cnt (fun j => p (j / r)) (m * r) + t * (if p m then 1 else 0) := by
  induction t with
  | zero => simp
  | succ t ih =>
    have hb : (m * r + t) / r = m := by unfold r at *; omega
    show cnt (fun j => p (j / r)) (m * r + t) + (if p ((m * r + t) / r) then 1 else 0) = _
    rw [ih (by omega), hb, Nat.succ_mul]; omega

/-- Over whole blocks, the cell count is `4 ×` the block count. -/
theorem cnt_full_blocks (p : Nat → Bool) (m : Nat) : cnt (fun j => p (j / r)) (m * r) = r * cnt p m := by
  induction m with
  | zero => simp [cnt]
  | succ m ih =>
    rw [Nat.succ_mul, cnt_within_block p m r (Nat.le_refl _), ih]
    simp only [cnt, Nat.mul_add] <;> split <;> simp

/-- BLOCK-WEIGHTED COUNTS ARE CELL COUNTS: for any per-block predicate (e.g. `key ≥ v` of the block score),
the cells it selects number `4 × (full blocks selected) + (n_kv % 4) × [tail selected]` — the exact weighted
histogram the radix select builds.  Hence it lands on the same threshold as the cell-level `topk_512`. -/
theorem cell_count_eq_weighted (p : Nat → Bool) (nkv : Nat) :
    cnt (fun j => p (j / r)) nkv = r * cnt p (nkv / r) + nkv % r * (if p (nkv / r) then 1 else 0) := by
  have e : nkv = nkv / r * r + nkv % r := by unfold r; omega
  conv => lhs; rw [e]
  rw [cnt_within_block p _ _ (by unfold r; omega), cnt_full_blocks]

/-- `n_kv ≤ width`: the selection is the identity `0, 1, .., n_kv - 1`, ascending. -/
def identitySel (nkv : Nat) : List Nat := List.range nkv

/-- The identity selection writes every cell once, in order. -/
theorem identity_sel_spec (nkv j : Nat) (hj : j < nkv) : (identitySel nkv)[j]? = some j := by
  simp [identitySel, hj]

-- § radix digits

/-- Digit `i` (8 bits) of a 32-bit key. -/
def digit (k shift : Nat) : Nat := k / 2 ^ shift % 256

/-- `(k >> shift) & 255` is the arithmetic digit. -/
theorem digit_bitwise (k shift : Nat) : (k >>> shift) &&& 255 = digit k shift := by
  rw [Nat.shiftRight_eq_div_pow]
  have := Nat.and_two_pow_sub_one_eq_mod (k / 2 ^ shift) 8
  simpa [digit] using this

/-- The four rounds (shift 24, 16, 8, 0) see four digits that recompose the key. -/
theorem digits_recompose (k : Nat) (hk : k < 2 ^ 32) :
    k = digit k 24 * 2 ^ 24 + digit k 16 * 2 ^ 16 + digit k 8 * 2 ^ 8 + digit k 0 := by
  unfold digit; simp only [Nat.reducePow] at *; omega

/-- Keys compare as their digit strings: the high digit decides first. -/
theorem digit_order (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) (h : digit a 24 < digit b 24) : a < b := by
  unfold digit at h; simp only [Nat.reducePow] at *; omega

-- § the digit scan

/-- Histogram mass on digits `d+1 .. top`. -/
def above (h : Nat → Nat) (d : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => if d < t + 1 then above h d t + h (t + 1) else 0

/-- No mass above the top. -/
theorem above_self (h : Nat → Nat) : ∀ d t, t ≤ d → above h d t = 0 := by
  intro d t ht
  induction t with
  | zero => rfl
  | succ t ih => simp only [above]; rw [if_neg (by omega)]

/-- The scan: from digit `top` down, stop at the first digit whose mass reaches `width`; digit 0 is the
fallback (the kernel's `for (; d > 0; --d)`). -/
def scan (h : Nat → Nat) (width : Nat) : Nat → Nat → Nat × Nat
  | 0, cum => (0, cum)
  | d + 1, cum => if width ≤ cum + h (d + 1) then (d + 1, cum) else scan h width d (cum + h (d + 1))

/-- The scan's result: `cum'` is the starting `cum` plus the mass strictly above the chosen digit, the chosen
digit reaches `width` (or is the fallback 0), and if the start was below `width` so is `cum'` — every skipped
digit was too small.  So `thr`'s digit is the largest `d` with `count(> d) < width ≤ count(≥ d)`. -/
theorem scan_spec (h : Nat → Nat) (width : Nat) : ∀ top cum,
    let res := scan h width top cum
    res.1 ≤ top ∧ res.2 = cum + above h res.1 top ∧ (res.1 = 0 ∨ width ≤ res.2 + h res.1) ∧
    (cum < width → res.2 < width) := by
  intro top
  induction top with
  | zero => intro cum; simp [scan, above]
  | succ t ih =>
    intro cum
    simp only [scan]
    split
    · rename_i hw
      simp only
      refine ⟨Nat.le_refl _, by rw [above_self h _ _ (Nat.le_refl _)]; simp, Or.inr hw, fun _ => ?_⟩
      exact ‹cum < width›
    · rename_i hw
      obtain ⟨a, b, c, d⟩ := ih (cum + h (t + 1))
      refine ⟨by omega, ?_, c, fun hc => d (by omega)⟩
      rw [b]; simp only [above]; rw [if_pos (by omega)]; omega

-- § the equal budget across threads

/-- Thread-by-thread equal take: each thread takes `min(eq, budget - eq_before)` (truncated at 0). -/
def takeEq : Nat → List Nat → Nat
  | _, [] => 0
  | B, e :: es => min e B + takeEq (B - e) es

/-- Sum of per-thread equal counts. -/
def total : List Nat → Nat
  | [] => 0
  | e :: es => e + total es

/-- THE CLAMPED TAKES SUM TO `min(c_eq, budget)`: exactly the budgeted number of equal cells is emitted,
lowest index first. -/
theorem takeEq_total (es : List Nat) : ∀ B, takeEq B es = min (total es) B := by
  induction es with
  | nil => intro B; simp [takeEq, total]
  | cons e es ih => intro B; simp only [takeEq, total, ih]; omega

/-- Strictly-above cells never exceed the width at the threshold, so the budget is the exact remainder. -/
theorem budget_exact (above eqTotal width : Nat) (h1 : above < width) (h2 : width ≤ above + eqTotal) :
    above + min eqTotal (width - above) = width := by omega

end Strata.QsaSelect

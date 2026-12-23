/-!
# MODULE: sampler_chain
SOURCES: src/kernels/cuda/sampler.cu
The token sampler: the greedy argmax (one block per token over the vocabulary) and the sampled chain
top-k → top-p → temperature → penalties → softmax pick with a Philox uniform.  This module proves the penalty
rule's direction, the presence penalty's boolean nature, the history window, the greedy tie rule and its
invariance under temperature (and the temperature-0 bug it fixes), the chain-independence of greedy, the
top-k/top-p bounds, the pick's range, the Philox output range and counter split, the launch covers, and that
the ORDER of temperature and penalties changes the distribution.

## Source semantics
* Penalty (only for `count > 0`): `logit *= repeat` if `logit ≤ 0`, else `logit /= repeat`; then
  `logit -= count * freq + [count > 0] * present`.  Dividing unconditionally would RAISE negative logits.
* The penalty window is the TAIL of the history: `hlen = clamp(min(last_n, len), 0)`, start `len - hlen`.
* Greedy: argmax of the penalised logits by an ascending strict-`>` scan (lowest index wins ties); the block
  reduction uses the same total order; a `-inf` tie leaves the sentinel and answers 0.  Temperature must NOT
  be applied (at `T = 0` it zeroes every logit and the argmax becomes token 0); positive scaling cannot change
  the argmax anyway, and no filter removes the maximum, so greedy is independent of the chain.
* Sampled: `k = min(top_k, 64)` passes of a max scan; top-p keeps the shortest prefix with mass `≥ p`, at
  least `min(min_keep, n_keep)`; then temperature, penalties, softmax and an inverse-CDF pick with default
  the last survivor.
* Philox 4x32-10: `uniform = (c0 >> 8) * 2^-24 ∈ [0, 1)`; stream position `counter + t` per token.

## Form template identifiers
apply_penalties → `applyPen`, history window → `winStart`/`winLen`, greedy scan → `best`,
reduction step → `combine`, top-k width → `kEff`, top-p cut → `topPCut`, pick → `pickIdx`,
Philox output → `uniformNum`, __umulhi split → `mulHi`/`mulLo`.
-/

namespace Strata.Sampler

set_option linter.unusedSimpArgs false

-- § penalties

/-- `apply_penalties` (logits in fixed point; `/` is integer division by a positive repeat penalty). -/
def applyPen (l : Int) (count : Nat) (rep freq pres : Int) : Int :=
  if count = 0 then l else (if l ≤ 0 then l * rep else l / rep) - ((count : Int) * freq + pres)

/-- An unseen token is untouched. -/
theorem applyPen_unseen (l rep freq pres : Int) : applyPen l 0 rep freq pres = l := by simp [applyPen]

/-- THE PENALTY NEVER RAISES A LOGIT (for `repeat ≥ 1`, `freq, present ≥ 0`): multiplying a non-positive
logit and dividing a positive one both move it down. -/
theorem applyPen_le (l : Int) (count : Nat) (rep freq pres : Int) (hr : 1 ≤ rep) (hf : 0 ≤ freq)
    (hp : 0 ≤ pres) : applyPen l count rep freq pres ≤ l := by
  unfold applyPen
  split
  · exact Int.le_refl _
  · have hc : 0 ≤ (count : Int) * freq := Int.mul_nonneg (Int.natCast_nonneg _) hf
    split
    · rename_i hl
      have : l * rep ≤ l * 1 := Int.mul_le_mul_of_nonpos_left hl hr
      omega
    · rename_i hl
      have : l / rep ≤ l := Int.ediv_le_self rep (by omega)
      omega

/-- Dividing unconditionally INVERTS the penalty on negative logits: `-6 / 2 = -3 > -6`. -/
theorem divide_inverts_negative : (-6 : Int) / 2 > -6 := by decide

/-- The presence penalty is a BOOLEAN: with no frequency penalty, one occurrence and five are penalised alike. -/
theorem presence_is_boolean (l rep pres : Int) (c1 c2 : Nat) (h1 : 0 < c1) (h2 : 0 < c2) :
    applyPen l c1 rep 0 pres = applyPen l c2 rep 0 pres := by
  have a : c1 ≠ 0 := by omega
  have b : c2 ≠ 0 := by omega
  simp only [applyPen, a, b, if_false, Int.mul_zero, Int.zero_add]

/-- The frequency penalty scales with the count. -/
theorem frequency_scales (l rep freq : Int) (c : Nat) (hc : 0 < c) :
    applyPen l c rep freq 0 = (if l ≤ 0 then l * rep else l / rep) - (c : Int) * freq := by
  unfold applyPen; rw [if_neg (by omega)]; simp

-- § the history window

/-- Window length: `min(last_n, len)`, clipped at 0. -/
def winLen (lastN : Int) (len : Nat) : Nat := (max (min lastN (len : Int)) 0).toNat

/-- Window start: `len - hlen`. -/
def winStart (lastN : Int) (len : Nat) : Nat := len - winLen lastN len

/-- The window is the TAIL of the history: it ends at `len` and is never longer than the history. -/
theorem window_is_tail (lastN : Int) (len : Nat) :
    winLen lastN len ≤ len ∧ winStart lastN len + winLen lastN len = len := by
  unfold winStart winLen; omega

/-- A non-positive `last_n` gives an empty window. -/
theorem window_empty (lastN : Int) (len : Nat) (h : lastN ≤ 0) : winLen lastN len = 0 := by
  unfold winLen; omega

/-- `history_count`: occurrences of `v` in the window. -/
def historyCount (h : List Nat) (v : Nat) : Nat := (h.filter (· == v)).length

/-- A count never exceeds the window length. -/
theorem historyCount_le (h : List Nat) (v : Nat) : historyCount h v ≤ h.length := by
  unfold historyCount; exact List.length_filter_le _ _

-- § greedy

/-- The serial greedy scan over indices `0 .. n`: replace only on a strictly larger value. -/
def best (f : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => if f (n + 1) > f (best f n) then n + 1 else best f n

/-- The scan's answer is a visited index. -/
theorem best_le (f : Nat → Int) (n : Nat) : best f n ≤ n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => simp only [best]; split <;> omega

/-- The answer is a maximum over `0 .. n`. -/
theorem best_max (f : Nat → Int) (n : Nat) : ∀ v, v ≤ n → f v ≤ f (best f n) := by
  induction n with
  | zero => intro v hv; have : v = 0 := by omega
            subst this; exact Int.le_refl _
  | succ n ih =>
    intro v hv
    simp only [best]
    split
    · rename_i h
      rcases Nat.lt_or_ge v (n + 1) with h' | h'
      · have := ih v (by omega); omega
      · have : v = n + 1 := by omega
        subst this; exact Int.le_refl _
    · rename_i h
      rcases Nat.lt_or_ge v (n + 1) with h' | h'
      · exact ih v (by omega)
      · have : v = n + 1 := by omega
        subst this; omega

/-- THE TIE RULE: every index before the answer is strictly smaller, so the LOWEST maximal index wins. -/
theorem best_lowest (f : Nat → Int) (n : Nat) : ∀ v, v < best f n → f v < f (best f n) := by
  induction n with
  | zero => intro v hv; simp [best] at hv
  | succ n ih =>
    intro v hv
    simp only [best] at hv ⊢
    split at hv
    · rename_i h
      rw [if_pos h]
      have := best_max f n v (by omega); omega
    · rename_i h
      rw [if_neg h]; exact ih v hv

/-- Positive scaling (temperature `> 0`) cannot change the argmax: the scan sees the same comparisons. -/
theorem best_scale (f : Nat → Int) (c : Int) (hc : 0 < c) (n : Nat) : best (fun v => f v * c) n = best f n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [best, ih]
    have : f (n + 1) * c > f (best f n) * c ↔ f (n + 1) > f (best f n) := Int.mul_lt_mul_right hc
    by_cases h : f (n + 1) > f (best f n)
    · rw [if_pos (this.2 h), if_pos h]
    · rw [if_neg (fun h' => h (this.1 h')), if_neg h]

/-- THE TEMPERATURE-0 BUG: multiplying by `inv_t = 0` makes every logit 0 and the scan answers token 0,
whatever the model predicted. -/
theorem zero_temperature_bug (f : Nat → Int) (n : Nat) : best (fun v => f v * 0) n = 0 := by
  have : (fun v => f v * 0) = (fun _ => (0 : Int)) := by funext v; simp
  rw [this]
  induction n with
  | zero => rfl
  | succ n ih => simp [best, ih]

/-- A reduction candidate: (value, index). -/
structure Cand where
  val : Int
  idx : Nat

/-- The block reduction step: larger value, ties to the smaller index. -/
def combine (b o : Cand) : Cand := if o.val > b.val ∨ (o.val = b.val ∧ o.idx < b.idx) then o else b

/-- The strided per-thread scan with strict `>` agrees with the reduction step when the incoming index is
larger (indices visited ascending), so the block kernel keeps the serial tie rule. -/
theorem strided_scan_tie (b o : Cand) (hasc : b.idx < o.idx) : (if o.val > b.val then o else b) = combine b o := by
  unfold combine; split <;> split <;> first | rfl | omega

/-- The `n_vocab` sentinel answers token 0 (the serial version's answer for an all-`-inf` row). -/
def finalToken (nVocab wi : Nat) : Nat := if wi < nVocab then wi else 0

/-- A real winner is reported as itself; the sentinel as 0. -/
theorem finalToken_spec (nVocab wi : Nat) :
    (wi < nVocab → finalToken nVocab wi = wi) ∧ finalToken nVocab nVocab = 0 := by
  unfold finalToken; constructor
  · intro h; rw [if_pos h]
  · simp

-- § greedy is chain-independent

/-- The first top-k pass (`best < 0 || l[v] > bv`, ascending) is the greedy scan: its survivor dominates every
token and is the lowest such index — the global argmax — so top-k keeps it. -/
theorem first_pass_is_argmax (f : Nat → Int) (n : Nat) :
    best f n ≤ n ∧ (∀ v, v ≤ n → f v ≤ f (best f n)) ∧ (∀ v, v < best f n → f v < f (best f n)) :=
  ⟨best_le f n, best_max f n, best_lowest f n⟩

/-- `k = min(top_k, 64)` for a positive `top_k`: never more than the 64 register slots. -/
def kEff (topK : Int) : Nat := (min topK 64).toNat

/-- The pass count fits the `keep_ids[64]` arrays and is positive for a positive `top_k`. -/
theorem kEff_bounds (topK : Int) (h : 0 < topK) : 1 ≤ kEff topK ∧ kEff topK ≤ 64 := by unfold kEff; omega

/-- Raw top-p cut: one past the first prefix whose cumulative mass reaches `p`, else every survivor. -/
def rawCut (cum : List Nat) (p : Nat) : Nat :=
  match cum.findIdx? (fun c => decide (p ≤ c)) with
  | some i => i + 1
  | none => cum.length

/-- Top-p cut with the `min_keep` floor: at least `min(min_keep, n)`. -/
def topPCut (cum : List Nat) (p minKeep : Nat) : Nat :=
  if rawCut cum p < minKeep then min minKeep cum.length else rawCut cum p

/-- The raw cut never exceeds the survivors. -/
theorem raw_cut_le (cum : List Nat) (p : Nat) : rawCut cum p ≤ cum.length := by
  unfold rawCut
  cases hf : cum.findIdx? (fun c => decide (p ≤ c)) with
  | some i => have := (List.findIdx?_eq_some_iff_findIdx_eq.1 hf).1; simp only; omega
  | none => exact Nat.le_refl _

/-- The cut keeps between `min(min_keep, n)` and `n` survivors; with `min_keep ≥ 1` the top survivor (the
argmax) is always kept — "no filter can remove the maximum". -/
theorem topPCut_bounds (cum : List Nat) (p minKeep : Nat) :
    min minKeep cum.length ≤ topPCut cum p minKeep ∧ topPCut cum p minKeep ≤ cum.length := by
  have := raw_cut_le cum p
  unfold topPCut
  split <;> omega

-- § the pick

/-- Inverse-CDF pick over cumulative masses: the first `i` with `u < cum_i`, default the last survivor. -/
def pickIdx (cum : List Nat) (u : Nat) : Nat :=
  match cum.findIdx? (fun c => decide (u < c)) with
  | some i => i
  | none => cum.length - 1

/-- The pick is always a survivor index (for a non-empty keep set). -/
theorem pickIdx_lt (cum : List Nat) (u : Nat) (h : 0 < cum.length) : pickIdx cum u < cum.length := by
  unfold pickIdx
  split
  · rename_i i hi
    exact (List.findIdx?_eq_some_iff_findIdx_eq.1 hi).1
  · omega

/-- THE ORDER MATTERS: temperature then penalty differs from penalty then temperature (logit 4, repeat 2,
scale 3, presence 1): the chain's order is a different distribution from the intuitive one. -/
theorem order_matters : applyPen (4 * 3) 1 2 0 1 ≠ applyPen 4 1 2 0 1 * 3 := by decide

-- § Philox and launch

/-- `(c0 >> 8)` as a 24-bit integer. -/
def uniformNum (c0 : Nat) : Nat := c0 >>> 8

/-- The uniform numerator is `< 2^24`, so `uniform = num * 2^-24 < 1`: never rounds to 1.0. -/
theorem uniform_lt_one (c0 : Nat) (h : c0 < 2 ^ 32) : uniformNum c0 < 2 ^ 24 := by
  unfold uniformNum; rw [Nat.shiftRight_eq_div_pow]; simp only [Nat.reducePow] at *; omega

/-- `__umulhi`. -/
def mulHi (a c : Nat) : Nat := a * c / 2 ^ 32
/-- The low word. -/
def mulLo (a c : Nat) : Nat := a * c % 2 ^ 32

/-- The Philox round's hi/lo split loses nothing: `hi * 2^32 + lo = a * c`. -/
theorem mul_split (a c : Nat) : mulHi a c * 2 ^ 32 + mulLo a c = a * c := by
  unfold mulHi mulLo; rw [Nat.mul_comm]; exact Nat.div_add_mod _ _

/-- Counter-based: token `t` draws at `counter + t`, distinct per token, independent of draw order. -/
theorem counter_distinct (counter t1 t2 : Nat) (h : counter + t1 = counter + t2) : t1 = t2 := by omega

/-- The sampled launch `ceil(n/64)` blocks × 64 threads gives every token `t = 64 bx + tx` a thread. -/
theorem sampled_grid_cover (n t : Nat) (ht : t < n) : t / 64 < (n + 63) / 64 ∧ t / 64 * 64 + t % 64 = t := by
  omega

/-- The greedy launch has one block per token and 1,024 threads: 32 warps for the two-level reduction. -/
theorem greedy_block : 1024 / 32 = 32 ∧ 1024 % 32 = 0 := by decide

/-- Cost note: one thread over 248,320 logits was 3.11 ms ≈ 5.7% of a 54 ms token. -/
theorem greedy_cost_share : 311 * 1000 / 5400 = 57 := by decide

/-- The top-k cost note: 20 passes × 248,320 = 4,966,400 ≈ 5.0M comparisons. -/
theorem topk_cost : 20 * 248320 = 4966400 := by decide

end Strata.Sampler

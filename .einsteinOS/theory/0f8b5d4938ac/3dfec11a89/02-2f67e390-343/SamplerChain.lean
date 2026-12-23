/-!
# MODULE: sampler_chain
SOURCES: src/kernels/cuda/sampler.cu
The token sampler: a parallel greedy argmax kernel (one block per token over the vocabulary) and a
per-token sampled path that keeps the top-k on raw logits, cuts by top-p, scales by temperature,
applies llama.cpp's repeat/frequency/presence penalties, and draws with counter-based Philox.

## Source semantics
* Greedy = argmax of penalised logits, ties to the LOWEST index; the block reduction uses the same
  total order (larger value, then smaller index), so the reduction order cannot change the result.
* Temperature is never applied on the greedy path: at temperature 0, `inv_t = 0` would make every
  logit 0 and the argmax index 0.
* Repeat penalty multiplies non-positive logits and divides positive ones; presence is boolean.
* In the sampled path the truncation filters run on raw logits, then temperature, then penalties.
* The penalty window is the tail of the history; the uniform draw has 24 bits and is `< 1`.

## Form template identifiers
`apply_penalties` -> `penalize`; reduction step -> `better`; serial scan -> `scanStep`;
`philox_uniform` mantissa -> `mant24`; `top_k` clamp -> `clampK`; top-p cut -> `cutKeep`;
history window -> `window`; `sampler_greedy_kernel` stride -> `greedyElem`.
-/

namespace SamplerChain

-- § chain order

/-- The sampler stages. -/
inductive Stage | penalties | topK | topP | temperature | pick
deriving DecidableEq, Repr

/-- The order `sampler_kernel` executes: filters on raw logits, then temperature, then penalties. -/
def implemented : List Stage := [.topK, .topP, .temperature, .penalties, .pick]

/-- Temperature comes after both truncation filters. -/
theorem temperature_after_filters :
    implemented.idxOf .temperature > implemented.idxOf .topK ∧
    implemented.idxOf .temperature > implemented.idxOf .topP := by decide

/-- Penalties come after temperature (llama.cpp L381 vs L375). -/
theorem penalties_after_temperature : implemented.idxOf .penalties > implemented.idxOf .temperature := by
  decide

/-- The file header's diagram lists penalties FIRST; the code (and its prose) puts them after
temperature — the diagram and the implementation disagree. -/
theorem header_diagram_differs :
    [Stage.penalties, .topK, .topP, .temperature, .pick] ≠ implemented := by decide

-- § penalties (integer model: `r` the repeat penalty, logits in fixed point)

/-- `apply_penalties` with `logit <= 0 ? logit*r : logit/r`, then the frequency/presence terms. -/
def penalize (logit : Int) (count : Nat) (r freq pres : Int) : Int :=
  if count = 0 then logit
  else (if logit ≤ 0 then logit * r else logit / r) - (count * freq + (if count > 0 then 1 else 0) * pres)

/-- A token absent from the window is unchanged. -/
theorem penalize_absent (l r f p : Int) : penalize l 0 r f p = l := by simp [penalize]

/-- With `r ≥ 1` and non-negative frequency/presence, a penalty never raises a logit. -/
theorem penalize_le (l r f p : Int) (c : Nat) (hr : 1 ≤ r) (hf : 0 ≤ f) (hp : 0 ≤ p) :
    penalize l c r f p ≤ l := by
  unfold penalize
  split
  · exact Int.le_refl _
  · have hc : (0 : Int) ≤ c * f := Int.mul_nonneg (Int.natCast_nonneg c) hf
    split
    · have : l * r ≤ l := by
        have := Int.mul_le_mul_of_nonpos_left (by omega : l ≤ 0) hr; simpa using this
      have : (0 : Int) ≤ (if c > 0 then 1 else 0) * p := by split <;> simp [hp]
      omega
    · have : l / r ≤ l := Int.ediv_le_self r (by omega)
      have : (0 : Int) ≤ (if c > 0 then 1 else 0) * p := by split <;> simp [hp]
      omega

/-- Dividing unconditionally (the paper's reading) RAISES a negative logit: −10 / 2 = −5. -/
theorem naive_division_inverts : (-10 : Int) / 2 > -10 ∧ penalize (-10) 1 2 0 0 = -20 := by decide

/-- The presence term is boolean: it is the same for any count ≥ 1. -/
theorem presence_boolean (c c' : Nat) (hc : 0 < c) (hc' : 0 < c') (p : Int) :
    (if c > 0 then (1 : Int) else 0) * p = (if c' > 0 then (1 : Int) else 0) * p := by
  simp [hc, hc']

/-- The frequency term scales with the count. -/
theorem frequency_linear (c : Nat) (f : Int) : ((c + 1 : Nat) : Int) * f = c * f + f := by
  rw [Int.natCast_add, Int.add_mul]; simp

/-- Order matters: penalising after scaling differs from scaling after penalising
(`2*5 − 1 = 9` vs `2*(5 − 1) = 8`), so the chain's order is observable. -/
theorem order_observable : penalize (5 * 2) 1 1 1 0 ≠ penalize 5 1 1 1 0 * 2 := by decide

-- § history window

/-- `hlen = clamp(min(plen, history_len), 0)`, window starts at `history_len - hlen`. -/
def window (plen histLen : Int) : Int × Int :=
  let h := if plen < histLen then plen else histLen
  let h := if h < 0 then 0 else h
  (histLen - h, h)

/-- The window is the TAIL: it ends exactly at the end of the row. -/
theorem window_tail (plen hl : Int) (hhl : 0 ≤ hl) :
    (window plen hl).1 + (window plen hl).2 = hl ∧ 0 ≤ (window plen hl).1 ∧
    0 ≤ (window plen hl).2 ∧ (window plen hl).2 ≤ hl := by
  unfold window; dsimp only; split <;> split <;> omega

-- § greedy argmax

/-- The reduction step: take the larger value, on equality the smaller index. -/
def better (a b : Int × Nat) : Int × Nat := if b.1 > a.1 ∨ (b.1 = a.1 ∧ b.2 < a.2) then b else a

/-- The step is associative: the tree shape of the shuffle/shared reduction is irrelevant. -/
theorem better_assoc (a b c : Int × Nat) : better (better a b) c = better a (better b c) := by
  unfold better; grind

/-- On distinct indices the step is commutative: which lane holds which candidate is irrelevant. -/
theorem better_comm (a b : Int × Nat) (h : a.2 ≠ b.2) : better a b = better b a := by
  unfold better; grind

/-- The step is idempotent. -/
theorem better_idem (a : Int × Nat) : better a a = a := by unfold better; grind

/-- The step returns one of its inputs. -/
theorem better_mem (a b : Int × Nat) : better a b = a ∨ better a b = b := by unfold better; grind

/-- The serial scan step `if (s > bv)` over ascending `v` IS the reduction step, because the new
index is always the larger one — so the per-thread strided scan uses the same total order. -/
theorem scanStep (bv s : Int) (best v : Nat) (h : best < v) :
    (if s > bv then (s, v) else (bv, best)) = better (bv, best) (s, v) := by
  unfold better; grind

/-- The result dominates both inputs in the (value, then lower index) order. -/
theorem better_dominates (a b : Int × Nat) :
    (better a b).1 ≥ a.1 ∧ (better a b).1 ≥ b.1 ∧
    ((better a b).1 = b.1 → (better a b).2 ≤ b.2 ∨ (better a b).1 > b.1 ∨ better a b = b) := by
  unfold better; grind

/-- At temperature 0 the old `l[v] * inv_t` made every score 0: then the argmax is index 0,
whatever the model predicted — the recorded bug. -/
theorem all_zero_argmax_zero (best v : Nat) (h : best = 0) : better (0, best) (0, v) = (0, 0) := by
  unfold better; grind

/-- Scaling by a positive constant cannot reorder logits, so temperature never changes a greedy
choice and is not applied there. -/
theorem positive_scale_monotone (a b t : Int) (ht : 0 < t) : a < b ↔ a * t < b * t := by
  constructor
  · intro h; exact Int.mul_lt_mul_of_pos_right h ht
  · intro h; exact Int.lt_of_mul_lt_mul_right h (by omega)

/-- `n_vocab` as the "no candidate" index loses any tie to a real index. -/
theorem sentinel_loses (v : Int) (i n : Nat) (hi : i < n) : better (v, n) (v, i) = (v, i) ∧
    better (v, i) (v, n) = (v, i) := by unfold better; grind

/-- The output fallback `wi < n_vocab ? wi : 0` is always a valid token for a non-empty vocabulary. -/
theorem fallback_valid (wi n : Nat) (hn : 0 < n) : (if wi < n then wi else 0) < n := by split <;> omega

/-- `sampler_greedy_kernel`: thread `tid` of 1024 scans `v = tid + 1024*m`; every token once. -/
theorem greedyElem (v : Nat) : v = v % 1024 + 1024 * (v / 1024) ∧ v % 1024 < 1024 := by omega

/-- 1024 threads are 32 warps: the warp partials fit `sv[32]` and one final warp reduces them. -/
theorem greedy_warps : (1024 + 31) / 32 = 32 ∧ 32 ≤ 32 := by decide

-- § sampled path

/-- `k = top_k > 0 ? min(top_k, KMAX) : 0` with `KMAX = 64`. -/
def clampK (topK : Int) : Int := if topK > 0 then (if topK < 64 then topK else 64) else 0

/-- `k` never exceeds the fixed `keep_ids[64]` buffer. -/
theorem clampK_le (t : Int) : clampK t ≤ 64 ∧ 0 ≤ clampK t := by unfold clampK; (repeat' split) <;> omega

/-- `top_k <= 0` yields `k = 0`, the refused case (the sampled path requires 1..64). -/
theorem clampK_zero (t : Int) (h : t ≤ 0) : clampK t = 0 := by unfold clampK; simp; omega

/-- The top-p cut after `min_keep`: `cut < min_keep ? min(min_keep, n_keep) : cut`. -/
def cutKeep (cut minKeep nKeep : Nat) : Nat :=
  if cut < minKeep then (if minKeep < nKeep then minKeep else nKeep) else cut

/-- The cut keeps at most `n_keep` and at least `min(min_keep, n_keep)` survivors. -/
theorem cutKeep_bounds (cut mk n : Nat) (hc : cut ≤ n) :
    cutKeep cut mk n ≤ n ∧ min mk n ≤ cutKeep cut mk n := by
  unfold cutKeep; (repeat' split) <;> omega

/-- `top_p` keeps a prefix that contains the top survivor (`cut ≥ 1`), so it never removes the maximum. -/
theorem top_p_keeps_max (cut mk n : Nat) (hc1 : 1 ≤ cut) (hc : cut ≤ n) : 1 ≤ cutKeep cut mk n := by
  unfold cutKeep; (repeat' split) <;> omega

/-- The pick's default `keep_ids[n_keep-1]` is a survivor index. -/
theorem pick_default (n : Nat) (h : 1 ≤ n) : n - 1 < n := by omega

/-- Selection pass: scanning `v` and skipping `taken`, the chosen index is never already taken. -/
def selectMax (l : List Int) (taken : List Nat) : Nat → Option (Nat × Int) → Option (Nat × Int)
  | 0, acc => acc
  | n + 1, acc =>
    let v := l.length - (n + 1)
    let x := l.getD v 0
    let acc' := if v ∈ taken then acc else
      match acc with
      | none => some (v, x)
      | some (b, bv) => if x > bv then some (v, x) else some (b, bv)
    selectMax l taken n acc'

/-- Each top-k pass picks an index not picked before, so the k survivors are distinct. -/
theorem selectMax_fresh (l : List Int) (taken : List Nat) (n : Nat) (acc : Option (Nat × Int))
    (hacc : ∀ p ∈ acc, p.1 ∉ taken) : ∀ p ∈ selectMax l taken n acc, p.1 ∉ taken := by
  induction n generalizing acc with
  | zero => simpa [selectMax] using hacc
  | succ n ih =>
    simp only [selectMax]
    apply ih
    intro p hp
    by_cases hv : l.length - (n + 1) ∈ taken
    · simp only [hv, ite_true] at hp; exact hacc p hp
    · simp only [hv, ite_false] at hp
      cases acc with
      | none => simp at hp; subst hp; exact hv
      | some q =>
        simp only at hp
        split at hp
        · simp at hp; subst hp; exact hv
        · simp at hp; subst hp; exact hacc q rfl

-- § Philox draw

/-- `c0 >> 8`: the 24-bit mantissa of the draw. -/
def mant24 (c0 : Nat) : Nat := c0 >>> 8

/-- For a 32-bit word the mantissa is below `2^24`, so `u = m * 2^-24 < 1` (never rounds to 1.0). -/
theorem mant24_lt (c0 : Nat) (h : c0 < 2^32) : mant24 c0 < 16777216 := by
  unfold mant24; rw [Nat.shiftRight_eq_div_pow]; omega

/-- The counter of token `t` is `counter + t`: different tokens of a batch draw from different
counters, so the stream is a function of (seed, position). -/
theorem counter_distinct (c t t' : Nat) (h : c + t = c + t') : t = t' := by omega

/-- The 64-bit counter splits into the two 32-bit Philox words and is recovered from them. -/
theorem counter_split (c : Nat) : c % 2^32 + 2^32 * (c / 2^32) = c := by omega

-- § launches

/-- Greedy: one block per token. Sampled: `(n_tokens + 63)/64` blocks of 64, one thread per token. -/
theorem sampled_grid (n t : Nat) (h : t < n) : t / 64 < (n + 64 - 1) / 64 := by omega

/-- A non-zero `penalty_last_n` without a history is refused before launch. -/
def penaltyOk (lastN : Int) (hasHistory : Bool) (histLen : Int) : Bool :=
  !(lastN > 0 && (!hasHistory || histLen ≤ 0))

/-- The refusal fires exactly when penalties are requested without a usable history. -/
theorem penalty_refusal : penaltyOk 4 false 0 = false ∧ penaltyOk 4 true 8 = true ∧ penaltyOk 0 false 0 = true := by
  decide

end SamplerChain

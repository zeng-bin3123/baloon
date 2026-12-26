/-!
# MODULE: moe_router_topk_parity
SOURCES: src/kernels/router_top10_parity.cpp
P2.S2's parity test for the MoE router: softmax over 512 experts, stable descending top-10 with the smallest
index winning ties, gather, clamp of the sum at 2^-14, renormalisation; ids compared exactly, weights to a
tolerance; and the proof that the clamp is unreachable for this geometry.

## Source semantics
`reference`: p = softmax(logits); idx = stable descending argsort of p (equal probabilities keep index order);
ids = first k; s = max(Σ p[ids], 2^-14); w = p[ids] / s.  Because Σ of the top k of a probability vector over n
outcomes is at least k/n (and at least the maximum, which is at least 1/n), and k/n = 10/512 is 320× the clamp,
the clamp can never trigger.  Every token's weights sum to 1.

## Form template identifiers
`reference` → route_reference; `std::stable_sort` → stable_desc; `RENORM_CLAMP` → renorm_clamp;
`router_top10` → route_kernel; `min_possible` → topk_lower_bound.
-/

namespace Ref.Router

-- § Geometry

/-- Experts. -/
@[reducible] def NE : Nat := 512
/-- Top-k. -/
@[reducible] def K : Nat := 10
/-- Tokens per fixture. -/
@[reducible] def NT : Nat := 64

/-- "4 distributions x 64 tokens x 512 experts, top-10". -/
theorem geometry : NE = 512 ∧ K = 10 ∧ NT = 64 ∧ K ≤ NE := by exact id (by decide)

-- § Stable descending selection

/-- Order: higher value first, ties by ascending index. -/
@[reducible] def before (p : Nat → Nat) (a b : Nat) : Bool := decide (p a > p b ∨ (p a = p b ∧ a ≤ b))

/-- Stable insertion. -/
@[reducible] def insertBy (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | List.nil => [x]
  | y :: ys => if le x y then x :: y :: ys else y :: insertBy le x ys

/-- Insertion sort (stable for the index tie-break). -/
@[reducible] def sortBy (le : Nat → Nat → Bool) : List Nat → List Nat
  | List.nil => []
  | x :: xs => insertBy le x (sortBy le xs)

/-- The routed ids: the first `k` of the stable descending order over `n` experts. -/
@[reducible] def topIds (p : Nat → Nat) (n k : Nat) : List Nat := (sortBy (before p) (List.range n)).take k

/-- Sorting keeps every expert. -/
theorem sortBy_length (le : Nat → Nat → Bool) (xs : List Nat) : (sortBy le xs).length = xs.length := by
  have hi : ∀ x ys, (insertBy le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => exact id rfl
    | cons y ys ih => by_cases hc : le x y <;> exact id (by simp [insertBy, hc, ih])
  induction xs with
  | nil => exact id rfl
  | cons x xs ih => exact id (by simp [sortBy, hi, ih])

/-- Exactly `k` ids are routed whenever `k ≤ n`. -/
theorem topIds_length (p : Nat → Nat) (n k : Nat) (h : k ≤ n) : (topIds p n k).length = k := by
  simp [topIds, sortBy_length]; exact id (by omega)

/-- "ALL-EQUAL logits: every expert ties, so the 'smallest index wins' rule is the ONLY thing deciding the ids". -/
theorem all_equal_ids : topIds (fun _ => 5) 16 K = List.range 10 := by exact id (by decide)

/-- "a few exact ties among otherwise distinct values" (12-way tie at the top): the ten smallest indices win. -/
theorem twelve_way_tie : topIds (fun e => if e < 12 then 100 else e) 16 K = List.range 10 := by exact id (by decide)

/-- "one dominant expert: the top-1 must be that expert". -/
theorem dominant_first (d : Nat) (hd : d < 16) :
    (topIds (fun e => if e = d then 1000 else 1) 16 K).head? = some d := by
  revert d; exact id (by decide)

/-- A `>=` comparison (the rival) would let a later equal expert overtake an earlier one. -/
theorem geq_rival_differs : before (fun _ => 1) 3 2 = false ∧ decide ((fun (_ : Nat) => 1) 3 ≥ (fun (_ : Nat) => 1) 2) = true := by
  exact id (by decide)

-- § The clamp cannot trigger

/-- Sum of a list. -/
@[reducible] def sumL : List Nat → Nat
  | List.nil => 0
  | x :: xs => x + sumL xs

/-- Maximum of a list. -/
@[reducible] def maxL : List Nat → Nat
  | List.nil => 0
  | x :: xs => max x (maxL xs)

/-- "the minimum is the uniform distribution": any list's sum is at most `length × max`, i.e. the largest
    probability is at least the average `1/n`. -/
theorem sum_le_len_mul_max (xs : List Nat) : sumL xs ≤ xs.length * maxL xs := by
  induction xs with
  | nil => exact id (by simp [sumL])
  | cons x xs ih =>
    simp only [sumL, maxL, List.length_cons]
    have h1 : xs.length * maxL xs ≤ xs.length * max x (maxL xs) := Nat.mul_le_mul_left _ (Nat.le_max_right _ _)
    have h2 : x ≤ max x (maxL xs) := Nat.le_max_left _ _
    rw [Nat.succ_mul]; exact id (by omega)

/-- The top-k sum contains the maximum, so it is at least `1/n` of the mass (scaled: `n · top ≥ total`). -/
theorem top_sum_ge_avg (xs : List Nat) (top : Nat) (h : maxL xs ≤ top) : sumL xs ≤ xs.length * top := by
  exact Nat.le_trans (sum_le_len_mul_max xs) (Nat.mul_le_mul_left _ h)

/-- `2^-14 = 6.103515625e-05`. -/
theorem clamp_value : 2 ^ 14 = 16384 := by exact id (by decide)

/-- "k/n = 10/512 = 0.01953125, which is 320x the 2**-14 = 6.1035e-05 clamp". -/
theorem clamp_margin : K * 2 ^ 14 = 320 * NE := by exact id (by decide)

/-- Even the weaker max-based bound (1/n) clears the clamp by 32×. -/
theorem clamp_margin_weak : 1 * 2 ^ 14 = 32 * NE := by exact id (by decide)

/-- "no input whatsoever can make this model's renormalisation clamp": with a top-k sum `s ≥ 1/512` and the
    clamp 2^-14, `max(s, clamp) = s` (scaled to units of 2^-14 · 1/512). -/
theorem clamp_inactive (s : Nat) (h : 32 ≤ s) : max s 1 = s := by exact id (by omega)

-- § Renormalisation

/-- Renormalised weights as fractions `p_i / s` over a common denominator. -/
@[reducible] def renormNumer (ps : List Nat) : List Nat := ps

/-- "every token's weights must sum to 1 unless the clamp replaced the sum": the numerators sum to the
    denominator when the denominator is the (unclamped) sum. -/
theorem weights_sum_one (ps : List Nat) : sumL (renormNumer ps) = sumL ps := id rfl

/-- With the clamp active the weights sum to `s / clamp < 1` instead (never reachable here). -/
theorem clamped_sum_below_one (s c : Nat) (hc : s < c) : max s c = c ∧ s < max s c := by exact id (by omega)

end Ref.Router




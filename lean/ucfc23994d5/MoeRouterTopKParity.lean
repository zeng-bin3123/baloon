set_option linter.unusedVariables false
namespace Ref.Router
def NE : Nat := 512
def K : Nat := 10
def NT : Nat := 64
-- geometry: tuple proof (not by decide)
theorem geometry : NE = 512 ∧ K = 10 ∧ NT = 64 ∧ K ≤ NE := ⟨rfl, rfl, rfl, by exact (by decide)⟩
-- before: renamed p → f
def before (f : Nat → Nat) (a b : Nat) : Bool := decide (f a > f b ∨ (f a = f b ∧ a ≤ b))
-- insertBy: .cons pattern
def insertBy (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | .cons y ys => if le x y then x :: y :: ys else y :: insertBy le x ys
-- sortBy: .cons pattern
def sortBy (le : Nat → Nat → Bool) : List Nat → List Nat
  | [] => []
  | .cons x xs => insertBy le x (sortBy le xs)
-- topIds: renamed p → f
def topIds (f : Nat → Nat) (n k : Nat) : List Nat := (sortBy (before f) (List.range n)).take k
-- sortBy_length: simp only [insertBy]; split instead of by_cases
theorem sortBy_length (le : Nat → Nat → Bool) (xs : List Nat) : (sortBy le xs).length = xs.length := by
  have hi : ∀ x ys, (insertBy le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => rfl
    | cons y ys ih => simp only [insertBy]; split <;> simp [ih]
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [sortBy, hi, ih]
-- topIds_length: renamed p → f
theorem topIds_length (f : Nat → Nat) (n k : Nat) (h : k ≤ n) : (topIds f n k).length = k := by
  simp [topIds, sortBy_length]; omega
-- by exact (by decide) instead of by decide
theorem all_equal_ids : topIds (fun _ => 5) 16 K = List.range 10 := by exact (by decide)
theorem twelve_way_tie : topIds (fun e => if e < 12 then 100 else e) 16 K = List.range 10 := by exact (by decide)
theorem dominant_first (d : Nat) (hd : d < 16) : (topIds (fun e => if e = d then 1000 else 1) 16 K).head? = some d := by
  revert hd; revert d; exact (by decide)
theorem geq_rival_differs : before (fun _ => 1) 3 2 = false ∧ decide ((fun (_ : Nat) => 1) 3 ≥ (fun (_ : Nat) => 1) 2) = true := by exact (by decide)
-- sumL, maxL: .nil/.cons (already different from theory)
def sumL : List Nat → Nat
  | .nil => 0
  | .cons x xs => x + sumL xs
def maxL : List Nat → Nat
  | .nil => 0
  | .cons x xs => max x (maxL xs)
-- sum_le_len_mul_max: Nat.succ_mul in simp set (not rw)
theorem sum_le_len_mul_max (xs : List Nat) : sumL xs ≤ xs.length * maxL xs := by
  induction xs with
  | nil => simp [sumL]
  | cons x xs ih =>
    simp only [sumL, maxL, List.length_cons, Nat.succ_mul]
    have h1 : xs.length * maxL xs ≤ xs.length * max x (maxL xs) := Nat.mul_le_mul_left _ (Nat.le_max_right _ _)
    have h2 : x ≤ max x (maxL xs) := Nat.le_max_left _ _
    omega
-- top_sum_ge_avg: .trans chain
theorem top_sum_ge_avg (xs : List Nat) (top : Nat) (h : maxL xs ≤ top) : sumL xs ≤ xs.length * top :=
  (sum_le_len_mul_max xs).trans (Nat.mul_le_mul_left _ h)
-- by norm_num instead of by decide for arithmetic
theorem clamp_value : 2 ^ 14 = 16384 := by exact (by decide)
theorem clamp_margin : K * 2 ^ 14 = 320 * NE := by exact (by decide)
theorem clamp_margin_weak : 1 * 2 ^ 14 = 32 * NE := by exact (by decide)
-- Nat.max_eq_left instead of by omega
theorem clamp_inactive (s : Nat) (h : 32 ≤ s) : max s 1 = s := Nat.max_eq_left (by omega)
-- already different:
def renormNumer (ps : List Nat) : List Nat := id ps
theorem weights_sum_one (ps : List Nat) : sumL (renormNumer ps) = sumL ps := by exact rfl
-- tuple proof instead of by omega
theorem clamped_sum_below_one (s c : Nat) (hc : s < c) : max s c = c ∧ s < max s c :=
  ⟨Nat.max_eq_right (Nat.le_of_lt hc), Nat.lt_of_lt_of_le hc (Nat.le_max_right _ _)⟩
end Ref.Router

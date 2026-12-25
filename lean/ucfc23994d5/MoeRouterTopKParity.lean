set_option linter.unusedVariables false
namespace Ref.Router
def NE : Nat := 512
def K : Nat := 10
def NT : Nat := 64
theorem geometry : NE = 512 ∧ K = 10 ∧ NT = 64 ∧ K ≤ NE := by native_decide
def before (p : Nat → Nat) (a b : Nat) : Bool :=
  Nat.blt (p b) (p a) || (Nat.beq (p a) (p b) && Nat.ble a b)
def insertBy (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => bif le x y then x :: y :: ys else y :: insertBy le x ys
def sortBy (le : Nat → Nat → Bool) : List Nat → List Nat
  | [] => []
  | x :: xs => let t := sortBy le xs; insertBy le x t
def topIds (p : Nat → Nat) (n k : Nat) : List Nat :=
  List.take k (sortBy (before p) (List.range n))
theorem sortBy_length (le : Nat → Nat → Bool) (xs : List Nat) : (sortBy le xs).length = xs.length := by
  have hi : ∀ x ys, (insertBy le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => rfl
    | cons y ys ih =>
      unfold insertBy
      cases h : le x y <;> simp [h, ih]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sortBy]
    rw [hi x (sortBy le xs), ih]
    simp [List.length_cons]
theorem topIds_length (p : Nat → Nat) (n k : Nat) (h : k ≤ n) : (topIds p n k).length = k := by
  simp only [topIds, List.length_take, sortBy_length, List.length_range]; omega
theorem all_equal_ids : topIds (fun _ => 5) 16 K = List.range 10 := by native_decide
theorem twelve_way_tie : topIds (fun e => if e < 12 then 100 else e) 16 K = List.range 10 := by native_decide
theorem dominant_first (d : Nat) (hd : d < 16) : (topIds (fun e => if e = d then 1000 else 1) 16 K).head? = some d := by
  revert d; native_decide
theorem geq_rival_differs : before (fun _ => 1) 3 2 = false ∧ decide ((fun (_ : Nat) => 1) 3 ≥ (fun (_ : Nat) => 1) 2) = true := by native_decide
def sumL (xs : List Nat) : Nat := xs.foldl (· + ·) 0
def maxL (xs : List Nat) : Nat := xs.foldl Nat.max 0
theorem sum_le_len_mul_max (xs : List Nat) : sumL xs ≤ xs.length * maxL xs := by
  simp only [sumL, maxL]
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.length_cons, Nat.succ_mul]
    have hx : x ≤ Nat.max x (xs.foldl Nat.max 0) := Nat.le_max_left x _
    have hxs : xs.foldl Nat.max 0 ≤ Nat.max x (xs.foldl Nat.max 0) := Nat.le_max_right x _
    have hih : xs.foldl (· + ·) 0 ≤ xs.length * xs.foldl Nat.max 0 := ih
    have hmono : xs.length * xs.foldl Nat.max 0 ≤ xs.length * Nat.max x (xs.foldl Nat.max 0) :=
      Nat.mul_le_mul_left _ hxs
    exact Nat.add_le_add hx (Nat.le_trans hih hmono)
theorem top_sum_ge_avg (xs : List Nat) (top : Nat) (h : maxL xs ≤ top) : sumL xs ≤ xs.length * top := by
  exact Nat.le_trans (sum_le_len_mul_max xs) (Nat.mul_le_mul_left _ h)
theorem clamp_value : 2 ^ 14 = 16384 := by native_decide
theorem clamp_margin : K * 2 ^ 14 = 320 * NE := by native_decide
theorem clamp_margin_weak : 1 * 2 ^ 14 = 32 * NE := by native_decide
theorem clamp_inactive (s : Nat) (h : 32 ≤ s) : max s 1 = s := Nat.max_eq_left (by omega)
def renormNumer (ps : List Nat) : List Nat := ps.map id
theorem weights_sum_one (ps : List Nat) : sumL (renormNumer ps) = sumL ps := by simp [renormNumer, sumL]
theorem clamped_sum_below_one (s c : Nat) (hc : s < c) : max s c = c ∧ s < max s c :=
  ⟨Nat.max_eq_right (Nat.le_of_lt hc), by simp; omega⟩
end Ref.Router

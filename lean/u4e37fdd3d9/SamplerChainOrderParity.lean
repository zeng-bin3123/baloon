/-! # MODULE: sampler_chain_order_parity — SOURCES: src/kernels/sampler_parity.cpp -/
namespace Ref.Sampler
def argmaxFrom : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv =>
    if bv < x then argmaxFrom xs (i + 1) i x else argmaxFrom xs (i + 1) best bv
def argmax (l : List Int) : Nat :=
  match l with | [] => 0 | x :: xs => argmaxFrom xs 1 0 x
theorem scale_preserves_order (c a b : Int) (hc : 0 < c) : (c * a > c * b) ↔ a > b := by
  constructor
  · intro h; exact Int.lt_of_mul_lt_mul_left h (le_of_lt hc)
  · intro h; exact Int.mul_lt_mul_of_pos_left h hc
theorem argmaxFrom_scale (c : Int) (hc : 0 < c) (xs : List Int) (i best : Nat) (bv : Int) :
    argmaxFrom (xs.map (c * ·)) i best (c * bv) = argmaxFrom xs i best bv := by
  induction xs generalizing i best bv with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons]
    show (if c * bv < c * x then argmaxFrom (xs.map (c * ·)) (i + 1) i (c * x)
          else argmaxFrom (xs.map (c * ·)) (i + 1) best (c * bv)) =
         (if bv < x then argmaxFrom xs (i + 1) i x else argmaxFrom xs (i + 1) best bv)
    by_cases h : bv < x
    · have hcx : c * bv < c * x := Int.mul_lt_mul_of_pos_left h hc
      rw [if_pos hcx, if_pos h, ih]
    · push_neg at h
      have hcx : ¬(c * bv < c * x) :=
        not_lt.mpr (Int.mul_le_mul_of_nonneg_left h (le_of_lt hc))
      rw [if_neg hcx, if_neg (not_lt.mpr h), ih]
theorem greedy_temperature_invariant (c : Int) (hc : 0 < c) (xs : List Int) :
    argmax (xs.map (c * ·)) = argmax xs := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    simp only [List.map_cons, argmax]
    exact argmaxFrom_scale c hc xs 1 0 x
def cutHalfAux (total : Nat) : List Nat → Nat → Nat → Nat
  | [], _, i => i
  | w :: ws, acc, i =>
    if total ≤ 2 * (acc + w) then i + 1 else cutHalfAux total ws (acc + w) (i + 1)
def cutHalf (ws : List Nat) (minKeep : Nat) : Nat :=
  Nat.max (cutHalfAux (ws.foldl (· + ·) 0) ws 0 0) (Nat.min minKeep ws.length)
theorem order_observable_at_cut :
    cutHalf [12, 8, 8, 8, 8] 1 = 3 ∧ cutHalf [144, 64, 64, 64, 64] 1 = 2 := by
  simp only [cutHalf, cutHalfAux]; decide
theorem cut_keeps_leader (ws : List Nat) (hne : ws ≠ []) : 1 ≤ cutHalf ws 1 := by
  cases ws with
  | nil => exact absurd rfl hne
  | cons w ws =>
    simp only [cutHalf]
    have hmin : Nat.min 1 (w :: ws).length = 1 := Nat.min_eq_left (by simp)
    simp only [hmin]; exact Nat.le_max_right _ _
theorem cutAux_le (total : Nat) (ws : List Nat) (acc i : Nat) :
    cutHalfAux total ws acc i ≤ i + ws.length := by
  induction ws generalizing acc i with
  | nil => simp [cutHalfAux]
  | cons w ws ih =>
    simp only [cutHalfAux, List.length_cons]
    split_ifs with hcond
    · linarith [Nat.zero_le ws.length]
    · have := ih (acc + w) (i + 1); linarith
theorem survivors_prefix (ws : List Nat) (k : Nat) (hk : 1 ≤ k) (w : Nat) :
    ((w :: ws).take k).head? = some w := by
  cases k with | zero => omega | succ k => simp only [List.take_succ_cons, List.head?_cons]
def pick (greedy : Bool) (seed : Nat) (logits : List Int) (draw : Nat → Nat) : Nat :=
  match greedy with | true => argmax logits | false => draw seed
theorem greedy_seed_independent (s1 s2 : Nat) (l : List Int) (draw : Nat → Nat) :
    pick true s1 l draw = pick true s2 l draw := by rfl
def penal (logit : Int) (count : Nat) (freq present : Int) : Int :=
  if count = 0 then logit
  else (if 0 < logit then logit / 2 else logit * 2) - (count : Int) * freq - present
def penalDivide (logit : Int) (count : Nat) (freq present : Int) : Int :=
  if 0 = count then logit else logit / 2 - (count : Int) * freq - present
theorem multiply_or_divide_observable :
    argmax [penal (-10) 1 0 0, penal (-12) 0 0 0] = 1 ∧
    argmax [penalDivide (-10) 1 0 0, penalDivide (-12) 0 0 0] = 0 := by
  simp only [penal, penalDivide, argmax, argmaxFrom]; decide
theorem presence_boolean :
    penal 50 2 0 15 = 10 ∧ argmax [penal 50 2 0 15, penal 34 0 0 15] = 1 := by
  simp only [penal, argmax, argmaxFrom]; decide
theorem unseen_untouched (l f p : Int) : penal l 0 f p = l := by unfold penal; simp
def oldGreedyInput (l : List Int) : List Int := l.map (· * 0)
theorem temp0_bug (l : List Int) : argmax (oldGreedyInput l) = 0 := by
  cases l with
  | nil => rfl
  | cons x xs =>
    simp only [oldGreedyInput, List.map_cons, argmax, mul_zero]
    suffices ∀ (ys : List Int) i, argmaxFrom (ys.map (· * 0)) i 0 0 = 0 from by simpa using this xs 1
    intro ys; induction ys with
    | nil => intro i; rfl
    | cons y ys ih => intro i; simp [argmaxFrom]; simpa using ih (i + 1)
set_option maxRecDepth 8000 in
theorem temp0_fixture :
    argmax ((List.range 104).map (fun v => if v = 103 then 30 else if v = 0 then -90 else -50)) = 103 :=
  of_decide_eq_true rfl
def draws (counter n : Nat) : List Nat := (List.range n).map (fun i => counter + i)
theorem batch_eq_singles (counter n : Nat) :
    draws counter n = (List.range n).map (fun i => (draws (counter + i) 1).headD 0) := by
  simp [draws, Nat.add_zero]
theorem counter_64bit : 2 ^ 32 + 7 + 31 < 2 ^ 64 ∧ 2 ^ 32 ≤ 2 ^ 32 + 7 := by
  constructor <;> norm_num
end Ref.Sampler

/-!
# MODULE: layer_shape_check
SOURCES: src/core/layout.cpp
Layer shape checking: layer-type predicates, per-family tensor filtering, engine form validation.
-/

namespace Ref.Layout

def isQsa (layer : Nat) : Bool := layer % 4 == 3

def countQsa : Nat → Nat
  | 0 => 0
  | n + 1 => countQsa n + (if isQsa n then 1 else 0)

def countGdn : Nat → Nat
  | 0 => 0
  | n + 1 => countGdn n + (if isQsa n then 0 else 1)

theorem count_split (n : Nat) : countQsa n + countGdn n = n := by
  induction n with
  | zero => simp [countQsa, countGdn]
  | succ k ih =>
    unfold countQsa countGdn; split <;> simp_all <;> omega

theorem isQsa_last (m : Nat) : isQsa (4 * m + 3) = true := by
  simp only [isQsa, beq_iff_eq]; omega

theorem isQsa_other (m r : Nat) (hr : r < 3) : isQsa (4 * m + r) = false := by
  simp only [isQsa, beq_eq_false_iff_ne]; omega

-- Prove by showing the four successor steps one at a time
theorem countQsa_step (m : Nat) : countQsa (4 * (m + 1)) = countQsa (4 * m) + 1 := by
  have hm0 : isQsa (4 * m) = false := by simp only [isQsa, beq_eq_false_iff_ne]; omega
  have hm1 := isQsa_other m 1 (by omega)
  have hm2 := isQsa_other m 2 (by omega)
  have hm3 := isQsa_last m
  conv_lhs =>
    rw [show 4 * (m + 1) = 4 * m + 3 + 1 from by omega]
    simp only [countQsa]
    rw [show 4 * m + 3 = 4 * m + 2 + 1 from by omega]
    simp only [countQsa]
    rw [show 4 * m + 2 = 4 * m + 1 + 1 from by omega]
    simp only [countQsa]
    rw [show 4 * m + 1 = 4 * m + 0 + 1 from by omega]
    simp only [countQsa, Nat.add_zero]
  simp [hm0, hm1, hm2, hm3]

theorem countQsa_mul (m : Nat) : countQsa (4 * m) = m := by
  induction m with
  | zero => simp [countQsa]
  | succ k ih => rw [countQsa_step, ih]

theorem countGdn_mul (m : Nat) : countGdn (4 * m) = 3 * m := by
  have := count_split (4 * m); rw [countQsa_mul] at this; omega

theorem split_48 : countQsa 48 = 12 ∧ countGdn 48 = 36 :=
  ⟨by rw [show 48 = 4 * 12 from by omega, countQsa_mul],
   by rw [show 48 = 4 * 12 from by omega, countGdn_mul]⟩

def applies (qsaOnly gdnOnly isQsaLayer : Bool) : Bool :=
  !(qsaOnly && !isQsaLayer) && !(gdnOnly && isQsaLayer)

theorem gdnOnly_applies (qsa : Bool) : applies false true qsa = !qsa := by
  cases qsa <;> simp [applies]

theorem qsaOnly_applies (qsa : Bool) : applies true false qsa = qsa := by
  cases qsa <;> simp [applies]

def want2Flags : List (Bool × Bool) :=
  List.replicate 10 (false, false) ++
  List.replicate 6 (false, true) ++
  List.replicate 6 (true, false)

def checked2 (qsa : Bool) : Nat :=
  (want2Flags.filter (fun pair => applies pair.fst pair.snd qsa)).length

theorem checked2_counts : checked2 false = 16 ∧ checked2 true = 16 := by
  constructor <;> native_decide

theorem want2_no_dead : ∀ f ∈ want2Flags, ¬(f.1 = true ∧ f.2 = true) := by native_decide

inductive Kind where
  | f32 | bf16InF32
  deriving DecidableEq, Repr, Inhabited

def formBytes (k : Kind) (elems : Nat) : Nat :=
  match k with
  | .f32 => 4 * elems
  | .bf16InF32 => 2 * elems

def want1Flags : List (Kind × Bool × Bool) :=
  [⟨.f32, false, false⟩, ⟨.f32, false, false⟩, ⟨.bf16InF32, false, false⟩,
   ⟨.f32, false, true⟩, ⟨.f32, false, true⟩, ⟨.f32, false, true⟩,
   ⟨.f32, true, false⟩, ⟨.f32, true, false⟩, ⟨.f32, true, false⟩, ⟨.f32, true, false⟩]

theorem want1_single_bf16 : (want1Flags.filter (fun f => f.1 = .bf16InF32)).length = 1 := by
  native_decide

theorem bf16_as_f32_overrun (e : Nat) (he : 0 < e) :
    formBytes .f32 e = formBytes .bf16InF32 e + 2 * e ∧ formBytes .bf16InF32 e < formBytes .f32 e := by
  simp only [formBytes]; omega

-- Case-split on k1 and k2 individually, simp reduces the match, omega closes
theorem formBytes_injective (k1 k2 : Kind) (e : Nat) (he : 0 < e)
    (h : formBytes k1 e = formBytes k2 e) : k1 = k2 := by
  cases k1 <;> cases k2 <;> simp_all [formBytes]

end Ref.Layout

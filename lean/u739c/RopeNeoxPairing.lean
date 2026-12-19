/-!
# RopeNeoxPairing — NeoX rotary embedding algebraic invariants
-/
namespace Baloon.RopeAlgebra

/-- Apply the NeoX rotation to (a,b). -/
def rotate (a b c s : Int) : Int × Int :=
  (c * a - s * b, s * a + c * b)

theorem rotate_quadform (a b c s : Int) :
    (rotate a b c s).1 * (rotate a b c s).1 +
    (rotate a b c s).2 * (rotate a b c s).2 =
    (a * a + b * b) * (c * c + s * s) := by
  simp only [rotate]; ring

theorem rotate_preserves_norm (a b c s : Int) (hu : c * c + s * s = 1) :
    (rotate a b c s).1 * (rotate a b c s).1 +
    (rotate a b c s).2 * (rotate a b c s).2 = a * a + b * b := by
  rw [rotate_quadform, hu, mul_one]

theorem rotate_id (a b : Int) : rotate a b 1 0 = (a, b) := by simp [rotate]

theorem rotate_inverse (a b c s : Int) (hu : c * c + s * s = 1) :
    rotate (rotate a b c s).1 (rotate a b c s).2 c (-s) = (a, b) := by
  unfold rotate
  have h1 : c * (c * a - s * b) - -s * (s * a + c * b) = (c * c + s * s) * a := by ring
  have h2 : -s * (c * a - s * b) + c * (s * a + c * b) = (c * c + s * s) * b := by ring
  rw [h1, h2, hu]; simp

-- § dimension classification

inductive HeadRole where | rotateFirst | rotateSecond | copyTail
deriving DecidableEq

def classify (half d : Nat) : HeadRole :=
  if d < half then .rotateFirst
  else if d < 2 * half then .rotateSecond
  else .copyTail

theorem classify_exhaustive (half d : Nat) :
    (classify half d = .rotateFirst ∧ d < half) ∨
    (classify half d = .rotateSecond ∧ half ≤ d ∧ d < 2 * half) ∨
    (classify half d = .copyTail ∧ 2 * half ≤ d) := by
  unfold classify; split
  · left; exact ⟨rfl, by assumption⟩
  · split
    · right; left; exact ⟨rfl, by omega, by assumption⟩
    · right; right; exact ⟨rfl, by omega⟩

theorem neox_gap (half i : Nat) (hh : half > 1) : i + half ≠ i + 1 := by omega

-- § table bounds

def tableIdx (half p i : Nat) : Nat := 2 * (p * half + i)

theorem tableIdx_lt (half maxPos p i : Nat) (hp : p < maxPos) (hi : i < half) :
    tableIdx half p i < 2 * maxPos * half := by unfold tableIdx; nlinarith

-- § native thread write sets

def threadWrites (p : Nat) : Nat × Nat :=
  if p < 32 then (p, p + 32) else (2 * p, 2 * p + 1)

theorem writes_disjoint_zones (p q : Nat) (hp : p < 32) (hq : q ≥ 32) :
    (threadWrites p).1 < 64 ∧ (threadWrites p).2 < 64 ∧
    (threadWrites q).1 ≥ 64 ∧ (threadWrites q).2 ≥ 64 := by
  unfold threadWrites; simp [show p < 32 from hp, show ¬(q < 32) from by omega]; omega

theorem writes_cover_head (w d : Nat) (hw : w = 128 ∨ w = 256) (hd : d < w) :
    ∃ p, p < w / 2 ∧ ((threadWrites p).1 = d ∨ (threadWrites p).2 = d) := by
  by_cases h32 : d < 32
  · exact ⟨d, by omega, Or.inl (by simp [threadWrites, h32])⟩
  · by_cases h64 : d < 64
    · exact ⟨d - 32, by omega, Or.inr (by
        have hlt : d - 32 < 32 := by omega
        simp [threadWrites, hlt]; omega)⟩
    · exact ⟨d / 2, by omega, by
        have hge : ¬(d / 2 < 32) := by omega
        simp [threadWrites, hge]; omega⟩

end Baloon.RopeAlgebra

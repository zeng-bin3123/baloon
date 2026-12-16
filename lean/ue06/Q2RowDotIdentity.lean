/-!
# MODULE: q2_row_dot_identity
Algebraic identity behind Q2_0 row dot: codes {0..3} are symbols {-1,0,1,2};
the VNNI accumulator computes sum(c*x) then subtracts sum(x) instead of using (c-1).
-/

namespace Baloon.RowDotAlgebra

def symbolAccum : List (Nat × Int) → Int
  | [] => 0
  | (c, x) :: rest => ((c : Int) - 1) * x + symbolAccum rest

def rawCodeAccum : List (Nat × Int) → Int
  | [] => 0
  | (c, x) :: rest => (c : Int) * x + rawCodeAccum rest

def activationTotal : List (Nat × Int) → Int
  | [] => 0
  | (_, x) :: rest => x + activationTotal rest

theorem symbol_equals_raw_minus_total : ∀ pairs : List (Nat × Int),
    symbolAccum pairs = rawCodeAccum pairs - activationTotal pairs
  | [] => by simp [symbolAccum, rawCodeAccum, activationTotal]
  | (c, x) :: rest => by
      have ih := symbol_equals_raw_minus_total rest
      simp only [symbolAccum, rawCodeAccum, activationTotal, ih, Int.sub_mul, Int.one_mul] <;> omega

theorem symbolAccum_concat : ∀ a b : List (Nat × Int),
    symbolAccum (a ++ b) = symbolAccum a + symbolAccum b
  | [], b => by simp [symbolAccum]
  | (c, x) :: a, b => by
      have ih := symbolAccum_concat a b
      simp only [List.cons_append, symbolAccum, ih] <;> omega

theorem zeroCodeNeutral (x : Int) : (0 : Int) * x + x = x := by simp

theorem twoScaleDistrib (w s₁ s₂ a₁ a₂ : Int) :
    w * (s₁ * a₁) + w * (s₂ * a₂) = w * (s₁ * a₁ + s₂ * a₂) := by rw [Int.mul_add]

theorem singleScaleWrong (s₁ s₂ a₁ a₂ : Int) :
    s₁ * a₁ + s₂ * a₂ = s₁ * (a₁ + a₂) ↔ (s₂ - s₁) * a₂ = 0 := by
  constructor <;> intro h <;> rw [Int.sub_mul] at * <;> rw [Int.mul_add] at * <;> omega

theorem singleScaleCounterex : (1 : Int) * 1 + 2 * 1 ≠ 1 * (1 + 1) := by omega

def encode4 (a b c d : Nat) : Nat := a + 4 * b + 16 * c + 64 * d
def extractBit0 (v : Nat) : Nat := v % 4
def extractBit1 (v : Nat) : Nat := v / 4 % 4
def extractBit2 (v : Nat) : Nat := v / 16 % 4
def extractBit3 (v : Nat) : Nat := v / 64 % 4

theorem encode4_decode (a b c d : Nat) (ha : a < 4) (hb : b < 4) (hc : c < 4) (hd : d < 4) :
    extractBit0 (encode4 a b c d) = a ∧ extractBit1 (encode4 a b c d) = b ∧
    extractBit2 (encode4 a b c d) = c ∧ extractBit3 (encode4 a b c d) = d := by
  unfold extractBit0 extractBit1 extractBit2 extractBit3 encode4
  exact ⟨by omega, by omega, by omega, by omega⟩

theorem encode4_byte (a b c d : Nat) (ha : a < 4) (hb : b < 4) (hc : c < 4) (hd : d < 4) :
    encode4 a b c d < 256 := by unfold encode4; omega

theorem secondByteCode (lo hi : Nat) (hlo : lo < 256) :
    (lo + 256 * hi) / 256 % 4 = hi % 4 := by omega

theorem codeMulRange (c x : Int) (hc0 : 0 ≤ c) (hc3 : c ≤ 3) (hx : -127 ≤ x) (hx2 : x ≤ 127) :
    -381 ≤ c * x ∧ c * x ≤ 381 := by
  have : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> omega

theorem vnniSumRange : 2560 * 381 < 2 ^ 31 := by decide

-- 8-lane broadcast multiplies by 8; only zero is a fixed point
theorem broadcastCorrectionFallacy (c : Int) (heq : 8 * c = c) : c = 0 := by omega

def templateArg (n : Nat) : Nat :=
  if h : 1 ≤ n ∧ n ≤ 7 then n else 8

theorem templateExact (n : Nat) (h1 : 1 ≤ n) (h2 : n ≤ 8) : templateArg n = n := by
  unfold templateArg; split <;> omega

def avx2Steps : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem => if rem = 0 then [] else min 4 rem :: avx2Steps fuel (rem - min 4 rem)

theorem avx2StepsTotal : ∀ fuel rem : Nat, rem ≤ 4 * fuel → (avx2Steps fuel rem).sum = rem
  | 0, _, h => by simp [avx2Steps]; omega
  | fuel + 1, rem, h => by
      by_cases hr : rem = 0
      · subst hr; simp [avx2Steps]
      · have ih := avx2StepsTotal fuel (rem - min 4 rem) (by omega)
        simp [avx2Steps, hr, ih] <;> omega

theorem avx2StepsBounded : ∀ fuel rem : Nat, ∀ k ∈ avx2Steps fuel rem, 1 ≤ k ∧ k ≤ 4
  | 0, _, k, hk => by simp [avx2Steps] at hk
  | fuel + 1, rem, k, hk => by
      by_cases hr : rem = 0
      · subst hr; simp [avx2Steps] at hk
      · simp only [avx2Steps, hr, if_false, List.mem_cons] at hk
        rcases hk with rfl | hk
        · omega
        · exact avx2StepsBounded fuel _ k hk

theorem mapConcat {α β : Type} (f : α → β) (xs ys : List α) :
    (xs ++ ys).map f = xs.map f ++ ys.map f := List.map_append

end Baloon.RowDotAlgebra

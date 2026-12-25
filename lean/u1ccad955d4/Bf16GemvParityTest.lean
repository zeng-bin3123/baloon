/-!
# Bf16GemvParityTest
Parity test of the BF16 GEMV: exact bf16 products, naive vs split reduction, relative L1,
activation contract observability, real shapes and the verdict.
Sources: src/kernels/bf16_gemv_parity.cpp
-/
set_option linter.unusedVariables false

namespace GemvParity

abbrev bf16Bits : Nat := 256
abbrev f32Mantissa : Nat := 16777216

theorem product_exact (a b : Nat) (ha : a < bf16Bits) (hb : b < bf16Bits) : a * b < f32Mantissa := by
  simp only [bf16Bits, f32Mantissa] at *
  have h : a * b < 256 * 256 := Nat.mul_lt_mul_of_lt_of_lt ha hb
  omega

def rowDot : List Int → List Int → Int
  | [],      _       => 0
  | _,       []      => 0
  | a :: as, b :: bs => a * b + rowDot as bs

theorem take_drop_sum (l : List Int) (k : Nat) :
    (l.take k).sum + (l.drop k).sum = l.sum := by
  conv_rhs => rw [← List.take_append_drop k l]
  rw [List.sum_append]

theorem chunks_divide_2560 : 2560 % 32 = 0 ∧ 2560 % 256 = 0 := by
  exact ⟨by decide, by decide⟩

theorem split_equivalent (l : List Int) (k : Nat) :
    (l.take k).sum + (l.drop k).sum = l.sum := take_drop_sum l k

def l1Error : List Int → List Int → Nat
  | a :: as, b :: bs => (a - b).natAbs + l1Error as bs
  | _, _ => 0

def l1Norm (xs : List Int) : Nat := xs.foldr (fun x acc => x.natAbs + acc) 0

theorem l1Error_refl (a : List Int) : l1Error a a = 0 := by
  induction a with | nil => rfl | cons x xs ih => simp [l1Error, ih]

theorem l1Error_symm (a b : List Int) : l1Error a b = l1Error b a := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
    cases b with
    | nil => rfl
    | cons y ys =>
      simp only [l1Error, ih]
      congr 1
      have h : x - y = -(y - x) := by omega
      rw [h, Int.natAbs_neg]

theorem guardPos (m : Nat) : 1 ≤ max 1 m := Nat.le_max_left 1 m

def kernelOk (num den : Nat) : Bool := decide (100000 * num ≤ den)

theorem kernelOk_zero (den : Nat) : kernelOk 0 den = true := by
  unfold kernelOk; simp

theorem kernelOk_fails_1e4 (den : Nat) (h : 0 < den) : kernelOk den (10000 * den) = false := by
  simp [kernelOk]; omega

theorem fp16_above_1e3_threshold : 512 < 1000 := by decide
theorem fp16_above_visibility_floor : 100 < 512 := by decide

def contractVisible (num den : Nat) : Bool := decide (10000 * num > den)

theorem contractVisible_zero (den : Nat) : contractVisible 0 den = false := by
  unfold contractVisible; simp

def outDims : List Nat := [48, 128, 512, 2560]

def testShapes : List (Nat × Nat) := outDims.map (Prod.mk 2560)

theorem testShapes_nIn : testShapes.all (fun s => s.1 == 2560) = true := by decide
theorem testShapes_narrowest : (testShapes.map Prod.snd).foldl min 2560 = 48 := by decide

def shapeScore (tok vis : Bool) : Nat := bif tok then 0 else 1 + bif vis then 0 else 1

def runExit (bad : Nat) : Nat := bad.min 1

theorem shapeScore_clean : shapeScore true true = 0 := rfl

theorem runExit_fail (b : Nat) (h : 0 < b) : runExit b = 1 := by
  simp [runExit, Nat.min_def]; omega

theorem runExit_pass : runExit 0 = 0 := rfl

def argResult (isSelftest : Bool) : Option Nat :=
  match isSelftest with | true => none | false => some 2

theorem argResult_reject : argResult false = some 2 := rfl

end GemvParity

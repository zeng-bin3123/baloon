/-!
# MODULE: bf16_gemv_parity_test
SOURCES: src/kernels/bf16_gemv_parity.cpp
The parity test of the BF16 GEMV: the naive kernel and the split kernel (32 and 256 lanes) are checked against
a double-precision host reference over the same bf16 bits at the engine's real shapes, the two kernels against
each other, and the bf16 activation contract against the rival fp16 reading, which must be observably different.

## Source semantics
- The reference reads the same bf16 bits, so a bf16×bf16 product is exact in f32 and the only freedom left is
  the order of the n_in additions; the tolerance is therefore a tight 1e-5 relative L1.
- The split kernel cuts the reduction into lane chunks; in exact arithmetic the chunk sums add to the naive sum.
- rel_l1 is Σ|a−b| / max(Σ|a|, 1e-30): zero when the outputs agree, guarded against a zero denominator.
- The activation contract is observable: an fp16 activation is a 2^-9 relative change, above both the 1e-3
  tolerance any check would use and the 1e-4 visibility threshold; if it is not visible, that is a failure.
- The real shapes all reduce over n_embd = 2560: ssm_alpha 48, indexer.k_proj 128, indexer.q_proj 512,
  ple_value 2560 outputs; every failure counts, and the exit code is 1 iff any check failed.

## Form template identifiers
rel_l1 numerator/denominator → `l1Diff`/`l1Mag`; host reference → `dot`; split kernel → chunk sums via
`List.take`/`List.drop`; shapes[] → `shapes`; bad counter → `exitCode`.
-/
set_option linter.unusedVariables false

namespace Bf16GemvParityTest

-- § exact products

/-- bf16 keeps 8 significand bits (7 stored + hidden): every significand is below 2^8. -/
def bf16Sig : Nat := 256
/-- f32 keeps 24 significand bits. -/
def f32Sig : Nat := 16777216

/-- THE PRODUCTS ARE EXACT: two bf16 significands multiply to fewer than 16 bits, inside f32's 24, so the test
measures summation order and nothing else. -/
theorem bf16_product_exact (a b : Nat) (ha : a < bf16Sig) (hb : b < bf16Sig) : a * b < f32Sig := by
  unfold bf16Sig at ha hb; unfold f32Sig
  have : a * b < 256 * 256 := Nat.mul_lt_mul_of_lt_of_lt ha hb
  omega

-- § the reduction, naive and split

/-- The naive GEMV row: one sum over the whole reduction. -/
def dot (x w : List Int) : Int := (List.zipWith (· * ·) x w).sum

/-- Splitting the reduction at any lane boundary and adding the two halves gives the naive sum. -/
theorem split_sum (l : List Int) (k : Nat) : (l.take k).sum + (l.drop k).sum = l.sum := by
  rw [← List.sum_append, List.take_append_drop]

/-- Both split widths divide the real reduction length, so no lane chunk is ragged. -/
theorem split_widths_divide : 2560 % 32 = 0 ∧ 2560 % 256 = 0 := by decide

/-- The naive and the split kernel compute the same exact value: any disagreement is rounding order or a bug. -/
theorem naive_eq_split (x w : List Int) (k : Nat) :
    ((List.zipWith (· * ·) x w).take k).sum + ((List.zipWith (· * ·) x w).drop k).sum = dot x w :=
  split_sum _ k

-- § relative L1

/-- Σ|a−b|, the numerator of rel_l1 (outputs on a common integer grid). -/
def l1Diff : List Int → List Int → Nat
  | a :: as, b :: bs => (a - b).natAbs + l1Diff as bs
  | _, _ => 0
/-- Σ|a|, the denominator of rel_l1. -/
def l1Mag (a : List Int) : Nat := (a.map Int.natAbs).sum

/-- Identical outputs are at relative distance zero. -/
theorem l1Diff_self (a : List Int) : l1Diff a a = 0 := by
  induction a with
  | nil => rfl
  | cons x xs ih => simp [l1Diff, ih]
/-- The distance is symmetric: which side is the reference does not change the number. -/
theorem l1Diff_comm (a b : List Int) : l1Diff a b = l1Diff b a := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
    cases b with
    | nil => rfl
    | cons y ys =>
      simp only [l1Diff, ih]
      have : x - y = -(y - x) := by omega
      rw [this, Int.natAbs_neg]
/-- The guarded denominator is never zero: `m > 1e-30 ? m : 1e-30` (here on a grid where 1e-30 is 1). -/
theorem denom_pos (m : Nat) : 0 < max m 1 := by omega

-- § tolerances

/-- The kernel check passes when the relative error, as num/den, is at most 1e-5. -/
def within1e5 (num den : Nat) : Bool := decide (num * 100000 ≤ den)
/-- A zero error always passes. -/
theorem zero_within (den : Nat) : within1e5 0 den = true := by simp [within1e5]
/-- An error of 1e-4 does not pass the 1e-5 bound. -/
theorem tenfold_fails (den : Nat) (h : 0 < den) : within1e5 den (den * 10000) = false := by
  simp [within1e5]; omega

/-- THE ACTIVATION CONTRACT IS OBSERVABLE: the fp16 reading moves the result by 2^-9 = 1/512, which exceeds a
1e-3 tolerance (512 · 1000⁻¹ comparison: 1000 > 512). -/
theorem contract_above_1e3 : 1 * 1000 > 1 * 512 := by decide
/-- …and exceeds the 1e-4 visibility threshold by more than an order of magnitude. -/
theorem contract_above_visible : 1 * 10000 > 10 * 512 := by decide

/-- The visibility check: visible iff the rival differs by more than 1e-4 (num/den > 1/10000). -/
def visible (num den : Nat) : Bool := decide (den < num * 10000)
/-- A rival that coincides with the contract is NOT visible, which the test counts as a failure. -/
theorem identical_rival_invisible (den : Nat) : visible 0 den = false := by simp [visible]

-- § shapes and the verdict

/-- The real shapes (n_in, n_out). -/
def shapes : List (Nat × Nat) := [(2560, 48), (2560, 128), (2560, 512), (2560, 2560)]
/-- Every shape reduces over the model's n_embd = 2560 — no square toy. -/
theorem shapes_real : shapes.all (fun s => s.1 == 2560) = true := by decide
/-- ssm_alpha has 48 outputs, the narrowest the kernel must handle. -/
theorem narrowest_shape : (shapes.map Prod.snd).foldl min 2560 = 48 := by decide

/-- One shape's failures: the kernel bound, then the contract visibility. -/
def shapeFailures (kernelOk visibleOk : Bool) : Nat := (if kernelOk then 0 else 1) + (if visibleOk then 0 else 1)
/-- The process exit code: 1 iff any failure was counted. -/
def exitCode (bad : Nat) : Nat := if bad = 0 then 0 else 1
/-- A shape with both checks passing contributes no failure. -/
theorem clean_shape : shapeFailures true true = 0 := rfl
/-- A single failed check anywhere makes the run exit 1. -/
theorem any_failure_exits_one (b : Nat) (h : 0 < b) : exitCode b = 1 := by simp [exitCode]; omega
/-- No failures exits 0. -/
theorem no_failure_exits_zero : exitCode 0 = 0 := rfl

/-- Argument handling: only `--selftest` is accepted; anything else prints usage and exits 2. -/
def argExit (isSelftest : Bool) : Option Nat := if isSelftest then none else some 2
/-- An unknown argument exits 2 before any GPU work. -/
theorem unknown_arg : argExit false = some 2 := rfl

end Bf16GemvParityTest

/-!
# MODULE: elementwise_glue_parity (unit u714da3d1c1)
SOURCES: tests/u714/u714_gpu_parity.cu (test_elementwise), src/kernels/cuda/elementwise.cu
A model of the elementwise half of the parity test against the kernels in elementwise.cu: the gate fixture
(`alpha[i] = i % 3 == 0 ? 22 + 6·(i % 17) : small`) through `gdn_gate_kernel`'s `softplus_dev(alpha + dt[h]) ·
ssm_a[h]` with h = i % hv; `rms_norm_weighted_kernel`'s reading and the test's two rivals; and
`embedding_gather_kernel` with the three code widths, its `byte_idx`/`shift`/mask, the separate rounding of
`__fmul_rn` then `__fadd_rn`, and the guard cells.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.ElementwiseGlueParity

-- § gdn_gate

/-- The fixture's alpha for head i; `small` stands for `uni(-4, 4)`. -/
def alphaFixture (i : Nat) (small : Int) : Int := if i % 3 = 0 then 22 + 6 * ((i % 17 : Nat) : Int) else small
/-- Every third head sits above the branch threshold, at most 118, and head 48 passes the f32 exp overflow at 88. -/
theorem fixture_large (i : Nat) (small : Int) (h : i % 3 = 0) : 20 < alphaFixture i small ∧ alphaFixture i small ≤ 118 := by
  unfold alphaFixture; rw [if_pos h]; have := Nat.mod_lt i (show 0 < 17 by decide); omega
theorem fixture_overflow : alphaFixture 48 0 = 106 := by decide
theorem fixture_count : ((List.range 48).filter (fun i => i % 3 == 0)).length = 16 := by decide

/-- `softplus_dev(x) = x > 20 ? x : logf(1 + expf(x))`, log and exp kept abstract. -/
def softplusDev (logf expf : Int → Int) (x : Int) : Int := if x > 20 then x else logf (1 + expf x)
/-- `gate[i] = softplus_dev(alpha[i] + dt[i % hv]) * ssm_a[i % hv]`. -/
def gateAt (logf expf : Int → Int) (alpha dt ssmA : List Int) (hv i : Nat) : Int :=
  softplusDev logf expf (alpha.getD i 0 + dt.getD (i % hv) 0) * ssmA.getD (i % hv) 0
/-- Past the threshold the gate is (alpha + dt)·ssm_a exactly: an overflowing expf never reaches it. -/
theorem gate_branch (l e : Int → Int) (alpha dt ssmA : List Int) (hv i : Nat)
    (h : 20 < alpha.getD i 0 + dt.getD (i % hv) 0) :
    gateAt l e alpha dt ssmA hv i = (alpha.getD i 0 + dt.getD (i % hv) 0) * ssmA.getD (i % hv) 0 := by
  unfold gateAt softplusDev; simp only [h, ite_true]
/-- A non-negative softplus times the fixture's negative ssm_a never makes the state grow. -/
theorem gate_decays (sp a : Int) (h1 : 0 ≤ sp) (h2 : a < 0) : sp * a ≤ 0 :=
  Int.mul_nonpos_of_nonneg_of_nonpos h1 (Int.le_of_lt h2)

-- § rms_norm_weighted and the test's rivals

/-- The three readings the test computes: the kernel's (mean square, weighted), the sum reading, the unweighted one. -/
inductive Reading | kernel | sumRival | noWeight deriving DecidableEq

/-- Squared divisor scaled by cols, and whether γ multiplies: Σx² + cols·eps, or cols·(Σx² + eps). -/
def scaledDen : Reading → Nat → Nat → Nat → Nat
  | .sumRival, ss, cols, eps => cols * ss + cols * eps
  | _, ss, cols, eps => ss + cols * eps
def weighted : Reading → Bool
  | .noWeight => false
  | _ => true

/-- With eps = 0 the sum rival's divisor is cols times larger (×16 in the root at cols = 256). -/
theorem sum_rival_cols (ss cols : Nat) : scaledDen .sumRival ss cols 0 = cols * scaledDen .kernel ss cols 0 := by
  show cols * ss + cols * 0 = cols * (ss + cols * 0); simp only [Nat.mul_zero, Nat.add_zero]
/-- `gamma ? gamma[c] : 1.f`. -/
def gammaAt (gamma : Option (List Int)) (c : Nat) : Int := match gamma with
  | none => 1
  | some g => g.getD c 0
theorem null_gamma (c : Nat) : gammaAt none c = 1 := rfl
/-- 4 warps per block, row = blockIdx·4 + warp: block r/4 warp r%4 is row r, and (rows + 3)/4 blocks reach it. -/
theorem rms_rows (rows r : Nat) (h : r < rows) : r / 4 * 4 + r % 4 = r ∧ r / 4 < (rows + 3) / 4 := by omega

-- § embedding_gather

/-- The widths the test runs, with the launcher's per_byte = 8 / bits and the test's bias. -/
inductive Width | w2 | w4 | w8 deriving DecidableEq
def Width.bits : Width → Nat | .w2 => 2 | .w4 => 4 | .w8 => 8
def Width.perByte (w : Width) : Nat := 8 / w.bits
def Width.bias : Width → Int | .w2 => -1 | .w4 => -7 | .w8 => -16

/-- The kernel: byte_idx = i / per_byte, shift = (i % per_byte)·bits, code = (codes[byte_idx] >> shift) & ((1 << bits) − 1). -/
def kcode (w : Width) (codes : List Nat) (i : Nat) : Nat :=
  (codes.getD (i / w.perByte) 0 >>> ((i % w.perByte) * w.bits)) &&& ((1 <<< w.bits) - 1)

theorem widths : (Width.w2.perByte, Width.w4.perByte, Width.w8.perByte) = (4, 2, 1) := by decide
theorem nibble_bytes : (List.range 256).all (fun b => kcode .w4 [b] 0 + 16 * kcode .w4 [b] 1 == b) = true := by
  set_option maxRecDepth 20000 in decide
theorem crumb_bytes : (List.range 256).all (fun b =>
    kcode .w2 [b] 0 + 4 * kcode .w2 [b] 1 + 16 * kcode .w2 [b] 2 + 64 * kcode .w2 [b] 3 == b) = true := by
  set_option maxRecDepth 20000 in decide
theorem whole_byte : (List.range 256).all (fun b => kcode .w8 [b] 0 == b) = true := by
  set_option maxRecDepth 20000 in decide
/-- Element 5 at width 2 is the second crumb of byte 1. -/
theorem element_five : kcode .w2 [0x00, 0x04] 5 = 1 := by decide
/-- The value range of code + bias per width: −1..2, −7..8, −16..239. -/
theorem value_ranges : (Width.w2.bias, Width.w2.bias + 3) = (-1, 2) ∧ (Width.w4.bias, Width.w4.bias + 15) = (-7, 8) ∧
    (Width.w8.bias, Width.w8.bias + 255) = (-16, 239) := by decide

/-- `__fadd_rn(__fmul_rn(c + bias, s), o)`: two roundings, `rnd` abstract. A fused multiply-add is one rounding. -/
def twoRoundings (rnd : Int → Int) (cb s o : Int) : Int := rnd (rnd (cb * s) + o)
def oneRounding (rnd : Int → Int) (cb s o : Int) : Int := rnd (cb * s + o)
/-- With an exact rounding the two agree; with truncation to multiples of 4 they part (3·1 + 1): the test's
FMA witness count is what shows its oracle can tell them apart. -/
theorem fusing_observable : twoRoundings (fun x => x / 4 * 4) 3 1 1 = 0 ∧ oneRounding (fun x => x / 4 * 4) 3 1 1 = 4 ∧
    twoRoundings (fun x => x / 4 * 4) 4 1 4 = oneRounding (fun x => x / 4 * 4) 4 1 4 := by decide
theorem exact_same (cb s o : Int) : twoRoundings id cb s o = oneRounding id cb s o := rfl

/-- Row r's codes start at r·row_bytes and scales at r·row_groups; the scale of element i is in row r's groups. -/
theorem scale_index (rowGroups group i : Nat) (hg : 0 < group) (hi : i < rowGroups * group) : i / group < rowGroups := by
  rw [Nat.div_lt_iff_lt_mul hg]; exact hi
/-- Output to out + 1 … out + len in a len + 2 buffer: cells 0 and len + 1 keep −12345. -/
theorem guard_cells (len i : Nat) (h : i < len) : i + 1 ≠ 0 ∧ i + 1 ≠ len + 1 := by omega
/-- 3 widths × 3 groups × 2 lengths × 2 offset modes × 3 rows. -/
theorem cases_108 : [2, 4, 8].length * [16, 32, 64].length * [320, 2560].length * 2 * 3 = 108 := by decide

end Baloon.U714.ElementwiseGlueParity

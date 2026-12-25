/-!
# MODULE: dequant_s2_parity (unit u714da3d1c1)
SOURCES: tests/u714/u714_gpu_parity.cu (dequant_s2 section), src/kernels/gpu/dequant_q2.cu,
  include/baloon/artifact_dequant.hpp
A model of the parity check this unit runs on the GPU: random 18-byte Q2_0 blocks whose scale comes from a
list of finite normal fp16 patterns, `kg::dequant_s2` (one thread per element: block e/64, value e%64)
against `dequantize_q2_0`, a bitwise compare that reports (block, offset), and the non-vacuity gate.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.DequantS2Parity

def QK : Nat := 64
def CODES_PER_BYTE : Nat := 4
def BLOCK_BYTES : Nat := 2 + QK / CODES_PER_BYTE
theorem block_bytes : BLOCK_BYTES = 18 := by decide

/-- The kernel's element e: block e / 64, value i = e % 64, code byte 2 + i/4, shift 2·(i%4). -/
def codeByteOf (e : Nat) : Nat := e / QK * BLOCK_BYTES + 2 + e % QK / CODES_PER_BYTE
theorem code_byte_in_block (e : Nat) :
    e / QK * BLOCK_BYTES + 2 ≤ codeByteOf e ∧ codeByteOf e < (e / QK + 1) * BLOCK_BYTES := by
  simp only [codeByteOf, BLOCK_BYTES, QK, CODES_PER_BYTE]; constructor <;> omega

def code (b t : Nat) : Nat := (b >>> (2 * t)) &&& 3
theorem code_lt (b t : Nat) : code b t < 4 := by
  unfold code; have := Nat.and_le_right (n := b >>> (2 * t)) (m := 3); omega
theorem codes_rebuild : (List.range 256).all (fun b =>
    code b 0 + 4 * code b 1 + 16 * code b 2 + 64 * code b 3 == b) = true := by
  set_option maxRecDepth 20000 in decide
/-- The kernel's `d * (float)(code - 1)` before the scale: element t of byte b decodes to code − 1. -/
def decodedAt (b t : Nat) : Int := ((code b t : Nat) : Int) - 1
theorem decoded_e4 : (List.range 4).map (decodedAt 0xE4) = [-1, 0, 1, 2] := by decide

/-- The scale word as both kernels read it from the block: `p[0] | (p[1] << 8)`. -/
def scaleWord (blk : List Nat) : Nat := blk.getD 0 0 ||| (blk.getD 1 0 <<< 8)
theorem scaleWord_cases : scaleWord [0x00, 0x3C] = 0x3C00 ∧ scaleWord [0x00, 0xBC] = 0xBC00 ∧ scaleWord [0xFF, 0x01, 0xE4] = 0x1FF := by
  decide

/-- The test's `static const uint16_t kScales[]`, picked by `rnd() % 14`. -/
def kScales : Array Nat := #[0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000,
  0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800, 0x1400]
def pickScale (r : Nat) : Nat := kScales[r % 14]!
/-- Whatever rnd() returns, the picked fp16 scale is finite and normal (exponent field 1..30), so no NaN or
subnormal can hide a fault, and it is ±2^e (zero mantissa). -/
theorem picked_normal : (List.range 14).all (fun r => let s := pickScale r
    1 ≤ (s >>> 10) % 32 && (s >>> 10) % 32 ≤ 30 && s % 1024 == 0) = true := by decide
theorem pick_periodic (r : Nat) : pickScale (r + 14) = pickScale r := by
  unfold pickScale; rw [Nat.add_mod_right]
theorem kScales_negative : (kScales.toList.filter (· ≥ 0x8000)).length = 5 := by decide

theorem report (e : Nat) : e / QK * QK + e % QK = e := by unfold QK; omega

/-- The gate: all four codes seen, at least 4 distinct decoded values, no mismatch. -/
def pass (codes distinct bad : Nat) : Bool := codes == 4 && distinct ≥ 4 && bad == 0
theorem pass_iff (c d b : Nat) : pass c d b = true ↔ c = 4 ∧ 4 ≤ d ∧ b = 0 := by simp [pass, and_assoc]
def seen (bs : List Nat) : List Nat := (List.range 4).filter fun c => bs.any fun b => (List.range 4).any fun t => code b t == c
theorem zero_plane_vacuous : (seen [0, 0, 0, 0]).length = 1 := by decide
theorem e4_full : seen [0xE4] = [0, 1, 2, 3] := by decide

/-- `--blocks N`: the run proceeds only for N > 0 (else exit code 2); 200000 blocks are 12.8 M values, 3.6 MB raw. -/
def blocksOk (n : Int) : Bool := decide (0 < n)
theorem blocks_arg : blocksOk 0 = false ∧ blocksOk (-3) = false ∧ blocksOk 200000 = true ∧
    200000 * QK = 12800000 ∧ 200000 * BLOCK_BYTES = 3600000 := by decide

end Baloon.U714.DequantS2Parity

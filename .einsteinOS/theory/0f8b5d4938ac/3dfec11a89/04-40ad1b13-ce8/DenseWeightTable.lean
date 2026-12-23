/-!
# MODULE: dense_weight_table
SOURCES: include/strata/core/weights.hpp
The dense-weight loader: tensors copied from the pack's flat index into one VRAM arena in engine form —
BF16-in-F32 values re-rounded to 16 bits exactly, fp16 scale planes widened to f32 exactly — with each
tensor's plane sizes, provenance and activation contract recorded once in its `WeightRef`.

## Source semantics
* `WeightKind`: Verbatim (0), Bf16InF32 (1: take the high 16 bits, exact), F32 (2), F16InF32 (3: a real
  f32→f16 conversion, not a truncation).
* 90 of the 303 quantized tensors carry fp16 scales; widening them to f32 changes no value and costs
  11,407,360 B (10.88 MiB); the arena always holds 4 B per scale.
* Pack 5.305 GiB dense vs engine 4.067 GiB dense + 0.444 GiB embedding + 10.88 MiB scales = 4.522 GiB.
* A tensor's bytes are its codes, scales and offset planes in that order; `quantized()` ⇔ `code_bits ≠ 0`;
  `wants_q8k()` ⇔ `act_kind = 1`.
* `load` refuses an arena smaller than `pool_bytes`; skipped tensors keep their metadata with no data and
  `resident = false`.

## Form template identifiers
WeightKind → WeightKind, WeightRef → WeightRef, Bf16InF32 → bf16Bits / high16, F16InF32 → f16 bit patterns,
scales_fp16 widening → widenedScaleBytes, LoadReport → engineTotal, pool_bytes / load → loadOk,
skip → skipTensor, act_kind → wantsQ8k, code_bits → quantized
-/

namespace Strata.DenseWeightTable

-- § weight kinds

/-- What the loader does for a tensor. -/
inductive WeightKind
  | verbatim
  | bf16InF32
  | f32
  | f16InF32
  deriving DecidableEq

/-- The index's integer codes. -/
def WeightKind.code : WeightKind → Nat
  | .verbatim => 0
  | .bf16InF32 => 1
  | .f32 => 2
  | .f16InF32 => 3

/-- The four kinds are numbered 0..3, all distinct. -/
theorem kind_codes_distinct :
    [WeightKind.verbatim.code, WeightKind.bf16InF32.code, WeightKind.f32.code, WeightKind.f16InF32.code] =
      [0, 1, 2, 3] := rfl

/-- The code determines the kind. -/
theorem kind_code_injective (a b : WeightKind) (h : a.code = b.code) : a = b := by
  cases a <;> cases b <;> simp_all [WeightKind.code]

-- § re-rounding BF16 held in F32

/-- A bf16 value promoted to f32: its 16 bits become the high half. -/
def bf16Bits (b : Nat) : Nat := b * 65536

/-- The high 16 bits of an f32 bit pattern. -/
def high16 (bits : Nat) : Nat := bits / 65536

/-- Taking the high 16 bits recovers the bf16 value exactly. -/
theorem bf16_roundtrip (b : Nat) : high16 (bf16Bits b) = b := by
  unfold high16 bf16Bits; omega

/-- The promoted value's low half is zero, so nothing is lost by dropping it. -/
theorem bf16_low_zero (b : Nat) : bf16Bits b % 65536 = 0 := by
  unfold bf16Bits; omega

/-- Truncation is wrong for an f16 value in f32: 1.0 is `0x3F800000`, whose high half `0x3F80` is not
f16's 1.0 (`0x3C00`) — hence F16InF32 needs a real conversion. -/
theorem f16_needs_conversion : high16 0x3F800000 = 0x3F80 ∧ (0x3F80 : Nat) ≠ 0x3C00 := by decide

-- § widened scale planes

/-- 90 of the 303 quantized tensors carry fp16 scales. -/
theorem fp16_scale_tensors : 90 < 303 ∧ 303 - 90 = 213 := by decide

/-- Every scale takes 4 B in the arena. -/
def scaleBytesArena (nScales : Nat) : Nat := 4 * nScales

/-- Widening an fp16 plane doubles its size. -/
theorem widen_doubles (nScales : Nat) : scaleBytesArena nScales = 2 * (2 * nScales) := by
  unfold scaleBytesArena; omega

/-- Assuming 4 B per pack scale for an fp16 plane overstates the pack plane by exactly its own size. -/
theorem wrong_width_error (nScales : Nat) : scaleBytesArena nScales - 2 * nScales = 2 * nScales := by
  unfold scaleBytesArena; omega

/-- 11,407,360 B is 10.88 MiB (between 10.87 and 10.89). -/
theorem widened_mib : 1087 * 1048576 ≤ 11407360 * 100 ∧ 11407360 * 100 < 1089 * 1048576 := by decide

/-- Engine total in thousandths of a GiB: 4.067 + 0.444 + 0.011 = 4.522 GiB. -/
theorem engine_total : 4067 + 444 + 11 = 4522 := by decide

/-- 10.88 MiB is 0.0106 GiB, which rounds to the 0.011 used above. -/
theorem scales_in_gib : 10 * 1024 ≤ 1088 * 10 ∧ 1088 * 10 < 11 * 1024 := by decide

/-- Re-rounding saves 1.238 GiB of dense weights against the pack's 5.305. -/
theorem dense_saving : 5305 - 4067 = 1238 := by decide

-- § the WeightRef

/-- The fields of a `WeightRef` the theory reasons about. -/
structure WeightRef where
  bytes : Nat
  codesBytes : Nat
  scalesBytes : Nat
  offsetBytes : Nat
  codeBits : Nat
  actKind : Nat
  resident : Bool
  hasData : Bool

/-- `quantized()`. -/
def quantized (w : WeightRef) : Bool := w.codeBits != 0

/-- `wants_q8k()`. -/
def wantsQ8k (w : WeightRef) : Bool := w.actKind == 1

/-- The loader's layout invariant: the three planes, in order, are the whole tensor. -/
def planesOk (w : WeightRef) : Prop := w.codesBytes + w.scalesBytes + w.offsetBytes = w.bytes

/-- The scale plane starts where the code plane ends. -/
def scalesStart (w : WeightRef) : Nat := w.codesBytes

/-- The offset plane starts after both. -/
def offsetStart (w : WeightRef) : Nat := w.codesBytes + w.scalesBytes

/-- The offset plane ends exactly at the tensor's end. -/
theorem offset_ends_at_bytes (w : WeightRef) (h : planesOk w) : offsetStart w + w.offsetBytes = w.bytes := by
  unfold offsetStart; unfold planesOk at h; omega

/-- A form with no offset plane ends at the end of its scales. -/
theorem no_offset_layout (w : WeightRef) (h : planesOk w) (h0 : w.offsetBytes = 0) :
    w.codesBytes + w.scalesBytes = w.bytes := by
  unfold planesOk at h; omega

/-- A tensor with code bits is quantized; F32 / BF16 tensors (code bits 0) are not. -/
theorem quantized_iff (w : WeightRef) : quantized w = true ↔ w.codeBits ≠ 0 := by
  simp [quantized]

/-- Activation kind 1 is Q8_K and kind 0 is Q8_0. -/
theorem wants_q8k_iff (w : WeightRef) : wantsQ8k w = true ↔ w.actKind = 1 := by
  simp [wantsQ8k]

-- § loading

/-- `load` checks the arena against `pool_bytes` instead of trusting the caller. -/
def loadOk (arenaBytes poolBytes : Nat) : Bool := poolBytes ≤ arenaBytes

/-- An arena smaller than the index asks for is refused before any device write. -/
theorem load_refuses_small (a p : Nat) (h : a < p) : loadOk a p = false := by
  simp [loadOk]; omega

/-- An arena of exactly `pool_bytes` is enough. -/
theorem load_exact_ok (p : Nat) : loadOk p p = true := by simp [loadOk]

/-- Skipping a tensor keeps its metadata, drops its data, and marks it non-resident. -/
def skipTensor (w : WeightRef) : WeightRef := { w with hasData := false, resident := false }

/-- A skipped tensor has no data and is not resident. -/
theorem skipped_not_resident (w : WeightRef) :
    (skipTensor w).hasData = false ∧ (skipTensor w).resident = false := ⟨rfl, rfl⟩

/-- …but its shape and form metadata stay valid. -/
theorem skipped_keeps_metadata (w : WeightRef) :
    (skipTensor w).bytes = w.bytes ∧ (skipTensor w).codeBits = w.codeBits ∧ (skipTensor w).actKind = w.actKind :=
  ⟨rfl, rfl, rfl⟩

/-- With skips, the compacted arena is the sum of the remaining tensors' sizes, never more than the full one. -/
theorem compacted_le (kept skipped : Nat) : kept ≤ kept + skipped := Nat.le_add_right _ _

end Strata.DenseWeightTable

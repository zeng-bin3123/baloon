/-!
# MODULE: native_quant_mmvq
SOURCES: include/strata/kernels/native_mmvq.hpp
Storage and dispatch contract of the native GGUF MMVQ kernels pinned to llama.cpp 3cf03257: the supported
GGML type IDs, their block sizes and byte counts, the Q8_1 activation scratch, the column layout for
1..8 tokens, and the multi-column exactness switch.

## Source semantics
* Supported stable IDs: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, IQ4_XS=23,
  Q2_0=42; the capability query returns false for anything else, byte-count and launch helpers throw.
* Block geometry: Q3_K 110, Q4_K 144, Q5_K 176, Q6_K 210, IQ4_XS 136 bytes per 256; Q2_0 18 per 64;
  Q4_0/IQ4_NL 18, Q5_0 22, Q8_0 34 per 32. Weights stay unmodified row-major GGUF blocks.
* n_in must be a positive multiple of the type's block (32, 64 or 256); n_out positive; ncols 1..8.
* Q8_1 scratch is 36 bytes per 32 elements per column with no row padding; column j of x is at j·n_in, its Q8_1
  blocks at j·n_in/32, its output at j·n_out.
* `native_mmvq_set_multi_exact(true)` (default) makes every column bitwise equal to a single-column call.
* One quantization can serve several weight matrices sharing an input; Q8_1 keeps the FP16 sum of the ORIGINAL
  floats rather than reconstructing it from the quantized integers.

## Form template identifiers
ggml type id → `GgmlType`/`typeId`; native_mmvq_supported → `supported`; block size → `blockElems`,
block bytes → `blockBytes`; native_mmvq_weight_bytes → `weightBytes`; native_q8_1_bytes → `q81Bytes`;
column layout → `xCol`/`qCol`/`yCol`; multi-exact → `mmvqMulti`; Q8_1 block sum → `q81Sum`.
-/

namespace Strata.NativeMmvq

-- § types

/-- The ten native formats. -/
inductive GgmlType | q4_0 | q5_0 | q8_0 | q3_k | q4_k | q5_k | q6_k | iq4_nl | iq4_xs | q2_0
  deriving DecidableEq, Repr

/-- Stable GGML type IDs. -/
def typeId : GgmlType → Nat
  | .q4_0 => 2 | .q5_0 => 6 | .q8_0 => 8 | .q3_k => 11 | .q4_k => 12 | .q5_k => 13
  | .q6_k => 14 | .iq4_nl => 20 | .iq4_xs => 23 | .q2_0 => 42

/-- Decode an ID; unsupported IDs give `none`. -/
def ofId : Nat → Option GgmlType
  | 2 => some .q4_0 | 6 => some .q5_0 | 8 => some .q8_0 | 11 => some .q3_k | 12 => some .q4_k
  | 13 => some .q5_k | 14 => some .q6_k | 20 => some .iq4_nl | 23 => some .iq4_xs | 42 => some .q2_0
  | _ => none

/-- `native_mmvq_supported` — total, never throws. -/
def supported (id : Nat) : Bool := (ofId id).isSome

/-- IDs round-trip: every format's ID decodes back to it. -/
theorem ofId_typeId (t : GgmlType) : ofId (typeId t) = some t := by cases t <;> rfl
/-- Every listed format is supported. -/
theorem supported_listed (t : GgmlType) : supported (typeId t) = true := by simp [supported, ofId_typeId]
/-- Exactly the ten IDs are supported among 0..63 (e.g. F16 = 1, Q4_1 = 3 and Q8_K = 15 are not). -/
theorem supported_exactly : (List.range 64).filter supported = [2, 6, 8, 11, 12, 13, 14, 20, 23, 42] := by decide
/-- Distinct formats have distinct IDs. -/
theorem typeId_injective (a b : GgmlType) (h : typeId a = typeId b) : a = b := by
  have := ofId_typeId a; rw [h, ofId_typeId] at this; exact (Option.some.inj this).symm

-- § block geometry

/-- Elements per block. -/
def blockElems : GgmlType → Nat
  | .q4_0 | .q5_0 | .q8_0 | .iq4_nl => 32
  | .q2_0 => 64
  | _ => 256

/-- Bytes per block. -/
def blockBytes : GgmlType → Nat
  | .q3_k => 110 | .q4_k => 144 | .q5_k => 176 | .q6_k => 210 | .iq4_xs => 136
  | .q2_0 => 18 | .q4_0 => 18 | .iq4_nl => 18 | .q5_0 => 22 | .q8_0 => 34

/-- "Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and IQ4_XS=136 bytes per 256 elements". -/
theorem kquant_blocks : (blockElems .q3_k, blockBytes .q3_k) = (256, 110) ∧ (blockElems .q4_k, blockBytes .q4_k) = (256, 144) ∧
    (blockElems .q5_k, blockBytes .q5_k) = (256, 176) ∧ (blockElems .q6_k, blockBytes .q6_k) = (256, 210) ∧
    (blockElems .iq4_xs, blockBytes .iq4_xs) = (256, 136) := by decide
/-- "Q2_0 is 18 bytes per 64 elements". -/
theorem q2_0_block : (blockElems .q2_0, blockBytes .q2_0) = (64, 18) := rfl
/-- "Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements". -/
theorem legacy_blocks : blockBytes .q4_0 = 18 ∧ blockBytes .iq4_nl = 18 ∧ blockBytes .q5_0 = 22 ∧ blockBytes .q8_0 = 34 ∧
    blockElems .q4_0 = 32 ∧ blockElems .iq4_nl = 32 ∧ blockElems .q5_0 = 32 ∧ blockElems .q8_0 = 32 := by decide
/-- Bits per weight in eighths: Q4_K = 4.5 bpw, Q2_0 = 2.25 bpw, Q8_0 = 8.5 bpw. -/
theorem bits_per_weight : blockBytes .q4_k * 8 * 8 / blockElems .q4_k = 36 ∧
    blockBytes .q2_0 * 8 * 8 / blockElems .q2_0 = 18 ∧ blockBytes .q8_0 * 8 * 8 / blockElems .q8_0 = 68 := by decide

/-- Shape validity: n_in a positive multiple of the block, n_out positive, ncols in 1..8. -/
def validShape (t : GgmlType) (nIn nOut ncols : Nat) : Prop :=
  0 < nIn ∧ nIn % blockElems t = 0 ∧ 0 < nOut ∧ 1 ≤ ncols ∧ ncols ≤ 8

/-- "n_in must be a positive multiple of 32 for … Q4_0/Q5_0/Q8_0/IQ4_NL": 640 is accepted for Q8_0 … -/
theorem n640_ok_q8_0 : validShape .q8_0 640 2560 1 := by simp [validShape, blockElems]
/-- … and refused for a K-quant (256 does not divide 640). -/
theorem n640_bad_q4_k : ¬ validShape .q4_k 640 2560 1 := by simp [validShape, blockElems]
/-- ncols above 8 is outside the plan v0.3 P3 range. -/
theorem ncols_max : ¬ validShape .q4_k 2560 2560 9 := by simp [validShape, blockElems]

/-- `native_mmvq_weight_bytes`: unmodified row-major blocks; unsupported IDs give `none` (the C++ throws). -/
def weightBytes (id nIn nOut : Nat) : Option Nat :=
  (ofId id).map fun t => nOut * (nIn / blockElems t) * blockBytes t

/-- "Unsupported IDs throw in the byte-count and launch helpers". -/
theorem weight_bytes_unsupported : weightBytes 1 2560 2560 = none := rfl
/-- Example: a 2560×2560 Q4_K matrix is 2560 rows × 10 blocks × 144 bytes. -/
theorem weight_bytes_q4k : weightBytes 12 2560 2560 = some 3686400 := rfl
/-- Row-major rows: row r starts r·(n_in/blk)·bytes into the weight. -/
theorem row_major (t : GgmlType) (nIn r : Nat) :
    (r + 1) * (nIn / blockElems t) * blockBytes t = r * (nIn / blockElems t) * blockBytes t + (nIn / blockElems t) * blockBytes t := by
  simp [Nat.add_mul]

-- § Q8_1 scratch and columns

/-- `native_q8_1_bytes(n_in, ncols)`: 36 bytes per 32 elements per column, no padding. -/
def q81Bytes (nIn : Nat) (ncols : Nat := 1) : Nat := ncols * (nIn / 32 * 36)

/-- "Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here". -/
theorem q81_per_block : q81Bytes 32 = 36 ∧ q81Bytes 2560 = 2880 ∧ q81Bytes 2560 8 = 8 * 2880 := by decide
/-- The default ncols is 1. -/
theorem q81_default_one (n : Nat) : q81Bytes n = q81Bytes n 1 := rfl

/-- Column j of the activation starts at `j * n_in`. -/
def xCol (nIn j : Nat) : Nat := j * nIn
/-- Its Q8_1 blocks start at block `j * n_in / 32`. -/
def qCol (nIn j : Nat) : Nat := j * nIn / 32
/-- Output column j starts at `j * n_out`. -/
def yCol (nOut j : Nat) : Nat := j * nOut

/-- Columns are contiguous and back to back. -/
theorem columns_contiguous (nIn j : Nat) : xCol nIn (j + 1) = xCol nIn j + nIn := by simp [xCol, Nat.add_mul]
/-- With n_in a multiple of 32, column j's Q8_1 blocks begin exactly after column j−1's. -/
theorem q_columns_contiguous (nIn j : Nat) (h : nIn % 32 = 0) : qCol nIn (j + 1) = qCol nIn j + nIn / 32 := by
  simp only [qCol, Nat.add_mul, Nat.one_mul]; omega
/-- Output columns are back to back. -/
theorem y_columns_contiguous (nOut j : Nat) : yCol nOut (j + 1) = yCol nOut j + nOut := by simp [yCol, Nat.add_mul]
/-- The scratch for ncols columns is exactly ncols single-column scratches. -/
theorem q81_columns (nIn ncols : Nat) : q81Bytes nIn ncols = ncols * q81Bytes nIn := by simp [q81Bytes]

-- § multi-column exactness

/-- Abstract single-column MMVQ: an output column from an activation column. -/
abbrev Single := (Nat → Int) → (Nat → Int)

/-- Multi-column MMVQ in the exact layout: apply the single-column kernel to each column. -/
def mmvqMultiExact (k : Single) (cols : Nat → (Nat → Int)) : Nat → (Nat → Int) := fun j => k (cols j)

/-- Global switch, default `true`. -/
structure MultiSetting where
  exact : Bool := true

/-- "true (default): the ncols == 1 layout". -/
theorem multi_exact_default : (MultiSetting.mk true) = {} := rfl
/-- "every column bitwise equal to a single-column call". -/
theorem multi_exact_bitwise (k : Single) (cols : Nat → (Nat → Int)) (j : Nat) :
    mmvqMultiExact k cols j = k (cols j) := rfl
/-- The upstream table only promises equality "to float rounding": in the model, a variant that agrees within
`tol` is still not required to be bitwise; the exact one is (tolerance 0). -/
theorem exact_is_zero_tolerance (k : Single) (cols : Nat → (Nat → Int)) (j i : Nat) :
    (mmvqMultiExact k cols j i - k (cols j) i).natAbs = 0 := by simp [mmvqMultiExact]

-- § Q8_1 quantization

/-- A Q8_1 block's stored sum is computed from the ORIGINAL floats. -/
def q81Sum (orig : List Int) : Int := orig.foldl (· + ·) 0
/-- The rejected alternative: reconstruct the sum as `d · Σ q`. -/
def q81SumRecon (d : Int) (qs : List Int) : Int := d * qs.foldl (· + ·) 0

/-- "it does not reconstruct that sum from the quantized integers": the two differ whenever quantization
loses information (original [3, 4] quantized with d = 2 to [1, 2]). -/
theorem sum_from_original : q81Sum [3, 4] = 7 ∧ q81SumRecon 2 [1, 2] = 6 := by decide

/-- "One quantization may serve multiple weight matrices sharing the same input": the quantized image is a
function of the input alone, so two GEMVs on one image equal two GEMVs each quantizing it again. -/
theorem quantize_shared {X Q Y : Type} (quant : X → Q) (gA gB : Q → Y) (x : X) :
    (gA (quant x), gB (quant x)) = (let q := quant x; (gA q, gB q)) := rfl

end Strata.NativeMmvq

/-!
# MODULE: native_quant_mmvq (unit u9a6a9e62a8)
SOURCES: include/ref/kernels/native_mmvq.hpp
Port of the native GGUF MMVQ storage and dispatch contract: type IDs, block geometry,
Q8_1 scratch layout, column addressing, multi-exact switch, quantization semantics.
Implements the reference spec with table-driven definitions and omega/native_decide proofs.
-/

namespace U9a6.NativeMmvq

-- § type catalogue

/-- GGML quantization formats handled by the native MMVQ path. -/
inductive Fmt where
  | q4_0 | q5_0 | q8_0 | q3_k | q4_k | q5_k | q6_k | iq4_nl | iq4_xs | q2_0
  deriving DecidableEq, Repr, Inhabited

/-- Stable integer code assigned to each format by ggml. -/
def Fmt.code : Fmt → Nat
  | .q4_0  => 2
  | .q5_0  => 6
  | .q8_0  => 8
  | .q3_k  => 11
  | .q4_k  => 12
  | .q5_k  => 13
  | .q6_k  => 14
  | .iq4_nl => 20
  | .iq4_xs => 23
  | .q2_0  => 42

/-- The ten valid codes as a list, used to build the reverse map. -/
private def validCodes : List (Nat × Fmt) :=
  [(2, .q4_0), (6, .q5_0), (8, .q8_0), (11, .q3_k), (12, .q4_k),
   (13, .q5_k), (14, .q6_k), (20, .iq4_nl), (23, .iq4_xs), (42, .q2_0)]

/-- Reverse lookup: decode a numeric ID back to a format. -/
def Fmt.ofCode (n : Nat) : Option Fmt := (validCodes.find? (·.1 == n)).map (·.2)

/-- `native_mmvq_supported`: the dispatcher accepts exactly these IDs. -/
def isSupported (n : Nat) : Bool := (Fmt.ofCode n).isSome

/-- Code → Fmt → Code is the identity. -/
theorem code_roundtrip (f : Fmt) : Fmt.ofCode (Fmt.code f) = some f := by
  cases f <;> native_decide

/-- A supported code always round-trips. -/
theorem supported_of_fmt (f : Fmt) : isSupported (Fmt.code f) = true := by
  unfold isSupported; rw [code_roundtrip]; rfl

/-- The support set among [0, 64) is exactly the ten native codes. -/
theorem support_set : (List.range 64).filter isSupported =
    [2, 6, 8, 11, 12, 13, 14, 20, 23, 42] := by native_decide

/-- No two formats share a code. -/
theorem code_injective : ∀ a b : Fmt, Fmt.code a = Fmt.code b → a = b := by
  intro a b h
  have ha := code_roundtrip a
  have hb := code_roundtrip b
  rw [h] at ha
  exact Option.some.inj (ha.symm.trans hb)

-- § block geometry

/-- Elements packed into one quantization block. -/
def Fmt.elems : Fmt → Nat
  | .q2_0  => 64
  | .q3_k | .q4_k | .q5_k | .q6_k | .iq4_xs => 256
  | _      => 32

/-- Byte size of one quantization block. -/
def Fmt.bytes : Fmt → Nat
  | .q4_0  => 18  | .iq4_nl => 18  | .q5_0 => 22  | .q8_0 => 34
  | .q2_0  => 18  | .q3_k  => 110 | .q4_k => 144 | .q5_k => 176
  | .q6_k  => 210 | .iq4_xs => 136

/-- K-quants: 256-element blocks with their byte sizes. -/
theorem kquant_geometry :
    Fmt.elems .q3_k = 256 ∧ Fmt.bytes .q3_k = 110 ∧
    Fmt.elems .q4_k = 256 ∧ Fmt.bytes .q4_k = 144 ∧
    Fmt.elems .q5_k = 256 ∧ Fmt.bytes .q5_k = 176 ∧
    Fmt.elems .q6_k = 256 ∧ Fmt.bytes .q6_k = 210 ∧
    Fmt.elems .iq4_xs = 256 ∧ Fmt.bytes .iq4_xs = 136 := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Q2_0: 64-element block, 18 bytes. -/
theorem q2_0_geometry : Fmt.elems .q2_0 = 64 ∧ Fmt.bytes .q2_0 = 18 := ⟨rfl, rfl⟩

/-- Legacy 32-element blocks. -/
theorem legacy32_geometry :
    Fmt.bytes .q4_0 = 18 ∧ Fmt.bytes .iq4_nl = 18 ∧
    Fmt.bytes .q5_0 = 22 ∧ Fmt.bytes .q8_0 = 34 ∧
    Fmt.elems .q4_0 = 32 ∧ Fmt.elems .q5_0 = 32 ∧
    Fmt.elems .q8_0 = 32 ∧ Fmt.elems .iq4_nl = 32 := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Bits per weight × 8: Q4_K → 36, Q2_0 → 18, Q8_0 → 68. -/
theorem bpw_eighths :
    Fmt.bytes .q4_k * 64 / Fmt.elems .q4_k = 36 ∧
    Fmt.bytes .q2_0 * 64 / Fmt.elems .q2_0 = 18 ∧
    Fmt.bytes .q8_0 * 64 / Fmt.elems .q8_0 = 68 := by native_decide

-- § shape rules

/-- A launch shape is valid when n_in is a positive block multiple, n_out > 0, and 1 ≤ ncols ≤ 8. -/
def validLaunch (f : Fmt) (nIn nOut ncols : Nat) : Prop :=
  nIn > 0 ∧ nIn % Fmt.elems f = 0 ∧ nOut > 0 ∧ ncols ≥ 1 ∧ ncols ≤ 8

/-- 640 is block-aligned for Q8_0 (block = 32). -/
theorem shape_640_q8 : validLaunch .q8_0 640 2560 1 := by
  constructor; omega; constructor; native_decide; omega

/-- 640 is NOT block-aligned for Q4_K (block = 256). -/
theorem shape_640_bad_q4k : ¬ validLaunch .q4_k 640 2560 1 := by
  intro ⟨_, h2, _, _, _⟩; simp [Fmt.elems] at h2

/-- ncols = 9 exceeds the maximum of 8. -/
theorem shape_ncols9_bad : ¬ validLaunch .q4_k 2560 2560 9 := by
  intro ⟨_, _, _, _, h5⟩; omega

-- § weight byte count

/-- Total bytes for an n_out × n_in weight matrix; `none` for an unsupported type code. -/
def matrixBytes (code nIn nOut : Nat) : Option Nat :=
  (Fmt.ofCode code).map fun f => nOut * (nIn / Fmt.elems f) * Fmt.bytes f

/-- Unsupported type codes yield `none`. -/
theorem matrixBytes_unsup : matrixBytes 1 2560 2560 = none := by native_decide

/-- 2560×2560 Q4_K: 2560 × 10 blocks × 144 bytes = 3 686 400. -/
theorem matrixBytes_q4k : matrixBytes 12 2560 2560 = some 3686400 := by native_decide

/-- Rows are contiguous: row (r+1) starts one row-stride after row r. -/
theorem rows_stride (f : Fmt) (nIn r : Nat) :
    (r + 1) * (nIn / Fmt.elems f) * Fmt.bytes f =
    r * (nIn / Fmt.elems f) * Fmt.bytes f + (nIn / Fmt.elems f) * Fmt.bytes f := by
  ring

-- § Q8_1 activation scratch

/-- Q8_1 blocks in one column of nIn values. -/
def q81Blocks (nIn : Nat) : Nat := nIn / 32

/-- Scratch bytes for `ncols` columns of `nIn` values: 36 bytes per block, no padding. -/
def scratchQ81 (nIn : Nat) (ncols : Nat := 1) : Nat := 36 * q81Blocks nIn * ncols

/-- Concrete scratch sizes: single block, single column of 2560, eight columns of 2560. -/
theorem scratch_sizes :
    scratchQ81 32 = 36 ∧ scratchQ81 2560 = 2880 ∧ scratchQ81 2560 8 = 23040 := by native_decide

/-- Default ncols is 1. -/
theorem scratch_default_col (n : Nat) : scratchQ81 n = scratchQ81 n 1 := by
  simp [scratchQ81, q81Blocks]

-- § column addressing

/-- Float offset of activation column j. -/
def actOffset (nIn j : Nat) : Nat := j * nIn

/-- Q8_1 block index of the start of column j's quantized image. -/
def q81BlockStart (nIn j : Nat) : Nat := j * q81Blocks nIn

/-- Float offset of output column j. -/
def outOffset (nOut j : Nat) : Nat := j * nOut

/-- Activation columns are back-to-back. -/
theorem act_cols_contiguous (nIn j : Nat) :
    actOffset nIn (j + 1) = actOffset nIn j + nIn := by
  simp [actOffset]; ring

/-- Q8_1 block columns are back-to-back when n_in is 32-aligned. -/
theorem q81_cols_contiguous (nIn j : Nat) (h : nIn % 32 = 0) :
    q81BlockStart nIn (j + 1) = q81BlockStart nIn j + q81Blocks nIn := by
  simp [q81BlockStart, q81Blocks]; ring

/-- Output columns are back-to-back. -/
theorem out_cols_contiguous (nOut j : Nat) :
    outOffset nOut (j + 1) = outOffset nOut j + nOut := by
  simp [outOffset]; ring

/-- Multi-column scratch decomposes into per-column scratches. -/
theorem scratch_decompose (nIn nc : Nat) : scratchQ81 nIn nc = nc * scratchQ81 nIn := by
  simp [scratchQ81, q81Blocks]; ring

-- § multi-column exactness


/-- The exact multi-column mode: each column is computed independently. -/
def exactMulti (kern : (Nat → Int) → Nat → Int) (cols : Nat → (Nat → Int)) (j : Nat) : Nat → Int :=
  kern (cols j)

/-- The global multi-exact switch state. -/
structure ExactSwitch where
  enabled : Bool := true

/-- The default is enabled. -/
theorem exact_switch_default : (ExactSwitch.mk true) = {} := rfl

/-- Each column produces the same result as a standalone single-column call. -/
theorem exact_per_column (kern : (Nat → Int) → Nat → Int) (cols : Nat → (Nat → Int)) (j : Nat) :
    exactMulti kern cols j = kern (cols j) := rfl

/-- Zero deviation from single-column reference. -/
theorem exact_zero_dev (kern : (Nat → Int) → Nat → Int) (cols : Nat → (Nat → Int)) (j i : Nat) :
    (exactMulti kern cols j i - kern (cols j) i).natAbs = 0 := by
  simp [exactMulti]

-- § Q8_1 quantization semantics

/-- The block sum recorded in Q8_1 is the sum of original float values. -/
def originalSum (vals : List Int) : Int := vals.foldl Int.add 0

/-- A reconstructed sum from quantized codes would use d · Σ q. -/
def reconstructedSum (d : Int) (codes : List Int) : Int := d * codes.foldl Int.add 0

/-- The two sums diverge when quantization is lossy: [3,4] → sum 7, but d=2, codes=[1,2] → 6. -/
theorem sum_divergence :
    originalSum [3, 4] = 7 ∧ reconstructedSum 2 [1, 2] = 6 := by native_decide

/-- Shared quantization: quantize once, use for multiple weight matrices. -/
theorem shared_quant {X Q Y : Type} (q : X → Q) (fA fB : Q → Y) (x : X) :
    (fA (q x), fB (q x)) = (let v := q x; (fA v, fB v)) := rfl

end U9a6.NativeMmvq

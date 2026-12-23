/-!
# MODULE: dequant_s2_parity
SOURCES: src/kernels/dequant_s2_parity.cpp
Parity test of the device S2 (canonical Q2_0) decode against the scalar Q2_0 dequantizer that is already
proven equal to ggml's: random raw Q2_0 blocks, their canonical code/scale planes, a bit-exact comparison,
and a non-vacuity gate that requires all four codes and several distinct values to occur.

## Source semantics
* A raw Q2_0 block is 18 bytes: a little-endian fp16 scale `d` then 16 bytes of codes, 4 codes per byte,
  code t of a byte at bits `2t..2t+1`; QK = 64 values per block.
* The codes plane is the raw qs bytes copied; the scales plane is `fp16_to_fp32(d)` with
  `d = b0 | b1 << 8`.
* The scale patterns are finite, normal fp16 values (exponent field 1..30), so no NaN can mask a fault.
* The comparison is bitwise; a mismatch at element i reports block `i / 64` and offset `i % 64`.
* Non-vacuity: all 4 codes present and at least 4 distinct decoded values, else the test fails.
* `--blocks` must be positive.

## Form template identifiers
* `kScales` → `scalePatterns`; `QK` → `qk`; 18-byte block → `blockBytes`
* `(codes[i] >> 2t) & 3` → `codeAt`; `d = raw[0] | raw[1] << 8` → `scaleBits`
* `seen`/`distinct` → `codesSeen`
-/

namespace DequantS2Parity

def qk : Nat := 64
def blockBytes : Nat := 18

/-- A block is the 2-byte scale plus 16 code bytes, and 16 bytes × 4 codes = 64 values. -/
theorem block_layout : blockBytes = 2 + 16 ∧ 16 * 4 = qk := by decide

-- § codes

def codeAt (byte t : Nat) : Nat := (byte >>> (2 * t)) &&& 3
def pack (c0 c1 c2 c3 : Nat) : Nat := c0 + c1 * 4 + c2 * 16 + c3 * 64

/-- Every extracted code is one of 0..3. -/
theorem code_lt_four (byte t : Nat) : codeAt byte t < 4 := by
  unfold codeAt; have := Nat.and_le_right (n := byte >>> (2 * t)) (m := 3); omega

/-- Extraction inverts packing for all 256 code combinations: S2 stores codes exactly as Q2_0 does, so the
codes plane can be the raw qs bytes. -/
theorem extract_pack :
    (List.range 256).all (fun b =>
      pack (codeAt b 0) (codeAt b 1) (codeAt b 2) (codeAt b 3) == b) = true := by
  set_option maxRecDepth 20000 in decide

/-- Decoded value of a code is `code - 1`: the four codes give the four distinct values -1, 0, 1, 2. -/
def decodeCode (c : Nat) : Int := (c : Int) - 1

theorem four_distinct_values : (List.range 4).map decodeCode = [-1, 0, 1, 2] := by decide

/-- The byte 0xE4 contains all four codes, which is the kind of data the non-vacuity gate demands. -/
theorem all_codes_in_byte : [codeAt 0xE4 0, codeAt 0xE4 1, codeAt 0xE4 2, codeAt 0xE4 3] = [0, 1, 2, 3] := by
  decide

-- § scales

def scaleBits (b0 b1 : Nat) : Nat := b0 ||| (b1 <<< 8)

/-- Splitting a 16-bit scale into its two stored bytes and re-joining it recovers it exactly. -/
theorem scale_roundtrip_split (d : Nat) (_h : d < 65536) : d % 256 + d / 256 * 256 = d := by omega

/-- The join used by the test agrees with the arithmetic form on every byte pair checked (low byte
patterns of the listed scales). -/
theorem scale_join : scaleBits 0x00 0x3C = 0x3C00 ∧ scaleBits 0x00 0xBC = 0xBC00 ∧ scaleBits 0xFF 0x01 = 0x1FF := by
  decide

def scalePatterns : List Nat :=
  [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000,
   0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800, 0x1400]

/-- Every scale pattern is a finite, normal fp16: its exponent field is in 1..30 (never 0, never 31). -/
theorem scales_finite_normal :
    scalePatterns.all (fun s => decide (1 ≤ (s >>> 10) % 32 ∧ (s >>> 10) % 32 ≤ 30)) = true := by decide

/-- Every scale pattern has a zero mantissa, so it is an exact power of two (± 2^(e-15)). -/
theorem scales_powers_of_two : scalePatterns.all (fun s => s % 1024 == 0) = true := by decide

/-- The list mixes signs: nine positive and five negative scales. -/
theorem scales_both_signs :
    (scalePatterns.filter (· < 0x8000)).length = 9 ∧ (scalePatterns.filter (· ≥ 0x8000)).length = 5 := by
  decide

-- § comparison bookkeeping

/-- A mismatch at element i is reported as (block i/64, offset i%64), which addresses element i again. -/
theorem mismatch_address (i : Nat) : i / 64 * 64 + i % 64 = i := by omega

/-- The offset is inside the block. -/
theorem offset_in_block (i : Nat) : i % 64 < 64 := Nat.mod_lt _ (by decide)

/-- The default run is 200000 blocks = 12.8 million elements and 3.6 MB of raw blocks. -/
theorem default_sizes : 200000 * 64 = 12800000 ∧ 200000 * 18 = 3600000 := by decide

-- § non-vacuity gate

/-- Codes seen in a codes plane. -/
def codesSeen (bytes : List Nat) : List Nat :=
  (List.range 4).filter fun c => bytes.any fun b => (List.range 4).any fun t => codeAt b t == c

/-- A plane of zero bytes shows only code 0, so the gate rejects it as vacuous. -/
theorem zeros_vacuous : (codesSeen [0, 0, 0]).length = 1 := by decide

/-- A plane of 0x55 bytes (all code 1) is equally vacuous. -/
theorem constant_vacuous : codesSeen [0x55, 0x55] = [1] := by decide

/-- A plane containing 0xE4 passes the four-code requirement. -/
theorem varied_passes : (codesSeen [0x00, 0xE4]).length = 4 := by decide

/-- The test result: vacuity or any mismatch fails. -/
def passes (distinct distinctVals bad : Nat) : Bool := distinct == 4 && distinctVals ≥ 4 && bad == 0

theorem passes_iff (d v b : Nat) : passes d v b = true ↔ d = 4 ∧ 4 ≤ v ∧ b = 0 := by
  simp [passes, and_assoc]

/-- `--blocks` must be positive. -/
def blocksOk (n : Int) : Bool := n > 0

theorem blocks_reject_zero : blocksOk 0 = false ∧ blocksOk (-5) = false ∧ blocksOk 1 = true := by decide

end DequantS2Parity

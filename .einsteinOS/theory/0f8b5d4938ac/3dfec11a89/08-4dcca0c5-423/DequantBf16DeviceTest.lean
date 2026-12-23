/-!
# MODULE: dequant_bf16_device_test
SOURCES: src/kernels/dequant_bf16_test.cpp
The device dequantizers (FP32 and BF16 outputs) checked against the artifact's validated CPU dequantizers
on the first four rows of the first two-dimensional tensor of every quantized type in the GGUF shards.

## Source semantics
* `cpu_block` dispatches ggml type ids {2,6,8,11,12,13,14,20,23,42} to their scalar dequantizers and
  rejects every other id.
* `bf16_to_f32` places the 16 BF16 bits in the high half of an f32 word: `bits << 16`.
* A row is `cols / be` blocks of `bb` bytes; block b of row r starts at `r*row_bytes + b*bb`.
* At most 4 rows per type, and each type is checked once (the first tensor of that type wins).
* FP32 path: `|gpu - ref| ≤ 1e-6·|ref| + 1e-30`; BF16 path: `|bf16 - ref| ≤ 2^-8·|ref| + 1e-30`, half
  a BF16 ulp (8 significant bits).
* Exit code 1 iff some checked type failed.

## Form template identifiers
* `cpu_block` → `cpuSupported`; `bf16_to_f32` → `bf16ToF32Bits`
* `row_bytes` → `rowBytes`; `done` map → `firstOfEachType`; `fails` → `exitCode`
-/

namespace DequantBf16DeviceTest

-- § type dispatch

def cpuTypes : List Nat := [2, 6, 8, 11, 12, 13, 14, 20, 23, 42]

/-- `cpu_block` returns true exactly for the ten listed types. -/
def cpuSupported (t : Nat) : Bool := cpuTypes.contains t

/-- The ten types are Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q2_0 by ggml id, and no
id in 0..63 outside the list is accepted. -/
theorem dispatch_exact :
    (List.range 64).filter cpuSupported = cpuTypes := by decide

/-- Ten distinct types. -/
theorem ten_types : cpuTypes.length = 10 ∧ cpuTypes.Nodup := by decide

-- § BF16 bits

def bf16ToF32Bits (h : Nat) : Nat := h * 65536

/-- The widened word keeps the BF16 bits in its high half … -/
theorem bf16_high (h : Nat) : bf16ToF32Bits h / 65536 = h := by simp [bf16ToF32Bits]

/-- … and zeros in its low half, so widening is exact. -/
theorem bf16_low (h : Nat) : bf16ToF32Bits h % 65536 = 0 := by simp [bf16ToF32Bits]

/-- A 16-bit pattern widens into a 32-bit word. -/
theorem bf16_fits (h : Nat) (hh : h < 65536) : bf16ToF32Bits h < 2 ^ 32 := by
  simp [bf16ToF32Bits]; omega

-- § row and block geometry

def rowBytes (cols be bb : Nat) : Nat := cols / be * bb

/-- Block b of row r ends inside row r: `r*rowBytes + b*bb + bb ≤ (r+1)*rowBytes`. -/
theorem block_in_row (cols be bb r b : Nat) (hb : b < cols / be) :
    r * rowBytes cols be bb + b * bb + bb ≤ (r + 1) * rowBytes cols be bb := by
  unfold rowBytes
  have : (b + 1) * bb ≤ cols / be * bb := Nat.mul_le_mul_right _ hb
  rw [Nat.add_mul, Nat.one_mul] at this
  rw [Nat.add_mul, Nat.one_mul]; omega

/-- Output element of block b of row r lands at `r*cols + b*be + t`, inside row r's cols values. -/
theorem out_in_row (cols be r b t : Nat) (hb : b < cols / be) (ht : t < be) :
    r * cols + b * be + t < (r + 1) * cols := by
  have h1 : (b + 1) * be ≤ cols / be * be := Nat.mul_le_mul_right _ hb
  have h2 : cols / be * be ≤ cols := Nat.div_mul_le_self _ _
  rw [Nat.add_mul, Nat.one_mul] at h1
  rw [Nat.add_mul, Nat.one_mul]; omega

/-- At most four rows are copied per type. -/
theorem at_most_four (shape1 : Nat) : min 4 shape1 ≤ 4 := Nat.min_le_left _ _

-- § one check per type

/-- The `done` map keeps the first tensor of each type and skips the rest. -/
def firstOfEachType : List Nat → List Nat → List Nat
  | [], acc => acc
  | t :: ts, acc => if acc.contains t then firstOfEachType ts acc else firstOfEachType ts (acc ++ [t])

/-- Repeated types in tensor order are each checked once, in order of first appearance. -/
theorem once_per_type : firstOfEachType [12, 14, 12, 8, 14, 42] [] = [12, 14, 8, 42] := by decide

-- § tolerances

/-- Rounding an integer to the nearest multiple of 2^k is within half a step, the BF16 bound
`ldexp(|ref|, -8)` scaled to integers (k = 8 for 8 significant bits below the ulp). -/
theorem round_half_step (x : Nat) :
    let r := (x + 128) / 256 * 256
    r ≤ x + 128 ∧ x ≤ r + 128 := by
  intro r; simp only [r]; omega

/-- The BF16 bound 2^-8 is 2^16 times looser than f32's implied 2^-24 and the FP32 tolerance 1e-6 lies
between f32's ulp 2^-23 ≈ 1.19e-7 and 2^-8: in units of 1e-9, 119 < 1000 < 3906250. -/
theorem tolerance_order : 119 < 1000 ∧ 1000 < 3906250 ∧ 1000000000 / 256 = 3906250 := by decide

-- § exit status

def exitCode (fails : Nat) : Nat := if fails = 0 then 0 else 1

/-- Exit 0 exactly when no type failed. -/
theorem exit_zero_iff (f : Nat) : exitCode f = 0 ↔ f = 0 := by
  unfold exitCode; split <;> simp_all

/-- A type fails if either its FP32 or BF16 path has a bad element. -/
theorem type_ok_iff (badF badH : Nat) : (badF == 0 && badH == 0) = true ↔ badF = 0 ∧ badH = 0 := by
  simp

end DequantBf16DeviceTest

/-!
# MODULE: activation_quantizer_q8_parity
SOURCES: src/kernels/quantize_act_parity.cpp
P2.S2's byte-level parity test for the Q8_0 and Q8_K activation quantizers against host transcriptions of
`ref/quant.py::q8_0` and ggml's `quantize_row_q8_K_ref`, plus the fp16 overflow/subnormal regressions.

## Source semantics
Q8_0: 34 bytes per 32 elements (`fp16 d`, `int8 qs[32]`), `d32 = amax/127`, quants divide by `d32` (not the
stored `d16`), round with `rint` and clip to [-128, 127]; an all-zero block is all-zero bytes; the round trip
is `q * d16`.  Q8_K: 292 bytes per 256 (`f32 d`, `int8 qs[256]`, `int16 bsums[16]`), `iscale = -127/max`
where `max` is the FIRST element of largest magnitude, quants by `nearest_int` (round half to even via the
12582912 magic number) clamped above at 127, `bsums` are sums of 16 quants, `d = 1/iscale`.  The check is on
the BYTES: comparing values would miss quantizer-integer differences.

## Form template identifiers
`reference_q8_0` → q8_0_block; `reference_q8_K` → q8_k_block; `nearest_int_host` → nearest_int_magic;
`run_case`/`run_case_k` → byte_compare; `f16_from_f32` → f16_of_f32_bits.
-/

namespace Strata.QuantizeAct

-- § Block layouts

/-- Q8_0 block bytes: an fp16 scale and 32 int8 quants. -/
def Q8_0_BYTES : Nat := 2 + 32
/-- Q8_K block bytes: an f32 scale, 256 int8 quants and 16 int16 block sums. -/
def Q8_K_BYTES : Nat := 4 + 256 + 16 * 2

/-- "34 bytes per 32 elements" and "292 bytes / 256 elements". -/
theorem block_sizes : Q8_0_BYTES = 34 ∧ Q8_K_BYTES = 292 := by decide

/-- The Q8_K field offsets: d at 0, qs at 4, bsums at 260; "first bad byte" classification is by offset. -/
theorem q8k_offsets : 4 + 256 = 260 ∧ 260 + 32 = Q8_K_BYTES := by decide

/-- Which Q8_K field a byte offset belongs to. -/
def q8kField (off : Nat) : Nat := if off < 4 then 0 else if off < 260 then 1 else 2

/-- Every offset of the block is in exactly one field, scale first. -/
theorem q8kField_cover : q8kField 0 = 0 ∧ q8kField 3 = 0 ∧ q8kField 4 = 1 ∧ q8kField 259 = 1 ∧
    q8kField 260 = 2 ∧ q8kField 291 = 2 := by decide

/-- The test sizes: 32·4096 elements are 4096 Q8_0 blocks; 256·2048 are 2048 Q8_K blocks (524288 quants). -/
theorem test_sizes : (32 * 4096) / 32 = 4096 ∧ (256 * 2048) / 256 = 2048 ∧ 256 * 2048 = 524288 := by decide

-- § The int8 byte

/-- `(uint8_t)(int8_t) q`: the two's-complement byte of a clipped quant. -/
def toByte (q : Int) : Int := q % 256
/-- Reading the byte back as `int8_t`. -/
def fromByte (b : Int) : Int := if b ≥ 128 then b - 256 else b

/-- A quant clipped to [-128, 127] survives the byte store exactly. -/
theorem byte_roundtrip (q : Int) (h1 : -128 ≤ q) (h2 : q ≤ 127) :
    fromByte (toByte q) = q ∧ 0 ≤ toByte q ∧ toByte q < 256 := by
  refine ⟨?_, by simp only [toByte]; omega, by simp only [toByte]; omega⟩
  unfold fromByte; split <;> (rename_i hc; simp only [toByte] at *; omega)

/-- `clip(q, -128, 127)`. -/
def clip8 (q : Int) : Int := max (-128) (min 127 q)

/-- The clip lands in int8 range. -/
theorem clip8_range (q : Int) : -128 ≤ clip8 q ∧ clip8 q ≤ 127 := by
  simp only [clip8]; omega

/-- The clip is the identity inside the range. -/
theorem clip8_id (q : Int) (h1 : -128 ≤ q) (h2 : q ≤ 127) : clip8 q = q := by
  simp only [clip8]; omega

-- § Rounding: half to even vs half away from zero

/-- Round `t/2` half-to-even (`rint`, `nearest_int`). -/
def roundHalfEven (t : Int) : Int :=
  if t % 2 = 0 then t / 2 else if (t / 2) % 2 = 0 then t / 2 else t / 2 + 1

/-- Round `t/2` half-away-from-zero (`roundf`), for `t ≥ 0`. -/
def roundHalfAway (t : Int) : Int := if t % 2 = 0 then t / 2 else t / 2 + 1

/-- "the two rules disagree for every EVEN k": at `k + 0.5` with `k` even, half-to-even gives `k`, half-away
    gives `k + 1`. -/
theorem ties_disagree_even (k : Int) (hk : k % 2 = 0) (_hpos : 0 ≤ k) :
    roundHalfEven (2 * k + 1) = k ∧ roundHalfAway (2 * k + 1) = k + 1 := by
  simp only [roundHalfEven, roundHalfAway]; constructor <;> (split <;> (try split) <;> omega)

/-- ...and agree for every odd `k`. -/
theorem ties_agree_odd (k : Int) (hk : k % 2 = 1) (_hpos : 0 ≤ k) :
    roundHalfEven (2 * k + 1) = roundHalfAway (2 * k + 1) := by
  simp only [roundHalfEven, roundHalfAway]; split <;> (try split) <;> omega

/-- Away from ties both rules return the exact half. -/
theorem no_tie_exact (k : Int) : roundHalfEven (2 * k) = k ∧ roundHalfAway (2 * k) = k := by
  simp only [roundHalfEven, roundHalfAway]; constructor <;> (split <;> omega)

/-- "the tie fixture discriminates": over `k = j % 100`, half of the ties (the even k) separate the rules,
    above the required third. -/
theorem tie_fixture_fraction : ((List.range 100).filter (fun k => k % 2 == 0)).length = 50 ∧ 3 * 50 ≥ 100 := by
  decide

-- § nearest_int's magic number

/-- `12582912.0f = 1.5 · 2^23`. -/
theorem magic_value : 12582912 = 3 * 2 ^ 22 ∧ 0x4B000000 = 150 * 2 ^ 23 := by decide

/-- For `|v| < 2^22`, `v + 12582912` lies in the binade [2^23, 2^24) whose ulp is 1, so its f32 bits are
    `0x4B000000 + (v + 2^22)` (after rounding); masking the mantissa and subtracting 2^22 returns `v`.
    Here `m' = v + 2^22`. -/
theorem nearest_int_mantissa (m' : Nat) (h : m' < 2 ^ 23) :
    (0x4B000000 + m') &&& (2 ^ 23 - 1) = m' := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  rw [show (0x4B000000 : Nat) = 2 ^ 23 * 150 by decide, Nat.add_comm, Nat.add_mul_mod_self_left]
  exact Nat.mod_eq_of_lt h

/-- The magic decode `(bits & 0x7fffff) - 0x400000` for a value placed by the magic add. -/
def magicDecode (v : Int) : Int :=
  (((0x4B000000 + (v + 2 ^ 22).toNat) &&& 0x7FFFFF : Nat) : Int) - 0x400000

/-- `nearest_int` returns the (already rounded) integer for every `|v| < 2^22`. -/
theorem magicDecode_id (v : Int) (h1 : -(2 ^ 22) ≤ v) (h2 : v < 2 ^ 22) : magicDecode v = v := by
  have hb : (v + 2 ^ 22).toNat < 2 ^ 23 := by omega
  have := nearest_int_mantissa _ hb
  simp only [magicDecode, show (0x7FFFFF : Nat) = 2 ^ 23 - 1 by decide, this]
  omega

-- § The Q8_K scale and quants

/-- Index of the FIRST element of largest magnitude ("STRICTLY greater: ties keep the FIRST maximum"). -/
def argmaxFirst : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv => if x.natAbs > bv.natAbs then argmaxFirst xs (i + 1) i x else argmaxFirst xs (i + 1) best bv

/-- With `127` at position 0 and `-127` later, the first (positive) maximum is kept, so `iscale = -1`. -/
theorem ties_keep_first : argmaxFirst [127, -127, 5] 1 0 127 = 0 := by decide

/-- The sign of the kept maximum matters: picking the later `-127` would flip the sign of every quant. -/
theorem max_sign_matters : (-127 : Int) / 127 ≠ (-127 : Int) / (-127) := by decide

/-- With `iscale = -127/max`, `|iscale·x| ≤ 127` for every `|x| ≤ |max|`, so only the upper clamp
    `min(127, v)` can bind (at `x = -max` rounding can reach 127, never 128). -/
theorem q8k_bound (x mx : Int) (_hm : 0 < mx) (hx : x.natAbs ≤ mx.natAbs) :
    (127 * x).natAbs ≤ 127 * mx.natAbs := by
  rw [Int.natAbs_mul]; simp; omega

/-- `bsums[j]`: the sum of 16 consecutive quants. -/
def bsum (qs : List Int) (j : Nat) : Int := ((qs.drop (16 * j)).take 16).foldl (· + ·) 0

/-- Sixteen sums cover 256 quants. -/
theorem bsums_cover : 256 / 16 = 16 := by decide

/-- A sum of 16 int8 values fits int16: |bsum| ≤ 16·128 = 2048 < 32768. -/
theorem bsum_fits_int16 : 16 * 128 < 32768 := by decide

/-- A block sum is the sum of its quants. -/
theorem bsum_example : bsum ((List.range 32).map (fun i => Int.ofNat i)) 1 = 376 := by decide

/-- "THE -127 TRAP": the rival `-128` scale is a (1 - 127/128) = 0.78% error, above the 0.5% floor. -/
theorem scale_trap_size : 1 * 200 > 128 * 1 ∧ 128 - 127 = 1 := by decide

/-- "172,017 bytes differ, i.e. a third of the quants" of 524288. -/
theorem third_of_quants : 3 * 172017 ≤ 524288 ∧ 524288 < 4 * 172017 := by decide

-- § Q8_0 scale, all-zero block, round trip

/-- An all-zero block: `amax = 0` writes nothing, so all 34 bytes stay zero ("not a division by zero"). -/
def q8_0Zero (amaxIsZero : Bool) (block : List Nat) : List Nat := if amaxIsZero then List.replicate 34 0 else block

/-- The zero block is 34 zero bytes. -/
theorem zero_block (b : List Nat) : q8_0Zero true b = List.replicate 34 0 := rfl

/-- "both sides use the SAME fp16 d, so this is exact when q agrees": equal quants and equal stored scale give
    bit-identical round trips. -/
theorem roundtrip_exact_when_q_agrees (q q' d : Int) (h : q = q') : q * d = q' * d := by rw [h]

/-- Dividing by `d32 = amax/127` (not by the fp16-rounded `d16`) sends the block's largest element to exactly
    ±127: `x / (amax/127) = 127·x/amax`, which is 127 at `x = amax`. -/
theorem amax_maps_to_127 (amax : Int) (h : 0 < amax) : 127 * amax / amax = 127 :=
  Int.mul_ediv_cancel 127 (by omega)

-- § The fp16 conversion regressions

/-- The shared round-to-nearest-even encoder (bit patterns). -/
def f16OfF32 (b : Nat) : Nat :=
  let sign := (b >>> 16) &&& 0x8000
  let e := (b >>> 23) &&& 0xFF
  let man := b &&& 0x7FFFFF
  if e = 0xFF then sign ||| 0x7C00 ||| (if man = 0 then 0 else 0x200)
  else if e ≥ 143 then sign ||| 0x7C00
  else if e ≥ 113 then
    let h := ((e - 112) <<< 10) + (man >>> 13)
    let rem := man &&& 0x1FFF
    sign ||| (if rem > 0x1000 ∨ (rem = 0x1000 ∧ h % 2 = 1) then h + 1 else h)
  else
    let m := if e = 0 then man else man ||| 0x800000
    let sh := if e = 0 then 125 else 126 - e
    let h := m >>> sh
    let rem := m % 2 ^ sh
    let half := 2 ^ (sh - 1)
    sign ||| (if rem > half ∨ (rem = half ∧ h % 2 = 1) then h + 1 else h)

/-- The shipped bug's test `if (exp >= 31)` conflated f32 inf/NaN (raw exponent 255) with finite overflow;
    the fixed encoder separates them: finite overflow is exactly `143 ≤ e < 255`. -/
theorem overflow_vs_infnan : f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0x7FC00000 ≠ 0x7C00 := by decide

/-- The eleven F16Case rows: 1e30, -1e30, 65536, 3e38, 65504, 65519.996, 65520, 65536, 2^-24, 1.0, 0.0. -/
theorem f16_cases :
    f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0xF149F2CA = 0xFC00 ∧ f16OfF32 0x47800000 = 0x7C00 ∧
    f16OfF32 0x7F61B1E6 = 0x7C00 ∧ f16OfF32 0x477FE000 = 0x7BFF ∧ f16OfF32 0x477FEFFF = 0x7BFF ∧
    f16OfF32 0x477FF000 = 0x7C00 ∧ f16OfF32 0x47800000 = 0x7C00 ∧ f16OfF32 0x33800000 = 0x0001 ∧
    f16OfF32 0x3F800000 = 0x3C00 ∧ f16OfF32 0x00000000 = 0x0000 := by decide

/-- "FLT_MAX is 3.4028235e38": 3e38 (0x7F61B1E6) is a finite f32 (exponent below 255). -/
theorem three_e38_finite : (0x7F61B1E6 >>> 23) &&& 0xFF = 254 := by decide

end Strata.QuantizeAct

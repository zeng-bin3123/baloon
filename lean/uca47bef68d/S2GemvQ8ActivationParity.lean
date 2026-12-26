/-!
# MODULE: s2_gemv_q8_activation_parity
SOURCES: src/kernels/s2_gemv_q8_parity.cpp
The Q8_0-activation S2 GEMV: checked against a host reference that dots the device's own Q8_0 activation bytes
with the same 2-bit weights, and the fp16-vs-Q8_0 activation gap measured and required to be visible.

## Source semantics
The activation is quantized once with `quantize_q8_0` (34-byte blocks of 32), and the host decodes element `i`
as `int8(blk[2 + i%32]) · fp16(blk[0] | blk[1] << 8)` from block `i/32`.  Weight element `i` of row `o` is
`(code − 1) · scales[o·(n_in/64) + i/64]`, code at byte `o·(n_in/4) + i/4`, bits `(i%4)·2`.  A row passes at
relative 1e-4 (measured 1.479e-5, spec 1e-3).  The same weights through an fp16 activation must differ by at
least 1e-4 of the reference magnitude, or the test cannot see what it measures; the fp16 activation must come
from a real conversion, not from adding to raw bits.

## Form template identifiers
`act_val` → q8_0_act_decode; `quantize_q8_0` → act_quant; `s2_gemv_q8` → gemv_s2_q8; `s_gemv_split` →
gemv_s2_fp16; `rel_gap` → activation_gap; `f32_to_f16` (local) → local_f16_encoder.
-/

namespace Ref.S2GemvQ8

-- § Shapes

/-- Input width. -/
@[reducible] def N_IN : Nat := 2560
/-- Output rows. -/
@[reducible] def N_OUT : Nat := 64

/-- The activation is 80 Q8_0 blocks (2720 bytes); the weight has 40 groups of 64 per row. -/
theorem act_shapes : N_IN / 32 = 80 ∧ (N_IN / 32) * 34 = 2720 ∧ N_IN / 64 = 40 ∧ N_OUT * N_IN / 4 = 40960 := by
  exact id (by decide)

/-- Each 64-element weight group spans exactly the two activation blocks `2g` and `2g+1`. -/
theorem group_spans_two_blocks (g j : Nat) (_hj : j < 64) : (g * 64 + j) / 32 = 2 * g + j / 32 := by exact id (by omega)

-- § Decoding the activation bytes

/-- The activation element's block offset and quant byte: block `i/32` at `34·(i/32)`, quant at `+2 + i%32`. -/
@[reducible] def actByte (i : Nat) : Nat := (i / 32) * 34 + 2 + i % 32

/-- The quant byte of element `i` lies inside its own 34-byte block, after the 2 scale bytes. -/
theorem actByte_in_block (i : Nat) : (i / 32) * 34 + 2 ≤ actByte i ∧ actByte i < (i / 32) * 34 + 34 := by
  simp only [actByte]; have := Nat.mod_lt i (show 32 > 0 by decide); constructor <;> exact id (by omega)

/-- Distinct elements read distinct bytes. -/
theorem actByte_injective (i j : Nat) (h : actByte i = actByte j) : i = j := by
  simp only [actByte] at h
  have hi := Nat.mod_lt i (show 32 > 0 by decide)
  have hj := Nat.mod_lt j (show 32 > 0 by decide)
  have e1 : i / 32 = j / 32 := by exact id (by omega)
  have e2 : i % 32 = j % 32 := by exact id (by omega)
  have := Nat.div_add_mod i 32; have := Nat.div_add_mod j 32; exact id (by omega)

/-- fp16 → f32 as `act_val` decodes it: "the block scales here are normal", subnormals flush to signed zero. -/
@[reducible] def actScaleBits (d : Nat) : Nat :=
  let sign : Nat := (d &&& 0x8000) <<< 16
  let ex : Nat := (d >>> 10) &&& 0x1F
  let man : Nat := d &&& 0x3FF
  if ex = 0 then sign else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- On normal scales the decode is the exact widening (1.0, 0.5, the largest finite, a full mantissa). -/
theorem actScale_normal : actScaleBits 0x3C00 = 0x3F800000 ∧ actScaleBits 0x3800 = 0x3F000000 ∧
    actScaleBits 0x7BFF = 0x477FE000 ∧ actScaleBits 0x3555 = 0x3EAAA000 := by exact id (by decide)

/-- ...and it flushes subnormal scales, which is why the comment restricts it to normal block scales. -/
theorem actScale_flushes_subnormal : actScaleBits 0x0001 = 0 := by exact id (by decide)

/-- The 2-bit weight code. -/
@[reducible] def wcode (byte i : Nat) : Nat := (byte >>> ((i % 4) * 2)) &&& 3

/-- Weight codes are 0..3, multipliers -1..2. -/
theorem wcode_range (byte i : Nat) : wcode byte i < 4 := by
  have := @Nat.and_le_right (byte >>> ((i % 4) * 2)) 3; unfold wcode; exact id (by omega)

/-- Weight element `i` of row `o` reads code byte `o·(n_in/4) + i/4` and scale `o·(n_in/64) + i/64`. -/
theorem weight_indices (o i : Nat) (ho : o < N_OUT) (hi : i < N_IN) :
    o * (N_IN / 4) + i / 4 < N_OUT * (N_IN / 4) ∧ o * (N_IN / 64) + i / 64 < N_OUT * (N_IN / 64) := by
  simp [N_OUT, N_IN] at *; constructor <;> exact id (by omega)

-- § The gap check and the fixture bug

/-- "if (rel_gap < 1e-4) ... CANNOT see the difference": the gap passes only at ≥ 1e-4 (as num/den). -/
@[reducible] def gapVisible (num den : Nat) : Bool := decide (10000 * num ≥ den)

/-- An fp16 path that silently equals the q8 path (zero difference) is reported. -/
theorem identical_paths_fail (den : Nat) (h : 0 < den) : gapVisible 0 den = false := by
  simp [gapVisible]; exact id (by omega)

/-- A ~1% activation contract gap is visible. -/
theorem one_percent_visible : gapVisible 1 100 = true := by exact id (by decide)

/-- fp16 → f32 widening (exact, keeps subnormals). -/
@[reducible] def f32BitsOfF16 (h : Nat) : Nat :=
  let sign : Nat := (h &&& 0x8000) <<< 16
  let ex : Nat := (h >>> 10) &&& 0x1F
  let man : Nat := h &&& 0x3FF
  if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else if ex = 0 then
    if man = 0 then sign
    else
      let k := Nat.log2 man
      sign ||| ((k + 103) <<< 23) ||| ((man - 2 ^ k) <<< (23 - k))
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- "The first version wrote `0x3C00 + (int)(x*64)`, which adds to the raw BITS and therefore changes the
    EXPONENT - x = 2.0 became 0x3C80": 0x3C00 + 128 = 0x3C80, which decodes to 1.125 (f32 0x3F900000; the
    comment's "1.25" is itself off - 1.25 is 0x3D00), while the true fp16 of 2.0 is 0x4000. -/
theorem raw_bits_bug : 0x3C00 + 2 * 64 = 0x3C80 ∧ f32BitsOfF16 0x3C80 = 0x3F900000 ∧
    f32BitsOfF16 0x3D00 = 0x3FA00000 ∧ f32BitsOfF16 0x4000 = 0x40000000 := by
  exact id (by decide)

/-- The test's local encoder (round-to-nearest-even, but `exp >= 31` returns inf/NaN bits). -/
@[reducible] def localF16 (b : Nat) : Nat :=
  let sign : Nat := (b >>> 16) &&& 0x8000
  let e : Nat := (b >>> 23) &&& 0xFF
  let man : Nat := b &&& 0x7FFFFF
  if e + 15 ≥ 31 + 127 then sign ||| 0x7C00 ||| (if man ≠ 0 then 0x200 else 0)
  else if e + 15 ≤ 127 then
    if e + 15 + 10 < 127 then sign
    else
      let m := man ||| 0x800000
      let sh := 14 + 127 - (e + 15)
      let h := (m >>> sh) &&& 0x3FF
      let rem := m &&& (2 ^ sh - 1)
      sign ||| (if rem > 2 ^ (sh - 1) ∨ (rem = 2 ^ (sh - 1) ∧ h % 2 = 1) then h + 1 else h)
  else
    let h := sign ||| ((e + 15 - 127) <<< 10) ||| (man >>> 13)
    let rem := man &&& 0x1FFF
    if rem > 0x1000 ∨ (rem = 0x1000 ∧ h % 2 = 1) then h + 1 else h

/-- "A REAL fp32 -> fp16 conversion": on the fixture's O(1) normal activations it is correct (2.0, 1.0, -0.5,
    1/3, a tie that rounds to even). -/
theorem local_encoder_on_fixture_range :
    localF16 0x40000000 = 0x4000 ∧ localF16 0x3F800000 = 0x3C00 ∧ localF16 0xBF000000 = 0xB800 ∧
    localF16 0x3EAAAAAB = 0x3555 ∧ localF16 0x3F801000 = 0x3C00 := by exact id (by decide)

/-- ...but it maps finite overflow with a non-zero mantissa to a NaN pattern, the defect the shared
    `f16_bits.hpp` fixed (harmless here only because the gaussian fixture never reaches 65504). -/
theorem local_encoder_overflow_hazard : localF16 0x7149F2CA = 0x7E00 := by exact id (by decide)

-- § Tolerances

/-- "the measured worst is 1.479e-05 ... The phase allows 1e-3": 1.479e-5 < 1e-4 < 1e-3, and the spec is ten
    times the tolerance. -/
theorem q8_tolerances : 1479 < 10000 ∧ 10 * 1 = 10 := by exact id (by decide)

end Ref.S2GemvQ8




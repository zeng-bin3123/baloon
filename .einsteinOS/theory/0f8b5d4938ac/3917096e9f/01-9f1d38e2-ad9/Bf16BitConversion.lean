/-!
# MODULE: bf16_bit_conversion
SOURCES: include/strata/kernels/bf16_bits.hpp
Bit-exact model of `bf16_from_f32` (ggml's `(i + ((i >> 16) & 1) + 0x7FFF)` round-to-nearest-even, truncated
to the top 16 bits) and `f32_from_bf16` (a 16-bit left shift), with the rounding contract proved for every
32-bit input that does not wrap.

## Source semantics
* bf16 is the top half of an f32: `f32_from_bf16 h = h << 16`, its low 16 bits are zero, no rounding.
* `bf16_from_f32` adds `0x7FFF` plus bit 16 (the lowest KEPT bit) and truncates: round to nearest, exact
  ties to even. Arithmetic is `uint32_t`, i.e. modulo 4294967296.
* Using bit 15 instead of bit 16 differs ONLY on exact ties, so end-to-end tests would not catch it.
* bf16 (8 exponent, 7 mantissa bits) and fp16 (5, 10) are different formats; bf16 is 8x coarser.

## Form template identifiers
bf16_from_f32 → bf16FromF32, f32_from_bf16 → f32FromBf16, the bit-15 mistake → bf16FromF32Bit15,
rounding contract → bf16_nearest / bf16_ties_even, format widths → fp16Widths / bf16Widths.
-/

-- § the converters, transcribed

/-- `bf16_from_f32`: `i = (i + ((i >> 16) & 1) + 0x7FFF) & 0xFFFF0000; return i >> 16`, uint32 arithmetic. -/
def bf16FromF32 (i : Nat) : Nat :=
  (((i + ((i >>> 16) &&& 1) + 0x7FFF) % 4294967296) &&& 0xFFFF0000) >>> 16

/-- `f32_from_bf16`: `(uint32_t) h << 16`. -/
def f32FromBf16 (h : Nat) : Nat := h <<< 16

/-- The plausible mistake: the tie bit taken from bit 15 instead of bit 16. -/
def bf16FromF32Bit15 (i : Nat) : Nat :=
  (((i + ((i >>> 15) &&& 1) + 0x7FFF) % 4294967296) &&& 0xFFFF0000) >>> 16

-- § arithmetic normal forms

/-- Masking with `0xFFFF0000` and shifting by 16 extracts bits 16..31. -/
theorem mask_shift (v : Nat) : (v &&& 0xFFFF0000) >>> 16 = v / 65536 % 65536 := by
  rw [Nat.shiftRight_and_distrib, show (0xFFFF0000 >>> 16 : Nat) = 2^16 - 1 from rfl,
    Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]

/-- `(i >> k) & 1` is bit `k`. -/
theorem bit_eq (i k : Nat) : (i >>> k) &&& 1 = i / 2^k % 2 := by
  rw [Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow]

/-- Arithmetic normal form of `bf16FromF32`. -/
theorem bf16FromF32_eq (i : Nat) :
    bf16FromF32 i = (i + i / 65536 % 2 + 32767) % 4294967296 / 65536 % 65536 := by
  unfold bf16FromF32; rw [mask_shift, bit_eq]

/-- Arithmetic normal form of the bit-15 variant. -/
theorem bf16FromF32Bit15_eq (i : Nat) :
    bf16FromF32Bit15 i = (i + i / 32768 % 2 + 32767) % 4294967296 / 65536 % 65536 := by
  unfold bf16FromF32Bit15; rw [mask_shift, bit_eq]

/-- When the 32-bit sum does not wrap, the modulo disappears. -/
theorem bf16FromF32_nowrap (i : Nat) (hi : i + 32768 < 4294967296) :
    bf16FromF32 i = (i + i / 65536 % 2 + 32767) / 65536 := by
  have h1 : i + i / 65536 % 2 + 32767 < 4294967296 := by omega
  have h2 : (i + i / 65536 % 2 + 32767) / 65536 < 65536 := Nat.div_lt_of_lt_mul (by omega)
  rw [bf16FromF32_eq, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]

/-- Same for the bit-15 variant. -/
theorem bf16FromF32Bit15_nowrap (i : Nat) (hi : i + 32768 < 4294967296) :
    bf16FromF32Bit15 i = (i + i / 32768 % 2 + 32767) / 65536 := by
  have h1 : i + i / 32768 % 2 + 32767 < 4294967296 := by omega
  have h2 : (i + i / 32768 % 2 + 32767) / 65536 < 65536 := Nat.div_lt_of_lt_mul (by omega)
  rw [bf16FromF32Bit15_eq, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]

-- § bf16 is the top half of an f32

/-- "bf16 is the TOP HALF of an f32, so `f32_from_bf16` is a shift". -/
theorem f32FromBf16_eq (h : Nat) : f32FromBf16 h = h * 65536 := by
  unfold f32FromBf16; rw [Nat.shiftLeft_eq]

/-- "Exact, and no rounding: the low 16 bits of an f32 are simply zero." -/
theorem f32FromBf16_low_zero (h : Nat) : f32FromBf16 h % 65536 = 0 := by
  rw [f32FromBf16_eq]; omega

/-- A bf16 pattern widens to a 32-bit f32 pattern. -/
theorem f32FromBf16_lt (h : Nat) (hh : h < 65536) : f32FromBf16 h < 4294967296 := by
  rw [f32FromBf16_eq]; omega

/-- Round trip: every bf16 pattern (inf and NaN included) survives widening and narrowing unchanged. -/
theorem bf16_roundtrip (h : Nat) (hh : h < 65536) : bf16FromF32 (f32FromBf16 h) = h := by
  rw [bf16FromF32_nowrap _ (by rw [f32FromBf16_eq]; omega), f32FromBf16_eq,
    Nat.mul_div_cancel _ (by decide)]
  have : h % 2 + 32767 < 65536 := by omega
  rw [Nat.add_assoc, Nat.mul_comm, Nat.mul_add_div (by decide), Nat.div_eq_of_lt this, Nat.add_zero]

/-- The output is always a 16-bit pattern. -/
theorem bf16FromF32_lt (i : Nat) : bf16FromF32 i < 65536 := by
  rw [bf16FromF32_eq]; omega

-- § round to nearest, ties to even

/-- "The forward direction does [round]": for every input that does not wrap the 32-bit sum, the result is
within half a bf16 step of the input. -/
theorem bf16_nearest (i : Nat) (hi : i + 32768 < 4294967296) :
    bf16FromF32 i * 65536 ≤ i + 32768 ∧ i ≤ bf16FromF32 i * 65536 + 32768 := by
  rw [bf16FromF32_nowrap i hi]; omega

/-- "THE `& 1` IS ON BIT 16, the lowest KEPT bit, which is what makes an exact tie round to EVEN". -/
theorem bf16_ties_even (i : Nat) (hi : i + 32768 < 4294967296) (htie : i % 65536 = 32768) :
    bf16FromF32 i % 2 = 0 := by
  have q : (i + i / 65536 % 2 + 32767) / 65536 = i / 65536 + i / 65536 % 2 := by omega
  rw [bf16FromF32_nowrap i hi, q]; omega

/-- Below the halfway point the conversion truncates to the top half. -/
theorem bf16_truncates_below_half (i : Nat) (hi : i < 4294967296) (h : i % 65536 < 32768) :
    bf16FromF32 i = i / 65536 := by
  rw [bf16FromF32_nowrap i (by omega)]; omega

/-- Above the halfway point the conversion rounds up (for non-wrapping inputs). -/
theorem bf16_rounds_up_above_half (i : Nat) (hi : i + 65536 < 4294967296) (h : i % 65536 > 32768) :
    bf16FromF32 i = i / 65536 + 1 := by
  rw [bf16FromF32_nowrap i (by omega)]; omega

-- § the bit-15 mistake

/-- "it differs only on exact ties": off a tie, the bit-15 variant agrees with the correct rule. -/
theorem bit15_agrees_off_ties (i : Nat) (hi : i + 32768 < 4294967296) (h : i % 65536 ≠ 32768) :
    bf16FromF32Bit15 i = bf16FromF32 i := by
  rw [bf16FromF32Bit15_nowrap i hi, bf16FromF32_nowrap i hi]; omega

/-- "it differs only on exact ties, i.e. almost never on real data": on the tie `0x00008000` the correct rule
gives the even 0x0000 and the bit-15 variant gives 0x0001. -/
theorem bit15_differs_on_tie : bf16FromF32 0x00008000 = 0 ∧ bf16FromF32Bit15 0x00008000 = 1 := by decide

/-- Every tie with an even kept half is broken upward by the bit-15 variant, i.e. it is not ties-to-even. -/
theorem bit15_not_ties_even (i : Nat) (hi : i + 65536 < 4294967296) (htie : i % 65536 = 32768)
    (heven : i / 65536 % 2 = 0) : bf16FromF32Bit15 i % 2 = 1 := by
  rw [bf16FromF32Bit15_nowrap i (by omega)]; omega

-- § bf16 versus fp16

/-- (sign, exponent, mantissa) widths of fp16. -/
def fp16Widths : Nat × Nat × Nat := (1, 5, 10)
/-- (sign, exponent, mantissa) widths of bf16. -/
def bf16Widths : Nat × Nat × Nat := (1, 8, 7)

/-- "fp16 has 5 exponent bits and 10 mantissa bits; bf16 has 8 and 7": both fill 16 bits, so they are not two
spellings of one idea - the split differs. -/
theorem widths_differ :
    fp16Widths.1 + fp16Widths.2.1 + fp16Widths.2.2 = 16 ∧ bf16Widths.1 + bf16Widths.2.1 + bf16Widths.2.2 = 16 ∧
    fp16Widths ≠ bf16Widths := by decide

/-- "bf16's 2^-9 relative precision ... is not small at all next to fp16's 2^-11": with precision p = mantissa+1
the unit roundoff is 2^-p, i.e. 2^-11 for fp16 and 2^-8 for bf16; bf16's error is at least 2^(11-9) = 4 times
fp16's and its step is 2^3 = 8 times coarser. -/
theorem bf16_coarser :
    fp16Widths.2.2 + 1 = 11 ∧ bf16Widths.2.2 + 1 = 8 ∧ bf16Widths.2.2 + 1 ≤ 9 ∧
    2 ^ (fp16Widths.2.2 - bf16Widths.2.2) = 8 := by decide

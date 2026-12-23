/-!
# MODULE: f16_bit_conversion
SOURCES: include/strata/kernels/f16_bits.hpp
Bit-exact round-to-nearest-even f32 → fp16 conversion and exact fp16 → f32 widening, written on raw bit
patterns (`Nat` stands for the `uint32_t` / `uint16_t` words). Every regime the header names — normal,
subnormal, finite overflow, inf/NaN — is modelled by a transcription of the C code and pinned by theorems.

## Source semantics
* `f16_from_f32` is IEEE-754 round-to-nearest-even (numpy `.astype(np.float16)`), returned as raw bits.
* An f32 inf/NaN (raw exponent 255) stays inf/NaN; a FINITE value too large for fp16 saturates to inf
  (0x7C00 with the sign) — it is never turned into a NaN (the conflated private copies did that).
* Normal: mantissa rounded from 13 dropped bits with a sticky remainder; the carry may bump the exponent.
* Subnormal: the implicit 1 is restored and the value shifted right, so the rounding point moves; values
  below the smallest subnormal half underflow to a signed zero.
* `f32_from_f16` does not round: every one of the 65,536 inputs maps to an exactly representable f32,
  subnormals included (no flush to zero).

## Form template identifiers
f16_from_f32 → `f16FromF32` (narrow), f32_from_f16 → `f32FromF16` (widen), the subnormal `while` loop →
`normLoop`, raw exponent → `rawExp`, the conflated overflow test → `f16FromF32Conflated`, the private
flush-to-zero widen → `f32FromF16Flush`, the 65,536-input oracle sweep → `allBelow` / `sweep16`.
-/

namespace Strata.F16Bits

-- § model

/-- Raw 8-bit exponent field of an f32 word. -/
def rawExp (x : Nat) : Nat := (x >>> 23) &&& 0xFF
/-- fp16 sign bit extracted from an f32 word (`(x >> 16) & 0x8000`). -/
def sign16 (x : Nat) : Nat := (x >>> 16) &&& 0x8000

/-- Transcription of `f16_from_f32`; the C `exp = rawexp - 127 + 15` is folded into the branch bounds
(`exp ≥ 31 ⇔ rawexp ≥ 143`, `exp ≤ 0 ⇔ rawexp ≤ 112`, `exp < -10 ⇔ rawexp < 102`, `14 - exp = 126 - rawexp`). -/
def f16FromF32 (x : Nat) : Nat :=
  let sign := sign16 x
  let rawexp := rawExp x
  let man := x &&& 0x7FFFFF
  if rawexp = 0xFF then sign ||| 0x7C00 ||| (if man ≠ 0 then 0x200 else 0)
  else if 143 ≤ rawexp then sign ||| 0x7C00
  else if rawexp ≤ 112 then
    if rawexp < 102 then sign
    else
      let m := man ||| 0x800000
      let sh := 126 - rawexp
      let h := (m >>> sh) &&& 0x3FF
      let rem := m &&& ((1 <<< sh) - 1)
      let half := 1 <<< (sh - 1)
      if rem > half ∨ (rem = half ∧ h &&& 1 = 1) then sign ||| (h + 1) else sign ||| h
  else
    let h := sign ||| ((rawexp - 112) <<< 10) ||| (man >>> 13)
    let rem := man &&& 0x1FFF
    if rem > 0x1000 ∨ (rem = 0x1000 ∧ h &&& 1 = 1) then h + 1 else h

/-- The subnormal normalisation loop `while ((m & 0x400) == 0) { m <<= 1; ++s; }`, with fuel. -/
def normLoop : Nat → Nat → Nat → Nat × Nat
  | 0, m, s => (m, s)
  | fuel + 1, m, s => if m &&& 0x400 = 0 then normLoop fuel (m <<< 1) (s + 1) else (m, s)

/-- Transcription of `f32_from_f16`. -/
def f32FromF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 0 then
    if man = 0 then sign
    else
      let p := normLoop 11 man 0
      sign ||| ((113 - p.2) <<< 23) ||| ((p.1 &&& 0x3FF) <<< 13)
  else if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- The conflated overflow test of the private copies: `if (exp >= 31) return sign|0x7C00|(man?0x200:0)`. -/
def f16FromF32Conflated (x : Nat) : Nat :=
  if 143 ≤ rawExp x then sign16 x ||| 0x7C00 ||| (if x &&& 0x7FFFFF ≠ 0 then 0x200 else 0)
  else f16FromF32 x

/-- The private copies' widen, which flushes fp16 subnormals to zero. -/
def f32FromF16Flush (h : Nat) : Nat :=
  if (h >>> 10) &&& 0x1F = 0 then (h &&& 0x8000) <<< 16 else f32FromF16 h

/-- fp16 NaN predicate: exponent all ones and nonzero mantissa. -/
def isNaN16 (h : Nat) : Bool := (h >>> 10) &&& 0x1F == 31 && h &&& 0x3FF != 0
/-- f32 NaN predicate. -/
def isNaN32 (x : Nat) : Bool := rawExp x == 0xFF && x &&& 0x7FFFFF != 0

/-- Structural bounded check used for exhaustive sweeps. -/
def allBelow (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | n + 1 => p n && allBelow p n

/-- `allBelow` is sound: if it returns `true` then the predicate holds below the bound. -/
theorem allBelow_spec (p : Nat → Bool) : ∀ n, allBelow p n = true → ∀ i, i < n → p i = true := by
  intro n; induction n with
  | zero => intro _ i hi; omega
  | succ n ih =>
    intro h i hi
    simp [allBelow] at h
    by_cases e : i = n
    · subst e; exact h.1
    · exact ih h.2 i (by omega)

/-- Sweep every fp16 word `hi * 256 + lo` (65,536 inputs). -/
def sweep16 (p : Nat → Bool) : Bool := allBelow (fun hi => allBelow (fun lo => p (hi * 256 + lo)) 256) 256

/-- `sweep16` covers every 16-bit input. -/
theorem sweep16_spec (p : Nat → Bool) (h : sweep16 p = true) : ∀ w, w < 65536 → p w = true := by
  intro w hw
  have h1 := allBelow_spec _ 256 h (w / 256) (by omega)
  have h2 := allBelow_spec _ 256 h1 (w % 256) (Nat.mod_lt _ (by decide))
  have e : w / 256 * 256 + w % 256 = w := by omega
  rw [e] at h2; exact h2

-- § narrowing: regimes

/-- "an f32 inf/NaN (raw exponent 255) stays an inf/NaN": the exponent field of the result is all ones. -/
theorem f16_of_inf_nan (x : Nat) (h : rawExp x = 0xFF) :
    f16FromF32 x = sign16 x ||| 0x7C00 ||| (if x &&& 0x7FFFFF ≠ 0 then 0x200 else 0) := by
  simp [f16FromF32, h]

/-- "a FINITE value too large for fp16 SATURATES TO INF": exactly `sign | 0x7C00`, no NaN payload. -/
theorem f16_finite_overflow (x : Nat) (h1 : rawExp x ≠ 0xFF) (h2 : 143 ≤ rawExp x) :
    f16FromF32 x = sign16 x ||| 0x7C00 := by
  simp [f16FromF32, h1, h2]

/-- "underflows to a signed zero": below the smallest subnormal half only the sign survives. -/
theorem f16_underflow_signed_zero (x : Nat) (h : rawExp x < 102) : f16FromF32 x = sign16 x := by
  have h1 : rawExp x ≠ 0xFF := by omega
  have h2 : ¬ 143 ≤ rawExp x := by omega
  have h3 : rawExp x ≤ 112 := by omega
  simp [f16FromF32, h1, h2, h3, h]

-- § narrowing: oracle vectors (numpy float16)

/-- Round 193's symptom: 1.0 must encode as 0x3C00, not 0x3C01. -/
theorem f16_one : f16FromF32 0x3F800000 = 0x3C00 := by decide
/-- The bad encoding 0x3C01 reported for exactly 1.0 is not what the converter produces. -/
theorem f16_one_not_3C01 : f16FromF32 0x3F800000 ≠ 0x3C01 := by decide
/-- numpy: 1e30 → inf. -/
theorem f16_1e30_inf : f16FromF32 0x7149F2CA = 0x7C00 := by decide
/-- numpy: 65536 → inf. -/
theorem f16_65536_inf : f16FromF32 0x47800000 = 0x7C00 := by decide
/-- numpy: 1e45 (an f32 +inf) → inf. -/
theorem f16_1e45_inf : f16FromF32 0x7F800000 = 0x7C00 := by decide
/-- The sign is kept on overflow: -inf → 0xFC00. -/
theorem f16_neg_inf : f16FromF32 0xFF800000 = 0xFC00 := by decide
/-- A quiet NaN stays a NaN. -/
theorem f16_nan_stays_nan : isNaN16 (f16FromF32 0x7FC00000) = true := by decide
/-- Largest finite fp16, 65504 → 0x7BFF. -/
theorem f16_max_finite : f16FromF32 0x477FE000 = 0x7BFF := by decide
/-- 65520 is the tie between 65504 and 65536; ties-to-even rounds it up to inf. -/
theorem f16_65520_tie_inf : f16FromF32 0x477FF000 = 0x7C00 := by decide

/-- The conflated private test returns a NaN for 1e30 — the bug round 198's oracle caught. -/
theorem conflated_1e30_is_nan : isNaN16 (f16FromF32Conflated 0x7149F2CA) = true := by decide
/-- … whereas the shared converter returns inf there: the two are observably different. -/
theorem conflated_differs : f16FromF32Conflated 0x7149F2CA ≠ f16FromF32 0x7149F2CA := by decide

/-- Normal regime, tie with even result stays: 1 + 2^-11 → 1.0. -/
theorem f16_normal_tie_even_down : f16FromF32 0x3F801000 = 0x3C00 := by decide
/-- Normal regime, tie with odd result rounds up: 1 + 3·2^-11 → 0x3C02. -/
theorem f16_normal_tie_odd_up : f16FromF32 0x3F803000 = 0x3C02 := by decide
/-- Sticky remainder above half rounds up: 1 + 2^-11 + 2^-23 → 0x3C01. -/
theorem f16_normal_sticky_up : f16FromF32 0x3F801001 = 0x3C01 := by decide
/-- "the carry may bump the exponent": 1.99951171875 (tie, odd) rounds to 2.0 = 0x4000. -/
theorem f16_carry_bumps_exponent : f16FromF32 0x3FFFF000 = 0x4000 := by decide

/-- Subnormal: 2^-24 is the smallest subnormal, 0x0001. -/
theorem f16_min_subnormal : f16FromF32 0x33800000 = 0x0001 := by decide
/-- Subnormal tie: 2^-25 is half of the smallest subnormal and rounds to even (zero). -/
theorem f16_subnormal_tie_even_zero : f16FromF32 0x33000000 = 0x0000 := by decide
/-- Subnormal tie with odd neighbour: 1.5·2^-24 rounds to 2·2^-24. -/
theorem f16_subnormal_tie_odd_up : f16FromF32 0x33C00000 = 0x0002 := by decide
/-- "the rounding point MOVES": 2^-15 (subnormal 0x0200) keeps a bit a normal-path shift would drop. -/
theorem f16_subnormal_point_moves : f16FromF32 0x38000000 = 0x0200 := by decide
/-- Subnormal rounding carries into the smallest normal: just below 2^-14 rounds to 0x0400. -/
theorem f16_subnormal_carry_to_normal : f16FromF32 0x387FF000 = 0x0400 := by decide
/-- Negative subnormals keep their sign. -/
theorem f16_neg_min_subnormal : f16FromF32 0xB3800000 = 0x8001 := by decide

-- § widening

/-- `f32_from_f16` of the smallest subnormal is exactly 2^-24 (0x33800000), not flushed. -/
theorem f32_min_subnormal_exact : f32FromF16 0x0001 = 0x33800000 := by decide
/-- The flushing private copy maps 0x0001 to 0.0 — the "100% relative error" the header names. -/
theorem flush_loses_min_subnormal : f32FromF16Flush 0x0001 = 0 ∧ f32FromF16 0x0001 ≠ 0 := by decide
/-- Largest subnormal widens exactly. -/
theorem f32_max_subnormal_exact : f32FromF16 0x03FF = 0x387FC000 := by decide
/-- 1.0 widens exactly. -/
theorem f32_one : f32FromF16 0x3C00 = 0x3F800000 := by decide
/-- inf widens to inf. -/
theorem f32_inf : f32FromF16 0x7C00 = 0x7F800000 := by decide
/-- Negative zero widens to negative zero. -/
theorem f32_neg_zero : f32FromF16 0x8000 = 0x80000000 := by decide

/-- Per-input oracle: widen-then-narrow is the identity on non-NaN words, NaN stays NaN, sign preserved. -/
def oracleOk (h : Nat) : Bool :=
  (isNaN16 h && isNaN32 (f32FromF16 h) && isNaN16 (f16FromF32 (f32FromF16 h)))
  || (!isNaN16 h && f16FromF32 (f32FromF16 h) == h && (f32FromF16 h) >>> 31 == h >>> 15)

/-- Sweep the 64 high bytes starting at `a` (16,384 words), so each kernel check stays small. -/
def sweepQuarter (p : Nat → Bool) (a : Nat) : Bool :=
  allBelow (fun k => allBelow (fun lo => p ((a + k) * 256 + lo)) 256) 64

/-- A quarter sweep covers its 64 high bytes. -/
theorem sweepQuarter_spec (p : Nat → Bool) (a : Nat) (h : sweepQuarter p a = true) :
    ∀ k, k < 64 → ∀ lo, lo < 256 → p ((a + k) * 256 + lo) = true := by
  intro k hk lo hlo
  exact allBelow_spec _ 256 (allBelow_spec _ 64 h k hk) lo hlo

/-- Oracle sweep, words 0x0000–0x3FFF. -/
theorem oracle_q0 : sweepQuarter oracleOk 0 = true := by decide +kernel
/-- Oracle sweep, words 0x4000–0x7FFF. -/
theorem oracle_q1 : sweepQuarter oracleOk 64 = true := by decide +kernel
/-- Oracle sweep, words 0x8000–0xBFFF. -/
theorem oracle_q2 : sweepQuarter oracleOk 128 = true := by decide +kernel
/-- Oracle sweep, words 0xC000–0xFFFF. -/
theorem oracle_q3 : sweepQuarter oracleOk 192 = true := by decide +kernel

/-- The exhaustive check over all 65,536 fp16 words holds: every word passes the oracle. -/
theorem oracle_all (w : Nat) (hw : w < 65536) : oracleOk w = true := by
  have e : w = (w / 256 / 64 * 64 + w / 256 % 64) * 256 + w % 256 := by omega
  rw [e]
  have hk : w / 256 % 64 < 64 := Nat.mod_lt _ (by decide)
  have hl : w % 256 < 256 := Nat.mod_lt _ (by decide)
  have hq : w / 256 / 64 < 4 := by omega
  rcases (show w / 256 / 64 = 0 ∨ w / 256 / 64 = 1 ∨ w / 256 / 64 = 2 ∨ w / 256 / 64 = 3 by omega) with h | h | h | h <;>
    rw [h]
  · exact sweepQuarter_spec _ _ oracle_q0 _ hk _ hl
  · exact sweepQuarter_spec _ _ oracle_q1 _ hk _ hl
  · exact sweepQuarter_spec _ _ oracle_q2 _ hk _ hl
  · exact sweepQuarter_spec _ _ oracle_q3 _ hk _ hl

/-- "every one of the 65,536 inputs maps to a value f32 represents exactly": narrowing the widened value
gives back the same bits for every non-NaN input, so the widening never rounds. -/
theorem widen_exact (h : Nat) (hb : h < 65536) (hn : isNaN16 h = false) :
    f16FromF32 (f32FromF16 h) = h := by
  have := oracle_all h hb
  simp [oracleOk, hn] at this
  exact this.1

/-- Widening is injective on non-NaN fp16 words (distinct bits never collapse, e.g. no flush). -/
theorem widen_injective (a b : Nat) (ha : a < 65536) (hb : b < 65536)
    (na : isNaN16 a = false) (nb : isNaN16 b = false) (e : f32FromF16 a = f32FromF16 b) : a = b := by
  rw [← widen_exact a ha na, ← widen_exact b hb nb, e]

/-- Widening preserves the sign bit of every non-NaN input. -/
theorem widen_sign (h : Nat) (hb : h < 65536) (hn : isNaN16 h = false) :
    (f32FromF16 h) >>> 31 = h >>> 15 := by
  have := oracle_all h hb
  simp [oracleOk, hn] at this
  exact this.2

/-- A NaN input stays a NaN through widening and back. -/
theorem widen_nan (h : Nat) (hb : h < 65536) (hn : isNaN16 h = true) :
    isNaN32 (f32FromF16 h) = true ∧ isNaN16 (f16FromF32 (f32FromF16 h)) = true := by
  have := oracle_all h hb
  simp [oracleOk, hn] at this
  exact this

end Strata.F16Bits

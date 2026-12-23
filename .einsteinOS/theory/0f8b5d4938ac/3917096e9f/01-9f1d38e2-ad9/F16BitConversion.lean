/-!
# MODULE: f16_bit_conversion
SOURCES: include/strata/kernels/f16_bits.hpp
Bit-exact model of `f16_from_f32` (round-to-nearest-even f32 -> fp16) and `f32_from_f16` (exact fp16 -> f32)
over raw bit patterns encoded as `Nat`, with every regime of the header comment (normal, subnormal, overflow,
inf/NaN, underflow) proved, plus an exhaustive check over all 65,536 fp16 inputs.

## Source semantics
* `f32_from_f16` is exact on every one of the 65,536 inputs: the f32 it returns denotes the same real value
  (subnormals included, no flush to zero), so no rounding happens.
* `f16_from_f32` rounds to nearest, ties to even; on the normal path the 13 dropped mantissa bits decide the
  bump, and the bump's carry may advance the exponent (up to inf).
* An f32 inf stays inf, an f32 NaN stays NaN; a FINITE value too large for fp16 saturates to signed inf
  (never NaN); a value below the subnormal range underflows to a signed zero.
* Composing the two is the identity on every non-NaN fp16 pattern.
* Modelling note: C `uint32_t` arithmetic `ex - 15 + 127` wraps modulo 2^32, so it is modelled as `ex + 112`;
  the signed `int exp = rawexp - 127 + 15` tests are restated as thresholds on `rawexp` (`exp_thresholds`).

## Form template identifiers
f16_from_f32 → f16FromF32, f32_from_f16 → f32FromF16, (x >> 16) & 0x8000 → signH, (x >> 23) & 0xFF → rawExp,
x & 0x7FFFFF → mant, subnormal normalisation loop → normShift, normal-path rounding → rne13,
the conflated `exp >= 31` copy in quantize_act.cu/shared_expert.cu → f16FromF32Conflated,
flush-to-zero private copies → f32FromF16Flush, exhaustive oracle → checkF16 / allBelow.
-/

-- § exhaustive-check infrastructure
/-- `allBelow n p` checks the Boolean predicate `p` on every `i < n` (kernel-evaluated exhaustive check). -/
def allBelow : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n+1, p => p n && allBelow n p

/-- Soundness of `allBelow`: a passing check proves the predicate for every index below the bound. -/
theorem allBelow_spec : ∀ (n : Nat) (p : Nat → Bool), allBelow n p = true → ∀ i, i < n → p i = true
  | 0, _, _, i, hi => absurd hi (Nat.not_lt_zero _)
  | n+1, p, h, i, hi => by
    simp only [allBelow, Bool.and_eq_true] at h
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with h1 | h1
    · exact allBelow_spec n p h.2 i h1
    · subst h1; exact h.1

/-- `allFrom lo n p` checks `p` on `lo, lo+1, ..., lo+n-1` (one chunk of an exhaustive check). -/
def allFrom (lo : Nat) : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n+1, p => p (lo + n) && allFrom lo n p

/-- Soundness of one chunk. -/
theorem allFrom_spec (lo : Nat) : ∀ (n : Nat) (p : Nat → Bool), allFrom lo n p = true →
    ∀ i, lo ≤ i → i < lo + n → p i = true
  | 0, _, _, i, h1, h2 => absurd h2 (by omega)
  | n+1, p, h, i, h1, h2 => by
    simp only [allFrom, Bool.and_eq_true] at h
    by_cases hi : i = lo + n
    · subst hi; exact h.1
    · exact allFrom_spec lo n p h.2 i h1 (by omega)

/-- Sixteen chunks of 4096 cover all 65,536 patterns. -/
theorem chunks16 (p : Nat → Bool) (hc : ∀ k, k < 16 → allFrom (4096 * k) 4096 p = true) :
    ∀ i, i < 65536 → p i = true := fun i hi =>
  allFrom_spec (4096 * (i / 4096)) 4096 p (hc (i / 4096) (by omega)) i (by omega) (by omega)

-- § bit fields of the f32 input
/-- `(x >> 16) & 0x8000`: the f32 sign moved to the fp16 sign position. -/
def signH (x : Nat) : Nat := (x >>> 16) &&& 0x8000
/-- `(x >> 23) & 0xFF`: the raw f32 exponent field. -/
def rawExp (x : Nat) : Nat := (x >>> 23) &&& 0xFF
/-- `x & 0x7FFFFF`: the 23-bit f32 mantissa. -/
def mant (x : Nat) : Nat := x &&& 0x7FFFFF

-- § the two converters, transcribed
/-- `f16_from_f32`: round-to-nearest-even f32 -> fp16, returned as raw bits. -/
def f16FromF32 (x : Nat) : Nat :=
  let sign := signH x
  let e := rawExp x
  let man := mant x
  if e = 0xFF then sign ||| 0x7C00 ||| (if man ≠ 0 then 0x200 else 0)
  else if e ≥ 143 then sign ||| 0x7C00
  else if e ≤ 112 then
    if e < 102 then sign
    else
      let m := man ||| 0x800000
      let sh := 126 - e
      let h := (m >>> sh) &&& 0x3FF
      let rem := m &&& ((1 <<< sh) - 1)
      if rem > (1 <<< (sh - 1)) ∨ (rem = (1 <<< (sh - 1)) ∧ h &&& 1 = 1) then sign ||| (h + 1) else sign ||| h
  else
    let h := sign ||| ((e - 112) <<< 10) ||| (man >>> 13)
    let rem := man &&& 0x1FFF
    if rem > 0x1000 ∨ (rem = 0x1000 ∧ h &&& 1 = 1) then h + 1 else h

/-- The subnormal normalisation loop `while ((m & 0x400) == 0) { m <<= 1; ++s; }` with explicit fuel. -/
def normShift : Nat → Nat → Nat → Nat × Nat
  | 0, m, s => (m, s)
  | f+1, m, s => if m &&& 0x400 = 0 then normShift f (m <<< 1) (s+1) else (m, s)

/-- `f32_from_f16`: exact fp16 bits -> f32 bits; `ex - 15 + 127` is uint32 and therefore `ex + 112`. -/
def f32FromF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 0 then
    if man = 0 then sign else
    let p := normShift 10 man 0
    sign ||| ((113 - p.2) <<< 23) ||| ((p.1 &&& 0x3FF) <<< 13)
  else if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else sign ||| ((ex + 127 - 15) <<< 23) ||| (man <<< 13)

/-- An fp16 pattern is NaN iff its exponent field is 31 and its mantissa is non-zero. -/
def isNaN16 (h : Nat) : Bool := (h >>> 10) &&& 0x1F == 31 && h &&& 0x3FF != 0

/-- Real-value equality of fp16 `h` and f32 `y`, cross-multiplied into naturals: sign equal, inf/NaN payload
shifted by 13, zero to zero, and `M16·2^(E16-25) = (2^23+M32)·2^(E32-150)` for finite non-zero values. -/
def valueOK (h y : Nat) : Bool :=
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  let E := (y >>> 23) &&& 0xFF
  let M := y &&& 0x7FFFFF
  ((y >>> 31) == (h >>> 15)) &&
  (if ex = 31 then E == 255 && (M == man * 8192)
   else if ex = 0 ∧ man = 0 then E == 0 && M == 0
   else E != 0 && (man + (if ex = 0 then 0 else 1024)) * 2 ^ ((if ex = 0 then 1 else ex) + 125)
                    == (8388608 + M) * 2 ^ E)

/-- The oracle run on each fp16 pattern: f32 fits 32 bits, is value-exact, and converts back to `h`
(or to a NaN when `h` is a NaN). -/
def checkF16 (h : Nat) : Bool :=
  let y := f32FromF16 h
  decide (y < 2^32) && valueOK h y && (y % 8192 == 0) &&
  (if isNaN16 h then isNaN16 (f16FromF32 y) else f16FromF32 y == h)

/-- Chunk 0 of the exhaustive oracle (patterns 0..4095). -/
theorem check_chunk0 : allFrom (4096 * 0) 4096 checkF16 = true := by decide +kernel

/-- Chunk 1 of the exhaustive oracle (patterns 4096..8191). -/
theorem check_chunk1 : allFrom (4096 * 1) 4096 checkF16 = true := by decide +kernel

/-- Chunk 2 of the exhaustive oracle (patterns 8192..12287). -/
theorem check_chunk2 : allFrom (4096 * 2) 4096 checkF16 = true := by decide +kernel

/-- Chunk 3 of the exhaustive oracle (patterns 12288..16383). -/
theorem check_chunk3 : allFrom (4096 * 3) 4096 checkF16 = true := by decide +kernel

/-- Chunk 4 of the exhaustive oracle (patterns 16384..20479). -/
theorem check_chunk4 : allFrom (4096 * 4) 4096 checkF16 = true := by decide +kernel

/-- Chunk 5 of the exhaustive oracle (patterns 20480..24575). -/
theorem check_chunk5 : allFrom (4096 * 5) 4096 checkF16 = true := by decide +kernel

/-- Chunk 6 of the exhaustive oracle (patterns 24576..28671). -/
theorem check_chunk6 : allFrom (4096 * 6) 4096 checkF16 = true := by decide +kernel

/-- Chunk 7 of the exhaustive oracle (patterns 28672..32767). -/
theorem check_chunk7 : allFrom (4096 * 7) 4096 checkF16 = true := by decide +kernel

/-- Chunk 8 of the exhaustive oracle (patterns 32768..36863). -/
theorem check_chunk8 : allFrom (4096 * 8) 4096 checkF16 = true := by decide +kernel

/-- Chunk 9 of the exhaustive oracle (patterns 36864..40959). -/
theorem check_chunk9 : allFrom (4096 * 9) 4096 checkF16 = true := by decide +kernel

/-- Chunk 10 of the exhaustive oracle (patterns 40960..45055). -/
theorem check_chunk10 : allFrom (4096 * 10) 4096 checkF16 = true := by decide +kernel

/-- Chunk 11 of the exhaustive oracle (patterns 45056..49151). -/
theorem check_chunk11 : allFrom (4096 * 11) 4096 checkF16 = true := by decide +kernel

/-- Chunk 12 of the exhaustive oracle (patterns 49152..53247). -/
theorem check_chunk12 : allFrom (4096 * 12) 4096 checkF16 = true := by decide +kernel

/-- Chunk 13 of the exhaustive oracle (patterns 53248..57343). -/
theorem check_chunk13 : allFrom (4096 * 13) 4096 checkF16 = true := by decide +kernel

/-- Chunk 14 of the exhaustive oracle (patterns 57344..61439). -/
theorem check_chunk14 : allFrom (4096 * 14) 4096 checkF16 = true := by decide +kernel

/-- Chunk 15 of the exhaustive oracle (patterns 61440..65535). -/
theorem check_chunk15 : allFrom (4096 * 15) 4096 checkF16 = true := by decide +kernel

/-- The oracle passes on all 65,536 fp16 patterns (kernel-checked in 16 chunks). -/
theorem check_all : ∀ h, h < 65536 → checkF16 h = true :=
  chunks16 checkF16 (fun k hk => match k, hk with
    | 0, _ => check_chunk0
    | 1, _ => check_chunk1
    | 2, _ => check_chunk2
    | 3, _ => check_chunk3
    | 4, _ => check_chunk4
    | 5, _ => check_chunk5
    | 6, _ => check_chunk6
    | 7, _ => check_chunk7
    | 8, _ => check_chunk8
    | 9, _ => check_chunk9
    | 10, _ => check_chunk10
    | 11, _ => check_chunk11
    | 12, _ => check_chunk12
    | 13, _ => check_chunk13
    | 14, _ => check_chunk14
    | 15, _ => check_chunk15
    | _ + 16, h => absurd h (by omega))

-- § field extraction lemmas
/-- Masking with a single power of two keeps exactly that bit. -/
theorem and_two_pow_eq (a k : Nat) : a &&& 2^k = 2^k * (a / 2^k % 2) := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases h : k = i
  · subst h
    have : a.testBit k = decide (a / 2^k % 2 = 1) := by
      simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.one_and_eq_mod_two]; rfl
    rcases Nat.mod_two_eq_zero_or_one (a / 2^k) with h0 | h1
    · simp [h0] at this ⊢; simp [this]
    · simp [h1] at this ⊢; simp [this]
  · simp only [h, decide_false, Bool.and_false]
    rcases Nat.mod_two_eq_zero_or_one (a / 2^k) with h0 | h1
    · simp [h0]
    · simp [h1, h]

/-- The exponent field is bits 23..30. -/
theorem rawExp_eq (x : Nat) : rawExp x = x / 2^23 % 256 := by
  unfold rawExp
  rw [Nat.shiftRight_eq_div_pow, show (0xFF : Nat) = 2^8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]

/-- The mantissa field is the low 23 bits. -/
theorem mant_eq (x : Nat) : mant x = x % 2^23 := by
  unfold mant
  rw [show (0x7FFFFF : Nat) = 2^23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]

/-- The fp16 sign is f32 bit 31 placed at bit 15. -/
theorem signH_eq (x : Nat) : signH x = 2^15 * (x / 2^31 % 2) := by
  unfold signH
  rw [show (0x8000 : Nat) = 2^15 from rfl, and_two_pow_eq, Nat.shiftRight_eq_div_pow,
      Nat.div_div_eq_div_mul]

/-- OR of bit-disjoint operands is addition. -/
theorem or_disjoint (a b k : Nat) (hb : b < 2^k) : 2^k * a ||| b = 2^k * a + b :=
  (Nat.two_pow_add_eq_or_of_lt hb a).symm

-- § special values: inf, NaN, overflow, underflow
/-- "a NaN input stays a NaN": raw exponent 255 with non-zero mantissa gives an fp16 NaN. -/
theorem nan_stays_nan (x : Nat) (he : rawExp x = 255) (hm : mant x ≠ 0) :
    isNaN16 (f16FromF32 x) = true := by
  have hs := signH_eq x
  simp only [f16FromF32, he, hm, ite_true, ne_eq, not_false_eq_true]
  rcases Nat.mod_two_eq_zero_or_one (x / 2^31) with h0 | h1
  · rw [hs, h0]; decide
  · rw [hs, h1]; decide

/-- "an f32 inf/NaN (raw exponent 255) stays an inf/NaN": f32 ±inf maps to fp16 ±inf. -/
theorem inf_stays_inf (x : Nat) (he : rawExp x = 255) (hm : mant x = 0) :
    f16FromF32 x = signH x ||| 0x7C00 := by
  simp [f16FromF32, he, hm]

/-- "a FINITE value too large for fp16 SATURATES TO INF" and keeps the sign. -/
theorem finite_overflow_saturates (x : Nat) (he : rawExp x ≠ 255) (hbig : rawExp x ≥ 143) :
    f16FromF32 x = signH x ||| 0x7C00 := by
  simp [f16FromF32, he, hbig]

/-- "if (exp < -10) return sign": underflow is a signed zero. -/
theorem underflow_signed_zero (x : Nat) (hsmall : rawExp x < 102) :
    f16FromF32 x = signH x := by
  have h1 : rawExp x ≠ 255 := by omega
  have h2 : ¬ rawExp x ≥ 143 := by omega
  have h3 : rawExp x ≤ 112 := by omega
  simp [f16FromF32, h1, h2, h3, hsmall]

/-- The signed `exp = rawexp - 127 + 15` tests and the subnormal shift `14 - exp` restated on `rawexp`. -/
theorem exp_thresholds (e : Nat) :
    (((e : Int) - 127 + 15 ≥ 31) ↔ e ≥ 143) ∧ (((e : Int) - 127 + 15 ≤ 0) ↔ e ≤ 112) ∧
    (((e : Int) - 127 + 15 < -10) ↔ e < 102) ∧
    (e ≤ 112 → 102 ≤ e → ((14 - ((e : Int) - 127 + 15)).toNat = 126 - e)) := by
  refine ⟨by omega, by omega, by omega, fun _ _ => by omega⟩

-- § normal path: round to nearest, ties to even
/-- Nearest-even rounding of a magnitude integer onto the multiples of 2^13 (13 dropped mantissa bits). -/
def rne13 (X : Nat) : Nat :=
  X / 8192 + (if X % 8192 > 4096 ∨ (X % 8192 = 4096 ∧ (X / 8192) % 2 = 1) then 1 else 0)

/-- `rne13` is within half a step and resolves an exact tie to an even result. -/
theorem rne13_nearest (X : Nat) :
    rne13 X * 8192 ≤ X + 4096 ∧ X ≤ rne13 X * 8192 + 4096 ∧
    ((rne13 X * 8192 = X + 4096 ∨ X = rne13 X * 8192 + 4096) → rne13 X % 2 = 0) := by
  unfold rne13
  split <;> omega

/-- "normal - mantissa rounded from 13 surviving bits with a sticky remainder; the carry may bump the exponent":
on the normal range the result is the sign plus the nearest-even rounding of `(exp<<23)|man`. -/
theorem normal_branch (x : Nat) (hlo : 113 ≤ rawExp x) (hhi : rawExp x ≤ 142) :
    f16FromF32 x = signH x + rne13 ((rawExp x - 112) * 2^23 + mant x) := by
  have h1 : rawExp x ≠ 255 := by omega
  have h2 : ¬ rawExp x ≥ 143 := by omega
  have h3 : ¬ rawExp x ≤ 112 := by omega
  have hm : mant x < 2^23 := by rw [mant_eq]; exact Nat.mod_lt _ (by decide)
  have hs := signH_eq x
  have hsb : x / 2^31 % 2 < 2 := Nat.mod_lt _ (by decide)
  have hor1 : (rawExp x - 112) <<< 10 ||| mant x >>> 13 = 2^10 * (rawExp x - 112) + mant x / 2^13 := by
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.mul_comm, or_disjoint]
    exact Nat.div_lt_of_lt_mul (by simpa using hm)
  have hor2 : signH x ||| (2^10 * (rawExp x - 112) + mant x / 2^13) =
      signH x + (2^10 * (rawExp x - 112) + mant x / 2^13) := by
    rw [hs, Nat.or_comm, Nat.or_comm, or_disjoint]
    have : mant x / 2^13 < 2^10 := Nat.div_lt_of_lt_mul (by simpa using hm)
    omega
  have hrem : mant x &&& 0x1FFF = mant x % 8192 := by
    rw [show (0x1FFF : Nat) = 2^13 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  have hpar : (signH x + (2^10 * (rawExp x - 112) + mant x / 2^13)) &&& 1 =
      (mant x / 8192) % 2 := by
    rw [Nat.and_one_is_mod, hs]; omega
  simp only [f16FromF32, h1, h2, h3, ite_false, Nat.or_assoc, hor1, hor2, hrem, hpar]
  unfold rne13
  have e1 : ((rawExp x - 112) * 2^23 + mant x) / 8192 = 2^10 * (rawExp x - 112) + mant x / 8192 := by omega
  have e2 : ((rawExp x - 112) * 2^23 + mant x) % 8192 = mant x % 8192 := by omega
  rw [e1, e2]
  have e3 : (2^10 * (rawExp x - 112) + mant x / 8192) % 2 = mant x / 8192 % 2 := by omega
  rw [e3]
  split <;> simp_all <;> omega

-- § exhaustive consequences
/-- "every one of the 65,536 inputs maps to a value f32 represents exactly, including the subnormals". -/
theorem f32FromF16_exact (h : Nat) (hh : h < 65536) : valueOK h (f32FromF16 h) = true := by
  have := check_all h hh
  simp only [checkF16, Bool.and_eq_true] at this
  exact this.1.1.2

/-- `f32_from_f16` never produces more than 32 bits. -/
theorem f32FromF16_lt (h : Nat) (hh : h < 65536) : f32FromF16 h < 2^32 := by
  have := check_all h hh
  simp only [checkF16, Bool.and_eq_true, decide_eq_true_eq] at this
  exact this.1.1.1

/-- Round trip: converting an fp16 to f32 and back is the identity on every non-NaN pattern. -/
theorem roundtrip (h : Nat) (hh : h < 65536) (hn : isNaN16 h = false) :
    f16FromF32 (f32FromF16 h) = h := by
  have := check_all h hh
  simp only [checkF16, Bool.and_eq_true, hn] at this
  simpa using this.2

/-- Round trip on NaNs: an fp16 NaN comes back as an fp16 NaN. -/
theorem roundtrip_nan (h : Nat) (hh : h < 65536) (hn : isNaN16 h = true) :
    isNaN16 (f16FromF32 (f32FromF16 h)) = true := by
  have := check_all h hh
  simp only [checkF16, Bool.and_eq_true, hn, ite_true] at this
  exact this.2

-- § regression vectors named in the header
/-- Round 193: exactly 1.0 must encode as 0x3C00 (the faulty `__float2half` path produced 0x3C01). -/
theorem one_is_3C00 : f16FromF32 0x3F800000 = 0x3C00 := by decide

/-- Round 193: the value whose correct fp16 encoding is 0x26DB comes back as 0x26DB (not 0x2600). -/
theorem v26DB : f16FromF32 (f32FromF16 0x26DB) = 0x26DB := by decide

/-- Round 198 oracle: 1e30 (0x7149F2CA), 65536 (0x47800000) and 1e45 (= f32 inf) all give +inf 0x7C00. -/
theorem overflow_vectors :
    f16FromF32 0x7149F2CA = 0x7C00 ∧ f16FromF32 0x47800000 = 0x7C00 ∧ f16FromF32 0x7F800000 = 0x7C00 := by
  decide

/-- The conflated private copy: `if (exp >= 31) return sign | 0x7C00 | (man ? 0x200 : 0)`. -/
def f16FromF32Conflated (x : Nat) : Nat :=
  if rawExp x ≥ 143 then signH x ||| 0x7C00 ||| (if mant x ≠ 0 then 0x200 else 0) else f16FromF32 x

/-- "returns a NaN for every overflowing finite value": the conflated copy turns 1e30 into a NaN, the fixed one
into inf. -/
theorem conflated_copy_returns_nan :
    isNaN16 (f16FromF32Conflated 0x7149F2CA) = true ∧ isNaN16 (f16FromF32 0x7149F2CA) = false := by decide

/-- "their own fixtures cannot see [it], because all of their values are O(1)": below the overflow threshold
the conflated copy and the fixed one agree. -/
theorem conflated_agrees_below_overflow (x : Nat) (h : rawExp x < 143) :
    f16FromF32Conflated x = f16FromF32 x := by
  simp [f16FromF32Conflated, Nat.not_le.mpr h]

/-- "the carry may bump the exponent": 65520 is a tie between 65504 (0x7BFF, odd) and 65536, so it rounds to
the even neighbour, which is inf. -/
theorem carry_bumps_exponent : f16FromF32 0x477FF000 = 0x7C00 := by decide

/-- Normal-path ties go to even: 1+2^-11 → 0x3C00, 1+3·2^-11 → 0x3C02. -/
theorem normal_ties_even : f16FromF32 0x3F801000 = 0x3C00 ∧ f16FromF32 0x3F803000 = 0x3C02 := by decide

/-- "subnormal - the implicit 1 is restored and the result is shifted right, so the rounding point MOVES":
1.5·2^-24 and 2.5·2^-24 both round to the even subnormal 0x0002. -/
theorem subnormal_ties_even : f16FromF32 0x33C00000 = 0x0002 ∧ f16FromF32 0x34200000 = 0x0002 := by decide

/-- The flush-to-zero private copies: subnormal fp16 inputs become 0. -/
def f32FromF16Flush (h : Nat) : Nat :=
  if (h >>> 10) &&& 0x1F = 0 then (h &&& 0x8000) <<< 16 else f32FromF16 h

/-- "maps 0x0001 to 0.0 instead of 2^-24, a 100% relative error": the exact converter gives 2^-24
(0x33800000), the flushing copy gives 0. -/
theorem smallest_subnormal : f32FromF16 0x0001 = 0x33800000 ∧ f32FromF16Flush 0x0001 = 0 := by decide

/-- "`f32_from_f16` deliberately does NOT round": the f32 result always has its low 13 mantissa bits zero. -/
theorem f32FromF16_low_bits_zero (h : Nat) (hh : h < 65536) : f32FromF16 h % 8192 = 0 := by
  have := check_all h hh
  simp only [checkF16, Bool.and_eq_true, beq_iff_eq] at this
  exact this.1.2

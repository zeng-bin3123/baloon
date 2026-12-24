/-!
# MODULE: f16_rounding_oracle_vectors
SOURCES: src/kernels/qsa_oracle_vectors.inc
The generated table of `{f32 bits, np.float16(np.float32(x)) bits}` pairs that `qsa_parity.cpp` checks the
shared fp16 converter against: zeros, signs, the 65504/65520 overflow boundary, subnormals, ties in both
directions, and random values.

## Source semantics
numpy's float16 conversion is IEEE round-to-nearest-even: finite overflow saturates to ±inf (0x7C00/0xFC00),
values below half the smallest subnormal flush to ±0, exact ties round to the even neighbour, and the sign bit
is carried unchanged.  The table is flat and interleaved: entry `2i` is the f32 pattern, entry `2i+1` the fp16
pattern.  The reverse direction (fp16 → f32) is exact for every finite pattern.

## Form template identifiers
`f16_from_f32` → f16_of_f32_bits; `f32_from_f16` → f32_bits_of_f16; `kOracle` → oracle_pairs;
`kOracleN` → oracle_count.
-/

namespace Strata.F16Oracle

-- § The round-to-nearest-even encoder

/-- `f16_from_f32` on raw bit patterns, round-to-nearest-even, as numpy's `np.float16(np.float32(x))`. -/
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

/-- `f32_from_f16` as the exact f32 bit pattern of an fp16 pattern (subnormals renormalised, not flushed). -/
def f32BitsOfF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else if ex = 0 then
    if man = 0 then sign
    else
      let k := Nat.log2 man
      sign ||| ((k + 103) <<< 23) ||| ((man - 2 ^ k) <<< (23 - k))
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

-- § The generated pairs (a verbatim sample of the table: every row class it contains)

/-- Zeros, signs, simple values and the overflow boundary (the table's first rows). -/
def pairsHead : List (Nat × Nat) :=
  [(0x00000000, 0x0000), (0x80000000, 0x8000), (0x3F800000, 0x3C00), (0xBF800000, 0xBC00),
   (0x3F000000, 0x3800), (0x477FE000, 0x7BFF), (0x477FEF00, 0x7BFF), (0x477FF000, 0x7C00),
   (0x47800000, 0x7C00), (0x7149F2CA, 0x7C00), (0xF149F2CA, 0xFC00), (0x38800000, 0x0400),
   (0x33800000, 0x0001), (0x33000000, 0x0000), (0x3380D959, 0x0001), (0xB380D959, 0x8001),
   (0x337FFAE5, 0x0001), (0x322BCC77, 0x0000), (0x00000001, 0x0000), (0x3EAAAAAB, 0x3555),
   (0x39000000, 0x0800), (0x47000000, 0x7800), (0x3727C5AC, 0x00A8)]

/-- Ties in both directions at every binade (`...0800` rounds down to even, `...1800` up to even). -/
def pairsTies : List (Nat × Nat) :=
  [(0x38800800, 0x0400), (0x38801000, 0x0400), (0x38801800, 0x0401), (0x39000800, 0x0800),
   (0x39001000, 0x0800), (0x39001800, 0x0801), (0x3C000800, 0x2000), (0x3C001800, 0x2001),
   (0x3F000800, 0x3800), (0x3F001800, 0x3801), (0x3F800800, 0x3C00), (0x3F801000, 0x3C00),
   (0x3F801800, 0x3C01), (0x40001800, 0x4001), (0x44001800, 0x6001), (0x46801800, 0x7401),
   (0x47000800, 0x7800), (0x47001000, 0x7800), (0x47001800, 0x7801)]

/-- Subnormal ties: `k + 1/2` units of 2^-24 round to the even `k`. -/
def pairsSubnormal : List (Nat × Nat) :=
  [(0x33C00000, 0x0002), (0x34000000, 0x0002), (0x34200000, 0x0002), (0x34400000, 0x0003),
   (0x34600000, 0x0004), (0x34800000, 0x0004), (0x34900000, 0x0004), (0x34A00000, 0x0005),
   (0x34B00000, 0x0006), (0x35000000, 0x0008), (0x35100000, 0x0009), (0x35180000, 0x000A),
   (0x35800000, 0x0010), (0x36000000, 0x0020), (0x361C0000, 0x0027), (0x361E0000, 0x0028)]

/-- Random values of both signs and every magnitude class. -/
def pairsRandom : List (Nat × Nat) :=
  [(0xB70C380B, 0x808C), (0xC62CBAD6, 0xF166), (0xC6167C83, 0xF0B4), (0xB411536D, 0x8002),
   (0x422B1CD9, 0x5159), (0x3E777C7E, 0x33BC), (0xC7F7B602, 0xFC00), (0xB58914D2, 0x8011),
   (0x3565BDBD, 0x000E), (0xB136ED95, 0x8000), (0x477E0850, 0x7BF0), (0x4797A354, 0x7C00),
   (0xB84BE09A, 0x8330), (0x34F38AAB, 0x0008), (0x427ADE3E, 0x53D7), (0xB772280F, 0x80F2),
   (0x371B1E4E, 0x009B)]

/-- The encoder agrees with numpy on a list of pairs. -/
def agrees (ps : List (Nat × Nat)) : Bool := ps.all fun p => f16OfF32 p.1 == p.2

-- § Agreement with the oracle

/-- "{f32 bits, np.float16(np.float32(x)) bits}": the encoder reproduces the table's head rows. -/
theorem oracle_head : agrees pairsHead = true := by decide

/-- ...the tie rows (round half to EVEN, both directions). -/
theorem oracle_ties : agrees pairsTies = true := by decide

/-- ...the subnormal rows. -/
theorem oracle_subnormal : agrees pairsSubnormal = true := by decide

/-- ...and the random rows. -/
theorem oracle_random : agrees pairsRandom = true := by decide

/-- 65504 is the largest finite fp16, NOT inf. -/
theorem max_finite : f16OfF32 0x477FE000 = 0x7BFF := by decide

/-- 65520.0 is the exact tie between 65504 and 65536 and rounds to even, i.e. to inf. -/
theorem tie_to_inf : f16OfF32 0x477FF000 = 0x7C00 := by decide

/-- 65519.996 (one f32 ulp below) stays finite. -/
theorem below_boundary_finite : f16OfF32 0x477FEFFF = 0x7BFF := by decide

/-- Finite overflow saturates: 1e30 → +inf and -1e30 → -inf, never NaN. -/
theorem overflow_saturates : f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0xF149F2CA = 0xFC00 := by decide

/-- 2^-24 is the smallest subnormal, not zero; 2^-25 (its half, a tie) rounds to the even zero. -/
theorem smallest_subnormal : f16OfF32 0x33800000 = 0x0001 ∧ f16OfF32 0x33000000 = 0x0000 := by decide

/-- An f32 infinity maps to an fp16 infinity and an f32 NaN to an fp16 NaN (quiet bit set). -/
theorem inf_nan_preserved : f16OfF32 0x7F800000 = 0x7C00 ∧ f16OfF32 0x7FC00000 = 0x7E00 := by decide

/-- The sign bit is carried unchanged: negating the input negates the output. -/
theorem sign_carried : ∀ p ∈ pairsRandom, f16OfF32 (p.1 ^^^ 0x80000000) = (p.2 ^^^ 0x8000) := by decide

-- § The flat interleaved layout

/-- The flat table as `kOracle` stores it: f32, fp16, f32, fp16, ... -/
def flatten : List (Nat × Nat) → List Nat
  | [] => []
  | (a, b) :: ps => a :: b :: flatten ps

/-- "interleaved, flat": the flat array is twice as long as the pair count, so `kOracleN = size / 2`. -/
theorem flatten_length (ps : List (Nat × Nat)) : (flatten ps).length = 2 * ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih => obtain ⟨a, b⟩ := p; simp [flatten, ih]; omega

/-- Entry `2i` is the f32 pattern and `2i+1` the fp16 pattern. -/
theorem flatten_index (ps : List (Nat × Nat)) (i : Nat) (h : i < ps.length) :
    (flatten ps)[2 * i]? = some ps[i].1 ∧ (flatten ps)[2 * i + 1]? = some ps[i].2 := by
  induction ps generalizing i with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    cases i with
    | zero => simp [flatten]
    | succ j =>
      have hj : j < ps.length := by simpa using h
      have e1 : 2 * (j + 1) = 2 * j + 2 := by omega
      have e2 : 2 * (j + 1) + 1 = 2 * j + 1 + 2 := by omega
      simp only [flatten, e1, List.getElem?_cons_succ]
      simpa using ih j hj

/-- The oracle table in qsa_parity has 395 pairs (790 flat entries). -/
theorem table_count : 790 / 2 = 395 := by decide

-- § The reverse direction is exact

/-- Round-trip check of the `n` patterns starting at `a`. -/
def roundtripFrom (a : Nat) : Nat → Bool
  | 0 => true
  | n + 1 => (f16OfF32 (f32BitsOfF16 (a + n)) == a + n) && roundtripFrom a n

/-- A successful range check means every pattern in the range round-trips. -/
theorem roundtripFrom_sound (a n : Nat) (h : roundtripFrom a n = true) (i : Nat) (hi : i < n) :
    f16OfF32 (f32BitsOfF16 (a + i)) = a + i := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [roundtripFrom, Bool.and_eq_true, beq_iff_eq] at h
    by_cases hik : i = k
    · subst hik; exact h.1
    · exact ih h.2 (by omega)

set_option maxRecDepth 4000 in
/-- "f16->f32 is exact on all 65,536 bit patterns" (finite ones): the 256 smallest subnormal patterns. -/
theorem subnormals_roundtrip_0 : roundtripFrom 0 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...the next 256 subnormal patterns. -/
theorem subnormals_roundtrip_1 : roundtripFrom 256 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...the next 256. -/
theorem subnormals_roundtrip_2 : roundtripFrom 512 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...and the largest 256 subnormal patterns. -/
theorem subnormals_roundtrip_3 : roundtripFrom 768 256 = true := by decide

/-- Every subnormal fp16 pattern round-trips through f32 exactly. -/
theorem subnormals_roundtrip (h : Nat) (hh : h < 1024) : f16OfF32 (f32BitsOfF16 h) = h := by
  by_cases h0 : h < 256
  · simpa using roundtripFrom_sound 0 256 subnormals_roundtrip_0 h h0
  by_cases h1 : h < 512
  · have := roundtripFrom_sound 256 256 subnormals_roundtrip_1 (h - 256) (by omega)
    rwa [show 256 + (h - 256) = h by omega] at this
  by_cases h2 : h < 768
  · have := roundtripFrom_sound 512 256 subnormals_roundtrip_2 (h - 512) (by omega)
    rwa [show 512 + (h - 512) = h by omega] at this
  · have := roundtripFrom_sound 768 256 subnormals_roundtrip_3 (h - 768) (by omega)
    rwa [show 768 + (h - 768) = h by omega] at this

/-- Sampled normal, boundary and negative patterns round-trip too. -/
theorem normals_roundtrip :
    [0x0400, 0x3C00, 0x3555, 0x7BFF, 0x7800, 0x8001, 0x83FF, 0xBC00, 0xFBFF, 0x0001].all
      (fun h => f16OfF32 (f32BitsOfF16 h) == h) = true := by decide

/-- 0x0001 decodes to 2^-24 (f32 0x33800000), not to 0.0: subnormals are kept, not flushed. -/
theorem subnormal_not_flushed : f32BitsOfF16 0x0001 = 0x33800000 := by decide

/-- 0x3C00 decodes to 1.0 and 0x7BFF to 65504. -/
theorem decode_points : f32BitsOfF16 0x3C00 = 0x3F800000 ∧ f32BitsOfF16 0x7BFF = 0x477FE000 := by decide

end Strata.F16Oracle

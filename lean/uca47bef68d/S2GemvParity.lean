/-!
# MODULE: s2_gemv_parity
SOURCES: src/kernels/s2_gemv_parity.cpp
P2.S2's parity test for the S2 (Q2_0) GEMV with fp16 activations, against a dot product built on the scalar
Q2_0 decoder that `dequant_xcheck` proved equal to ggml's.

## Source semantics
Q2_0: 64 elements per block, raw block `{fp16 d; u8 qs[16]}`, element `i` at byte `i/4` bits `(i%4)*2`, value
`(code - 1)·d`.  The weight planes hold row `o` as a contiguous run of `nb = n_in/64` blocks (16 code bytes and
one widened scale each).  The reference rebuilds each raw block from the planes (re-narrowing the scale exactly
by looking up the fp16 pattern it came from) and accumulates in the kernel's order.  Scales include full-mantissa
patterns, because with powers of two only every product is exact and no rounding can occur.  The comparison is
relative per row, and the reference must not be constant.

## Form template identifiers
`dequantize_q2_0` → q2_decode; `codes`/`scales` planes → code_plane/scale_plane; `kScales` → scale_patterns;
`s2_gemv` → gemv_s2; `spread` → reference_spread.
-/

namespace Ref.S2Gemv

-- § The Q2_0 block

/-- Elements per block. -/
@[reducible] def QK : Nat := 64
/-- Raw block bytes: fp16 scale and 16 code bytes. -/
@[reducible] def RAW_BYTES : Nat := 2 + QK / 4

/-- A Q2_0 block is 18 bytes for 64 elements. -/
theorem raw_bytes : RAW_BYTES = 18 := by exact id (by decide)

/-- Element `i`'s 2-bit code. -/
@[reducible] def code (qs : Nat → Nat) (i : Nat) : Nat := (qs (i / 4) >>> ((i % 4) * 2)) &&& 3

/-- Every code is 0..3, so the decoded multiplier `(code - 1)` is in {-1, 0, 1, 2}. -/
theorem code_range (qs : Nat → Nat) (i : Nat) : code qs i < 4 := by
  have := @Nat.and_le_right (qs (i / 4) >>> ((i % 4) * 2)) 3; unfold code; exact id (by omega)

/-- The decoded integer multiplier. -/
@[reducible] def mult (c : Nat) : Int := (c : Int) - 1

/-- The four codes decode to exactly -1, 0, 1, 2. -/
theorem mult_values : (List.range 4).map mult = [-1, 0, 1, 2] := by exact id (by decide)

/-- The 64 elements of a block read the 16 code bytes, four per byte. -/
theorem block_bytes (i : Nat) (h : i < QK) : i / 4 < 16 := by simp [QK] at h; exact id (by omega)

/-- Four consecutive elements share one byte at distinct bit offsets 0, 2, 4, 6. -/
theorem quad_offsets (b : Nat) : (List.range 4).map (fun j => ((4 * b + j) % 4) * 2) = [0, 2, 4, 6] := by
  exact id (by simp [List.range_succ])

-- § The planes and the raw rebuild

/-- Row `o`, block `b`: the block's code bytes start at `(o·nb + b)·16` and its scale at `o·nb + b`. -/
@[reducible] def blockIndex (nb o b : Nat) : Nat := o * nb + b

/-- "row o occupies a contiguous run of nb blocks": block indices of distinct (row, block) pairs differ. -/
theorem blockIndex_injective (nb o b o' b' : Nat) (hb : b < nb) (hb' : b' < nb)
    (h : blockIndex nb o b = blockIndex nb o' b') : o = o' ∧ b = b' := by
  simp only [blockIndex] at h
  have e1 : (o * nb + b) / nb = o := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb]; exact id (by omega)
  have e2 : (o' * nb + b') / nb = o' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb']; exact id (by omega)
  have ho : o = o' := by rw [← e1, ← e2, h]
  subst ho; constructor <;> exact id (by omega)

/-- The real shapes: n_in 2560 gives 40 blocks per row; n_in must be a multiple of 64. -/
theorem real_shapes : 2560 % QK = 0 ∧ 2560 / QK = 40 := by exact id (by decide)

/-- The scale bytes, little-endian, as the reference writes them. -/
@[reducible] def scaleBytes (d : Nat) : Nat × Nat := (d &&& 0xFF, d >>> 8)

/-- "raw[0] = d & 0xFF; raw[1] = d >> 8" reassembles to the fp16 pattern. -/
theorem scaleBytes_roundtrip (d : Nat) (_h : d < 65536) :
    (scaleBytes d).1 + (scaleBytes d).2 * 256 = d := by
  simp only [scaleBytes]
  rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
  exact id (by omega)

/-- fp16 → f32 bit pattern (the widening the plane stores). -/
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

/-- The scale patterns of the fixture. -/
@[reducible] def kScales : List Nat :=
  [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000, 0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800,
   0x1400, 0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B, 0xBE00, 0xB555, 0xC248, 0x2AAB, 0x4A2C, 0x2AAB]

/-- The re-narrowing lookup: the first pattern whose widening equals the plane's value. -/
@[reducible] def narrow (w : Nat) : Option Nat := kScales.find? (fun c => f32BitsOfF16 c == w)

/-- "re-narrowing is exact and the scalar decoder sees the same value the kernel does": every table pattern
    is recovered from its widening. -/
theorem narrow_exact : kScales.all (fun c => narrow (f32BitsOfF16 c) == some c) = true := by exact id (by decide)

/-- "they are deliberately NOT all powers of two": the second group has non-zero fp16 mantissas. -/
theorem full_mantissas : [0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B].all (fun c => c &&& 0x3FF != 0) = true := by
  exact id (by decide)

/-- The first group IS powers of two (zero mantissa), the case where "every product was exact". -/
theorem pow2_group : [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000].all (fun c => c &&& 0x3FF == 0) = true := by
  exact id (by decide)

/-- "(code-1) is in {-1,0,1,2} and a power-of-two times an fp16 is exact": multiplying an 11-bit significand by
    a multiplier of at most 2 needs at most 12 bits, so it never rounds in f32's 24. -/
theorem products_fit_f32 (m : Nat) (hm : m < 2 ^ 11) (k : Nat) (hk : k ≤ 2) : m * k < 2 ^ 24 := by
  have : m * k ≤ m * 2 := Nat.mul_le_mul_left _ hk
  exact id (by omega)

/-- No pattern in the table is NaN or inf (exponent 31): "a random 16-bit pattern can be NaN". -/
theorem table_finite : kScales.all (fun c => (c >>> 10) &&& 0x1F != 31) = true := by exact id (by decide)

-- § Comparison and non-vacuity

/-- A row passes when `|ref - got| ≤ tol · |ref|` (tol as p/q). -/
@[reducible] def rowOk (refv got : Int) (p q : Nat) : Bool := decide ((refv - got).natAbs * q ≤ p * refv.natAbs)

/-- "a zero matrix and a zero activation vector agree at zero": a constant-zero reference passes any kernel
    that also returns zero, so agreement proves nothing without spread. -/
theorem zero_agrees (p q : Nat) : rowOk 0 0 p q = true := by exact id (by simp [rowOk])

/-- "VACUOUS: the reference is constant": the spread test fails exactly when lo = hi. -/
@[reducible] def spreadOk (lo hi : Int) : Bool := decide (hi - lo > 0)

/-- A constant reference is rejected. -/
theorem constant_rejected (v : Int) : spreadOk v v = false := by exact id (by simp [spreadOk])

/-- "the phase spec allows 1e-3 for FP16 paths": the default 1e-5 is a hundred times tighter. -/
theorem tol_vs_spec : 100 * 1 = 100 ∧ (1 : Nat) * 1000 ≤ 100000 := by exact id (by decide)

end Ref.S2Gemv




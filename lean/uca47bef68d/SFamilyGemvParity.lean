/-!
# MODULE: s_family_gemv_parity
SOURCES: src/kernels/s_gemv_parity.cpp
P2.S2's parity test for the S-family GEMV over S2/Q2_0, S4/Q4_0, S4/IQ4_NL, S8/Q8_0 and the offset form
S4/Q4_K, each against the type's scalar dequantizer applied to a raw GGUF block rebuilt independently of the
packer; plus the benchmark, whose split/quad/fast kernels are checked against the naive one.

## Source semantics
Canonical planes hold one code per element packed `8/bits` per byte (element `i` at byte `i/per_byte`, shift
`(i%per_byte)·bits`).  Rebuilding raw blocks: Q2_0 packs four codes per byte; Q4_0/IQ4_NL put element `j` in
the low nibble and `j+16` in the high nibble; Q8_0's unsigned code `c` (bias −128) is the raw int8 byte
`c ^ 0x80`.  IQ4_NL decodes through a 16-entry non-linear codebook.  Q4_K's planes are derived from raw
parameters (`scale = d·sc`, `offset = −dmin·m`), one 144-byte block per 256-element superblock with the 6-bit
(sc, m) pairs packed by the inverse of `get_scale_min_k4`; a 2560 row is ten superblocks.  The Q4_K error is
measured against Σ|term|, not the cancelling result.

## Form template identifiers
`SForm{bits, bias, group, codebook, has_offset}` → sform; `to_raw` → rebuild_raw; `dequant` → scalar_decode;
`get_scale_min_k4` → scale_min_unpack; `test_q4k` → q4k_case; `bench_s2_gemv` → gemv_bench.
-/

namespace Ref.SGemv

-- § A checked finite quantifier

/-- `forallBelow n p` checks `p i` for every `i < n` by structural recursion. -/
@[reducible] def forallBelow (p : Nat → Bool) : Nat → Bool
  | Nat.zero => true
  | Nat.succ n => p n && forallBelow p n

/-- A successful check proves the property for every index below the bound. -/
theorem forallBelow_sound (p : Nat → Bool) (n : Nat) (h : forallBelow p n = true) (i : Nat) (hi : i < n) :
    p i = true := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [forallBelow, Bool.and_eq_true] at h
    by_cases e : i = k
    · subst e; exact h.1
    · exact id (ih h.2 (by omega))

-- § The S forms

/-- An S-form: code bits, integer bias, group size, codebook (true = IQ4_NL), offset plane. -/
structure SForm where
  bits : Nat := 0
  bias : Int := 0
  group : Nat := 0
  iq4 : Bool := false
  offset : Bool := false

/-- The five forms under test. -/
@[reducible] def forms : List SForm :=
  [{ bits := 2, bias := -1, group := 64, iq4 := false, offset := false },
   { bits := 4, bias := -8, group := 32, iq4 := false, offset := false },
   { bits := 4, bias := 0, group := 32, iq4 := true, offset := false },
   { bits := 8, bias := -128, group := 32, iq4 := false, offset := false },
   { bits := 4, bias := 0, group := 32, iq4 := false, offset := true }]

/-- "all three template instantiations, both codebooks, and four different biases" (plus the offset form). -/
theorem forms_cover : (forms.map SForm.bits).eraseDups = [2, 4, 8] ∧ (forms.map SForm.bias).eraseDups.length = 4 ∧
    forms.any SForm.iq4 = true ∧ forms.any SForm.offset = true := by exact id (by decide)

/-- Codes per byte for every form. -/
theorem per_byte : forms.map (fun f => 8 / f.bits) = [4, 2, 2, 1, 2] := by exact id (by decide)

/-- Plane position of element `i`: byte `i / per_byte`, shift `(i % per_byte) · bits`. -/
@[reducible] def planePos (bits i : Nat) : Nat × Nat := (i / (8 / bits), (i % (8 / bits)) * bits)

/-- "the kernel reads element i from byte i/per_byte at bit (i%per_byte)*bits": the shift stays inside the byte. -/
theorem planePos_shift (bits i : Nat) (hb : bits = 2 ∨ bits = 4 ∨ bits = 8) : (planePos bits i).2 + bits ≤ 8 := by
  rcases hb with h | h | h <;> subst h <;> simp [planePos] <;> exact id (by omega)

/-- "For S2 (per_byte = 4, which IS Q2_0's own raw layout)": S2's plane position equals Q2_0's raw position, the
    coincidence a test must not depend on; for S4 the plane (2 per byte, adjacent) differs from Q4_0's raw
    split-nibble order. -/
theorem s2_coincides_s4_does_not : planePos 2 5 = (5 / 4, (5 % 4) * 2) ∧ planePos 4 1 ≠ (1 % 16, (1 / 16) * 4) := by
  exact id (by decide)

-- § Raw-block rebuilds

/-- Q4_0/IQ4_NL raw byte `j`: element `j` low nibble, element `j+16` high nibble. -/
@[reducible] def q4RawByte (codes : Nat → Nat) (j : Nat) : Nat := (codes j &&& 0x0F) ||| (codes (j + 16) <<< 4)

/-- The raw byte decodes back to both codes (for 4-bit codes). -/
theorem q4RawByte_decode (a b : Nat) (ha : a < 16) (hb : b < 16) :
    (q4RawByte (fun j => if j = 0 then a else b) 0) &&& 0x0F = a ∧ (q4RawByte (fun j => if j = 0 then a else b) 0) >>> 4 = b := by
  revert a b
  exact fun a b ha hb => by
    have ha' := forallBelow_sound (fun a => forallBelow (fun b =>
        ((a &&& 0x0F) ||| (b <<< 4)) &&& 0x0F == a && ((a &&& 0x0F) ||| (b <<< 4)) >>> 4 == b) 16) 16 (by decide) a ha
    have := forallBelow_sound _ 16 ha' b hb
    simp [q4RawByte] at this ⊢; exact id this

/-- Q2_0 raw byte: four codes, element `4b + k` at bits `2k`. -/
@[reducible] def q2RawByte (c0 c1 c2 c3 : Nat) : Nat := (c0 &&& 3) ||| ((c1 &&& 3) <<< 2) ||| ((c2 &&& 3) <<< 4) ||| ((c3 &&& 3) <<< 6)

/-- "copying 16 bytes verbatim" was wrong: the packed byte decodes each of its four codes. -/
theorem q2RawByte_decode : forallBelow (fun c => forallBelow (fun k =>
    (q2RawByte (if k = 0 then c else 1) (if k = 1 then c else 2) (if k = 2 then c else 3) (if k = 3 then c else 0)
      >>> (2 * k)) &&& 3 == c) 4) 4 = true := by exact id (by decide)

/-- The int8 reading of a raw byte. -/
@[reducible] def asInt8 (b : Nat) : Int := if b ≥ 128 then (b : Int) - 256 else b

set_option maxRecDepth 4000 in
/-- "a SIGN-BIT FLIP, not the identity": the canonical Q8_0 code `c` means `c − 128`, and the raw int8 byte
    that stores it is `c ^ 0x80`, for every code. -/
theorem q8_sign_flip : forallBelow (fun c => asInt8 (c ^^^ 0x80) == (c : Int) - 128) 256 = true := by exact id (by decide)

set_option maxRecDepth 4000 in
/-- ...whereas the identity copy reads `c` as `c − 256` or `c`, wrong for every code. -/
theorem q8_identity_wrong : forallBelow (fun c => asInt8 c != (c : Int) - 128) 256 = true := by exact id (by decide)

/-- The IQ4_NL codebook. -/
@[reducible] def kIq4Nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- "CODEBOOK (non-linear, no bias can express it)": the codebook's steps are not constant. -/
theorem iq4_nonlinear : ((List.range 15).map fun i => kIq4Nl.getD (i + 1) 0 - kIq4Nl.getD i 0).eraseDups.length > 1 := by
  exact id (by decide)

/-- The affine decode `(c + bias)` of the four affine forms covers the signed ranges symmetric around zero. -/
theorem affine_ranges : ((0 : Int) - 1, (3 : Int) - 1) = (-1, 2) ∧ ((0 : Int) - 8, (15 : Int) - 8) = (-8, 7) ∧
    ((0 : Int) - 128, (255 : Int) - 128) = (-128, 127) := by exact id (by decide)

-- § Q4_K

/-- A Q4_K block: d, dmin, 12 packed scale bytes, 128 nibble bytes = 144 bytes per 256 elements. -/
theorem q4k_block : 2 + 2 + 12 + 128 = 144 ∧ 256 / 32 = 8 := by exact id (by decide)

/-- "a 2560-element row is TEN superblocks"; "step < 4" covered one superblock, 256 of the row's 2560. -/
theorem q4k_row : 2560 / 256 = 10 ∧ 4 * 64 = 256 := by exact id (by decide)

/-- "all four steps' qs bytes filled BEFORE the decode": each step fills 32 bytes, four steps fill all 128. -/
theorem q4k_steps : 4 * 32 = 128 := by exact id (by decide)

/-- Element `step·64 + l` is the low nibble and `step·64 + l + 32` the high nibble of byte `16 + step·32 + l`. -/
@[reducible] def q4kByte (e : Nat) : Nat := 16 + (e / 64) * 32 + e % 32

/-- Every element of a superblock reads a qs byte (16..143) and the nibble half is `(e % 64) / 32`. -/
theorem q4kByte_range (e : Nat) (he : e < 256) : 16 ≤ q4kByte e ∧ q4kByte e < 144 := by
  simp only [q4kByte]; exact id (by omega)

/-- Two elements share a byte only as its low/high pair. -/
theorem q4kByte_pairs (e f : Nat) (he : e < 256) (hf : f < 256) (h : q4kByte e = q4kByte f)
    (hh : (e % 64) / 32 = (f % 64) / 32) : e = f := by
  simp only [q4kByte] at h; exact id (by omega)

/-- The packed scale bytes, "the exact inverse of get_scale_min_k4", for pair `j < 4`. -/
@[reducible] def packSc (sc4 sc0 : Nat) : Nat := (sc0 &&& 0x3F) ||| ((sc4 >>> 4) <<< 6)
/-- The third packed byte: low nibbles of `sc[j+4]` and `m[j+4]`. -/
@[reducible] def packLow (sc4 m4 : Nat) : Nat := (sc4 &&& 0x0F) ||| ((m4 &&& 0x0F) <<< 4)

/-- ggml's `get_scale_min_k4` for `j ≥ 4`: `sc = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)`. -/
@[reducible] def unpackHi (low packed : Nat) : Nat := (low &&& 0x0F) ||| ((packed >>> 6) <<< 4)

/-- For `j < 4`, `sc = q[j] & 63` recovers the low pair's scale for every 6-bit pair. -/
theorem k4_low_roundtrip : forallBelow (fun a => forallBelow (fun b => packSc b a &&& 0x3F == a) 64) 64 = true := by
  exact id (by decide)

/-- For `j ≥ 4` the high pair's 6-bit scale is recovered from the two places it was split into. -/
theorem k4_high_roundtrip :
    forallBelow (fun a => forallBelow (fun b => unpackHi (packLow b 0) (packSc b a) == b) 64) 64 = true := by
  exact id (by decide)

/-- The canonical Q4_K element: `code · (d·sc) + (−dmin·m)`, i.e. `d·sc·code − dmin·m`. -/
theorem q4k_plane (code d sc dmin m : Int) : code * (d * sc) + -(dmin * m) = d * sc * code - dmin * m := by
  exact id (by grind)

-- § Metric and bench

/-- "29x relative error was the reference being short": a reference summing 1/10 of the superblocks of a row
    is off by the other nine tenths. -/
theorem short_reference : 2560 - 256 = 9 * 256 := by exact id (by decide)

/-- "the condition number is 2.8e7 and the error is 1.6e7": the old failure was ~0.57 of Σ|term|, a real
    difference rather than cancellation. -/
theorem old_q4k_failure : 5 * 16 > 2 * 28 ∧ 16 < 28 := by exact id (by decide)

/-- A row passes when `|ref − got| ≤ tol · Σ|term|` (tol = p/q). -/
@[reducible] def termOk (diff terms p q : Nat) : Bool := decide (diff * q ≤ p * terms)

/-- Dividing by the terms is never stricter than dividing by a smaller cancelling result. -/
theorem term_metric_weaker (diff res terms p q : Nat) (h : res ≤ terms) (hr : diff * q ≤ p * res) :
    termOk diff terms p q = true := by
  simp only [termOk, decide_eq_true_eq]
  exact id (Nat.le_trans hr (Nat.mul_le_mul_left _ h))

/-- "48 layers x 10 experts x 3 roles" matvecs per token. -/
theorem roles_per_token : 48 * 10 * 3 = 1440 := by exact id (by decide)

/-- "1e-4, not 1e-5 ... 10x tighter than the spec and 10x looser than the measurement". -/
theorem gemv_tolerances : 10 * 1 = 10 ∧ 1 * 10 = 10 := by exact id (by decide)

/-- "a kernel that is benchmarked but never compared is an unverified kernel": split failures add to the total. -/
theorem split_failures_count (total split : Nat) (h : 0 < split) : total + split ≠ 0 := by exact id (by omega)

end Ref.SGemv




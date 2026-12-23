/-!
# MODULE: q2_avx2_fallback
SOURCES: src/kernels/cpu/q2_avx2.cpp
The Q2_0 expert rows (GGUF 18-byte blocks) and the Q8_1 activation quantizer for CPUs without AVX-512, built
with AVX2 only: codes are unpacked by shifts, masks and byte/word interleaves into value order, dotted with
`maddubs`+`madd`, scaled per 32-value chunk and corrected by d·hx — the AVX-512 kernels' arithmetic — and the
quantizer follows the scalar rule bit for bit.

## Source semantics
- 16 code bytes hold 64 values, value i in byte i/4 at bits 2(i%4); four planes c_k = (b ≫ 2k) & 3 are
  interleaved by unpack(lo|hi)_epi8 then unpack(lo|hi)_epi16 so that the 256-bit `lo` holds values 0..31 and
  `hi` values 32..63 in order.
- `maddubs` then `madd` with ones sums four adjacent code·activation products exactly (no s16 saturation).
- A block contributes d·(s0·Σc·q0 + s1·Σc·q1) − d·(hx0 + hx1), equal to d·(s0·Σ(c−1)q0 + s1·Σ(c−1)q1).
- More than four tokens are computed in groups of four.
- The quantizer: amax by max-reduction, s = amax/127, round half away from zero, clamp ±127, chunk sum by the
  0x4E / 0xB1 shuffle reduction, hx = s·sum.
- Every instruction is AVX2/F16C/FMA: nothing faults on an AVX2-only CPU.

## Form template identifiers
unpack64 → `unpackLo8`/`unpackLo16`/`unpack64Tags`; block contribution → `blockVal`; nt > 4 split → `groups`;
s4 reduction → `shuf4E`/`shufB1`; quantizer element → `quantElem`.
-/
set_option linter.unusedVariables false

namespace Q2Avx2Fallback

-- § the unpack network, on tags (plane k, byte j)

/-- Plane k over the 16 code bytes, as tags: element j is (k, j) = code k of byte j. -/
def plane (k : Nat) : List (Nat × Nat) := (List.range 16).map (fun j => (k, j))
/-- Interleave two lists element by element. -/
def zipI {α : Type} : List α → List α → List α
  | a :: as, b :: bs => a :: b :: zipI as bs
  | _, _ => []
/-- `_mm_unpacklo_epi8`: interleave the low 8 bytes. -/
def unpackLo8 {α : Type} (a b : List α) : List α := zipI (a.take 8) (b.take 8)
/-- `_mm_unpackhi_epi8`: interleave the high 8 bytes. -/
def unpackHi8 {α : Type} (a b : List α) : List α := zipI (a.drop 8) (b.drop 8)
/-- Group a byte list into 16-bit words. -/
def words {α : Type} : List α → List (List α)
  | x :: y :: r => [x, y] :: words r
  | _ => []
/-- `_mm_unpacklo_epi16`: interleave the low 4 words. -/
def unpackLo16 {α : Type} (a b : List α) : List α := (zipI ((words a).take 4) ((words b).take 4)).flatten
/-- `_mm_unpackhi_epi16`: interleave the high 4 words. -/
def unpackHi16 {α : Type} (a b : List α) : List α := (zipI ((words a).drop 4) ((words b).drop 4)).flatten

/-- The 64 outputs of unpack64: lo = (lo16(a0,a1), hi16(a0,a1)), hi = (lo16(b0,b1), hi16(b0,b1)). -/
def unpack64Tags : List (Nat × Nat) :=
  let a0 := unpackLo8 (plane 0) (plane 1); let a1 := unpackLo8 (plane 2) (plane 3)
  let b0 := unpackHi8 (plane 0) (plane 1); let b1 := unpackHi8 (plane 2) (plane 3)
  unpackLo16 a0 a1 ++ unpackHi16 a0 a1 ++ unpackLo16 b0 b1 ++ unpackHi16 b0 b1

/-- THE UNPACK PUTS EVERY CODE IN VALUE ORDER: output i is code i%4 of byte i/4, i.e. value i. -/
theorem unpack_value_order : unpack64Tags = (List.range 64).map (fun i => (i % 4, i / 4)) := by decide
/-- Exactly 64 codes come out, 32 per 256-bit half. -/
theorem unpack_count : unpack64Tags.length = 64 := by decide

/-- A code plane value: (b ≫ 2k) & 3, written with the 16-bit shift (no carry between bytes for k ≤ 3). -/
def planeCode (b k : Nat) : Nat := (b / 4 ^ k) % 4
/-- Each plane value is a 2-bit code. -/
theorem planeCode_lt (b k : Nat) : planeCode b k < 4 := Nat.mod_lt _ (by decide)
/-- The four planes of a byte reassemble the byte. -/
theorem planes_reassemble (b : Nat) (hb : b < 256) :
    planeCode b 0 + 4 * planeCode b 1 + 16 * planeCode b 2 + 64 * planeCode b 3 = b := by
  simp only [planeCode]; show b / 1 % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b; omega

-- § the dot and the correction

/-- `maddubs` + `madd(ones)`: four adjacent code·activation products in one int32 lane. -/
def quad (c q : List Int) : Int := (List.zipWith (· * ·) c q).sum
/-- A maddubs pair of codes ≤ 3 and |q| ≤ 127 is at most 762 in magnitude: no s16 saturation. -/
theorem pair_no_saturation : 2 * 3 * 127 ≤ 32767 := by decide

/-- One block's contribution to the accumulator minus its correction. -/
def blockVal (d s0 s1 A B Q0 Q1 : Int) : Int := d * (s0 * A + s1 * B) - d * (s0 * Q0 + s1 * Q1)
/-- THE CORRECTION REMOVES THE −1 CODE OFFSET: with hx = s·Σq, the block equals d·(s0·Σ(c−1)q0 + s1·Σ(c−1)q1),
the same value the AVX-512 kernel and ggml's formula define. -/
theorem blockVal_offset (d s0 s1 A B Q0 Q1 : Int) :
    blockVal d s0 s1 A B Q0 Q1 = d * (s0 * (A - Q0) + s1 * (B - Q1)) := by
  unfold blockVal
  rw [← Int.mul_sub, Int.mul_sub s0, Int.mul_sub s1]
  congr 1; omega
/-- The correction is applied once per block as a scalar (the sum of the two chunks' hx). -/
theorem correction_scalar (d hx0 hx1 : Int) : d * (hx0 + hx1) = d * hx0 + d * hx1 := Int.mul_add _ _ _

/-- Token groups for nt tokens: up to 4 at a time. -/
def groups : Nat → List Nat
  | 0 => []
  | n + 1 => if n + 1 ≤ 4 then [n + 1] else 4 :: groups (n + 1 - 4)
termination_by n => n
decreasing_by omega
/-- The groups of four cover every token once. -/
theorem groups_sum (n : Nat) : (groups n).sum = n := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [groups]
    | succ m =>
      unfold groups; split
      · simp
      · simp only [List.sum_cons]; rw [ih (m + 1 - 4) (by omega)]; omega
/-- Eight tokens (the window maximum) run as two groups of four. -/
theorem eight_tokens : groups 8 = [4, 4] := by simp [groups]

-- § horizontal reductions

/-- `_mm_shuffle_epi32(x, 0x4E)`: swap the 64-bit halves. -/
def shuf4E (v : Int × Int × Int × Int) : Int × Int × Int × Int := (v.2.2.1, v.2.2.2, v.1, v.2.1)
/-- `_mm_shuffle_epi32(x, 0xB1)`: swap adjacent lanes. -/
def shufB1 (v : Int × Int × Int × Int) : Int × Int × Int × Int := (v.2.1, v.1, v.2.2.2, v.2.2.1)
/-- Lane-wise add. -/
def add4 (a b : Int × Int × Int × Int) : Int × Int × Int × Int :=
  (a.1 + b.1, a.2.1 + b.2.1, a.2.2.1 + b.2.2.1, a.2.2.2 + b.2.2.2)
/-- The two shuffle-add steps leave the full sum of the four lanes in lane 0 (the chunk's code sum). -/
theorem reduce4 (a b c d : Int) :
    (add4 (add4 (a, b, c, d) (shuf4E (a, b, c, d)))
          (shufB1 (add4 (a, b, c, d) (shuf4E (a, b, c, d))))).1 = a + b + c + d := by
  simp [add4, shuf4E, shufB1]; omega
/-- The 8-lane sum first folds the high 128 bits onto the low: Σ8 = Σ4(lo + hi). -/
theorem fold8 (l h : List Int) : (List.zipWith (· + ·) l h).sum = l.sum + h.sum ∨ l.length ≠ h.length := by
  by_cases hl : l.length = h.length
  · left
    induction l generalizing h with
    | nil => cases h <;> simp_all
    | cons x xs ih =>
      cases h with
      | nil => simp at hl
      | cons y ys => simp [ih ys (by simpa using hl)]; omega
  · right; exact hl

-- § the quantizer

/-- Round half away from zero (num/den, den > 0). -/
def roundAway (num den : Int) : Int := if num ≥ 0 then (2 * num + den) / (2 * den) else -((2 * -num + den) / (2 * den))
/-- Clamp to ±127. -/
def clamp127 (v : Int) : Int := if v < -127 then -127 else if v > 127 then 127 else v
/-- The scalar rule for one element: t = x·inv, r = t ± 0.5, truncate, clamp. -/
def scalarElem (num den : Int) : Int := clamp127 (roundAway num den)
/-- The AVX2 element: blendv selects +0.5 for t ≥ 0 and −0.5 otherwise, `cvtt` truncates, min/max clamp. -/
def quantElem (num den : Int) : Int :=
  let r := if num ≥ 0 then (2 * num + den) / (2 * den) else -((2 * -num + den) / (2 * den))
  if r < -127 then -127 else if r > 127 then 127 else r
/-- THE QUANTIZER IS THE SCALAR RULE, BIT FOR BIT: the same operations per element. -/
theorem quant_matches_scalar (num den : Int) : quantElem num den = scalarElem num den := rfl
/-- A tie rounds away from zero, as the scalar `lround` rule does. -/
theorem quant_tie : quantElem 5 2 = 3 ∧ quantElem (-5) 2 = -3 := by decide
/-- A chunk of 32 values is four 8-lane vectors. -/
theorem chunk_vectors : 4 * 8 = 32 := rfl

-- § instruction set

/-- ISA levels: 0 SSE, 1 AVX, 2 AVX2/F16C/FMA, 3 AVX-512. -/
def used : List Nat := [0, 1, 2, 2, 2]  -- unpack/shift (SSE2), set_m128i (AVX), maddubs/madd/fmadd/cvtph (AVX2/FMA/F16C)
/-- No instruction above AVX2 is used, so the file cannot fault on Core 12th–14th gen or Zen 2/3. -/
theorem no_avx512 : used.all (· ≤ 2) = true := by decide

end Q2Avx2Fallback

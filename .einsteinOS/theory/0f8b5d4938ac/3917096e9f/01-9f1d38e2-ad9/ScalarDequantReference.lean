/-!
# MODULE: scalar_dequant_reference
SOURCES: include/strata/artifact/dequant.hpp
Scalar reference dequantizers transcribed from ggml: Q2_0, Q8_0, Q4_0, Q5_0, IQ4_NL, Q6_K, Q4_K, Q5_K, Q3_K,
IQ4_XS and the f32/f16/bf16 element types. Each block's byte layout, every element's value range, the
LSB-first 2-bit packing, the codebook, and the address trace of every K-quant loop nest (pointer bumps, the
`is++` counter, the shifting masks, the hoisted Q3_K mask) are modelled and proved.

## Source semantics
* Q2_0: block = { fp16 d; uint8 qs[16] } = 64 elements in 18 bytes; code {0,1,2,3} -> symbol {-1,0,+1,+2};
  v = (code-1)*d; 4 codes per byte, LSB-first (byte j/4, bits (j%4)*2). Every output is one of
  {-d,0,+d,+2d} for that block's own d. QK2_0 = 64 follows from the offset brackets, 128 does not.
* fp16 -> fp32 handles subnormals and infinities (agrees with the exact converter on all 65,536 inputs);
  bf16 -> fp32 is a 16-bit shift; read_u16 is little-endian.
* Q8_0 34 B/32; Q4_0 18 B/32 (low nibble j, high j+16); Q5_0 22 B/32 (5th bit j of qh); IQ4_NL 18 B/32 with
  an exact, strictly increasing, NON-linear 16-entry codebook.
* K-quants (256 elements): Q6_K 210 B (d LAST, scale = e/16, the four positions of an `l` use four different
  scales); Q4_K 144 B and Q5_K 176 B (d, dmin FIRST, 6-bit scale/min from get_scale_min_k4, Q5_K's 5th-bit
  mask shifts left by 2 per 64-group); Q3_K 110 B (no dmin, signed 6-bit scales -32, low bits -4 when the
  high bit is CLEAR, mask hoisted so it does not reset between halves); IQ4_XS 136 B (6-bit scale from
  scales_l nibble and 2 bits of scales_h at 2*ib, -32).

## Form template identifiers
fp16_to_fp32 → fp16ToFp32, bf16_to_fp32 → bf16ToFp32, read_u16 → readU16, dequantize_q2_0 → q2Code/q2Value,
kvalues_iq4nl → kvaluesIq4nl, get_scale_min_k4 → getScaleMinK4, dequantize_q6_K loop → q6kTrace (R6),
dequantize_q4_K loop → q4kTrace (R4), dequantize_q5_K loop → q5kTrace (R5), dequantize_q3_K loop → q3kTrace (R3),
dequantize_iq4_xs loop → iq4xsTrace (RX), block geometry → blockBytes / blockElems.
-/

-- § exhaustive-check infrastructure

/-- `allBelow n p` checks the Boolean predicate `p` on every `i < n`. -/
def allBelow : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n+1, p => p n && allBelow n p

/-- Soundness of `allBelow`. -/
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

-- § fp16 / bf16 / little-endian reads

/-- dequant.hpp's subnormal loop: `exp = 127-15+1; while (!(man & 0x400)) { man <<= 1; --exp; }`. -/
def normLoop : Nat → Nat → Nat → Nat × Nat
  | 0, m, e => (m, e)
  | f+1, m, e => if m &&& 0x400 = 0 then normLoop f (m <<< 1) (e - 1) else (m, e)

/-- `fp16_to_fp32` of dequant.hpp; `(exp - 15 + 127)` is uint32 arithmetic, i.e. `exp + 112`. -/
def fp16ToFp32 (h : Nat) : Nat :=
  let sign := (h >>> 15) &&& 1
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 0 then
    if man = 0 then sign <<< 31 else
    let p := normLoop 10 man (127 - 15 + 1)
    (sign <<< 31) ||| (p.2 <<< 23) ||| ((p.1 &&& 0x3FF) <<< 13)
  else if ex = 31 then (sign <<< 31) ||| 0x7F800000 ||| (man <<< 13)
  else (sign <<< 31) ||| ((ex + 127 - 15) <<< 23) ||| (man <<< 13)

/-- Real-value equality of fp16 `h` and f32 `y` (cross-multiplied into naturals). -/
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

/-- Chunk 0 of the fp16 exactness check (patterns 0..4095). -/
theorem exact_chunk0 : allFrom (4096 * 0) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 1 of the fp16 exactness check (patterns 4096..8191). -/
theorem exact_chunk1 : allFrom (4096 * 1) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 2 of the fp16 exactness check (patterns 8192..12287). -/
theorem exact_chunk2 : allFrom (4096 * 2) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 3 of the fp16 exactness check (patterns 12288..16383). -/
theorem exact_chunk3 : allFrom (4096 * 3) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 4 of the fp16 exactness check (patterns 16384..20479). -/
theorem exact_chunk4 : allFrom (4096 * 4) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 5 of the fp16 exactness check (patterns 20480..24575). -/
theorem exact_chunk5 : allFrom (4096 * 5) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 6 of the fp16 exactness check (patterns 24576..28671). -/
theorem exact_chunk6 : allFrom (4096 * 6) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 7 of the fp16 exactness check (patterns 28672..32767). -/
theorem exact_chunk7 : allFrom (4096 * 7) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 8 of the fp16 exactness check (patterns 32768..36863). -/
theorem exact_chunk8 : allFrom (4096 * 8) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 9 of the fp16 exactness check (patterns 36864..40959). -/
theorem exact_chunk9 : allFrom (4096 * 9) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 10 of the fp16 exactness check (patterns 40960..45055). -/
theorem exact_chunk10 : allFrom (4096 * 10) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 11 of the fp16 exactness check (patterns 45056..49151). -/
theorem exact_chunk11 : allFrom (4096 * 11) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 12 of the fp16 exactness check (patterns 49152..53247). -/
theorem exact_chunk12 : allFrom (4096 * 12) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 13 of the fp16 exactness check (patterns 53248..57343). -/
theorem exact_chunk13 : allFrom (4096 * 13) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 14 of the fp16 exactness check (patterns 57344..61439). -/
theorem exact_chunk14 : allFrom (4096 * 14) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- Chunk 15 of the fp16 exactness check (patterns 61440..65535). -/
theorem exact_chunk15 : allFrom (4096 * 15) 4096 (fun h => valueOK h (fp16ToFp32 h)) = true := by decide +kernel

/-- "Both handle subnormals and infinities; naive shifts do not": `fp16_to_fp32` is value-exact on every one of
the 65,536 fp16 patterns, subnormals and inf/NaN included. -/
theorem fp16ToFp32_exact : ∀ h, h < 65536 → valueOK h (fp16ToFp32 h) = true :=
  chunks16 _ (fun k hk => match k, hk with
    | 0, _ => exact_chunk0
    | 1, _ => exact_chunk1
    | 2, _ => exact_chunk2
    | 3, _ => exact_chunk3
    | 4, _ => exact_chunk4
    | 5, _ => exact_chunk5
    | 6, _ => exact_chunk6
    | 7, _ => exact_chunk7
    | 8, _ => exact_chunk8
    | 9, _ => exact_chunk9
    | 10, _ => exact_chunk10
    | 11, _ => exact_chunk11
    | 12, _ => exact_chunk12
    | 13, _ => exact_chunk13
    | 14, _ => exact_chunk14
    | 15, _ => exact_chunk15
    | _ + 16, h => absurd h (by omega))

/-- The naive shift `((exp - 15 + 127) << 23) | (man << 13)` applied to subnormals too. -/
def fp16Naive (h : Nat) : Nat :=
  (((h >>> 15) &&& 1) <<< 31) ||| ((((h >>> 10) &&& 0x1F) + 112) <<< 23) ||| ((h &&& 0x3FF) <<< 13)

/-- "naive shifts do not": the naive conversion of the smallest subnormal 0x0001 is not value-exact, and
neither is its conversion of +inf. -/
theorem naive_fails : valueOK 0x0001 (fp16Naive 0x0001) = false ∧ valueOK 0x7C00 (fp16Naive 0x7C00) = false := by
  decide

/-- `bf16_to_fp32`: `(uint32_t) h << 16`. -/
def bf16ToFp32 (h : Nat) : Nat := h <<< 16

/-- bf16 -> fp32 is exactly the top half: the low 16 bits are zero and the high 16 bits are `h`. -/
theorem bf16ToFp32_top_half (h : Nat) : bf16ToFp32 h % 65536 = 0 ∧ bf16ToFp32 h / 65536 = h := by
  unfold bf16ToFp32; rw [Nat.shiftLeft_eq]; omega

/-- `read_u16(p) = p[0] | (p[1] << 8)`. -/
def readU16 (b0 b1 : Nat) : Nat := b0 ||| (b1 <<< 8)

/-- `read_u16` is little-endian: for bytes, it is `b0 + 256*b1`. -/
theorem readU16_le (b0 b1 : Nat) (h0 : b0 < 256) : readU16 b0 b1 = b0 + 256 * b1 := by
  unfold readU16
  rw [Nat.shiftLeft_eq, Nat.or_comm, show 2^8 = 256 from rfl, Nat.mul_comm,
      ← Nat.two_pow_add_eq_or_of_lt (i := 8) h0]
  omega

-- § block geometry

/-- Element count of a block, by encoding name. -/
def blockElems : String → Nat
  | "Q2_0" => 64 | "Q8_0" => 32 | "Q4_0" => 32 | "Q5_0" => 32 | "IQ4_NL" => 32
  | "Q6_K" => 256 | "Q4_K" => 256 | "Q5_K" => 256 | "Q3_K" => 256 | "IQ4_XS" => 256 | _ => 0

/-- Byte size of a block, by encoding name. -/
def blockBytes : String → Nat
  | "Q2_0" => 18 | "Q8_0" => 34 | "Q4_0" => 18 | "Q5_0" => 22 | "IQ4_NL" => 18
  | "Q6_K" => 210 | "Q4_K" => 144 | "Q5_K" => 176 | "Q3_K" => 110 | "IQ4_XS" => 136 | _ => 0

/-- Every block size is the sum of the fields the comments list: Q2_0 `{fp16 d; qs[16]}`, Q8_0 `{d; qs[32]}`,
Q4_0 `{d; qs[16]}`, Q5_0 `{d; qh[4]; qs[16]}`, IQ4_NL `{d; qs[16]}`, Q6_K `ql[128] qh[64] scales[16] d`,
Q4_K `d dmin scales[12] qs[128]`, Q5_K `d dmin scales[12] qh[32] qs[128]`, Q3_K `hmask[32] qs[64] scales[12] d`,
IQ4_XS `d scales_h scales_l[4] qs[128]`. -/
theorem block_layouts :
    blockBytes "Q2_0" = 2 + 64 / 4 ∧ blockBytes "Q8_0" = 2 + 32 ∧ blockBytes "Q4_0" = 2 + 32 / 2 ∧
    blockBytes "Q5_0" = 2 + 4 + 32 / 2 ∧ blockBytes "IQ4_NL" = 2 + 32 / 2 ∧
    blockBytes "Q6_K" = 128 + 64 + 16 + 2 ∧ blockBytes "Q4_K" = 2 + 2 + 12 + 128 ∧
    blockBytes "Q5_K" = 2 + 2 + 12 + 32 + 128 ∧ blockBytes "Q3_K" = 32 + 64 + 12 + 2 ∧
    blockBytes "IQ4_XS" = 2 + 2 + 4 + 128 := by decide

/-- The field offsets used by the K-quant functions: Q6_K `qh = block+128, sc = block+192, d = block+208`;
Q4_K `scales = block+4, q = block+16`; Q5_K `qh = block+16, ql = block+48`; Q3_K `q = block+32, scales at 96,
d at 108`; IQ4_XS `scales_l = block+4, qs = block+8`. -/
theorem field_offsets :
    (128 = 128 ∧ 128 + 64 = 192 ∧ 192 + 16 = 208) ∧ (2 + 2 = 4 ∧ 4 + 12 = 16) ∧
    (4 + 12 = 16 ∧ 16 + 32 = 48) ∧ (32 = 32 ∧ 32 + 64 = 96 ∧ 96 + 12 = 108) ∧ (2 + 2 = 4 ∧ 4 + 4 = 8) := by
  decide

-- § Q2_0

/-- Code of element `j` of a Q2_0 block: `(qs[j/4] >> ((j%4)*2)) & 0x03`. -/
def q2Code (qs : Nat → Nat) (j : Nat) : Nat := (qs (j / 4) >>> ((j % 4) * 2)) &&& 0x03

/-- `(code - 1) * d`: the value of element `j` for block scale `d`. -/
def q2Value (d : Int) (qs : Nat → Nat) (j : Nat) : Int := ((q2Code qs j : Int) - 1) * d

/-- A 2-bit code is one of {0,1,2,3}. -/
theorem q2Code_lt (qs : Nat → Nat) (j : Nat) : q2Code qs j < 4 :=
  Nat.and_lt_two_pow _ (n := 2) (by decide)

/-- "code {0,1,2,3} -> symbol {-1,0,+1,+2}". -/
theorem q2_symbol (qs : Nat → Nat) (j : Nat) :
    (q2Code qs j : Int) - 1 = -1 ∨ (q2Code qs j : Int) - 1 = 0 ∨
    (q2Code qs j : Int) - 1 = 1 ∨ (q2Code qs j : Int) - 1 = 2 := by
  have := q2Code_lt qs j; omega

/-- The structural invariant `--check` asserts: "every output value is one of {-d, 0, +d, +2d} for that block's
own scale". -/
theorem q2_structural_invariant (d : Int) (qs : Nat → Nat) (j : Nat) :
    q2Value d qs j = -d ∨ q2Value d qs j = 0 ∨ q2Value d qs j = d ∨ q2Value d qs j = 2 * d := by
  unfold q2Value
  rcases q2_symbol qs j with h | h | h | h <;> rw [h] <;> simp [Int.neg_one_mul]

/-- "4 codes per byte": the 64 elements of a block read exactly the 16 bytes `qs[0..15]`. -/
theorem q2_byte_range (j : Nat) (hj : j < 64) : j / 4 < 16 ∧ (j % 4) * 2 ≤ 6 := by omega

/-- The code extraction is `byte / 4^(j%4) % 4`. -/
theorem q2Code_arith (qs : Nat → Nat) (j : Nat) : q2Code qs j = qs (j / 4) / 2 ^ ((j % 4) * 2) % 4 := by
  unfold q2Code
  rw [Nat.shiftRight_eq_div_pow, show (0x03 : Nat) = 2^2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]

/-- "LSB-first: byte j/4, bits (j%4)*2": packing codes c0..c3 into `c0 + 4c1 + 16c2 + 64c3` and extracting
gives element `4b+k` back as `c_k`. -/
theorem q2_lsb_first (c0 c1 c2 c3 : Nat) (h0 : c0 < 4) (h1 : c1 < 4) (h2 : c2 < 4) (h3 : c3 < 4) :
    let qs := fun _ => c0 + 4 * c1 + 16 * c2 + 64 * c3
    q2Code qs 0 = c0 ∧ q2Code qs 1 = c1 ∧ q2Code qs 2 = c2 ∧ q2Code qs 3 = c3 := by
  simp only [q2Code_arith]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp <;> omega

/-- "QK2_0 = 64 is PROVEN from the artifact's own offset brackets": if a tensor of `64k` elements occupies
`18k` bytes and the block size `qk` divides the element count with 18 bytes per block, then `qk = 64`. -/
theorem qk2_from_brackets (qk k : Nat) (hk : 0 < k) (hdvd : qk ∣ 64 * k)
    (hbytes : (64 * k) / qk * 18 = 18 * k) : qk = 64 := by
  have hq : (64 * k) / qk = k := by omega
  have := Nat.div_mul_cancel hdvd
  rw [hq] at this
  exact (Nat.eq_of_mul_eq_mul_right hk (by rw [Nat.mul_comm qk k]; omega)).symm

/-- "(the llama.cpp PR that introduced the type used 128; this artifact is 64)": a block size of 128 does not
reproduce the brackets. -/
theorem qk2_not_128 (k : Nat) (hk : 0 < k) : ¬ ((64 * k) / 128 * 18 = 18 * k ∧ 128 ∣ 64 * k) := by
  intro ⟨h, _⟩; omega

-- § Q8_0, Q4_0, Q5_0

/-- `(int8_t) b`: a byte reinterpreted as two's complement. -/
def s8 (b : Nat) : Int := if b < 128 then b else (b : Int) - 256

/-- Q8_0: "32 elements from a 34-byte block", each `qs[j] * d` with an int8 `qs[j]` in [-128, 127]. -/
theorem q8_0_range (b : Nat) (hb : b < 256) : -128 ≤ s8 b ∧ s8 b ≤ 127 := by
  unfold s8; split <;> omega

/-- Q4_0 code of a byte half: low nibble `b & 0x0F`, high nibble `b >> 4`, each minus 8. -/
def q4Sym (b : Nat) (hi : Bool) : Int := (((if hi then b >>> 4 else b &&& 0x0F) : Nat) : Int) - 8

/-- Q4_0 symbols lie in [-8, 7]. -/
theorem q4_0_range (b : Nat) (hb : b < 256) (hi : Bool) : -8 ≤ q4Sym b hi ∧ q4Sym b hi ≤ 7 := by
  unfold q4Sym
  cases hi
  · have : b &&& 0x0F < 2^4 := Nat.and_lt_two_pow _ (by decide)
    simp; omega
  · have e : b >>> 4 = b / 16 := by rw [Nat.shiftRight_eq_div_pow]
    simp [e]; omega

/-- "Low nibble is element j, high nibble is j+16": `(j, hi) ↦ j + 16*hi` is a bijection from 16 bytes × 2
halves onto the 32 elements. -/
theorem nibble_layout (e : Nat) (_he : e < 32) :
    e % 16 < 16 ∧ (e % 16) + 16 * (e / 16) = e ∧ ∀ j hi, j < 16 → hi < 2 → j + 16 * hi < 32 := by
  refine ⟨by omega, by omega, fun j hi hj hh => by omega⟩

/-- Q5_0 5-bit code: nibble plus `((h >> bitpos) & 1) << 4`. -/
def q5Code (nib h bitpos : Nat) : Nat := nib ||| (((h >>> bitpos) &&& 1) <<< 4)

/-- Q5_0: the 5-bit code is in [0, 31], so `x - 16` is in [-16, 15]. -/
theorem q5_0_range (nib h bitpos : Nat) (hn : nib < 16) :
    q5Code nib h bitpos < 32 ∧ -16 ≤ (q5Code nib h bitpos : Int) - 16 ∧ (q5Code nib h bitpos : Int) - 16 ≤ 15 := by
  have hb : (h >>> bitpos) &&& 1 < 2 := Nat.and_lt_two_pow _ (n := 1) (by decide)
  have : q5Code nib h bitpos < 2^5 := by
    unfold q5Code
    apply Nat.or_lt_two_pow (by omega)
    rw [Nat.shiftLeft_eq]; omega
  omega

/-- "the 32 bits of qh are the high bits of elements 0..31 in order": element `j` reads bit `j`, element
`j+16` reads bit `j+16`, and these 32 bit positions are distinct and below 32. -/
theorem q5_0_high_bits (j : Nat) (hj : j < 16) : j < 32 ∧ j + 16 < 32 ∧ j ≠ j + 16 := by omega

-- § IQ4_NL codebook

/-- `kvalues_iq4nl`, verbatim from ggml-common.h. -/
def kvaluesIq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The codebook has 16 entries, all int8. -/
theorem iq4nl_shape : kvaluesIq4nl.length = 16 ∧ kvaluesIq4nl.all (fun v => -128 ≤ v && v ≤ 127) = true := by
  decide

/-- The codebook is strictly increasing. -/
theorem iq4nl_increasing : ∀ i, i < 15 → kvaluesIq4nl[i]! < kvaluesIq4nl[i+1]! := by decide

/-- "Non-linear 4-bit codebook, NOT a linear grid": consecutive differences are not constant. -/
theorem iq4nl_nonlinear : kvaluesIq4nl[1]! - kvaluesIq4nl[0]! ≠ kvaluesIq4nl[8]! - kvaluesIq4nl[7]! := by decide

/-- "so the table must be exact": no affine grid `a + b*i` reproduces the table. -/
theorem iq4nl_not_affine (a b : Int) : ¬ (∀ i : Nat, i < 16 → kvaluesIq4nl[i]! = a + b * (i : Int)) := by
  intro h
  have h0 := h 0 (by decide); have h1 := h 1 (by decide); have h2 := h 2 (by decide)
  simp [kvaluesIq4nl] at h0 h1 h2
  omega

-- § Q6_K address trace

/-- Q6_K recipe of one output: ql byte, ql shift, qh byte (from qh base), qh shift, scale index. -/
structure R6 where
  ql : Nat
  qlShift : Nat
  qh : Nat
  qhShift : Nat
  sc : Nat
deriving DecidableEq, Repr

/-- The loop nest of `dequantize_q6_K`: two 128-halves, ql += 64, qh += 32, sc += 8, `is = l/16`. -/
def q6kTrace : List (Nat × R6) := Id.run do
  let mut out : List (Nat × R6) := []
  let mut y := 0
  let mut ql := 0
  let mut qh := 0
  let mut sc := 0
  for _n in List.range 2 do
    for l in List.range 32 do
      let is := l / 16
      out := out ++ [(y + l, ⟨ql + l, 0, qh + l, 0, sc + is⟩), (y + l + 32, ⟨ql + l + 32, 0, qh + l, 2, sc + is + 2⟩),
                     (y + l + 64, ⟨ql + l, 4, qh + l, 4, sc + is + 4⟩), (y + l + 96, ⟨ql + l + 32, 4, qh + l, 6, sc + is + 6⟩)]
    y := y + 128
    ql := ql + 64
    qh := qh + 32
    sc := sc + 8
  return out

/-- Closed form of the Q6_K recipe for output `e`. -/
def q6kClosed (e : Nat) : R6 :=
  ⟨64 * (e / 128) + e % 32 + 32 * (e % 128 / 32 % 2), 4 * (e % 128 / 64), 32 * (e / 128) + e % 32,
   2 * (e % 128 / 32), e / 16⟩

/-- Every one of the 256 outputs is written exactly once. -/
theorem q6k_each_once : ∀ e, e < 256 → (q6kTrace.map Prod.fst).count e = 1 := by decide +kernel

/-- The loop's recipe equals the closed form; in particular the scale of output `e` is `e/16`. -/
theorem q6k_trace_closed : ∀ p ∈ q6kTrace, p.2 = q6kClosed p.1 := by decide +kernel

/-- "the four output positions within a 32-group use different scales": positions l, l+32, l+64, l+96 of one
half get four distinct scale indices. -/
theorem q6k_four_scales (n l : Nat) (_hl : l < 32) :
    let s := fun k => (q6kClosed (128 * n + l + 32 * k)).sc
    s 0 ≠ s 1 ∧ s 0 ≠ s 2 ∧ s 0 ≠ s 3 ∧ s 1 ≠ s 2 ∧ s 1 ≠ s 3 ∧ s 2 ≠ s 3 := by
  simp only [q6kClosed]; omega

/-- Q6_K code: `(nibble | (2 bits << 4)) - 32` is in [-32, 31]. -/
theorem q6k_code_range (nib hi2 : Nat) (hn : nib < 16) (hh : hi2 < 4) :
    -32 ≤ ((nib ||| (hi2 <<< 4) : Nat) : Int) - 32 ∧ ((nib ||| (hi2 <<< 4) : Nat) : Int) - 32 ≤ 31 := by
  have : nib ||| (hi2 <<< 4) < 2^6 :=
    Nat.or_lt_two_pow (by omega) (by rw [Nat.shiftLeft_eq]; omega)
  omega

-- § Q4_K / Q5_K

/-- `get_scale_min_k4(j, q)`: the 6-bit (scale, min) pair of sub-block `j`. -/
def getScaleMinK4 (j : Nat) (q : Nat → Nat) : Nat × Nat :=
  if j < 4 then (q j &&& 63, q (j + 4) &&& 63)
  else ((q (j + 4) &&& 0x0F) ||| ((q (j - 4) >>> 6) <<< 4), (q (j + 4) >>> 4) ||| ((q (j - 0) >>> 6) <<< 4))

/-- Both outputs of `get_scale_min_k4` are 6-bit for byte inputs. -/
theorem getScaleMinK4_6bit (j : Nat) (q : Nat → Nat) (hq : ∀ i, q i < 256) :
    (getScaleMinK4 j q).1 < 64 ∧ (getScaleMinK4 j q).2 < 64 := by
  have top : ∀ b, b < 256 → (b >>> 6) <<< 4 < 64 := fun b hb => by
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]; omega
  unfold getScaleMinK4
  split
  · exact ⟨Nat.and_lt_two_pow _ (n := 6) (by decide), Nat.and_lt_two_pow _ (n := 6) (by decide)⟩
  · refine ⟨Nat.or_lt_two_pow (n := 6) ?_ (top _ (hq _)), Nat.or_lt_two_pow (n := 6) ?_ (top _ (hq _))⟩
    · exact Nat.lt_of_lt_of_le (Nat.and_lt_two_pow _ (n := 4) (by decide)) (by decide)
    · have := hq (j + 4); rw [Nat.shiftRight_eq_div_pow]; show _ < 64; omega

/-- "the low 4 bits of the second half come from q[j+4], and the high 2 bits from the low halves' top bits
(q[j-4] and q[j])": for j ≥ 4 the scale reads q[j+4] and q[j-4], the min reads q[j+4] and q[j]. -/
theorem getScaleMinK4_sources (j : Nat) (hj : 4 ≤ j) (q : Nat → Nat) :
    getScaleMinK4 j q = ((q (j + 4) &&& 0x0F) ||| ((q (j - 4) >>> 6) <<< 4),
                         (q (j + 4) >>> 4) ||| ((q j >>> 6) <<< 4)) := by
  simp [getScaleMinK4, Nat.not_lt.mpr hj]

/-- Q4_K / Q5_K recipe of one output: byte in the 128-byte plane, high nibble?, scale index, qh byte, qh mask. -/
structure R4 where
  q : Nat
  hi : Bool
  sub : Nat
  qh : Nat
  mask : Nat
deriving DecidableEq, Repr

/-- `dequantize_q4_K`/`dequantize_q5_K` loop nest: q += 32 and is += 2 per 64-group, `u1`/`u2` shifted left by
2 (as uint8) per 64-group, qh indexed by `l` without advancing. -/
def q45kTrace : List (Nat × R4) := Id.run do
  let mut out : List (Nat × R4) := []
  let mut y := 0
  let mut q := 0
  let mut is := 0
  let mut u1 := 1
  let mut u2 := 2
  for _j in List.range 4 do
    for l in List.range 32 do
      out := out ++ [(y, ⟨q + l, false, is, l, u1⟩)]
      y := y + 1
    for l in List.range 32 do
      out := out ++ [(y, ⟨q + l, true, is + 1, l, u2⟩)]
      y := y + 1
    q := q + 32
    is := is + 2
    u1 := (u1 <<< 2) % 256
    u2 := (u2 <<< 2) % 256
  return out

/-- Closed form: byte `32*(e/64) + e%32`, nibble `(e/32)%2`, sub-block `e/32`, qh byte `e%32`, mask `2^(e/32)`. -/
def q45kClosed (e : Nat) : R4 :=
  ⟨32 * (e / 64) + e % 32, e / 32 % 2 == 1, e / 32, e % 32, 2 ^ (e / 32)⟩

/-- Every one of the 256 Q4_K/Q5_K outputs is written exactly once. -/
theorem q45k_each_once : ∀ e, e < 256 → (q45kTrace.map Prod.fst).count e = 1 := by decide +kernel

/-- The loop's recipe equals the closed form: "The 5th bits are selected by a mask that SHIFTS LEFT BY 2 each
64-element group (u1 = 1,4,16,64; u2 = 2,8,32,128)", i.e. sub-block `s` uses bit `s` of `qh[l]`. -/
theorem q45k_trace_closed : ∀ p ∈ q45kTrace, p.2 = q45kClosed p.1 := by decide +kernel

/-- "a recalled version would very likely have used a fixed mask or a shift by 1": both alternatives pick a
different bit than the source for some sub-block. -/
theorem q5k_mask_not_fixed_or_shift1 :
    (q45kClosed 64).mask ≠ 1 ∧ (q45kClosed 64).mask ≠ 2 ∧ (q45kClosed 64).mask = 4 := by decide

-- § Q3_K

/-- Q3_K recipe: q byte, hmask byte, shift, mask, scale index. -/
structure R3 where
  qByte : Nat
  hmByte : Nat
  shift : Nat
  mask : Nat
  scale : Nat
deriving DecidableEq, Repr

/-- `dequantize_q3_K` loop nest, with `m` declared BEFORE the n loop (hoisted) and `is++` per 16 outputs. -/
def q3kTrace : List (Nat × R3) := Id.run do
  let mut out : List (Nat × R3) := []
  let mut y := 0
  let mut is := 0
  let mut m := 1
  let mut q := 0
  for _n in List.range 2 do
    let mut shift := 0
    for _j in List.range 4 do
      for l in List.range 16 do
        out := out ++ [(y, ⟨q + l, l, shift, m, is⟩)]
        y := y + 1
      is := is + 1
      for l in List.range 16 do
        out := out ++ [(y, ⟨q + l + 16, l + 16, shift, m, is⟩)]
        y := y + 1
      is := is + 1
      shift := shift + 2
      m := (m <<< 1) % 256
    q := q + 32
  return out

/-- Closed form of the Q3_K recipe: mask `2^(4n + j)` never resets, scale `e/16`. -/
def q3kClosed (e : Nat) : R3 :=
  ⟨32 * (e / 128) + e % 32, e % 32, 2 * (e % 128 / 32), 2 ^ (4 * (e / 128) + e % 128 / 32), e / 16⟩

/-- Every one of the 256 Q3_K outputs is written exactly once. -/
theorem q3k_each_once : ∀ e, e < 256 → (q3kTrace.map Prod.fst).count e = 1 := by decide +kernel

/-- The Q3_K loop equals the closed form. -/
theorem q3k_trace_closed : ∀ p ∈ q3kTrace, p.2 = q3kClosed p.1 := by decide +kernel

/-- "hoisted: ggml declares this BEFORE the n loop, so it does not reset between halves": a mask reset per half
would select bit 0 for element 128 where the source selects bit 4. -/
theorem q3k_mask_not_reset : (q3kClosed 128).mask = 16 ∧ (q3kClosed 128).mask ≠ 2 ^ (128 % 128 / 32) := by decide

/-- "the low 2 bits are offset by -4 when the high bit is CLEAR, i.e. the correction is NEGATIVE": the 3-bit
value `low2 - (hbit ? 0 : 4)` lies in [-4, 3] and is negative exactly when the high bit is clear. -/
theorem q3k_value_range (low2 : Nat) (hbit : Bool) (hl : low2 < 4) :
    (-4 : Int) ≤ (low2 : Int) - (if hbit then 0 else 4) ∧ (low2 : Int) - (if hbit then 0 else 4) ≤ 3 ∧
    ((low2 : Int) - (if hbit then 0 else 4) < 0 ↔ hbit = false) := by
  cases hbit <;> simp <;> omega

/-- Per-lane reading of the Q3_K scale repack: scale `i` (0..15) from the 12 bytes `b`. aux[0] lanes are
`(b[k]&15) | ((b[8+k]>>0)&3)<<4`, aux[1] `(b[4+k]&15) | ((b[8+k]>>2)&3)<<4`, aux[2] `(b[k]>>4) | ((b[8+k]>>4)&3)<<4`,
aux[3] `(b[4+k]>>4) | ((b[8+k]>>6)&3)<<4`. -/
def q3kScale (b : Nat → Nat) (i : Nat) : Nat :=
  let k := i % 4
  let w := i / 4
  let lo := if w = 0 then b k &&& 15 else if w = 1 then b (4 + k) &&& 15
            else if w = 2 then b k >>> 4 else b (4 + k) >>> 4
  lo ||| (((b (8 + k) >>> (2 * w)) &&& 3) <<< 4)

/-- The word-level repack of the source, on little-endian 32-bit words. -/
def q3kAux (b : Nat → Nat) : Nat → Nat := fun w =>
  let word := fun i => b (4*i) + 256 * b (4*i+1) + 65536 * b (4*i+2) + 16777216 * b (4*i+3)
  let a0 := word 0
  let a1 := word 1
  let tmp := word 2
  let k1 := 0x03030303
  let k2 := 0x0f0f0f0f
  if w = 0 then (a0 &&& k2) ||| (((tmp >>> 0) &&& k1) <<< 4)
  else if w = 1 then (a1 &&& k2) ||| (((tmp >>> 2) &&& k1) <<< 4)
  else if w = 2 then ((a0 >>> 4) &&& k2) ||| (((tmp >>> 4) &&& k1) <<< 4)
  else ((a1 >>> 4) &&& k2) ||| (((tmp >>> 6) &&& k1) <<< 4)

/-- Test block bytes for the repack (all bits set, and a mixed pattern). -/
def q3kTestA : Nat → Nat := fun _ => 255
/-- Mixed-pattern scale bytes. -/
def q3kTestB : Nat → Nat := fun i => (i * 37 + 11) % 256

/-- "16 six-bit scales do not fit in 12 bytes linearly": the word-level repack equals the per-lane reading on
the test blocks (lane i of word w is scale 4w+i). -/
theorem q3k_repack_lanes :
    (List.range 16).all (fun i => (q3kAux q3kTestA (i / 4) / 256 ^ (i % 4)) % 256 == q3kScale q3kTestA i) = true ∧
    (List.range 16).all (fun i => (q3kAux q3kTestB (i / 4) / 256 ^ (i % 4)) % 256 == q3kScale q3kTestB i) = true := by
  decide

/-- "its scales are SIGNED 6-bit with a `- 32` bias": every repacked scale is below 64, so `scale - 32` is in
[-32, 31]. -/
theorem q3k_scale_range (b : Nat → Nat) (hb : ∀ i, b i < 256) (i : Nat) :
    q3kScale b i < 64 ∧ -32 ≤ (q3kScale b i : Int) - 32 ∧ (q3kScale b i : Int) - 32 ≤ 31 := by
  have h : q3kScale b i < 2^6 := by
    unfold q3kScale
    apply Nat.or_lt_two_pow
    · have h1 := hb (i % 4); have h2 := hb (4 + i % 4)
      split
      · exact Nat.lt_of_lt_of_le (Nat.and_lt_two_pow _ (n := 4) (by decide)) (by decide)
      · split
        · exact Nat.lt_of_lt_of_le (Nat.and_lt_two_pow _ (n := 4) (by decide)) (by decide)
        · split
          · rw [Nat.shiftRight_eq_div_pow]; show _ < 64; omega
          · rw [Nat.shiftRight_eq_div_pow]; show _ < 64; omega
    · have : (b (8 + i % 4) >>> (2 * (i / 4))) &&& 3 < 2^2 := Nat.and_lt_two_pow _ (by decide)
      rw [Nat.shiftLeft_eq]; show _ < 64; omega
  omega

-- § IQ4_XS

/-- IQ4_XS 6-bit group scale: `((scales_l[ib/2] >> 4*(ib%2)) & 0x0F) | (((scales_h >> 2*ib) & 3) << 4)`. -/
def iq4xsLs (scalesL : Nat → Nat) (scalesH ib : Nat) : Nat :=
  ((scalesL (ib / 2) >>> (4 * (ib % 2))) &&& 0x0F) ||| (((scalesH >>> (2 * ib)) &&& 3) <<< 4)

/-- "each group's scale is 6 bits ... Then `- 32`": `ls - 32` is in [-32, 31]. -/
theorem iq4xs_scale_range (scalesL : Nat → Nat) (scalesH ib : Nat) :
    iq4xsLs scalesL scalesH ib < 64 ∧ -32 ≤ (iq4xsLs scalesL scalesH ib : Int) - 32 ∧
    (iq4xsLs scalesL scalesH ib : Int) - 32 ≤ 31 := by
  have : iq4xsLs scalesL scalesH ib < 2^6 := by
    unfold iq4xsLs
    apply Nat.or_lt_two_pow
    · exact Nat.lt_of_lt_of_le (Nat.and_lt_two_pow _ (n := 4) (by decide)) (by decide)
    · have : (scalesH >>> (2 * ib)) &&& 3 < 2^2 := Nat.and_lt_two_pow _ (by decide)
      rw [Nat.shiftLeft_eq]; show _ < 64; omega
  omega

/-- "the high bits come from a 16-bit field indexed by group": the 8 groups read disjoint 2-bit fields at
shifts 0,2,...,14 of `scales_h`, all inside its 16 bits, and the low nibbles of `scales_l[0..3]`. -/
theorem iq4xs_field_positions (ib : Nat) (h : ib < 8) : 2 * ib + 2 ≤ 16 ∧ ib / 2 < 4 ∧ 4 * (ib % 2) ≤ 4 := by
  omega

/-- IQ4_XS recipe: qs byte, high nibble?, group. -/
structure RX where
  qs : Nat
  hi : Bool
  ib : Nat
deriving DecidableEq, Repr

/-- `dequantize_iq4_xs` loop nest: 8 groups, y += 32 and qs += 16 per group. -/
def iq4xsTrace : List (Nat × RX) := Id.run do
  let mut out : List (Nat × RX) := []
  let mut y := 0
  let mut qs := 0
  for ib in List.range 8 do
    for j in List.range 16 do
      out := out ++ [(y + j, ⟨qs + j, false, ib⟩), (y + j + 16, ⟨qs + j, true, ib⟩)]
    y := y + 32
    qs := qs + 16
  return out

/-- Closed form of the IQ4_XS recipe. -/
def iq4xsClosed (e : Nat) : RX := ⟨16 * (e / 32) + e % 16, e % 32 / 16 == 1, e / 32⟩

/-- Every one of the 256 IQ4_XS outputs is written exactly once. -/
theorem iq4xs_each_once : ∀ e, e < 256 → (iq4xsTrace.map Prod.fst).count e = 1 := by decide +kernel

/-- The IQ4_XS loop equals the closed form ("Reuses the IQ4_NL codebook" with the IQ4_NL nibble layout). -/
theorem iq4xs_trace_closed : ∀ p ∈ iq4xsTrace, p.2 = iq4xsClosed p.1 := by decide +kernel

-- § element types

/-- `dequantize_f16` / `dequantize_bf16` read element `i` at byte offset `2*i`; `dequantize_f32` copies `4*n`
bytes. Distinct elements read disjoint byte pairs. -/
theorem element_strides (i j : Nat) (h : i ≠ j) : 2 * i + 1 < 2 * j ∨ 2 * j + 1 < 2 * i := by omega

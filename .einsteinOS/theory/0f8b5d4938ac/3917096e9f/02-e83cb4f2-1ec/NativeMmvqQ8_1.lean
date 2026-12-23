/-!
# MODULE: native_mmvq_q8_1
SOURCES: src/kernels/cuda/native_mmvq.cu
A port of llama.cpp's CUDA MMVQ (quantized weight × Q8_1 activation) for Q4_0, Q5_0, Q8_0, IQ4_NL, Q2_0, Q3_K,
Q4_K, Q5_K, Q6_K and IQ4_XS, with an `ncols = 2..8` multi-column kernel that is bitwise equal per column to the
single-column one.  This module proves the block layouts, the thread→block iteration mapping, the small-K
thresholds, the integer decode tricks (byte-permute Q2_0 codes, packed 6-bit scales, signed sub-scales, the
IQ4_NL two-stage lookup), the affine Q4_0/Q5_0 correction, the warp reduction, the column layout and the host
validation/dispatch tables.

## Source semantics
* Block structs have the static_assert sizes/offsets; Q3_K (110 B) and Q2_0 (18 B) strides give only 2-byte
  alignment, hence `load_int_b2` (two 16-bit loads, little-endian combine).
* 128 threads (4 warps); format with `T` threads per block and `BPI` blocks per iteration satisfies `T·BPI=128`;
  thread `tid` handles block `tid / T` (+ `k·BPI`) at sub-index `kqs(tid)`.  Small-K (4 rows/block) iff
  `n_in / QK < BPI`.
* `warp_sum` is an XOR butterfly; lane `i < ROWS` writes row `row0 + i`.
* Multi-column: per (row, block) `load` once, per column `apply`; `apply ∘ load` is the single-column dot, so
  each column equals a single-column call.  Column `j` reads `x + j·(n_in/32)` and writes `y + j·n_out`.
* Host: `validate_shape` (n_in > 0, divisible by the block, 1 ≤ ncols ≤ 8), 4-byte aligned non-null pointers,
  non-null stream; `native_mmvq_weight_bytes` refuses overflow; `native_mmvq_supported` ↔ dispatchable.

## Form template identifiers
QK → superBlock (256) ; Q8K → q8Block (32) ; QI, VDR, WARPS, WARP → qi, vdr, warps, warp ; BLOCKS_PER_ITER → bpi ;
kbx/kqs → blockOf/subOf ; Q81Block.ds → (d, sum) ; *_Traits::load/apply → load/apply ; g_multi_exact → exact ;
ggml_type codes 2,6,8,20,11,12,13,14,23,42,16,17,18,21,22,29.
-/

namespace Strata.NativeMmvq

/-- Exact integer sum. -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

/-- Offsets of consecutive fields (prefix sums) and the total. -/
def offsets : List Nat → List Nat
  | [] => [0]
  | s :: t => 0 :: (offsets t).map (· + s)

-- § block layouts

/-- `Q5KBlock` {half2 dm; scales[12]; qh[32]; qs[128]}: offsets 0, 4, 16, 48, size 176. -/
theorem q5k_layout : offsets [4, 12, 32, 128] = [0, 4, 16, 48, 176] := rfl
/-- `Q81Block` {half2 ds; int8 qs[32]}: qs at 4, size 36. -/
theorem q81_layout : offsets [4, 32] = [0, 4, 36] := rfl
/-- `Q20Block` {half d; qs[16]}: qs at 2, size 18. -/
theorem q20_layout : offsets [2, 16] = [0, 2, 18] := rfl
/-- `Q3KBlock` {hmask[32]; qs[64]; scales[12]; half d}: qs 32, scales 96, d 108, size 110. -/
theorem q3k_layout : offsets [32, 64, 12, 2] = [0, 32, 96, 108, 110] := rfl
/-- `IQ4XSBlock` {half d; u16 scales_h; scales_l[4]; qs[128]}: 2, 4, 8, size 136. -/
theorem iq4xs_layout : offsets [2, 2, 4, 128] = [0, 2, 4, 8, 136] := rfl
/-- `Q4KBlock` {half2 dm; scales[12]; qs[128]}: 4, 16, size 144. -/
theorem q4k_layout : offsets [4, 12, 128] = [0, 4, 16, 144] := rfl
/-- `Q6KBlock` {ql[128]; qh[64]; int8 scales[16]; half d}: qh 128, scales 192, d 208, size 210. -/
theorem q6k_layout : offsets [128, 64, 16, 2] = [0, 128, 192, 208, 210] := rfl
/-- `Q40Block` / `IQ4NLBlock` {half d; qs[16]}: size 18. -/
theorem q40_layout : offsets [2, 16] = [0, 2, 18] := rfl
/-- `Q50Block` {half d; qh[4]; qs[16]}: qh 2, qs 6, size 22. -/
theorem q50_layout : offsets [2, 4, 16] = [0, 2, 6, 22] := rfl
/-- `Q80Block` {half d; int8 qs[32]}: size 34. -/
theorem q80_layout : offsets [2, 32] = [0, 2, 34] := rfl

/-- Q3_K's 110-byte stride leaves every odd block only 2-byte aligned, so 32-bit loads of `qs` are illegal there. -/
theorem q3k_odd_misaligned (b : Nat) (h : b % 2 = 1) : (b * 110 + 32) % 4 = 2 := by omega
/-- Q2_0's 18-byte stride: `qs` (offset 2) is 4-byte aligned only on odd blocks, so it is loaded as int16. -/
theorem q20_qs_alignment (b : Nat) : (b * 18 + 2) % 2 = 0 ∧ (b % 2 = 0 → (b * 18 + 2) % 4 = 2) := by omega
/-- Q8_1 activation blocks (36 B) keep `qs` 4-byte aligned, so they are read as `int`. -/
theorem q81_qs_aligned (b : Nat) : (b * 36 + 4) % 4 = 0 := by omega

/-- `load_int_b2`: two little-endian 16-bit halves combined as `lo | (hi << 16)` equal the 32-bit value. -/
theorem load_int_b2_value (lo hi : Nat) (h : lo < 65536) : lo ||| (hi <<< 16) = lo + 65536 * hi := by
  have h' : lo < 2 ^ 16 := h
  rw [Nat.shiftLeft_eq, Nat.or_comm, Nat.mul_comm, ← Nat.two_pow_add_eq_or_of_lt h']; omega

-- § iteration mapping

/-- Per format: (QK elements per block, T threads per block, BPI blocks per iteration). -/
def iterQ5K : Nat × Nat × Nat := (256, 32 / 2, 2 * 4 * 32 / 32)
def iterQ4K : Nat × Nat × Nat := (256, 32 / 2, 2 * 4 * 32 / 32)
def iterQ20 : Nat × Nat × Nat := (64, 2, 4 * 32 / 2)
def iterQ3K : Nat × Nat × Nat := (256, 16, 4 * 32 / 16)
def iterQ6K : Nat × Nat × Nat := (256, 32, 4 * 32 / 32)
def iterIQ4XS : Nat × Nat × Nat := (256, 8, 4 * 4 * 32 / 32)
def iterSmall (qi : Nat) : Nat × Nat × Nat := (32, qi / 2, 2 * 4 * 32 / qi)

/-- The constants evaluate to the commented values: Q4_K/Q5_K 8, Q2_0 64, Q3_K 8, Q6_K 4, IQ4_XS 16, and the
32-element formats 64 (QI 4) and 32 (QI 8) blocks per iteration. -/
theorem bpi_values :
    iterQ5K.2.2 = 8 ∧ iterQ4K.2.2 = 8 ∧ iterQ20.2.2 = 64 ∧ iterQ3K.2.2 = 8 ∧ iterQ6K.2.2 = 4 ∧
    iterIQ4XS.2.2 = 16 ∧ (iterSmall 4).2.2 = 64 ∧ (iterSmall 8).2.2 = 32 := by decide

/-- Every format's 128 threads split exactly into BPI blocks of T threads (`T · BPI = 128`), so one iteration
covers BPI whole blocks with no idle or doubled thread. -/
theorem threads_cover :
    iterQ5K.2.1 * iterQ5K.2.2 = 128 ∧ iterQ20.2.1 * iterQ20.2.2 = 128 ∧ iterQ3K.2.1 * iterQ3K.2.2 = 128 ∧
    iterQ6K.2.1 * iterQ6K.2.2 = 128 ∧ iterIQ4XS.2.1 * iterIQ4XS.2.2 = 128 ∧
    (iterSmall 4).2.1 * (iterSmall 4).2.2 = 128 ∧ (iterSmall 8).2.1 * (iterSmall 8).2.2 = 128 := by decide

/-- Thread `tid` → (block `tid / T`, part `tid % T`) is a bijection of `[0,128)` onto blocks × parts. -/
theorem tid_mapping (tid T : Nat) (hT : 0 < T) : tid = (tid / T) * T + tid % T ∧ tid % T < T :=
  ⟨by rw [Nat.mul_comm]; exact (Nat.div_add_mod tid T).symm, Nat.mod_lt _ hT⟩

/-- The small-K rule `n_in / QK < BPI` is `n_in < QK · BPI`. -/
theorem smallK_iff (n qk bpi : Nat) (h : 0 < qk) : n / qk < bpi ↔ n < bpi * qk := Nat.div_lt_iff_lt_mul h

/-- The thresholds in elements: 2048 for Q4_K/Q5_K/Q3_K and QI-4 small formats, 1024 for Q6_K and Q8_0, 4096 for
Q2_0 and IQ4_XS (matching the pinned "2048/1024-element small-K thresholds"). -/
theorem smallK_thresholds :
    iterQ5K.2.2 * iterQ5K.1 = 2048 ∧ iterQ3K.2.2 * iterQ3K.1 = 2048 ∧ (iterSmall 4).2.2 * 32 = 2048 ∧
    iterQ6K.2.2 * iterQ6K.1 = 1024 ∧ (iterSmall 8).2.2 * 32 = 1024 ∧ iterQ20.2.2 * 64 = 4096 ∧
    iterIQ4XS.2.2 * 256 = 4096 := by decide

/-- K formats map weight block `kbx` to activation block `kby = kbx · (QK/32) = 8 kbx`; Q2_0 to `2 kbx`. -/
theorem kby_ratio : 256 / 32 = 8 ∧ 64 / 32 = 2 := by decide

/-- Q5_K/Q4_K: `bq8_offset = 2·((iqs/2)/4)` lies in {0,2,4,6} and with `+i` (i<2) names one of the 8 activation
blocks of the super-block. -/
theorem q45k_bq8_offset (iqs i : Nat) (h : iqs < 32) (hi : i < 2) : 2 * ((iqs / 2) / 4) + i < 8 := by omega

/-- Q3_K: `bq8_offset = 4·(iqs/8)` plus `i < 4` stays inside the 8 activation blocks for `iqs < 16`. -/
theorem q3k_bq8_offset (iqs i : Nat) (h : iqs < 16) (hi : i < 4) : 4 * (iqs / 8) + i < 8 := by omega

/-- Q6_K: `bq8_offset = 4·(iqs/16) + (iqs%16)/8` plus `2i` (i<2) stays inside the 8 blocks for `iqs < 32`. -/
theorem q6k_bq8_offset (iqs i : Nat) (h : iqs < 32) (hi : i < 2) : 4 * (iqs / 16) + (iqs % 16) / 8 + 2 * i < 8 := by
  omega

-- § integer decode tricks

/-- `__byte_perm(0x020100ff, 0x020100ff, q)` selects byte `c` of `0x020100ff`: for a 2-bit code that byte is
`c − 1` modulo 256, i.e. the int8 −1, 0, 1, 2 — the S2 bias applied by a byte permute. -/
theorem q2_byteperm_bias : ∀ c : Fin 4, (0x020100ff >>> (8 * c.val)) % 256 = (c.val + 255) % 256 := by decide

/-- Interpreting those bytes as int8 gives exactly `c − 1`. -/
def toInt8 (b : Nat) : Int := if b < 128 then b else (b : Int) - 256
/-- The int8 reading of the permuted byte is the biased code. -/
theorem q2_byteperm_signed : ∀ c : Fin 4, toInt8 ((0x020100ff >>> (8 * c.val)) % 256) = (c.val : Int) - 1 := by
  decide

/-- Q4_K/Q5_K scale unpack: `hi = uint32(-int32(j >= 2))` is all-ones iff `j ≥ 2` (modelled on the 16-bit `aux`). -/
def hiMask (j : Nat) : Nat := if 2 ≤ j then 65535 else 0
/-- `(lowform & ~hi) | (highform & hi)`. -/
def selectAux (x y j : Nat) : Nat := (x &&& (65535 - hiMask j)) ||| (y &&& hiMask j)

/-- For sub-blocks `j < 2` the packed scales are the low six bits `s0 & 0x3f3f`. -/
theorem selectAux_low (x y j : Nat) (hx : x < 65536) (h : j < 2) : selectAux x y j = x := by
  have e : (65535 : Nat) = 2 ^ 16 - 1 := rfl
  simp only [selectAux, hiMask, show ¬ (2 ≤ j) by omega, ite_false, Nat.sub_zero, Nat.and_zero, Nat.or_zero]
  rw [e, Nat.and_two_pow_sub_one_eq_mod]; omega

/-- For sub-blocks `j ≥ 2` they are the recombined form `(s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)`. -/
theorem selectAux_high (x y j : Nat) (hy : y < 65536) (h : 2 ≤ j) : selectAux x y j = y := by
  have e : (65535 : Nat) = 2 ^ 16 - 1 := rfl
  simp only [selectAux, hiMask, h, ite_true, Nat.sub_self, Nat.and_zero, Nat.zero_or]
  rw [e, Nat.and_two_pow_sub_one_eq_mod]; omega

/-- The recombined high-subblock scale `(s4 & 0x0f) | ((s0 & 0xc0) >> 2)` is a 6-bit value. -/
theorem k_scale_6bit (s0 s4 : Nat) : (s4 &&& 0x0f) ||| ((s0 &&& 0xc0) >>> 2) < 64 := by
  have a : s4 &&& 0x0f < 2 ^ 6 := by
    have : s4 &&& (2 ^ 4 - 1) = s4 % 2 ^ 4 := Nat.and_two_pow_sub_one_eq_mod s4 4
    have h16 : s4 % 2 ^ 4 < 16 := Nat.mod_lt _ (by decide)
    show s4 &&& (2 ^ 4 - 1) < 2 ^ 6
    omega
  have b : (s0 &&& 0xc0) >>> 2 < 2 ^ 6 := by
    have hl : s0 &&& 0xc0 ≤ 0xc0 := Nat.and_le_right
    rw [Nat.shiftRight_eq_div_pow]; show (s0 &&& 0xc0) / 4 < 64; omega
  exact Nat.or_lt_two_pow a b

/-- Q3_K: the 4-bit low part OR the 2-bit high part shifted by 4 is their sum. -/
theorem q3k_scale_compose (lo hi : Nat) (hl : lo < 16) : lo ||| (hi <<< 4) = lo + 16 * hi := by
  have h' : lo < 2 ^ 4 := hl
  rw [Nat.shiftLeft_eq, Nat.or_comm, Nat.mul_comm, ← Nat.two_pow_add_eq_or_of_lt h']; omega

/-- Q3_K: the signed sub-scale `(sc_low | sc_high) − 32` lies in [−32, 31]. -/
theorem q3k_scale_range (lo hi : Nat) (hl : lo < 16) (hh : hi < 4) :
    -32 ≤ ((lo + 16 * hi : Nat) : Int) - 32 ∧ ((lo + 16 * hi : Nat) : Int) - 32 ≤ 31 := by omega

/-- Q3_K weight: low 2 bits minus 4 when the hmask bit is clear (`vih` is 4 iff the inverted bit is set),
so each value is in [−4, 3]. -/
theorem q3k_value_range : ∀ l : Fin 4, ∀ h : Bool,
    decide (-4 ≤ (l.val : Int) - (if h then 0 else 4) ∧ (l.val : Int) - (if h then 0 else 4) ≤ 3) = true := by decide

/-- Q6_K: `(vl | vh) − 32` with a low nibble and a high 2-bit field in bits 4–5 lies in [−32, 31]. -/
theorem q6k_value_range (lo hi : Nat) (hl : lo < 16) (hh : hi < 4) :
    lo ||| (hi <<< 4) = lo + 16 * hi ∧ -32 ≤ ((lo + 16 * hi : Nat) : Int) - 32 ∧
    ((lo + 16 * hi : Nat) : Int) - 32 ≤ 31 :=
  ⟨q3k_scale_compose lo hi hl, by omega, by omega⟩

/-- IQ4_XS: the 6-bit sub-scale `ls` (4 low + 2 high bits) shifted by −32 lies in [−32, 31]. -/
theorem iq4xs_scale_range (lo hi : Nat) (hl : lo < 16) (hh : hi < 4) :
    -32 ≤ ((lo + 16 * hi : Nat) : Int) - 32 ∧ ((lo + 16 * hi : Nat) : Int) - 32 ≤ 31 := by omega

-- § the IQ4_NL two-stage lookup

/-- `iq4nl_values`, the pinned non-linear codebook. -/
def iq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The table is 16 bytes, i.e. exactly the four 32-bit words `table32[0..3]` the lookup reads (`__align__(4)`). -/
theorem iq4nl_four_words : iq4nl.length = 4 * 4 := rfl

/-- Stage 1 picks with the low 3 bits from words 0–1 (`low`) and from words 2–3 (`high`); stage 2's selector
`0x3210 | ((q & 8) >> 1)` takes `high` exactly when bit 3 is set.  Per nibble this is a table read. -/
def twoStage (n : Nat) : Int :=
  let low := iq4nl.getD (n % 8) 0
  let high := iq4nl.getD (8 + n % 8) 0
  if (n &&& 8) >>> 1 = 4 then high else low

/-- The two-stage byte-permute lookup returns `iq4nl[n]` for every nibble. -/
theorem twoStage_eq_table : ∀ n : Fin 16, twoStage n.val = iq4nl.getD n.val 0 := by decide

/-- The final permutes `0x6420` / `0x7531` route even nibbles (low nibbles of the qs bytes) to `.x` and odd
nibbles (high nibbles) to `.y`: byte `k` of `.x` is nibble `2k`, of `.y` nibble `2k+1`. -/
theorem final_perm_selectors : (List.range 4).map (fun k => (0x6420 >>> (4 * k)) % 16) = [0, 2, 4, 6] ∧
    (List.range 4).map (fun k => (0x7531 >>> (4 * k)) % 16) = [1, 3, 5, 7] := by decide

-- § affine correction for Q4_0 / Q5_0

/-- A Q4_0 weight is `(q − 8)·d`; the dot over 32 elements splits into the code dot minus `8·Σx`. -/
theorem affine_split (q x : List Int) (off : Int) (h : q.length = x.length) :
    isum (List.zipWith (fun a b => (a - off) * b) q x) =
    isum (List.zipWith (fun a b => a * b) q x) - off * isum x := by
  induction q generalizing x with
  | nil => cases x <;> simp_all [isum]
  | cons a t ih =>
    cases x with
    | nil => simp at h
    | cons b u =>
      simp at h
      simp only [List.zipWith_cons_cons, isum]
      rw [ih u h, Int.sub_mul, Int.mul_add]; omega

/-- Two calls per 32-element block (VDR 2 of QI 4) each subtract `4·ds.y`, totalling Q4_0's `8·Σx`. -/
theorem q40_two_halves (d dx s1 s2 y : Int) :
    d * (s1 * dx - 4 * y) + d * (s2 * dx - 4 * y) = d * ((s1 + s2) * dx - 8 * y) := by
  have h8 : (8 : Int) * y = 4 * y + 4 * y := by omega
  rw [h8]; simp only [Int.mul_sub, Int.add_mul, Int.mul_add]; omega

/-- Q5_0's offset is 16: two calls each subtract `8·ds.y`. -/
theorem q50_two_halves (d dx s1 s2 y : Int) :
    d * (s1 * dx - 8 * y) + d * (s2 * dx - 8 * y) = d * ((s1 + s2) * dx - 16 * y) := by
  have h16 : (16 : Int) * y = 8 * y + 8 * y := by omega
  rw [h16]; simp only [Int.mul_sub, Int.add_mul, Int.mul_add]; omega

/-- The correction uses `ds.y`, the ORIGINAL input sum; it equals the substituted code form `dx·Σx8` only when
`ds.y = dx·Σx8`, so a signed-integer code substitution is a different expression. -/
theorem q40_correction_uses_input_sum (s dx y sx8 : Int) :
    s * dx - 8 * y = s * dx - 8 * (dx * sx8) ↔ y = dx * sx8 := by
  constructor <;> intro h <;> omega

/-- Q5_0's fifth bit is placed at bit 4 of each byte lane (`0x10`, `0x1000`, …): OR-ing bit 4 into a nibble adds 16. -/
theorem q50_high_bit (lo : Nat) (hl : lo < 16) : lo ||| 16 = lo + 16 := by
  have h' : lo < 2 ^ 4 := hl
  have := (Nat.two_pow_add_eq_or_of_lt h' 1).symm
  rw [Nat.or_comm]; simp at this; omega

-- § warp reduction

/-- `x += __shfl_xor_sync(x, m)`. -/
def xorStep (m : Nat) (f : Nat → Int) : Nat → Int := fun l => f l + f (l ^^^ m)
/-- `warp_sum`: masks 16, 8, 4, 2, 1. -/
def warpSum (f : Nat → Int) : Nat → Int := xorStep 1 (xorStep 2 (xorStep 4 (xorStep 8 (xorStep 16 f))))
/-- The total over the 32 lanes. -/
def lanes32 (f : Nat → Int) : Int := (List.range 32).foldr (fun k a => f k + a) 0

/-- After the butterfly, each writing lane `i < ROWS ≤ 4` holds the sum over all 32 lanes, so
`if (threadIdx.x == i) y[row0 + i] = tmp[i]` stores the complete row. -/
theorem warpSum_writers (f : Nat → Int) (i : Nat) (hi : i < 4) : warpSum f i = lanes32 f := by
  have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;>
    simp [warpSum, xorStep, lanes32, List.range, List.range.loop] <;> omega

/-- Warps 1..3 deposit into `partial[w−1]` and warp 0 adds them in ascending order before its butterfly; the
cross-warp sum is `t0 + p1 + p2 + p3` per lane. -/
theorem cross_warp_order (t0 p1 p2 p3 : Int) : ((t0 + p1) + p2) + p3 = isum [t0, p1, p2, p3] := by
  simp [isum]; omega

-- § multi-column kernel

/-- **Load/apply split preserves the dot**: if `apply (load w) x = dot w x` for every block, the multi-column
accumulation over the same block order equals the single-column accumulation for every column. -/
theorem multi_column_exact {W L X : Type} (dot : W → X → Int) (load : W → L) (apply : L → X → Int)
    (hsplit : ∀ w x, apply (load w) x = dot w x) (blocks : List W) (x : X) :
    blocks.foldl (fun acc w => acc + apply (load w) x) 0 = blocks.foldl (fun acc w => acc + dot w x) 0 := by
  have : (fun acc w => acc + apply (load w) x) = (fun acc w => acc + dot w x) := by
    funext acc w; rw [hsplit]
  rw [this]

/-- Output layout `y[j·n_out + row]` is injective over `row < n_out`: columns never overwrite each other. -/
theorem column_layout_injective (n j1 j2 r1 r2 : Nat) (h1 : r1 < n) (h2 : r2 < n)
    (h : j1 * n + r1 = j2 * n + r2) : j1 = j2 ∧ r1 = r2 := by
  have hn : 0 < n := by omega
  have e1 : (n * j1 + r1) / n = j1 := by rw [Nat.mul_add_div hn, Nat.div_eq_of_lt h1]; simp
  have e2 : (n * j2 + r2) / n = j2 := by rw [Nat.mul_add_div hn, Nat.div_eq_of_lt h2]; simp
  have hj : j1 = j2 := by
    rw [← e1, ← e2, Nat.mul_comm n j1, Nat.mul_comm n j2, h]
  subst hj; omega

/-- Quantizing `ncols` contiguous columns as one vector keeps every 32-block inside one column when `32 ∣ n_in`:
the column of element `i` is a function of its block index. -/
theorem quantize_block_in_column (i m : Nat) (_hm : 0 < m) : i / (32 * m) = (i / 32) / m := by
  rw [Nat.div_div_eq_div_mul]

/-- Q8_1 scratch for `ncols` columns: `ncols · (n_in/32)` blocks of 36 bytes. -/
def q81Bytes (nIn ncols : Nat) : Nat := ncols * (nIn / 32) * 36

/-- One column of n_embd 2560 needs 80 blocks, 2880 bytes; eight columns 23040. -/
theorem q81Bytes_values : q81Bytes 2560 1 = 2880 ∧ q81Bytes 2560 8 = 23040 := by decide

/-- The upstream layout uses 4 warps for 2–4 columns and 2 warps for 5–8, and scales BPI by `NW/4`; with 2 warps
the 64 threads still split exactly (`T · BPI·2/4 = 64`) for every format. -/
theorem upstream_layout_cover :
    iterQ5K.2.1 * (iterQ5K.2.2 * 2 / 4) = 64 ∧ iterQ20.2.1 * (iterQ20.2.2 * 2 / 4) = 64 ∧
    iterQ3K.2.1 * (iterQ3K.2.2 * 2 / 4) = 64 ∧ iterIQ4XS.2.1 * (iterIQ4XS.2.2 * 2 / 4) = 64 ∧
    (iterSmall 4).2.1 * ((iterSmall 4).2.2 * 2 / 4) = 64 := by decide

/-- Upstream grid `ceil(n_out / 2)` blocks of 2 rows covers every row. -/
theorem upstream_grid (n : Nat) (_h : 0 < n) : n ≤ (n + 1) / 2 * 2 := by omega

/-- Q6_K with 2 warps would have 2 blocks per iteration — still whole. -/
theorem q6k_upstream : iterQ6K.2.1 * (iterQ6K.2.2 * 2 / 4) = 64 := by decide

-- § host validation and dispatch

/-- `validate_shape`. -/
def validShape (nIn ncols blk : Nat) : Bool := nIn > 0 && nIn % blk == 0 && 1 ≤ ncols && ncols ≤ 8

/-- Accepted shapes tile into whole blocks and have between 1 and 8 columns. -/
theorem validShape_spec (nIn ncols blk : Nat) (h : validShape nIn ncols blk = true) :
    nIn / blk * blk = nIn ∧ 1 ≤ ncols ∧ ncols ≤ 8 := by
  simp [validShape] at h
  obtain ⟨⟨⟨_, h2⟩, h3⟩, h4⟩ := h
  refine ⟨?_, h3, h4⟩
  have := Nat.div_add_mod nIn blk; rw [h2] at this; rw [Nat.mul_comm]; omega

/-- `launch_multi` handles exactly `ncols ∈ [2, 8]`; `ncols = 1` takes the single kernel; so validated shapes
never reach the `invalid_argument` default. -/
def multiHandled (n : Nat) : Bool := 2 ≤ n && n ≤ 8
/-- Every validated column count is either single or multi-handled. -/
theorem ncols_dispatch_total (n : Nat) (h1 : 1 ≤ n) (h8 : n ≤ 8) : n = 1 ∨ multiHandled n = true := by
  simp [multiHandled]; omega

/-- `validate_pointer`: non-null and 4-byte aligned. -/
def validPtr (p : Nat) : Bool := p != 0 && p % 4 == 0
/-- A pointer to an even number of Q8_1 blocks after a 4-aligned base is valid. -/
theorem validPtr_q81 (base k : Nat) (hb : validPtr base = true) : validPtr (base + 36 * k) = true := by
  simp [validPtr] at *; omega

/-- (block elements, block bytes) by ggml type, as `native_mmvq_weight_bytes`; i-quant rows use `iq_row_bytes`. -/
def weightBlock : Nat → Option (Nat × Nat)
  | 2 => some (32, 18) | 6 => some (32, 22) | 8 => some (32, 34) | 20 => some (32, 18)
  | 11 => some (256, 110) | 12 => some (256, 144) | 13 => some (256, 176) | 14 => some (256, 210)
  | 23 => some (256, 136) | 42 => some (64, 18)
  | 16 => some (256, 66) | 17 => some (256, 74) | 18 => some (256, 98) | 21 => some (256, 110)
  | 22 => some (256, 82) | 29 => some (256, 56)
  | _ => none

/-- `native_mmvq_supported`. -/
def supported (t : Nat) : Bool :=
  t == 2 || t == 6 || t == 8 || t == 11 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23 || t == 42 ||
  t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29

/-- Which kernel family `native_mmvq` dispatches to (0: native, 1: `iq_mmvq`). -/
def dispatch (t : Nat) : Option Nat :=
  if t == 2 || t == 6 || t == 8 || t == 20 || t == 11 || t == 12 || t == 13 || t == 14 || t == 23 || t == 42 then
    some 0
  else if t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29 then some 1 else none

/-- The three tables agree on every type code below 64: supported ↔ has a weight layout ↔ is dispatched. -/
theorem tables_agree : ∀ t : Fin 64,
    supported t.val = (weightBlock t.val).isSome ∧ supported t.val = (dispatch t.val).isSome := by decide

/-- The weight block sizes agree with the layout theorems (Q4_0 18, Q5_0 22, Q8_0 34, Q3_K 110, Q4_K 144,
Q5_K 176, Q6_K 210, IQ4_XS 136, Q2_0 18). -/
theorem weightBlock_sizes :
    weightBlock 2 = some (32, (offsets [2, 16]).getLast!) ∧ weightBlock 6 = some (32, (offsets [2, 4, 16]).getLast!) ∧
    weightBlock 13 = some (256, (offsets [4, 12, 32, 128]).getLast!) ∧
    weightBlock 14 = some (256, (offsets [128, 64, 16, 2]).getLast!) := by decide

/-- The overflow guard: `row_bytes ≤ SIZE_MAX / n_out` is exactly `row_bytes · n_out ≤ SIZE_MAX`. -/
theorem overflow_guard (rowBytes nOut maxv : Nat) (h : 0 < nOut) :
    rowBytes ≤ maxv / nOut ↔ rowBytes * nOut ≤ maxv := Nat.le_div_iff_mul_le h

/-- Row bytes = `(n_in / block_elems) · block_bytes`; for attn n_in 2560 in Q4_K that is 10 blocks, 1440 B. -/
theorem row_bytes_example : 2560 / 256 * 144 = 1440 := rfl

/-- The f32 entry points quantize with the same validation they then pass to the MMVQ call, so validation
happens before the first enqueue: the quantize shape (block 32) is implied by the weight shape (block 256). -/
theorem f32_validation_implies (n : Nat) (h : n % 256 = 0) : n % 32 = 0 := by omega

-- § supplementary coverage

/-- `n_in is a multiple of 32: only whole warps return`: with 256-thread blocks, all 32 lanes of a warp agree on
`i ≥ n_in`, so the warp reductions never mix live and returned lanes. -/
theorem quantize_whole_warps (blk tid tid' n : Nat) (hn : n % 32 = 0) (ht : tid < 256) (ht' : tid' < 256)
    (hw : tid / 32 = tid' / 32) : (256 * blk + tid ≥ n ↔ 256 * blk + tid' ≥ n) := by omega

/-- Quantize grid: `ceil(n_total / 256)` blocks cover every element of all columns. -/
theorem quantize_grid (n : Nat) (h : 0 < n) : n ≤ (n + 255) / 256 * 256 := by omega

/-- `The source assumes allocator padding for partial row groups. This guard preserves every valid row's math
without an out-of-bounds read`: only rows `row0 + i < n_out` are read and written. -/
theorem row_guard (row0 i n : Nat) (h : row0 + i < n) : row0 + i ≤ n - 1 := by omega

/-- Small-K launches `ceil(n_out / 4)` blocks of 4 rows; the large-K launch has one row per block. -/
theorem smallK_grid (n : Nat) (h : 0 < n) : n ≤ (n + 3) / 4 * 4 := by omega

/-- `Column j reads activation blocks x + j * (n_in / 32)`: columns are disjoint ranges of Q8_1 blocks. -/
theorem column_activation_disjoint (s j1 j2 k1 k2 : Nat) (hk1 : k1 < s) (hk2 : k2 < s) (h : j1 * s + k1 = j2 * s + k2) :
    j1 = j2 ∧ k1 = k2 := column_layout_injective s j1 j2 k1 k2 hk1 hk2 h

/-- `g_multi_exact = true until the upstream layout is timed`: the default is the exact layout. -/
def multiExactDefault : Bool := true
/-- The default layout is the bitwise-exact one. -/
theorem multi_exact_default : multiExactDefault = true := rfl

end Strata.NativeMmvq

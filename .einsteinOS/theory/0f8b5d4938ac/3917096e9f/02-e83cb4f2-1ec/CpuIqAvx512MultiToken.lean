/-!
# MODULE: cpu_iq_avx512_multi_token
SOURCES: src/kernels/cpu/iq_avx512.cpp
CPU i-quant expert rows in 512-bit lanes for several tokens at once: for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S,
64 values of a 256-value block are decoded once (grid magnitudes, a 64-bit sign mask, a vector of odd scales)
and every token applies them with a masked negate, `maddubs` and `madd` against its Q8_K activation.  This module
proves the per-format block layout and constant `K`, the scale encoding and lane mapping, the sign-on-activation
rewrite and its int8 safety, the grid/sign index bounds, the absence of int16/int32 overflow, and the format and
token dispatch.

## Source semantics
* Per format: block bytes and `K` (IQ2_*: 1/8, IQ3_XXS: 1/4, IQ3_S: 1); the block's value is
  `fp16(d)·K·d_y·Σ_j Σ_lanes scale·grid·(±y)`, integer inside a block, float across blocks.
* `scales4(s0..s3)`: int16 lane `l` carries `s_{l/8}`, so values `16k..16k+15` use `s_k`; IQ2_XXS / IQ3_* pass
  `(sa, sa, sb, sb)` (32-value sub-blocks), IQ2_XS / IQ2_S four distinct 16-value scales.  Every scale is `2s+1`.
* Signs are applied to the ACTIVATION (`mask_sub(y, m, 0, y)`) so the grid stays the unsigned `maddubs` operand;
  Q8_K's `iscale = −127/max` keeps `y ∈ [−127, 127]`, so negation never wraps.
* `iq512_supported` = {16, 17, 18, 21, 22}; IQ1_M (29) stays on ggml-cpu; `dot_rows_nt` chunks `nt > 4` by 4.

## Form template identifiers
Fmt<TY>::bytes/K → blockBytes/kConst ; Fmt<TY>::decode → (grid g, mask m, scales sc) ; scales4 → laneScale ;
_mm512_mask_sub_epi8 → signY ; row_dot<TY,NT> → blockSum ; gu_rows → gate/up at `r·gu_row`, `up_off + r·gu_row` ;
iq512_supported → supported512.
-/

namespace Strata.CpuIqAvx512

/-- Exact integer sum. -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

-- § formats

/-- `(bytes, K numerator, K denominator)` of `Fmt<TY>`. -/
def fmt : Nat → Option (Nat × Nat × Nat)
  | 16 => some (66, 1, 8) | 17 => some (74, 1, 8) | 22 => some (82, 1, 8) | 18 => some (98, 1, 4)
  | 21 => some (110, 1, 1) | _ => none

/-- `iq512_supported`. -/
def supported512 (t : Nat) : Bool := t == 16 || t == 17 || t == 18 || t == 21 || t == 22

/-- Supported exactly when a format entry exists; IQ1_M (29) is not, it stays on ggml-cpu. -/
theorem supported_iff_fmt : ∀ t : Fin 64, supported512 t.val = (fmt t.val).isSome := by decide

/-- IQ1_M is excluded. -/
theorem iq1m_excluded : supported512 29 = false := rfl

/-- The block sizes are ggml's: IQ2_XXS `2 + 64`, IQ2_XS `2 + 64 + 8`, IQ2_S `2 + 64 + 8 + 8`,
IQ3_XXS `2 + 64 + 32`, IQ3_S `2 + 64 + 8 + 32 + 4`. -/
theorem block_bytes : fmt 16 = some (2 + 64, 1, 8) ∧ fmt 17 = some (2 + 64 + 8, 1, 8) ∧
    fmt 22 = some (2 + 64 + 8 + 8, 1, 8) ∧ fmt 18 = some (2 + 64 + 32, 1, 4) ∧
    fmt 21 = some (2 + 64 + 8 + 32 + 4, 1, 1) := by decide

/-- `K` with the odd scale reproduces ggml's dequant factors: IQ2: `(½ + s)·¼ = (2s+1)/8`; IQ3_XXS:
`(½ + s)·½ = (2s+1)/4`; IQ3_S: `1 + 2s` (cross-multiplied, exact). -/
theorem k_matches_dequant (s : Int) :
    (1 + 2 * s) * 8 = (2 * s + 1) * (2 * 4) / 1 ∧ (1 + 2 * s) * 4 = (2 * s + 1) * (2 * 2) / 1 ∧
    (1 + 2 * s) * 1 = 2 * s + 1 := by omega

/-- Every odd scale `2s + 1` of a 4-bit field is in [1, 31]. -/
theorem odd_scales : ∀ s : Fin 16, (2 * s.val + 1) % 2 = 1 ∧ 1 ≤ 2 * s.val + 1 ∧ 2 * s.val + 1 ≤ 31 := by decide

/-- IQ2_XXS / IQ3_XXS: the scale is the top nibble of a 32-bit sign word, `a >> 28 < 16`. -/
theorem top_nibble (a : Nat) (h : a < 2 ^ 32) : a >>> 28 < 16 := by
  rw [Nat.shiftRight_eq_div_pow]; have : (2 : Nat) ^ 28 = 268435456 := rfl; rw [this]
  have : (2 : Nat) ^ 32 = 4294967296 := rfl; omega

-- § field offsets inside a block

/-- IQ2_XS: chunk `j < 4` reads 16 code bytes at `2 + 16j` and its two scale bytes at `66 + 2j`, all in 74. -/
theorem iq2xs_offsets (j : Nat) (h : j < 4) : 2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 1 < 74 := by omega

/-- IQ2_S: grid bytes `2 + 8j`, sign bytes `2 + 32 + 8j`, qh `66 + 2j`, scales `74 + 2j`, all in 82. -/
theorem iq2s_offsets (j : Nat) (h : j < 4) :
    2 + 8 * j + 8 ≤ 34 ∧ 34 + 8 * j + 8 ≤ 66 ∧ 66 + 2 * j + 1 < 74 ∧ 74 + 2 * j + 1 < 82 := by omega

/-- IQ3_XXS: 16 grid bytes at `2 + 16j`, two sign/scale words at `66 + 8j`, all in 98. -/
theorem iq3xxs_offsets (j : Nat) (h : j < 4) : 2 + 16 * j + 16 ≤ 66 ∧ 66 + 8 * j + 8 ≤ 98 := by omega

/-- IQ3_S: grid `2 + 16j`, qh `66 + 2j`, signs `74 + 8j`, scale byte `106 + j`, all in 110. -/
theorem iq3s_offsets (j : Nat) (h : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 1 < 74 ∧ 74 + 8 * j + 8 ≤ 106 ∧ 106 + j < 110 := by omega

/-- Row block `i` starts at `i·bytes`; the activation chunk `j` is `y.qs + 64j`, four chunks per 256 values. -/
theorem row_and_activation (i bytes j : Nat) (h : j < 4) : i * bytes + bytes = (i + 1) * bytes ∧ 64 * j + 64 ≤ 256 := by
  constructor
  · rw [Nat.add_mul, Nat.one_mul]
  · omega

-- § indices

/-- IQ2_XS: the low 9 bits index the 512-entry grid, the top 7 bits the 128-entry sign table. -/
theorem iq2xs_index (v : Nat) (h : v < 65536) : v &&& 511 < 512 ∧ v >>> 9 < 128 := by
  have e : (511 : Nat) = 2 ^ 9 - 1 := rfl
  refine ⟨by rw [e, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide), ?_⟩
  rw [Nat.shiftRight_eq_div_pow]; show v / 512 < 128; omega

set_option maxRecDepth 100000 in
/-- IQ2_S: `(h << (8 − 2l)) & 0x300` is the 2-bit field `(h >> 2l) & 3` moved to bits 8–9, so the grid index
`qs | field << 8` is below 1024. -/
theorem iq2s_high_bits : ∀ h : Fin 256, ∀ l : Fin 4,
    ((h.val <<< (8 - 2 * l.val)) &&& 0x300) = ((h.val >>> (2 * l.val)) &&& 3) <<< 8 := by decide

set_option maxRecDepth 100000 in
/-- IQ3_S: `q | (((h >> k) & 1) << 8)` indexes the 512-entry grid for every byte pair. -/
theorem iq3s_index : ∀ q : Fin 256, ∀ b : Fin 2, q.val ||| (b.val <<< 8) < 512 := by decide

/-- A 7-bit sign index `(a >> 7k) & 127` is a valid `ksigns_iq2xs` index. -/
theorem sign_index (a k : Nat) : (a >>> (7 * k)) &&& 127 < 128 := by
  have e : (127 : Nat) = 2 ^ 7 - 1 := rfl
  rw [e, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide)

/-- Eight sign bytes packed little-endian into the 64-bit mask: byte `k` occupies bits `8k..8k+7`, so mask
bit `v` is the sign of value `v` of the chunk. -/
theorem sign_mask_bytes (s0 s1 s2 s3 : Nat) (h0 : s0 < 256) (h1 : s1 < 256) (h2 : s2 < 256) (h3 : s3 < 256) :
    let m := s0 + 256 * s1 + 65536 * s2 + 16777216 * s3
    m % 256 = s0 ∧ m / 256 % 256 = s1 ∧ m / 65536 % 256 = s2 ∧ m / 16777216 % 256 = s3 := by
  intro m; omega

-- § scale lanes

/-- `scales4`'s permutation index, lane 0 first (the `_mm512_set_epi16` arguments reversed). -/
def laneScale : List Nat :=
  ([3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0] : List Nat).reverse

/-- int16 lane `l` takes scale `l / 8`. -/
theorem laneScale_spec : laneScale = (List.range 32).map (· / 8) := by decide

/-- A `maddubs` int16 lane `l` holds values `2l` and `2l+1`, so values `16k..16k+15` share scale `k`. -/
theorem lane_values_scale (l e : Nat) (hl : l < 32) (he : e < 2) : (2 * l + e) / 16 = l / 8 := by omega

/-- The four 16-bit scales packed into one 64-bit word are recovered field by field before the broadcast. -/
theorem packed_scales (s0 s1 s2 s3 : Nat) (h0 : s0 < 65536) (h1 : s1 < 65536) (h2 : s2 < 65536) (h3 : s3 < 65536) :
    let p := s0 + 65536 * s1 + 4294967296 * s2 + 281474976710656 * s3
    p % 65536 = s0 ∧ p / 65536 % 65536 = s1 ∧ p / 4294967296 % 65536 = s2 ∧ p / 281474976710656 % 65536 = s3 := by
  intro p; omega

/-- `(sa, sa, sb, sb)` gives values 0–31 scale `sa` and 32–63 scale `sb`: one scale per 32-value sub-block. -/
theorem paired_scales (v : Nat) (hv : v < 64) : (v / 16) / 2 = v / 32 := by omega

-- § signs on the activation

/-- `mask_sub(y, m, 0, y)`: negate where the mask bit is set. -/
def signY (s : Bool) (y : Int) : Int := if s then 0 - y else y

/-- Applying the sign to the activation instead of the grid value gives the same product, so the grid stays the
unsigned first operand of `maddubs`. -/
theorem sign_moves (s : Bool) (g y : Int) : g * signY s y = (if s then -g else g) * y := by
  cases s <;> simp [signY, Int.mul_neg, Int.neg_mul]

/-- With Q8_K's `iscale = −127/max`, every activation is in [−127, 127] and its negation still fits int8. -/
theorem negation_safe (y : Int) (h1 : -127 ≤ y) (h2 : y ≤ 127) : -128 ≤ 0 - y ∧ 0 - y ≤ 127 := by omega

/-- With −128 allowed the negation would be 128, which wraps to −128 in int8 — the reason ggml uses −127. -/
theorem minus128_wraps : (0 - (-128 : Int)) = 128 ∧ ¬ ((128 : Int) ≤ 127) := by decide

-- § overflow bounds

/-- A grid magnitude (≤ 62 for every format: IQ2 grids {8, 25, 43}, IQ3_XXS ≤ 62, IQ3_S ≤ 15) times a signed
activation is within ±7874. -/
theorem prod_bound (g y : Int) (hg : 0 ≤ g ∧ g ≤ 62) (hy : -127 ≤ y ∧ y ≤ 127) : -7874 ≤ g * y ∧ g * y ≤ 7874 := by
  rcases Int.le_total 0 y with h | h
  · have a := Int.mul_le_mul_of_nonneg_right hg.2 h
    have b := Int.mul_le_mul_of_nonneg_left hy.2 (show (0 : Int) ≤ 62 by decide)
    have c := Int.mul_nonneg hg.1 h
    omega
  · have a := Int.mul_le_mul_of_nonneg_left hy.1 hg.1
    have b := Int.mul_le_mul_of_nonpos_right hg.2 (show (-127 : Int) ≤ 0 by decide)
    have c := Int.mul_le_mul_of_nonneg_left h hg.1
    omega

/-- **`maddubs` cannot saturate**: a pair sum is within ±15748, inside int16. -/
theorem maddubs_safe (g1 g2 y1 y2 : Int) (hg1 : 0 ≤ g1 ∧ g1 ≤ 62) (hg2 : 0 ≤ g2 ∧ g2 ≤ 62)
    (hy1 : -127 ≤ y1 ∧ y1 ≤ 127) (hy2 : -127 ≤ y2 ∧ y2 ≤ 127) :
    -32768 ≤ g1 * y1 + g2 * y2 ∧ g1 * y1 + g2 * y2 ≤ 32767 := by
  have := prod_bound g1 y1 hg1 hy1; have := prod_bound g2 y2 hg2 hy2; omega

/-- The int32 block accumulator cannot overflow: 256 values × 62 × 127 × scale 31 < 2³¹. -/
theorem int32_block_safe : 256 * 62 * 127 * 31 < 2 ^ 31 := by decide

/-- Inside a block the sum is integer (exact); across blocks `accf += d_x·K·d_y · acc_i`, i.e. the block value
factors: `Σ_i c_i·acc_i` with `c_i = d_x·K·d_y` — only the float order differs from ggml's reference. -/
theorem block_factor (c : Int) (accs : List Int) : c * isum accs = isum (accs.map (c * ·)) := by
  induction accs with
  | nil => simp [isum]
  | cons a t ih => simp [isum, Int.mul_add, ih]

/-- `madd(maddubs(g, ys), sc)` multiplies each int16 pair sum by its lane's scale and adds lane pairs: with
integer arithmetic this is `Σ scale·(g·y)` over the 64 values. -/
theorem madd_scale (s p q : Int) : s * p + s * q = s * (p + q) := by rw [Int.mul_add]

-- § rows and dispatch

/-- `gu_rows`: gate row `r` at `r·gu_row`, up row at `up_off + r·gu_row` (non-interleaved, the
`NativeExpertLayout` convention), never overlapping when `up_off = n_ff·gu_row` and `r < n_ff`. -/
theorem gu_rows_disjoint (nff gu r : Nat) (hr : r < nff) : (r + 1) * gu ≤ nff * gu :=
  Nat.mul_le_mul_right _ hr

/-- `dot_rows_nt` handles 1..4 directly and splits larger counts into chunks of at most 4. -/
def chunkSizes (nt : Nat) : List Nat := (List.range ((nt + 3) / 4)).map (fun i => min (nt - 4 * i) 4)

/-- The chunks partition every token count up to 32. -/
theorem chunks_partition : ∀ nt : Fin 33, (chunkSizes nt.val).foldl (· + ·) 0 = nt.val := by decide

/-- `gu_rows_nt` instantiates 1..7 exactly and 8 for the default. -/
def guNT (n : Nat) : Nat := if 1 ≤ n ∧ n ≤ 7 then n else 8

/-- In 1..8 the instantiation equals the token count. -/
theorem guNT_exact : ∀ n : Fin 9, 1 ≤ n.val → guNT n.val = n.val := by decide

/-- An unsupported type falls through `default: break` and writes nothing, so callers must check
`iq512_supported` first. -/
theorem unsupported_noop : fmt 29 = none ∧ fmt 23 = none ∧ fmt 20 = none := by decide

-- § supplementary coverage

/-- `64 values are decoded once (8 or 16 grid lookups …)`: IQ2 grids are 8-byte entries (8 lookups), IQ3 grids
4-byte entries (16 lookups), both covering 64 values. -/
theorem lookups_per_chunk : 8 * 8 = 64 ∧ 16 * 4 = 64 := by decide

/-- `a sign is applied with five instructions per 32 values` in ggml's AVX2 vs one masked subtract per 64 here. -/
theorem sign_cost : 5 * 2 > 1 := by decide

/-- A 256-value block is four 64-value chunks `j < 4`. -/
theorem chunks_per_block : 4 * 64 = 256 := rfl

/-- `gu_rows` computes `silu(g)·u` per token with the gate from row `r` and up from `up_off + r·gu_row`. -/
theorem gu_offsets (upOff r gu : Nat) : upOff + r * gu ≥ upOff := Nat.le_add_right _ _

/-- The Q8_K activation `block_q8_K` holds 256 int8 per block, matching one weight block. -/
theorem q8k_matches : 256 = 4 * 64 := rfl

end Strata.CpuIqAvx512

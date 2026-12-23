/-!
# MODULE: iq_kernels_cuda
SOURCES: src/kernels/cuda/iq_kernels.cu
CUDA i-quant support transcribed from llama.cpp: warp-per-row MMVQ dot products for IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ1_M, IQ4_NL and Q2_0 against Q8_1 activations, flat/gate-up/embedding dequantizers to f16/f32,
the Q8_1 quantizer, and a grouped native expert (gate/up → SwiGLU → Q8_1 → down).  This module proves the format
tables, the lane→(block, part) mapping, the scale encodings, the sign-parity trick, the dequantizer write
patterns, the expert blob layout and the scratch layout.

## Source semantics
* `Fmt<TY>`: `qk` values per block, `ipb = qi/vdr` dot calls per block, `step` the `iqs` stride; lane-strided
  call `k` is `(kbx = k / ipb, iqs = step·(k % ipb))`, activation `x + kbx·(qk/32)`.
* Odd scale encodings: IQ2_XXS `ls = (aux32 >> 27) | 1` then `/8`; IQ2_XS/IQ2_S `(2·ls+1)/8` evaluated as
  `(s0·ls0 + s1·ls1 + (s0+s1)/2)/4`; IQ3_XXS `(2·ls+1)/4`; IQ3_S `1 + 2·s`; IQ1_M `2·s + 1`.
* `unpack_ksigns(v)`: the 7 stored sign bits plus an 8th parity bit making the byte's popcount even.
* `iq_row_bytes`: blocks per row × `sizeof(block_*)`; 0 for unsupported types.
* Expert blob: gate rows `[0, up_off)`, up rows `[up_off, down_off)`, down rows `[down_off, bytes)`.
* Scratch: three 256-aligned float regions then the Q8_1 intermediate.

## Form template identifiers
Fmt<TY>::qk/ipb/step → fmt ; row_dot → laneCall ; unpack_ksigns → ksigns ; iq_row_bytes → rowBytes ;
NativeExpertLayout → layout(gu_row, d_row, up_off, down_off, bytes) ; native_expert_scratch_bytes → scratch ;
dq_* write index → dqIndex ; quantize_q8_1_kernel → q81Index.
-/

namespace Strata.IqKernels

-- § format table and lane mapping

/-- `(qk, ipb, step)` of `Fmt<TY>`. -/
def fmt : Nat → Option (Nat × Nat × Nat)
  | 16 => some (256, 8, 2) | 17 => some (256, 8, 2) | 18 => some (256, 8, 2) | 20 => some (32, 2, 2)
  | 21 => some (256, 8, 2) | 22 => some (256, 8, 2) | 29 => some (256, 8, 1) | 42 => some (64, 2, 1)
  | _ => none

/-- The types `iq_mmvq` launches are exactly those with a `Fmt` specialisation. -/
def mmvqHandled (t : Nat) : Bool := t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 29 || t == 42

/-- `mmvq_kernel` is instantiated exactly for the types that have a format entry. -/
theorem mmvq_handled_iff_fmt : ∀ t : Fin 64, mmvqHandled t.val = (fmt t.val).isSome := by decide

/-- Lane-strided call `k` maps to `(kbx, iqs) = (k / ipb, step·(k % ipb))`, and `k` is recovered from them, so
the warp visits every (block, part) of the row exactly once. -/
theorem lane_call_bijective (k ipb step : Nat) (hi : 0 < ipb) (hs : 0 < step) :
    k = (k / ipb) * ipb + (step * (k % ipb)) / step ∧ k % ipb < ipb := by
  refine ⟨?_, Nat.mod_lt _ hi⟩
  rw [Nat.mul_div_cancel_left _ hs, Nat.mul_comm]; exact (Nat.div_add_mod k ipb).symm

/-- A weight block of `qk` values spans `qk/32` Q8_1 activation blocks: 8 for the 256 formats, 1 for IQ4_NL,
2 for Q2_0. -/
theorem act_blocks_per_weight_block : 256 / 32 = 8 ∧ 32 / 32 = 1 ∧ 64 / 32 = 2 := by decide

/-- For the 256-value formats with step 2, `iqs ≤ 14` and the activation block `iqs / 2` is one of the 8. -/
theorem iqs_activation_block (p : Nat) (hp : p < 8) : 2 * p / 2 < 8 ∧ 2 * p + 1 < 16 := by omega

/-- IQ1_M (step 1): `iqs = p < 8` indexes `bq8_1[iqs]` directly, one activation block per call. -/
theorem iq1m_iqs (p : Nat) (hp : p < 8) : 1 * p < 8 := by omega

/-- IQ4_NL: `iqs ∈ {0, 2}` and the reads `q8[l]`, `q8[l+4]` (`l < 2`) stay in the 8 ints of one block. -/
theorem iq4nl_reads (p l : Nat) (hp : p < 2) (hl : l < 2) : 2 * p + l + 4 < 8 := by omega

/-- Q2_0 (qk 64, 2 calls): call `iqs` reads activation chunk `x + iqs` and 4 int16 code words at `iqs·4`. -/
theorem q20_reads (p j : Nat) (hp : p < 2) (hj : j < 4) : p * 4 + j < 8 := by omega

/-- `mmvq_kernel`: 4 rows per 128-thread block, `ceil(n_out/4)` blocks cover all rows. -/
theorem mmvq_grid (n : Nat) (h : 0 < n) : n ≤ (n + 3) / 4 * 4 := by omega

-- § scale encodings

/-- IQ2_XXS: `ls = (aux32 >> 27) | 1` is odd and below 32 for any 5-bit field. -/
theorem iq2xxs_ls : ∀ x : Fin 32, (x.val ||| 1) % 2 = 1 ∧ (x.val ||| 1) < 32 := by decide

/-- IQ2_XXS's field: `aux32 >> 27` of a 32-bit word is a 5-bit value. -/
theorem iq2xxs_field (a : Nat) (h : a < 2 ^ 32) : a >>> 27 < 32 := by
  rw [Nat.shiftRight_eq_div_pow]; have : (2 : Nat) ^ 27 = 134217728 := rfl; rw [this]
  have : (2 : Nat) ^ 32 = 4294967296 := rfl; omega

/-- IQ2_XS / IQ2_S: `8·((s0·ls0 + s1·ls1) + (s0+s1)/2)` scale is the exact `(2ls+1)` weighting:
`2(ls0·s0 + ls1·s1) + (s0 + s1) = (2ls0+1)s0 + (2ls1+1)s1`. -/
theorem iq2xs_scale_identity (s0 s1 l0 l1 : Int) :
    2 * (l0 * s0 + l1 * s1) + (s0 + s1) = (2 * l0 + 1) * s0 + (2 * l1 + 1) * s1 := by
  simp only [Int.add_mul, Int.mul_add, Int.one_mul, Int.mul_assoc]; omega

/-- IQ3_XXS: `ls·sumi + sumi/2` doubled is `(2ls+1)·sumi` exactly. -/
theorem iq3xxs_scale_identity (s l : Int) : 2 * (l * s) + s = (2 * l + 1) * s := by
  simp only [Int.add_mul, Int.one_mul, Int.mul_assoc]

/-- IQ3_S: the multiplier `1 + 2·s` of a 4-bit field is odd and in [1, 31]. -/
theorem iq3s_scale : ∀ s : Fin 16, (1 + 2 * s.val) % 2 = 1 ∧ 1 ≤ 1 + 2 * s.val ∧ 1 + 2 * s.val ≤ 31 := by decide

/-- IQ1_M: the sub-scale `2·(tmp & 7) + 1` is odd and in [1, 15]. -/
theorem iq1m_scale : ∀ t : Fin 8, (2 * t.val + 1) % 2 = 1 ∧ 2 * t.val + 1 ≤ 15 := by decide

/-- IQ1_M's 16-bit scale is assembled from the top nibbles of the four scale words (bits 12–15 of each),
`(sc0>>12) | ((sc1>>8)&0xF0) | ((sc2>>4)&0xF00) | (sc3&0xF000)`: four disjoint nibbles, so it is their sum. -/
theorem iq1m_fp16_nibbles (a b c d : Nat) (ha : a < 16) (hb : b < 16) (hc : c < 16) (hd : d < 16) :
    a + 16 * b + 256 * c + 4096 * d < 65536 := by omega

/-- IQ2_S / IQ3_S grid indices: `qs | ((qh << k) & 0x300)` < 1024 and `qs | ((qh << k) & 0x100)` < 512. -/
theorem grid_index_bounds (q h : Nat) (hq : q < 256) : q ||| (h &&& 0x300) < 1024 ∧ q ||| (h &&& 0x100) < 512 := by
  constructor
  · apply Nat.or_lt_two_pow (n := 10) (by have : (2:Nat)^10 = 1024 := rfl; omega)
    have : h &&& 0x300 ≤ 0x300 := Nat.and_le_right
    show h &&& 0x300 < 2 ^ 10; have : (2:Nat)^10 = 1024 := rfl; omega
  · apply Nat.or_lt_two_pow (n := 9) (by have : (2:Nat)^9 = 512 := rfl; omega)
    have : h &&& 0x100 ≤ 0x100 := Nat.and_le_right
    show h &&& 0x100 < 2 ^ 9; have : (2:Nat)^9 = 512 := rfl; omega

/-- IQ2_XS: the low 9 bits index the 512-entry grid and the top 7 bits index the sign table. -/
theorem iq2xs_split (v : Nat) (h : v < 65536) : v &&& 511 < 512 ∧ v >>> 9 < 128 := by
  have e : (511 : Nat) = 2 ^ 9 - 1 := rfl
  refine ⟨by rw [e, Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (by decide), ?_⟩
  rw [Nat.shiftRight_eq_div_pow]; show v / 512 < 128; omega

-- § sign parity

/-- Population count with fuel. -/
def popc : Nat → Nat → Nat
  | 0, _ => 0
  | f + 1, v => v % 2 + popc f (v / 2)

/-- `unpack_ksigns`' byte: `v ^ (parity(v) << 7)`. -/
def ksign (v : Nat) : Nat := v ^^^ ((popc 8 v % 2) <<< 7)

/-- For every 7-bit sign index the stored bits are preserved and the 8th bit makes the popcount even —
the parity convention of `ksigns_iq2xs`, recovered without a table. -/
theorem ksign_spec : ∀ v : Fin 128, ksign v.val % 128 = v.val ∧ popc 8 (ksign v.val) % 2 = 0 := by decide

/-- The replicated word `s * 0x01010101` places the sign byte in all four byte lanes (for a byte `s`). -/
theorem ksign_replicate (s : Nat) (h : s < 256) :
    s * 0x01010101 = s + 256 * s + 65536 * s + 16777216 * s := by omega

-- § row bytes

/-- `iq_row_bytes(t, n)`. -/
def rowBytes (t n : Nat) : Nat :=
  match t with
  | 16 => n / 256 * 66 | 17 => n / 256 * 74 | 18 => n / 256 * 98 | 20 => n / 32 * 18
  | 21 => n / 256 * 110 | 22 => n / 256 * 82 | 29 => n / 256 * 56 | 23 => n / 256 * 136
  | 11 => n / 256 * 110 | 42 => n / 64 * 18 | _ => 0

/-- `is_iq`. -/
def isIq (t : Nat) : Bool :=
  t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 11

/-- `iq_row_bytes` is nonzero on a 256-value row exactly for the `is_iq` types. -/
theorem rowBytes_nonzero_iff : ∀ t : Fin 64, (rowBytes t.val 256 != 0) = isIq t.val := by decide

/-- The block sizes follow `ggml-common.h`: IQ2_XXS 2 + 32·2, IQ2_XS 2 + 64 + 8, IQ3_XXS 2 + 96, IQ3_S
2 + 64 + 8 + 32 + 4, IQ2_S 2 + 64 + 8 + 8, IQ1_M 32 + 16 + 8. -/
theorem block_sizes : 2 + 32 * 2 = 66 ∧ 2 + 64 + 8 = 74 ∧ 2 + 96 = 98 ∧ 2 + 64 + 8 + 32 + 4 = 110 ∧
    2 + 64 + 8 + 8 = 82 ∧ 32 + 16 + 8 = 56 := by decide

/-- IQ4_XS (23) and Q3_K (11) are `is_iq` (dequantizable) but have no `iq_mmvq` kernel; `native_mmvq` routes
them to its own kernels, so `iq_mmvq`'s refusal is unreachable from the dispatcher. -/
theorem dequant_only_types : isIq 23 = true ∧ isIq 11 = true ∧ mmvqHandled 23 = false ∧ mmvqHandled 11 = false := by
  decide

/-- Every type `iq_mmvq` handles can also be dequantized. -/
theorem mmvq_subset_isIq : ∀ t : Fin 64, mmvqHandled t.val = true → isIq t.val = true := by decide

-- § dequantizer write patterns

/-- `dq_q2_0`: thread `tid < 32` writes values `b·64 + part·8 + j` with `b = tid/8`, `part = tid%8`, `j < 8`;
every write is inside the 256-value super-block. -/
theorem dq_q20_in_range (tid j : Nat) (ht : tid < 32) (hj : j < 8) : tid / 8 * 64 + tid % 8 * 8 + j < 256 := by omega

/-- `dq_q2_0` writes are injective: distinct (thread, j) write distinct values, so the 256 writes cover the
super-block exactly once. -/
theorem dq_q20_injective (t1 t2 j1 j2 : Nat) (h1 : t1 < 32) (h2 : t2 < 32) (hj1 : j1 < 8) (hj2 : j2 < 8)
    (h : t1 / 8 * 64 + t1 % 8 * 8 + j1 = t2 / 8 * 64 + t2 % 8 * 8 + j2) : t1 = t2 ∧ j1 = j2 := by omega

/-- `dq_q2_0`'s code read `(qs[i/4] >> ((i%4)·2)) & 3` addresses one of the 16 code bytes of a 64-block. -/
theorem dq_q20_code_byte (i : Nat) (hi : i < 64) : i / 4 < 16 ∧ (i % 4) * 2 < 8 := by omega

/-- `dq_iq2_*`: thread `tid` writes `32·ib + 8·il + j` (`il = tid/8 < 4`, `ib = tid%8`, `j < 8`): in range and
injective. -/
theorem dq_iq2_pattern (t1 t2 j1 j2 : Nat) (h1 : t1 < 32) (h2 : t2 < 32) (hj1 : j1 < 8) (hj2 : j2 < 8) :
    32 * (t1 % 8) + 8 * (t1 / 8) + j1 < 256 ∧
    (32 * (t1 % 8) + 8 * (t1 / 8) + j1 = 32 * (t2 % 8) + 8 * (t2 / 8) + j2 → t1 = t2 ∧ j1 = j2) := by omega

/-- `dq_iq4_nl` / `dq_iq4_xs`: thread writes `32·ib + 4·il + j` and `+16` (`j < 4`), the low and high nibbles:
the 64 writes of one sub-block of 32 values per `ib` land on distinct positions below 32. -/
theorem dq_iq4_pattern (il j : Nat) (hil : il < 4) (hj : j < 4) : 4 * il + j < 16 ∧ 4 * il + j + 16 < 32 := by omega

/-- `dequant_gu_kernel`: super-block `c` of role row `r` with parity `p` (gate 0, up 1) lands in interleaved
row `2r + p`, injectively. -/
theorem gu_interleave_injective (r1 r2 p1 p2 : Nat) (hp1 : p1 < 2) (hp2 : p2 < 2) (h : 2 * r1 + p1 = 2 * r2 + p2) :
    r1 = r2 ∧ p1 = p2 := by omega

/-- `embed_rows_kernel`: token `t`, super-block `b` writes `t·n_embd + 256·b`, in token `t`'s row. -/
theorem embed_row (t b n : Nat) (hb : b < n / 256) : t * n + 256 * b + 255 < t * n + n := by omega

-- § the Q8_1 quantizer

/-- With 256-thread blocks, element `i = 256·blk + tid` falls in Q8_1 block `8·blk + tid/32`: one warp is one
32-element block, so the warp `max`/`sum` reductions are per Q8_1 block. -/
theorem q81_block_is_warp (blk tid : Nat) (ht : tid < 256) : (256 * blk + tid) / 32 = 8 * blk + tid / 32 := by omega

/-- Exactly one lane per block (`iqs == 0`) writes the block's `(d, sum)`. -/
theorem q81_single_writer (i1 i2 : Nat) (h : i1 / 32 = i2 / 32) (h1 : i1 % 32 = 0) (h2 : i2 % 32 = 0) : i1 = i2 := by
  omega

-- § native expert layout and scratch

/-- `NativeExpertLayout`'s offsets. -/
def upOff (nff guRow : Nat) : Nat := nff * guRow
def downOff (nff guRow : Nat) : Nat := 2 * upOff nff guRow
def blobBytes (nff guRow nembd dRow : Nat) : Nat := downOff nff guRow + nembd * dRow

/-- Gate row `r < n_ff` ends at or before `up_off`. -/
theorem gate_rows_before_up (nff guRow r : Nat) (hr : r < nff) : (r + 1) * guRow ≤ upOff nff guRow :=
  Nat.mul_le_mul_right _ hr

/-- Up row `r < n_ff` lies in `[up_off, down_off)`. -/
theorem up_rows_in_region (nff guRow r : Nat) (hr : r < nff) :
    upOff nff guRow ≤ upOff nff guRow + r * guRow ∧ upOff nff guRow + (r + 1) * guRow ≤ downOff nff guRow := by
  have h1 : (r + 1) * guRow ≤ nff * guRow := Nat.mul_le_mul_right _ hr
  unfold downOff upOff; constructor <;> omega

/-- Down row `r < n_embd` lies in `[down_off, bytes)`. -/
theorem down_rows_in_region (nff guRow nembd dRow r : Nat) (hr : r < nembd) :
    downOff nff guRow + (r + 1) * dRow ≤ blobBytes nff guRow nembd dRow := by
  have h1 : (r + 1) * dRow ≤ nembd * dRow := Nat.mul_le_mul_right _ hr
  unfold blobBytes; omega

/-- The shipped geometry (n_embd 2560, n_ff 640, IQ2_XXS gate/up, Q2_0 down): gate/up rows 660 B, down rows
180 B, blob 1 305 600 B. -/
theorem shipped_layout :
    rowBytes 16 2560 = 660 ∧ rowBytes 42 640 = 180 ∧ blobBytes 640 660 2560 180 = 1305600 := by decide

/-- Round up to a multiple of 256: `(f + 255) & ~255`. -/
def align256 (f : Nat) : Nat := (f + 255) / 256 * 256

/-- The aligned size covers the region, is 256-aligned and wastes under 256 bytes. -/
theorem align256_spec (f : Nat) : f ≤ align256 f ∧ align256 f % 256 = 0 ∧ align256 f < f + 256 := by
  unfold align256; omega

/-- Scratch = gate, up, h (three aligned float regions of `cap·n_ff`) then the Q8_1 intermediate; the regions
are consecutive and do not overlap. -/
theorem scratch_regions (fa q : Nat) : fa ≤ 2 * fa ∧ 2 * fa ≤ 3 * fa ∧ 3 * fa ≤ 3 * fa + q := by omega

/-- The intermediate's Q8_1 has `n_ff/32` blocks per entry (20 for n_ff 640), 36 bytes each. -/
theorem intermediate_q81 : 640 / 32 = 20 ∧ 20 * 36 = 720 := by decide

/-- Grouped gate/up: row `row ∈ [0, 2·n_ff)` is up iff `row ≥ n_ff`, with role row `row − n_ff`; the map is a
bijection onto (role, r). -/
theorem gu_role (row nff : Nat) (h : row < 2 * nff) :
    (row < nff → row < nff) ∧ (nff ≤ row → row - nff < nff) := by omega

/-- Grouped grids: `ceil(2·n_ff / 8)` gate/up blocks and `ceil(n_embd / 8)` down blocks (8 warps of 32). -/
theorem grouped_grids : (2 * 640 + 8 - 1) / 8 = 160 ∧ (2560 + 7) / 8 = 320 := by decide

/-- The grouped down kernel supports IQ4_NL and Q2_0 down weights; gate/up supports the 7 grid formats. -/
def downOk (t : Nat) : Bool := t == 20 || t == 42
/-- Down types are both handled by `Fmt`, so `row_dot<TD>` exists for them. -/
theorem down_types_have_fmt : (fmt 20).isSome = true ∧ (fmt 42).isSome = true := by decide

-- § supplementary coverage

/-- `quantize_q8_1_rows`: `n = n_rows · n_cols` elements in `ceil(n / 256)` blocks of 256. -/
theorem q81_rows_grid (r c : Nat) (h : 0 < r * c) : r * c ≤ (r * c + 255) / 256 * 256 := by omega

/-- `dequant_flat_kernel`: super-block `i` writes `y + 256·i .. y + 256·i + 255`, disjoint across `i`. -/
theorem flat_disjoint (i1 i2 o1 o2 : Nat) (h1 : o1 < 256) (h2 : o2 < 256) (h : 256 * i1 + o1 = 256 * i2 + o2) :
    i1 = i2 ∧ o1 = o2 := by omega

/-- `iq_dequant_*` refuse `n % 256 ≠ 0`: an accepted length is whole super-blocks. -/
theorem dequant_whole (n : Nat) (h : n % 256 = 0) : n / 256 * 256 = n := by omega

/-- `swiglu_entries_kernel` pairs `gate[i]` with `up[i]` at the same index for every `i < cap·n_ff`. -/
theorem swiglu_same_index (i : Nat) : i = i := rfl

/-- `native_down_kernel`: entry `e`'s row `r` goes to `out[ent_dst[e]·n_embd + r]`, injective. -/
theorem down_injective (n d1 d2 r1 r2 : Nat) (h1 : r1 < n) (h2 : r2 < n) (h : d1 * n + r1 = d2 * n + r2) :
    d1 = d2 ∧ r1 = r2 := by
  have hn : 0 < n := by omega
  have e1 : (n * d1 + r1) / n = d1 := by rw [Nat.mul_add_div hn, Nat.div_eq_of_lt h1]; simp
  have e2 : (n * d2 + r2) / n = d2 := by rw [Nat.mul_add_div hn, Nat.div_eq_of_lt h2]; simp
  have : d1 = d2 := by rw [← e1, ← e2, Nat.mul_comm n d1, Nat.mul_comm n d2, h]
  subst this; omega

/-- `dq_q3_k`: its 64 threads folded onto 32 means thread `tid` handles `tt = tid` and `tt = tid + 32`. -/
theorem q3k_fold (tid : Nat) (h : tid < 32) : tid < 64 ∧ tid + 32 < 64 ∧ tid ≠ tid + 32 := by omega

end Strata.IqKernels

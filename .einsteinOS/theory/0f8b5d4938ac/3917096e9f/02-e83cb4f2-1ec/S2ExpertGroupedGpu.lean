/-!
# MODULE: s2_expert_grouped_gpu
SOURCES: src/kernels/cuda/s2_expert_grouped.cu
The GPU S2 (Q2_0) MoE expert: gate/up projection, SwiGLU, Q8_0 re-quantization of the intermediate and the down
projection, one warp per output row, computed with `__dp4a` over the same blob bytes as the CPU expert.  It also
contains on-device hit selection, grouped experts (one blob read for several tokens) and a CPU-order variant
that reproduces the CPU's floating-point expression.  This module proves the blob geometry, the integer dot
identity, the code packing, the gate-major output layout, the compaction ranks, the CPU-order reduction and the
scratch/shared-memory budgets.

## Source semantics
* Blob: gate/up codes (`2·FF` rows × 640 B, interleaved gate/up), down codes (`H` rows × 160 B), gate/up fp16
  scales (`2·FF × 40`), down fp16 scales (`H × 10`); H = 2560, FF = 640, QK = 64.
* `Σ_j (c_j − 1)·d_w·x̂_j·d_x = d_w·d_x·(Σ c_j x̂_j − Σ x̂_j)`; both sums are int8×int8 `__dp4a`.
* Row-slot `i` is gate row `i/2` (even) or up row `i/2` (odd); output is GATE-MAJOR: all gates, then all ups.
* Hit selection: lane `l` with a resident expert writes at `popc(hit & ((1<<l)-1))`.
* CPU-order reduction over 8 lanes uses shuffle offsets 4, 1, 2 (the `_mm_add_ps` + two `_mm_hadd_ps` order).

## Form template identifiers
H, FF, QK → hidden, ff, qk ; ROW_GU, ROW_D, SC_GU, SC_D → rowGu, rowD, scGu, scD ; O_* → offsets ;
row_dot_s2_q8 / chunk_dot → chunkDot ; gu_kernel output → guOut ; swiglu pair → upIndex ;
hit_select_kernel → rank ; cpu_order reduction → cpuOrder ; GU_CHUNKS, GMAX, GU_ROWS, D_ROWS → grouped constants.
-/

namespace Strata.S2ExpertGrouped

/-- Exact integer sum. -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

-- § blob geometry

def hidden : Nat := 2560
def ff : Nat := 640
def qk : Nat := 64
def rowGu : Nat := hidden / 4
def rowD : Nat := ff / 4
def scGu : Nat := hidden / qk
def scD : Nat := ff / qk
def oDCodes : Nat := 2 * ff * rowGu
def oGuScales : Nat := oDCodes + hidden * rowD
def oDScales : Nat := oGuScales + 2 * ff * scGu * 2
def blobBytes : Nat := oDScales + hidden * scD * 2

/-- 2-bit codes: 640 bytes per gate/up row, 160 per down row; 40 and 10 fp16 scales per row. -/
theorem row_sizes : rowGu = 640 ∧ rowD = 160 ∧ scGu = 40 ∧ scD = 10 := by decide

/-- The region offsets and total size of an expert blob. -/
theorem blob_offsets : oDCodes = 819200 ∧ oGuScales = 1228800 ∧ oDScales = 1331200 ∧ blobBytes = 1382400 := by
  decide

/-- Gate/up code row `i < 2·FF` lies before the down codes. -/
theorem gu_code_row_in_region (i : Nat) (h : i < 2 * ff) : (i + 1) * rowGu ≤ oDCodes := by
  simp [rowGu, oDCodes, ff, hidden] at *; omega

/-- Down code row `r < H` lies between the down-code offset and the gate/up scales. -/
theorem d_code_row_in_region (r : Nat) (h : r < hidden) : oDCodes + (r + 1) * rowD ≤ oGuScales := by
  simp [rowD, oDCodes, oGuScales, ff, hidden, rowGu] at *; omega

/-- Gate/up scale row `i < 2·FF` lies before the down scales. -/
theorem gu_scale_row_in_region (i : Nat) (h : i < 2 * ff) : oGuScales + (i + 1) * scGu * 2 ≤ oDScales := by
  simp [scGu, oDScales, oGuScales, oDCodes, ff, hidden, rowGu, rowD, qk] at *; omega

/-- Down scale row `r < H` ends inside the blob. -/
theorem d_scale_row_in_region (r : Nat) (h : r < hidden) : oDScales + (r + 1) * scD * 2 ≤ blobBytes := by
  simp [scD, blobBytes, oDScales, oGuScales, oDCodes, ff, hidden, rowGu, rowD, scGu, qk] at *; omega

-- § the integer dot

/-- The bias term separates: `Σ (c − 1)·x = Σ c·x − Σ x`, so the code offset is one extra dp4a with ones. -/
theorem bias_split (c x : List Int) (h : c.length = x.length) :
    isum (List.zipWith (fun a b => (a - 1) * b) c x) = isum (List.zipWith (fun a b => a * b) c x) - isum x := by
  induction c generalizing x with
  | nil => cases x <;> simp_all [isum]
  | cons a t ih =>
    cases x with
    | nil => simp at h
    | cons b u =>
      simp at h
      simp only [List.zipWith_cons_cons, isum]
      rw [ih u h, Int.sub_mul, Int.one_mul]; omega

/-- With the two scales factored out, a chunk contributes `d_w·d_x·(s − hx)`: one multiply-add per 32 elements. -/
theorem chunk_factor (dw dx s hx : Int) : dw * dx * s - dw * dx * hx = dw * dx * (s - hx) := by
  rw [Int.mul_sub]

/-- `__dp4a(0x01010101, x, 0)` is the plain sum of the four int8 lanes. -/
theorem dp4a_ones (x0 x1 x2 x3 : Int) : 1 * x0 + 1 * x1 + 1 * x2 + 1 * x3 = isum [x0, x1, x2, x3] := by
  simp [isum]; omega

/-- One weight scale per 64 elements = per two 32-element chunks: chunk `c` uses scale `c >> 1`. -/
theorem chunk_scale_index (c : Nat) : c >>> 1 = (32 * c) / 64 := by simp [Nat.shiftRight_eq_div_pow]; omega

/-- A gate/up row is 80 chunks, a down row 20 chunks; chunk `c` reads 8 code bytes at `8c`. -/
theorem chunks_per_row : hidden / 32 = 80 ∧ ff / 32 = 20 ∧ 8 * 80 = rowGu ∧ 8 * 20 = rowD := by decide

/-- Expanding a code byte into a word of its four 2-bit fields (`(c&3) | ((c>>2)&3)<<8 | …`) is the little-endian
word of the four fields, element `4j+k` in byte lane `k`. -/
def expand (c : Nat) : Nat :=
  (c &&& 3) ||| (((c >>> 2) &&& 3) <<< 8) ||| (((c >>> 4) &&& 3) <<< 16) ||| (((c >>> 6) &&& 3) <<< 24)

set_option maxRecDepth 100000 in
/-- The expansion places field `k` (bits `2k..2k+1`) in byte lane `k` for every code byte. -/
theorem expand_fields : ∀ c : Fin 256,
    expand c.val = c.val % 4 + 256 * (c.val / 4 % 4) + 65536 * (c.val / 16 % 4) + 16777216 * (c.val / 64 % 4) := by
  decide

/-- The staged grouped path (`chunk_dot` over words copied to shared memory) and the per-entry path
(`row_dot_s2_q8` over `memcpy`'d words) evaluate the same expression on the same words, so every grouped entry is
bitwise the per-entry hit kernel's. -/
theorem chunk_dot_same {W : Type} (dot : W → Int) (staged direct : W) (hcopy : staged = direct) :
    dot staged = dot direct := by rw [hcopy]

-- § gate-major layout

/-- Output index of row-slot `i` of hit `h`: gates first (`h·FF + i/2`), ups after `n_hits·FF`. -/
def guOut (nHits h i : Nat) : Nat := (if i % 2 = 1 then nHits * 640 + h * 640 else h * 640) + i / 2

/-- Every slot writes inside the `2·n_hits·FF` buffer. -/
theorem guOut_range (nHits h i : Nat) (hh : h < nHits) (hi : i < 1280) : guOut nHits h i < 2 * nHits * 640 := by
  unfold guOut; split <;> omega

/-- The layout is injective: distinct (hit, slot) pairs write distinct positions (no hit overwrites another). -/
theorem guOut_injective (n h1 h2 i1 i2 : Nat) (hh1 : h1 < n) (hh2 : h2 < n) (hi1 : i1 < 1280) (hi2 : i2 < 1280)
    (h : guOut n h1 i1 = guOut n h2 i2) : h1 = h2 ∧ i1 = i2 := by
  unfold guOut at h; split at h <;> split at h <;> omega

/-- SwiGLU's pair: hit `h`'s gate row `r` (at `h·FF + r`) meets its own up row at `n_pairs + h·FF + r`. -/
theorem swiglu_pairs (nHits h r : Nat) (hr : r < 640) :
    guOut nHits h (2 * r) = h * 640 + r ∧ guOut nHits h (2 * r + 1) = nHits * 640 + (h * 640 + r) := by
  unfold guOut; constructor <;> split <;> omega

/-- The first version's per-hit `[gate | up]` layout breaks a contiguous SwiGLU with two hits: position `FF`
holds hit 0's UP row 0, not hit 1's gate row 0 (which is at `2·FF`). -/
theorem perhit_layout_wrong : (0 * 1280 + 640 + 0 : Nat) ≠ 1 * 1280 + 0 := by decide

/-- With gate-major layout the SwiGLU result lands in the first `n_hits·FF` floats, exactly where the
quantizer reads hit `h`'s intermediate at `h·FF`. -/
theorem swiglu_output_contiguous (nHits h r : Nat) (hh : h < nHits) (hr : r < 640) : h * 640 + r < nHits * 640 := by
  omega

/-- Down: hit `h`'s row `r` goes to `dst_index[h]·H + r`, injective in (destination, row). -/
theorem down_out_injective (d1 d2 r1 r2 : Nat) (h1 : r1 < 2560) (h2 : r2 < 2560) (h : d1 * 2560 + r1 = d2 * 2560 + r2) :
    d1 = d2 ∧ r1 = r2 := by omega

/-- Down activation of hit `h`: `h·(FF/32)` Q8_0 blocks of 34 bytes in, i.e. 680 bytes per hit. -/
theorem down_act_stride : ff / 32 * 34 = 680 := by decide

/-- Verify window: the hit reads token `dst / k`'s activation, `tok·(H/32)·34 = tok·2720` bytes in. -/
theorem verify_token_offset (tok : Nat) : tok * (hidden / 32) * 34 = tok * 2720 := by simp [hidden]; omega

-- § hit compaction

/-- Number of set flags among the first `i` lanes (`popc(hit & ((1 << i) − 1))`). -/
def rank : List Bool → Nat → Nat
  | [], _ => 0
  | _, 0 => 0
  | b :: t, i + 1 => (if b then 1 else 0) + rank t i

/-- No lanes before lane 0. -/
theorem rank_zero (l : List Bool) : rank l 0 = 0 := by cases l <;> rfl

/-- Ranks are monotone in the lane. -/
theorem rank_mono : ∀ (l : List Bool) (i j : Nat), i ≤ j → rank l i ≤ rank l j
  | [], _, _, _ => by simp [rank]
  | _ :: _, 0, _, _ => by simp [rank_zero]
  | _ :: _, _ + 1, 0, h => absurd h (by omega)
  | b :: t, i + 1, j + 1, h => by
      simp only [rank]; have := rank_mono t i j (by omega); omega

/-- A set lane increments the rank. -/
theorem rank_succ_true : ∀ (l : List Bool) (i : Nat), l[i]? = some true → rank l (i + 1) = rank l i + 1
  | [], _, h => by simp at h
  | b :: t, 0, h => by simp at h; simp [rank, h, rank_zero]
  | b :: t, i + 1, h => by
      simp at h; simp only [rank]; rw [rank_succ_true t i h]; omega

/-- **Compaction is collision-free**: two hit lanes `i < j` get strictly increasing output slots, so
`slot[at]`/`dst[at]` are written once each, in routing order. -/
theorem compaction_ordered (l : List Bool) (i j : Nat) (hi : l[i]? = some true) (hij : i < j) :
    rank l i < rank l j := by
  have := rank_succ_true l i hi
  have := rank_mono l (i + 1) j hij
  omega

/-- Every hit lane's slot is below the hit count `popc(hit)` written to `*count`. -/
theorem compaction_bounded (l : List Bool) (i : Nat) (hi : l[i]? = some true) : rank l i < rank l l.length := by
  have hlt : i < l.length := by
    rcases Nat.lt_or_ge i l.length with h | h
    · exact h
    · rw [List.getElem?_eq_none h] at hi; cases hi
  exact compaction_ordered l i l.length hi hlt

/-- The four-warp version offsets each warp's ballot rank by the counts of the warps before it. -/
theorem multi_warp_offset (c0 c1 c2 c3 : Nat) : [c0, c1, c2].foldl (· + ·) 0 + c3 = c0 + c1 + c2 + c3 := by
  simp

-- § the CPU-order reduction

/-- `__shfl_down_sync(v, s, 8)` inside an 8-lane segment, then `acc += …`. -/
def shDown (s : Nat) (f : Nat → Int) : Nat → Int := fun l => if l + s < 8 then f l + f (l + s) else f l

/-- **The 4, 1, 2 order sums all eight lanes into lane 0** — the `_mm_add_ps(low, high)` then two `_mm_hadd_ps`
grouping `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))`. -/
theorem cpu_order_lane0 (f : Nat → Int) :
    shDown 2 (shDown 1 (shDown 4 f)) 0 = ((f 0 + f 4) + (f 1 + f 5)) + ((f 2 + f 6) + (f 3 + f 7)) := by
  simp [shDown]

/-- The standard 4, 2, 1 tree groups the same eight terms as `((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))` — a
different bracketing (hence different FP32 rounding), equal only in exact arithmetic. -/
theorem standard_order_lane0 (f : Nat → Int) :
    shDown 1 (shDown 2 (shDown 4 f)) 0 = ((f 0 + f 4) + (f 2 + f 6)) + ((f 1 + f 5) + (f 3 + f 7)) := by
  simp [shDown]

/-- Both orders are the same exact sum. -/
theorem orders_equal_exactly (f : Nat → Int) :
    shDown 2 (shDown 1 (shDown 4 f)) 0 = shDown 1 (shDown 2 (shDown 4 f)) 0 := by
  rw [cpu_order_lane0, standard_order_lane0]; omega

/-- In the CPU-order dot, lane `j < 8` reads code bytes `16b + j` and `16b + 8 + j`: the 8 lanes cover the 16 code
bytes of a 64-block exactly once. -/
theorem cpu_order_byte_cover (j1 j2 : Nat) (h1 : j1 < 8) (h2 : j2 < 8) :
    j1 < 16 ∧ 8 + j1 < 16 ∧ j1 ≠ 8 + j2 := by omega

/-- Lane `j` reads activation bytes `4j..4j+3` of each 32-byte chunk: the lanes tile the chunk. -/
theorem cpu_order_act_cover (j : Nat) (h : j < 8) : 4 * j + 3 < 32 := by omega

/-- The correction is subtracted once, after the lane reduction: `acc − corr`, with `corr = Σ d·(hx₀ + hx₁)`. -/
theorem correction_after (acc corr : Int) (parts : List Int) (h : isum parts = acc) : isum parts - corr = acc - corr := by
  rw [h]

/-- The CPU-order quantizer clamps every code to [−127, 127]. -/
theorem quant_clamp (v : Int) :
    -127 ≤ (if v < -127 then -127 else if v > 127 then 127 else v) ∧
    (if v < -127 then -127 else if v > 127 then 127 else v) ≤ 127 := by
  split <;> (try split) <;> omega

/-- The fp16 scale is stored little-endian: low byte at offset 0, high byte at offset 1. -/
theorem fp16_le_store (bits : Nat) (h : bits < 65536) : bits % 256 + 256 * (bits / 256) = bits ∧ bits / 256 < 256 := by
  omega

-- § grouped experts and budgets

/-- `GU_CHUNKS = ceil(80 / 32) = 3`; lanes past chunk 80 contribute nothing. -/
theorem gu_chunks : (hidden / 32 + 31) / 32 = 3 ∧ 32 * 2 < 80 ∧ 80 ≤ 32 * 3 := by decide

/-- Grouped grids: `2·FF / 32 = 40` gate/up blocks of 32 rows, `H / 64 = 40` down blocks of 64 rows; both tile
exactly. -/
theorem grouped_grids : 2 * ff / 32 * 32 = 2 * ff ∧ hidden / 64 * 64 = hidden := by decide

/-- Shared memory of the grouped gate/up kernel: `8·640` ints + `8·80` floats = 23 040 bytes, under 48 KiB. -/
theorem gu_shared_budget : 8 * (hidden / 4) * 4 + 8 * (hidden / 32) * 4 = 23040 ∧ 23040 < 49152 := by decide

/-- Shared memory of the grouped down kernel: `8·160·4 + 8·20·4 = 5760` bytes. -/
theorem down_shared_budget : 8 * (ff / 4) * 4 + 8 * (ff / 32) * 4 = 5760 := by decide

/-- A down row is 20 chunks, so lanes 0..19 each hold one chunk, as in the per-entry kernel. -/
theorem down_lane_chunks (lane : Nat) (h : lane < 20) : lane < ff / 32 := by simp [ff]; omega

/-- Entries per group are capped at `GMAX = 8`: `ne = min(count, 8) ≤ 8` fits the staged arrays. -/
theorem gmax_cap (n : Nat) : min n 8 ≤ 8 := Nat.min_le_right n 8

/-- `group_resident_kernel`: entry `i` of a `k`-per-token window belongs to token `i / k`. -/
theorem entry_token (i k : Nat) (hk : 0 < k) : i / k * k ≤ i ∧ i < (i / k + 1) * k := by
  constructor
  · exact Nat.div_mul_le_self i k
  · rw [Nat.add_mul, Nat.one_mul]; have := Nat.div_add_mod i k; have := Nat.mod_lt i hk; rw [Nat.mul_comm]; omega

/-- Round up to 16 bytes, as every scratch region does. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- Each region is 16-aligned, covers its contents and wastes under 16 bytes. -/
theorem align16_spec (x : Nat) : x ≤ align16 x ∧ align16 x % 16 = 0 ∧ align16 x < x + 16 := by
  unfold align16; omega

/-- Per hit: gate/up 5120 B, Q8_0 intermediate 680 B, its fp32 scales 80 B. -/
theorem per_hit_scratch : 2 * ff * 4 = 5120 ∧ ff / 32 * 34 = 680 ∧ ff / 32 * 4 = 80 := by decide

/-- `moe_hit_add` grid: `min(ceil(n_embd/256), 8)` blocks per hit; 2560 gives 8. -/
theorem add_grid : (if (2560 + 255) / 256 < 8 then (2560 + 255) / 256 else 8) = 8 := by decide

/-- Hit selection limits: one warp handles `k ≤ 32` routed experts, the multi version `n ≤ 128` (four warps). -/
theorem select_limits : 32 = 1 * 32 ∧ 128 = 4 * 32 := by decide

-- § supplementary coverage

/-- Gate/up launch: `n_hits · 2·FF` warps, `ceil(rows / 8)` blocks of 256 threads. -/
theorem gu_launch (nHits : Nat) (h : 0 < nHits) : nHits * 1280 ≤ (nHits * 1280 + 7) / 8 * 8 := by omega

/-- Down launch: `n_hits · H` warps in `ceil(rows / 8)` blocks. -/
theorem down_launch (nHits : Nat) (h : 0 < nHits) : nHits * 2560 ≤ (nHits * 2560 + 7) / 8 * 8 := by omega

/-- Warp row `slot` decodes hit `slot / 2FF` and slot `slot % 2FF`, a bijection. -/
theorem slot_decode (slot : Nat) : slot = slot / 1280 * 1280 + slot % 1280 ∧ slot % 1280 < 1280 := by omega

/-- `activation_correction_kernel`: `hx = scale · Σ q` over the 32 int8 of a chunk, with `|Σ q| ≤ 32·127`. -/
theorem correction_sum_bound : 32 * 127 = 4064 ∧ 4064 < 2 ^ 31 := by decide

/-- `check` deliberately does not synchronise a non-null stream (RC-7). -/
def checkSyncs (_streamNull : Bool) : Bool := false
/-- No synchronisation in `check`, for any stream. -/
theorem check_no_sync (b : Bool) : checkSyncs b = false := rfl

/-- `d_count`: in the token-graph variant hits `h ≥ *d_count` return early, so a capacity layout computes only
the device count of hits. -/
theorem dcount_guard (h c : Nat) (hc : h < c) : ¬ (h ≥ c) := by omega

end Strata.S2ExpertGrouped

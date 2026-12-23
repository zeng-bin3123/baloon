/-!
# MODULE: iq_quantized_dot_products
SOURCES: src/kernels/cuda/iq_kernels.cu
The llama.cpp-derived IQ/legacy quantized kernels: q8_1 activation quantization, per-format
`vec_dot_*_q8_1` dot products, the warp-per-row MMVQ GEMV, the grouped native-expert pipeline
(gate/up -> SwiGLU -> q8_1 -> down) and the dequantizers used for F16/F32 images and embeddings.

## Source semantics
* A weight block of `qk` values is consumed by `ipb` dot calls; call `k` of a row is
  `(kbx, iqs) = (k / ipb, step * (k % ipb))`, and calls are lane-strided over a 32-lane warp.
* Activations are q8_1 blocks of 32 values; a weight block spans `qk / 32` of them.
* The integer scale paths in the IQ dot products (`ls = aux32>>27 | 1`, `(ls*s + s/2)/2`,
  `(s0*ls0 + s1*ls1 + (s0+s1)/2)/4`) equal the dequantizers' `(0.5 + ls) * 0.25 / 0.5` scales
  under floor division.
* `unpack_ksigns` restores the 8th sign bit as even parity of the 7 stored bits.
* The native-expert blob is `[gate rows | up rows | down rows]`, scratch regions are 256-aligned.
* `is_iq` lists the ten dequantizable types; MMVQ supports eight; grouped gate/up seven, down two.

## Form template identifiers
`TY`/`t` -> `fmtId`; `qk` -> `Fmt.qk`; `ipb` -> `Fmt.ipb`; `step` -> `Fmt.step`;
`vec_dot_*_q8_1` -> `dotScale*`; `row_dot` -> `laneCall`; `mmvq_kernel` -> `mmvqRow`;
`NativeExpertLayout` -> `Layout`; `native_expert_scratch_bytes` -> `scratchBytes`;
`dq_*` -> `dqPos*`; `quantize_q8_1_kernel` -> `q8Index`.
-/

namespace IqQuantizedDotProducts

set_option maxRecDepth 100000

-- § bit helpers

/-- Structural insertion (kernel-reducible, unlike `mergeSort`). -/
def ins (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: ins x ys

/-- Structural insertion sort, used to state "these positions tile `0..n-1` exactly once". -/
def isort : List Nat → List Nat
  | [] => []
  | x :: xs => ins x (isort xs)

/-- `tiles n l`: the positions `l` cover `0..n-1`, each exactly once. -/
abbrev tiles (n : Nat) (l : List Nat) : Prop := isort l = List.range n

/-- `x | 1` sets the low bit: it is `2*(x/2) + 1`. -/
theorem or_one (y : Nat) : (y ||| 1) = 2 * (y / 2) + 1 := by
  have h2 : (y ||| 1) % 2 = 1 := by
    have h := Nat.or_mod_two_pow (a := y) (b := 1) (n := 1)
    simp at h; rw [h]; rcases Nat.mod_two_eq_zero_or_one y with h2 | h2 <;> rw [h2] <;> decide
  have h3 : (y ||| 1) / 2 = y / 2 := by
    have := Nat.shiftRight_or_distrib (a := y) (b := 1) (i := 1)
    simpa [Nat.shiftRight_eq_div_pow] using this
  omega

/-- The 64-bit mask `~255` as a natural number. -/
theorem mask_bits : ∀ i, i < 64 → (2^64 - 256 : Nat).testBit i = decide (8 ≤ i) := by decide

/-- `x & ~(size_t)255` rounds a 64-bit value down to a multiple of 256. -/
theorem and_not255 (x : Nat) (hx : x < 2^64) : x &&& (2^64 - 256) = x / 256 * 256 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  have e : x / 256 * 256 = (x / 2^8) * 2^8 := rfl
  rw [e, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h64 : i < 64
  · rw [mask_bits i h64]
    by_cases h8 : 8 ≤ i
    · simp [h8]
    · simp [h8]
  · have hb : ∀ n, n < 2^64 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb x hx, hb (2^64-256) (by decide), show 8 + (i-8) = i by omega, hb x hx]; simp

-- § llama.cpp helpers (get_int_b2, unpack_ksigns)

/-- `get_int_b2`: two 16-bit halves `lo | hi << 16` form the integer `hi*65536 + lo`. -/
theorem get_int_b2_compose (lo hi : Nat) (h : lo < 2^16) : hi <<< 16 ||| lo = hi * 65536 + lo := by
  rw [← Nat.shiftLeft_add_eq_or_of_lt h, Nat.shiftLeft_eq]

/-- `get_int_b2` recovers both halves. -/
theorem get_int_b2_halves (lo hi : Nat) (h : lo < 65536) :
    (hi * 65536 + lo) % 65536 = lo ∧ (hi * 65536 + lo) / 65536 = hi := by omega

/-- Population count of a byte (`__popc` on 8 bits). -/
def popc8 (v : Nat) : Nat := (List.range 8).foldl (fun a i => a + (v >>> i) % 2) 0

/-- `unpack_ksigns` before byte replication: `v ^ (popc(v)&1) << 7`. -/
def ksigns (v : Nat) : Nat := v ^^^ ((popc8 v % 2) <<< 7)

/-- The restored 8th sign bit makes the sign byte have even parity. -/
theorem ksigns_even_parity : ∀ v, v < 128 → popc8 (ksigns v) % 2 = 0 := by decide

/-- The 7 stored sign bits are unchanged by `unpack_ksigns`. -/
theorem ksigns_low7 : ∀ v, v < 128 → ksigns v % 128 = v := by decide

/-- The sign byte stays a byte. -/
theorem ksigns_byte : ∀ v, v < 128 → ksigns v < 256 := by decide

/-- `s * 0x01010101` replicates the sign byte into all four bytes. -/
theorem replicate_bytes : ∀ s, s < 256 →
    (s * 0x01010101) % 256 = s ∧ (s * 0x01010101) / 256 % 256 = s ∧
    (s * 0x01010101) / 65536 % 256 = s ∧ (s * 0x01010101) / 16777216 % 256 = s := by decide

-- § the formats

/-- The `Fmt<TY>` table: values per block, dot calls per block, `iqs` stride. -/
structure Fmt where
  qk : Nat
  ipb : Nat
  step : Nat
deriving DecidableEq

/-- `Fmt<TY>` specialisations of the source. -/
def fmt : Nat → Option Fmt
  | 16 => some ⟨256, 8, 2⟩ | 17 => some ⟨256, 8, 2⟩ | 18 => some ⟨256, 8, 2⟩
  | 20 => some ⟨32, 2, 2⟩ | 21 => some ⟨256, 8, 2⟩ | 22 => some ⟨256, 8, 2⟩
  | 29 => some ⟨256, 8, 1⟩ | 42 => some ⟨64, 2, 1⟩ | _ => none

/-- The types with a `Fmt` are exactly the eight MMVQ types. -/
def mmvqTypes : List Nat := [16, 17, 18, 20, 21, 22, 29, 42]

/-- `iq_mmvq` dispatches exactly the types that have a `Fmt`. -/
theorem fmt_defined_iff : ∀ t, t < 64 → ((fmt t).isSome = true ↔ t ∈ mmvqTypes) := by decide

/-- Every format's block is a whole number of q8_1 blocks (`qk % 32 = 0`). -/
theorem fmt_qk_mult32 : ∀ t ∈ mmvqTypes, ∀ f, fmt t = some f → f.qk % 32 = 0 := by decide

/-- A weight block spans `qk/32` q8_1 blocks: 8 for 256, 1 for IQ4_NL, 2 for Q2_0. -/
theorem fmt_q8_blocks :
    (fmt 16).map (·.qk / 32) = some 8 ∧ (fmt 20).map (·.qk / 32) = some 1 ∧
    (fmt 42).map (·.qk / 32) = some 2 := by decide

/-- Call `k` of a row: `(kbx, iqs) = (k / ipb, step * (k % ipb))`. -/
def call (f : Fmt) (k : Nat) : Nat × Nat := (k / f.ipb, f.step * (k % f.ipb))

/-- Different calls of a row address different `(block, part)` pairs (step > 0). -/
theorem call_injective (f : Fmt) (_hi : 0 < f.ipb) (hs : 0 < f.step) (k k' : Nat)
    (h : call f k = call f k') : k = k' := by
  simp only [call, Prod.mk.injEq] at h
  obtain ⟨h1, h2⟩ := h
  have h3 : k % f.ipb = k' % f.ipb := Nat.eq_of_mul_eq_mul_left hs h2
  rw [← Nat.div_add_mod k f.ipb, ← Nat.div_add_mod k' f.ipb, h1, h3]

/-- Every call stays inside the row's `nb` blocks when `k < nb * ipb`. -/
theorem call_block_lt (f : Fmt) (nb k : Nat) (h : k < nb * f.ipb) : (call f k).1 < nb := by
  simp only [call]; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h)

/-- For the 256-value step-2 formats, `bq8_1[iqs/2]` is the call's own q8_1 block, 0..7. -/
theorem step2_q8_block : ∀ m, m < 8 → (2 * m) / 2 = m ∧ (2 * m) / 2 < 256 / 32 := by decide

/-- For IQ1_M (step 1), `bq8_1[iqs]` ranges over the 8 q8_1 blocks. -/
theorem iq1m_q8_block : ∀ m, m < 8 → 1 * m < 256 / 32 := by decide

/-- IQ4_NL reads q8 ints `iqs+l` and `iqs+l+4`; with `iqs ∈ {0,2}` they cover the 8 ints once. -/
theorem iq4nl_q8_cover :
    tiles 8 ([0, 2].flatMap fun iqs => [0, 1].flatMap fun l => [iqs + l, iqs + l + 4]) := by decide

/-- IQ4_NL reads weight ints `iqs+l`; with `iqs ∈ {0,2}` they cover the 4 ints (16 bytes) once. -/
theorem iq4nl_w_cover : ([0, 2].flatMap fun iqs => [0, 1].map fun l => iqs + l) = List.range 4 := by decide

/-- Q2_0 (qk 64, step 1): call `iqs` reads q8_1 block `iqs`, covering both blocks. -/
theorem q2_0_q8_cover : (List.range 2).map (fun iqs => 1 * iqs) = List.range (64 / 32) := by decide

-- § the integer scale paths equal the dequantizers' scales

/-- IQ2_XXS: `aux32 >> 27 | 1 = 2 * (aux32 >> 28) + 1`, i.e. `8 * (0.5 + s) * 0.25`. -/
theorem iq2xxs_ls (aux : Nat) : (aux >>> 27 ||| 1) = 2 * (aux >>> 28) + 1 := by
  rw [or_one, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
  congr 2; rw [Nat.div_div_eq_div_mul]

/-- IQ2_XXS: the scale `ls` is odd. -/
theorem iq2xxs_ls_odd (aux : Nat) : (aux >>> 27 ||| 1) % 2 = 1 := by rw [iq2xxs_ls]; omega

/-- IQ2_XXS: for a 32-bit `aux32` the scale is at most 31. -/
theorem iq2xxs_ls_le (aux : Nat) (h : aux < 2^32) : (aux >>> 27 ||| 1) ≤ 31 := by
  rw [iq2xxs_ls, Nat.shiftRight_eq_div_pow]; omega

/-- IQ3_XXS: `(ls*s + s/2)/2 = ((2*ls+1)*s)/4`, the dequantizer's `(0.5 + ls) * 0.5`. -/
theorem iq3xxs_scale (ls s : Nat) : (ls * s + s / 2) / 2 = ((2 * ls + 1) * s) / 4 := by
  rw [Nat.add_mul, Nat.mul_assoc, Nat.one_mul]
  generalize ls * s = p; omega

/-- IQ3_XXS: the 4-bit scale `aux32 >> 28` is below 16. -/
theorem iq3xxs_ls_lt (aux : Nat) (h : aux < 2^32) : aux >>> 28 < 16 := by
  rw [Nat.shiftRight_eq_div_pow]; omega

/-- IQ2_XS / IQ2_S: `(s0*l0 + s1*l1 + (s0+s1)/2)/4 = ((2l0+1)s0 + (2l1+1)s1)/8`. -/
theorem iq2xs_scale (s0 s1 l0 l1 : Nat) :
    (s0 * l0 + s1 * l1 + (s0 + s1) / 2) / 4 = ((2 * l0 + 1) * s0 + (2 * l1 + 1) * s1) / 8 := by
  rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc, Nat.one_mul, Nat.one_mul,
    Nat.mul_comm l0 s0, Nat.mul_comm l1 s1]
  generalize s0 * l0 = p; generalize s1 * l1 = q; omega

/-- IQ2_XS / IQ2_S: a scale nibble `scales & 0x0F`, `scales >> 4` of a byte is below 16. -/
theorem nibbles (b : Nat) (h : b < 256) : b % 16 < 16 ∧ b / 16 < 16 ∧ b % 16 + 16 * (b / 16) = b := by
  omega

/-- IQ3_S: the multiplier `1 + 2*nibble` is odd and at most 31. -/
theorem iq3s_mult (n : Nat) (h : n < 16) : (1 + 2 * n) % 2 = 1 ∧ 1 + 2 * n ≤ 31 := by omega

/-- IQ1_M: the sub-block scales `2*(tmp & 7) + 1` are odd, 1..15. -/
theorem iq1m_sc (tmp : Nat) : (2 * (tmp % 8) + 1) % 2 = 1 ∧ 2 * (tmp % 8) + 1 ≤ 15 := by omega

/-- IQ1_M: `(sc[1] >> 8) & 0xF0` keeps the top nibble of a 16-bit word at nibble 1. -/
theorem iq1m_nib1 : ∀ y, y < 256 → y &&& 0xF0 = (y / 16) * 16 := by decide

/-- IQ1_M: the delta flag `qhl & 0x08` is 0 or 8, selecting `-1 + Δ` or `-1 - Δ`. -/
theorem iq1m_delta_flag : ∀ q, q < 256 → (q &&& 8 = 0 ∨ q &&& 8 = 8) := by decide

-- § warp reduction and row mapping

/-- `warp_sum`'s xor partners stay inside the warp. -/
theorem xor_lane_closed : ∀ l, l < 32 → ∀ m, m < 32 → l ^^^ m < 32 := by decide

/-- The butterfly offsets 16, 8, 4, 2, 1 xor-combine to every lane offset 0..31. -/
theorem butterfly_offsets : ∀ d, d < 32 →
    d = (d &&& 16) ^^^ (d &&& 8) ^^^ (d &&& 4) ^^^ (d &&& 2) ^^^ (d &&& 1) := by decide

/-- `row_dot`: call `k` is taken by lane `k % 32` in iteration `k / 32` — exactly once. -/
theorem lane_stride (k : Nat) : k = k % 32 + 32 * (k / 32) ∧ k % 32 < 32 := by omega

/-- `mmvq_kernel`: `row = blockIdx.x*4 + threadIdx.y` with grid `(n_out+3)/4` reaches every row. -/
theorem mmvq_rows (n_out row : Nat) (h : row < n_out) :
    row / 4 < (n_out + 3) / 4 ∧ row = (row / 4) * 4 + row % 4 ∧ row % 4 < 4 := by omega

/-- `mmvq_kernel`: outputs `y[c*n_out + row]` of distinct (column, row) never collide. -/
theorem mmvq_out_injective (n_out c c' r r' : Nat) (hr : r < n_out) (hr' : r' < n_out)
    (h : c * n_out + r = c' * n_out + r') : c = c' ∧ r = r' := by
  have h1 : (c * n_out + r) / n_out = c := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
  have h2 : (c' * n_out + r') / n_out = c' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr', Nat.zero_add]
  have hc : c = c' := by rw [← h1, ← h2, h]
  subst hc; omega

-- § grouped native experts

/-- `NativeExpertLayout`, as `native_expert_layout` fills it. -/
structure Layout where
  n_embd : Nat
  n_ff : Nat
  gu_row : Nat
  d_row : Nat

/-- `up_off = n_ff * gu_row`. -/
def Layout.up_off (L : Layout) : Nat := L.n_ff * L.gu_row
/-- `down_off = 2 * up_off`. -/
def Layout.down_off (L : Layout) : Nat := 2 * L.up_off
/-- `bytes = down_off + n_embd * d_row`. -/
def Layout.bytes (L : Layout) : Nat := L.down_off + L.n_embd * L.d_row

/-- Gate row `r < n_ff` lies inside `[0, up_off)`. -/
theorem gate_row_in (L : Layout) (r : Nat) (hr : r < L.n_ff) :
    r * L.gu_row + L.gu_row ≤ L.up_off := by
  simp only [Layout.up_off]; rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hr

/-- Up row `r < n_ff`, at `up_off + r*gu_row`, lies inside `[up_off, down_off)`. -/
theorem up_row_in (L : Layout) (r : Nat) (hr : r < L.n_ff) :
    L.up_off ≤ L.up_off + r * L.gu_row ∧ L.up_off + r * L.gu_row + L.gu_row ≤ L.down_off := by
  have := gate_row_in L r hr; simp only [Layout.down_off]; omega

/-- Down row `r < n_embd` lies inside `[down_off, bytes)`. -/
theorem down_row_in (L : Layout) (r : Nat) (hr : r < L.n_embd) :
    L.down_off + r * L.d_row + L.d_row ≤ L.bytes := by
  simp only [Layout.bytes]
  have : r * L.d_row + L.d_row ≤ L.n_embd * L.d_row := by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hr
  omega

/-- `native_gu_kernel`: row `< 2*n_ff` is an up row iff `row ≥ n_ff`, and `r < n_ff` either way. -/
theorem gu_row_split (n_ff row : Nat) (h : row < 2 * n_ff) :
    (if row ≥ n_ff then row - n_ff else row) < n_ff := by split <;> omega

/-- `native_gu_kernel`: grid `(2*n_ff + 7)/8` blocks of 8 warps covers all `2*n_ff` rows. -/
theorem gu_grid (n_ff row : Nat) (h : row < 2 * n_ff) : row / 8 < (2 * n_ff + 8 - 1) / 8 := by omega

/-- `native_down_kernel`: grid `(n_embd + 7)/8` covers all output rows. -/
theorem down_grid (n_embd r : Nat) (h : r < n_embd) : r / 8 < (n_embd + 7) / 8 := by omega

/-- Round up to 256: `(f + 255) & ~255`. -/
def align256 (f : Nat) : Nat := (f + 255) / 256 * 256

/-- `align256` is the source's mask expression for 64-bit sizes. -/
theorem align256_eq_mask (f : Nat) (h : f + 255 < 2^64) : (f + 255) &&& (2^64 - 256) = align256 f :=
  and_not255 _ h

/-- An aligned region is large enough, a multiple of 256, and wastes under 256 bytes. -/
theorem align256_props (f : Nat) : f ≤ align256 f ∧ align256 f % 256 = 0 ∧ align256 f < f + 256 := by
  simp only [align256]; omega

/-- `native_expert_scratch_bytes`: `gate | up | h | hq`, each 256-aligned. -/
def scratchBytes (cap n_ff q8 : Nat) : Nat :=
  3 * align256 (cap * n_ff * 4) + align256 (cap * (n_ff / 32) * q8)

/-- `native_expert_grouped`: `up` at `fa`, `h` at `2fa`, `hq` at `3fa` are disjoint and inside the scratch. -/
theorem scratch_carve (cap n_ff q8 : Nat) :
    let fa := align256 (cap * n_ff * 4)
    cap * n_ff * 4 ≤ fa ∧ fa + fa = 2 * fa ∧ 3 * fa + cap * (n_ff / 32) * q8 ≤ scratchBytes cap n_ff q8 := by
  simp only [scratchBytes]
  have := align256_props (cap * n_ff * 4); have := align256_props (cap * (n_ff / 32) * q8)
  omega

/-- The grouped gate/up types (`native_gu_kernel` switch). -/
def guTypes : List Nat := [16, 17, 18, 21, 22, 29, 42]
/-- The grouped down types (`native_down_kernel` switch). -/
def downTypes : List Nat := [20, 42]

/-- Every grouped type has a `Fmt`, i.e. is an MMVQ type. -/
theorem grouped_types_have_fmt : (∀ t ∈ guTypes, t ∈ mmvqTypes) ∧ (∀ t ∈ downTypes, t ∈ mmvqTypes) := by
  decide

/-- `native_down_kernel`: entry `e` writes `out[ent_dst[e]*n_embd + r]`; for `r < n_embd`
distinct destinations or rows never collide. -/
theorem down_out_injective (n_embd d d' r r' : Nat) (hr : r < n_embd) (hr' : r' < n_embd)
    (h : d * n_embd + r = d' * n_embd + r') : d = d' ∧ r = r' :=
  mmvq_out_injective n_embd d d' r r' hr hr' h

-- § q8_1 quantization

/-- `quantize_q8_1_kernel`: element `i` goes to block `i/32`, slot `i%32`. -/
theorem q8Index (i : Nat) : i = 32 * (i / 32) + i % 32 ∧ i % 32 < 32 := by omega

/-- Exactly the slot-0 thread of each 32-block writes `ds`. -/
theorem q8_ds_writer (i j : Nat) (hi : i % 32 = 0) (hj : j % 32 = 0) (h : i / 32 = j / 32) : i = j := by
  omega

/-- A 32-thread butterfly (offsets 16..1) never leaves its aligned 32-block, so `amax`/`sum`
are per q8_1 block. -/
theorem q8_block_closed (i o : Nat) (ho : o < 32) : (32 * (i / 32) + ((i % 32) ^^^ o)) / 32 = i / 32 := by
  have := xor_lane_closed (i % 32) (Nat.mod_lt _ (by decide)) o ho
  omega

-- § dequantizers

/-- `dq_iq2_*`/`dq_iq3_*`: thread `tid < 32` writes 8 values at `32*(tid%8) + 8*(tid/8)`, and the
32 threads tile the 256-value superblock exactly once. -/
theorem dq_iq_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 8).map fun j => 32 * (tid % 8) + 8 * (tid / 8) + j) := by
  decide

/-- `dq_iq4_nl` / `dq_iq4_xs`: positions `32*ib + 4*il + j` and `+16` tile the superblock once. -/
theorem dq_iq4_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 4).flatMap fun j =>
      [32 * (tid % 8) + 4 * (tid / 8) + j, 32 * (tid % 8) + 4 * (tid / 8) + j + 16]) := by decide

/-- IQ4: the low and high nibble of a byte index the 16-entry codebook and rebuild the byte. -/
theorem iq4_nibbles (q : Nat) (h : q < 256) : q &&& 0xF < 16 ∧ q >>> 4 < 16 ∧ (q &&& 0xF) + 16 * (q >>> 4) = q := by
  rw [show (0xF : Nat) = 2^4 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]; omega

/-- `kvalues_iq4nl` (ggml-common.h). -/
def kvaluesIq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The non-linear codebook has 16 strictly increasing entries in `[-127, 113]`. -/
theorem kvalues_sorted : kvaluesIq4nl.length = 16 ∧ kvaluesIq4nl.Pairwise (· < ·) ∧
    ∀ v ∈ kvaluesIq4nl, -127 ≤ v ∧ v ≤ 113 := by decide

/-- `dq_q2_0`: thread `tid` writes `b*64 + part*8 + j` (b = tid/8, part = tid%8); the 32 threads
tile the 4 blocks of 64 exactly once. -/
theorem dq_q2_0_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 8).map fun j => (tid / 8) * 64 + (tid % 8) * 8 + j) := by
  decide

/-- `dq_q2_0`: value `i` of a block is the 2-bit field `(qs[i/4] >> 2*(i%4)) & 3`, decoded as `code - 1`. -/
def q2Code (qs : Nat → Nat) (i : Nat) : Int := (((qs (i / 4)) >>> ((i % 4) * 2)) % 4 : Nat) - 1

/-- Q2_0 decodes to one of `{-1, 0, 1, 2}` (times `d`). -/
theorem q2_code_range (qs : Nat → Nat) (i : Nat) : -1 ≤ q2Code qs i ∧ q2Code qs i ≤ 2 := by
  simp only [q2Code]; have := Nat.mod_lt ((qs (i / 4)) >>> ((i % 4) * 2)) (by decide : 0 < 4); omega

/-- `& 3` is `% 4`, so `q2Code` is the source's mask expression. -/
theorem and3_eq_mod4 (x : Nat) : x &&& 3 = x % 4 := Nat.and_two_pow_sub_one_eq_mod x 2

/-- The four fields of a Q2_0 byte are disjoint and rebuild the byte. -/
theorem q2_byte_fields (b : Nat) (h : b < 256) :
    b % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b := by omega

/-- `dq_q3_k`: the 64 logical threads folded onto 32 (`tt = tid, tid+32`) each run exactly once. -/
theorem q3k_fold : tiles 64 ((List.range 32).flatMap fun tid =>
    (List.range 2).map fun r => tid + 32 * r) := by decide

/-- `dq_q3_k`: the 64 logical threads write `128n + 32j + l0 .. +3` and tile the 256 values once. -/
theorem q3k_tiling : tiles 256 ((List.range 64).flatMap fun tt =>
    let r := tt / 4; let t2 := r / 2; let is0 := r % 2
    let l0 := 16 * is0 + 4 * (tt % 4); let n := t2 / 4; let j := t2 - 4 * n
    (List.range 4).map fun l => 128 * n + 32 * j + l0 + l) := by decide

/-- `dequant_gu_kernel`: superblock `i = r*per_row + c` of gate (parity 0) / up (parity 1) goes to
interleaved row `2r + parity`, and the destinations never collide. -/
theorem gu_interleave_injective (per_row r r' c c' p p' : Nat) (hc : c < per_row) (hc' : c' < per_row)
    (hp : p < 2) (hp' : p' < 2)
    (h : (2 * r + p) * per_row + c = (2 * r' + p') * per_row + c') : r = r' ∧ p = p' ∧ c = c' := by
  obtain ⟨h1, h2⟩ := mmvq_out_injective per_row (2 * r + p) (2 * r' + p') c c' hc hc' h
  omega

/-- The dequantizable types (`is_iq`). -/
def iqTypes : List Nat := [16, 17, 18, 20, 21, 22, 23, 29, 42, 11]

/-- MMVQ supports a subset of `is_iq`; IQ4_XS (23) and Q3_K (11) are dequant-only. -/
theorem mmvq_subset : (∀ t ∈ mmvqTypes, t ∈ iqTypes) ∧ 23 ∉ mmvqTypes ∧ 11 ∉ mmvqTypes ∧
    23 ∈ iqTypes ∧ 11 ∈ iqTypes := by decide

/-- `iq_row_bytes`: values per block of each type (256 except IQ4_NL 32 and Q2_0 64), 0 = unsupported. -/
def rowQk : Nat → Nat
  | 20 => 32 | 42 => 64 | t => if t ∈ iqTypes then 256 else 0

/-- `iq_row_bytes` is non-zero exactly on `is_iq` types (for whole blocks, positive block size). -/
theorem row_qk_pos_iff : ∀ t, t < 64 → (0 < rowQk t ↔ t ∈ iqTypes) := by decide

/-- `iq_dequant_*` / `iq_embed_rows` require `n % 256 = 0`, so each grid block is one superblock. -/
theorem dequant_grid (n : Nat) (h : n % 256 = 0) : (n / 256) * 256 = n := by omega

/-- `embed_rows_kernel`: superblock `b` of token `t` goes to `t*n_embd + 256*b`, inside row `t`. -/
theorem embed_dst (n_embd t b : Nat) (h : n_embd % 256 = 0) (hb : b < n_embd / 256) :
    t * n_embd + b * 256 + 256 ≤ (t + 1) * n_embd := by
  rw [Nat.succ_mul]; have : b * 256 + 256 ≤ n_embd := by omega
  omega

end IqQuantizedDotProducts

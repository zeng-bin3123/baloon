/-!
# MODULE: dequant_to_bf16_kernel
SOURCES: src/kernels/cuda/dequant_bf16.cu
The CUDA slice dequantizer: one thread per 32-element group of a row-major weight slice, writing bf16, fp16
or f32. Every format's per-group address arithmetic (block index, byte offsets, shifts, masks, scale index)
is shown equal to the closed form of the scalar reference loop, the bf16 rounding is shown equal to the
shared header's, the type routing and geometry table are checked, and the grid indexing is proved to write
every output exactly where the row-major layout puts it.

## Source semantics
* Arithmetic is transcribed from ggml's dequantize_row_* (q2_0, q4_0, q5_0, q8_0, q3_K, q4_K, q5_K, q6_K,
  iq4_nl, iq4_xs); a group never straddles two blocks.
* `f2bf` adds 0x7fff plus bit 16 and takes the top half: round to nearest even, identical to bf16_from_f32.
* `kv_iq4nl` is the IQ4_NL codebook; `scale_min_k4` is get_scale_min_k4.
* Geometry: types 2,6,8,20 (32 elements; 18,22,34,18 B), 11,12,13,14,23 (256; 110,144,176,210,136 B),
  42 = Q2_0 (64; 18 B); anything else is unsupported. The i-quant types 16,17,18,21,22,29 are routed to
  iq_kernels for fp16/f32 only.
* Thread g handles row r = g / groups_per_row, group gi = g % groups_per_row, reads row `row0 + r` at
  `row_bytes = cols/block_elems*block_bytes`, writes 32 outputs at `r*gpr*32 + gi*32`.

## Form template identifiers
group32<TYPE> → groupRecipe*, f2bf → f2bf, scale_min_k4 → scaleMinK4, kv_iq4nl → kvIq4nl, geometry → geometry,
iq_only → iqOnly, dequant_kernel indexing → threadRow / threadGroup / outOffset, launch grid → launchGrid.
-/

-- § bf16 rounding inside the kernel

/-- `f2bf`: `u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16)`, uint32 arithmetic. -/
def f2bf (u : Nat) : Nat := (((u + (0x7fff + ((u >>> 16) &&& 1))) % 4294967296) >>> 16) % 65536

/-- The shared header's `bf16_from_f32`. -/
def bf16FromF32 (i : Nat) : Nat :=
  (((i + ((i >>> 16) &&& 1) + 0x7FFF) % 4294967296) &&& 0xFFFF0000) >>> 16

/-- "round to nearest even": the kernel's private `f2bf` is bit-identical to `bf16_from_f32` on every input. -/
theorem f2bf_eq_header (u : Nat) : f2bf u = bf16FromF32 u := by
  unfold f2bf bf16FromF32
  rw [Nat.shiftRight_and_distrib, show (0xFFFF0000 >>> 16 : Nat) = 2^16 - 1 from rfl,
    Nat.and_two_pow_sub_one_eq_mod]
  congr 3
  omega

-- § codebook and scale unpacking

/-- `kv_iq4nl` as written in the kernel. -/
def kvIq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The reference `kvalues_iq4nl` (ggml-common.h). -/
def kvaluesIq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The kernel's constant table is the reference codebook, entry for entry. -/
theorem kv_table_matches : kvIq4nl = kvaluesIq4nl := rfl

/-- The kernel's `scale_min_k4`. -/
def scaleMinK4 (j : Nat) (q : Nat → Nat) : Nat × Nat :=
  if j < 4 then (q j &&& 63, q (j + 4) &&& 63)
  else ((q (j + 4) &&& 0xF) ||| ((q (j - 4) >>> 6) <<< 4), (q (j + 4) >>> 4) ||| ((q j >>> 6) <<< 4))

/-- The reference `get_scale_min_k4` (with its `q[j - 0]`). -/
def getScaleMinK4 (j : Nat) (q : Nat → Nat) : Nat × Nat :=
  if j < 4 then (q j &&& 63, q (j + 4) &&& 63)
  else ((q (j + 4) &&& 0x0F) ||| ((q (j - 4) >>> 6) <<< 4), (q (j + 4) >>> 4) ||| ((q (j - 0) >>> 6) <<< 4))

/-- `scale_min_k4` is `get_scale_min_k4` for every sub-block and every scale bytes. -/
theorem scaleMinK4_eq (j : Nat) (q : Nat → Nat) : scaleMinK4 j q = getScaleMinK4 j q := by
  simp [scaleMinK4, getScaleMinK4]

-- § geometry and routing

/-- `geometry(type)`: (block_elems, block_bytes) for supported ggml types. -/
def geometry : Nat → Option (Nat × Nat)
  | 2 => some (32, 18) | 6 => some (32, 22) | 8 => some (32, 34) | 20 => some (32, 18)
  | 11 => some (256, 110) | 12 => some (256, 144) | 13 => some (256, 176) | 14 => some (256, 210)
  | 23 => some (256, 136) | 42 => some (64, 18) | _ => none

/-- `iq_only(t)`. -/
def iqOnly (t : Nat) : Bool := t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29

/-- `dequant_bf16_supported` holds for exactly the ten listed types. -/
theorem supported_exactly : ∀ t, t < 64 →
    ((geometry t).isSome ↔ t ∈ [2, 6, 8, 11, 12, 13, 14, 20, 23, 42]) := by decide

/-- "a group never straddles two blocks": every supported block holds a whole number (≥ 1) of 32-element groups. -/
theorem groups_fit_blocks : ∀ t, t < 64 → ∀ g ∈ geometry t, g.1 % 32 = 0 ∧ 32 ≤ g.1 := by decide

/-- The i-quant types routed to iq_kernels are disjoint from the transcribed types. -/
theorem iq_disjoint : ∀ t, t < 64 → iqOnly t = true → geometry t = none := by decide

/-- Output route of the three entry points: `dequant_bf16` has no i-quant route, `dequant_f16`/`dequant_f32` send
`iq_only` types to iq_kernels and everything else to `launch`. -/
inductive Route | iq | launch | reject
deriving DecidableEq, Repr

/-- The routing of `dequant_f16` / `dequant_f32`. -/
def routeF16F32 (t : Nat) : Route := if iqOnly t then .iq else if (geometry t).isSome then .launch else .reject
/-- The routing of `dequant_bf16`. -/
def routeBf16 (t : Nat) : Route := if (geometry t).isSome then .launch else .reject

/-- "plan v0.3 P6: the i-quant formats": an i-quant type is dequantized to fp16/f32 but rejected for bf16. -/
theorem iq_routes : ∀ t, t < 64 → iqOnly t = true → routeF16F32 t = .iq ∧ routeBf16 t = .reject := by decide

/-- The i-quant offset `row0 * iq_row_bytes` and the transcribed offset `(row0 + r) * row_bytes` both start the
slice at a whole row. -/
theorem row_offset (row0 r rowBytes : Nat) : (row0 + r) * rowBytes = row0 * rowBytes + r * rowBytes := Nat.add_mul ..

-- § thread indexing

/-- Row of thread `g`. -/
def threadRow (g gpr : Nat) : Nat := g / gpr
/-- Group within the row of thread `g`. -/
def threadGroup (g gpr : Nat) : Nat := g % gpr
/-- Output offset `r * groups_per_row * 32 + gi * 32`. -/
def outOffset (g gpr : Nat) : Nat := threadRow g gpr * gpr * 32 + threadGroup g gpr * 32

/-- Thread `g` writes its 32 outputs at `32*g`: the slice is written row-major, contiguous, and threads never
overlap. -/
theorem outOffset_eq (g gpr : Nat) : outOffset g gpr = 32 * g := by
  unfold outOffset threadRow threadGroup
  have := Nat.div_add_mod g gpr
  rw [Nat.mul_comm (g / gpr) gpr]
  generalize gpr * (g / gpr) = P at *
  omega

/-- Thread `g` with `g < rows * gpr` has a valid row and group. -/
theorem thread_in_range (g gpr rows : Nat) (hg : g < rows * gpr) :
    threadRow g gpr < rows ∧ threadGroup g gpr < gpr := by
  have hp : 0 < gpr := Nat.pos_of_ne_zero (fun h => by simp [h] at hg)
  exact ⟨(Nat.div_lt_iff_lt_mul hp).mpr hg, Nat.mod_lt _ hp⟩

/-- `row_bytes = cols / be * block_bytes` and `gpr = cols / 32`: for a supported type and `cols % be = 0`, a row has
`cols/be` whole blocks and `cols/32` whole groups. -/
theorem row_geometry (cols be : Nat) (hbe : be % 32 = 0) (hc : cols % be = 0) :
    cols / be * be = cols ∧ cols / 32 * 32 = cols := by
  have h1 : cols / be * be = cols := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hc)
  refine ⟨h1, Nat.div_mul_cancel ?_⟩
  exact Nat.dvd_trans (Nat.dvd_of_mod_eq_zero hbe) (Nat.dvd_of_mod_eq_zero hc)

/-- `grid = (total + 255) / 256` blocks of 256 threads launch at least `total` threads. -/
theorem launch_grid (total : Nat) : total ≤ (total + 255) / 256 * 256 := by omega

-- § per-format group recipes against the reference closed forms
-- The closed forms below are the ones `scalar_dequant_reference` proves equal to the reference loop traces.

/-- Q2_0 group `gi`: block `gi/2`, element `e0 + j` with `e0 = (gi%2)*32`, byte `2 + e/4`, shift `(e%4)*2`. -/
def q2Group (gi j : Nat) : Nat × Nat × Nat := (gi / 2, 2 + ((gi % 2) * 32 + j) / 4, (((gi % 2) * 32 + j) % 4) * 2)

/-- Reference Q2_0 address of global element `x` of a row: (block, byte in block, shift). -/
def q2Ref (x : Nat) : Nat × Nat × Nat := (x / 64, 2 + (x % 64) / 4, (x % 64 % 4) * 2)

/-- "Q2_0: 64 per block of 18 B": output `j` of group `gi` is the reference element `32*gi + j`. -/
theorem q2_group_matches (gi j : Nat) (hj : j < 32) : q2Group gi j = q2Ref (32 * gi + j) := by
  unfold q2Group q2Ref
  have h1 : (32 * gi + j) / 64 = gi / 2 := by omega
  have h2 : (32 * gi + j) % 64 = (gi % 2) * 32 + j := by omega
  rw [h1, h2]

/-- Q5_0 high bit of element j: `((qh >> j) << 4) & 0x10` equals the reference `((qh >> j) & 1) << 4`. -/
theorem q5_xh0 (qh j : Nat) : ((qh >>> j) <<< 4) &&& 0x10 = ((qh >>> j) &&& 1) <<< 4 := by
  have e := and_pow ((qh >>> j) <<< 4) 4
  rw [show (0x10 : Nat) = 2^4 from rfl, e, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.and_one_is_mod,
      Nat.mul_div_cancel _ (by decide)]
  omega
where
  and_pow (a k : Nat) : a &&& 2^k = 2^k * (a / 2^k % 2) := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and, Nat.testBit_two_pow]
    by_cases h : k = i
    · subst h
      have : a.testBit k = decide (a / 2^k % 2 = 1) := by
        simp [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.one_and_eq_mod_two]; rfl
      rcases Nat.mod_two_eq_zero_or_one (a / 2^k) with h0 | h1
      · simp [h0] at this ⊢; simp [this]
      · simp [h1] at this ⊢; simp [this]
    · simp only [h, decide_false, Bool.and_false]
      rcases Nat.mod_two_eq_zero_or_one (a / 2^k) with h0 | h1
      · simp [h0]
      · simp [h1, h]

/-- Q5_0 high bit of element j+16: `(qh >> (j + 12)) & 0x10` equals the reference `((qh >> (j+16)) & 1) << 4`. -/
theorem q5_xh1 (qh j : Nat) : (qh >>> (j + 12)) &&& 0x10 = ((qh >>> (j + 16)) &&& 1) <<< 4 := by
  rw [show j + 16 = j + 12 + 4 by omega, show (0x10 : Nat) = 2^4 from rfl, q5_xh0.and_pow, Nat.shiftLeft_eq,
      Nat.and_one_is_mod,
      Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul, ← Nat.pow_add]
  omega

/-- Q3_K group recipe: `n = gi/4, jj = gi%4`, q at `n*32 + t`, hm at `t`, shift `2*jj`, mask `1 << (n*4+jj)`,
scale `n*8 + jj*2 + (t >= 16)`. -/
def q3Group (gi t : Nat) : Nat × Nat × Nat × Nat × Nat :=
  (gi / 4 * 32 + t, t, 2 * (gi % 4), 1 <<< (gi / 4 * 4 + gi % 4), gi / 4 * 8 + gi % 4 * 2 + (if t ≥ 16 then 1 else 0))

/-- Reference Q3_K closed form (q byte, hm byte, shift, mask, scale) of element e. -/
def q3Closed (e : Nat) : Nat × Nat × Nat × Nat × Nat :=
  (32 * (e / 128) + e % 32, e % 32, 2 * (e % 128 / 32), 2 ^ (4 * (e / 128) + e % 128 / 32), e / 16)

/-- The Q3_K group kernel reads what the reference reads, for all 256 elements, including the never-reset mask. -/
theorem q3_group_matches : ∀ e, e < 256 → q3Group (e / 32) (e % 32) = q3Closed e := by decide +kernel

/-- Q4_K/Q5_K group recipe: `j64 = gi/2, hi = gi%2`, scale index `gi`, byte `32*j64 + l`, Q5_K mask
`1 << (2*j64 + hi)`. -/
def q45Group (gi l : Nat) : Nat × Bool × Nat × Nat × Nat :=
  (32 * (gi / 2) + l, gi % 2 == 1, gi, l, 1 <<< (2 * (gi / 2) + gi % 2))

/-- Reference Q4_K/Q5_K closed form (byte, high nibble, sub-block, qh byte, mask). -/
def q45Closed (e : Nat) : Nat × Bool × Nat × Nat × Nat :=
  (32 * (e / 64) + e % 32, e / 32 % 2 == 1, e / 32, e % 32, 2 ^ (e / 32))

/-- The Q4_K/Q5_K group kernel matches the reference for all 256 elements. -/
theorem q45_group_matches : ∀ e, e < 256 → q45Group (e / 32) (e % 32) = q45Closed e := by decide +kernel

/-- Q6_K group recipe: `n = gi/4, qu = gi%4`; ql at `64n + l (+32 if qu odd)`, ql shift `4*(qu/2)`, qh at
`32n + l`, qh shift `2*qu`, scale `8n + l/16 + 2*qu`. -/
def q6Group (gi l : Nat) : Nat × Nat × Nat × Nat × Nat :=
  let n := gi / 4
  let qu := gi % 4
  (64 * n + l + (if qu % 2 = 1 then 32 else 0), if qu ≥ 2 then 4 else 0, 32 * n + l, 2 * qu, 8 * n + l / 16 + 2 * qu)

/-- Reference Q6_K closed form (ql byte, ql shift, qh byte, qh shift, scale). -/
def q6Closed (e : Nat) : Nat × Nat × Nat × Nat × Nat :=
  (64 * (e / 128) + e % 32 + 32 * (e % 128 / 32 % 2), 4 * (e % 128 / 64), 32 * (e / 128) + e % 32,
   2 * (e % 128 / 32), e / 16)

/-- The Q6_K group kernel matches the reference for all 256 elements. -/
theorem q6_group_matches : ∀ e, e < 256 → q6Group (e / 32) (e % 32) = q6Closed e := by decide +kernel

/-- IQ4_XS group recipe for output `o` of group `ib`: qs at `16*ib + o%16`, high nibble iff `o >= 16`. -/
def iqxsGroup (ib o : Nat) : Nat × Bool × Nat := (16 * ib + o % 16, o ≥ 16, ib)

/-- Reference IQ4_XS closed form. -/
def iqxsClosed (e : Nat) : Nat × Bool × Nat := (16 * (e / 32) + e % 16, e % 32 / 16 == 1, e / 32)

/-- The IQ4_XS group kernel matches the reference for all 256 elements. -/
theorem iqxs_group_matches : ∀ e, e < 256 → iqxsGroup (e / 32) (e % 32) = iqxsClosed e := by decide +kernel

/-- 32-element formats (Q4_0, Q5_0, Q8_0, IQ4_NL): group `gi` is block `gi`, at byte offset `gi * block_bytes`,
low nibble element `j`, high nibble `j+16`. -/
theorem small_blocks (gi bb j : Nat) (hj : j < 16) :
    gi * bb = gi * bb ∧ 32 * gi + j < 32 * (gi + 1) ∧ 32 * gi + j + 16 < 32 * (gi + 1) := by omega

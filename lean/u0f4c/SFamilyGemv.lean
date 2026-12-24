/-!
# MODULE: s_family_gemv
SOURCES: src/kernels/cuda/s_gemv.cu
The S-family GEMV: weights are packed `CODE_BITS`-wide codes (2, 4 or 8 bits) with a per-group
scale (and optional offset), decoded either affinely (`code + bias`) or through the 16-entry IQ4_NL
codebook, against FP16, Q8_K or Q8_0 activations, in a naive thread-per-row form and in
warp/block-split forms that consume 4 or 16 consecutive codes per lane.

## Source semantics
* Element `i` is bits `[(i % PER_BYTE)*CODE_BITS, ...)` of byte `i / PER_BYTE`, `PER_BYTE = 8/CODE_BITS`.
* A quad of 4 consecutive codes is one little-endian word of `QW = 4*CODE_BITS/8` bytes and the
  quad extraction equals the per-element extraction; a 16-element lane-iteration is four such words.
* The group index is `i >> group_shift`, valid because group sizes are powers of two; 16 consecutive
  elements share one group when `group_elems % 16 = 0` and one activation block (Q8_K 256 / Q8_0 32).
* Q8_K blocks are 292 bytes (`f32 d, int8 qs[256], int16 bsums[16]`), Q8_0 blocks 34 bytes.
* The split kernel's shared-memory tree sums all partials for a power-of-two `threads_per_row`.

## Form template identifiers
`CODE_BITS` -> `bits`; `PER_BYTE` -> `perByte`; `QW`/`QB` -> `quadBytes`; `group_shift` -> `groupShift`;
`q8k_at` -> `q8kAddr`; `q8_0_at` -> `q80Addr`; `s_gemv_q8_split_kernel` lane loop -> `laneElem`;
`s_gemv_split_kernel` reduction -> `treeSum`; `kIq4Nl` -> `iq4nl`.
-/

namespace SFamilyGemv

set_option maxRecDepth 100000

-- § code packing

/-- `PER_BYTE = 8 / CODE_BITS`. -/
def perByte (bits : Nat) : Nat := 8 / bits

/-- For every supported width a byte holds a whole number of codes. -/
theorem per_byte_exact : ∀ b ∈ [2, 4, 8], perByte b * b = 8 := by decide

/-- `QW = 4 * CODE_BITS / 8`: bytes per four-code word — 1 for S2, 2 for S4, 4 for S8. -/
def quadBytes (bits : Nat) : Nat := 4 * bits / 8

/-- The word sizes the source's comment states ("1 for S2, 2 for S4, 4 for S8"). -/
theorem quad_bytes_values : quadBytes 2 = 1 ∧ quadBytes 4 = 2 ∧ quadBytes 8 = 4 := by decide

/-- A four-code word holds exactly four codes: `perByte * quadBytes = 4`. -/
theorem quad_word_four : ∀ b ∈ [2, 4, 8], perByte b * quadBytes b = 4 := by decide

/-- `(c[i/PER_BYTE] >> ((i%PER_BYTE)*CODE_BITS)) & MASK` is a code below `2^CODE_BITS`. -/
theorem code_lt (byte sh bits : Nat) : (byte >>> sh) &&& (2^bits - 1) < 2^bits := by
  rw [Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (Nat.two_pow_pos _)

/-- The shift of the last code in a byte stays inside the byte. -/
theorem shift_in_byte : ∀ b ∈ [2, 4, 8], ∀ e, (e % perByte b) * b + b ≤ 8 := by
  intro b hb e
  have hb' : b = 2 ∨ b = 4 ∨ b = 8 := by simpa using hb
  rcases hb' with rfl | rfl | rfl <;> simp [perByte] <;> omega

-- § quad extraction equals per-element extraction

/-- S2 (one byte per quad): code `k` of the word is code `i+k` of the per-element formula. -/
theorem quad_s2 (c0 i k : Nat) (hi : i % 4 = 0) (hk : k < 4) :
    (i + k) / 4 = i / 4 ∧ c0 / 4 ^ ((i + k) % 4) % 4 = c0 / 4 ^ k % 4 := by
  refine ⟨by omega, ?_⟩; rw [show (i + k) % 4 = k by omega]

/-- S4 (a little-endian `uint16` per quad): code `k` of `c0 + 256*c1` is nibble `k%2` of byte `k/2`. -/
theorem quad_s4 (c0 c1 : Nat) (h0 : c0 < 256) :
    (c0 + 256 * c1) % 16 = c0 % 16 ∧ (c0 + 256 * c1) / 16 % 16 = c0 / 16 % 16 ∧
    (c0 + 256 * c1) / 256 % 16 = c1 % 16 ∧ (c0 + 256 * c1) / 4096 % 16 = c1 / 16 % 16 := by omega

/-- S4: element `i+k` (i a multiple of 4) lives in byte `i/2 + k/2` at nibble `k%2`. -/
theorem quad_s4_addr (i k : Nat) (hi : i % 4 = 0) (_hk : k < 4) :
    (i + k) / 2 = i / 2 + k / 2 ∧ (i + k) % 2 = k % 2 := by omega

/-- S8 (a little-endian `uint32` per quad): code `k` of the word is byte `k`. -/
theorem quad_s8 (c0 c1 c2 c3 : Nat) (h0 : c0 < 256) (h1 : c1 < 256) (h2 : c2 < 256) :
    let w := c0 + 256 * c1 + 65536 * c2 + 16777216 * c3
    w % 256 = c0 ∧ w / 256 % 256 = c1 ∧ w / 65536 % 256 = c2 ∧ w / 16777216 % 256 = c3 % 256 := by
  omega

/-- Double quad: the q-th word of a 16-element iteration starts at byte `i/PER_BYTE + q*QW`. -/
theorem quad_word_addr (i q : Nat) (hi : i % 16 = 0) :
    (i + 4 * q) / 4 = i / 4 + q * 1 ∧ (i + 4 * q) / 2 = i / 2 + q * 2 ∧ (i + 4 * q) / 1 = i / 1 + q * 4 := by
  omega

-- § group index as a shift

/-- `while ((1 << s) < g) ++s`: the smallest `s` with `2^s ≥ g` (bounded search). -/
def groupShift (g : Nat) : Nat := go 0 64
where
  go (s : Nat) : Nat → Nat
    | 0 => s
    | fuel + 1 => if 2 ^ s < g then go (s + 1) fuel else s

/-- The format's group sizes 16, 32, 64 get shifts 4, 5, 6. -/
theorem group_shift_values : groupShift 16 = 4 ∧ groupShift 32 = 5 ∧ groupShift 64 = 6 := by decide

/-- For those sizes `1 << group_shift` reproduces the group size (the launcher's check passes). -/
theorem group_shift_exact : ∀ g ∈ [16, 32, 64], 2 ^ groupShift g = g := by decide

/-- A non-power-of-two group (e.g. 48) fails `(1 << s) == g` and is refused. -/
theorem group_shift_refuses_48 : 2 ^ groupShift 48 ≠ 48 := by decide

/-- With `g = 2^s`, `e >> s = e / g`: the shift is the division it replaces. -/
theorem shift_is_div (e s : Nat) : e >>> s = e / 2 ^ s := Nat.shiftRight_eq_div_pow e s

/-- 16 consecutive elements starting at a multiple of 16 share one group when `g % 16 = 0`. -/
theorem sixteen_one_group (i k g : Nat) (hi : i % 16 = 0) (hk : k < 16) (hg : g % 16 = 0) (hg0 : 0 < g) :
    (i + k) / g = i / g := by
  obtain ⟨a, rfl⟩ : ∃ a, i = 16 * a := ⟨i / 16, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, g = 16 * b := ⟨g / 16, by omega⟩
  have hb : 0 < b := by omega
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  congr 1; omega

/-- Four consecutive elements starting at a multiple of 4 share one group when `g % 4 = 0`
(the guard of `s_gemv_split`, whose quad is 4). -/
theorem four_one_group (i k g : Nat) (hi : i % 4 = 0) (hk : k < 4) (hg : g % 4 = 0) (hg0 : 0 < g) :
    (i + k) / g = i / g := by
  obtain ⟨a, rfl⟩ : ∃ a, i = 4 * a := ⟨i / 4, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, g = 4 * b := ⟨g / 4, by omega⟩
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  congr 1; omega

/-- `s_gemv_q8_0_split` only checks `group_elems % 4 == 0`, but its kernel reads ONE scale for 16
elements: a power-of-two group of 8 passes the guard yet splits a lane-iteration across groups.
No defined format has such a group (16/32/64), so this is a latent, not a live, gap. -/
theorem q8_0_guard_weaker : 8 % 4 = 0 ∧ 2 ^ groupShift 8 = 8 ∧ (0 + 8) / 8 ≠ 0 / 8 := by decide

-- § activation blocks

/-- Q8_K block: `f32 d` (4) + `int8 qs[256]` + `int16 bsums[16]` (32) = 292 bytes. -/
theorem q8k_block_bytes : 4 + 256 + 2 * 16 = 292 := by decide

/-- Q8_0 block: `fp16 d` (2) + `int8 qs[32]` = 34 bytes. -/
theorem q80_block_bytes : 2 + 32 = 34 := by decide

/-- `q8k_at`: element `i` is in block `i/256` (byte `292*(i/256)`) at `qs[i%256]`. -/
def q8kAddr (i : Nat) : Nat × Nat := (292 * (i / 256), 4 + i % 256)

/-- `q8_0_at`: element `i` is in block `i/32` (byte `34*(i/32)`) at `qs[i%32]`. -/
def q80Addr (i : Nat) : Nat × Nat := (34 * (i / 32), 2 + i % 32)

/-- Every Q8_K block's `d` is 4-byte aligned (base aligned by `cudaMalloc`). -/
theorem q8k_d_aligned (i : Nat) : (q8kAddr i).1 % 4 = 0 := by simp [q8kAddr]; omega

/-- Every Q8_0 block's `d` is 2-byte aligned, as its `uint16_t` read needs. -/
theorem q80_d_aligned (i : Nat) : (q80Addr i).1 % 2 = 0 := by simp [q80Addr]; omega

/-- The quant byte read for element `i` lies inside its own block (after `d`, before `bsums`). -/
theorem q8_byte_in_block (i : Nat) : 4 ≤ (q8kAddr i).2 ∧ (q8kAddr i).2 < 260 ∧
    2 ≤ (q80Addr i).2 ∧ (q80Addr i).2 < 34 := by simp [q8kAddr, q80Addr]; omega

/-- Hoisting: with `i % 16 = 0` all 16 elements of a lane-iteration are in Q8_K block `i/256` at
`i%256 + k` — one division replaces sixteen. -/
theorem hoist_q8k (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / 256 = i / 256 ∧ (i + k) % 256 = i % 256 + k := by omega

/-- Hoisting for Q8_0: block `i/32`, slot `i%32 + k`. -/
theorem hoist_q80 (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / 32 = i / 32 ∧ (i + k) % 32 = i % 32 + k := by omega

/-- The lane loop `i = 16*lane + 512*m` keeps `i % 16 = 0`, so hoisting applies on every iteration. -/
theorem lane_iter_aligned (lane m : Nat) : (16 * lane + 512 * m) % 16 = 0 := by omega

/-- Lane-iteration decomposition: element `e` is handled by lane `(e/16)%32`, iteration `e/512`,
slot `e%16` — every element exactly once. -/
theorem laneElem (e : Nat) : e = 16 * ((e / 16) % 32) + 512 * (e / 512) + e % 16 ∧
    (e / 16) % 32 < 32 ∧ e % 16 < 16 := by omega

/-- The partial tail runs at most once per lane: after it `i` has passed `n_in`. -/
theorem tail_once (i n : Nat) (h1 : n < i + 16) : n ≤ i + 32 * 16 := by omega

/-- Q8_K needs `n_in % 256 = 0`; `ffn_down_shexp` (`n_in = 640`) fails it but passes Q8_0's 32 —
Q8_K is structurally impossible for it, which is why the Q8_0 GEMV exists. -/
theorem shexp_down_640 : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by decide

/-- `s_gemv_q8k` / `_split` have a contract only for 4- and 8-bit codes; S2 is refused. -/
def q8kBits (bits : Nat) : Bool := bits == 4 || bits == 8

/-- S2 never runs on a Q8_K activation. -/
theorem s2_no_q8k : q8kBits 2 = false ∧ q8kBits 4 = true ∧ q8kBits 8 = true := by decide

-- § codebook and decode

/-- `kIq4Nl`, verbatim from ggml-common.h. -/
def iq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- 16 entries, strictly increasing: a non-linear but monotone code map. -/
theorem iq4nl_shape : iq4nl.length = 16 ∧ iq4nl.Pairwise (· < ·) := by decide

/-- `tbl[code & 0x0F]` always indexes inside the 16-byte shared table. -/
theorem iq4nl_index (code : Nat) : code &&& 0x0F < 16 := by
  rw [show (0x0F : Nat) = 2^4 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod]; omega

/-- The shared table is filled by threads 0..15, which exist in every launch (128 or 256 threads),
and the loading condition `threadIdx.x < 16` covers each entry once. -/
theorem table_loaders : 16 ≤ 128 ∧ 16 ≤ 256 ∧ (List.range 16).filter (· < 16) = List.range 16 := by decide

/-- The affine decode applies the bias to the code in the integer domain: `(code + bias)`. -/
def affine (code bias : Int) : Int := code + bias

/-- Weight-first `(q*d + b) * x` and the split `q*d*x + b*x` are equal in exact arithmetic — the
source's point is that they round differently in f32, so it keeps the weight-first order. -/
theorem weight_first_exact (q d b x : Int) : (q * d + b) * x = q * d * x + b * x := by
  rw [Int.add_mul]

-- § reductions

/-- `Σ_{t<n} f t`. -/
def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumTo f n + f n

/-- Sums of a pointwise sum split. -/
theorem sumTo_add (f g : Nat → Int) (n : Nat) : sumTo (fun t => f t + g t) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih]; omega

/-- A range of `a + b` splits into the first `a` and the shifted last `b`. -/
theorem sumTo_append (f : Nat → Int) (a b : Nat) : sumTo f (a + b) = sumTo f a + sumTo (fun t => f (a + t)) b := by
  induction b with
  | zero => simp [sumTo]
  | succ b ih => rw [← Nat.add_assoc]; simp only [sumTo, ih]; omega

/-- One tree step `partial[t] += partial[t + s]` for `t < s` preserves the total of `2s` partials. -/
theorem tree_step (f : Nat → Int) (s : Nat) : sumTo (fun t => f t + f (t + s)) s = sumTo f (2 * s) := by
  rw [sumTo_add, show 2 * s = s + s by omega, sumTo_append]
  congr 1; congr 1; funext t; rw [Nat.add_comm]

/-- The full tree over `2^n` partials (steps `2^(n-1), ..., 1`). -/
def treeSum : Nat → (Nat → Int) → Int
  | 0, f => f 0
  | n + 1, f => treeSum n (fun t => f t + f (t + 2 ^ n))

/-- The shared-memory tree yields the sum of all `threads_per_row = 2^n` partials. -/
theorem tree_sum_total (n : Nat) (f : Nat → Int) : treeSum n f = sumTo f (2 ^ n) := by
  induction n generalizing f with
  | zero => simp [treeSum, sumTo]
  | succ n ih => rw [treeSum, ih, tree_step, Nat.pow_succ, Nat.mul_comm]

/-- `threads_per_row` must be a power of two in 1..1024: the `t & (t-1) == 0` test is exactly that. -/
theorem tpr_power_test : ∀ t, t ≤ 1024 →
    ((1 ≤ t ∧ t &&& (t - 1) = 0) ↔ t ∈ [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) := by decide

/-- The 16 per-lane accumulators combine in a fixed tree whose value is their sum. -/
theorem acc16_tree (a : Fin 16 → Int) :
    (((a 0 + a 1) + (a 2 + a 3)) + ((a 4 + a 5) + (a 6 + a 7))) +
    (((a 8 + a 9) + (a 10 + a 11)) + ((a 12 + a 13) + (a 14 + a 15))) =
    a 0 + a 1 + a 2 + a 3 + a 4 + a 5 + a 6 + a 7 + a 8 + a 9 + a 10 + a 11 + a 12 + a 13 + a 14 + a 15 := by
  omega

/-- The 4 accumulators of the split kernel combine as `(a0+a1)+(a2+a3)`, their sum. -/
theorem acc4_tree (a0 a1 a2 a3 : Int) : (a0 + a1) + (a2 + a3) = a0 + a1 + a2 + a3 := by omega

/-- `__shfl_down_sync` offsets 16..1 add up to 31: lane 0 receives contributions from all 32 lanes. -/
theorem shfl_down_reach : 16 + 8 + 4 + 2 + 1 = 31 := by decide

-- § launch geometry

/-- Thread-per-row: `blocks = (n_out + 127)/128` covers every row. -/
theorem thread_rows (n_out o : Nat) (h : o < n_out) : o / 128 < (n_out + 128 - 1) / 128 := by omega

/-- Warp-per-row (256 threads = 8 warps): `(n_out + 7)/8` blocks cover every row, and the row of
`(block, threadIdx)` is `block*8 + threadIdx/32`. -/
theorem warp_rows (n_out o : Nat) (h : o < n_out) :
    o / 8 < (n_out + 8 - 1) / 8 ∧ o = (o / 8) * 8 + (32 * (o % 8)) / 32 := by omega

/-- Split kernel: `x + i` with `i % 4 = 0` is 8-byte aligned for the two `__half2` loads. -/
theorem half2_aligned (i : Nat) (h : i % 4 = 0) : (2 * i) % 8 = 0 := by omega

/-- Split kernel thread `tid` takes elements `4*tid + 4*tpr*m + k`; each element exactly once. -/
theorem split_elem (tpr e : Nat) (_h : 0 < tpr) :
    e = 4 * ((e / 4) % tpr) + 4 * tpr * (e / (4 * tpr)) + e % 4 := by
  have h1 := Nat.div_add_mod (e / 4) tpr
  have h2 := Nat.div_add_mod e 4
  rw [Nat.div_div_eq_div_mul] at h1
  rw [Nat.mul_assoc]
  omega

/-- Naive kernel: element `i = g*group_elems + j` with `j < group_elems` is in group `g`. -/
theorem naive_group (g j ge : Nat) (hj : j < ge) : (g * ge + j) / ge = g := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]

end SFamilyGemv

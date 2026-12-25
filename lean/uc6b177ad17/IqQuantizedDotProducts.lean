/-!
# MODULE: iq_quantized_dot_products
SOURCES: src/kernels/cuda/iq_kernels.cu
Port: IQ/legacy quantized kernels — q8_1, vec_dot, MMVQ, native-expert, dequantizers.
-/

namespace IqQuantizedDotProducts

set_option maxRecDepth 100000

-- § bit helpers

def ins : Nat → List Nat → List Nat := fun x l =>
  match l with
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: ins x ys

def isort : List Nat → List Nat := fun l =>
  match l with
  | [] => []
  | x :: xs => ins x (isort xs)

abbrev tiles : Nat → List Nat → Prop := fun n l =>
  List.range n = isort l

theorem or_one (y : Nat) : (y ||| 1) = 2 * (y / 2) + 1 := by
  have h2 : (y ||| 1) % 2 = 1 := by
    have h := Nat.or_mod_two_pow (a := y) (b := 1) (n := 1)
    simp at h; rw [h]
    rcases Nat.mod_two_eq_zero_or_one y with h2 | h2 <;> simp [h2]
  have h3 : (y ||| 1) / 2 = y / 2 := by
    have := Nat.shiftRight_or_distrib (a := y) (b := 1) (i := 1)
    simpa [Nat.shiftRight_eq_div_pow] using this
  omega

theorem mask_bits : ∀ i, i < 64 → (2^64 - 256 : Nat).testBit i = decide (8 ≤ i) := by
  exact (by decide)

theorem and_not255 (x : Nat) (hx : x < 2^64) : x &&& (2^64 - 256) = x / 256 * 256 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  have e : x / 256 * 256 = (x / 2^8) * 2^8 := rfl
  rw [e, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h64 : i < 64
  · rw [mask_bits i h64]
    rcases Nat.lt_or_ge 8 (i + 1) with h8 | h8
    · simp [show 8 ≤ i by omega]
    · simp [show ¬(8 ≤ i) by omega]
  · have hb : ∀ n, n < 2^64 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb x hx, hb (2^64-256) (by decide), show 8 + (i-8) = i by omega, hb x hx]; simp

-- § llama.cpp helpers

theorem get_int_b2_compose (lo hi : Nat) (h : lo < 2^16) : hi <<< 16 ||| lo = hi * 65536 + lo := by
  exact Nat.shiftLeft_add_eq_or_of_lt h ▸ by rw [Nat.shiftLeft_eq]

theorem get_int_b2_halves (lo hi : Nat) (h : lo < 65536) :
    (hi * 65536 + lo) % 65536 = lo ∧ (hi * 65536 + lo) / 65536 = hi := by
  constructor <;> omega

def popc8 : Nat → Nat := fun v =>
  (List.range 8).foldl (fun a i => a + ((v >>> i) % 2)) 0

def ksigns : Nat → Nat := fun v =>
  v ^^^ (((popc8 v) % 2) <<< 7)

theorem ksigns_even_parity : ∀ v, v < 128 → popc8 (ksigns v) % 2 = 0 := by
  exact (by decide)

theorem ksigns_low7 : ∀ v, v < 128 → ksigns v % 128 = v := by
  exact (by decide)

theorem ksigns_byte : ∀ v, v < 128 → ksigns v < 256 := by
  exact (by decide)

theorem replicate_bytes : ∀ s, s < 256 →
    (s * 0x01010101) % 256 = s ∧ (s * 0x01010101) / 256 % 256 = s ∧
    (s * 0x01010101) / 65536 % 256 = s ∧ (s * 0x01010101) / 16777216 % 256 = s := by
  exact (by decide)

-- § the formats

structure Fmt : Type where
  qk : Nat
  ipb : Nat
  step : Nat
  deriving DecidableEq

def fmt : Nat → Option Fmt := fun t =>
  match t with
  | 16 => some ⟨256, 8, 2⟩ | 17 => some ⟨256, 8, 2⟩ | 18 => some ⟨256, 8, 2⟩
  | 20 => some ⟨32, 2, 2⟩  | 21 => some ⟨256, 8, 2⟩ | 22 => some ⟨256, 8, 2⟩
  | 29 => some ⟨256, 8, 1⟩ | 42 => some ⟨64, 2, 1⟩  | _ => none

def mmvqTypes := ([16, 17, 18, 20, 21, 22, 29, 42] : List Nat)

theorem fmt_defined_iff : ∀ t, t < 64 → ((fmt t).isSome = true ↔ t ∈ mmvqTypes) := by
  exact (by decide)

theorem fmt_qk_mult32 : ∀ t ∈ mmvqTypes, ∀ f, fmt t = some f → f.qk % 32 = 0 := by
  exact (by decide)

theorem fmt_q8_blocks :
    (fmt 16).map (·.qk / 32) = some 8 ∧ (fmt 20).map (·.qk / 32) = some 1 ∧
    (fmt 42).map (·.qk / 32) = some 2 := by
  unfold fmt; exact ⟨rfl, rfl, rfl⟩

def call : Fmt → Nat → Nat × Nat := fun f k =>
  (k / f.ipb, f.step * (k % f.ipb))

theorem call_injective (f : Fmt) (_hi : 0 < f.ipb) (hs : 0 < f.step) (k k' : Nat)
    (h : call f k = call f k') : k = k' := by
  simp only [call, Prod.mk.injEq] at h
  have ⟨h1, h2⟩ := h
  have h3 : k % f.ipb = k' % f.ipb := Nat.eq_of_mul_eq_mul_left hs h2
  rw [← Nat.div_add_mod k f.ipb, ← Nat.div_add_mod k' f.ipb, h1, h3]

theorem call_block_lt (f : Fmt) (nb k : Nat) (h : k < nb * f.ipb) : (call f k).1 < nb := by
  unfold call; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h)

theorem step2_q8_block : ∀ m, m < 8 → (2 * m) / 2 = m ∧ (2 * m) / 2 < 256 / 32 := by
  exact (by decide)

theorem iq1m_q8_block : ∀ m, m < 8 → 1 * m < 256 / 32 := by
  exact (by decide)

theorem iq4nl_q8_cover :
    tiles 8 ([0, 2].flatMap fun iqs => [0, 1].flatMap fun l => [iqs + l, iqs + l + 4]) := by
  exact (by decide)

theorem iq4nl_w_cover : ([0, 2].flatMap fun iqs => [0, 1].map fun l => iqs + l) = List.range 4 := by
  exact (by decide)

theorem q2_0_q8_cover : (List.range 2).map (fun iqs => 1 * iqs) = List.range (64 / 32) := by
  exact (by decide)

-- § the integer scale paths

theorem iq2xxs_ls (aux : Nat) : (aux >>> 27 ||| 1) = 2 * (aux >>> 28) + 1 := by
  rw [or_one]; congr 2
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul]

theorem iq2xxs_ls_odd (aux : Nat) : (aux >>> 27 ||| 1) % 2 = 1 := by
  simp only [iq2xxs_ls]; omega

theorem iq2xxs_ls_le (aux : Nat) (h : aux < 2^32) : (aux >>> 27 ||| 1) ≤ 31 := by
  simp only [iq2xxs_ls, Nat.shiftRight_eq_div_pow]; omega

theorem iq3xxs_scale (ls s : Nat) : (ls * s + s / 2) / 2 = ((2 * ls + 1) * s) / 4 := by
  rw [Nat.add_mul, Nat.mul_assoc, Nat.one_mul]; generalize ls * s = p; omega

theorem iq3xxs_ls_lt (aux : Nat) (h : aux < 2^32) : aux >>> 28 < 16 := by
  simp only [Nat.shiftRight_eq_div_pow]; omega

theorem iq2xs_scale (s0 s1 l0 l1 : Nat) :
    (s0 * l0 + s1 * l1 + (s0 + s1) / 2) / 4 = ((2 * l0 + 1) * s0 + (2 * l1 + 1) * s1) / 8 := by
  simp only [Nat.add_mul, Nat.mul_assoc, Nat.one_mul, Nat.mul_comm l0 s0, Nat.mul_comm l1 s1]
  generalize s0 * l0 = p; generalize s1 * l1 = q; omega

theorem nibbles (b : Nat) (h : b < 256) : b % 16 < 16 ∧ b / 16 < 16 ∧ b % 16 + 16 * (b / 16) = b := by
  exact ⟨by omega, by omega, by omega⟩

theorem iq3s_mult (n : Nat) (h : n < 16) : (1 + 2 * n) % 2 = 1 ∧ 1 + 2 * n ≤ 31 := by
  constructor <;> omega

theorem iq1m_sc (tmp : Nat) : (2 * (tmp % 8) + 1) % 2 = 1 ∧ 2 * (tmp % 8) + 1 ≤ 15 := by
  have h8 : tmp % 8 < 8 := Nat.mod_lt _ (by omega); constructor <;> omega

theorem iq1m_nib1 : ∀ y, y < 256 → y &&& 0xF0 = (y / 16) * 16 := by
  exact (by decide)

theorem iq1m_delta_flag : ∀ q, q < 256 → (q &&& 8 = 0 ∨ q &&& 8 = 8) := by
  exact (by decide)

-- § warp reduction and row mapping

theorem xor_lane_closed : ∀ l, l < 32 → ∀ m, m < 32 → l ^^^ m < 32 := by
  exact (by decide)

theorem butterfly_offsets : ∀ d, d < 32 →
    d = (d &&& 16) ^^^ (d &&& 8) ^^^ (d &&& 4) ^^^ (d &&& 2) ^^^ (d &&& 1) := by
  exact (by decide)

theorem lane_stride (k : Nat) : k = k % 32 + 32 * (k / 32) ∧ k % 32 < 32 := by
  exact ⟨by omega, by omega⟩

theorem mmvq_rows (n_out row : Nat) (h : row < n_out) :
    row / 4 < (n_out + 3) / 4 ∧ row = (row / 4) * 4 + row % 4 ∧ row % 4 < 4 := by
  exact ⟨by omega, by omega, by omega⟩

theorem mmvq_out_injective (n_out c c' r r' : Nat) (hr : r < n_out) (hr' : r' < n_out)
    (h : c * n_out + r = c' * n_out + r') : c = c' ∧ r = r' := by
  have h1 : (c * n_out + r) / n_out = c := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr]; rfl
  have h2 : (c' * n_out + r') / n_out = c' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr']; rfl
  exact ⟨by rw [← h1, ← h2, h], by omega⟩

-- § grouped native experts

structure Layout : Type where
  n_embd : Nat
  n_ff : Nat
  gu_row : Nat
  d_row : Nat

def Layout.up_off : Layout → Nat := fun L => L.gu_row * L.n_ff
def Layout.down_off : Layout → Nat := fun L => L.up_off * 2
def Layout.bytes : Layout → Nat := fun L => L.d_row * L.n_embd + L.down_off

theorem gate_row_in (L : Layout) (r : Nat) (hr : r < L.n_ff) :
    r * L.gu_row + L.gu_row ≤ L.up_off := by
  unfold Layout.up_off; rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hr

theorem up_row_in (L : Layout) (r : Nat) (hr : r < L.n_ff) :
    L.up_off ≤ L.up_off + r * L.gu_row ∧ L.up_off + r * L.gu_row + L.gu_row ≤ L.down_off := by
  constructor
  · omega
  · have := gate_row_in L r hr; unfold Layout.down_off; omega

theorem down_row_in (L : Layout) (r : Nat) (hr : r < L.n_embd) :
    L.down_off + r * L.d_row + L.d_row ≤ L.bytes := by
  unfold Layout.bytes
  rw [← Nat.succ_mul] at *; omega

theorem gu_row_split (n_ff row : Nat) (h : row < 2 * n_ff) :
    (if row ≥ n_ff then row - n_ff else row) < n_ff := by
  split <;> (rename_i hc; omega)

theorem gu_grid (n_ff row : Nat) (h : row < 2 * n_ff) : row / 8 < (2 * n_ff + 8 - 1) / 8 := by
  have : 2 * n_ff ≤ 2 * n_ff + 8 - 1 := by omega; omega

theorem down_grid (n_embd r : Nat) (h : r < n_embd) : r / 8 < (n_embd + 7) / 8 := by
  have : n_embd ≤ n_embd + 7 := Nat.le_add_right _ _; omega

def align256 : Nat → Nat := fun f => ((f + 255) / 256) * 256

theorem align256_eq_mask (f : Nat) (h : f + 255 < 2^64) : (f + 255) &&& (2^64 - 256) = align256 f := by
  exact and_not255 _ h

theorem align256_props (f : Nat) : f ≤ align256 f ∧ align256 f % 256 = 0 ∧ align256 f < f + 256 := by
  unfold align256; exact ⟨by omega, by omega, by omega⟩

def scratchBytes : Nat → Nat → Nat → Nat := fun cap n_ff q8 =>
  align256 (cap * (n_ff / 32) * q8) + 3 * align256 (cap * n_ff * 4)

theorem scratch_carve (cap n_ff q8 : Nat) :
    let fa := align256 (cap * n_ff * 4)
    cap * n_ff * 4 ≤ fa ∧ fa + fa = 2 * fa ∧ 3 * fa + cap * (n_ff / 32) * q8 ≤ scratchBytes cap n_ff q8 := by
  unfold scratchBytes
  have h1 := align256_props (cap * n_ff * 4)
  have h2 := align256_props (cap * (n_ff / 32) * q8)
  exact ⟨h1.1, by ring, by omega⟩

def guTypes := ([16, 17, 18, 21, 22, 29, 42] : List Nat)
def downTypes : List Nat := [20, 42]

theorem grouped_types_have_fmt : (∀ t ∈ guTypes, t ∈ mmvqTypes) ∧ (∀ t ∈ downTypes, t ∈ mmvqTypes) := by
  exact (by decide)

theorem down_out_injective (n_embd d d' r r' : Nat) (hr : r < n_embd) (hr' : r' < n_embd)
    (h : d * n_embd + r = d' * n_embd + r') : d = d' ∧ r = r' := by
  exact mmvq_out_injective n_embd d d' r r' hr hr' h

-- § q8_1 quantization

theorem q8Index (i : Nat) : i = 32 * (i / 32) + i % 32 ∧ i % 32 < 32 := by
  exact ⟨by omega, by omega⟩

theorem q8_ds_writer (i j : Nat) (hi : i % 32 = 0) (hj : j % 32 = 0) (h : i / 32 = j / 32) : i = j := by
  have := Nat.div_add_mod i 32; have := Nat.div_add_mod j 32; omega

theorem q8_block_closed (i o : Nat) (ho : o < 32) : (32 * (i / 32) + ((i % 32) ^^^ o)) / 32 = i / 32 := by
  have := xor_lane_closed (i % 32) (Nat.mod_lt _ (by omega)) o ho; omega

-- § dequantizers

theorem dq_iq_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 8).map fun j => 32 * (tid % 8) + 8 * (tid / 8) + j) := by
  exact (by decide)

theorem dq_iq4_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 4).flatMap fun j =>
      [32 * (tid % 8) + 4 * (tid / 8) + j, 32 * (tid % 8) + 4 * (tid / 8) + j + 16]) := by
  exact (by decide)

theorem iq4_nibbles (q : Nat) (h : q < 256) : q &&& 0xF < 16 ∧ q >>> 4 < 16 ∧ (q &&& 0xF) + 16 * (q >>> 4) = q := by
  rw [show (0xF : Nat) = 2^4 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
  exact ⟨by omega, by omega, by omega⟩

def kvaluesIq4nl :=
  (  [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113] : List Int)

theorem kvalues_sorted : kvaluesIq4nl.length = 16 ∧ kvaluesIq4nl.Pairwise (· < ·) ∧
    ∀ v ∈ kvaluesIq4nl, -127 ≤ v ∧ v ≤ 113 := by
  exact (by decide)

theorem dq_q2_0_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 8).map fun j => (tid / 8) * 64 + (tid % 8) * 8 + j) := by
  exact (by decide)

def q2Code : (Nat → Nat) → Nat → Int := fun qs i =>
  (((qs (i / 4)) >>> ((i % 4) * 2)) % 4 : Nat) - 1

theorem q2_code_range (qs : Nat → Nat) (i : Nat) : -1 ≤ q2Code qs i ∧ q2Code qs i ≤ 2 := by
  unfold q2Code
  have := Nat.mod_lt ((qs (i / 4)) >>> ((i % 4) * 2)) (show 0 < 4 by omega); omega

theorem and3_eq_mod4 (x : Nat) : x &&& 3 = x % 4 := by
  exact Nat.and_two_pow_sub_one_eq_mod x 2

theorem q2_byte_fields (b : Nat) (h : b < 256) :
    b % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b := by
  have : b / 64 < 4 := by omega; omega

theorem q3k_fold : tiles 64 ((List.range 32).flatMap fun tid =>
    (List.range 2).map fun r => tid + 32 * r) := by exact (by decide)

theorem q3k_tiling : tiles 256 ((List.range 64).flatMap fun tt =>
    let r := tt / 4; let t2 := r / 2; let is0 := r % 2
    let l0 := 16 * is0 + 4 * (tt % 4); let n := t2 / 4; let j := t2 - 4 * n
    (List.range 4).map fun l => 128 * n + 32 * j + l0 + l) := by exact (by decide)

theorem gu_interleave_injective (per_row r r' c c' p p' : Nat) (hc : c < per_row) (hc' : c' < per_row)
    (hp : p < 2) (hp' : p' < 2)
    (h : (2 * r + p) * per_row + c = (2 * r' + p') * per_row + c') : r = r' ∧ p = p' ∧ c = c' := by
  have ⟨h1, h2⟩ := mmvq_out_injective per_row (2 * r + p) (2 * r' + p') c c' hc hc' h
  exact ⟨by omega, by omega, h2⟩

def iqTypes := ([16, 17, 18, 20, 21, 22, 23, 29, 42, 11] : List Nat)

theorem mmvq_subset : (∀ t ∈ mmvqTypes, t ∈ iqTypes) ∧ 23 ∉ mmvqTypes ∧ 11 ∉ mmvqTypes ∧
    23 ∈ iqTypes ∧ 11 ∈ iqTypes := by
  exact (by decide)

def rowQk : Nat → Nat := fun t =>
  match t with
  | 20 => 32 | 42 => 64 | t => if t ∈ iqTypes then 256 else 0

theorem row_qk_pos_iff : ∀ t, t < 64 → (0 < rowQk t ↔ t ∈ iqTypes) := by exact (by decide)

theorem dequant_grid (n : Nat) (h : n % 256 = 0) : (n / 256) * 256 = n := by
  exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)

theorem embed_dst (n_embd t b : Nat) (h : n_embd % 256 = 0) (hb : b < n_embd / 256) :
    t * n_embd + b * 256 + 256 ≤ (t + 1) * n_embd := by
  rw [Nat.succ_mul]; have : b * 256 + 256 ≤ n_embd := by omega; omega

end IqQuantizedDotProducts

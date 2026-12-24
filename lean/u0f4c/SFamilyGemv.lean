/-!
# MODULE: s_family_gemv
SOURCES: src/kernels/cuda/s_gemv.cu
S-family GEMV kernel: packed codes of 2, 4, or 8 bits per weight element.
-/

namespace SFamilyGemv

set_option maxRecDepth 100000

-- § code packing

def perByte (codeBits : Nat) : Nat := 8 / codeBits

theorem per_byte_exact : ∀ b ∈ [2, 4, 8], perByte b * b = 8 := by
  intro b hb; simp only [List.mem_cons, List.mem_singleton, List.mem_nil_iff, or_false] at hb
  rcases hb with rfl | rfl | rfl <;> rfl

def quadBytes (codeBits : Nat) : Nat := 4 * codeBits / 8

theorem quad_bytes_values : quadBytes 2 = 1 ∧ quadBytes 4 = 2 ∧ quadBytes 8 = 4 := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl

theorem quad_word_four : ∀ b ∈ [2, 4, 8], perByte b * quadBytes b = 4 := by
  intro b hb; simp only [List.mem_cons, List.mem_singleton, List.mem_nil_iff, or_false] at hb
  rcases hb with rfl | rfl | rfl <;> rfl

theorem code_lt (byte sh bits : Nat) : (byte >>> sh) &&& (2^bits - 1) < 2^bits := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_lt _ (Nat.two_pow_pos _)

theorem shift_in_byte : ∀ b ∈ [2, 4, 8], ∀ e, (e % perByte b) * b + b ≤ 8 := by
  intro b hb e
  simp only [List.mem_cons, List.mem_singleton, List.mem_nil_iff, or_false] at hb
  rcases hb with rfl | rfl | rfl <;> simp [perByte] <;> omega

-- § quad extraction = per-element extraction

theorem quad_s2 (c0 i k : Nat) (hi : i % 4 = 0) (hk : k < 4) :
    (i + k) / 4 = i / 4 ∧ c0 / 4 ^ ((i + k) % 4) % 4 = c0 / 4 ^ k % 4 := by
  constructor
  · omega
  · rw [show (i + k) % 4 = k by omega]

theorem quad_s4 (c0 c1 : Nat) (h0 : c0 < 256) :
    (c0 + 256 * c1) % 16 = c0 % 16 ∧ (c0 + 256 * c1) / 16 % 16 = c0 / 16 % 16 ∧
    (c0 + 256 * c1) / 256 % 16 = c1 % 16 ∧ (c0 + 256 * c1) / 4096 % 16 = c1 / 16 % 16 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

theorem quad_s4_addr (i k : Nat) (hi : i % 4 = 0) (_hk : k < 4) :
    (i + k) / 2 = i / 2 + k / 2 ∧ (i + k) % 2 = k % 2 := by
  constructor <;> omega

theorem quad_s8 (c0 c1 c2 c3 : Nat) (h0 : c0 < 256) (h1 : c1 < 256) (h2 : c2 < 256) :
    let w := c0 + 256 * c1 + 65536 * c2 + 16777216 * c3
    w % 256 = c0 ∧ w / 256 % 256 = c1 ∧ w / 65536 % 256 = c2 ∧ w / 16777216 % 256 = c3 % 256 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

theorem quad_word_addr (i q : Nat) (hi : i % 16 = 0) :
    (i + 4 * q) / 4 = i / 4 + q * 1 ∧ (i + 4 * q) / 2 = i / 2 + q * 2 ∧ (i + 4 * q) / 1 = i / 1 + q * 4 := by
  refine ⟨?_, ?_, ?_⟩ <;> omega

-- § group shift

def groupShift.go (g s : Nat) : Nat → Nat
  | 0 => s
  | fuel + 1 => if 2 ^ s < g then groupShift.go g (s + 1) fuel else s
def groupShift (g : Nat) : Nat := groupShift.go g 0 64

theorem group_shift_values : groupShift 16 = 4 ∧ groupShift 32 = 5 ∧ groupShift 64 = 6 := by
  unfold groupShift groupShift.go; decide

theorem group_shift_exact : ∀ g ∈ [16, 32, 64], 2 ^ groupShift g = g := by
  unfold groupShift groupShift.go; decide

theorem group_shift_refuses_48 : 2 ^ groupShift 48 ≠ 48 := by
  unfold groupShift groupShift.go; decide

theorem same_group_16 (g i k : Nat) (hg : g % 16 = 0) (hi : i % 16 = 0) (hk : k < 16) (hg0 : 0 < g) :
    (i + k) / g = i / g := by
  obtain ⟨b, rfl⟩ : ∃ b, g = 16 * b := ⟨g / 16, by omega⟩
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  congr 1; omega

theorem q8_block_groups : 256 / 16 = 16 ∧ 32 / 16 = 2 := by
  constructor <;> decide

theorem shift_div_agree (g : Nat) (s : Nat) (hs : 2 ^ s = g) (hg : 0 < g) (i : Nat) :
    i / g = i / 2^s := by rw [hs]

theorem q80_split_group (g i k : Nat) (hg4 : g % 4 = 0) (hi : i % 4 = 0) (hk : k < 4) (hg0 : 0 < g) :
    (i + k) / g = i / g := by
  obtain ⟨b, rfl⟩ : ∃ b, g = 4 * b := ⟨g / 4, by omega⟩
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]; congr 1; omega

theorem q8_0_guard_weaker : 8 % 4 = 0 ∧ 2 ^ groupShift 8 = 8 ∧ (0 + 8) / 8 ≠ 0 / 8 := by
  unfold groupShift groupShift.go; decide

-- § activation blocks

theorem q8k_block_bytes : 4 + 256 + 2 * 16 = 292 := by norm_num
theorem q80_block_bytes : 2 + 32 = 34 := by norm_num

def q8kAddr (elem : Nat) : Nat × Nat := (292 * (elem / 256), 4 + elem % 256)

def q80Addr (elem : Nat) : Nat × Nat := (34 * (elem / 32), 2 + elem % 32)

theorem q8k_d_aligned (i : Nat) : (q8kAddr i).1 % 4 = 0 := by simp only [q8kAddr]; omega
theorem q80_d_aligned (i : Nat) : (q80Addr i).1 % 2 = 0 := by simp only [q80Addr]; omega

theorem q8_byte_in_block (i : Nat) : 4 ≤ (q8kAddr i).2 ∧ (q8kAddr i).2 < 260 ∧
    2 ≤ (q80Addr i).2 ∧ (q80Addr i).2 < 34 := by simp only [q8kAddr, q80Addr]; omega

theorem hoist_q8k (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / 256 = i / 256 ∧ (i + k) % 256 = i % 256 + k := by constructor <;> omega
theorem hoist_q80 (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / 32 = i / 32 ∧ (i + k) % 32 = i % 32 + k := by constructor <;> omega

theorem lane_iter_aligned (lane m : Nat) : (16 * lane + 512 * m) % 16 = 0 := by
  have h512 : 512 = 16 * 32 := by omega
  omega

theorem laneElem (e : Nat) : e = 16 * ((e / 16) % 32) + 512 * (e / 512) + e % 16 ∧
    (e / 16) % 32 < 32 ∧ e % 16 < 16 := by
  refine ⟨?_, Nat.mod_lt _ (by omega), Nat.mod_lt _ (by omega)⟩; omega

theorem tail_once (i n : Nat) (h1 : n < i + 16) : n ≤ i + 32 * 16 := by
  have h512 : 32 * 16 = 512 := by omega
  omega

theorem shexp_down_640 : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by
  constructor <;> decide

def q8kBits (codeBits : Nat) : Bool := codeBits == 4 || codeBits == 8

theorem s2_no_q8k : q8kBits 2 = false ∧ q8kBits 4 = true ∧ q8kBits 8 = true := by
  unfold q8kBits; decide

-- § codebook

def iq4nl : List Int := ([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113] : List Int)

theorem iq4nl_shape : iq4nl.length = 16 ∧ iq4nl.Pairwise (· < ·) := by
  constructor <;> (unfold iq4nl; decide)

theorem iq4nl_index (code : Nat) : code &&& 0x0F < 16 := by
  rw [show (0x0F : Nat) = 2^4 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]; omega

theorem table_loaders : 16 ≤ 128 ∧ 16 ≤ 256 ∧ (List.range 16).filter (· < 16) = List.range 16 := by
  refine ⟨by omega, by omega, by decide⟩

def affine (code offset : Int) : Int := code + offset

theorem weight_first_exact (q d b x : Int) : (q * d + b) * x = q * d * x + b * x := by ring

-- § shared-memory reduction

def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => sumTo f k + f k

theorem sumTo_add (f g : Nat → Int) (n : Nat) : sumTo (fun t => f t + g t) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih]; ring

theorem sumTo_append (f : Nat → Int) (a b : Nat) : sumTo f (a + b) = sumTo f a + sumTo (fun t => f (a + t)) b := by
  induction b with
  | zero => simp [sumTo]
  | succ b ih => rw [← Nat.add_assoc]; simp only [sumTo, ih]; ring

theorem tree_step (f : Nat → Int) (s : Nat) : sumTo (fun t => f t + f (t + s)) s = sumTo f (2 * s) := by
  rw [sumTo_add, show 2 * s = s + s by ring, sumTo_append]
  congr 1; congr 1; funext t; rw [Nat.add_comm]

def treeSum : Nat → (Nat → Int) → Int
  | 0, f => f 0
  | k + 1, f => treeSum k (fun t => f t + f (t + 2 ^ k))

theorem tree_sum_total (n : Nat) (f : Nat → Int) : treeSum n f = sumTo f (2 ^ n) := by
  induction n generalizing f with
  | zero => simp [treeSum, sumTo]
  | succ k ih => rw [treeSum, ih, tree_step, Nat.pow_succ, Nat.mul_comm]

theorem tpr_power_test : ∀ t, t ≤ 1024 →
    ((1 ≤ t ∧ t &&& (t - 1) = 0) ↔ t ∈ [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) := by
  intro t ht; interval_cases t <;> decide

theorem acc16_tree (a : Fin 16 → Int) :
    (((a 0 + a 1) + (a 2 + a 3)) + ((a 4 + a 5) + (a 6 + a 7))) +
    (((a 8 + a 9) + (a 10 + a 11)) + ((a 12 + a 13) + (a 14 + a 15))) =
    a 0 + a 1 + a 2 + a 3 + a 4 + a 5 + a 6 + a 7 + a 8 + a 9 + a 10 + a 11 + a 12 + a 13 + a 14 + a 15 := by ring

theorem acc4_tree (a0 a1 a2 a3 : Int) : (a0 + a1) + (a2 + a3) = a0 + a1 + a2 + a3 := by ring

theorem shfl_down_reach : 16 + 8 + 4 + 2 + 1 = 31 := by norm_num

-- § launch geometry

theorem thread_rows (n_out o : Nat) (h : o < n_out) : o / 128 < (n_out + 128 - 1) / 128 := by
  exact Nat.div_lt_of_lt_mul (by omega)

theorem warp_rows (n_out o : Nat) (h : o < n_out) :
    o / 8 < (n_out + 8 - 1) / 8 ∧ o = (o / 8) * 8 + (32 * (o % 8)) / 32 := by
  constructor <;> omega

theorem half2_aligned (i : Nat) (h : i % 4 = 0) : (2 * i) % 8 = 0 := by
  have h8 : 2 * 4 = 8 := by omega
  omega

theorem split_elem (tpr e : Nat) (_h : 0 < tpr) :
    e = 4 * ((e / 4) % tpr) + 4 * tpr * (e / (4 * tpr)) + e % 4 := by
  have h1 := Nat.div_add_mod (e / 4) tpr
  have h2 := Nat.div_add_mod e 4
  rw [Nat.div_div_eq_div_mul] at h1; rw [Nat.mul_assoc]; omega

theorem naive_group (g j ge : Nat) (hj : j < ge) : (g * ge + j) / ge = g := by
  have hge : 0 < ge := by omega
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hge, Nat.div_eq_of_lt hj, Nat.zero_add]

end SFamilyGemv

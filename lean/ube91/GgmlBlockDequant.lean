/-! Ggml block dequantization model — src/kernels/cuda/dequant_bf16.cu. -/

namespace Baloon.GgmlBlockDequant

-- § format geometry: (block_elems, block_bytes) for each supported ggml type id.

def geometry : Nat → Option (Nat × Nat)
  | 2 | 20 => .some ⟨32, 18⟩    -- Q4_0 / IQ4_NL
  | 6      => .some ⟨32, 22⟩    -- Q5_0
  | 8      => .some ⟨32, 34⟩    -- Q8_0
  | 11     => .some ⟨256, 110⟩  -- Q3_K
  | 12     => .some ⟨256, 144⟩  -- Q4_K
  | 13     => .some ⟨256, 176⟩  -- Q5_K
  | 14     => .some ⟨256, 210⟩  -- Q6_K
  | 23     => .some ⟨256, 136⟩  -- IQ4_XS
  | 42     => .some ⟨64, 18⟩    -- Q2_0
  | _      => .none

def supportedTypes : List Nat := 2 :: 6 :: 8 :: 20 :: 11 :: 12 :: 13 :: 14 :: 23 :: [42]

def supported (t : Nat) : Bool := Option.isSome (geometry t)

-- Block byte counts (precomputed from struct field widths).
def layoutBytes : Nat → Nat
  | 2 | 20 => 18    -- fp16 scale + 16 code bytes
  | 6      => 22    -- fp16 + 4 high-bits + 16 codes
  | 8      => 34    -- fp16 + 32 signed bytes
  | 11     => 110   -- Q3_K
  | 12     => 144   -- Q4_K
  | 13     => 176   -- Q5_K
  | 14     => 210   -- Q6_K
  | 23     => 136   -- IQ4_XS
  | 42     => 18    -- Q2_0: fp16 + 16 code bytes
  | _      => 0

theorem geometry_matches_layout :
    ∀ t ∈ supportedTypes, (geometry t).map Prod.snd = some (layoutBytes t) := by
  intro t ht
  fin_cases ht <;> rfl

theorem supported_iff (t : Nat) : supported t = true ↔ t ∈ supportedTypes := by
  simp only [supported, geometry, supportedTypes]
  split <;> simp_all

theorem blocks_whole_groups (t e b : Nat) (h : geometry t = some (e, b)) : e % 32 = 0 := by
  unfold geometry at h
  split at h <;> simp_all <;> omega

-- Groups per block: 1 for 32-element blocks, 2 for Q2_0, 8 for K-quants.
def groupsPerBlock (e : Nat) : Nat := e >>> 5

def blockOfGroup (e gi : Nat) : Nat × Nat := (gi / (e >>> 5), gi % (e >>> 5))

theorem kernel_block_indices (gi : Nat) :
    blockOfGroup 64 gi = (gi / 2, gi % 2) ∧ blockOfGroup 256 gi = (gi / 8, gi % 8) ∧
    blockOfGroup 32 gi = (gi, 0) := by
  simp only [blockOfGroup, Nat.shiftRight_eq_div_pow,
    show (64:Nat)/2^5=2 from rfl, show (256:Nat)/2^5=8 from rfl,
    show (32:Nat)/2^5=1 from rfl, Nat.div_one, Nat.mod_one]
  exact ⟨trivial, trivial, trivial⟩

theorem group_inside_block (gi j : Nat) (hj : j < 32) :
    (gi / 2) * 64 ≤ gi * 32 + j ∧ gi * 32 + j < (gi / 2) * 64 + 64 ∧
    (gi / 8) * 256 ≤ gi * 32 + j ∧ gi * 32 + j < (gi / 8) * 256 + 256 := by
  refine ⟨by omega, by omega, by omega, by omega⟩

def shapeOk (ty r c : Nat) : Prop :=
  ∃ e b, geometry ty = some (e, b) ∧ c % e = 0 ∧ 0 < r

theorem gpr_exact (t rows cols : Nat) (h : shapeOk t rows cols) : cols / 32 * 32 = cols := by
  obtain ⟨e, b, hg, hc, _⟩ := h
  have he := blocks_whole_groups t e b hg
  have hdvd : 32 ∣ cols :=
    Nat.dvd_trans (Nat.dvd_of_mod_eq_zero he) (Nat.dvd_of_mod_eq_zero hc)
  omega

theorem out_index_inj (gpr r1 g1 j1 r2 g2 j2 : Nat) (hg1 : g1 < gpr) (hg2 : g2 < gpr)
    (hj1 : j1 < 32) (hj2 : j2 < 32)
    (h : r1 * gpr * 32 + g1 * 32 + j1 = r2 * gpr * 32 + g2 * 32 + j2) :
    r1 = r2 ∧ g1 = g2 ∧ j1 = j2 := by
  have hj : j1 = j2 := by omega
  subst hj
  have heq : r1 * gpr + g1 = r2 * gpr + g2 := by linarith
  have hr : r1 = r2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with h | h
    · have := Nat.mul_le_mul_right gpr h; simp [Nat.add_mul] at this; omega
    · have := Nat.mul_le_mul_right gpr h; simp [Nat.add_mul] at this; omega
  subst hr; exact ⟨rfl, by omega, rfl⟩

-- § i-quant routing: types not handled by dequant_bf16

def iqOnly (t : Nat) : Bool := [16, 17, 18, 21, 22, 29].contains t

theorem iq_disjoint : ∀ t ∈ [16, 17, 18, 21, 22, 29], supported t = false := by
  intro t ht
  fin_cases ht <;> rfl

theorem bf16_lacks_iq : iqOnly 16 = true ∧ supported 16 = false := ⟨rfl, rfl⟩

-- § FP32 → BF16 round-to-nearest-even (on the bit pattern u)

def f2bf (u : Nat) : Nat :=
  (u + 0x7FFF + u / 0x10000 % 2) % 0x100000000 / 0x10000 % 0x10000

theorem f2bf_nowrap (u : Nat) (hu : u < 4294901760) : f2bf u = (u + 0x7fff + u / 65536 % 2) / 65536 := by
  unfold f2bf
  have hlt : u + 0x7FFF + u / 0x10000 % 2 < 0x100000000 := by omega
  rw [Nat.mod_eq_of_lt hlt]
  exact Nat.mod_eq_of_lt (by omega)

theorem f2bf_down (u : Nat) (hu : u < 4294901760) (hlo : u % 65536 < 32768) : f2bf u = u / 65536 := by
  have h := f2bf_nowrap u hu; omega

theorem f2bf_up (u : Nat) (hu : u < 4294901760) (hlo : 32768 < u % 65536) : f2bf u = u / 65536 + 1 := by
  have h := f2bf_nowrap u hu; omega

theorem f2bf_tie_even (u : Nat) (hu : u < 4294901760) (hlo : u % 65536 = 32768) : f2bf u % 2 = 0 := by
  have hfv := f2bf_nowrap u hu
  have hmod : u / 65536 % 2 = 0 ∨ u / 65536 % 2 = 1 := by omega
  rcases hmod with hm | hm <;> omega

theorem f2bf_nan_to_negzero : f2bf 0x7FFFFFFF = 0x8000 := by unfold f2bf; decide

theorem f2bf_nan_to_inf : f2bf 0x7F800001 = 0x7F80 := by unfold f2bf; decide

-- § bit unpacking helpers

theorem extract_eq (x s m : Nat) : (x >>> s) &&& (2 ^ m - 1) = x / 2 ^ s % 2 ^ m := by
  simp [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod]

theorem nibbles (b : Nat) (hb : b < 256) :
    b &&& 15 = b % 16 ∧ b >>> 4 = b / 16 ∧ b = b % 16 + 16 * (b / 16) ∧ b / 16 < 16 := by
  have h1 : b &&& 15 = b % 16 := by
    have := Nat.and_two_pow_sub_one_eq_mod b 4; simp at this; exact this
  have h2 : b >>> 4 = b / 16 := by simp [Nat.shiftRight_eq_div_pow]
  refine ⟨h1, h2, ?_, ?_⟩ <;> omega

theorem q4_0_range (n : Nat) (h : n < 16) : -8 ≤ (n : Int) - 8 ∧ (n : Int) - 8 ≤ 7 := by
  constructor <;> omega

theorem and16 (a : Nat) : a &&& 16 = 16 * (a / 16 % 2) := by
  have hsplit : a &&& 16 = (a &&& 31) &&& 16 := by
    rw [Nat.and_assoc, show (31 : Nat) &&& 16 = 16 by decide]
  have h31 : a &&& 31 = a % 32 := by
    have := Nat.and_two_pow_sub_one_eq_mod a 5; simpa using this
  have tbl : ∀ r : Fin 32, r.val &&& 16 = 16 * (r.val / 16 % 2) := by decide
  have hr := tbl ⟨a % 32, Nat.mod_lt _ (by decide)⟩
  simp only at hr; rw [hsplit, h31, hr]; omega

theorem q5_0_high_bit_lo (qh j : Nat) : ((qh >>> j) <<< 4) &&& 16 = 16 * (qh / 2 ^ j % 2) := by
  rw [and16, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow,
      show (2:Nat)^4 = 16 from by norm_num]
  omega

theorem q5_0_high_bit_hi (qh j : Nat) : (qh >>> (j + 12)) &&& 16 = 16 * (qh / 2 ^ (j + 16) % 2) := by
  rw [and16, Nat.shiftRight_eq_div_pow, Nat.div_div_eq_div_mul]
  have h16 : (2:Nat)^(j + 12) * 16 = 2^(j + 16) := by ring
  rw [h16]

theorem or_shift4 : ∀ a : Fin 16, ∀ h : Fin 4, (a.val ||| (h.val <<< 4)) = a.val + 16 * h.val := by
  intro a h; fin_cases a <;> fin_cases h <;> decide

theorem q6_k_range (lo hi : Nat) (hl : lo < 16) (hh : hi < 4) :
    (lo ||| (hi <<< 4)) < 64 ∧ -32 ≤ ((lo ||| (hi <<< 4) : Nat) : Int) - 32 := by
  have h := or_shift4 ⟨lo, hl⟩ ⟨hi, hh⟩; simp at h; omega

def scaleMinK4 (j : Nat) (q : Nat → Nat) : Nat × Nat :=
  if h : j < 4 then
    (q j &&& 63, q (j + 4) &&& 63)
  else
    let a := q (j + 4) &&& 15; let b := (q (j - 4) >>> 6) <<< 4
    let c := q (j + 4) >>> 4;  let d := (q j >>> 6) <<< 4
    (a ||| b, c ||| d)

theorem scaleMinK4_lt64 (j : Nat) (q : Nat → Nat) (hq : ∀ i, q i < 256) :
    (scaleMinK4 j q).1 < 64 ∧ (scaleMinK4 j q).2 < 64 := by
  have m63 : ∀ x, x &&& 63 < 64 := fun x => by
    have := Nat.and_two_pow_sub_one_eq_mod x 6; simp at this; rw [this]; exact Nat.mod_lt _ (by decide)
  have m15 : ∀ x, x &&& 15 < 16 := fun x => by
    have := Nat.and_two_pow_sub_one_eq_mod x 4; simp at this; rw [this]; exact Nat.mod_lt _ (by decide)
  have s6 : ∀ x, x < 256 → x >>> 6 < 4 := fun x hx => by
    rw [Nat.shiftRight_eq_div_pow]; simp; omega
  have s4 : ∀ x, x < 256 → x >>> 4 < 16 := fun x hx => by
    rw [Nat.shiftRight_eq_div_pow]; simp; omega
  simp only [scaleMinK4]
  by_cases hj : j < 4
  · simp [hj]; exact ⟨m63 _, m63 _⟩
  · simp [hj]
    have e1 := or_shift4 ⟨_, m15 (q (j + 4))⟩ ⟨_, s6 _ (hq (j - 4))⟩
    have e2 := or_shift4 ⟨_, s4 _ (hq (j + 4))⟩ ⟨_, s6 _ (hq j)⟩
    simp at e1 e2
    have := m15 (q (j + 4)); have := s6 _ (hq (j - 4))
    have := s4 _ (hq (j + 4)); have := s6 _ (hq j)
    omega

theorem q3_k_hmask_fits : ∀ n : Fin 2, ∀ jj : Fin 4, 1 <<< (n.val * 4 + jj.val) < 256 := by
  intro n jj; fin_cases n <;> fin_cases jj <;> decide

-- § IQ4_NL codebook — split into two halves for clarity

def kv_iq4nl : List Int :=
  ([-127, -104, -83, -65] : List Int) ++ [-49, -35, -22, -10] ++
  [1, 13, 25, 38] ++ [53, 69, 89, 113]

theorem iq4nl_shape :
    kv_iq4nl.length = 16 ∧ kv_iq4nl.Pairwise (· < ·) ∧ ∀ v ∈ kv_iq4nl, -128 ≤ v ∧ v ≤ 127 := by
  constructor
  · decide
  constructor
  · decide
  · decide

end Baloon.GgmlBlockDequant

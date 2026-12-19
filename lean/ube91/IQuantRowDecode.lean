/-! I-quant row decode model — src/kernels/cpu/iq_avx512.cpp. -/

namespace Baloon.IQ512Decode

-- § supported formats (IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ3_S=21, IQ2_S=22)

def supported (t : Nat) : Bool := [16, 17, 18, 21, 22].contains t

theorem supported_set : (List.range 64).filter supported = [16, 17, 18, 21, 22] := by
  unfold supported; decide

theorem block_layouts :
    2 + 64 = 66 ∧ 2 + 64 + 8 = 74 ∧ 2 + 32 + 32 + 8 + 8 = 82 ∧ 2 + 64 + 32 = 98 ∧
    2 + 64 + 8 + 32 + 4 = 110 := by norm_num

theorem iq2_xxs_xs_reads (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 1 < 74 := by
  constructor <;> omega

theorem iq2_s_reads (j : Nat) (hj : j < 4) :
    2 + 8 * j + 8 ≤ 34 ∧ 34 + 8 * j + 8 ≤ 66 ∧ 66 + 2 * j + 1 < 74 ∧ 74 + 2 * j + 1 < 82 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

theorem iq3_xxs_reads (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 8 * j + 8 ≤ 98 := ⟨by omega, by omega⟩

theorem iq3_s_reads (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 1 < 74 ∧ 74 + 8 * j + 8 ≤ 106 ∧ 106 + j < 110 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

-- § scales and packed words

/-- `2 * (s % 16) + 1`: odd, in [1, 31]. -/
def oddScale (s : Nat) : Nat := (s % 16) * 2 + 1

theorem oddScale_range (s : Nat) : oddScale s % 2 = 1 ∧ 1 ≤ oddScale s ∧ oddScale s ≤ 31 := by
  unfold oddScale; constructor <;> omega

theorem packed_word_recompose (a : Nat) (ha : a < 4294967296) :
    a = a % 128 + 128 * (a / 128 % 128) + 16384 * (a / 16384 % 128) + 2097152 * (a / 2097152 % 128) +
      268435456 * (a / 268435456) ∧ a / 268435456 < 16 := ⟨by omega, by omega⟩

theorem grid_indices_in_range (b v q h k : Nat) (hk : k < 4) :
    b % 256 < 256 ∧ v % 512 < 512 ∧ v / 512 % 128 < 128 ∧
    q % 256 + 256 * (h / 4 ^ k % 4) < 1024 ∧ q % 256 + 256 * (h / 2 ^ k % 2) < 512 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> omega

-- § per-lane scale assignment: int16 lane i takes scale slot i/8.

def laneScale (s0 s1 s2 s3 : Int) (i : Nat) : Int :=
  match i / 8 with
  | 0 => s0 | 1 => s1 | 2 => s2 | _ => s3

theorem scales_follow_groups (sa sb : Int) (v : Nat) (hv : v < 64) :
    laneScale sa sa sb sb (v / 2) = if v < 32 then sa else sb := by
  unfold laneScale
  rcases Nat.lt_or_ge v 32 with hlt | hge
  · have h01 : v / 2 / 8 = 0 ∨ v / 2 / 8 = 1 := by omega
    rcases h01 with h | h <;> simp [h, hlt]
  · have h23 : v / 2 / 8 = 2 ∨ v / 2 / 8 = 3 := by omega
    rcases h23 with h | h <;> simp [h, show ¬ v < 32 from by omega]

-- § overflow freedom

theorem maddubs_no_saturation (g0 g1 y0 y1 : Int)
    (hg : 0 ≤ g0 ∧ g0 ≤ 62 ∧ 0 ≤ g1 ∧ g1 ≤ 62)
    (hy : -128 ≤ y0 ∧ y0 ≤ 128 ∧ -128 ≤ y1 ∧ y1 ≤ 128) :
    -32767 ≤ g0 * y0 + g1 * y1 ∧ g0 * y0 + g1 * y1 ≤ 32767 := by
  obtain ⟨hg0, hg1, hg2, hg3⟩ := hg
  obtain ⟨hy0, hy1, hy2, hy3⟩ := hy
  constructor
  · nlinarith [Int.mul_le_mul_of_nonneg_left hy0 hg0,
               Int.mul_le_mul_of_nonneg_left hy2 hg2]
  · nlinarith [Int.mul_le_mul_of_nonneg_left hy1 hg0,
               Int.mul_le_mul_of_nonneg_left hy3 hg2]

theorem block_lane_exact : 4 * (2 * (2 * 62 * 128) * 31) < 16777216 := by norm_num

-- § token grouping: dot_rows_nt processes tokens in groups of at most 4.

def groupsOf4 : Nat → Nat → List Nat
  | 0, _ => []
  | _, 0 => []
  | fuel + 1, n => min n 4 :: groupsOf4 fuel (n - min n 4)

theorem groupsOf4_cover (fuel n : Nat) (hf : n ≤ 4 * fuel) :
    (groupsOf4 fuel n).foldr (· + ·) 0 = n ∧ ∀ g ∈ groupsOf4 fuel n, 1 ≤ g ∧ g ≤ 4 := by
  induction fuel generalizing n with
  | zero => simp [groupsOf4, Nat.eq_zero_of_le_zero (by omega : n ≤ 0)]
  | succ f ih =>
    cases n with
    | zero => simp [groupsOf4]
    | succ m =>
      have hih : m + 1 - min (m + 1) 4 ≤ 4 * f := by
        rcases Nat.lt_or_ge (m + 1) 4 with hlt | hge
        · rw [Nat.min_eq_left (Nat.le_of_lt hlt)]; omega
        · rw [Nat.min_eq_right hge]; omega
      obtain ⟨h1, h2⟩ := ih _ hih
      simp only [groupsOf4, List.foldr, List.mem_cons]
      refine ⟨by have := Nat.min_le_left (m + 1) 4; omega, ?_⟩
      intro g hg
      rcases hg with rfl | hg
      · exact ⟨by rcases Nat.lt_or_ge (m+1) 4 with hlt | hge
                  · rw [Nat.min_eq_left (Nat.le_of_lt hlt)]; omega
                  · rw [Nat.min_eq_right hge]; norm_num,
               Nat.min_le_right _ _⟩
      · exact h2 g hg

theorem q8k_chunk_offsets (j : Nat) (hj : j < 4) : 64 * j + 64 ≤ 256 := by linarith

end Baloon.IQ512Decode

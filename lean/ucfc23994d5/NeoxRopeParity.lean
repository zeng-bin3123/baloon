set_option linter.unusedVariables false
namespace Ref.Rope
def N_ROT : Nat := 64
def HEAD_DIM : Nat := 256
def HALF : Nat := N_ROT / 2
def MAX_POS : Nat := 32
def ROWS : Nat := 24 * 8
theorem geometry : HALF = 32 ∧ ROWS = 192 ∧ MAX_POS * HALF * 2 = 2048 ∧ N_ROT ≤ HEAD_DIM :=
  ⟨rfl, rfl, rfl, by exact (by decide)⟩
theorem table_index (p i : Nat) (hp : p < MAX_POS) (hi : i < HALF) : p * HALF + i < MAX_POS * HALF := by
  simp only [MAX_POS, HALF, N_ROT] at *; omega
theorem freq_exponent (i : Nat) (hi : i < HALF) : 2 * i < N_ROT := by
  simp only [HALF, N_ROT] at *; omega
theorem rows_cover_positions (p : Nat) (hp : p < MAX_POS) : ∃ r, r < ROWS ∧ r % MAX_POS = p :=
  ⟨p, by simp only [ROWS, MAX_POS]; omega, Nat.mod_eq_of_lt hp⟩
def rotNeox (f g h : Nat → Int) (d : Nat) : Int :=
  if d < HALF then f d * g d - f (d + HALF) * h d
  else if d < N_ROT then f (d - HALF) * h (d - HALF) + f d * g (d - HALF)
  else f d
def rotAdj (f g h : Nat → Int) (d : Nat) : Int :=
  if d < N_ROT then
    if d % 2 = 0 then f d * g (d / 2) - f (d + 1) * h (d / 2)
    else f (d - 1) * h (d / 2) + f d * g (d / 2)
  else f d
theorem tail_passthrough (x c s : Nat → Int) (d : Nat) (h : N_ROT ≤ d) : rotNeox x c s d = x d := by
  have h1 : ¬ d < HALF := by simp only [HALF, N_ROT]; omega
  have h2 : ¬ d < N_ROT := Nat.not_lt.mpr h
  simp [rotNeox, h1, h2]
theorem neox_first (x c s : Nat → Int) (i : Nat) (h : i < HALF) : rotNeox x c s i = x i * c i - x (i + HALF) * s i := by
  unfold rotNeox; simp [h]
theorem neox_second (x c s : Nat → Int) (i : Nat) (h : i < HALF) : rotNeox x c s (i + HALF) = x i * s i + x (i + HALF) * c i := by
  have h1 : ¬ (i + HALF < HALF) := Nat.not_lt.mpr (Nat.le_add_left _ _)
  have h2 : i + HALF < N_ROT := by simp only [HALF, N_ROT] at *; omega
  simp [rotNeox, h1, h2]
def e0 : Nat → Int := fun d => if d = 0 then 1 else 0
theorem neox_basis_support (c s : Nat → Int) (d : Nat) (hd0 : d ≠ 0) (hdh : d ≠ HALF) : rotNeox e0 c s d = 0 := by
  unfold rotNeox e0
  split
  · simp [hd0, show d + HALF ≠ 0 from by omega]
  · split
    · simp [hd0, show d - HALF ≠ 0 from by simp only [HALF, N_ROT] at *; omega]
    · simp [hd0]
theorem neox_dim1_still (c s : Nat → Int) : rotNeox e0 c s 1 = 0 := by
  exact neox_basis_support c s 1 (by decide) (by decide)
theorem neox_half_moves (c s : Nat → Int) : rotNeox e0 c s HALF = s 0 := by
  have h := neox_second e0 c s 0 (by decide)
  simp [e0, HALF, N_ROT] at h; exact h
theorem adjacent_dim1_moves (c s : Nat → Int) : rotAdj e0 c s 1 = s 0 := by
  unfold rotAdj e0 N_ROT; simp
theorem conventions_differ (c s : Nat → Int) (h : s 0 ≠ 0) : rotNeox e0 c s 1 ≠ rotAdj e0 c s 1 := by
  rw [neox_dim1_still, adjacent_dim1_moves]; intro heq; exact h heq.symm
theorem pair_norm (a b c s : Int) : (a * c - b * s) * (a * c - b * s) + (a * s + b * c) * (a * s + b * c) = (a * a + b * b) * (c * c + s * s) := by ring
theorem pos0_identity (x : Nat → Int) (d : Nat) : rotNeox x (fun _ => 1) (fun _ => 0) d = x d := by
  simp [rotNeox]
theorem output_bounded (a b c s : Int) (hc : c.natAbs ≤ 1) (hs : s.natAbs ≤ 1) : (a * c - b * s).natAbs ≤ a.natAbs + b.natAbs := by
  have h1 : (a * c).natAbs ≤ a.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hc) (by simp)
  have h2 : (b * s).natAbs ≤ b.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hs) (by simp)
  exact Nat.le_trans (Int.natAbs_sub_le _ _) (by omega)
theorem pairing_error_is_order_one (c s : Nat → Int) (h : s 0 ≠ 0) : 1 ≤ (rotNeox e0 c s HALF - rotNeox e0 c s 1).natAbs := by
  rw [neox_half_moves, neox_dim1_still]; simp only [sub_zero]
  exact Int.natAbs_pos.mpr h
end Ref.Rope

set_option linter.unusedVariables false
namespace Ref.Rope
def N_ROT : Nat := 64
def HEAD_DIM : Nat := 256
def HALF : Nat := 32
def MAX_POS : Nat := 32
def ROWS : Nat := 192
theorem geometry : HALF = 32 ∧ ROWS = 192 ∧ MAX_POS * HALF * 2 = 2048 ∧ N_ROT ≤ HEAD_DIM := by native_decide
-- Use distinct names hH, hM to avoid shadowing issues
theorem table_index (p i : Nat) (hp : p < MAX_POS) (hi : i < HALF) : p * HALF + i < MAX_POS * HALF := by
  have hH : HALF = 32 := rfl; have hM : MAX_POS = 32 := rfl; omega
theorem freq_exponent (i : Nat) (hi : i < HALF) : 2 * i < N_ROT := by
  have hH : HALF = 32 := rfl; have hN : N_ROT = 64 := rfl; omega
theorem rows_cover_positions (p : Nat) (hp : p < MAX_POS) : ∃ r, r < ROWS ∧ r % MAX_POS = p :=
  ⟨p, Nat.lt_of_lt_of_le hp (by native_decide), Nat.mod_eq_of_lt hp⟩
def rotNeox (x c s : Nat → Int) (d : Nat) : Int :=
  let h := HALF; let nr := N_ROT
  if d < h then x d * c d - x (d + h) * s d
  else if d < nr then x (d - h) * s (d - h) + x d * c (d - h)
  else x d
def rotAdj (x c s : Nat → Int) (d : Nat) : Int :=
  let nrot := N_ROT
  if d < nrot then
    if d % 2 = 0 then x d * c (d / 2) - x (d + 1) * s (d / 2)
    else x (d - 1) * s (d / 2) + x d * c (d / 2)
  else x d
-- Use unfold HALF N_ROT to concretize for omega/split_ifs
theorem tail_passthrough (x c s : Nat → Int) (d : Nat) (h : N_ROT ≤ d) : rotNeox x c s d = x d := by
  unfold rotNeox HALF N_ROT at *
  split_ifs with h1 h2 <;> omega
theorem neox_first (x c s : Nat → Int) (i : Nat) (h : i < HALF) : rotNeox x c s i = x i * c i - x (i + HALF) * s i := by
  unfold rotNeox HALF N_ROT at *
  exact if_pos (by omega)
theorem neox_second (x c s : Nat → Int) (i : Nat) (h : i < HALF) : rotNeox x c s (i + HALF) = x i * s i + x (i + HALF) * c i := by
  unfold rotNeox HALF N_ROT at *
  have h1 : ¬(i + 32 < 32) := by omega
  have h2 : i + 32 < 64 := by omega
  simp [h1, h2]
def e0 : Nat → Int := fun n => if n = 0 then 1 else 0
theorem neox_basis_support (c s : Nat → Int) (d : Nat) (hd0 : d ≠ 0) (hdh : d ≠ HALF) : rotNeox e0 c s d = 0 := by
  unfold rotNeox HALF N_ROT at *
  split_ifs with h1 h2
  · -- d < 32: e0 d = 0 since d ≠ 0, e0 (d+32) = 0 since d+32 ≠ 0
    simp only [e0]; rw [if_neg hd0, if_neg (by omega)]; ring
  · -- 32 ≤ d < 64: e0 (d-32) = 0 since d ≠ 32, e0 d = 0
    simp only [e0]
    have hd32 : d - 32 ≠ 0 := by omega
    rw [if_neg hd32, if_neg hd0]; ring
  · -- d ≥ 64: e0 d = 0
    simp only [e0]; rw [if_neg hd0]
theorem neox_dim1_still (c s : Nat → Int) : rotNeox e0 c s 1 = 0 :=
  neox_basis_support c s 1 (by omega) (by unfold HALF; omega)
theorem neox_half_moves (c s : Nat → Int) : rotNeox e0 c s HALF = s 0 := by
  have := neox_second e0 c s 0 (by unfold HALF; omega)
  unfold HALF at this ⊢; simp [e0] at this ⊢; linarith
theorem adjacent_dim1_moves (c s : Nat → Int) : rotAdj e0 c s 1 = s 0 := by
  unfold rotAdj N_ROT e0; simp; ring
theorem conventions_differ (c s : Nat → Int) (h : s 0 ≠ 0) : rotNeox e0 c s 1 ≠ rotAdj e0 c s 1 := by
  rw [neox_dim1_still, adjacent_dim1_moves]; exact Ne.symm h
theorem pos0_identity (x : Nat → Int) (d : Nat) : rotNeox x (fun _ => 1) (fun _ => 0) d = x d := by
  unfold rotNeox HALF N_ROT
  split_ifs with h1 h2 <;> ring
theorem pair_norm (a b c s : Int) : (a * c - b * s) * (a * c - b * s) + (a * s + b * c) * (a * s + b * c) = (a * a + b * b) * (c * c + s * s) := by ring
theorem output_bounded (a b c s : Int) (hc : c.natAbs ≤ 1) (hs : s.natAbs ≤ 1) : (a * c - b * s).natAbs ≤ a.natAbs + b.natAbs := by
  have h1 : (a * c).natAbs ≤ a.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hc) (by simp)
  have h2 : (b * s).natAbs ≤ b.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hs) (by simp)
  exact Nat.le_trans (Int.natAbs_sub_le _ _) (by omega)
theorem pairing_error_is_order_one (c s : Nat → Int) (h : s 0 ≠ 0) : 1 ≤ (rotNeox e0 c s HALF - rotNeox e0 c s 1).natAbs := by
  rw [neox_half_moves, neox_dim1_still]
  simp only [sub_zero]
  have hne : (s 0).natAbs ≠ 0 := Int.natAbs_ne_zero.mpr h
  omega
end Ref.Rope

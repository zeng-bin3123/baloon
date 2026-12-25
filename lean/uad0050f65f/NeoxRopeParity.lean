set_option linter.unusedVariables false
namespace NeoxRopeParity

def nRot : Nat := 64
def headDim : Nat := 256
def halfRot : Nat := 32
def maxPositions : Nat := 32
def totalRows : Nat := 192

theorem dims_check : halfRot * 2 = nRot ∧ totalRows = 24 * 8 ∧ maxPositions * halfRot * 2 = 2048 ∧ nRot + 192 ≤ headDim + 192 := by decide

theorem tbl_in_range (p i : Nat) (hp : p < maxPositions) (hi : i < halfRot) : p * halfRot + i < 1024 := by
  have hp2 : p < 32 := hp; have hi2 : i < 32 := hi; change p * 32 + i < 1024; omega

theorem freq_exp_bound (i : Nat) (hi : i < halfRot) : i + i < nRot := by
  have : halfRot = 32 := rfl; have : nRot = 64 := rfl; subst_vars; omega

theorem all_positions_hit (p : Nat) (hp : p < maxPositions) : ∃ r, r < totalRows ∧ r % 32 = p := by
  have : maxPositions = 32 := rfl; have : totalRows = 192 := rfl; subst_vars
  exact ⟨p, by omega, Nat.mod_eq_of_lt (by omega)⟩

def applyNeox (x c s : Nat → Int) (d : Nat) : Int :=
  if d < halfRot then x d * c d - x (halfRot + d) * s d
  else if d < nRot then x (d - halfRot) * s (d - halfRot) + x d * c (d - halfRot)
  else x d

def applyAdj (x c s : Nat → Int) (d : Nat) : Int :=
  if d < nRot then
    if d % 2 = 0 then x d * c (d / 2) - x (d + 1) * s (d / 2)
    else x (d - 1) * s (d / 2) + x d * c (d / 2)
  else x d

theorem passthrough (x c s : Nat → Int) (d : Nat) (hd : nRot ≤ d) : applyNeox x c s d = x d := by
  have hr : halfRot = 32 := rfl; have hn : nRot = 64 := rfl
  simp only [applyNeox, hr, hn] at *; split_ifs <;> omega

theorem first_half (x c s : Nat → Int) (i : Nat) (h : i < halfRot) :
    applyNeox x c s i = x i * c i - x (halfRot + i) * s i := by
  have : halfRot = 32 := rfl
  simp only [applyNeox, this] at *; simp [show i < 32 from by omega]

theorem second_half (x c s : Nat → Int) (i : Nat) (h : i < halfRot) :
    applyNeox x c s (halfRot + i) = x i * s i + x (halfRot + i) * c i := by
  have hr : halfRot = 32 := rfl; have hn : nRot = 64 := rfl
  simp only [applyNeox, hr, hn] at *
  have h1 : ¬ (32 + i < 32) := by omega
  have h2 : 32 + i < 64 := by omega
  simp [h1, h2]

def basisZero : Nat → Int := fun d => if d = 0 then 1 else 0

theorem neox_e0_vanishes (c s : Nat → Int) (d : Nat) (h1 : d ≠ 0) (h2 : d ≠ halfRot) :
    applyNeox basisZero c s d = 0 := by
  have hr : halfRot = 32 := rfl; have hn : nRot = 64 := rfl
  simp only [applyNeox, basisZero, hr, hn] at *
  split_ifs <;> simp_all <;> omega

theorem dim1_zero_neox (c s : Nat → Int) : applyNeox basisZero c s 1 = 0 :=
  neox_e0_vanishes c s 1 (by omega) (by show 1 ≠ halfRot; decide)

theorem dimHalf_gets_sin (c s : Nat → Int) : applyNeox basisZero c s halfRot = s 0 := by
  have hr : halfRot = 32 := rfl; have hn : nRot = 64 := rfl
  simp only [applyNeox, basisZero, hr, hn]; simp

theorem dim1_gets_sin_adj (c s : Nat → Int) : applyAdj basisZero c s 1 = s 0 := by
  have hn : nRot = 64 := rfl
  simp only [applyAdj, basisZero, hn]; simp

theorem neox_vs_adj_differ (c s : Nat → Int) (hs : s 0 ≠ 0) :
    applyNeox basisZero c s 1 ≠ applyAdj basisZero c s 1 := by
  rw [dim1_zero_neox, dim1_gets_sin_adj]; exact fun e => hs e.symm

theorem zero_angle_identity (x : Nat → Int) (d : Nat) :
    applyNeox x (fun _ => 1) (fun _ => 0) d = x d := by
  have hr : halfRot = 32 := rfl; have hn : nRot = 64 := rfl
  simp only [applyNeox, hr, hn]; split_ifs <;> simp

theorem rotation_norm_sq (a b c s : Int) :
    (a*c - b*s)*(a*c - b*s) + (a*s + b*c)*(a*s + b*c) = (a*a + b*b)*(c*c + s*s) := by ring

theorem elem_bound (a b c s : Int) (hc : c.natAbs ≤ 1) (hs : s.natAbs ≤ 1) :
    (a*c - b*s).natAbs ≤ a.natAbs + b.natAbs := by
  have := Int.natAbs_sub_le (a*c) (b*s)
  have h1 : (a*c).natAbs ≤ a.natAbs := by
    rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hc) (by simp)
  have h2 : (b*s).natAbs ≤ b.natAbs := by
    rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hs) (by simp)
  omega

theorem structural_error_large (c s : Nat → Int) (hs : s 0 ≠ 0) :
    1 ≤ (applyNeox basisZero c s halfRot - applyNeox basisZero c s 1).natAbs := by
  rw [dimHalf_gets_sin, dim1_zero_neox]; simp; omega

end NeoxRopeParity

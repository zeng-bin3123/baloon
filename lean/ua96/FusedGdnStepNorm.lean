/-!
Fused GDN step+norm kernel geometry: state tiling, conv shift algebra,
and alpha/beta projection indexing for the gated-delta-net kernels.
-/

namespace Ref.FusedGdn

def S : Nat := 128
def RG : Nat := 4
def RPG : Nat := 32

theorem rpg_def : S / RG = RPG := by
  unfold S RG RPG; norm_num

theorem rows_cover : RG * RPG = S := by
  unfold RG RPG S; norm_num

theorem threads_per_block : S * RG = 512 := by
  unfold S RG; norm_num

theorem warps_of_group0 : S / 32 = 4 := by
  unfold S; norm_num

theorem wsum_big_enough : 4 ≤ S * RG / 32 := by
  unfold S RG; norm_num

/-- Row of the state handled by (row group, register index). -/
def rowOf : Nat → Nat → Nat := fun rg r => rg * RPG + r

theorem rowOf_lt (rg r : Nat) (hg : rg < 4) (hr : r < 32) : rowOf rg r < 128 := by
  unfold rowOf RPG; omega

theorem rowOf_inj (rg r rg' r' : Nat) (hr : r < 32) (hr' : r' < 32)
    (h : rowOf rg r = rowOf rg' r') : rg = rg' ∧ r = r' := by
  unfold rowOf RPG at h; constructor <;> omega

theorem rowOf_surj (i : Nat) (hi : i < 128) :
    ∃ rg r, rg < 4 ∧ r < 32 ∧ rowOf rg r = i :=
  ⟨i / 32, i % 32, by omega, by omega, by unfold rowOf RPG; omega⟩

theorem state_addr_lt (row head col h_v : Nat) (hrow : row < 128) (hh : head < h_v) (hc : col < 128) :
    (row * h_v + head) * 128 + col < 128 * h_v * 128 := by
  nlinarith [show row * h_v + head < 128 * h_v from by nlinarith]

theorem qk_head_lt (head h_k : Nat) (h : 0 < h_k) : head % h_k < h_k :=
  Nat.mod_lt head h

theorem conv_channel_lt (nb blk t : Nat) (hb : blk < nb) (ht : t < 128) : blk * 128 + t < nb * 128 := by
  nlinarith

def convShift (_h0 h1 h2 x : Int) : Int × Int × Int := (h1, h2, x)

def convOut (h0 h1 h2 x w0 w1 w2 w3 : Int) : Int := (h0 * w0) + (h1 * w1) + (h2 * w2) + (x * w3)

theorem convShift_newest (h0 h1 h2 x : Int) : (convShift h0 h1 h2 x).2.2 = x := by rfl

theorem convShift_oldest (h0 h1 h2 x : Int) : (convShift h0 h1 h2 x).1 = h1 := by rfl

theorem convOut_zero_history (x w0 w1 w2 w3 : Int) : convOut 0 0 0 x w0 w1 w2 w3 = x * w3 := by
  simp [convOut]

theorem convShift_twice (h0 h1 h2 x y : Int) :
    (convShift (convShift h0 h1 h2 x).1 (convShift h0 h1 h2 x).2.1 (convShift h0 h1 h2 x).2.2 y).2.1 = x := by
  rfl

theorem hist_addr_inj (c t c' t' : Nat) (ht : t < 3) (ht' : t' < 3)
    (h : c * 3 + t = c' * 3 + t') : c = c' ∧ t = t' := by
  constructor <;> omega

theorem weight_addr_inj (c t c' t' : Nat) (ht : t < 4) (ht' : t' < 4)
    (h : c * 4 + t = c' * 4 + t') : c = c' ∧ t = t' := by
  constructor <;> omega

theorem ab_rows_covered (h_v row : Nat) (h : row < 2 * h_v) : row / 8 < (2 * h_v + 7) / 8 := by
  have : row / 8 * 8 ≤ row := Nat.div_mul_le_self row 8
  omega

theorem ab_grid_enough (h_v : Nat) : 2 * h_v ≤ (2 * h_v + 7) / 8 * 8 := by
  suffices h : 2 * h_v ≤ (2 * h_v + 7) / 8 * 8 from h; omega

/-- Row selector of the stacked projection. -/
def abRow : Nat → Nat → Nat := fun h_v row =>
  if row ≥ h_v then row - h_v else row

theorem abRow_lt (h_v row : Nat) (h : row < 2 * h_v) : abRow h_v row < h_v := by
  simp only [abRow]; split <;> omega

theorem ab_chunks_exact (n : Nat) (h : n % 8 = 0) : n / 8 * 8 = n := by
  exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)

theorem delta_write_exact (dec s v : Int) : dec * s + (v - dec * s * 1) * 1 = v := by
  linarith

end Ref.FusedGdn

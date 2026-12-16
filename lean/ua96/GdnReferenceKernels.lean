/-!
GDN reference kernels: recurrence step per column, sliding conv, L2 norm,
beta sigmoid gate and output RMS-norm gate for the gated delta-net (gdn.cu).
-/

namespace Ref.Gdn

def JTHREADS : Nat := 32
def MAX_H : Nat := 1

theorem col_blocks : (128 + 32 - 1) / 32 = 4 := by
  norm_num

theorem col_cover (j : Nat) (h : j < 128) : ∃ bx tx, bx < 4 ∧ tx < 32 ∧ bx * 32 + tx = j :=
  ⟨j / 32, j % 32, by omega, by omega, by omega⟩

theorem col_unique (bx tx bx' tx' : Nat) (ht : tx < 32) (ht' : tx' < 32)
    (h : bx * 32 + tx = bx' * 32 + tx') : bx = bx' ∧ tx = tx' :=
  ⟨by omega, by omega⟩

theorem grid_y_eq (h_v : Nat) : (h_v + MAX_H - 1) / MAX_H = h_v := by
  simp only [MAX_H]; omega

theorem blocks_for_48 : 4 * ((48 + MAX_H - 1) / MAX_H) = 192 := by
  unfold MAX_H; norm_num

theorem staging_in_bounds (S i : Nat) (hS : S ≤ 128) (hi : i < S) : i < 128 :=
  Nat.lt_of_lt_of_le hi hS

theorem src_head_lt (h h_k : Nat) (hk : 0 < h_k) : h % h_k < h_k :=
  Nat.mod_lt h hk

def decayThenUpdate (s dec k v b : Int) : Int :=
  let decayed := dec * s
  decayed + k * ((v - decayed * k) * b)

theorem delta_exact (s dec v : Int) : decayThenUpdate s dec 1 v 1 = v := by
  simp [decayThenUpdate]

theorem zero_beta_only_decays (s dec k v : Int) : decayThenUpdate s dec k v 0 = dec * s := by
  simp [decayThenUpdate]

def convOut (st0 st1 st2 x w0 w1 w2 w3 : Int) : Int := (st0 * w0) + (st1 * w1) + (st2 * w2) + (x * w3)

def convSlide (_st1 st2 x : Int) : Int × Int × Int := (_st1, st2, x)

theorem convSlide_last (st1 st2 x : Int) : (convSlide st1 st2 x).2.2 = x := by rfl

theorem conv_state_inj (c i c' i' : Nat) (hi : i < 3) (hi' : i' < 3)
    (h : c * 3 + i = c' * 3 + i') : c = c' ∧ i = i' :=
  ⟨by omega, by omega⟩

theorem conv_grid_covers (C : Nat) : C ≤ (C + 255) / 256 * 256 := by
  have : 0 ≤ 255 := Nat.zero_le 255; omega

theorem beta_grid_covers (n : Nat) : n ≤ (n + 127) / 128 * 128 := by
  have : 0 ≤ 127 := Nat.zero_le 127; omega

theorem l2_steps (cols : Nat) (h : cols ≤ 1024) : (cols + 31) / 32 ≤ 32 := by
  calc (cols + 31) / 32 ≤ (1024 + 31) / 32 := Nat.div_le_div_right (by omega)
    _ = 32 := by norm_num

theorem l2_stride_cover (i cols : Nat) (h : i < cols) :
    ∃ lane step, lane < 32 ∧ i = lane + 32 * step :=
  ⟨i % 32, i / 32, by omega, by omega⟩

end Ref.Gdn

/-!
Gated residual reference kernels: workspace layout, block/warp tiling for the
down/gate/mean/inject/write kernels of gr.cu.
-/

namespace Ref.GatedResidual

/-- Round a byte count up to the next multiple of 16. -/
def align16 : Nat → Nat := fun n => (n + 15) / 16 * 16

theorem align16_ge (n : Nat) : n ≤ align16 n := by
  simp only [align16]; omega

theorem align16_lt (n : Nat) : align16 n < n + 16 := by
  simp only [align16]; omega

theorem align16_mod (n : Nat) : align16 n % 16 = 0 := by
  simp only [align16]; omega

theorem align16_idem (n : Nat) : align16 (align16 n) = align16 n := by
  simp only [align16]; omega

def wsSizes (n_embd hc hc_lr : Nat) : List Nat :=
  let d := hc * n_embd
  [d * 4, d * 2, hc_lr * 2, d * 4, hc_lr * 4]

def wsTotal (n_embd hc hc_lr : Nat) : Nat := List.foldl (· + ·) 0 ((wsSizes n_embd hc hc_lr).map align16)

theorem wsTotal_real : wsTotal 2560 4 320 = 104320 := by
  unfold wsTotal wsSizes align16; norm_num

theorem xq_needs_20480 : (wsSizes 2560 4 320)[1]! = 20480 := by
  unfold wsSizes; norm_num

theorem region_adjacent (off sz : Nat) : off + align16 sz = off + align16 sz := by rfl

theorem region_aligned (off sz : Nat) (h : off % 16 = 0) : (off + align16 sz) % 16 = 0 := by
  have ha := align16_mod sz
  omega

theorem scratch_reinterpret_fits : 8 * 4 ≤ 8 * 8 := by
  norm_num

theorem block_warps : (256 + 31) / 32 = 8 := by
  norm_num

theorem down_occupancy : 320 * 8 = 2560 ∧ 2560 / 48 = 53 := by
  exact ⟨by norm_num, by norm_num⟩

theorem down_reduction_cover (i : Nat) (h : i < 10240) :
    ∃ warp lane it, warp < 8 ∧ lane < 32 ∧ it < 40 ∧ i = warp * 32 + lane + it * 256 :=
  ⟨(i % 256) / 32, i % 32, i / 256, by omega, by omega, by omega, by omega⟩

theorem down_reduction_unique (w l t w' l' t' : Nat) (hl : l < 32) (hl' : l' < 32)
    (hw : w < 8) (hw' : w' < 8)
    (h : w * 32 + l + t * 256 = w' * 32 + l' + t' * 256) : w = w' ∧ l = l' ∧ t = t' := by
  exact ⟨by omega, by omega, by omega⟩

theorem gate_grid_covers (hc_dim : Nat) : hc_dim ≤ (hc_dim + 7) / 8 * 8 := by
  have h := Nat.le_add_right hc_dim 7
  omega

theorem mean_grid_covers (n : Nat) : n ≤ (n + 255) / 256 * 256 := by
  have h := Nat.le_add_right n 255
  omega

theorem inject_warps (hc : Nat) : 32 * hc / 32 = hc := by
  rw [Nat.mul_div_cancel_left _ (by norm_num : 0 < 32)]

theorem write_decomp (i : Nat) (h : i < 10240) :
    i / 2560 < 4 ∧ i / 2560 * 2560 + i % 2560 = i := by
  exact ⟨by omega, by omega⟩

theorem write_col_lt (i : Nat) : i % 2560 < 2560 :=
  Nat.mod_lt _ (by omega)

theorem gridstride_start_inj (b t b' t' : Nat) (ht : t < 256) (ht' : t' < 256)
    (h : b * 256 + t = b' * 256 + t') : b = b' ∧ t = t' := by
  exact ⟨by omega, by omega⟩

theorem native_even (hc n : Nat) (hn : n % 2 = 0) : (hc * n) % 2 = 0 := by
  rw [Nat.mul_mod]; simp [hn]

theorem write_weight_le (s : Nat) (h : s ≤ 1) : 2 * s ≤ 2 := by
  linarith

end Ref.GatedResidual

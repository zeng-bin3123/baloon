/-!
# MODULE: prefill_kernels_indexing
SOURCES: src/prefill/kernels.cu
CUDA prefill kernels: BF16, router, residual, blob layout, KV append, q/gate split.
-/
namespace Ref.PrefillKernelsIndexing

@[inline] def bf (u : Nat) : Nat := (u + 0x7FFF + (u / 0x10000) % 2) / 0x10000

theorem bf_below (u : Nat) (h : u % 65536 < 32768) : bf u = u / 65536 := by
  simp only [bf]; omega

theorem bf_above (u : Nat) (h : 32768 < u % 65536) : bf u = u / 65536 + 1 := by
  simp only [bf]; omega

theorem bf_tie_even (u : Nat) (h : u % 65536 = 32768) : bf u % 2 = 0 := by
  simp only [bf]
  have hu : u = 65536 * (u / 65536) + 32768 := by omega
  rcases Nat.mod_two_eq_zero_or_one (u / 65536) with h0 | h1
  · omega
  · omega

theorem bf_within_one (u : Nat) : u / 65536 ≤ bf u ∧ bf u ≤ u / 65536 + 1 := by
  simp only [bf]; omega

@[reducible] def better (v i v' i' : Nat) : Prop := v > v' ∨ (v = v' ∧ i < i')

theorem better_irrefl (v i : Nat) : ¬ better v i v i := by simp only [better]; omega

theorem better_asymm (v i v' i' : Nat) (h : better v i v' i') : ¬ better v' i' v i := by
  simp only [better] at *; omega

theorem better_total (v i v' i' : Nat) (h : i ≠ i') : better v i v' i' ∨ better v' i' v i := by
  simp only [better]; omega

theorem expert_id_roundtrip (lane i : Nat) (h : lane < 32) :
    (lane + 32 * i) % 32 = lane ∧ (lane + 32 * i) / 32 = i :=
  ⟨by omega, by omega⟩

theorem expert_id_lt (lane i : Nat) (hl : lane < 32) (hi : i < 16) : lane + 32 * i < 512 := by linarith

theorem expert_id_surj (e : Nat) (h : e < 512) : e % 32 < 32 ∧ e / 32 < 16 ∧ e % 32 + 32 * (e / 32) = e :=
  ⟨by omega, by omega, by omega⟩

theorem residual_decomp (i : Nat) :
    i = (i / 10240) * 10240 + ((i % 10240) / 2560) * 2560 + i % 2560 ∧ (i % 10240) / 2560 < 4 :=
  ⟨by omega, by omega⟩

theorem broadcast_same_d (i : Nat) : i % 2560 = (i % 10240) % 2560 :=
  (Nat.mod_mod_of_dvd i (by decide)).symm

@[inline] def blocksFor (n : Nat) : Nat := (n + 255) / 256

theorem blocksFor_cover (n : Nat) : n ≤ blocksFor n * 256 := by simp only [blocksFor]; omega

theorem blocksFor_tight (n : Nat) : blocksFor n * 256 < n + 256 := by simp only [blocksFor]; omega

theorem blob_off_d_codes : 1280 * 640 = 819200 := by norm_num

theorem blob_off_gu_sc : 1280 * 640 + 2560 * 160 = 1228800 := by norm_num

theorem blob_off_d_sc : 1280 * 640 + 2560 * 160 + 1280 * 40 * 2 = 1331200 := by norm_num

theorem blob_total : 1280 * 640 + 2560 * 160 + 1280 * 40 * 2 + 2560 * 10 * 2 = 1382400 := by norm_num

theorem gu_dequant_in_range (row byte : Nat) (hr : row < 1280) (hb : byte < 640) :
    row * 640 + byte < 1280 * 640 ∧
    (row * 40 + byte * 4 / 64) * 2 + 2 ≤ 1280 * 40 * 2 ∧
    row * 2560 + byte * 4 + 3 < 1280 * 2560 :=
  ⟨by omega, by omega, by omega⟩

theorem d_dequant_in_range (row byte : Nat) (hr : row < 2560) (hb : byte < 160) :
    row * 160 + byte < 2560 * 160 ∧
    (row * 10 + byte * 4 / 64) * 2 + 2 ≤ 2560 * 10 * 2 ∧
    row * 640 + byte * 4 + 3 < 2560 * 640 :=
  ⟨by omega, by omega, by omega⟩

theorem code2_lt (c k : Nat) : (c / 2 ^ (2 * k)) % 4 < 4 := Nat.mod_lt _ (by norm_num)

theorem thread_split : 1280 * 640 + 2560 * 160 = 1228800 := by norm_num

theorem kv_z_decode (z : Nat) (h : z < 8) : z / 2 < 4 ∧ (z / 2) * 2 + z % 2 = z :=
  ⟨by omega, by omega⟩

theorem kv_lane_lt (g t : Nat) (hg : g < 4) (ht : t < 64) : g * 64 + t < 256 := by linarith

theorem kv_scale_slot (row g : Nat) (hg : g < 4) : row * 4 + g < (row + 1) * 4 := by linarith

theorem qgate_halves (h d : Nat) (hd : d < 256) :
    h * 512 + d < h * 512 + 256 ∧ h * 512 + 256 + d < (h + 1) * 512 := by constructor <;> nlinarith

theorem swiglu_il_in_row (r k : Nat) (hk : k < 640) : r * 1280 + 2 * k + 1 < (r + 1) * 1280 := by nlinarith

theorem rec_rows (rg r : Nat) (hg : rg < 4) (hr : r < 32) : rg * 32 + r < 128 := by linarith

theorem rope_pair_in_block (p : Nat) (h : p < 32) : p + 32 < 64 := by linarith

theorem gather_units (width : Nat) (h : width % 8 = 0) : width / 8 * 8 = width :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)

end Ref.PrefillKernelsIndexing

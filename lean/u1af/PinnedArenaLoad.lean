/-!
# MODULE: pinned_arena_load
SOURCES: src/core/pinned.cu
Pinned host arena: uniform slice bounds, pinned/locked split, expert load ranges, bandwidth probe.
-/
namespace Ref.PinnedArenaLoad

@[inline] def bnd (slice i : Nat) : Nat := i * slice

theorem bnd_step (slice i : Nat) : bnd slice (i + 1) = bnd slice i + slice := by
  simp only [bnd]; ring

theorem bnd_last_le (bytes slice : Nat) : bnd slice (bytes / slice) ≤ bytes := by
  simp only [bnd]; exact Nat.div_mul_le_self bytes slice

theorem slice_in_arena (bytes slice i : Nat) (h : i < bytes / slice) : bnd slice i + slice ≤ bytes := by
  have := bnd_step slice i; have := bnd_last_le bytes slice
  have : bnd slice (i + 1) ≤ bnd slice (bytes / slice) := by simp only [bnd]; exact Nat.mul_le_mul_right _ (by omega)
  omega

theorem no_tail_iff (bytes slice : Nat) (h : bytes % slice = 0) : bnd slice (bytes / slice) = bytes := by
  simp only [bnd]; exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)

theorem pinned_locked_cover (capacity registered locked : Nat) (hr : registered ≤ capacity)
    (hl : locked = capacity - registered) : registered + locked = capacity := by
  subst hl; omega

theorem unlock_matches_lock (registered : Nat) : registered + 0 = registered := by simp

theorem registered_le (bytes slice c : Nat) (h : c ≤ bytes / slice) : bnd slice c ≤ bytes := by
  have : bnd slice c ≤ bnd slice (bytes / slice) := by simp only [bnd]; exact Nat.mul_le_mul_right _ h
  exact le_trans this (bnd_last_le bytes slice)

@[inline] def layerOff (per L : Nat) : Nat := L * per

theorem layer_abut (per L : Nat) : layerOff per (L + 1) = layerOff per L + per := by
  simp only [layerOff]; ring

theorem layer_in_file (per L layers : Nat) (h : L < layers) : layerOff per L + per ≤ layers * per := by
  simp only [layerOff]; nlinarith

theorem layers_disjoint (per a b : Nat) (h : a < b) : layerOff per a + per ≤ layerOff per b := by
  simp only [layerOff]; nlinarith

@[reducible] def step (chunk remaining : Nat) : Nat := min chunk remaining

theorem step_progress (chunk rem : Nat) (hc : 0 < chunk) (hr : 0 < rem) :
    0 < step chunk rem ∧ step chunk rem ≤ rem ∧ rem - step chunk rem < rem := by
  unfold step; constructor <;> [exact Nat.lt_min.mpr ⟨hc, hr⟩; constructor <;> [exact min_le_right ..; omega]]

theorem write_in_layer (off pos layerBytes chunk : Nat) (h : pos ≤ layerBytes) :
    off + pos + step chunk (layerBytes - pos) ≤ off + layerBytes := by
  unfold step; have := min_le_right chunk (layerBytes - pos); omega

@[inline] def moved (bytes chunk : Nat) : Nat := bytes / chunk * chunk

theorem moved_le (bytes chunk : Nat) : moved bytes chunk ≤ bytes := by
  simp only [moved]; exact Nat.div_mul_le_self bytes chunk

theorem moved_eq_iff (bytes chunk : Nat) (h : bytes % chunk = 0) : moved bytes chunk = bytes := by
  simp only [moved]; exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)

end Ref.PinnedArenaLoad

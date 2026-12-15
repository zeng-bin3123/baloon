/-!
# MODULE: gdn_qsa_layer_geometry
SOURCES: include/ref/core/layer.hpp
Layer-type split, conv channel layout, q/gate halves, INT8 KV, stage split, PLE row bytes.
-/
namespace GdnQsaLayerGeometry

@[reducible] def isQsa (i : Nat) : Bool := i % 4 == 3

theorem qsa_count : ((List.range 48).filter isQsa).length = 12 := by
  unfold isQsa; decide

theorem gdn_count : ((List.range 48).filter (fun i => !isQsa i)).length = 36 := by
  unfold isQsa; decide

theorem conv_channels : 16 * 128 + 16 * 128 + 48 * 128 = 10240 := by norm_num

theorem l2norm_heads : 16 + 16 = 32 := by norm_num

@[inline] def qIdx (hd h d : Nat) : Nat := h * (2 * hd) + d

@[inline] def gIdx (hd h d : Nat) : Nat := h * (2 * hd) + hd + d

theorem gIdx_lt {nh hd h d : Nat} (hh : h < nh) (hd' : d < hd) : gIdx hd h d < nh * (2 * hd) := by
  unfold gIdx; nlinarith [Nat.succ_le_of_lt hh]

theorem qIdx_lt {nh hd h d : Nat} (hh : h < nh) (hd' : d < hd) : qIdx hd h d < nh * (2 * hd) := by
  unfold qIdx; nlinarith [Nat.succ_le_of_lt hh]

theorem q_gate_disjoint {hd h d d' : Nat} (hd' : d < hd) : qIdx hd h d ≠ gIdx hd h d' := by
  unfold qIdx gIdx; omega

@[simp] def stages : Nat → List Nat
  | 1 => [0, 1, 2]
  | 2 => [3, 4]
  | _ => [0, 1, 2, 3, 4]

theorem halves_cover : stages 1 ++ stages 2 = stages 0 := by rfl

theorem halves_disjoint : ∀ s ∈ stages 1, s ∉ stages 2 := by
  intro s hs; fin_cases hs <;> simp [stages]

@[reducible] def prefixStages (k : Nat) : List Nat := List.range k

theorem prefix_step (k : Nat) : prefixStages (k + 1) = prefixStages k ++ [k] := by
  simp [prefixStages, List.range_succ]

theorem prefix_length (k : Nat) : (prefixStages k).length = k := by
  unfold prefixStages; simp

theorem int8_kv_smaller (m : Nat) : 64 * m + 2 * m ≤ 2 * (64 * m) := by linarith

theorem ple_row_bytes : 16 * 90 = 1440 := by norm_num

end GdnQsaLayerGeometry

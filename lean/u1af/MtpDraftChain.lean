/-!
# MODULE: mtp_draft_chain
SOURCES: include/ref/core/mtp.hpp
MTP draft layer: draft cell placement, attention window, graph-array bounds.
-/
namespace MtpDraftChain

@[inline] def draftCells (p a T : Nat) : List Nat := (List.range (T - 1)).map (fun j => p + a + 1 + j)

theorem draftCells_length (p a T : Nat) : (draftCells p a T).length = T - 1 := by
  unfold draftCells; simp

theorem draftCells_gt {p a T c : Nat} (h : c ∈ draftCells p a T) : p + a < c := by
  unfold draftCells at h; simp at h; obtain ⟨j, _, rfl⟩ := h; omega

@[reducible] def winLo (n w : Nat) : Nat := if w = 0 then 0 else n - w

theorem winLo_le (n w : Nat) : winLo n w ≤ n := by
  simp only [winLo]; split <;> omega

theorem window_bound {n w : Nat} (hw : 0 < w) : n - winLo n w ≤ w := by
  simp only [winLo]; rw [if_neg (by omega)]; omega

theorem window_zero_all (n : Nat) : winLo n 0 = 0 := by rfl

theorem exec_index_lt {T : Nat} (h : T ≤ 8) : T < 9 := Nat.lt_of_le_of_lt h (by norm_num)

theorem experts_vram : 512 * 1382400 < 708000000 := by norm_num

theorem experts_vram_lower : 707000000 < 512 * 1382400 := by norm_num

end MtpDraftChain

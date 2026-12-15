-- NativeRouterTop10: single-block MoE router span/tie/geometry proofs
namespace Ref.NativeRouter

def SpanValid : Nat → Nat → Nat → Prop := fun addr bytes maxAddr =>
  addr ≠ 0 ∧ addr % 4 = 0 ∧ bytes ≤ maxAddr - addr

theorem spanValid_no_wrap (addr bytes maxAddr : Nat) (h : SpanValid addr bytes maxAddr)
    (hle : addr ≤ maxAddr) : addr + bytes ≤ maxAddr := by
  obtain ⟨_, _, hb⟩ := h; omega

theorem spanValid_aligned (addr bytes maxAddr : Nat) (h : SpanValid addr bytes maxAddr) :
    addr % 4 = 0 :=
  And.left (And.right h)

def Overlap : Nat → Nat → Nat → Nat → Prop := fun a an b bn => a < b + bn ∧ b < a + an

theorem overlap_symm (a an b bn : Nat) : Overlap a an b bn ↔ Overlap b bn a an := by
  constructor <;> (intro ⟨h1, h2⟩; exact ⟨h2, h1⟩)

theorem overlap_adjacent (a an bn : Nat) : ¬ Overlap a an (a + an) bn := by
  intro ⟨_, h2⟩; omega

theorem overlap_of_lt (a an b bn : Nat) (h : a + an ≤ b) : ¬ Overlap a an b bn := by
  intro ⟨_, h2⟩; omega

theorem overlap_self (a n : Nat) (hn : 0 < n) : Overlap a n a n :=
  ⟨by omega, by omega⟩

theorem overlap_zero_length_quirk : Overlap 5 0 3 10 :=
  ⟨by omega, by omega⟩

theorem expert_count : (512 : Nat) = 32 * 16 := by omega

theorem block_threads : (32 : Nat) * 8 = 256 := by omega

theorem outputs_fit_warp : (10 : Nat) ≤ 32 := by omega

theorem expert_lt (lane slot : Nat) (hl : lane < 32) (hs : slot < 16) :
    lane + 32 * slot < 512 := by
  show lane + 32 * slot < 512; omega

theorem expert_lane (lane slot : Nat) (hl : lane < 32) :
    (lane + 32 * slot) % 32 = lane := by
  show (lane + 32 * slot) % 32 = lane; omega

theorem expert_slot (lane slot : Nat) (hl : lane < 32) :
    (lane + 32 * slot) / 32 = slot := by
  show (lane + 32 * slot) / 32 = slot; omega

theorem unique_owner (e l l' : Nat) (h : e % 32 = l) (h' : e % 32 = l') : l = l' := by
  calc l = e % 32 := h.symm
    _ = l' := h'

theorem expert_roundtrip (e : Nat) (he : e < 512) :
    e % 32 + 32 * (e / 32) = e ∧ e / 32 < 16 ∧ e % 32 < 32 :=
  ⟨by omega, by omega, by omega⟩

abbrev Beats (v i w j : Nat) : Prop := w < v ∨ (v = w ∧ i < j)

theorem beats_irrefl (v i : Nat) : ¬ Beats v i v i := by unfold Beats; omega

theorem beats_asymm (v i w j : Nat) : Beats v i w j → ¬ Beats w j v i := by
  unfold Beats; omega

theorem beats_trans (a i b j c k : Nat) : Beats a i b j → Beats b j c k → Beats a i c k := by
  unfold Beats; omega

theorem beats_total (v w i j : Nat) (h : i ≠ j) : Beats v i w j ∨ Beats w j v i := by
  unfold Beats; omega

def pick : Nat × Nat → Nat × Nat → Nat × Nat := fun a b =>
  if Beats b.1 b.2 a.1 a.2 then b else a

theorem pick_comm (a b : Nat × Nat) (h : a.2 ≠ b.2) : pick a b = pick b a := by
  simp only [pick]
  rcases beats_total a.1 b.1 a.2 b.2 h with hab | hba
  · rw [if_neg (beats_asymm _ _ _ _ hab), if_pos hab]
  · rw [if_pos hba, if_neg (beats_asymm _ _ _ _ hba)]

theorem clamp_ge (s m : Nat) : m ≤ max s m := Nat.le_max_right s m

theorem clamp_pos (s m : Nat) (hm : 0 < m) : 0 < max s m :=
  Nat.lt_of_lt_of_le hm (Nat.le_max_right s m)

end Ref.NativeRouter

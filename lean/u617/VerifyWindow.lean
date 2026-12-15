/-!
VerifyWindow: token-group split, ring numbering, monotone flag, plan layout, staging, commit rows.
Sources: src/core/verify.cpp
-/
namespace VerifyWindow

-- § token groups (tb_[2], te_[2])

/-- Group begin index (0 for group 0, (T+1)/2 for group 1). -/
def tb (T grp : Nat) : Nat := if grp ≠ 0 then (T + 1) / 2 else 0

/-- Group end index. -/
def te (G T grp : Nat) : Nat := if grp ≠ 0 then T else (if G = 2 then (T + 1) / 2 else T)

theorem groups_tile (T : Nat) : te 2 T 0 = tb T 1 ∧ tb T 0 = 0 ∧ te 2 T 1 = T := by
  simp only [te, tb]

theorem groups_size (T : Nat) : (te 2 T 0 - tb T 0) + (te 2 T 1 - tb T 1) = T := by
  simp only [te, tb]; omega

theorem groups_nonempty (T : Nat) (h : 2 ≤ T) : 0 < te 2 T 0 - tb T 0 ∧ 0 < te 2 T 1 - tb T 1 := by
  simp only [te, tb]; omega

theorem groups_balanced (T : Nat) : te 2 T 1 - tb T 1 ≤ te 2 T 0 - tb T 0 := by
  simp only [te, tb]; omega

theorem single_group (T : Nat) : tb T 0 = 0 ∧ te 1 T 0 = T := by
  simp only [tb, te]

-- § ring numbering (l*G+grp+1)

theorem ring_numbering (k G : Nat) : G * (k / G) + k % G + 1 = k + 1 := by
  have h := Nat.div_add_mod k G; omega

theorem ring_group_lt (k G : Nat) (hG : 0 < G) : k % G < G := Nat.mod_lt k hG

theorem ring_consecutive (G l grp : Nat) (h : grp + 1 < G) :
    G * l + (grp + 1) + 1 = (G * l + grp + 1) + 1 := by linarith

-- § monotone flag (raise_flag / compare-and-swap max)

/-- Apply CAS-max: flag only rises. -/
def raise (cur v : Nat) : Nat := Nat.max cur v

theorem raise_ge_cur (cur v : Nat) : cur ≤ raise cur v := by
  simp only [raise]; omega

theorem raise_ge_val (cur v : Nat) : v ≤ raise cur v := by
  simp only [raise]; omega

theorem raise_comm (c a b : Nat) : raise (raise c a) b = raise (raise c b) a := by
  simp only [raise]; omega

theorem raise_idem (c v : Nat) : raise (raise c v) v = raise c v := by
  simp only [raise]; omega

-- § plan layout (ptr offset: (i32+1)&~1)

/-- i32 offset of pointer array: i32-prefix length rounded up to even. -/
def ptrOff (cap : Nat) : Nat := 2 * ((4 + (cap + 1) + cap + cap + 1) / 2)

theorem ptrOff_even (cap : Nat) : ptrOff cap % 2 = 0 := by
  simp only [ptrOff]; omega

theorem ptrOff_bounds (cap : Nat) :
    4 + (cap + 1) + cap + cap ≤ ptrOff cap ∧ ptrOff cap ≤ 4 + (cap + 1) + cap + cap + 1 := by
  simp only [ptrOff]; omega

/-- Total i32 count of one plan slot. -/
def planI32 (cap : Nat) : Nat := 1 + (cap + 1) + 4 * cap + ptrOff cap

theorem ptr2_ends_at_start2 (cap : Nat) : ptrOff cap + 2 * cap + 2 * cap = ptrOff cap + 4 * cap := by
  linarith

theorem start2_fits (cap : Nat) : ptrOff cap + 4 * cap + (cap + 1) < planI32 cap := by
  simp only [planI32]; omega

-- § staging split

/-- Staging blobs per group (S/2 when split, S when single). -/
def stagePer (G S : Nat) : Nat := if G ≠ 2 then S else S / 2

theorem stage_window_fits (G S grp : Nat) (hG : G = 1 ∨ G = 2) (hg : grp < G) :
    grp * stagePer G S + stagePer G S ≤ S := by
  rcases hG with rfl | rfl
  · have : grp = 0 := by omega
    subst this; simp only [stagePer, show (1 : Nat) ≠ 2 from by omega]
  · have : grp = 0 ∨ grp = 1 := by omega
    rcases this with rfl | rfl <;> simp only [stagePer, show (2 : Nat) ≠ 2 from by omega,
      show ¬(2 : Nat) ≠ 2 from by omega] <;> omega

theorem stage_windows_disjoint (S : Nat) : 0 * stagePer 2 S + stagePer 2 S ≤ 1 * stagePer 2 S := by
  linarith

-- § commit rows

/-- Commit-array entry for slot t: position or -1. -/
def commitEntry (pos0 : Int) (nKeep t : Nat) : Int := if nKeep ≤ t then -1 else pos0 + t

theorem commit_kept (pos0 : Int) (nKeep t : Nat) (h : t < nKeep) : commitEntry pos0 nKeep t = pos0 + t := by
  simp only [commitEntry]; rw [if_neg (by omega)]

theorem commit_dropped (pos0 : Int) (nKeep t : Nat) (h : nKeep ≤ t) : commitEntry pos0 nKeep t = -1 := by
  simp only [commitEntry]; rw [if_pos h]

theorem commit_last_index (nKeep : Nat) (h : 1 ≤ nKeep) : nKeep - 1 < nKeep :=
  Nat.sub_lt (by linarith) (by norm_num)

end VerifyWindow

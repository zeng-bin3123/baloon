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

/-- `winv::group_begin`: only group 1 of a split window starts past 0, at `tb(T, 1)`. -/
def groupBegin (T G grp : Nat) : Nat := if G = 2 ∧ grp = 1 then tb T 1 else 0

/-- `winv::group_end`: group 1 of a split window ends at T, everything else at `te0(T, G)`. -/
def groupEnd (T G grp : Nat) : Nat := if G = 2 ∧ grp = 1 then T else te G T 0

/-- For every group `Verifier` accepts (`groups ∈ {1,2}`, `group < groups`) the helpers agree with `tb`/`te`. -/
theorem groupBegin_eq_tb (T G grp : Nat) (hG : G = 1 ∨ G = 2) (hg : grp < G) :
    groupBegin T G grp = tb T grp ∧ groupEnd T G grp = te G T grp := by
  rcases hG with rfl | rfl
  · have : grp = 0 := by omega
    subst this; simp [groupBegin, groupEnd, tb, te]
  · have : grp = 0 ∨ grp = 1 := by omega
    rcases this with rfl | rfl <;> simp [groupBegin, groupEnd, tb, te]

/-- `capture_commit` rows: in a split window, group 0's `row_end` is group 1's `row_begin`, and the
two `[row_begin, row_end)` ranges cover `[0, T)` with no gap. -/
theorem commit_rows_cover (T : Nat) :
    groupBegin T 2 0 = 0 ∧ groupEnd T 2 0 = groupBegin T 2 1 ∧ groupEnd T 2 1 = T ∧
    (groupEnd T 2 0 - groupBegin T 2 0) + (groupEnd T 2 1 - groupBegin T 2 1) = T := by
  simp [groupBegin, groupEnd, tb, te]; omega

/-- With `T ≥ 2` neither group of a split window is empty, and group 0 takes the ceiling half. -/
theorem commit_rows_split (T : Nat) (h : 2 ≤ T) :
    0 < groupEnd T 2 1 - groupBegin T 2 1 ∧
    groupEnd T 2 1 - groupBegin T 2 1 ≤ groupEnd T 2 0 - groupBegin T 2 0 := by
  simp [groupBegin, groupEnd, tb, te]; omega

/-- An unsplit window (`groups == 1`) commits all T rows in group 0. -/
theorem commit_rows_single (T : Nat) : groupBegin T 1 0 = 0 ∧ groupEnd T 1 0 = T := by
  simp [groupBegin, groupEnd, te]

-- § ring numbering (l*G+grp+1)

theorem ring_numbering (k G : Nat) : G * (k / G) + k % G + 1 = k + 1 := by
  have h := Nat.div_add_mod k G; omega

theorem ring_group_lt (k G : Nat) (hG : 0 < G) : k % G < G := Nat.mod_lt k hG

/-- `winv::ring_of`, `ring_of_k`, `layer_of`, `group_of`. -/
def ringOf (layer grp G : Nat) : Nat := layer * G + grp + 1
def ringOfK (k : Nat) : Nat := k + 1
def layerOf (k G : Nat) : Nat := k / G
def groupOf (k G : Nat) : Nat := k % G

/-- `capture` numbers slot k by `ring_of_k(k)`, `publish_plan` by `ring_of(layer_of k, group_of k)`: same ring. -/
theorem ring_capture_eq_publish (k G : Nat) : ringOf (layerOf k G) (groupOf k G) G = ringOfK k := by
  simp only [ringOf, ringOfK, layerOf, groupOf]
  have h := Nat.div_add_mod k G
  rw [Nat.mul_comm] at h; omega

/-- The next group of the same layer gets the next ring. -/
theorem ring_next_group (layer grp G : Nat) (h : grp + 1 < G) :
    ringOf layer (grp + 1) G = ringOf layer grp G + 1 := by
  simp only [ringOf]; omega

-- § monotone flag (raise_flag / compare-and-swap max)

/-- `Verifier::raise_flag`: `while (cur < v && !flag_.compare_exchange_weak(cur, v))` — the loop stores
`v` only while the flag is below it, and leaves a flag already at or above `v` untouched. -/
def raise (cur v : Nat) : Nat := if cur < v then v else cur

/-- The CAS loop computes the maximum, whatever order the racing writers win in. -/
theorem raise_eq_max (cur v : Nat) : raise cur v = max cur v := by
  simp only [raise]; split <;> omega

theorem raise_ge_cur (cur v : Nat) : cur ≤ raise cur v := by
  rw [raise_eq_max]; omega

theorem raise_ge_val (cur v : Nat) : v ≤ raise cur v := by
  rw [raise_eq_max]; omega

theorem raise_comm (c a b : Nat) : raise (raise c a) b = raise (raise c b) a := by
  simp only [raise_eq_max]; omega

theorem raise_idem (c v : Nat) : raise (raise c v) v = raise c v := by
  simp only [raise_eq_max]; omega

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

/-- `plan_layout`: `ptr2 = ptr + 2*cap`, `start2 = ptr2 + 2*cap` (a u64 entry spans two int32). -/
def planPtr2 (cap : Nat) : Nat := ptrOff cap + 2 * cap
def planStart2 (cap : Nat) : Nat := planPtr2 cap + 2 * cap

/-- The two u64 pointer arrays sit back to back from the even `ptr` offset, so `start2` is 4·cap past it
and every u64 slot stays 8-byte aligned. -/
theorem plan_ptr_arrays (cap : Nat) :
    planStart2 cap = ptrOff cap + 4 * cap ∧ planPtr2 cap % 2 = 0 ∧ planStart2 cap % 2 = 0 := by
  have := ptrOff_even cap
  simp only [planStart2, planPtr2]; omega

theorem start2_fits (cap : Nat) : planStart2 cap + (cap + 1) < planI32 cap := by
  simp only [planStart2, planPtr2, planI32]; omega

-- § staging split

/-- Staging blobs per group (S/2 when split, S when single). -/
def stagePer (G S : Nat) : Nat := if G ≠ 2 then S else S / 2

theorem stage_window_fits (G S grp : Nat) (hG : G = 1 ∨ G = 2) (hg : grp < G) :
    grp * stagePer G S + stagePer G S ≤ S := by
  rcases hG with rfl | rfl
  · have : grp = 0 := by omega
    subst this; simp [stagePer]
  · have : grp = 0 ∨ grp = 1 := by omega
    rcases this with rfl | rfl <;> simp [stagePer] <;> omega

theorem stage_windows_disjoint (S : Nat) : 0 * stagePer 2 S + stagePer 2 S ≤ 1 * stagePer 2 S := by
  simp [stagePer]

-- § commit rows

/-- Commit-array entry for slot t: position or -1. -/
def commitEntry (pos0 : Int) (nKeep t : Nat) : Int := if nKeep ≤ t then -1 else pos0 + t

theorem commit_kept (pos0 : Int) (nKeep t : Nat) (h : t < nKeep) : commitEntry pos0 nKeep t = pos0 + t := by
  simp only [commitEntry]; rw [if_neg (by omega)]

theorem commit_dropped (pos0 : Int) (nKeep t : Nat) (h : nKeep ≤ t) : commitEntry pos0 nKeep t = -1 := by
  simp only [commitEntry]; rw [if_pos h]

theorem commit_last_index (nKeep : Nat) (h : 1 ≤ nKeep) : nKeep - 1 < nKeep :=
  Nat.sub_lt (by omega) (by omega)

end VerifyWindow

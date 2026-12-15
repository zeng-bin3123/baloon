/-!
# MODULE: session_token_loop
SOURCES: include/ref/core/session.hpp
One token through 48 layers: state indexing, graph launches, dump_layers layout, scratch teardown.
-/
namespace SessionTokenLoop

@[reducible] def isQsa (l : Nat) : Prop := l % 4 = 3

@[inline] def gdnIdx (l : Nat) : Nat := l - l / 4

@[inline] def qsaIdx (l : Nat) : Nat := l / 4

theorem gdnIdx_lt {l : Nat} (hl : l < 48) (hg : l % 4 ≠ 3) : gdnIdx l < 36 := by
  simp only [gdnIdx]; omega

theorem qsaIdx_lt {l : Nat} (hl : l < 48) : qsaIdx l < 12 := by
  simp only [qsaIdx]; omega

theorem gdnIdx_injective {l1 l2 : Nat} (h1 : l1 % 4 ≠ 3) (h2 : l2 % 4 ≠ 3)
    (h : gdnIdx l1 = gdnIdx l2) : l1 = l2 := by
  simp only [gdnIdx] at h; omega

theorem qsaIdx_injective {l1 l2 : Nat} (h1 : l1 % 4 = 3) (h2 : l2 % 4 = 3)
    (h : qsaIdx l1 = qsaIdx l2) : l1 = l2 := by
  simp only [qsaIdx] at h; omega

@[reducible] def launchesFull (n : Nat) : Nat := 2 * n

@[reducible] def launchesPreOnly (n : Nat) : Nat := n

theorem full_is_96 : launchesFull 48 = 96 := by rfl

theorem replay_omits_post {n : Nat} (h : 0 < n) : launchesPreOnly n < launchesFull n := by
  simp only [launchesPreOnly, launchesFull]; omega

theorem prefix_index_lt {k : Nat} (h1 : 1 ≤ k) (h2 : k ≤ 5) : k - 1 < 5 := by
  have : k ≤ 5 := h2; omega

@[inline] def slotOff (stride s : Nat) : Nat := s * stride

theorem dump_slot_in_bounds {stride n l : Nat} (hl : l < n) :
    slotOff stride (l + 1) + stride ≤ (n + 1) * stride := by
  simp only [slotOff]; nlinarith

theorem dump_slots_abut (stride s : Nat) : slotOff stride s + stride = slotOff stride (s + 1) := by
  simp only [slotOff]; ring

structure Scratch where
  pinned : Bool
  allocated : Bool
  deriving Inhabited

@[simp] def Scratch.free (_ : Scratch) : Scratch := { pinned := false, allocated := false }

theorem free_idempotent (s : Scratch) : s.free.free = s.free := by rfl

end SessionTokenLoop

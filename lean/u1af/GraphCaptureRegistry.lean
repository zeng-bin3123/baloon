/-!
# MODULE: graph_capture_registry
SOURCES: include/ref/core/graph.hpp, src/core/graph.cpp
Capture-once/replay-many registry, bounded event-polling wait.
-/
namespace GraphCaptureRegistry

structure Reg where
  keys : List (Nat × Nat)
  captures : Nat
  deriving Repr

@[simp] def Reg.record (r : Reg) (k : Nat × Nat) : Reg :=
  if k ∈ r.keys then r else { keys := k :: r.keys, captures := r.captures + 1 }

@[reducible] def Inv (r : Reg) : Prop := r.captures = r.keys.length

theorem record_idem (r : Reg) (k : Nat × Nat) : (r.record k).record k = r.record k := by
  simp only [Reg.record]; split <;> simp_all [Reg.record]

theorem record_mem (r : Reg) (k : Nat × Nat) : k ∈ (r.record k).keys := by
  simp only [Reg.record]; split <;> simp_all

theorem record_preserves {r : Reg} {k k' : Nat × Nat} (h : k' ∈ r.keys) : k' ∈ (r.record k).keys := by
  simp only [Reg.record]; split <;> simp_all

theorem record_inv {r : Reg} (k : Nat × Nat) (hi : Inv r) : Inv (r.record k) := by
  simp only [Inv, Reg.record] at *; split <;> simp_all

theorem layer_keys_distinct (n : Nat) : ((0, n) : Nat × Nat) ≠ (1, n) := by
  intro h; cases h

@[inline] def endOk (nodes : Nat) : Bool := decide (0 < nodes)

theorem endOk_zero : endOk 0 = false := by rfl

theorem endOk_pos {n : Nat} (h : 0 < n) : endOk n = true := by
  unfold endOk; simp [h]

inductive Q where | success | notReady | err deriving Repr

@[simp] def wait : Nat → List Q → Bool
  | 0, _ => false
  | _ + 1, [] => false
  | _ + 1, Q.success :: _ => true
  | n + 1, Q.notReady :: t => wait n t
  | _ + 1, Q.err :: _ => false

theorem wait_zero (qs : List Q) : wait 0 qs = false := by rfl

theorem wait_success (n : Nat) (t : List Q) : wait (n + 1) (Q.success :: t) = true := by rfl

theorem wait_err (n : Nat) (t : List Q) : wait (n + 1) (Q.err :: t) = false := by rfl

theorem wait_notReady (n : Nat) (t : List Q) : wait (n + 1) (Q.notReady :: t) = wait n t := by rfl

theorem wait_true_has_success : ∀ (n : Nat) (qs : List Q), wait n qs = true → Q.success ∈ qs := by
  intro n; induction n with
  | zero => intro qs h; simp [wait] at h
  | succ n ih =>
    intro qs h; match qs with
    | [] => simp [wait] at h
    | Q.success :: _ => exact List.mem_cons_self ..
    | Q.notReady :: t => exact List.mem_cons_of_mem _ (ih t h)
    | Q.err :: _ => simp [wait] at h

end GraphCaptureRegistry

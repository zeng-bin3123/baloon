/-!
# MODULE: speculative_verify_window
SOURCES: include/ref/core/verify.hpp
Speculative verify window: acceptance, commit record, array bounds.
-/
namespace SpeculativeVerifyWindow

@[simp] def accepted : List Nat → List Nat → Nat
  | d :: ds, o :: os => if d = o then 1 + accepted ds os else 0
  | _, _ => 0

theorem accepted_le_drafts : ∀ (ds os : List Nat), accepted ds os ≤ ds.length := by
  intro ds; induction ds with
  | nil => intro _; simp [accepted]
  | cons d ds ih => intro os; match os with
    | [] => simp [accepted]
    | o :: os => have h1 := ih os; by_cases h : d = o <;> simp [accepted, h] <;> omega

theorem accepted_le_outs : ∀ (ds os : List Nat), accepted ds os ≤ os.length := by
  intro ds; induction ds with
  | nil => intro _; simp [accepted]
  | cons d ds ih => intro os; match os with
    | [] => simp [accepted]
    | o :: os => have h1 := ih os; by_cases h : d = o <;> simp [accepted, h] <;> omega

theorem accepted_all : ∀ ds : List Nat, accepted ds ds = ds.length := by
  intro ds; induction ds with
  | nil => rfl
  | cons d ds ih => simp [accepted, ih]; omega

theorem accepted_first_mismatch {d o : Nat} (h : d ≠ o) (ds os : List Nat) :
    accepted (d :: ds) (o :: os) = 0 := by
  simp only [accepted]; rw [if_neg h]

theorem n_keep_range (ds os : List Nat) :
    1 ≤ 1 + accepted ds os ∧ 1 + accepted ds os ≤ ds.length + 1 := by
  exact ⟨by omega, by have := accepted_le_drafts ds os; omega⟩

theorem exec_index_lt {T : Nat} (h : T ≤ 8) : T < 9 := by linarith

theorem flag_slot_lt {l g : Nat} (hl : l < 64) (hg : g < 2) : l * 2 + g < 2 * 64 * 2 := by linarith

@[inline] def commitWords (T : Nat) : Nat := 2 + T

theorem commitWords_le {T : Nat} (h : T ≤ 8) : commitWords T ≤ 10 := by
  simp only [commitWords]; omega

theorem window_entries_le {T : Nat} (h : T ≤ 8) : T * 10 ≤ 128 := by linarith

end SpeculativeVerifyWindow

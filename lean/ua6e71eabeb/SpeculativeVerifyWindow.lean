/-!
# MODULE: speculative_verify_window (unit ua6e71eabeb)
SOURCES: src/core/verify.cpp, include/baloon/core_verify.hpp
A model of the ported verify window: `accept_greedy`'s loop (draft t kept while it equals `out[t-1]`), the rows
the window graph produces (`out[t]` = greedy argmax after the window's first t+1 tokens), `Verifier::commit`'s
guard and PLE advance, `next_pos0`, the `kVerifyMaxT` slot arrays, `window_union_misses`, `flag_index` over the
2 * 64 * 2 table, `set_pcie_mode` and `pool_rows` / `payload_floats`.
-/
set_option linter.unusedVariables false

namespace Baloon.Ua6e.SpeculativeVerifyWindow

-- § the rows the window produces

/-- `out` for context `pre` and drafts `ds`: one row per window token, each greedy's next token after it. -/
def rows (g : List Nat → Nat) : List Nat → List Nat → List Nat
  | pre, [] => [g pre]
  | pre, d :: ds => g pre :: rows g (pre ++ [d]) ds

theorem rows_length (g : List Nat → Nat) (pre ds : List Nat) : (rows g pre ds).length = ds.length + 1 := by
  induction ds generalizing pre with
  | nil => rfl
  | cons d ds ih => simp [rows, ih]

-- § accept_greedy

/-- The C++ loop `while (n_keep < T && window[n_keep] == out[n_keep - 1]) ++n_keep`, counted from the drafts. -/
def acc : List Nat → List Nat → Nat
  | d :: ds, o :: os => if d = o then 1 + acc ds os else 0
  | _, _ => 0

/-- `accept_greedy` returns `1 + acc`. -/
def acceptGreedy (ds out : List Nat) : Nat := 1 + acc ds out

/-- Every kept draft is the token greedy decode would emit at its place: draft t equals the argmax after the context
and the drafts before it, so speculation never changes the output. -/
theorem kept_draft_is_greedy (g : List Nat → Nat) (ds pre : List Nat) (t : Nat)
    (ht : t < acc ds (rows g pre ds)) : ds[t]? = some (g (pre ++ ds.take t)) := by
  induction ds generalizing pre t with
  | nil => simp [acc] at ht
  | cons d ds ih =>
    have hr : rows g pre (d :: ds) = g pre :: rows g (pre ++ [d]) ds := rfl
    rw [hr] at ht
    by_cases h : d = g pre
    · simp only [acc, h, if_true] at ht
      cases t with
      | zero => simp [h]
      | succ s =>
        have := ih (pre ++ [g pre]) s (by subst h; omega)
        subst h
        simpa using this
    · simp [acc, h] at ht

/-- The bonus token: a first draft that differs from row 0 keeps only the accepted token. -/
theorem reject_first (g : List Nat → Nat) (pre ds : List Nat) (d : Nat) (h : d ≠ g pre) :
    acceptGreedy (d :: ds) (rows g pre (d :: ds)) = 1 := by
  simp [acceptGreedy, rows, acc, h]

theorem acc_le (ds os : List Nat) : acc ds os ≤ ds.length := by
  induction ds generalizing os with
  | nil => simp [acc]
  | cons d ds ih =>
    cases os with
    | nil => simp [acc]
    | cons o os => have := ih os; simp only [acc, List.length_cons]; split <;> omega

/-- `1 ≤ n_keep ≤ T` with `T = 1 + |drafts|`: always inside `commit`'s range. -/
theorem nkeep_range (ds os : List Nat) : 1 ≤ acceptGreedy ds os ∧ acceptGreedy ds os ≤ ds.length + 1 := by
  have := acc_le ds os; unfold acceptGreedy; omega

-- § Verifier::commit and next_pos0

/-- The part of the Verifier that `run` leaves and `commit` reads / writes. -/
structure Win where
  p0 : Nat              -- last_pos0_
  lastT : Nat           -- last_t_
  keep : Nat            -- last_keep_
  toks : List Int       -- last_tokens_
  ple : Int × Int       -- ss_->ple_prev

/-- The commit loop `for t < n_keep: ple_prev[0] = ple_prev[1]; ple_prev[1] = last_tokens_[t]`. -/
def pleAfter (ple : Int × Int) (kept : List Int) : Int × Int := kept.foldl (fun p t => (p.2, t)) ple

/-- `Verifier::commit`: refused outside 1..last_t_, otherwise records n_keep and advances the PLE window. -/
def Win.commit (w : Win) (n : Nat) : Option Win :=
  if n < 1 ∨ w.lastT < n then none else some { w with keep := n, ple := pleAfter w.ple (w.toks.take n) }

/-- `next_pos0()`: last_pos0_ + last_keep_. -/
def Win.next (w : Win) : Nat := w.p0 + w.keep

theorem commit_refuses_none_kept (w : Win) : w.commit 0 = none := by simp [Win.commit]
theorem commit_refuses_past_window (w : Win) (n : Nat) (h : w.lastT < n) : w.commit n = none := by
  simp [Win.commit, h]

/-- After a valid commit the next window starts right after the kept prefix, and every rejected position of the
old window lies inside the new one, so it is rewritten before any query reads it. -/
theorem commit_next_window (w w' : Win) (n t : Nat) (hc : w.commit n = some w') (hk : n ≤ t) (ht : t < w.lastT) :
    w'.next = w.p0 + n ∧ w'.next ≤ w.p0 + t ∧ w.p0 + t < w'.next + w.lastT := by
  unfold Win.commit at hc
  split at hc
  · simp at hc
  · simp only [Option.some.injEq] at hc; subst hc; simp [Win.next] <;> omega

/-- `accept_greedy`'s n_keep is always accepted by `commit` for a window of the token plus the drafts. -/
theorem accept_then_commit (w : Win) (ds os : List Nat) (hT : w.lastT = ds.length + 1) :
    (w.commit (acceptGreedy ds os)).isSome := by
  have := nkeep_range ds os; simp [Win.commit] <;> omega

theorem ple_keep_one (p : Int × Int) (a : Int) : pleAfter p [a] = (p.2, a) := rfl
theorem ple_keep_three (p : Int × Int) (a b c : Int) : pleAfter p [a, b, c] = (b, c) := rfl

-- § limits: init's check on max_t against kVerifyMaxT = kCpuMaxT = 8; last_tokens_[8], exec_[9]

def initWindowOk (maxT : Nat) : Bool := decide (2 ≤ maxT ∧ maxT ≤ 8 ∧ maxT ≤ 8)

/-- A window `init` accepts fits `exec_[kVerifyMaxT + 1]` and `last_tokens_[kVerifyMaxT]`. -/
theorem init_window_fits (m T : Nat) (h : initWindowOk m = true) (hT : T ≤ m) : T < 9 ∧ T ≤ 8 := by
  simp [initWindowOk] at h <;> omega

theorem init_refuses : initWindowOk 1 = false ∧ initWindowOk 9 = false ∧ initWindowOk 8 = true := by decide

-- § window_union_misses

/-- The distinct experts of a list, as `seen[]` keeps them. -/
def uniq : List Nat → List Nat
  | [] => []
  | x :: xs => if x ∈ uniq xs then uniq xs else x :: uniq xs

theorem uniq_le (xs : List Nat) : (uniq xs).length ≤ xs.length := by
  induction xs with
  | nil => simp [uniq]
  | cons x xs ih => simp only [uniq]; split <;> simp <;> omega

/-- The CPU work of a window: distinct non-resident experts over the T * k ids. -/
def unionMisses (resident : Nat → Bool) (ids : List Nat) : Nat := (uniq (ids.filter (fun e => !resident e))).length

/-- Never more than one per id, i.e. at most T times a token's k picks. -/
theorem union_le_ids (resident : Nat → Bool) (ids : List Nat) : unionMisses resident ids ≤ ids.length :=
  Nat.le_trans (uniq_le _) (List.length_filter_le _ _)

/-- Two tokens missing the same expert cost the CPU one expert. -/
theorem shared_miss_once : unionMisses (fun _ => false) [3, 5, 3, 7] = 3 := by decide

-- § flag_index over the 2 * 64 * 2 table

def flagIndex (phase layer group : Nat) : Nat := (phase * 64 + layer) * 2 + group

theorem flag_in_table (p l g : Nat) (hp : p < 2) (hl : l < 64) (hg : g < 2) : flagIndex p l g < 2 * 64 * 2 := by
  unfold flagIndex; omega

theorem flag_injective (p l g p' l' g' : Nat) (hl : l < 64) (hg : g < 2) (hl' : l' < 64) (hg' : g' < 2)
    (h : flagIndex p l g = flagIndex p' l' g') : p = p' ∧ l = l' ∧ g = g' := by
  unfold flagIndex at h; omega

/-- `init` refuses more than 64 layers, so 48 layers x 2 groups fit each phase. -/
theorem model_fits : 48 ≤ 64 := by decide

-- § set_pcie_mode

def setPcie (m : Int) : Option Int := if 0 ≤ m ∧ m ≤ 2 then some m else none

theorem pcie_modes : setPcie 0 = some 0 ∧ setPcie 1 = some 1 ∧ setPcie 2 = some 2 ∧ setPcie 3 = none ∧
    setPcie (-1) = none := by decide

-- § pool_rows / payload_floats at the call site: group [tb, te) hands the pool x rows from tb * n_embd and gets
-- its answers at pool_rows(tb, k) * n_embd

def groupRows (tb te k : Nat) : Nat := (te - tb) * k
def ymissAt (tb k nEmbd : Nat) : Nat := tb * k * nEmbd

/-- The two groups' answer rows tile the window's `T * k` rows. -/
theorem groups_tile (tb T k : Nat) (h : tb ≤ T) : groupRows 0 tb k + groupRows tb T k = T * k := by
  unfold groupRows; rw [Nat.sub_zero, ← Nat.add_mul, Nat.add_sub_cancel' h]

/-- Group 1's answers start exactly where group 0's end. -/
theorem group1_after_group0 (tb k e : Nat) : ymissAt 0 k e + groupRows 0 tb k * e = ymissAt tb k e := by
  simp [ymissAt, groupRows]

theorem full_window : groupRows 0 8 10 = 80 ∧ 8 * 2560 = 20480 := by decide

end Baloon.Ua6e.SpeculativeVerifyWindow

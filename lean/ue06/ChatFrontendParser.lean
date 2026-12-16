/-!
# MODULE: chat_frontend_parser
Request normalization and incremental output parsing: reasoning effort mapping,
budget_tokens thresholds, partial-tag hold-back, and tool-call newline stripping.
-/

namespace Baloon.FrontendParse

def thinkingLevel : String → Option Nat
  | "none" | "off" | "minimal" | "disabled" => some 0
  | "low" => some 1
  | "medium" => some 2
  | "high" | "xhigh" | "max" | "maximum" => some 3
  | _ => none

theorem highEqualsXhigh : thinkingLevel "high" = thinkingLevel "xhigh" := rfl
theorem disableAliases :
    thinkingLevel "none" = some 0 ∧ thinkingLevel "off" = some 0 ∧
    thinkingLevel "minimal" = some 0 ∧ thinkingLevel "disabled" = some 0 := by decide
theorem unknownRejected : thinkingLevel "turbo" = none := rfl

-- Anthropic budget: ≥ thresholds descending
def budgetTier (n : Nat) : Nat :=
  if n ≥ 8192 then 3 else if n ≥ 2048 then 2 else 1

theorem budgetMonotone (n m : Nat) (h : n ≤ m) : budgetTier n ≤ budgetTier m := by
  unfold budgetTier; repeat' split <;> try omega

theorem budgetAlwaysPositive (n : Nat) : 1 ≤ budgetTier n ∧ budgetTier n ≤ 3 := by
  unfold budgetTier; split <;> (try split) <;> omega

-- partial-tag holdback
def suffixMatches (text tag : List Nat) (n : Nat) : Bool :=
  0 < n && n < tag.length && n ≤ text.length &&
  (text.drop (text.length - n) == tag.take n)

def maxHeld (text tag : List Nat) : Nat :=
  ((List.range tag.length).filter (suffixMatches text tag)).foldl max 0

theorem foldlMaxBound (k : Nat) :
    ∀ (l : List Nat) (a : Nat), a < k → (∀ x ∈ l, x < k) → l.foldl max a < k := by
  intro l; induction l with
  | nil => intro a ha _; simpa using ha
  | cons x xs ih =>
    intro a ha hl; simp only [List.foldl_cons]
    have hx : x < k := hl x (by simp)
    exact ih (max a x) (by omega) (fun y hy => hl y (by simp [hy]))

theorem maxHeldLt (text tag : List Nat) (hne : 0 < tag.length) : maxHeld text tag < tag.length := by
  unfold maxHeld; apply foldlMaxBound _ _ _ hne
  intro x hx; rw [List.mem_filter, List.mem_range] at hx; exact hx.1

-- newline stripping
def trimLeadNL (cs : List Nat) : List Nat :=
  match cs with | 10 :: rest => rest | other => other

def trimTrailNL (l : List Nat) : List Nat :=
  match l.reverse with | 10 :: rest => rest.reverse | _ => l

def trimBothNL (l : List Nat) : List Nat := trimTrailNL (trimLeadNL l)

theorem trimRoundtrip (l : List Nat) : trimBothNL (10 :: (l ++ [10])) = l := by
  simp [trimBothNL, trimLeadNL, trimTrailNL]

end Baloon.FrontendParse

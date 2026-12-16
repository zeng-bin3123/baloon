/-!
# MODULE: chat_frontend_parser
Request normalisation and incremental output parsing for the serve frontend.
-/

namespace Ref.ChatFrontend

def thinkingLevel : String → Option Nat
  | "none" | "off" | "minimal" | "disabled" => some 0
  | "low" => some 1
  | "medium" => some 2
  | "high" | "xhigh" | "max" | "maximum" => some 3
  | _ => none

theorem high_equals_xhigh : thinkingLevel "high" = thinkingLevel "xhigh" := by rfl
theorem off_aliases_are_zero :
    thinkingLevel "none" = some 0 ∧ thinkingLevel "off" = some 0 ∧
    thinkingLevel "minimal" = some 0 ∧ thinkingLevel "disabled" = some 0 :=
  ⟨rfl, rfl, rfl, rfl⟩
theorem unrecognized_is_none : thinkingLevel "turbo" = none := by rfl

def quantize_budget (tokens : Nat) : Nat :=
  if tokens < 2048 then 1 else if tokens < 8192 then 2 else 3

theorem quantize_budget_monotone (n m : Nat) (hle : n ≤ m) : quantize_budget n ≤ quantize_budget m := by
  unfold quantize_budget
  by_cases hn : n < 2048
  · rw [if_pos hn]
    by_cases hm : m < 2048
    · rw [if_pos hm]
    · rw [if_neg hm]; by_cases hm2 : m < 8192 <;> [rw [if_pos hm2]; rw [if_neg hm2]] <;> omega
  · rw [if_neg hn]
    have hm : ¬ m < 2048 := by omega
    rw [if_neg hm]
    by_cases hn2 : n < 8192
    · rw [if_pos hn2]
      by_cases hm2 : m < 8192 <;> [rw [if_pos hm2]; rw [if_neg hm2]] <;> omega
    · rw [if_neg hn2]
      have hm2 : ¬ m < 8192 := by omega
      rw [if_neg hm2]

theorem quantize_budget_in_range (n : Nat) : 1 ≤ quantize_budget n ∧ quantize_budget n ≤ 3 := by
  unfold quantize_budget
  by_cases h1 : n < 2048
  · rw [if_pos h1]; omega
  · rw [if_neg h1]
    by_cases h2 : n < 8192
    · rw [if_pos h2]; omega
    · rw [if_neg h2]; omega

def suffix_matches_prefix (text tag : List Nat) (n : Nat) : Bool :=
  let valid := n > 0 && n < tag.length && n ≤ text.length
  if valid then text.drop (text.length - n) == tag.take n else false

def max_hold (text tag : List Nat) : Nat :=
  ((List.range tag.length).filter (suffix_matches_prefix text tag)).foldl max 0

private theorem foldl_max_bounded (bound : Nat) :
    ∀ (xs : List Nat) (init : Nat), init < bound → (∀ x ∈ xs, x < bound) → xs.foldl max init < bound := by
  intro xs; induction xs with
  | nil => intro init h _; simpa
  | cons hd tl ih =>
    intro init hinit hbounds
    simp only [List.foldl_cons]
    apply ih
    · have : hd < bound := hbounds hd (by simp)
      omega
    · intro x hx; exact hbounds x (by simp [hx])

theorem max_hold_strictly_less (text tag : List Nat) (hpos : 0 < tag.length) :
    max_hold text tag < tag.length := by
  unfold max_hold
  apply foldl_max_bounded _ _ _ hpos
  intro x hx; rw [List.mem_filter, List.mem_range] at hx; exact hx.1

def trim_leading_newline : List Nat → List Nat
  | 10 :: rest => rest
  | other => other

def trim_trailing_newline (l : List Nat) : List Nat :=
  match l.reverse with
  | 10 :: rest => rest.reverse
  | _ => l

def trim_newlines (l : List Nat) : List Nat := trim_trailing_newline (trim_leading_newline l)

theorem trim_recovers_wrapped (l : List Nat) : trim_newlines (10 :: (l ++ [10])) = l := by
  simp [trim_newlines, trim_leading_newline, trim_trailing_newline]

end Ref.ChatFrontend

/-!
# MODULE: ref_tokenizer_bpe
SOURCES: tools/ref_tokenizer.py
Reference byte-level BPE tokenizer (GPT-2 style, `qwen35` pre-tokenizer): the byte to printable-unicode map,
merge-by-lowest-rank, and the special-token matching rules.

## Form template identifiers
- bytes_to_unicode               → `b2u` (with `isPrint`, `rank`)
- Tokenizer._bpe merge step      → `mergeAt`
- special_tokens / _always_re    → `matched`
- tokenizer.ggml.tokens / merges → `vocabSize` / `nMerges`
-/

namespace Ref.TokenizerBpe

-- § byte <-> unicode

/-- A byte in one of the three printable ASCII/Latin-1 bands maps to itself under GPT-2. -/
def isPrint (b : Nat) : Bool :=
  b ≥ 33 && b ≤ 126 || b ≥ 161 && b ≤ 172 || b ≥ 174 && b ≤ 255

/-- How many non-printable bytes precede byte `b` (the shift offset for non-printable bytes). -/
def rank (b : Nat) : Nat :=
  ((List.range b).filter (fun x => isPrint x == false)).length

/-- GPT-2 byte-to-unicode: printable bytes stay put, others are pushed above 255. -/
def b2u (b : Nat) : Nat :=
  match isPrint b with
  | true  => b
  | false => 256 + rank b

/-- The printable set has 188 members; the complement (shifted set) has 68. -/
theorem printable_counts :
    (List.range 256).countP isPrint = 188 ∧
    (List.range 256).countP (fun x => !isPrint x) = 68 :=
  ⟨by decide +kernel, by decide +kernel⟩

/-- Every byte below 256 encodes to a code point below 324 (fits a 9-bit field). -/
theorem b2u_range : ∀ b, b < 256 → b2u b < 324 := by
  intro b hb; revert b; decide +kernel

/-- Printable bytes are identity-mapped; non-printable bytes land at 256 or above. -/
theorem b2u_classes :
    ∀ b, b < 256 →
      (isPrint b = true → b2u b = b) ∧ (isPrint b = false → 256 ≤ b2u b) := by
  intro b hb; revert b; decide +kernel

/-- No two distinct bytes share an encoding, making decode ∘ encode the identity. -/
theorem b2u_nodup : ((List.range 256).map b2u).Nodup := by
  have key : ((List.range 256).map b2u).Nodup := by decide +kernel
  exact key

-- § merging

/-- Replace the pair at position `i` with `f a b`; positions past the end are no-ops. -/
def mergeAt {α : Type} (f : α → α → α) : List α → Nat → List α
  | x :: y :: tail, 0     => f x y :: tail
  | x :: tail,      n + 1 => x :: mergeAt f tail n
  | other,          _     => other

/-- A successful merge (valid index) shrinks the list by exactly one element. -/
theorem mergeAt_length {α : Type} (f : α → α → α) :
    ∀ (l : List α) (i : Nat), i + 1 < l.length →
      (mergeAt f l i).length + 1 = l.length := by
  intro l
  induction l with
  | nil => intro i h; simp at h
  | cons a rest ih =>
    intro i h
    cases i with
    | zero =>
      cases rest with
      | nil => simp at h
      | cons b rest' => simp [mergeAt]
    | succ n =>
      have hrest : n + 1 < rest.length := by
        simp [List.length] at h; omega
      simp only [mergeAt, List.length_cons]
      have := ih n hrest
      omega

/-- Merging into an empty list always returns the empty list. -/
theorem mergeAt_nil {α : Type} (f : α → α → α) (i : Nat) :
    mergeAt f ([] : List α) i = [] := by
  cases i <;> simp [mergeAt]

-- § special tokens

/-- A GGUF token type is selected for literal matching: USER_DEFINED (4) always,
    CONTROL (3) only under parse_special mode.  Encoded as a decidable disjunction. -/
def matched (ps : Bool) (ty : Nat) : Prop :=
  if ty = 4 then True else (ty = 3 ∧ ps = true)

/-- Enabling parse_special can only add matches, never remove them. -/
theorem matched_monotone (ty : Nat) (h : matched false ty) : matched true ty := by
  unfold matched at *
  split at h <;> simp_all

/-- CONTROL tokens are invisible to the default (non-special) pass. -/
theorem control_not_matched_by_default : ¬ matched false 3 := by
  unfold matched; simp

/-- USER_DEFINED tokens are matched regardless of the parse_special flag. -/
theorem user_defined_always_matched (ps : Bool) : matched ps 4 := by
  unfold matched; simp

-- § vocabulary arithmetic

/-- Total token count of the qwen35 GGUF. -/
def vocabSize : Nat := 248320

/-- Number of BPE merge rules shipped in the GGUF. -/
def nMerges : Nat := 247587

/-- Byte tokens and merge results fit the vocabulary; 477 slots remain for special tokens. -/
theorem vocab_covers_merges :
    256 + nMerges ≤ vocabSize ∧ vocabSize - (256 + nMerges) = 477 := by
  unfold nMerges vocabSize; constructor <;> omega

end Ref.TokenizerBpe

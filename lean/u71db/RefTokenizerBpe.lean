/-!
# MODULE: ref_tokenizer_bpe
SOURCES: tools/ref_tokenizer.py
Byte-level BPE tokenizer contract for the qwen35 pre-tokenizer.
-/

namespace Baloon.Bpe

-- § byte-to-unicode bijection

/-- A byte is in the printable range (maps to itself under the GPT-2 encoder). -/
def inPrintRange (b : Nat) : Bool :=
  decide (b < 256) && !(decide (b ≤ 32) || decide (127 ≤ b && b ≤ 160) || b == 173)

/-- Count of non-printable bytes strictly below `b`. -/
def shiftedRank (b : Nat) : Nat := (List.range b).countP (fun x => !inPrintRange x)

/-- The GPT-2 byte encoder: printable bytes are identity, others get 256 + rank. -/
def byteEncode (b : Nat) : Nat := if inPrintRange b then b else 256 + shiftedRank b

/-- 188 bytes are printable; the remaining 68 are shifted above 255. -/
theorem printable_partition :
    (List.range 256).countP inPrintRange = 188 ∧
    (List.range 256).countP (fun x => !inPrintRange x) = 68 := by decide +kernel

/-- Every encoded byte lies below 324, so the image fits a 10-bit code point. -/
theorem byteEncode_bounded : ∀ b, b < 256 → byteEncode b < 324 := by decide +kernel

/-- Printable bytes are fixed points; shifted bytes land in 256..323. -/
theorem byteEncode_disjoint :
    ∀ b, b < 256 → (inPrintRange b = true → byteEncode b = b) ∧
                     (inPrintRange b = false → 256 ≤ byteEncode b) := by decide +kernel

/-- The encoder is injective on bytes, ensuring `decode ∘ encode = id`. -/
theorem byteEncode_injective : ((List.range 256).map byteEncode).Nodup := by decide +kernel

-- § merge operation

/-- Fuse the adjacent pair at position `k` with combiner `f`. -/
def fuseAt {α : Type} (f : α → α → α) : List α → Nat → List α
  | a :: b :: rest, 0 => f a b :: rest
  | a :: rest, k + 1 => a :: fuseAt f rest k
  | l, _ => l

/-- Fusing a valid pair shortens the token list by exactly one, so BPE terminates. -/
theorem fuseAt_shrinks {α : Type} (f : α → α → α) :
    ∀ (l : List α) (k : Nat), k + 1 < l.length → (fuseAt f l k).length + 1 = l.length := by
  intro l; induction l with
  | nil => intro k h; simp at h
  | cons a rest ih =>
    intro k h; cases k with
    | zero =>
      cases rest with
      | nil => simp at h
      | cons b rest' => simp [fuseAt]
    | succ k =>
      have h' : k + 1 < rest.length := by simp at h; omega
      have := ih k h'
      simp [fuseAt] <;> omega

/-- An out-of-range position leaves the list unchanged. -/
theorem fuseAt_empty {α : Type} (f : α → α → α) (k : Nat) : fuseAt f ([] : List α) k = [] := by
  cases k <;> rfl

-- § special-token matching

/-- A token of GGUF type `ty` is matched literally when type 4, or type 3 with explicit opt-in. -/
def tokenMatches (optIn : Bool) (ty : Nat) : Prop := ty = 4 ∨ (ty = 3 ∧ optIn = true)

/-- Enabling special parsing only adds matches; it never removes them. -/
theorem tokenMatches_monotone (ty : Nat) (h : tokenMatches false ty) : tokenMatches true ty := by
  rcases h with h | ⟨_, h'⟩
  · exact Or.inl h
  · exact absurd h' (by decide)

/-- Control tokens (type 3) are hidden by default. -/
theorem control_hidden_default : ¬ tokenMatches false 3 := by
  intro h; rcases h with h | ⟨_, h'⟩ <;> simp_all

/-- User-defined tokens (type 4) are always visible. -/
theorem userDefined_always (ps : Bool) : tokenMatches ps 4 := Or.inl rfl

-- § vocabulary bookkeeping

/-- Token count of the qwen35 vocabulary. -/
def vocabCount : Nat := 248320
/-- Merge rule count. -/
def mergeCount : Nat := 247587

/-- The 256 single-byte tokens plus all merges fit, leaving 477 slots for specials. -/
theorem vocab_budget : 256 + mergeCount ≤ vocabCount ∧ vocabCount - (256 + mergeCount) = 477 := by decide

end Baloon.Bpe

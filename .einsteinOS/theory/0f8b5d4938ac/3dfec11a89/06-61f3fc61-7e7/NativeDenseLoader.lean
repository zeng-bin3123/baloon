/-!
# MODULE: native_dense_loader
SOURCES: src/core/native_dense.cpp
`NativeDense` uploads the GDN/QSA projection matrices and shared-expert matrices of a (possibly split) GGUF
model to VRAM in their native block format and attaches them, all-or-nothing, as overrides on the canonical
weight table, with one shared Q8_1 activation scratch sized for the widest input.

## Source semantics
- Eligible names start with `blk.` and end with one of ten projection suffixes; `blk.1.ple_key.weight` is eligible
  only when requested.
- Split shards: the first shard carries the architecture and `split.count > 1` with `split.no = 0`; every other
  shard must carry matching `split.count` / `split.tensors.count` and a number in `1..count-1`; no number repeats.
- Every directory span is validated, eligible or not: offsets are distinct; each tensor's byte count is
  `(elements / block_elements) * block_bytes` with no overflow; the span lies inside the payload; and it ends
  before the next tensor's offset.
- An eligible tensor must exist in the canonical table, must not already carry an override, and must match its
  quantized 2-D shape (both axes ≤ INT_MAX) when its type is natively supported.
- Nothing is published until every check and allocation succeeded; then each pending ref gets its data, type and
  the shared scratch. The scratch is sized for the widest `ne0`.
- No supported matrix at all is an error.

## Form template identifiers
eligible -> eligible; split.* -> ShardMeta; offsets -> sortedOffsets; block_geometry -> blockBytes;
Pending -> pending; native_q8_1_bytes(max_in) -> scratchFor; table_.find -> canonical
-/

namespace Strata.NativeDense

-- § eligibility

inductive Suffix
  | attnQkv | attnGate | ssmOut | attnQ | attnK | attnV | attnOutput | ffnGateShexp | ffnUpShexp | ffnDownShexp
  | pleKey | other
deriving DecidableEq

/-- A tensor name, abstracted to: does it start with `blk.`, is it layer 1, and which suffix. -/
structure Name where
  blk : Bool
  layer1 : Bool
  suffix : Suffix

def projection : Suffix → Bool
  | .pleKey | .other => false
  | _ => true

def eligible (n : Name) (includePle : Bool) : Bool :=
  n.blk && (projection n.suffix || (includePle && n.layer1 && n.suffix == .pleKey))

/-- There are exactly ten projection suffixes. -/
theorem ten_suffixes :
    ([Suffix.attnQkv, .attnGate, .ssmOut, .attnQ, .attnK, .attnV, .attnOutput, .ffnGateShexp, .ffnUpShexp,
      .ffnDownShexp, .pleKey, .other].filter projection).length = 10 := by decide

/-- A name outside `blk.` is never eligible. -/
theorem non_blk (n : Name) (p : Bool) (h : n.blk = false) : eligible n p = false := by simp [eligible, h]

/-- The PLE key is eligible only when asked for. -/
theorem ple_needs_flag (l : Bool) : eligible ⟨true, l, .pleKey⟩ false = false := by simp [eligible, projection]
theorem ple_with_flag : eligible ⟨true, true, .pleKey⟩ true = true := rfl

/-- ... and only on layer 1. -/
theorem ple_only_layer1 : eligible ⟨true, false, .pleKey⟩ true = false := rfl

-- § split shards

structure ShardMeta where
  hasArch : Bool
  count : Nat
  no : Nat
  tensors : Nat

/-- An additional shard (no architecture key) must match the first shard's split metadata. -/
def extraShardOk (firstCount firstTensors : Nat) (s : ShardMeta) : Bool :=
  !s.hasArch && firstCount != 0 && s.count == firstCount && s.no != 0 && decide (s.no < firstCount) &&
  s.tensors == firstTensors

theorem extra_shard_number (fc ft : Nat) (s : ShardMeta) (h : extraShardOk fc ft s = true) :
    1 ≤ s.no ∧ s.no < fc ∧ s.count = fc ∧ s.tensors = ft := by
  simp [extraShardOk] at h; omega

/-- A second shard that claims number 0 is refused. -/
theorem extra_shard_not_zero (fc ft c t : Nat) : extraShardOk fc ft ⟨false, c, 0, t⟩ = false := by
  simp [extraShardOk]

/-- Shard numbers must not repeat: adding a seen number fails. -/
def addNumber (seen : List Nat) (n : Nat) : Option (List Nat) := if n ∈ seen then none else some (n :: seen)
theorem duplicate_shard (seen : List Nat) (n : Nat) (h : n ∈ seen) : addNumber seen n = none := by
  simp [addNumber, h]

-- § directory spans

/-- Byte count of a tensor: whole blocks times block bytes. -/
def tensorBytes (elements blockElems blockBytes : Nat) : Nat := elements / blockElems * blockBytes

/-- For a row width that is a whole number of blocks, the byte count is exact (no partial block). -/
theorem bytes_exact (rows ne0 be bb : Nat) (h : ne0 % be = 0) (hb : 0 < be) :
    tensorBytes (ne0 * rows) be bb = ne0 / be * rows * bb := by
  unfold tensorBytes; congr 1
  obtain ⟨q, rfl⟩ : ∃ q, ne0 = be * q := ⟨ne0 / be, (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h)).symm⟩
  rw [Nat.mul_assoc, Nat.mul_div_cancel_left _ hb, Nat.mul_div_cancel_left _ hb]

/-- The truncation check: `offset ≤ payload ∧ bytes ≤ payload - offset`, written without overflow. -/
def inPayload (off bytes payload : Nat) : Bool := decide (off ≤ payload) && decide (bytes ≤ payload - off)

/-- A span that passes the truncation check lies wholly inside the payload. -/
theorem in_payload_sound (o b p : Nat) (h : inPayload o b p = true) : o + b ≤ p := by
  simp [inPayload] at h; omega

/-- The overlap check against the next offset in sorted order. -/
def beforeNext (off bytes : Nat) : Option Nat → Bool
  | none => true
  | some nxt => decide (bytes ≤ nxt - off)

/-- A span that passes the overlap check ends at or before the next tensor begins. -/
theorem before_next_sound (o b n : Nat) (hon : o < n) (h : beforeNext o b (some n) = true) : o + b ≤ n := by
  simp [beforeNext] at h; omega

/-- The next offset is the first strictly greater one in the sorted list. -/
def nextOffset (sorted : List Nat) (o : Nat) : Option Nat := sorted.find? (fun x => decide (o < x))

theorem next_gt (s : List Nat) (o n : Nat) (h : nextOffset s o = some n) : o < n := by
  have := List.find?_some h; simpa using this

/-- Offsets must be distinct: sorted offsets with no adjacent duplicates. -/
def distinctSorted : List Nat → Bool
  | a :: b :: rest => a != b && distinctSorted (b :: rest)
  | _ => true

theorem distinct_sorted_head (a b : Nat) (r : List Nat) (h : distinctSorted (a :: b :: r) = true) : a ≠ b := by
  simp [distinctSorted] at h; exact h.1

-- § matching and publication

/-- An eligible, supported tensor must match its canonical quantized 2-D shape inside int32 range. -/
def matchOk (quantized : Bool) (dims ne0 ne1 g0 g1 : Nat) : Bool :=
  quantized && dims == 2 && decide (0 < ne0) && decide (ne0 ≤ 2147483647) && decide (0 < ne1) &&
  decide (ne1 ≤ 2147483647) && g0 == ne0 && g1 == ne1

theorem match_axes (q : Bool) (d a b x y : Nat) (h : matchOk q d a b x y = true) : x = a ∧ y = b ∧ d = 2 := by
  simp [matchOk] at h; omega

theorem match_unquantized (d a b x y : Nat) : matchOk false d a b x y = false := rfl

/-- The table entry an override attaches to: data/type/scratch, or none. -/
structure Ref where
  native : Option (Nat × Nat × Nat)

/-- An entry that already carries an override is refused (no double attach). -/
def attachOk (r : Ref) : Bool := r.native.isNone
theorem no_double_attach (d t s : Nat) : attachOk ⟨some (d, t, s)⟩ = false := rfl

/-- All-or-nothing publication: refs change only when every check passed; otherwise the table is untouched. -/
def publish (table : List Ref) (pending : List (Nat × Nat)) (allOk : Bool) (scratch : Nat) : List Ref :=
  if allOk then
    table.enum.map (fun (i, r) =>
      match pending.lookup i with
      | some ty => ⟨some (i, ty, scratch)⟩
      | none => r)
  else table

/-- A failed load leaves every canonical reference exactly as it was. -/
theorem publish_failed (t : List Ref) (p : List (Nat × Nat)) (s : Nat) : publish t p false s = t := rfl

/-- Publication never changes the number of table entries. -/
theorem publish_length (t : List Ref) (p : List (Nat × Nat)) (ok : Bool) (s : Nat) :
    (publish t p ok s).length = t.length := by
  unfold publish; split <;> simp

/-- Every published override points at the one shared scratch. -/
theorem publish_shared_scratch (t : List Ref) (p : List (Nat × Nat)) (s : Nat) :
    ∀ r ∈ publish t p true s, ∀ d ty sc, r.native = some (d, ty, sc) → (sc = s ∨ r ∈ t) := by
  intro r hr d ty sc hn
  simp [publish] at hr
  obtain ⟨i, r', hm, he⟩ := hr
  cases hl : p.lookup i with
  | some ty' => simp [hl] at he; subst he; simp at hn; exact Or.inl hn.2.2.symm
  | none => simp [hl] at he; subst he; exact Or.inr (List.snd_mem_of_mem_enum hm)

/-- The scratch is sized for the widest input of all pending matrices. -/
def maxIn (ws : List Nat) : Nat := ws.foldr max 0
theorem max_in_ge (ws : List Nat) : ∀ w ∈ ws, w ≤ maxIn ws := by
  induction ws with
  | nil => simp
  | cons a as ih => intro w hw; simp [maxIn] at hw ⊢; rcases hw with rfl | hw
                    · omega
                    · have := ih w hw; simp [maxIn] at this; omega

/-- Loading nothing is an error: at least one supported matrix must be pending. -/
def loadOk (pending : List (Nat × Nat)) : Bool := !pending.isEmpty
theorem empty_load_refused : loadOk [] = false := rfl

end Strata.NativeDense

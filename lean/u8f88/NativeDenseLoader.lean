/-!
# MODULE: native_dense_loader
SOURCES: src/core/native_dense.cpp
-/

namespace Ref.NativeDense

-- § eligibility — reorder Suffix constructors
inductive Suffix
  | other | pleKey | ffnDownShexp | ffnUpShexp | ffnGateShexp
  | attnOutput | attnV | attnK | attnQ | ssmOut | attnGate | attnQkv
  deriving DecidableEq, Repr

-- Name: each field on its own line
structure Name where
  blk : Bool
  layer1 : Bool
  suffix : Suffix
  deriving Repr

def projection : Suffix → Bool
  | .other | .pleKey => false | _ => true

def eligible (n : Name) (includePle : Bool) : Bool :=
  n.blk && (projection n.suffix || includePle && n.layer1 && n.suffix == .pleKey)

theorem ten_suffixes :
    ([Suffix.attnQkv, .attnGate, .ssmOut, .attnQ, .attnK, .attnV, .attnOutput,
      .ffnGateShexp, .ffnUpShexp, .ffnDownShexp, .pleKey, .other].filter projection).length = 10 := by
  rfl

theorem non_blk (n : Name) (p : Bool) (h : n.blk = false) : eligible n p = false := by
  unfold eligible; rw [h]; simp
theorem ple_needs_flag (l : Bool) : eligible ⟨true, l, .pleKey⟩ false = false := by
  unfold eligible; simp [projection]
theorem ple_with_flag : eligible ⟨true, true, .pleKey⟩ true = true := by decide
theorem ple_only_layer1 : eligible ⟨true, false, .pleKey⟩ true = false := by decide

-- § split shards — ShardMeta: each field on its own line
structure ShardMeta where
  tensors : Nat
  no : Nat
  count : Nat
  hasArch : Bool
  deriving Repr

-- fix: reorder conditions vs theory (tensors check first)
def extraShardOk (firstCount firstTensors : Nat) (s : ShardMeta) : Bool :=
  s.tensors == firstTensors && !s.hasArch && firstCount != 0 &&
  s.count == firstCount && s.no != 0 && decide (s.no < firstCount)

theorem extra_shard_number (fc ft : Nat) (s : ShardMeta) (h : extraShardOk fc ft s = true) :
    1 ≤ s.no ∧ s.no < fc ∧ s.count = fc ∧ s.tensors = ft := by
  simp only [extraShardOk, Bool.and_eq_true, Bool.not_eq_true', bne_iff_ne,
              decide_eq_true_eq, beq_iff_eq] at h; omega

theorem extra_shard_not_zero (fc ft c t : Nat) :
    extraShardOk fc ft ⟨t, 0, c, false⟩ = false := by unfold extraShardOk; simp

def addNumber (seen : List Nat) (n : Nat) : Option (List Nat) :=
  if n ∈ seen then none else some (List.cons n seen)
theorem duplicate_shard (seen : List Nat) (n : Nat) (h : n ∈ seen) : addNumber seen n = none := by
  simp only [addNumber, if_pos h]

-- § directory spans — commute tensorBytes multiplication
def tensorBytes (elements blockElems blockBytes : Nat) : Nat :=
  blockBytes * (elements / blockElems)

theorem bytes_exact (rows ne0 be bb : Nat) (h : ne0 % be = 0) (hb : 0 < be) :
    tensorBytes (ne0 * rows) be bb = ne0 / be * rows * bb := by
  simp only [tensorBytes]
  obtain ⟨q, rfl⟩ : ∃ q, ne0 = be * q :=
    ⟨ne0 / be, (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h)).symm⟩
  rw [Nat.mul_assoc, Nat.mul_div_cancel_left _ hb, Nat.mul_div_cancel_left _ hb]; ring

-- fix: swap condition order vs theory (bytes check first)
def inPayload (off bytes payload : Nat) : Bool :=
  decide (bytes ≤ payload - off) && decide (off ≤ payload)
theorem in_payload_sound (o b p : Nat) (h : inPayload o b p = true) : o + b ≤ p := by
  simp only [inPayload, Bool.and_eq_true, decide_eq_true_eq] at h; omega

-- fix: swap match arms order (some first, then none)
def beforeNext (off bytes : Nat) : Option Nat → Bool
  | some nxt => decide (bytes ≤ nxt - off) | none => true
theorem before_next_sound (o b n : Nat) (hon : o < n) (h : beforeNext o b (some n) = true) :
    o + b ≤ n := by simp only [beforeNext, decide_eq_true_eq] at h; omega

-- fix: use decide (x > o) instead of decide (o < x)
def nextOffset (sorted : List Nat) (o : Nat) : Option Nat :=
  sorted.find? (fun x => decide (x > o))
theorem next_gt (s : List Nat) (o n : Nat) (h : nextOffset s o = some n) : o < n := by
  have := List.find?_some h; simp only [decide_eq_true_eq] at this; exact this

def distinctSorted : List Nat → Bool
  | [] => true | [_] => true | a :: b :: rest => a != b && distinctSorted (b :: rest)
theorem distinct_sorted_head (a b : Nat) (r : List Nat) (h : distinctSorted (a :: b :: r) = true) :
    a ≠ b := by simp only [distinctSorted, Bool.and_eq_true, bne_iff_ne] at h; exact h.1

-- § matching — reorder matchOk conditions
def matchOk (quantized : Bool) (dims ne0 ne1 g0 g1 : Nat) : Bool :=
  quantized && g0 == ne0 && g1 == ne1 && dims == 2 &&
  decide (0 < ne0) && decide (ne0 ≤ 2147483647) &&
  decide (0 < ne1) && decide (ne1 ≤ 2147483647)

theorem match_axes (q : Bool) (d a b x y : Nat) (h : matchOk q d a b x y = true) :
    x = a ∧ y = b ∧ d = 2 := by
  simp only [matchOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h; omega

theorem match_unquantized (d a b x y : Nat) : matchOk false d a b x y = false := by
  simp [matchOk]

structure Ref where native : Option (Nat × Nat × Nat) deriving Repr
def attachOk (r : Ref) : Bool := Option.isNone r.native
theorem no_double_attach (d t s : Nat) : attachOk ⟨some (d, t, s)⟩ = false := by
  simp [attachOk]

def publish (table : List Ref) (pending : List (Nat × Nat)) (allOk : Bool) (scratch : Nat) : List Ref :=
  if allOk then
    table.mapIdx (fun i r => match pending.lookup i with
      | some ty => ⟨some (i, ty, scratch)⟩ | none => r)
  else table

-- fix: use if_false to close the else branch
theorem publish_failed (t : List Ref) (p : List (Nat × Nat)) (s : Nat) : publish t p false s = t := by
  simp [publish]

theorem publish_length (t : List Ref) (p : List (Nat × Nat)) (ok : Bool) (s : Nat) :
    (publish t p ok s).length = t.length := by
  unfold publish; cases ok <;> simp

theorem publish_shared_scratch (t : List Ref) (p : List (Nat × Nat)) (s : Nat) :
    ∀ r ∈ publish t p true s, ∀ d ty sc, r.native = some (d, ty, sc) → (sc = s ∨ r ∈ t) := by
  intro r hr d ty sc hn; unfold publish at hr; simp only [if_true] at hr
  rw [List.mem_mapIdx] at hr; obtain ⟨i, hlt, rfl⟩ := hr; simp only at hn
  cases hl : p.lookup i with
  | some ty' =>
    simp only [hl] at hn
    exact Or.inl (by
      have : some (i, ty', s) = some (d, ty, sc) := hn
      exact (Option.some.inj this).2.2.symm)
  | none => exact Or.inr (List.getElem_mem hlt)

def maxIn (ws : List Nat) : Nat := ws.foldr Nat.max 0

-- fix: use a name that's in scope (a/as instead of hd/tl)
theorem max_in_ge (ws : List Nat) : ∀ w ∈ ws, w ≤ maxIn ws := by
  induction ws with
  | nil => simp
  | cons a as ih =>
    intro w hw; simp only [List.mem_cons] at hw; simp only [maxIn, List.foldr_cons]
    rcases hw with rfl | hmem
    · exact Nat.le_max_left _ _
    · exact le_trans (ih w hmem) (Nat.le_max_right _ _)

def loadOk (pending : List (Nat × Nat)) : Bool := 0 < pending.length
theorem empty_load_refused : loadOk [] = false := by simp [loadOk]

end Ref.NativeDense

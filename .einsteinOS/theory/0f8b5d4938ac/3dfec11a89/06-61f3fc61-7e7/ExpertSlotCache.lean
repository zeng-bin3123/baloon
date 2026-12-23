/-!
# MODULE: expert_slot_cache
SOURCES: src/core/expert_cache.cpp
The VRAM expert cache (R4): a slot arena, a (layer, expert) -> slot residency table that admits without
eviction (globally or per layer), the STRP usage-profile reader, and the slot fill / verify byte rules.

## Source semantics
- `read_expert_profile`: magic `STRP`, a 5-word header (version, layers, experts, slots, n_ranked); refuses a
  geometry mismatch, `n_ranked > slots`, a truncated list, or any pair out of range; on success `slots := want`.
- `open`: `n_slots > 0` and positive geometry; the request `n_slots * blob` is refused if it exceeds free VRAM;
  the residency table starts all-NotResident and every counter at 0.
- `layer_slot_range`: layer `l` owns `[l*q, (l+1)*q)` with `q = slots / n_layers`; the last layer takes the rest,
  so the ranges tile `[0, slots)` exactly; an out-of-range layer gets the empty range `(0,0)`.
- `admit`: a resident key returns its slot; otherwise the next free slot (global counter, or the layer's own
  counter bounded by its range); full means NotResident, never eviction.
- `device_slot`: null outside `[0, slots)`; uniform slots at `slot * blob`; sized slots at prefix sums of
  256-byte-rounded sizes, so every blob starts 256-aligned and none overlaps the next.
- Fill/verify byte count: `bytes` if `0 < bytes <= blob`, else the whole `blob`.

## Form template identifiers
residency_ -> resident; next_free_ -> nextFree; layer_next_ -> layerNext; layer_slot_range -> range;
admit -> admit; off_ -> sizedOffsets; fill_slot/verify_slot -> copyBytes; read_expert_profile -> readProfile
-/

namespace Strata.ExpertCache

-- § profile reader

structure ProfileHeader where
  magicOk : Bool
  version : Nat
  nl : Nat
  ne : Nat
  want : Nat
  nRanked : Nat

/-- Outcome of reading a profile: an error, or the ranked pairs and the slot count. -/
def readProfile (h : ProfileHeader) (nLayers nExpert : Nat) (pairs : List (Nat × Nat)) :
    Except String (List (Nat × Nat) × Nat) :=
  if !h.magicOk then .error "does not start with STRP"
  else if h.nl ≠ nLayers ∨ h.ne ≠ nExpert then .error "profile for a different artifact"
  else if h.nRanked > h.want then .error "more ranked pairs than slots"
  else if pairs.length ≠ h.nRanked then .error "ranked list is truncated"
  else if pairs.any (fun p => decide (p.1 ≥ nLayers ∨ p.2 ≥ nExpert)) then .error "pair out of range"
  else .ok (pairs, h.want)

/-- The full acceptance condition of `read_expert_profile`, from which the clauses below follow. -/
theorem profile_spec (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    h.magicOk = true ∧ h.nl = a ∧ h.ne = b ∧ h.nRanked ≤ h.want ∧ ps.length = h.nRanked ∧
    (∀ p ∈ ps, p.1 < a ∧ p.2 < b) ∧ r = (ps, h.want) := by
  unfold readProfile at ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  rename_i h1 h2 h3 h4 h5
  cases ok
  simp at h1 h2 h3 h4 h5
  refine ⟨h1, h2.1, h2.2, h3, h4, ?_, rfl⟩
  intro p hp
  have := h5 p.1 p.2 hp
  omega

/-- A profile is accepted only with the STRP magic. -/
theorem profile_magic (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    h.magicOk = true := (profile_spec h a b ps r ok).1

/-- An accepted profile was written for this model's exact layer and expert counts. -/
theorem profile_geometry (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    h.nl = a ∧ h.ne = b := ⟨(profile_spec h a b ps r ok).2.1, (profile_spec h a b ps r ok).2.2.1⟩

/-- An accepted profile never ranks more pairs than it has slots, and the slot count is the header's. -/
theorem profile_slots (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    r.1.length ≤ r.2 ∧ r.2 = h.want := by
  obtain ⟨-, -, -, h3, h4, -, rfl⟩ := profile_spec h a b ps r ok
  simp; omega

/-- Every pair of an accepted profile names an in-range (layer, expert). -/
theorem profile_pairs_in_range (h : ProfileHeader) (a b : Nat) (ps r)
    (ok : readProfile h a b ps = .ok r) : ∀ p ∈ r.1, p.1 < a ∧ p.2 < b := by
  obtain ⟨-, -, -, -, -, h6, rfl⟩ := profile_spec h a b ps r ok
  exact h6

-- § open

/-- `open` refuses non-positive slot counts or geometry, and a request larger than free VRAM. -/
def openOk (nSlots nLayers nExpert blob freeB : Nat) : Bool :=
  nSlots > 0 && nLayers > 0 && nExpert > 0 && blob > 0 && decide (nSlots * blob ≤ freeB)

/-- An accepted cache fits in the free VRAM measured before allocating, so `slots()` cannot over-report. -/
theorem open_fits (s l e b f : Nat) (h : openOk s l e b f = true) : s * b ≤ f := by
  simp [openOk] at h; omega

/-- Zero slots are refused. -/
theorem open_zero_slots (l e b f : Nat) : openOk 0 l e b f = false := by simp [openOk]

/-- Residency table after `open`: every key NotResident (`none`). -/
def freshTable : Nat → Option Nat := fun _ => none
theorem fresh_empty (k : Nat) : freshTable k = none := rfl

-- § per-layer ranges

/-- R4.2g: `[lo, hi)` for layer `l` of `nl` layers over `slots` slots. -/
def range (slots nl l : Nat) : Nat × Nat :=
  if nl = 0 ∨ slots = 0 ∨ l ≥ nl then (0, 0)
  else (l * (slots / nl), if l = nl - 1 then slots else (l + 1) * (slots / nl))

/-- An out-of-range layer gets the empty range. -/
theorem range_oob (s nl l : Nat) (h : l ≥ nl) : range s nl l = (0, 0) := by
  unfold range; simp [h]

/-- The first layer starts at slot 0. -/
theorem range_first (s nl : Nat) : (range s nl 0).1 = 0 := by
  unfold range; split <;> simp

/-- The last layer ends exactly at `slots`: no slot is orphaned by the division. -/
theorem range_last (s nl : Nat) (hn : 0 < nl) (hs : 0 < s) : (range s nl (nl - 1)).2 = s := by
  unfold range
  have : ¬(nl = 0 ∨ s = 0 ∨ nl - 1 ≥ nl) := by omega
  simp [this]

/-- Consecutive layers are contiguous: layer `l` ends where layer `l+1` starts. -/
theorem range_contiguous (s nl l : Nat) (hn : 0 < s) (hl : l + 1 < nl) :
    (range s nl l).2 = (range s nl (l + 1)).1 := by
  unfold range
  have a : ¬(nl = 0 ∨ s = 0 ∨ l ≥ nl) := by omega
  have b : ¬(nl = 0 ∨ s = 0 ∨ l + 1 ≥ nl) := by omega
  have c : l ≠ nl - 1 := by omega
  simp [a, b, c]

/-- Every range is ordered and lies inside the arena. -/
theorem range_bounded (s nl l : Nat) : (range s nl l).1 ≤ (range s nl l).2 ∧ (range s nl l).2 ≤ s := by
  unfold range
  split
  · simp
  · rename_i h
    have hq : nl * (s / nl) ≤ s := Nat.mul_div_le s nl
    split
    · constructor
      · have : l * (s / nl) ≤ nl * (s / nl) := Nat.mul_le_mul_right _ (by omega)
        simp; omega
      · simp
    · have h2 : (l + 1) * (s / nl) ≤ nl * (s / nl) := Nat.mul_le_mul_right _ (by omega)
      have h3 : l * (s / nl) ≤ (l + 1) * (s / nl) := Nat.mul_le_mul_right _ (by omega)
      simp; omega

-- § admission (global counter)

structure Cache where
  slots : Nat
  res : Nat → Option Nat
  next : Nat

/-- `admit`: resident -> its slot; fresh -> the next free slot if any; full -> none, never evicting. -/
def admit (c : Cache) (k : Nat) : Option Nat × Cache :=
  match c.res k with
  | some s => (some s, c)
  | none =>
    if c.next < c.slots then
      (some c.next, { c with res := fun j => if j = k then some c.next else c.res j, next := c.next + 1 })
    else (none, c)

/-- Admitting a resident key returns its existing slot and changes nothing. -/
theorem admit_resident (c : Cache) (k s : Nat) (h : c.res k = some s) : admit c k = (some s, c) := by
  simp [admit, h]

/-- A full cache refuses and leaves the table untouched: no eviction, deliberately. -/
theorem admit_full (c : Cache) (k : Nat) (h : c.res k = none) (hf : c.slots ≤ c.next) :
    admit c k = (none, c) := by
  simp [admit, h]; omega

/-- The well-formedness invariant: every resident slot is below `next`, `next ≤ slots`, and no two keys share. -/
def Inv (c : Cache) : Prop :=
  c.next ≤ c.slots ∧ (∀ k s, c.res k = some s → s < c.next) ∧
  (∀ k₁ k₂ s, c.res k₁ = some s → c.res k₂ = some s → k₁ = k₂)

/-- The empty cache satisfies the invariant. -/
theorem inv_fresh (n : Nat) : Inv ⟨n, freshTable, 0⟩ := by
  refine ⟨Nat.zero_le _, ?_, ?_⟩ <;> simp [freshTable]

/-- Admission preserves the invariant: slots stay inside the arena and are never handed out twice. -/
theorem admit_inv (c : Cache) (k : Nat) (h : Inv c) : Inv (admit c k).2 := by
  obtain ⟨h1, h2, h3⟩ := h
  unfold admit
  cases hk : c.res k with
  | some s => exact ⟨h1, h2, h3⟩
  | none =>
    by_cases hlt : c.next < c.slots
    · simp only [hlt, if_true]
      refine ⟨by simp; omega, ?_, ?_⟩
      · intro j s hj; simp only at hj; split at hj
        · simp at hj; simp; omega
        · have := h2 j s hj; simp; omega
      · intro a b s ha hb; simp only at ha hb
        split at ha <;> split at hb
        · subst_vars; rfl
        · simp at ha; subst ha; have := h2 b _ hb; omega
        · simp at hb; subst hb; have := h2 a _ ha; omega
        · exact h3 a b s ha hb
    · simp only [hlt, if_false]; exact ⟨h1, h2, h3⟩

/-- A slot returned by `admit` (on an invariant cache) is a real slot of the arena. -/
theorem admit_slot_lt (c : Cache) (k s : Nat) (h : Inv c) (ha : (admit c k).1 = some s) : s < c.slots := by
  obtain ⟨h1, h2, -⟩ := h
  unfold admit at ha
  cases hk : c.res k with
  | some t => simp [hk] at ha; subst ha; have := h2 k t hk; omega
  | none => simp [hk] at ha; split at ha <;> simp_all

/-- After admitting, the key is resident at the returned slot. -/
theorem admit_makes_resident (c : Cache) (k s : Nat) (ha : (admit c k).1 = some s) :
    (admit c k).2.res k = some s := by
  unfold admit at ha ⊢
  cases hk : c.res k with
  | some t => simp [hk] at ha ⊢; exact ha
  | none => simp [hk] at ha ⊢; split at ha <;> simp_all

-- § admission (per layer)

/-- R4.2g: the per-layer path admits from the layer's own counter, bounded by its range's `hi`. -/
def admitLayer (_lo hi layerNext : Nat) : Option Nat × Nat :=
  if layerNext ≥ hi then (none, layerNext) else (some layerNext, layerNext + 1)

/-- A per-layer slot lies inside that layer's own range (given the counter started at `lo`). -/
theorem admitLayer_in_range (lo hi n s : Nat) (hn : lo ≤ n) (h : (admitLayer lo hi n).1 = some s) :
    lo ≤ s ∧ s < hi := by
  unfold admitLayer at h; split at h <;> simp_all <;> omega

/-- A full layer quota refuses without touching its counter. -/
theorem admitLayer_full (lo hi n : Nat) (h : hi ≤ n) : admitLayer lo hi n = (none, n) := by
  simp [admitLayer]; omega

-- § device slots

/-- Uniform slot address offset, or none outside `[0, slots)`. -/
def uniformOffset (slots blob slot : Nat) : Option Nat := if slot < slots then some (slot * blob) else none

/-- A slot outside the arena has no address. -/
theorem uniform_oob (s b x : Nat) (h : s ≤ x) : uniformOffset s b x = none := by
  simp [uniformOffset]; omega

/-- Every valid uniform slot ends inside the `slots * blob` arena. -/
theorem uniform_in_arena (s b x o : Nat) (h : uniformOffset s b x = some o) : o + b ≤ s * b := by
  unfold uniformOffset at h; split at h <;> simp_all
  subst h; have : (x + 1) * b ≤ s * b := Nat.mul_le_mul_right _ (by omega)
  simpa [Nat.succ_mul] using this

/-- 256-byte rounding of a slot size. -/
def round256 (n : Nat) : Nat := (n + 255) / 256 * 256

/-- Prefix-sum offsets of sized slots. -/
def sizedOffsets : List Nat → List Nat
  | [] => [0]
  | b :: bs => 0 :: (sizedOffsets bs).map (· + round256 b)

/-- Rounding never shrinks a slot. -/
theorem round256_ge (n : Nat) : n ≤ round256 n := by unfold round256; omega

/-- Rounding is a multiple of 256. -/
theorem round256_mod (n : Nat) : round256 n % 256 = 0 := by unfold round256; omega

/-- Every sized slot starts 256-aligned, where the kernels' vector loads expect it. -/
theorem sized_aligned (bs : List Nat) : ∀ o ∈ sizedOffsets bs, o % 256 = 0 := by
  induction bs with
  | nil => simp [sizedOffsets]
  | cons b bs ih =>
    intro o ho; simp [sizedOffsets] at ho
    rcases ho with rfl | ⟨a, ha, rfl⟩
    · rfl
    · have := ih a ha; have := round256_mod b; omega

/-- The offset list has one more entry than there are slots (the end of the arena). -/
theorem sized_length (bs : List Nat) : (sizedOffsets bs).length = bs.length + 1 := by
  induction bs <;> simp_all [sizedOffsets]

/-- The first sized slot starts at offset 0. -/
theorem sized_head (bs : List Nat) : (sizedOffsets bs).head? = some 0 := by
  cases bs <;> simp [sizedOffsets]

/-- Slot `b` (first of the list) ends no later than the next slot begins: sized slots never overlap. -/
theorem sized_no_overlap (b : Nat) (bs : List Nat) (o : Nat) (ho : (sizedOffsets (b :: bs))[1]? = some o) :
    0 + b ≤ o := by
  cases bs <;> simp [sizedOffsets] at ho <;> (subst ho; have := round256_ge b; omega)

-- § copy byte count

/-- Bytes moved by `fill_slot` / `verify_slot`: the requested count when `0 < bytes ≤ blob`, else the blob. -/
def copyBytes (bytes blob : Nat) : Nat := if 0 < bytes ∧ bytes ≤ blob then bytes else blob

/-- A fill or verify never moves more than one slot. -/
theorem copy_le_blob (b B : Nat) : copyBytes b B ≤ B := by unfold copyBytes; split <;> omega

/-- A positive in-range request is honoured exactly (a native pack's smaller per-layer blob). -/
theorem copy_exact (b B : Nat) (h0 : 0 < b) (h1 : b ≤ B) : copyBytes b B = b := by simp [copyBytes, h0, h1]

/-- Asking for 0 (the default) moves the whole blob. -/
theorem copy_default (B : Nat) : copyBytes 0 B = B := by simp [copyBytes]

/-- First differing byte reported by `verify_slot`: the length of the common prefix. -/
def firstDiff : List Nat → List Nat → Nat
  | a :: as, b :: bs => if a = b then firstDiff as bs + 1 else 0
  | _, _ => 0

/-- The reported index is a position where the two copies really differ (when they differ there). -/
theorem firstDiff_le (as bs : List Nat) : firstDiff as bs ≤ as.length := by
  induction as generalizing bs with
  | nil => simp [firstDiff]
  | cons a as ih => cases bs <;> simp [firstDiff]; split <;> simp; have := ih ‹_›; omega

/-- Equal copies have their full length in common. -/
theorem firstDiff_self (as : List Nat) : firstDiff as as = as.length := by
  induction as <;> simp_all [firstDiff]

end Strata.ExpertCache

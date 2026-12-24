/-!
# MODULE: expert_slot_cache
SOURCES: src/core/expert_cache.cpp
Port of the VRAM expert cache: profile validation, slot arena, residency table with no-eviction
admission (global and per-layer), 256-byte-aligned sized slots, fill/verify byte rules.
-/

namespace Baloon.SlotCache

-- § STRP profile validation

structure ProfileHdr where
  validMagic : Bool
  ver : Nat
  layers : Nat
  experts : Nat
  requestedSlots : Nat
  rankedCount : Nat

def validateProfile (hdr : ProfileHdr) (modelLayers modelExperts : Nat)
    (ranked : List (Nat × Nat)) : Except String (List (Nat × Nat) × Nat) :=
  if !hdr.validMagic then .error "bad magic"
  else if hdr.layers ≠ modelLayers ∨ hdr.experts ≠ modelExperts then .error "geometry mismatch"
  else if hdr.rankedCount > hdr.requestedSlots then .error "ranked exceeds slots"
  else if ranked.length ≠ hdr.rankedCount then .error "truncated"
  else if ranked.any (fun p => decide (p.1 ≥ modelLayers ∨ p.2 ≥ modelExperts)) then .error "out of range"
  else .ok (ranked, hdr.requestedSlots)

private theorem profileInvariant (hdr : ProfileHdr) (nl ne : Nat) (ps result)
    (hok : validateProfile hdr nl ne ps = .ok result) :
    hdr.validMagic = true ∧ hdr.layers = nl ∧ hdr.experts = ne ∧
    hdr.rankedCount ≤ hdr.requestedSlots ∧ ps.length = hdr.rankedCount ∧
    (∀ p ∈ ps, p.1 < nl ∧ p.2 < ne) ∧ result = (ps, hdr.requestedSlots) := by
  unfold validateProfile at hok
  split at hok; · cases hok
  split at hok; · cases hok
  split at hok; · cases hok
  split at hok; · cases hok
  split at hok; · cases hok
  rename_i c1 c2 c3 c4 c5; cases hok; simp at c1 c2 c3 c4 c5
  exact ⟨c1, c2.1, c2.2, c3, c4, fun p hp => by have := c5 p.1 p.2 hp; omega, rfl⟩

theorem profileRequiresMagic (h : ProfileHdr) (a b : Nat) (ps r)
    (hok : validateProfile h a b ps = .ok r) : h.validMagic = true :=
  (profileInvariant h a b ps r hok).1

theorem profileMatchesModel (h : ProfileHdr) (a b : Nat) (ps r)
    (hok : validateProfile h a b ps = .ok r) : h.layers = a ∧ h.experts = b :=
  ⟨(profileInvariant h a b ps r hok).2.1, (profileInvariant h a b ps r hok).2.2.1⟩

theorem profileSlotBounds (h : ProfileHdr) (a b : Nat) (ps r)
    (hok : validateProfile h a b ps = .ok r) : r.1.length ≤ r.2 ∧ r.2 = h.requestedSlots := by
  obtain ⟨-, -, -, h3, h4, -, rfl⟩ := profileInvariant h a b ps r hok; simp; omega

theorem profilePairsValid (h : ProfileHdr) (a b : Nat) (ps r)
    (hok : validateProfile h a b ps = .ok r) : ∀ p ∈ r.1, p.1 < a ∧ p.2 < b := by
  obtain ⟨-, -, -, -, -, h6, rfl⟩ := profileInvariant h a b ps r hok; exact h6

-- § cache opening

def cacheOpenable (nSlots nLayers nExp blobSz freeVram : Nat) : Bool :=
  nSlots > 0 && nLayers > 0 && nExp > 0 && blobSz > 0 && decide (nSlots * blobSz ≤ freeVram)

theorem openedCacheFitsVram (s l e b f : Nat) (h : cacheOpenable s l e b f = true) :
    s * b ≤ f := by simp [cacheOpenable] at h; omega

theorem zeroSlotsRejected (l e b f : Nat) : cacheOpenable 0 l e b f = false := by
  simp [cacheOpenable]

def emptyResidency : Nat → Option Nat := Function.const Nat none
theorem emptyIsEmpty (k : Nat) : emptyResidency k = none := by simp [emptyResidency, Function.const]

-- § layer slot ranges

def layerRange (totalSlots numLayers layerIdx : Nat) : Nat × Nat :=
  if numLayers = 0 ∨ totalSlots = 0 ∨ layerIdx ≥ numLayers then (0, 0)
  else
    let q := totalSlots / numLayers
    (layerIdx * q, if layerIdx = numLayers - 1 then totalSlots else (layerIdx + 1) * q)

theorem outOfRangeLayerEmpty (s nl l : Nat) (h : l ≥ nl) :
    layerRange s nl l = (0, 0) := by unfold layerRange; simp [h]

theorem firstLayerStartsAtZero (s nl : Nat) : (layerRange s nl 0).1 = 0 := by
  unfold layerRange; split <;> simp

theorem lastLayerCoversAll (s nl : Nat) (hn : 0 < nl) (hs : 0 < s) :
    (layerRange s nl (nl - 1)).2 = s := by
  unfold layerRange
  have h1 : ¬(nl = 0 ∨ s = 0 ∨ nl - 1 ≥ nl) := by omega
  simp only [h1, ite_false]
  simp

theorem layersContiguous (s nl l : Nat) (hs : 0 < s) (hl : l + 1 < nl) :
    (layerRange s nl l).2 = (layerRange s nl (l + 1)).1 := by
  unfold layerRange
  have a : ¬(nl = 0 ∨ s = 0 ∨ l ≥ nl) := by omega
  have b : ¬(nl = 0 ∨ s = 0 ∨ l + 1 ≥ nl) := by omega
  have c : l ≠ nl - 1 := by omega
  simp [a, b, c]

theorem rangeOrdered (s nl l : Nat) :
    (layerRange s nl l).1 ≤ (layerRange s nl l).2 ∧ (layerRange s nl l).2 ≤ s := by
  unfold layerRange; split
  · simp
  · rename_i hcond
    have hq : nl * (s / nl) ≤ s := Nat.mul_div_le s nl
    split
    · constructor
      · have : l * (s / nl) ≤ nl * (s / nl) := Nat.mul_le_mul_right _ (by omega)
        simp; omega
      · simp
    · have h2 : (l + 1) * (s / nl) ≤ nl * (s / nl) := Nat.mul_le_mul_right _ (by omega)
      have h3 : l * (s / nl) ≤ (l + 1) * (s / nl) := Nat.mul_le_mul_right _ (by omega)
      simp; omega

-- § global counter admission

structure SlotArena where
  capacity : Nat
  lookup : Nat → Option Nat
  cursor : Nat

def tryAdmit (arena : SlotArena) (key : Nat) : Option Nat × SlotArena :=
  match arena.lookup key with
  | some slot => (some slot, arena)
  | none =>
    if arena.cursor < arena.capacity then
      (some arena.cursor,
       { arena with
         lookup := fun j => if j = key then some arena.cursor else arena.lookup j
         cursor := arena.cursor + 1 })
    else (none, arena)

theorem admitExistingKey (a : SlotArena) (k s : Nat) (h : a.lookup k = some s) :
    tryAdmit a k = (some s, a) := by simp [tryAdmit, h]

theorem fullArenaRefuses (a : SlotArena) (k : Nat)
    (hn : a.lookup k = none) (hf : a.capacity ≤ a.cursor) :
    tryAdmit a k = (none, a) := by simp [tryAdmit, hn]; omega

def WellFormed (a : SlotArena) : Prop :=
  a.cursor ≤ a.capacity ∧
  (∀ k s, a.lookup k = some s → s < a.cursor) ∧
  (∀ k1 k2 s, a.lookup k1 = some s → a.lookup k2 = some s → k1 = k2)

theorem emptyArenaWellFormed (n : Nat) : WellFormed ⟨n, emptyResidency, 0⟩ := by
  refine ⟨Nat.zero_le _, ?_, ?_⟩ <;> simp [emptyResidency]

theorem admitPreservesWF (a : SlotArena) (k : Nat) (h : WellFormed a) :
    WellFormed (tryAdmit a k).2 := by
  obtain ⟨h1, h2, h3⟩ := h; unfold tryAdmit
  cases hk : a.lookup k with
  | some s => exact ⟨h1, h2, h3⟩
  | none =>
    by_cases hlt : a.cursor < a.capacity
    · simp only [hlt, if_true]; refine ⟨by simp; omega, ?_, ?_⟩
      · intro j s hj; simp only at hj; split at hj
        · simp at hj; simp; omega
        · have := h2 j s hj; simp; omega
      · intro x y s hx hy; simp only at hx hy
        split at hx <;> split at hy
        · subst_vars; rfl
        · simp at hx; subst hx; have := h2 y _ hy; omega
        · simp at hy; subst hy; have := h2 x _ hx; omega
        · exact h3 x y s hx hy
    · simp only [hlt, if_false]; exact ⟨h1, h2, h3⟩

theorem admittedSlotInBounds (a : SlotArena) (k s : Nat) (hwf : WellFormed a)
    (ha : (tryAdmit a k).1 = some s) : s < a.capacity := by
  obtain ⟨h1, h2, -⟩ := hwf; unfold tryAdmit at ha
  cases hk : a.lookup k with
  | some t => simp [hk] at ha; subst ha; have := h2 k t hk; omega
  | none => simp [hk] at ha; split at ha <;> simp_all

theorem admittedKeyBecomesResident (a : SlotArena) (k s : Nat)
    (ha : (tryAdmit a k).1 = some s) : (tryAdmit a k).2.lookup k = some s := by
  unfold tryAdmit at ha ⊢
  cases hk : a.lookup k with
  | some t => simp [hk] at ha ⊢; exact ha
  | none => simp [hk] at ha ⊢; split at ha <;> simp_all

-- § per-layer admission

def admitInLayer (_lo hi layerCursor : Nat) : Option Nat × Nat :=
  if layerCursor ≥ hi then (none, layerCursor) else (some layerCursor, layerCursor + 1)

theorem layerSlotInRange (lo hi cur s : Nat) (hstart : lo ≤ cur)
    (h : (admitInLayer lo hi cur).1 = some s) : lo ≤ s ∧ s < hi := by
  unfold admitInLayer at h; split at h <;> simp_all <;> omega

theorem fullLayerRefuses (lo hi cur : Nat) (h : hi ≤ cur) :
    admitInLayer lo hi cur = (none, cur) := by simp [admitInLayer]; omega

-- § device slot offsets

def uniformSlotAddr (numSlots blobSz slotIdx : Nat) : Option Nat :=
  if slotIdx < numSlots then some (slotIdx * blobSz) else none

theorem slotOutOfBoundsIsNone (s b x : Nat) (h : s ≤ x) :
    uniformSlotAddr s b x = none := by simp [uniformSlotAddr]; omega

theorem uniformSlotFitsArena (s b x off : Nat)
    (h : uniformSlotAddr s b x = some off) : off + b ≤ s * b := by
  unfold uniformSlotAddr at h; split at h <;> simp_all
  subst h; have : (x + 1) * b ≤ s * b := Nat.mul_le_mul_right _ (by omega)
  simpa [Nat.succ_mul] using this

-- § 256-byte aligned sized slots

def alignTo256 (n : Nat) : Nat :=
  let rem := n % 256
  if rem = 0 then n else n + (256 - rem)

def sizedSlotOffsets : List Nat → List Nat
  | [] => [0]
  | sz :: rest => 0 :: (sizedSlotOffsets rest).map (· + alignTo256 sz)

theorem alignNeverShrinks (n : Nat) : n ≤ alignTo256 n := by
  simp only [alignTo256]
  by_cases h : n % 256 = 0 <;> simp [h] <;> omega

theorem alignIsMultiple (n : Nat) : alignTo256 n % 256 = 0 := by
  simp only [alignTo256]
  by_cases h : n % 256 = 0 <;> simp [h] <;> omega

theorem allOffsetsAligned (sizes : List Nat) :
    ∀ off ∈ sizedSlotOffsets sizes, off % 256 = 0 := by
  induction sizes with
  | nil => simp [sizedSlotOffsets]
  | cons sz rest ih =>
    intro o ho; simp [sizedSlotOffsets] at ho
    rcases ho with rfl | ⟨prev, hprev, rfl⟩
    · rfl
    · have := ih prev hprev; have := alignIsMultiple sz; omega

theorem offsetListLength (bs : List Nat) :
    (sizedSlotOffsets bs).length = bs.length + 1 := by
  induction bs <;> simp_all [sizedSlotOffsets]

theorem firstOffsetIsZero (bs : List Nat) : (sizedSlotOffsets bs).head? = some 0 := by
  cases bs <;> simp [sizedSlotOffsets]

theorem sizedSlotsNoOverlap (sz : Nat) (rest : List Nat) (nextOff : Nat)
    (h : (sizedSlotOffsets (sz :: rest))[1]? = some nextOff) : sz ≤ nextOff := by
  cases rest <;> simp [sizedSlotOffsets] at h <;> (subst h; have := alignNeverShrinks sz; omega)

-- § fill/verify byte count

def transferBytes (requested blobSz : Nat) : Nat :=
  if 0 < requested ∧ requested ≤ blobSz then requested else blobSz

theorem transferCappedAtBlob (req blob : Nat) : transferBytes req blob ≤ blob := by
  unfold transferBytes; split <;> omega

theorem exactTransferWhenValid (req blob : Nat) (h1 : 0 < req) (h2 : req ≤ blob) :
    transferBytes req blob = req := by simp [transferBytes, h1, h2]

theorem defaultTransfersWholeBlob (blob : Nat) : transferBytes 0 blob = blob := by
  simp [transferBytes]

-- § verify mismatch position

def mismatchAt : List Nat → List Nat → Nat
  | x :: xs, y :: ys => if x = y then mismatchAt xs ys + 1 else 0
  | _, _ => 0

theorem mismatchBounded (xs ys : List Nat) : mismatchAt xs ys ≤ xs.length := by
  induction xs generalizing ys with
  | nil => simp [mismatchAt]
  | cons x xs ih => cases ys <;> simp [mismatchAt]; split <;> simp; have := ih ‹_›; omega

theorem identicalFullMatch (xs : List Nat) : mismatchAt xs xs = xs.length := by
  induction xs <;> simp_all [mismatchAt]

end Baloon.SlotCache

/-!
# MODULE: expert_source_dispatch
SOURCES: src/core/expert_source.cpp
Port of expert sources and the dispatch adapter: file/arena blob lookup, hit/miss job building,
PCIe share splitting, GGUF chunked loading, resident arena pinning.
-/

namespace Baloon.ExpertDispatch

-- § blob addressing

abbrev blobStride : Nat := 1382400
abbrev activationWidth : Nat := 2560

def flatBlobIdx (numExperts totalBlobs layer expert : Nat) : Option Nat :=
  if expert ≥ numExperts then none
  else if layer * numExperts + expert ≥ totalBlobs then none
  else some (layer * numExperts + expert)

theorem expertAxisGuard : flatBlobIdx 512 (48 * 512) 0 512 = none := by native_decide
theorem flatAliasBlocked : flatBlobIdx 512 (48 * 512) 1 0 = some 512 := by native_decide

theorem flatIdxProperties (ne bl l e idx : Nat)
    (h : flatBlobIdx ne bl l e = some idx) :
    idx < bl ∧ idx / ne = l ∧ idx % ne = e := by
  unfold flatBlobIdx at h
  split at h; · cases h
  split at h; · cases h
  cases h; rename_i h1 h2
  refine ⟨by omega, ?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]
    rw [Nat.div_eq_of_lt (by omega)]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right]; exact Nat.mod_eq_of_lt (by omega)

def byteOffsetOfBlob (idx : Nat) : Nat := idx * blobStride

theorem blobFitsInFile (numBlobs idx : Nat) (h : idx < numBlobs) :
    byteOffsetOfBlob idx + blobStride ≤ numBlobs * blobStride := by
  unfold byteOffsetOfBlob
  have : (idx + 1) * blobStride ≤ numBlobs * blobStride := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

def fileSizeMatches (sz layers experts : Nat) : Bool :=
  sz == layers * experts * blobStride

theorem fileSizeIff (f l e : Nat) :
    fileSizeMatches f l e = true ↔ f = l * e * blobStride := by simp [fileSizeMatches]

-- § single-token dispatch guards

inductive DispatchErr | wrongWidth | nativePack | expertOOB | noBlob deriving DecidableEq

def checkDispatch (embdWidth : Nat) (isNative : Bool) (routedIds : List Nat)
    (numExperts : Nat) : Option DispatchErr :=
  if embdWidth ≠ activationWidth then some .wrongWidth
  else if isNative then some .nativePack
  else if routedIds.any (fun e => decide (e ≥ numExperts)) then some .expertOOB
  else none

theorem wrongWidthRefused (w : Nat) (n : Bool) (ids : List Nat) (ne : Nat) (h : w ≠ activationWidth) :
    checkDispatch w n ids ne = some .wrongWidth := by simp [checkDispatch, h]

theorem nativePackRefused (ids : List Nat) (ne : Nat) :
    checkDispatch activationWidth true ids ne = some .nativePack := by simp [checkDispatch]

theorem acceptedIdsInRange (w : Nat) (n : Bool) (ids : List Nat) (ne : Nat)
    (h : checkDispatch w n ids ne = none) : ∀ e ∈ ids, e < ne := by
  unfold checkDispatch at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  rename_i hids; simp at hids; intro e he; have := hids e he; omega

-- § miss job slots

def collectMissSlots : Nat → List Bool → List Nat
  | _, [] => []
  | idx, isHit :: rest =>
    if isHit then collectMissSlots (idx + 1) rest
    else idx :: collectMissSlots (idx + 1) rest

def missSlots (hitMask : List Bool) : List Nat := collectMissSlots 0 hitMask
def hitCount (mask : List Bool) : Nat := (mask.filter id).length

theorem missesAndHitsPartition_aux (base : Nat) (mask : List Bool) :
    (collectMissSlots base mask).length + hitCount mask = mask.length := by
  induction mask generalizing base with
  | nil => rfl
  | cons b bs ih =>
    have := ih (base + 1)
    cases b <;> simp [collectMissSlots, hitCount, List.filter_cons] at * <;> omega

theorem missesAndHitsPartition (mask : List Bool) :
    (missSlots mask).length + hitCount mask = mask.length :=
  missesAndHitsPartition_aux 0 mask

theorem missSlotBounds_aux (base : Nat) (mask : List Bool) :
    ∀ s ∈ collectMissSlots base mask, base ≤ s ∧ s < base + mask.length := by
  induction mask generalizing base with
  | nil => simp [collectMissSlots]
  | cons b bs ih =>
    intro s hs; cases b <;> simp [collectMissSlots] at hs
    · rcases hs with rfl | hs
      · simp
      · have := ih (base + 1) s hs; simp; omega
    · have := ih (base + 1) s hs; simp; omega

theorem missSlotValid (mask : List Bool) :
    ∀ s ∈ missSlots mask, s < mask.length := by
  intro s hs; have := missSlotBounds_aux 0 mask s hs; omega

theorem missSlotIsNotHit_aux (base : Nat) (mask : List Bool) :
    ∀ s ∈ collectMissSlots base mask, mask[s - base]? = some false := by
  induction mask generalizing base with
  | nil => simp [collectMissSlots]
  | cons b bs ih =>
    intro s hs; cases b <;> simp [collectMissSlots] at hs
    · rcases hs with rfl | hs
      · simp
      · have h1 := ih (base + 1) s hs; have h2 := missSlotBounds_aux (base + 1) bs s hs
        have : s - base = (s - (base + 1)) + 1 := by omega
        rw [this]; simpa using h1
    · have h1 := ih (base + 1) s hs; have h2 := missSlotBounds_aux (base + 1) bs s hs
      have : s - base = (s - (base + 1)) + 1 := by omega
      rw [this]; simpa using h1

theorem missSlotIsNotHit (mask : List Bool) :
    ∀ s ∈ missSlots mask, mask[s]? = some false := by
  intro s hs; simpa using missSlotIsNotHit_aux 0 mask s hs

theorem missSlotsSorted_aux (base : Nat) (mask : List Bool) :
    (collectMissSlots base mask).Pairwise (· < ·) := by
  induction mask generalizing base with
  | nil => simp [collectMissSlots]
  | cons b bs ih =>
    cases b <;> simp [collectMissSlots]
    · refine ⟨fun s hs => ?_, ih (base + 1)⟩
      have := missSlotBounds_aux (base + 1) bs s hs; omega
    · exact ih (base + 1)

theorem missSlotDistinct (mask : List Bool) : (missSlots mask).Nodup :=
  (missSlotsSorted_aux 0 mask).imp (fun h => Nat.ne_of_lt h)

theorem allMissesIdentity_aux (base n : Nat) :
    collectMissSlots base (List.replicate n false) = List.range' base n := by
  induction n generalizing base with
  | zero => rfl
  | succ m ih => simp [List.replicate_succ, collectMissSlots, List.range'_succ, ih]

theorem allMissesIdentity (n : Nat) :
    missSlots (List.replicate n false) = List.range n := by
  rw [missSlots, allMissesIdentity_aux, List.range_eq_range']

def constantJobWeight (_routerWt : Nat) : Nat := 1
theorem jobWeightIndependent (a b : Nat) : constantJobWeight a = constantJobWeight b := by rfl

-- § multi-token dispatch

abbrev maxMultiTokens : Nat := 8

def multiTokenOk (nTok : Nat) : Bool := 1 ≤ nTok && nTok ≤ maxMultiTokens
theorem zeroTokensRejected : multiTokenOk 0 = false := by rfl
theorem tooManyTokensRejected (n : Nat) (h : maxMultiTokens < n) :
    multiTokenOk n = false := by simp [multiTokenOk]; omega

def earliestDuplicate (ids : List Nat) (pos : Nat) : Nat :=
  ((List.range (pos + 1)).find? (fun j => ids[j]? == ids[pos]?)).getD pos

theorem earliestIsAtMostSelf (ids : List Nat) (i : Nat) : earliestDuplicate ids i ≤ i := by
  unfold earliestDuplicate
  cases h : (List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?) with
  | none => simp
  | some j => have := List.mem_of_find?_eq_some h; simp at this; simp; omega

theorem earliestSharesId (ids : List Nat) (i : Nat) :
    ids[earliestDuplicate ids i]? = ids[i]? := by
  unfold earliestDuplicate
  cases h : (List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?) with
  | none => simp
  | some j => have := List.find?_some h; simp at this; simpa using this

theorem firstEntryIsSelf (ids : List Nat) : earliestDuplicate ids 0 = 0 := by
  have := earliestIsAtMostSelf ids 0; omega

-- § PCIe share computation

def gpuMissShare (numMisses pcieWeight : Nat) : Nat := (numMisses * pcieWeight) >>> 8

theorem gpuShareBounded (m p : Nat) (h : p ≤ 256) : gpuMissShare m p ≤ m := by
  simp [gpuMissShare, Nat.shiftRight_eq_div_pow]
  have : m * p ≤ m * 256 := Nat.mul_le_mul_left _ h; omega

theorem zeroPcieKeepsAllOnCpu (m : Nat) : gpuMissShare m 0 = 0 := by simp [gpuMissShare]

def isFetched (numMisses gpuCount rank : Nat) : Bool := decide (numMisses - gpuCount ≤ rank)

theorem fetchedExactCount (numMisses gpuCount : Nat) (h : gpuCount ≤ numMisses) :
    ((List.range numMisses).filter (isFetched numMisses gpuCount)).length = gpuCount := by
  induction numMisses generalizing gpuCount with
  | zero => simp at h; subst h; rfl
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    cases gpuCount with
    | zero =>
      have : (List.range n).filter (isFetched (n + 1) 0) = [] := by
        apply List.filter_eq_nil_iff.mpr; intro x hx; simp at hx; simp [isFetched]; omega
      simp [this, isFetched]
    | succ g =>
      have e : (List.range n).filter (isFetched (n + 1) (g + 1)) =
               (List.range n).filter (isFetched n g) := by
        apply List.filter_congr; intro x _; simp [isFetched]
      rw [e, ih g (by omega)]; simp [isFetched]

theorem entryBelongsToToken (i k nTok : Nat) (h : i < nTok * k) : i / k < nTok := by
  have hk : 0 < k := by
    by_contra h0; simp at h0; subst h0; simp at h
  exact (Nat.div_lt_iff_lt_mul hk).mpr h

-- § entry classification

inductive Owner | cpuPool | vramResident | pcieTransfer deriving DecidableEq

def isCpuWork : Owner → Bool | .cpuPool => true | _ => false
theorem gpuOwnedNotCpuWork : isCpuWork .vramResident = false ∧ isCpuWork .pcieTransfer = false :=
  ⟨rfl, rfl⟩

theorem stageTimesAddUp (t0 t1 t2 t3 t4 : Nat)
    (h : t0 ≤ t1 ∧ t1 ≤ t2 ∧ t2 ≤ t3 ∧ t3 ≤ t4) :
    (t1 - t0) + (t2 - t1) + (t3 - t2) + (t4 - t3) = t4 - t0 := by omega

-- § hit/miss decision per expert

inductive AdmitResult | alreadyResident | newlyAdmitted | refused deriving DecidableEq

def admitIsHit : AdmitResult → Bool | .refused => false | _ => true
theorem refusedIsMiss : admitIsHit .refused = false := by rfl
theorem admittedIsHit : admitIsHit .newlyAdmitted = true := by rfl

theorem hitsAtMostK (results : List AdmitResult) :
    (results.filter admitIsHit).length ≤ results.length := List.length_filter_le _ _

def mergeHitOutput (hasPending : Bool) : Bool × Bool := (hasPending, false)
theorem mergeAlwaysClears (p : Bool) : (mergeHitOutput p).2 = false := by rfl
theorem mergeSkipsWhenIdle : (mergeHitOutput false).1 = false := by rfl

def resetLaunchState (_a _b : Bool) : Bool × Bool := (false, false)
theorem resetClears (a b : Bool) : resetLaunchState a b = (false, false) := by rfl

-- § GGUF blob layout

def sliceSizes (upOffset downOffset totalBlob : Nat) : List Nat :=
  [upOffset, upOffset, totalBlob - downOffset]

def slicePositions (upOffset downOffset : Nat) : List Nat := [0, upOffset, downOffset]

theorem slicesTileBlob (u b : Nat) (h : 2 * u ≤ b) :
    (slicePositions u (2 * u))[0]! + (sliceSizes u (2 * u) b)[0]! = (slicePositions u (2 * u))[1]! ∧
    (slicePositions u (2 * u))[1]! + (sliceSizes u (2 * u) b)[1]! = (slicePositions u (2 * u))[2]! ∧
    (slicePositions u (2 * u))[2]! + (sliceSizes u (2 * u) b)[2]! = b := by
  simp [slicePositions, sliceSizes]; omega

theorem chunkExpertIndex (done perExpert kk : Nat) (hp : 0 < perExpert) :
    (done + kk * perExpert) / perExpert = done / perExpert + kk := by
  rw [Nat.add_mul_div_right _ _ hp]

def chunkBytes (perExpert : Nat) : Nat := perExpert * 16
theorem chunkIs16Experts (p : Nat) (hp : 0 < p) : chunkBytes p / p = 16 := by
  unfold chunkBytes; rw [Nat.mul_comm]; exact Nat.mul_div_cancel _ hp

-- § arena sizing and pinning

def arenaWithSlack (fileTotal maxSlotBlob : Nat) : Nat := fileTotal + maxSlotBlob

theorem slackSufficient (total maxBlob offset : Nat) (h : offset ≤ total) :
    offset + maxBlob ≤ arenaWithSlack total maxBlob := by
  unfold arenaWithSlack; omega

def isPinned (startOffset blobSize registeredBytes : Nat) : Bool :=
  decide (startOffset + blobSize ≤ registeredBytes)

theorem pinnedImpliesBounds (o b r : Nat) (h : isPinned o b r = true) : o + b ≤ r := by
  simpa [isPinned] using h

def deviceAliasAddr (layerBase expertIdx blobSz : Nat) : Nat :=
  layerBase + expertIdx * blobSz

theorem aliasesDisjoint (base e1 e2 bsz : Nat) (h : e1 < e2) :
    deviceAliasAddr base e1 bsz + bsz ≤ deviceAliasAddr base e2 bsz := by
  unfold deviceAliasAddr
  have : (e1 + 1) * bsz ≤ e2 * bsz := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; omega

end Baloon.ExpertDispatch

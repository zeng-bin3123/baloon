/-!
# MODULE: concurrent_bandwidth_probe
SOURCES: src/core/concurrent_main.cpp
Port of ref-concurrent: measures CPU-only, GPU-only and combined throughput, reports interference.
-/

namespace Baloon.BandwidthProbe

-- § arena geometry constants

abbrev inputDim : Nat := 2560
abbrev outputDim : Nat := 640
def codePlaneSize : Nat := outputDim * inputDim / 4
def expertFileStride : Nat := 1382400
abbrev defaultPlaneCount : Nat := 4096
abbrev defaultThreadCount : Nat := 6
abbrev defaultGpuBatches : Nat := 256
def l3CacheBytes : Nat := 32 * 1024 * 1024

theorem codePlaneIs409600 : codePlaneSize = 409600 := by native_decide

def cpuPlaneSize : Nat := codePlaneSize
theorem cpuPlaneSameAsCode : cpuPlaneSize = codePlaneSize := by rfl

theorem planeFitsInBlob : codePlaneSize ≤ expertFileStride := by native_decide

def totalArenaSize (numPlanes : Nat) : Nat := numPlanes * codePlaneSize

theorem defaultArenaBytes : totalArenaSize defaultPlaneCount = 1677721600 := by native_decide
theorem arenaIs50xL3 : totalArenaSize defaultPlaneCount = 50 * l3CacheBytes := by native_decide
theorem arenaUnder2GiB : totalArenaSize defaultPlaneCount < 2 * 1024 * 1024 * 1024 := by native_decide
theorem smallArenaLtDefault : 107374182 < totalArenaSize defaultPlaneCount := by native_decide

def planeStart (idx : Nat) : Nat := idx * codePlaneSize

theorem planesNonOverlapping (i j : Nat) (hij : i < j) :
    planeStart i + codePlaneSize ≤ planeStart j := by
  unfold planeStart
  have : (i + 1) * codePlaneSize ≤ j * codePlaneSize := Nat.mul_le_mul_right _ hij
  simpa [Nat.succ_mul] using this

theorem planeWithinArena (npl idx : Nat) (h : idx < npl) :
    planeStart idx + codePlaneSize ≤ totalArenaSize npl := by
  unfold planeStart totalArenaSize
  have : (idx + 1) * codePlaneSize ≤ npl * codePlaneSize := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

def expertFilePos (idx : Nat) : Nat := idx * expertFileStride

theorem fileReadWithinBlob (i : Nat) :
    expertFilePos i + codePlaneSize ≤ expertFilePos (i + 1) := by
  unfold expertFilePos; rw [Nat.succ_mul]; have := planeFitsInBlob; omega

-- § CPU read-loop accounting

def bytesTouchedPerScan (arenaSize : Nat) : Nat := (arenaSize + 63) / 64
def bytesAccountedPerScan (numPlanes : Nat) : Nat := cpuPlaneSize * numPlanes

theorem accountedScalesToPasses (npl passes : Nat) :
    passes * bytesAccountedPerScan npl = passes * totalArenaSize npl := by
  simp [bytesAccountedPerScan, totalArenaSize, cpuPlaneSize, Nat.mul_comm]

theorem touchUpperBound (sz : Nat) : bytesTouchedPerScan sz * 64 ≤ sz + 63 := by
  unfold bytesTouchedPerScan; omega

-- § GPU double-buffer schedule

def computeSlot (iteration : Nat) : Nat := iteration &&& 1
def fillSlot (iteration : Nat) : Nat := (iteration + 1) &&& 1

theorem computeSlotIsParity (i : Nat) : computeSlot i = i % 2 := Nat.and_one_is_mod i

theorem slotsAlternate (i : Nat) : computeSlot i ≠ fillSlot i := by
  simp only [computeSlot, fillSlot, Nat.and_one_is_mod]; omega

theorem fillBecomesNextCompute (i : Nat) : fillSlot i = computeSlot (i + 1) := by rfl

def singleBuffer (addr : Nat) (_slot : Nat) : Nat := addr
theorem bufferAliasing (a x y : Nat) : singleBuffer a x = singleBuffer a y := by rfl

theorem nextPlaneInRange (numExp iter : Nat) (hpos : 0 < numExp) :
    (iter + 1) % numExp < numExp := Nat.mod_lt _ hpos

def totalCopies (batches : Nat) : Nat :=
  1 + ((List.range batches).filter (fun i => decide (i + 1 < batches))).length

theorem innerCopyCount (n : Nat) :
    ((List.range n).filter (fun i => decide (i + 1 < n))).length = n - 1 := by
  cases n with
  | zero => rfl
  | succ m =>
    rw [List.range_succ, List.filter_append, List.length_append]
    have : (List.range m).filter (fun i => decide (i + 1 < m + 1)) = List.range m := by
      apply List.filter_eq_self.mpr; intro x hx; simp at hx; simp; omega
    rw [this]; simp

theorem copiesMatchBatches (b : Nat) (hb : 1 ≤ b) : totalCopies b = b := by
  unfold totalCopies; rw [innerCopyCount]; omega

-- § measurement runs

def measureWindow (gpuActive : Bool) (gpuDurationMs : Nat) : Nat :=
  if gpuActive then gpuDurationMs else 3000

theorem cpuOnlyHasPositiveWindow (g : Nat) : 0 < measureWindow false g := by
  simp [measureWindow]

def computedGpuRate (gpuActive : Bool) (numBatches seconds : Nat) : Nat × Nat :=
  if gpuActive then (numBatches, seconds) else (0, 1)

theorem noGpuMeansZeroRate (r s : Nat) : (computedGpuRate false r s).1 = 0 := by rfl

def runOrder : List (Bool × Bool) :=
  let cpuOnly := (true, false)
  let gpuOnly := (false, true)
  let both := (gpuOnly.2, cpuOnly.1)
  [cpuOnly, gpuOnly, both]
theorem allThreeModesRun : runOrder.length = 3 ∧ (true, true) ∈ runOrder := by native_decide

-- § interference fraction

def interferenceRatio (solo combined : Nat) : Int × Nat :=
  if solo > 0 then ((solo : Int) - combined, solo) else (0, 1)

theorem noInterferenceWhenEqual (rate : Nat) : (interferenceRatio rate rate).1 = 0 := by
  unfold interferenceRatio; split <;> simp

theorem fullInterferenceWhenZero (rate : Nat) (hpos : 0 < rate) :
    (interferenceRatio rate 0).1 = (interferenceRatio rate 0).2 := by
  unfold interferenceRatio; simp [hpos]

theorem zeroBaselineGuard (combined : Nat) : interferenceRatio 0 combined = (0, 1) := by
  unfold interferenceRatio; simp

theorem denominatorPositive (a b : Nat) : 0 < (interferenceRatio a b).2 := by
  unfold interferenceRatio; split <;> simp_all

-- § CLI argument handling

inductive CliFlag | fileArg | expertsArg | threadsArg | batchesArg | unrecognized
  deriving DecidableEq

def exitCodeFromFlags (flags : List CliFlag) (hasFile : Bool) : Nat :=
  if CliFlag.unrecognized ∈ flags then 2 else if hasFile then 0 else 2

theorem unknownFlagAborts (fs : List CliFlag) (f : Bool)
    (h : CliFlag.unrecognized ∈ fs) : exitCodeFromFlags fs f = 2 := by
  simp [exitCodeFromFlags, h]

theorem missingFileAborts (fs : List CliFlag) : exitCodeFromFlags fs false = 2 := by
  unfold exitCodeFromFlags; split <;> rfl

end Baloon.BandwidthProbe

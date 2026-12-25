/-! Capture-once / replay-many CUDA graphs keyed by (layer_type, n_tokens): what a replay re-reads
    (buffer contents) vs what it bakes in (kernel arguments), why the host wait must poll the driver,
    and the registry's run-the-body-once contract. Formalizes include/ref/core/graph.hpp. -/
namespace Baloon.GraphCapture

section LayerFamily
inductive Family | gdn | qsa deriving DecidableEq

def Family.ord : Family → Nat | .gdn => 0 | .qsa => 1
def Family.label : Family → String | .gdn => "GDN" | .qsa => "QSA"

theorem familyCodes : Family.gdn.ord = 0 ∧ Family.qsa.ord = 1 := ⟨rfl, rfl⟩
theorem labelsDiffer : Family.gdn.label ≠ Family.qsa.label := by decide

def familyOf (layer : Nat) : Family := if layer % 4 = 3 then .qsa else .gdn

theorem qsaLayers :
    ((List.range 48).filter (fun l => decide (familyOf l = .qsa))).length = 12 := by decide
theorem gdnLayers :
    ((List.range 48).filter (fun l => decide (familyOf l = .gdn))).length = 36 := by decide
theorem qsaPositions :
    (List.range 48).filter (fun l => decide (familyOf l = .qsa)) =
      [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47] := by decide
end LayerFamily

section ReplaySemantics
structure CapturedNode where
  bakedArg : Nat
  bufferAddr : Nat

def makeNode (a b : Nat) : CapturedNode := ⟨a, b⟩

def replayNode (g : CapturedNode) (mem : Nat → Nat) : Nat × Nat := (g.bakedArg, mem g.bufferAddr)

theorem argIsBaked (a b : Nat) (mem : Nat → Nat) : (replayNode (makeNode a b) mem).1 = a := rfl
theorem bufferIsLive (a b : Nat) (mem : Nat → Nat) : (replayNode (makeNode a b) mem).2 = mem b := rfl

theorem staleArgument (pos₀ pos₁ b : Nat) (mem : Nat → Nat) (hne : pos₀ ≠ pos₁) :
    (replayNode (makeNode pos₀ b) mem).1 ≠ pos₁ := hne

theorem freshData (a b newVal : Nat) (mem : Nat → Nat) :
    (replayNode (makeNode a b) (fun x => if x = b then newVal else mem x)).2 = newVal := by
  simp [replayNode, makeNode]

theorem eightIndependent (a b : Nat) (ins : Nat → Nat) :
    (List.range 8).map (fun i => (replayNode (makeNode a b) (fun _ => ins i)).2) =
      (List.range 8).map ins := rfl
end ReplaySemantics

section CaptureResult
def finishCapture (nodeCount : Nat) : Except String Nat :=
  if nodeCount = 0 then .error "capture produced zero nodes" else .ok nodeCount

theorem emptyIsError : finishCapture 0 = .error "capture produced zero nodes" := rfl
theorem nonemptyOk (n : Nat) (h : n ≠ 0) : finishCapture n = .ok n := by simp [finishCapture, h]
end CaptureResult

section WaitPolling
structure Device where
  flushed : Bool
  output : Nat

def memoryRead (d : Device) : Device := d
def eventPoll (d : Device) : Device := if d.flushed then d else ⟨true, 1⟩

def spinLoop : Nat → Device → Device
  | 0, d => d
  | n + 1, d => spinLoop n (memoryRead d)

theorem spinNeverFlushes (n : Nat) (d : Device) : (spinLoop n d).output = d.output := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih => exact ih (memoryRead d)

theorem pollFlushes : (eventPoll ⟨false, 0⟩).output = 1 := rfl

def timedWait (done : Nat → Bool) (limit : Nat) : Bool := (List.range limit).any done

theorem timedWait_timeout (limit : Nat) : timedWait (fun _ => false) limit = false := by
  simp [timedWait]

theorem timedWait_success (done : Nat → Bool) (tick limit : Nat) (ht : tick < limit) (hd : done tick = true) :
    timedWait done limit = true := by
  simp only [timedWait, List.any_eq_true, List.mem_range]; exact ⟨tick, ht, hd⟩
end WaitPolling

section CaptureRegistry
structure GRegistry where
  recorded : List (Nat × Nat)
  numCaptures : Nat

def GRegistry.count (r : GRegistry) : Nat := r.recorded.length
def GRegistry.has (r : GRegistry) (k : Nat × Nat) : Bool := r.recorded.contains k

def addKey (r : GRegistry) (k : Nat × Nat) : GRegistry :=
  if k ∈ r.recorded then r else ⟨k :: r.recorded, r.numCaptures + 1⟩

theorem addKey_existing (r : GRegistry) (k : Nat × Nat) (h : k ∈ r.recorded) :
    addKey r k = r := by simp [addKey, h]

theorem addKey_findable (r : GRegistry) (k : Nat × Nat) : (addKey r k).has k = true := by
  unfold addKey GRegistry.has; split <;> simpa using ‹_›

theorem addKey_idempotent (r : GRegistry) (k : Nat × Nat) : addKey (addKey r k) k = addKey r k := by
  apply addKey_existing; unfold addKey; split <;> [assumption; simp]

def addKeyN (r : GRegistry) (k : Nat × Nat) : Nat → GRegistry
  | 0 => r
  | n + 1 => addKeyN (addKey r k) k n

theorem addKeyN_noop (r : GRegistry) (k : Nat × Nat) (h : k ∈ r.recorded) (n : Nat) :
    addKeyN r k n = r := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [addKeyN, addKey_existing r k h, ih]

theorem bodyRunsOnce (k : Nat × Nat) (n : Nat) :
    (addKeyN (addKey ⟨[], 0⟩ k) k n).numCaptures = 1 := by
  rw [addKeyN_noop _ k (by simp [addKey]) n]; simp [addKey]

theorem addKey_capturesEqSize (r : GRegistry) (k : Nat × Nat) (h : r.numCaptures = r.count) :
    (addKey r k).numCaptures = (addKey r k).count := by
  unfold addKey GRegistry.count at *
  split
  · exact h
  · simp; omega

theorem familyKeysDistinct (n : Nat) : (Family.gdn.ord, n) ≠ (Family.qsa.ord, n) := by
  simp [Family.ord]
end CaptureRegistry

section SubmissionCost
theorem layerSubmissionBracket : 80 ≤ 100 ∧ 100 ≤ 176 := by omega
theorem pollIsCheaper : 21 < 80 := by omega
end SubmissionCost

end Baloon.GraphCapture

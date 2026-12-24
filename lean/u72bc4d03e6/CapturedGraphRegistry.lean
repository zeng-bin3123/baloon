/-!
# MODULE: captured_graph_registry
SOURCES: src/core/graph.cpp
Port of CapturedGraph and GraphRegistry: stream capture lifecycle, event-bounded polling,
idempotent per-key recording with capture counting.
-/

namespace Baloon.GraphCapture

-- § graph handle state

structure HandleSet where
  hasGraph : Bool
  hasExec : Bool
  hasDoneEvent : Bool
  nodeCount : Nat
deriving DecidableEq

def HandleSet.blank : HandleSet := ⟨false, false, false, 0⟩

-- § move semantics

def transferOwnership (_target source : HandleSet) : HandleSet × HandleSet :=
  (source, HandleSet.blank)

theorem transferTakesSource (d s : HandleSet) :
    (transferOwnership d s).1 = s := by rfl

theorem transferClearsSource (d s : HandleSet) :
    (transferOwnership d s).2 = HandleSet.blank := by rfl

def selfTransfer (g : HandleSet) : HandleSet := g
theorem selfTransferNoop (g : HandleSet) : selfTransfer g = g := by rfl

-- § destruction ordering

inductive TeardownPhase | execHandle | graphHandle | eventHandle deriving DecidableEq

def teardownSequence : List TeardownPhase :=
  [.execHandle, .graphHandle, .eventHandle]

theorem execTornDownFirst : teardownSequence.head? = some .execHandle := by rfl
theorem eventTornDownLast : teardownSequence.getLast? = some .eventHandle := by rfl

-- § reset and begin/end capture

def clearAll (_h : HandleSet) : HandleSet := HandleSet.blank
theorem clearAllZeroes (h : HandleSet) :
    clearAll h = ⟨false, false, false, 0⟩ := by rfl

def canBeginCapture (h : HandleSet) : Bool := !(h.hasGraph || h.hasExec)

theorem cannotBeginIfExecExists (h : HandleSet) (hx : h.hasExec = true) :
    canBeginCapture h = false := by simp [canBeginCapture, hx]

theorem blankCanBegin : canBeginCapture HandleSet.blank = true := by rfl

def finalizeCapture (numNodes : Nat) : Option HandleSet :=
  if numNodes = 0 then none
  else some ⟨true, true, true, numNodes⟩

theorem emptyCaptureFails : finalizeCapture 0 = none := by rfl

theorem nonEmptyCaptureSucceeds (n : Nat) (h : 0 < n) :
    finalizeCapture n = some ⟨true, true, true, n⟩ := by
  simp [finalizeCapture]; omega

theorem finalizedHasNodes (n : Nat) (g : HandleSet)
    (hf : finalizeCapture n = some g) : 0 < g.nodeCount ∧ g.hasExec = true := by
  unfold finalizeCapture at hf; split at hf
  · cases hf
  · cases hf; constructor <;> simp; omega

def canLaunch (h : HandleSet) : Bool := h.hasExec
theorem blankCannotLaunch : canLaunch HandleSet.blank = false := by rfl

-- § deadline-bounded event polling

inductive PollResult | done | pending | failed deriving DecidableEq

def pollUntilDeadline (deadline : Nat) : List (PollResult × Nat) → Bool
  | [] => false
  | (outcome, clock) :: rest =>
    match outcome with
    | .done => true
    | .failed => false
    | .pending => if clock ≥ deadline then false else pollUntilDeadline deadline rest

theorem pollSuccessReportsTrue (d t : Nat) (rest : List (PollResult × Nat)) :
    pollUntilDeadline d ((.done, t) :: rest) = true := by rfl

theorem pollErrorReportsFalse (d t : Nat) (rest : List (PollResult × Nat)) :
    pollUntilDeadline d ((.failed, t) :: rest) = false := by rfl

theorem deadlineEnforced (d t : Nat) (rest : List (PollResult × Nat)) (hge : d ≤ t) :
    pollUntilDeadline d ((.pending, t) :: rest) = false := by
  simp [pollUntilDeadline]; omega

theorem trueImpliesEventCompleted (d : Nat) (polls : List (PollResult × Nat))
    (h : pollUntilDeadline d polls = true) :
    ∃ t, (PollResult.done, t) ∈ polls := by
  induction polls with
  | nil => simp [pollUntilDeadline] at h
  | cons entry rest ih =>
    obtain ⟨outcome, clock⟩ := entry
    cases outcome with
    | done => exact ⟨clock, by simp⟩
    | failed => simp [pollUntilDeadline] at h
    | pending =>
      simp [pollUntilDeadline] at h; obtain ⟨-, h2⟩ := h
      obtain ⟨t', ht⟩ := ih h2
      exact ⟨t', by simp [ht]⟩

-- § graph registry

structure Registry where
  registeredKeys : List (Nat × Nat)
  totalCaptures : Nat

inductive CaptureOutcome | succeeded (nodes : Nat) | cudaFailed

def registerGraph (reg : Registry) (key : Nat × Nat) (outcome : CaptureOutcome) :
    Bool × Registry :=
  if key ∈ reg.registeredKeys then (true, reg)
  else match outcome with
    | .cudaFailed => (false, reg)
    | .succeeded n =>
      if n = 0 then (false, reg)
      else (true, ⟨key :: reg.registeredKeys, reg.totalCaptures + 1⟩)

theorem existingKeySkipsCapture (reg : Registry) (k : Nat × Nat) (out : CaptureOutcome)
    (h : k ∈ reg.registeredKeys) : registerGraph reg k out = (true, reg) := by
  simp [registerGraph, h]

theorem cudaErrorAbandons (reg : Registry) (k : Nat × Nat)
    (h : k ∉ reg.registeredKeys) : registerGraph reg k .cudaFailed = (false, reg) := by
  simp [registerGraph, h]

theorem newCaptureRegisters (reg : Registry) (k : Nat × Nat) (n : Nat)
    (hk : k ∉ reg.registeredKeys) (hn : 0 < n) :
    registerGraph reg k (.succeeded n) =
      (true, ⟨k :: reg.registeredKeys, reg.totalCaptures + 1⟩) := by
  simp [registerGraph, hk]; omega

theorem captureCountMonotone (reg : Registry) (k : Nat × Nat) (out : CaptureOutcome) :
    reg.totalCaptures ≤ (registerGraph reg k out).2.totalCaptures ∧
    (registerGraph reg k out).2.totalCaptures ≤ reg.totalCaptures + 1 := by
  unfold registerGraph; split
  · simp
  · cases out with
    | cudaFailed => simp
    | succeeded n => simp; split <;> simp

theorem registeredKeyFindable (reg : Registry) (k : Nat × Nat) (out : CaptureOutcome)
    (h : (registerGraph reg k out).1 = true) :
    k ∈ (registerGraph reg k out).2.registeredKeys := by
  unfold registerGraph at h ⊢; split
  · assumption
  · rename_i hk; cases out with
    | cudaFailed => simp [hk] at h
    | succeeded n => simp [hk] at h ⊢; split <;> simp_all

-- § registry launch

inductive LaunchOutcome | keyMissing | timedOut | success deriving DecidableEq

def attemptLaunch (reg : Registry) (key : Nat × Nat) (eventDone : Bool) : LaunchOutcome :=
  if key ∈ reg.registeredKeys then
    if eventDone then .success else .timedOut
  else .keyMissing

theorem unregisteredKeyFails (reg : Registry) (k : Nat × Nat) (c : Bool)
    (h : k ∉ reg.registeredKeys) : attemptLaunch reg k c = .keyMissing := by
  simp [attemptLaunch, h]

theorem registeredButStalledTimesOut (reg : Registry) (k : Nat × Nat)
    (h : k ∈ reg.registeredKeys) : attemptLaunch reg k false = .timedOut := by
  simp [attemptLaunch, h]

end Baloon.GraphCapture

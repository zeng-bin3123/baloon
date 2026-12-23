/-!
# MODULE: captured_graph_registry
SOURCES: src/core/graph.cpp
`CapturedGraph` records one stream capture into an instantiated graph with a reusable completion event, and
`GraphRegistry` keeps one captured graph per (layer type, token count), recording each key once and launching
it with a bounded wait.

## Source semantics
- Move-assignment transfers graph, exec, event and node count, and leaves the source empty.
- `reset` destroys exec, then graph, then event, and zeroes the node count.
- `begin` refuses an already-recorded graph; `end` refuses a capture with zero nodes (and resets).
- `launch` refuses an unrecorded graph; on success it replays and re-records the completion event.
- `wait_ms` polls the event with a real-clock deadline: true on completion, false on a real error or on the
  deadline; "not ready" keeps polling.
- `record` is idempotent per key: an existing key returns true and captures nothing; a body that left a CUDA
  error abandons the capture; success stores the graph and increments `captures`.
- `GraphRegistry::launch` fails with a message when the key was never recorded, and when the wait times out.

## Form template identifiers
CapturedGraph -> Graph; graph_/exec_/done_/nodes_ -> handles; reset -> clear; wait_ms -> boundedWait;
GraphRegistry::graphs_ -> table; captures_ -> captureCount; Key{type, n_tokens} -> key
-/

namespace Strata.GraphRegistry

-- § captured graph

structure Graph where
  graph : Bool
  exec : Bool
  done : Bool
  nodes : Nat
deriving DecidableEq

def Graph.empty : Graph := ⟨false, false, false, 0⟩

/-- Move assignment: the target takes the source's handles; the source becomes empty. -/
def moveAssign (_dst src : Graph) : Graph × Graph := (src, Graph.empty)

/-- After a move the target holds what the source held. -/
theorem move_takes (d s : Graph) : (moveAssign d s).1 = s := rfl

/-- After a move the source owns nothing, so destroying it destroys nothing twice. -/
theorem move_empties (d s : Graph) : (moveAssign d s).2 = Graph.empty := rfl

/-- Self-move is a no-op (`this != &o` guard). -/
def moveAssignSelf (g : Graph) : Graph := g
theorem move_self (g : Graph) : moveAssignSelf g = g := rfl

inductive Destroy | exec | graph | event deriving DecidableEq

/-- `reset` destroys in this order: the exec (which blocks on its launch) first, the event last. -/
def resetOrder : List Destroy := [.exec, .graph, .event]

theorem reset_exec_first : resetOrder.head? = some .exec := rfl
theorem reset_event_last : resetOrder.getLast? = some .event := rfl

/-- After `reset` nothing is held and the node count is zero. -/
def reset (_g : Graph) : Graph := Graph.empty
theorem reset_clears (g : Graph) : reset g = ⟨false, false, false, 0⟩ := rfl

/-- `begin` is refused when a graph or exec is already recorded. -/
def beginOk (g : Graph) : Bool := !(g.graph || g.exec)

theorem begin_refuses_recorded (g : Graph) (h : g.exec = true) : beginOk g = false := by
  simp [beginOk, h]

theorem begin_ok_empty : beginOk Graph.empty = true := rfl

/-- `end`: zero recorded nodes is a wiring mistake - refused and reset; otherwise instantiated with an event. -/
def endCapture (nodes : Nat) : Option Graph :=
  if nodes = 0 then none else some ⟨true, true, true, nodes⟩

theorem end_zero_nodes : endCapture 0 = none := rfl

theorem end_records (n : Nat) (h : 0 < n) : endCapture n = some ⟨true, true, true, n⟩ := by
  simp [endCapture]; omega

/-- A successfully ended capture replays at least one node. -/
theorem end_nonempty (n : Nat) (g : Graph) (h : endCapture n = some g) : 0 < g.nodes ∧ g.exec = true := by
  unfold endCapture at h; split at h
  · cases h
  · cases h; constructor <;> simp; omega

/-- `launch` needs an exec. -/
def launchOk (g : Graph) : Bool := g.exec
theorem launch_unrecorded : launchOk Graph.empty = false := rfl

-- § bounded wait

inductive Q | success | notReady | error deriving DecidableEq

/-- `wait_ms`: walk the event queries, each tagged with the clock at that poll; stop on success (true),
on a real error (false), or once the clock passes the deadline (false). -/
def boundedWait (deadline : Nat) : List (Q × Nat) → Bool
  | [] => false
  | (q, t) :: rest =>
    match q with
    | .success => true
    | .error => false
    | .notReady => if t ≥ deadline then false else boundedWait deadline rest

/-- A completed event is reported as completed. -/
theorem wait_success (d t : Nat) (r : List (Q × Nat)) : boundedWait d ((.success, t) :: r) = true := rfl

/-- A real error is not mistaken for "not finished": the wait fails at once. -/
theorem wait_error (d t : Nat) (r : List (Q × Nat)) : boundedWait d ((.error, t) :: r) = false := rfl

/-- The deadline is enforced: a not-ready poll at or past it fails, whatever would have come later. -/
theorem wait_deadline (d t : Nat) (r : List (Q × Nat)) (h : d ≤ t) :
    boundedWait d ((.notReady, t) :: r) = false := by
  simp [boundedWait]; omega

/-- A true result means some poll before the deadline saw success. -/
theorem wait_true_witness (d : Nat) (qs : List (Q × Nat)) (h : boundedWait d qs = true) :
    ∃ t, (Q.success, t) ∈ qs := by
  induction qs with
  | nil => simp [boundedWait] at h
  | cons p ps ih =>
    obtain ⟨q, t⟩ := p
    cases q with
    | success => exact ⟨t, by simp⟩
    | error => simp [boundedWait] at h
    | notReady =>
      simp [boundedWait] at h
      obtain ⟨-, h2⟩ := h
      obtain ⟨t', ht⟩ := ih h2
      exact ⟨t', by simp [ht]⟩

-- § registry

/-- A registry: the recorded keys (layer type, token count) and the capture count. -/
structure Reg where
  keys : List (Nat × Nat)
  captures : Nat

inductive Body | ok (nodes : Nat) | cudaError

/-- `record`: idempotent per key; a body that left an error, or recorded nothing, stores nothing. -/
def record (r : Reg) (k : Nat × Nat) (b : Body) : Bool × Reg :=
  if k ∈ r.keys then (true, r)
  else match b with
    | .cudaError => (false, r)
    | .ok n => if n = 0 then (false, r) else (true, ⟨k :: r.keys, r.captures + 1⟩)

/-- Recording an existing key returns true and captures nothing: the point of a registry. -/
theorem record_idempotent (r : Reg) (k : Nat × Nat) (b : Body) (h : k ∈ r.keys) : record r k b = (true, r) := by
  simp [record, h]

/-- A body that left a CUDA error abandons the capture and the registry is unchanged. -/
theorem record_body_error (r : Reg) (k : Nat × Nat) (h : k ∉ r.keys) : record r k .cudaError = (false, r) := by
  simp [record, h]

/-- A successful new capture stores the key and counts exactly one capture. -/
theorem record_new (r : Reg) (k : Nat × Nat) (n : Nat) (h : k ∉ r.keys) (hn : 0 < n) :
    record r k (.ok n) = (true, ⟨k :: r.keys, r.captures + 1⟩) := by
  simp [record, h]; omega

/-- After any `record`, the capture count never decreases and grows by at most one. -/
theorem record_captures (r : Reg) (k : Nat × Nat) (b : Body) :
    r.captures ≤ (record r k b).2.captures ∧ (record r k b).2.captures ≤ r.captures + 1 := by
  unfold record; split
  · simp
  · cases b with
    | cudaError => simp
    | ok n => simp; split <;> simp

/-- After a successful `record`, the key can be found. -/
theorem record_then_find (r : Reg) (k : Nat × Nat) (b : Body) (h : (record r k b).1 = true) :
    k ∈ (record r k b).2.keys := by
  unfold record at h ⊢; split
  · assumption
  · rename_i hk; cases b with
    | cudaError => simp [hk] at h
    | ok n => simp [hk] at h ⊢; split <;> simp_all

/-- `GraphRegistry::launch` result: missing key, timeout, or success. -/
inductive LaunchR | missing | timedOut | ok deriving DecidableEq

def regLaunch (r : Reg) (k : Nat × Nat) (completed : Bool) : LaunchR :=
  if k ∈ r.keys then (if completed then .ok else .timedOut) else .missing

theorem launch_missing (r : Reg) (k : Nat × Nat) (c : Bool) (h : k ∉ r.keys) : regLaunch r k c = .missing := by
  simp [regLaunch, h]

theorem launch_timeout (r : Reg) (k : Nat × Nat) (h : k ∈ r.keys) : regLaunch r k false = .timedOut := by
  simp [regLaunch, h]

end Strata.GraphRegistry

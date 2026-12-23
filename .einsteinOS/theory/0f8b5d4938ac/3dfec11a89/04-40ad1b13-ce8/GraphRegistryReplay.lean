/-!
# MODULE: graph_registry_replay
SOURCES: include/strata/core/graph.hpp
Capture-once / replay-many CUDA graphs keyed by `(layer_type, n_tokens)`: what a replay re-reads (buffer
contents) versus what it bakes in (kernel arguments), why the host wait must poll the driver, and the
registry's run-the-body-once contract.

## Source semantics
* `LayerType` has two values, GDN (0) and QSA (1); 36 layers are GDN and 12 are QSA, at indices 3, 7, …, 47.
* A replay re-reads its input buffers but not its kernel arguments, so anything that changes per step must be
  data in a fixed device buffer.
* A capture that produced zero nodes is an error, not an empty graph.
* A host spin that only reads memory never runs the kernel; the wait polls an event (a query, not a sync) and a
  timeout is reported as a hang.
* `record` captures the body on the first call for a key and is a no-op afterwards, so the body runs exactly once;
  with a working cache `captures() == size()`.
* A driver call costs 10–22 µs, so a layer of 8 submissions is ~0.1 ms of round trip.

## Form template identifiers
LayerType → LayerType, to_string → LayerType.name, CapturedGraph → Captured, begin/end → endCapture,
launch → replay, wait_ms → waitMs, GraphRegistry → Registry, record → record, size → Registry.size,
captures → Registry.captures, find → Registry.find
-/

namespace Strata.GraphRegistryReplay

-- § layer types

/-- The two attention families. -/
inductive LayerType
  | GDN
  | QSA
  deriving DecidableEq

/-- The enum's integer values. -/
def LayerType.code : LayerType → Nat
  | .GDN => 0
  | .QSA => 1

/-- `to_string`. -/
def LayerType.name : LayerType → String
  | .GDN => "GDN"
  | .QSA => "QSA"

/-- GDN is 0 and QSA is 1. -/
theorem codes : LayerType.GDN.code = 0 ∧ LayerType.QSA.code = 1 := ⟨rfl, rfl⟩

/-- The two names differ. -/
theorem names_distinct : LayerType.GDN.name ≠ LayerType.QSA.name := by decide

/-- A layer's family: every fourth layer is QSA. -/
def layerTypeOf (l : Nat) : LayerType := if l % 4 = 3 then .QSA else .GDN

/-- 12 of the 48 layers are QSA. -/
theorem qsa_count : ((List.range 48).filter (fun l => decide (layerTypeOf l = .QSA))).length = 12 := by
  decide

/-- 36 of the 48 layers are GDN. -/
theorem gdn_count : ((List.range 48).filter (fun l => decide (layerTypeOf l = .GDN))).length = 36 := by
  decide

/-- The QSA layers are exactly 3, 7, …, 47. -/
theorem qsa_indices :
    (List.range 48).filter (fun l => decide (layerTypeOf l = .QSA)) =
      [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47] := by decide

-- § what a replay re-reads

/-- A captured node: the kernel argument value copied at capture, and the address of the buffer it reads. -/
structure Captured where
  arg : Nat
  bufAddr : Nat

/-- Capture copies the argument and records the buffer's address. -/
def capture (arg bufAddr : Nat) : Captured := ⟨arg, bufAddr⟩

/-- Replay: the baked argument, and the buffer's CURRENT contents. -/
def replay (g : Captured) (mem : Nat → Nat) : Nat × Nat := (g.arg, mem g.bufAddr)

/-- A kernel argument is baked in: replay sees the capture-time value whatever the caller now holds. -/
theorem argument_is_baked (a b : Nat) (mem : Nat → Nat) : (replay (capture a b) mem).1 = a := rfl

/-- A buffer is live: replay reads whatever the buffer holds now. -/
theorem buffer_is_live (a b : Nat) (mem : Nat → Nat) : (replay (capture a b) mem).2 = mem b := rfl

/-- Passing a per-step position as an argument replays the stale position. -/
theorem position_as_argument_is_stale (pos0 pos1 b : Nat) (mem : Nat → Nat) (h : pos0 ≠ pos1) :
    (replay (capture pos0 b) mem).1 ≠ pos1 := h

/-- Storing the position as data in a fixed buffer replays the new position. -/
theorem position_as_data_is_fresh (a b pos1 : Nat) (mem : Nat → Nat) :
    (replay (capture a b) (fun x => if x = b then pos1 else mem x)).2 = pos1 := by
  simp [replay, capture]

/-- Eight replays with eight different inputs each track their own input. -/
theorem eight_replays_track (a b : Nat) (inputs : Nat → Nat) :
    (List.range 8).map (fun i => (replay (capture a b) (fun _ => inputs i)).2) =
      (List.range 8).map inputs := rfl

-- § capture result

/-- `end`: zero nodes is a wiring mistake. -/
def endCapture (nodes : Nat) : Except String Nat :=
  if nodes = 0 then .error "capture produced zero nodes" else .ok nodes

/-- An empty capture is reported as an error. -/
theorem zero_nodes_error : endCapture 0 = .error "capture produced zero nodes" := rfl

/-- A non-empty capture succeeds with its node count. -/
theorem nonzero_nodes_ok (n : Nat) (h : n ≠ 0) : endCapture n = .ok n := by
  simp [endCapture, h]

-- § the wait must poll the driver

/-- The device as the host sees it: whether queued work has been submitted, and the datum it writes. -/
structure Dev where
  submitted : Bool
  datum : Nat

/-- A memory read gives the batching driver no reason to flush. -/
def memSpin (d : Dev) : Dev := d

/-- An event query enters the driver, which flushes the batch and runs the kernel. -/
def eventQuery (d : Dev) : Dev := if d.submitted then d else ⟨true, 1⟩

/-- `n` memory-only spins. -/
def spinN : Nat → Dev → Dev
  | 0, d => d
  | n + 1, d => spinN n (memSpin d)

/-- However many memory spins (5,907,703 measured), the datum never flips. -/
theorem spin_never_runs (n : Nat) (d : Dev) : (spinN n d).datum = d.datum := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih => exact ih (memSpin d)

/-- One query submits the work and the datum flips. -/
theorem query_runs : (eventQuery ⟨false, 0⟩).datum = 1 := rfl

/-- `wait_ms`: true if the event completes within the timeout. -/
def waitMs (done : Nat → Bool) (timeout : Nat) : Bool := (List.range timeout).any done

/-- If the event never completes, `wait_ms` returns false — a hang, not "probably fine". -/
theorem wait_times_out (timeout : Nat) : waitMs (fun _ => false) timeout = false := by
  simp [waitMs]

/-- If it completes at a polled tick before the timeout, `wait_ms` returns true. -/
theorem wait_succeeds (done : Nat → Bool) (t timeout : Nat) (ht : t < timeout) (hd : done t = true) :
    waitMs done timeout = true := by
  simp only [waitMs, List.any_eq_true, List.mem_range]
  exact ⟨t, ht, hd⟩

-- § the registry

/-- The registry: recorded keys `(type, n_tokens)` and how many bodies were captured. -/
structure Registry where
  keys : List (Nat × Nat)
  captures : Nat

/-- `size()`. -/
def Registry.size (r : Registry) : Nat := r.keys.length

/-- `find`: whether a key is recorded. -/
def Registry.find (r : Registry) (k : Nat × Nat) : Bool := r.keys.contains k

/-- `record`: capture (run the body) only for a new key. -/
def record (r : Registry) (k : Nat × Nat) : Registry :=
  if k ∈ r.keys then r else ⟨k :: r.keys, r.captures + 1⟩

/-- Recording an existing key is a no-op, not an error. -/
theorem record_existing (r : Registry) (k : Nat × Nat) (h : k ∈ r.keys) : record r k = r := by
  simp [record, h]

/-- After recording, the key is found. -/
theorem record_then_find (r : Registry) (k : Nat × Nat) : (record r k).find k = true := by
  unfold record Registry.find
  split
  · simpa using ‹k ∈ r.keys›
  · simp

/-- Recording twice is recording once. -/
theorem record_idempotent (r : Registry) (k : Nat × Nat) : record (record r k) k = record r k := by
  apply record_existing
  unfold record
  split
  · assumption
  · simp

/-- `n` more calls for the same key. -/
def recordN (r : Registry) (k : Nat × Nat) : Nat → Registry
  | 0 => r
  | n + 1 => recordN (record r k) k n

/-- Once a key is recorded, any number of further calls change nothing. -/
theorem recordN_existing (r : Registry) (k : Nat × Nat) (h : k ∈ r.keys) (n : Nat) :
    recordN r k n = r := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [recordN, record_existing r k h, ih]

/-- Across many calls the body runs exactly once (the regression test's assertion). -/
theorem body_runs_once (k : Nat × Nat) (n : Nat) :
    (recordN (record ⟨[], 0⟩ k) k n).captures = 1 := by
  rw [recordN_existing _ k (by simp [record]) n]
  simp [record]

/-- With a working cache `captures() == size()`, and recording preserves it. -/
theorem record_preserves_captures_eq_size (r : Registry) (k : Nat × Nat) (h : r.captures = r.size) :
    (record r k).captures = (record r k).size := by
  unfold record Registry.size at *
  split
  · exact h
  · simp; omega

/-- The two families at the same token count are different keys. -/
theorem keys_distinct (n : Nat) : (LayerType.GDN.code, n) ≠ (LayerType.QSA.code, n) := by
  simp [LayerType.code]

-- § what replay saves

/-- 8 submissions at 10–22 µs each are 80–176 µs, i.e. ~0.1 ms per layer. -/
theorem submission_cost : 8 * 10 ≤ 100 ∧ 100 ≤ 8 * 22 := by decide

/-- The event poll costs 0.021 ms, a fifth of one layer's submission round trip. -/
theorem poll_cheaper : 21 < 100 := by decide

end Strata.GraphRegistryReplay

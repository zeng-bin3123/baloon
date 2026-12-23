/-!
# MODULE: session_token_loop
SOURCES: include/strata/core/session.hpp
One token through all 48 layers: the per-layer captured graphs and the host loop that runs the CPU expert pool
between `pre[l]` and `post[l]`, the doorbell/flag handoff of the whole-token graph, the stage timing by prefix
differencing, the C1 residual dump, and the sequence state (PLE token window) the driver advances.

## Source semantics
* Layers run 0..47 in order; per layer the loop is `pre[l]` → ring observed → pool → copy `parts` → hits →
  `post[l]`, and `post[l]` precedes `pre[l+1]`.
* The per-layer loop launches two graphs per layer (96 per token); the token graph is one launch;
  `session_replay` launches only the 48 `pre` graphs, `session_replay_full` all 96.
* Replaying the block graph measured 1.585 ms against 2.393 ms direct (≈1.51×); `--no-pool` measured
  38.73 ms against a 26.32 ms floor, ~12.4 ms or ~0.258 ms per layer in the loop.
* Prefix `k` runs stages `0..k-1`; consecutive differences are the stage times and they telescope to the full
  prefix; the residual is restored between prefixes because stage 2 mutates it.
* The dump holds `(n_layers + 1) * hc * n_embd` floats: slot 0 is the entry residual, slot `l+1` the residual
  after layer `l`; 40 KB per layer.
* In the token graph the device waits until the host writes the ring value into the flag, and the host writes it
  only after the pool's output is in place, so `post[l]` combines this layer's experts.
* The PLE window `ple_prev` is the last two tokens, oldest first, `-1` where none; the driver advances it per token.
* Without a `SessionLoopScratch` the loop allocates per token; with one, once.
* `TokenHits::on` requires every handle.

## Form template identifiers
session_loop → loop schedule `evPos`, session_replay / session_replay_full → launchesReplay / launchesFull,
TokenGraph → handoff, session_replay_stage_prefixes → stageTime / telescope, dump_layers → dumpFloats,
SessionState::ple_prev → advancePrev, SessionLoopScratch → allocations, TokenHits::on → tokenHitsOn,
rings_mid_graph → ringsBound
-/

namespace Strata.SessionTokenLoop

-- § the per-layer schedule

/-- The events of one layer of the host loop. -/
inductive Ev
  | pre (l : Nat)
  | ring (l : Nat)
  | pool (l : Nat)
  | copyParts (l : Nat)
  | hits (l : Nat)
  | post (l : Nat)

/-- The loop's order: six events per layer, layer after layer. -/
def evPos : Ev → Nat
  | .pre l => 6 * l
  | .ring l => 6 * l + 1
  | .pool l => 6 * l + 2
  | .copyParts l => 6 * l + 3
  | .hits l => 6 * l + 4
  | .post l => 6 * l + 5

/-- The pool runs after the ring (on the ids `moe_route` just published). -/
theorem pool_after_ring (l : Nat) : evPos (.ring l) < evPos (.pool l) := by simp [evPos]

/-- The misses are copied into `parts` before the hits overwrite the zeroed rows. -/
theorem copy_before_hits (l : Nat) : evPos (.copyParts l) < evPos (.hits l) := by simp [evPos]

/-- `post[l]` runs after the pool and the hits, so it combines layer `l`'s experts. -/
theorem post_after_pool (l : Nat) : evPos (.pool l) < evPos (.post l) ∧ evPos (.hits l) < evPos (.post l) := by
  simp [evPos]

/-- `post[l]` precedes `pre[l+1]`, which would overwrite the block buffers. -/
theorem post_before_next_pre (l : Nat) : evPos (.post l) < evPos (.pre (l + 1)) := by simp [evPos]; omega

/-- Layers are processed in order: every event of layer `l` precedes every event of layer `l+1`. -/
theorem layers_in_order (l : Nat) (e : Nat → Ev) (he : ∀ m, evPos (e m) / 6 = m) :
    evPos (e l) < evPos (e (l + 1)) := by
  have h1 := he l; have h2 := he (l + 1); omega

-- § launch counts

/-- The per-layer loop: `pre` and `post` per layer. -/
def launchesLoop (nLayers : Nat) : Nat := 2 * nLayers

/-- `session_replay`: only the `pre` graphs. -/
def launchesReplay (nLayers : Nat) : Nat := nLayers

/-- `session_replay_full`: both halves — the true G&PU floor. -/
def launchesFull (nLayers : Nat) : Nat := 2 * nLayers

/-- 96 launches per token in the per-layer loop. -/
theorem loop_launches : launchesLoop 48 = 96 := rfl

/-- `session_replay` omits the 48 `post` graphs. -/
theorem replay_omits_posts : launchesFull 48 - launchesReplay 48 = 48 := rfl

/-- At 0.3–0.4 ms per WDDM launch, 96 launches cost 28.8–38.4 ms per token; the token graph pays once. -/
theorem wddm_cost : 96 * 3 = 288 ∧ 96 * 4 = 384 ∧ 1 * 4 < 96 * 3 := by decide

/-- Replay 1.585 ms vs direct 2.393 ms: a factor between 1.50 and 1.51 (the quoted "1.51×" is rounded). -/
theorem replay_speedup : 150 * 1585 ≤ 2393 * 100 ∧ 2393 * 100 < 151 * 1585 := by decide

/-- `--no-pool`: 38.73 − 26.32 = 12.41 ms/token in the loop. -/
theorem loop_overhead : 3873 - 2632 = 1241 := by decide

/-- …which is 0.258 ms per layer. -/
theorem loop_overhead_per_layer : 12410 / 48 = 258 := by decide

/-- ~19 launches of 0.028 ms in `gdn_layer` is 0.532 ms of launch cost for a layer. -/
theorem gdn_launch_cost : 19 * 28 = 532 := by decide

-- § stage timing by prefix differencing

/-- Stage `i`'s time: prefix `i+1` minus prefix `i`. -/
def stageTime (P : Nat → Int) (i : Nat) : Int := P (i + 1) - P i

/-- The sum of the first `n` stage times. -/
def stageSum (P : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => stageSum P n + stageTime P n

/-- The stage times telescope: their sum is the full prefix minus the empty one. -/
theorem telescope (P : Nat → Int) (n : Nat) : stageSum P n = P n - P 0 := by
  induction n with
  | zero => simp [stageSum]
  | succ n ih => simp only [stageSum, stageTime, ih]; omega

/-- With five stages the parts add up to prefix 5 (with `P 0 = 0`). -/
theorem five_stages (P : Nat → Int) (h0 : P 0 = 0) : stageSum P 5 = P 5 := by
  rw [telescope, h0]; omega

/-- Stage 2 (`gr_write`) advances the residual in place. -/
def runPrefix (advance : Int → Int) (k : Nat) (R : Int) : Int := if 3 ≤ k then advance R else R

/-- Without the restore, the next prefix starts from the residual the previous one advanced. -/
theorem no_restore_reads_advanced (advance : Int → Int) (R : Int) :
    runPrefix advance 4 (runPrefix advance 3 R) = advance (advance R) := rfl

/-- With the restore, prefix 4 starts from the saved residual and advances it once, like prefix 3. -/
theorem restore_same_input (advance : Int → Int) (R : Int) :
    runPrefix advance 4 R = advance R ∧ runPrefix advance 3 R = advance R := ⟨rfl, rfl⟩

-- § the C1 dump

/-- `(n_layers + 1) * hc * n_embd` floats. -/
def dumpFloats (nLayers hc nEmbd : Nat) : Nat := (nLayers + 1) * hc * nEmbd

/-- For this model: 501,760 floats. -/
theorem dump_total : dumpFloats 48 4 2560 = 501760 := by decide

/-- One slot is 40,960 B — the quoted 40 KB per layer. -/
theorem dump_per_layer_bytes : 4 * 2560 * 4 = 40960 := by decide

/-- Slot `l + 1` (after layer `l`) starts right after slot `l`. -/
theorem dump_slot_offset (l : Nat) : (l + 1) * (4 * 2560) = l * (4 * 2560) + 4 * 2560 := by
  rw [Nat.add_mul, Nat.one_mul]

-- § the token graph's handoff

/-- The handoff state: the ring the device published, the flag the host served, and `parts`' contents. -/
structure Handoff where
  ring : Nat
  flag : Nat
  parts : Option Nat

/-- The host serves ring `r`: it writes the pool output, then raises the flag. -/
def hostServe (h : Handoff) (out : Nat) : Handoff := { h with parts := some out, flag := h.ring }

/-- The device's `doorbell_wait` lets `post[l]` proceed only when the flag equals the ring. -/
def deviceMayProceed (h : Handoff) : Bool := h.flag == h.ring

/-- Before the host serves a new ring, the device waits. -/
theorem device_waits (h : Handoff) (hne : h.flag ≠ h.ring) : deviceMayProceed h = false := by
  simp [deviceMayProceed, hne]

/-- Once served, the device proceeds and `parts` holds the pool's output for this ring. -/
theorem served_then_proceed (h : Handoff) (out : Nat) :
    deviceMayProceed (hostServe h out) = true ∧ (hostServe h out).parts = some out := by
  simp [deviceMayProceed, hostServe]

-- § sequence state

/-- The PLE predecessors, oldest first, advanced by the driver once per token. -/
def advancePrev (prev : Int × Int) (tok : Int) : Int × Int := (prev.2, tok)

/-- At the start of a sequence there are no predecessors. -/
def prevInit : Int × Int := (-1, -1)

/-- After one token the window is `(-1, t1)`. -/
theorem prev_after_one (t1 : Int) : advancePrev prevInit t1 = (-1, t1) := rfl

/-- After two tokens it is `(t1, t2)`: oldest first. -/
theorem prev_after_two (t1 t2 : Int) : advancePrev (advancePrev prevInit t1) t2 = (t1, t2) := rfl

/-- Allocations over `n` tokens: per token without scratch, once with it. -/
def allocations (haveScratch : Bool) (tokens : Nat) : Nat := if haveScratch then 1 else tokens

/-- With scratch the token path allocates once, however many tokens run (P2.T10). -/
theorem scratch_allocates_once (n : Nat) : allocations true n = 1 := rfl

/-- Without it, every token allocates (and `cudaFreeHost` syncs the device every token). -/
theorem no_scratch_per_token (n : Nat) : allocations false n = n := rfl

/-- `TokenHits::on`: every handle present. -/
def tokenHitsOn (res base slot dst count xq xs scratch out : Bool) : Bool :=
  res && base && slot && dst && count && xq && xs && scratch && out

/-- Without the fp32 activation scales the VRAM tier is off in the token graph. -/
theorem token_hits_need_scales (a b c d e f g h : Bool) : tokenHitsOn a b c d e f false g h = false := by
  simp [tokenHitsOn]

/-- `rings_mid_graph` counts at most one ring per layer per loop call. -/
def ringsBound (calls nLayers : Nat) : Nat := calls * nLayers

/-- A ratio of mid-graph rings over `calls_total * n_layers` therefore never exceeds 1. -/
theorem rings_ratio_le_one (rings calls nLayers : Nat) (h : rings ≤ ringsBound calls nLayers) :
    rings ≤ calls * nLayers := h

end Strata.SessionTokenLoop

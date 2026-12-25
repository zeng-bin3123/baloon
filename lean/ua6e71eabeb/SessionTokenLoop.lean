/-!
# MODULE: session_token_loop (unit ua6e71eabeb)
SOURCES: src/core/session.cpp, include/baloon/core_session_state.hpp, include/baloon/core_hit_hook.hpp
A model of what the ported host code does for one token: the event trace `session_loop` produces (one
`pre[0]`, then per layer ring → pool → parts copy → hits → `post[l]` → `pre[l+1]`), the launch counters the
port keeps (`gr.launches`, `tg.launches`), `stage_diffs`, the residual restore between prefixes, the dump
stride, the `session_run_token` flag protocol, `session_advance_ple`, the scratch allocation counter,
`TokenHits::on`, `session_rings_ratio` and `session_token_rate`.
-/
set_option linter.unusedVariables false

namespace Baloon.Ua6e.SessionTokenLoop

/-- What the host loop does, in the order `session_loop` issues it. -/
inductive Step
  | pre (l : Nat) | ring (l : Nat) | pool (l : Nat) | copy (l : Nat) | hits (l : Nat) | post (l : Nat)
  deriving DecidableEq, Repr

/-- `graph_launch` calls: the `pre` and `post` steps. -/
def Step.launch : Step → Bool
  | .pre _ => true
  | .post _ => true
  | _ => false

def launches (t : List Step) : Nat := (t.filter Step.launch).length

/-- One iteration of the C++ `for (l …)` body; the last layer launches no `pre[l+1]`. -/
def layerSteps (l : Nat) (last : Bool) : List Step :=
  [.ring l, .pool l, .copy l, .hits l, .post l] ++ (if last then [] else [.pre (l + 1)])

/-- Layers `l, l+1, …` with `m` of them left. -/
def body : Nat → Nat → List Step
  | _, 0 => []
  | l, m + 1 => layerSteps l (m == 0) ++ body (l + 1) m

/-- `session_loop`'s trace: `pre[0]` before the loop, then the layer bodies. -/
def loopTrace (n : Nat) : List Step := .pre 0 :: body 0 n

-- § order inside a layer: ring → pool → copy → hits → post

theorem layer_order (l : Nat) (b : Bool) :
    (layerSteps l b).take 5 = [.ring l, .pool l, .copy l, .hits l, .post l] := by
  cases b <;> rfl

/-- `post[l]` is issued immediately before `pre[l+1]`. -/
theorem post_then_next_pre (l : Nat) :
    (layerSteps l false)[4]? = some (.post l) ∧ (layerSteps l false)[5]? = some (.pre (l + 1)) := by
  simp [layerSteps]

/-- The trace starts at layer 0 and its first body is layer 0's. -/
theorem trace_starts (m : Nat) :
    loopTrace (m + 1) = .pre 0 :: (layerSteps 0 (m == 0) ++ body 1 m) := rfl

-- § launch counts

theorem launches_append (a b : List Step) : launches (a ++ b) = launches a + launches b := by
  simp [launches, List.filter_append]

theorem layer_launches (l : Nat) (b : Bool) : launches (layerSteps l b) = if b then 1 else 2 := by
  cases b <;> rfl

theorem launches_cons_pre (l : Nat) (t : List Step) : launches (.pre l :: t) = launches t + 1 := by
  simp [launches, List.filter_cons, Step.launch]

theorem body_launches (m l : Nat) : launches (body l (m + 1)) = 2 * m + 1 := by
  induction m generalizing l with
  | zero =>
    show launches (layerSteps l true ++ []) = 1
    rw [List.append_nil, layer_launches]; rfl
  | succ k ih =>
    rw [body, launches_append, layer_launches, ih]
    simp <;> omega

/-- The per-layer loop: two launches per layer (96 at 48 layers). -/
theorem loop_launches (n : Nat) (h : 0 < n) : launches (loopTrace n) = 2 * n := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [loopTrace, launches_cons_pre, body_launches]; omega

theorem loop_launches_48 : launches (loopTrace 48) = 96 := loop_launches 48 (by decide)

/-- `session_replay`: the `pre` graphs only. -/
def replayTrace : Nat → List Step
  | 0 => []
  | n + 1 => replayTrace n ++ [.pre n]

/-- `session_replay_full`: `pre[l]` then `post[l]`. -/
def fullTrace : Nat → List Step
  | 0 => []
  | n + 1 => fullTrace n ++ [.pre n, .post n]

theorem replay_launches (n : Nat) : launches (replayTrace n) = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [replayTrace, launches_append, ih]; rfl

theorem full_launches (n : Nat) : launches (fullTrace n) = 2 * n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h2 : launches [Step.pre n, Step.post n] = 2 := rfl
    rw [fullTrace, launches_append, ih, h2]; omega

/-- `session_replay` leaves out exactly the `post` graphs. -/
theorem replay_omits_posts (n : Nat) : launches (fullTrace n) - launches (replayTrace n) = n := by
  rw [full_launches, replay_launches]; omega

/-- `session_run_token`: one `graph_launch` of the whole token, then per layer the host waits for the ring and
runs the pool (no further launches). -/
def tokenTrace : Nat → List Step
  | 0 => [.pre 0]
  | n + 1 => tokenTrace n ++ [.ring n, .pool n]

theorem token_trace_launches (n : Nat) : launches (tokenTrace n) = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h0 : launches [Step.ring n, Step.pool n] = 0 := rfl
    rw [tokenTrace, launches_append, ih, h0]

theorem token_graph_once (n : Nat) (h : 1 < n) : launches (tokenTrace n) < launches (loopTrace n) := by
  rw [token_trace_launches, loop_launches n (by omega)]; omega

-- § stage_diffs: stage i = prefix i − prefix (i−1), prefix (−1) = 0

def stage (P : Nat → Int) (i : Nat) : Int := P i - (if i = 0 then 0 else P (i - 1))

def stageSum (P : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => stageSum P n + stage P n

/-- The stage times add up to the longest prefix measured. -/
theorem stages_sum_to_prefix (P : Nat → Int) (n : Nat) : stageSum P (n + 1) = P n := by
  induction n with
  | zero => simp [stageSum, stage]
  | succ n ih =>
    rw [stageSum, ih]
    unfold stage
    rw [if_neg (Nat.succ_ne_zero n), Nat.add_sub_cancel]
    omega

/-- The prefix loop copies the saved residual back before each prefix: every prefix sees `R0`. -/
def prefixInput (restore : Bool) (adv : Int → Int) (R0 : Int) : Nat → Int
  | 0 => R0
  | k + 1 => if restore then R0 else adv (prefixInput restore adv R0 k)

theorem restored_inputs_equal (adv : Int → Int) (R0 : Int) (k : Nat) : prefixInput true adv R0 k = R0 := by
  cases k <;> rfl

theorem unrestored_drifts (adv : Int → Int) (R0 : Int) : prefixInput false adv R0 2 = adv (adv R0) := rfl

-- § the dump: row r at r * hc * n_embd floats

def dumpOffset (hc nEmbd r : Nat) : Nat := r * (hc * nEmbd)
def dumpFloats (nLayers hc nEmbd : Nat) : Nat := (nLayers + 1) * (hc * nEmbd)

/-- The row after the last layer ends exactly at the end of the dump. -/
theorem last_row_fits (n hc e : Nat) : dumpOffset hc e n + hc * e = dumpFloats n hc e := by
  simp [dumpOffset, dumpFloats, Nat.succ_mul]

theorem rows_disjoint (hc e r : Nat) : dumpOffset hc e r + hc * e = dumpOffset hc e (r + 1) := by
  simp [dumpOffset, Nat.succ_mul]

theorem dump_model : dumpFloats 48 4 2560 = 501760 ∧ 4 * 2560 * 4 = 40960 := by decide

-- § session_run_token: host serves layer l by writing y_miss, then flag := l + 1

structure Hand where
  db : Nat              -- doorbell value the graph rang
  flag : Nat            -- what the host stored
  parts : Option Nat    -- whose pool answer the staging holds

/-- The device's wait before `post[l]`: `flag ≥ l + 1`. -/
def deviceGo (h : Hand) (l : Nat) : Bool := decide (l + 1 ≤ h.flag)

/-- The host side of one layer: pool output for layer l in place, then the flag. -/
def hostServe (h : Hand) (l : Nat) : Hand := { h with parts := some l, flag := l + 1 }

/-- Before the host has served layer l (flag still at l), `post[l]` waits. -/
theorem device_waits (h : Hand) (l : Nat) (hf : h.flag = l) : deviceGo h l = false := by
  simp [deviceGo, hf]

/-- Once served, `post[l]` runs and combines layer l's experts. -/
theorem served_layer (h : Hand) (l : Nat) : deviceGo (hostServe h l) l = true ∧ (hostServe h l).parts = some l := by
  simp [deviceGo, hostServe]

-- § session_advance_ple: ple_prev[0] = ple_prev[1]; ple_prev[1] = token; ple_token = token

structure Ple where
  prev0 : Int
  prev1 : Int
  token : Int
  deriving DecidableEq, Repr

/-- `session_zero`'s window: every slot -1. -/
def Ple.zero : Ple := ⟨-1, -1, -1⟩

def Ple.advance (s : Ple) (tok : Int) : Ple := { prev0 := s.prev1, prev1 := tok, token := tok }

theorem ple_one (t : Int) : Ple.zero.advance t = ⟨-1, t, t⟩ := rfl
theorem ple_two (a b : Int) : (Ple.zero.advance a).advance b = ⟨a, b, b⟩ := rfl
theorem ple_oldest_drops (s : Ple) (a b : Int) : ((s.advance a).advance b).prev0 = a := rfl

-- § session_loop_allocs: one init per local scratch, or the caller's single one

def allocsOver (haveScratch : Bool) : Nat → Nat
  | 0 => if haveScratch then 1 else 0
  | n + 1 => allocsOver haveScratch n + (if haveScratch then 0 else 1)

theorem scratch_once (n : Nat) : allocsOver true n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [allocsOver, ih]

theorem no_scratch_per_token (n : Nat) : allocsOver false n = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [allocsOver, ih]

-- § TokenHits::on

structure Hits where
  res : Bool
  base : Bool
  dst : Bool
  count : Bool
  xq : Bool
  xs : Bool
  scratch : Bool
  out : Bool
  slot : Nat

def Hits.on (h : Hits) : Bool :=
  h.res && h.base && decide (0 < h.slot) && h.dst && h.count && h.xq && h.xs && h.scratch && h.out

theorem on_needs_scales (h : Hits) (hx : h.xs = false) : h.on = false := by simp [Hits.on, hx]
theorem on_needs_slot (h : Hits) (hs : h.slot = 0) : h.on = false := by simp [Hits.on, hs]
theorem on_all (s : Nat) (hs : 0 < s) : (Hits.mk true true true true true true true true s).on = true := by
  simp [Hits.on, hs]

-- § rings_mid_graph: at most one per layer per call

def ringsTotal : List Nat → Nat
  | [] => 0
  | r :: rs => r + ringsTotal rs

theorem rings_bound (n : Nat) (calls : List Nat) (h : ∀ r ∈ calls, r ≤ n) : ringsTotal calls ≤ calls.length * n := by
  induction calls with
  | nil => simp [ringsTotal]
  | cons r rs ih =>
    have hr := h r (by simp)
    have := ih (fun x hx => h x (by simp [hx]))
    simp [ringsTotal, Nat.succ_mul] <;> omega

/-- `session_rings_ratio` divides `min rings bound` by the bound: the numerator never exceeds it. -/
theorem ratio_numerator_le (rings bound : Nat) : min rings bound ≤ bound := Nat.min_le_right _ _

-- § session_token_rate (µs form): 0 for no measurement, falls as the token gets slower

def tokenRate (us : Nat) : Nat := if us = 0 then 0 else 1000000 / us

theorem rate_zero : tokenRate 0 = 0 := rfl
theorem rate_falls (a b : Nat) (ha : 0 < a) (hab : a ≤ b) : tokenRate b ≤ tokenRate a := by
  have hb : b ≠ 0 := by omega
  have ha0 : a ≠ 0 := by omega
  unfold tokenRate
  rw [if_neg hb, if_neg ha0]
  exact Nat.div_le_div_left hab ha

end Baloon.Ua6e.SessionTokenLoop

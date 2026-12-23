/-!
# MODULE: session_token_loop
SOURCES: src/core/session.cpp
One token through all layers: the session arena carve, per-layer GDN state slices, per-token QSA staging, the
per-layer pre/post graph capture split at the router, the doorbell-driven host loop that runs the CPU expert pool
between `pre[l]` and `post[l]`, the single whole-token graph, and the stage-prefix timing derivations.

## Source semantics
- `session_bytes` = GDN scratch + per-GDN-layer state + one QSA state with the RoPE table + (n_qsa - 1) states
  without it + QSA buffers + MoE + block + PLE history, rounded to 256, plus 4096.
- Each GDN layer `l` owns state slice `gdn_index(l)`, its count of earlier non-QSA layers; the conv state follows
  the recurrent state inside the slice.
- `stage_token` fills every QSA state's step counts and writes `pos_base + pos` for every head before replay.
- `session_zero` resets the residual (broadcast of `R_init` or zero), all recurrent state, all QSA caches, the PLE
  history, and the PLE token window to `-1`.
- `session_capture` records `pre` and `post` per layer (plus `preA`, `preB` and five prefixes when split).
- `session_loop`: stage the token, copy zeros to `parts`, reset the doorbell, launch `pre[0]`; for each layer wait
  for ring `l+1`, launch hits, run the pool, copy its answer, combine hits, launch `post[l]`, then `pre[l+1]`.
  A graph that ends without ringing is an error. The `!overlap` arm synchronises after each layer.
- `session_run_token`: one graph; per layer spin until `seq >= l+1`, run the pool, fence, then raise `flag` to
  `l+1`; the staging buffer must be the captured one; a 20 s timeout fails.
- Stage prefixes: stage `k` time is prefix `k` minus prefix `k-1`; their sum is prefix 5.

## Form template identifiers
session_bytes -> sessionBytes; gdn_point_at -> gdnIndex; stage_token -> stageToken; SessionGraphs -> graphs;
session_loop -> loopTrace; session_run_token -> tokenRun; doorbell h_seq/h_flag -> seq/flag;
session_replay_stage_prefixes -> stageFromPrefix
-/

namespace Strata.Session

-- § arena size

def align (n a : Nat) : Nat := (n + a - 1) / a * a

theorem align_ge (n a : Nat) (h : 0 < a) : n ≤ align n a := by
  unfold align
  have h1 := Nat.div_add_mod (n + a - 1) a
  have h2 := Nat.mod_lt (n + a - 1) h
  rw [Nat.mul_comm] at h1
  omega

/-- QSA state bytes: one state carries the RoPE table, the others borrow it. -/
def qsaStates (nQsa withRope withoutRope : Nat) : Nat := if nQsa > 0 then withRope + (nQsa - 1) * withoutRope else 0

/-- With no QSA layers, no QSA state is carved. -/
theorem qsa_none (a b : Nat) : qsaStates 0 a b = 0 := rfl
/-- With twelve QSA layers, one rope-carrying state and eleven borrowers. -/
theorem qsa_twelve (a b : Nat) : qsaStates 12 a b = a + 11 * b := rfl

def sessionBytes (gdnBuf nGdn stateFloats qsa qsaBuf moe block pleHist : Nat) : Nat :=
  align (gdnBuf + nGdn * stateFloats * 4 + qsa + qsaBuf + moe + block + pleHist) 256 + 4096

/-- The session arena always covers every part, with 4096 bytes of slack for the carve's own rounding. -/
theorem session_covers (a b c d e f g h : Nat) :
    a + b * c * 4 + d + e + f + g + h + 4096 ≤ sessionBytes a b c d e f g h := by
  unfold sessionBytes; have := align_ge (a + b * c * 4 + d + e + f + g + h) 256 (by decide); omega

-- § GDN state slices

def stateFloats (S nv C dconv : Nat) : Nat := S * nv * S + C * (dconv - 1)

def isQsa (l : Nat) : Bool := l % 4 == 3

/-- The GDN index of layer `l`: how many earlier layers are GDN. -/
def gdnIndex (l : Nat) : Nat := ((List.range l).filter (fun j => !isQsa j)).length

/-- Moving from a GDN layer to the next layer advances the GDN index by exactly one. -/
theorem gdnIndex_succ_gdn (l : Nat) (h : isQsa l = false) : gdnIndex (l + 1) = gdnIndex l + 1 := by
  simp [gdnIndex, List.range_succ, List.filter_append, h]

/-- A QSA layer does not consume a GDN slot. -/
theorem gdnIndex_succ_qsa (l : Nat) (h : isQsa l = true) : gdnIndex (l + 1) = gdnIndex l := by
  simp [gdnIndex, List.range_succ, List.filter_append, h]

/-- The GDN index never decreases. -/
theorem gdnIndex_mono (a b : Nat) (h : a ≤ b) : gdnIndex a ≤ gdnIndex b := by
  induction b with
  | zero => simp at h; subst h; exact Nat.le_refl _
  | succ m ih =>
    rcases Nat.eq_or_lt_of_le h with rfl | hlt
    · exact Nat.le_refl _
    · have := ih (by omega)
      cases hq : isQsa m
      · rw [gdnIndex_succ_gdn m hq]; omega
      · rw [gdnIndex_succ_qsa m hq]; omega

/-- Two different GDN layers get different state slices: no layer starts from another's recurrence. -/
theorem gdn_slices_distinct (a b : Nat) (hab : a < b) (ha : isQsa a = false) : gdnIndex a < gdnIndex b := by
  have h1 := gdnIndex_succ_gdn a ha
  have h2 := gdnIndex_mono (a + 1) b hab
  omega

/-- The 36 GDN layers of the 48-layer model use slices 0..35. -/
theorem gdn_count_48 : gdnIndex 48 = 36 := by decide

/-- The conv state sits after the recurrent state inside the layer's slice. -/
def convOffset (base S nv : Nat) : Nat := base + S * nv * S
theorem conv_inside (base S nv C d : Nat) : convOffset base S nv + C * (d - 1) = base + stateFloats S nv C d := by
  unfold convOffset stateFloats; omega

/-- Slice `i` is `[i * F, (i+1) * F)`: consecutive slices do not overlap. -/
theorem slices_disjoint (i F : Nat) : i * F + F = (i + 1) * F := by rw [Nat.succ_mul]

-- § per-token staging

/-- `stage_token` writes `pos_base + pos` into every head's slot. -/
def stagePos (nHead posBase pos : Nat) : List Nat := List.replicate nHead (posBase + pos)
theorem stage_all_heads (n b p : Nat) : ∀ x ∈ stagePos n b p, x = b + p := by
  intro x hx; simp [stagePos] at hx; exact hx.2
theorem stage_len (n b p : Nat) : (stagePos n b p).length = n := by simp [stagePos]

/-- The token after the first is staged at its own position, not position 0 (the bug `stage_token` fixed). -/
theorem stage_advances (n b p : Nat) (hn : 0 < n) (hp : 0 < p) : (stagePos n b p).head? ≠ some b := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [stagePos, List.replicate_succ]; omega

-- § session reset

/-- After `session_zero` the PLE token window is all null (the EOS cut). -/
structure Ple where
  prev0 : Int
  prev1 : Int
  token : Int
def pleReset (_p : Ple) : Ple := ⟨-1, -1, -1⟩
theorem ple_reset_null (p : Ple) : pleReset p = ⟨-1, -1, -1⟩ := rfl

/-- The initial residual: `hc` copies of `R_init`, or zeros. -/
def residual (hc : Nat) (init : Option Nat) : List Nat := List.replicate hc (init.getD 0)
theorem residual_broadcast (hc x : Nat) : ∀ y ∈ residual hc (some x), y = x := by
  intro y hy; simp [residual] at hy; exact hy.2

-- § graph capture

/-- Graphs captured per layer: pre + post, plus preA, preB and five prefixes when split. -/
def graphsPerLayer (split : Bool) : Nat := if split then 2 + 2 + 5 else 2
theorem graphs_plain : graphsPerLayer false = 2 := rfl
theorem graphs_split : graphsPerLayer true = 9 := rfl

-- § the doorbell loop

inductive Op | pre (l : Nat) | ring (l : Nat) | pool (l : Nat) | copy (l : Nat) | post (l : Nat)
deriving DecidableEq

/-- The loop's stream/host order as an index: `pre[0]` at 0, then per layer ring, pool, copy, post, next pre. -/
def opAt (i : Nat) : Op :=
  if i = 0 then .pre 0
  else
    let j := i - 1
    match j % 5 with
    | 0 => .ring (j / 5)
    | 1 => .pool (j / 5)
    | 2 => .copy (j / 5)
    | 3 => .post (j / 5)
    | _ => .pre (j / 5 + 1)

def posRing (l : Nat) : Nat := 1 + 5 * l
def posPool (l : Nat) : Nat := 2 + 5 * l
def posCopy (l : Nat) : Nat := 3 + 5 * l
def posPost (l : Nat) : Nat := 4 + 5 * l
def posPre (l : Nat) : Nat := if l = 0 then 0 else 5 * l

theorem at_ring (l : Nat) : opAt (posRing l) = .ring l := by
  unfold opAt posRing
  rw [if_neg (by omega)]
  have h1 : (1 + 5 * l - 1) % 5 = 0 := by omega
  have h2 : (1 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_pool (l : Nat) : opAt (posPool l) = .pool l := by
  unfold opAt posPool
  rw [if_neg (by omega)]
  have h1 : (2 + 5 * l - 1) % 5 = 1 := by omega
  have h2 : (2 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_copy (l : Nat) : opAt (posCopy l) = .copy l := by
  unfold opAt posCopy
  rw [if_neg (by omega)]
  have h1 : (3 + 5 * l - 1) % 5 = 2 := by omega
  have h2 : (3 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_post (l : Nat) : opAt (posPost l) = .post l := by
  unfold opAt posPost
  rw [if_neg (by omega)]
  have h1 : (4 + 5 * l - 1) % 5 = 3 := by omega
  have h2 : (4 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_pre (l : Nat) : opAt (posPre l) = .pre l := by
  unfold opAt posPre
  by_cases hl : l = 0
  · subst hl; rfl
  · rw [if_neg hl, if_neg (by omega)]
    have h1 : (5 * l - 1) % 5 = 4 := by omega
    have h2 : (5 * l - 1) / 5 + 1 = l := by omega
    simp only [h1, h2]

/-- Layer `l`'s pool runs only after layer `l`'s ring was seen: the experts are THIS layer's. -/
theorem ring_before_pool (l : Nat) : posRing l < posPool l := by unfold posRing posPool; omega

/-- The pool's answer is copied before `post[l]` combines it with THIS layer's weights (the L100 fix). -/
theorem copy_before_post (l : Nat) : posPool l < posCopy l ∧ posCopy l < posPost l := by
  unfold posPool posCopy posPost; omega

/-- `post[l]` completes before `pre[l+1]` is launched, so the next router never overwrites what post reads. -/
theorem post_before_next_pre (l : Nat) : posPost l < posPre (l + 1) := by unfold posPost posPre; simp; omega

/-- `pre[l]` is launched before layer `l`'s ring is awaited. -/
theorem pre_before_ring (l : Nat) : posPre l < posRing l := by unfold posPre posRing; split <;> omega

/-- The doorbell sequence awaited at layer `l` is `l + 1`. -/
def want (l : Nat) : Nat := l + 1
theorem want_strict (l : Nat) : want l < want (l + 1) := by unfold want; omega

/-- A layer whose graph finished without the ring is an error (the sequence is monotonic, so this is no race). -/
def ringOutcome (rang graphDone : Bool) : Option Bool := if rang then some (!graphDone) else if graphDone then none else some false
theorem no_ring_error : ringOutcome false true = none := rfl

/-- The overlap arm synchronises after no layer; the comparison arm after every layer. -/
def syncsPerToken (overlap : Bool) (n : Nat) : Nat := if overlap then 1 else n + 1
theorem overlap_one_sync (n : Nat) : syncsPerToken true n = 1 := rfl

-- § the whole-token graph

/-- `session_run_token`: per layer the host waits for `seq ≥ l+1`, runs the pool, then raises `flag` to `l+1`. -/
def flagAfter (l : Nat) : Nat := l + 1
theorem flag_matches_seq (l : Nat) : flagAfter l = want l := rfl

/-- The staging buffer must be the one whose device alias the graph baked in. -/
def stagingOk (given captured : Nat) : Bool := given == captured
theorem staging_mismatch (a b : Nat) (h : a ≠ b) : stagingOk a b = false := by simp [stagingOk, h]

/-- The flush cadence: one check every 1024 spins, flushing when the default 2000 µs passed. -/
def checks (spins : Nat) : Nat := spins / 1024
theorem checks_rare (s : Nat) : checks s * 1024 ≤ s := by unfold checks; omega

/-- The wait gives up after 20 seconds. -/
def timedOut (elapsedMs : Nat) : Bool := decide (20000 < elapsedMs)
theorem not_timed_out_early (t : Nat) (h : t ≤ 20000) : timedOut t = false := by simp [timedOut]; omega

-- § stage prefixes

/-- Stage `k`'s time is prefix `k` minus prefix `k-1`. -/
def stageFromPrefix (t : List Int) : List Int :=
  match t with
  | [t1, t2, t3, t4, t5] => [t1, t2 - t1, t3 - t2, t4 - t3, t5 - t4]
  | _ => []

/-- The stage times add back up to the full pre (prefix 5): the attribution loses nothing. -/
theorem stages_sum (t1 t2 t3 t4 t5 : Int) : (stageFromPrefix [t1, t2, t3, t4, t5]).foldr (· + ·) 0 = t5 := by
  simp [stageFromPrefix]; omega

/-- The mixer's per-layer time is prefix 3 (stages 0..2). -/
theorem mixer_is_prefix3 (t1 t2 t3 t4 t5 : Int) :
    ((stageFromPrefix [t1, t2, t3, t4, t5]).take 3).foldr (· + ·) 0 = t3 := by
  simp [stageFromPrefix]; omega

/-- Each prefix starts from the saved residual, so prefix `k` and `k+1` differ only in stage `k`. -/
def restored (k : Nat) : Bool := k > 1
theorem first_prefix_not_restored : restored 1 = false := rfl

end Strata.Session

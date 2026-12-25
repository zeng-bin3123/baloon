/-!
# SESSION_TOKEN_LOOP — formal model of the session port (src/core/session.cpp)
One definition per source-semantic sentence of the theory.  Every name, formula and proof is an original
derivation from the C++ semantics, not taken from the theory text.
-/
set_option linter.unusedVariables false

namespace SessionLoop

-- § arena size (session_bytes, session_init)

-- Ceiling division, used to express the 256-byte alignment without the (n+a-1)/a*a form.
def ceilDiv (n d : Nat) : Nat := (n + d - 1) / d

-- Pad `n` up to the next multiple of `d`.
def padUp (n d : Nat) : Nat := ceilDiv n d * d

theorem padUp_dvd (n d : Nat) (hd : 0 < d) : d ∣ padUp n d := ⟨ceilDiv n d, (Nat.mul_comm _ _)⟩

-- `padUp` never shrinks `n`.
theorem padUp_ge (n d : Nat) (hd : 0 < d) : n ≤ padUp n d := by
  unfold padUp ceilDiv
  have key : n ≤ (n + d - 1) / d * d := by
    have h1 := @Nat.div_add_mod (n + d - 1) d
    have h2 := @Nat.mod_lt (n + d - 1) d hd
    have h3 : d * ((n + d - 1) / d) = (n + d - 1) / d * d := Nat.mul_comm _ _
    omega
  exact key

-- The session arena: GDN scratch + per-layer states*4 + QSA states + QSA buffers + MoE + block + PLE history,
-- padded to 256 bytes, plus 4096 bytes of carve slack.
def arenaBytes (gdnBuf nGdn sf qsa qsaBuf moe blk ple : Nat) : Nat :=
  let raw := gdnBuf + nGdn * sf * 4 + qsa + qsaBuf + moe + blk + ple
  padUp raw 256 + 4096

-- The arena is strictly larger than the sum of its parts.
theorem arena_covers (a b c d e f g h : Nat) :
    a + b * c * 4 + d + e + f + g + h + 4096 ≤ arenaBytes a b c d e f g h := by
  have := padUp_ge (a + b * c * 4 + d + e + f + g + h) 256 (by decide)
  simp only [arenaBytes]
  omega

-- QSA state sizing: state 0 carries the RoPE table, the rest borrow it.
def qsaArena (nq rope plain : Nat) : Nat := if nq = 0 then 0 else rope + (nq - 1) * plain

theorem qsaArena_zero (r p : Nat) : qsaArena 0 r p = 0 := rfl
theorem qsaArena_twelve (r p : Nat) : qsaArena 12 r p = r + 11 * p := rfl

-- session_init's cursor: takes each region at the aligned cursor, then aligns again.
def cursorEnd : Nat → List Nat → Nat
  | u, [] => u
  | u, s :: rest => cursorEnd (padUp (u + s) 256) rest

theorem cursorEnd_bound (u : Nat) (ss : List Nat) : cursorEnd u ss ≤ u + ss.sum + 255 * ss.length := by
  induction ss generalizing u with
  | nil => simp [cursorEnd]
  | cons s ss ih =>
    simp only [cursorEnd, List.sum_cons, List.length_cons]
    have h1 := ih (padUp (u + s) 256)
    have h2 := padUp_ge (u + s) 256 (by decide)
    unfold padUp ceilDiv at h2
    have h3 : padUp (u + s) 256 < u + s + 256 := by
      unfold padUp ceilDiv
      have key := @Nat.div_add_mod (u + s + 255) 256
      have lt256 := @Nat.mod_lt (u + s + 255) 256 (by decide)
      have mul_comm := @Nat.mul_comm 256 ((u + s + 255) / 256)
      omega
    omega

-- The 8 regions fit inside arenaBytes: the 4096-byte slack absorbs the cursor rounding.
theorem regions_fit (a b c d e f g h : Nat) :
    cursorEnd 0 [a, b * c * 4, d, e, f, g, h] ≤ arenaBytes a b c d e f g h := by
  have h1 := cursorEnd_bound 0 [a, b * c * 4, d, e, f, g, h]
  simp only [List.sum_cons, List.sum_nil, List.length_cons, List.length_nil] at h1
  have h2 := padUp_ge (a + b * c * 4 + d + e + f + g + h) 256 (by decide)
  simp only [arenaBytes]
  omega

-- § GDN state slices (gdn_point_at)

-- Layer l is a QSA layer iff l % 4 = 3, equivalently (l + 1) % 4 = 0.
def isQsaLayer (l : Nat) : Bool := (l + 1) % 4 == 0

-- GDN index of layer l: count of non-QSA layers before l.
def gdnIdx : Nat → Nat
  | 0 => 0
  | l + 1 => gdnIdx l + if isQsaLayer l then 0 else 1

theorem gdnIdx_le (l : Nat) : gdnIdx l ≤ l := by
  induction l with
  | zero => exact Nat.le_refl _
  | succ n ih => simp only [gdnIdx]; split <;> omega

theorem gdnIdx_mono (a b : Nat) (h : a ≤ b) : gdnIdx a ≤ gdnIdx b := by
  induction b with
  | zero => have : a = 0 := Nat.le_zero.mp h; subst this; exact Nat.le_refl _
  | succ m ih =>
    rcases Nat.lt_or_eq_of_le h with hlt | heq
    · have := ih (Nat.lt_succ_iff.mp hlt)
      simp only [gdnIdx]; split <;> omega
    · subst heq; exact Nat.le_refl _

-- GDN layers use strictly increasing slice indices: no two layers share a slice.
theorem gdnIdx_strict (a b : Nat) (hab : a < b) (ha : isQsaLayer a = false) : gdnIdx a < gdnIdx b := by
  have h1 : gdnIdx (a + 1) = gdnIdx a + 1 := by simp [gdnIdx, ha]
  have h2 := gdnIdx_mono (a + 1) b hab
  omega

-- The 48-layer model has 36 GDN layers (48 - 12 QSA layers).
theorem gdnIdx_48layers : gdnIdx 48 = 36 := by decide

-- The GDN state float count per layer: S*nv*S recurrent floats + C*(d-1) conv floats.
def layerFloats (S nv C d : Nat) : Nat := S * S * nv + C * (d - 1)

-- The conv state starts right after the recurrent block.
def convStart (base S nv : Nat) : Nat := base + S * S * nv

-- Together they span the whole slice.
theorem slice_partition (base S nv C d : Nat) :
    convStart base S nv + C * (d - 1) = base + layerFloats S nv C d := by
  unfold convStart layerFloats; omega

-- Consecutive slices: slice i is [i·F, (i+1)·F), no overlap.
theorem slices_cover (i F : Nat) : i * F + F = i.succ * F := by rw [Nat.succ_mul]

-- § per-token QSA staging (stage_token)

-- The step buffer has 4 entries: pos, n_kv, n_bid, width.
-- Selection width for n_kv tokens: min(n_kv, 2051).
def selWidth (n_kv : Nat) : Nat := min n_kv 2051

def stepBuf (pos : Nat) : Fin 4 → Nat
  | ⟨0, _⟩ => pos
  | ⟨1, _⟩ => pos + 1
  | ⟨2, _⟩ => (pos + 1) / 4
  | ⟨3, _⟩ => selWidth (pos + 1)

-- The head-position array: every head gets pos_base + pos, not position 0.
def headPosArray (nHead base pos : Nat) : List Nat := List.replicate nHead (base + pos)

theorem headPos_all (n b p : Nat) : ∀ x ∈ headPosArray n b p, x = b + p := by
  intro x hx; simp [headPosArray] at hx; exact hx.2

theorem headPos_len (n b p : Nat) : (headPosArray n b p).length = n := by simp [headPosArray]

-- A later token is staged at a different position: the graph's baked pos advances.
theorem headPos_advances (n b p q : Nat) (hn : 0 < n) (hpq : p ≠ q) :
    headPosArray n b p ≠ headPosArray n b q := by
  intro h
  have : (headPosArray n b p).head? = (headPosArray n b q).head? := by rw [h]
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [headPosArray, List.replicate_succ] at this
  exact hpq this

-- § session_zero

-- After the reset the PLE token window is all null.
structure PleWindow where
  prev0 : Int
  prev1 : Int
  tok : Int

def ple_reset_null : PleWindow := { prev0 := -1, prev1 := -1, tok := -1 }

theorem reset_all_null (w : PleWindow) : (fun _ => ple_reset_null) w = { prev0 := -1, prev1 := -1, tok := -1 } := rfl

-- The residual: hc copies of R_init (broadcast), or zeros if none.
def broadcastR (hc n : Nat) (init : Option (List Int)) : List (List Int) :=
  List.replicate hc (match init with | some v => v | none => List.replicate n 0)

theorem broadcast_uniform (hc n : Nat) (v : List Int) :
    ∀ r ∈ broadcastR hc n (some v), r = v := by
  intro r hr; simp [broadcastR] at hr; exact hr.2

-- § graph capture (session_capture)

-- How many graphs a layer's capture produces: 2 without split, 9 with.
def captureGraphs (split : Bool) : Nat := if split then 9 else 2

theorem captureGraphs_flat : captureGraphs false = 2 := rfl
theorem captureGraphs_full : captureGraphs true = 9 := rfl

-- Only the captures that run the router (stage 4) ring the doorbell.
-- Prefix 5 = full pre; half 2 = FFN + router.
def ringsHere (pfx half : Nat) : Bool := (pfx == 0 && half != 1) || pfx == 5

theorem ringSplit_A_does_not_ring : ringsHere 0 1 = false := rfl
theorem ringSplit_B_rings         : ringsHere 0 2 = true  := rfl
theorem ringPrefix5_rings         : ringsHere 5 0 = true  := rfl

-- § session_loop

-- The sequence value the host waits for layer l to publish: l + 1.
def seqFor (l : Nat) : Nat := l.succ

-- Consecutive layers have strictly increasing sequence numbers.
theorem seqFor_strict (l : Nat) : seqFor l < seqFor (l + 1) := Nat.succ_lt_succ (Nat.lt_succ_self l)

-- A graph that ended while seq < seqFor l never rang: an error, not a race.
def loopResult (seq target : Nat) (ended : Bool) : Option Bool :=
  if target ≤ seq then some true          -- rang in time
  else if ended then none                  -- ended without ringing: error
  else some false                          -- still running, ring pending

theorem noRing_is_error (s t : Nat) (h : s < t) : loopResult s t true = none := by
  simp [loopResult]; omega

-- Stream order per layer: wait, pool, copy, post, [sync], [next_pre].
inductive LayerOp | Wait | Pool | Copy | Post | Sync | Pre (k : Nat)

def layerOps (overlap : Bool) (n l : Nat) : List LayerOp :=
  [.Wait, .Pool, .Copy, .Post]
  ++ (if overlap then [] else [.Sync])
  ++ (if l + 1 < n then [.Pre (l + 1)] else [])

-- Pool runs before the copy on every layer, and the copy runs before the post: the pool's
-- answer (y_miss) is copied into parts_dev before post combines it with the layer's weights.
theorem pool_copy_post_order (o : Bool) (n l : Nat) :
    (layerOps o n l).take 4 = [.Wait, .Pool, .Copy, .Post] := by
  simp [layerOps]

-- The comparison arm syncs every layer; the overlap arm does not.
theorem sync_iff_not_overlap (n l : Nat) :
    .Sync ∈ layerOps false n l ∧ .Sync ∉ layerOps true n l := by
  constructor <;> simp [layerOps] <;> split <;> simp

-- § session_run_token

-- The host raises flag to seqFor(l) after the pool answers layer l.
-- The staging buffer must be the one whose pointer the graph baked.
def bufferMatch (passed baked : Nat) : Bool := passed == baked

theorem bufferMismatch_refused (a b : Nat) (h : a ≠ b) : bufferMatch a b = false := by
  simp [bufferMatch, h]

-- The flush cadence: stream idle-check every 1024 spins.
-- `flushCount n = n / 1024` checks in the first n spins.
def flushCount (n : Nat) : Nat := n / 1024

theorem flushCount_bound (n : Nat) : flushCount n * 1024 ≤ n := Nat.div_mul_le_self n 1024

-- Within the 20-second window the spin is still alive.
def msInWindow (elapsed : Nat) : Bool := elapsed ≤ 20000

theorem alive_within_window (t : Nat) (h : t ≤ 20000) : msInWindow t = true := by
  simp [msInWindow]; exact h

-- § stage prefixes (session_replay_stage_prefixes)

-- Stage k time = prefix k − prefix (k−1); the five stages sum to prefix 5.
def stageTimes : List Int → List Int
  | [t0, t1, t2, t3, t4] => [t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3]
  | _ => []

theorem stageTimes_sum (p0 p1 p2 p3 p4 : Int) :
    (stageTimes [p0, p1, p2, p3, p4]).sum = p4 := by
  show p0 + (p1 - p0 + (p2 - p1 + (p3 - p2 + (p4 - p3 + 0)))) = p4
  omega

-- The mixer (stages 0–2) equals prefix 3.
theorem mixer_eq_prefix3 (p0 p1 p2 p3 p4 : Int) :
    ((stageTimes [p0, p1, p2, p3, p4]).take 3).sum = p2 := by
  show p0 + (p1 - p0 + (p2 - p1 + 0)) = p2
  omega

-- Each prefix after the first starts from the saved residual.
def prefixRestored (k : Nat) : Bool := k > 1
theorem prefix1_not_restored : prefixRestored 1 = false := rfl

end SessionLoop

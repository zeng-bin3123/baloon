/-!
# SessionTokenLoop
Session arena sizing, GDN/QSA state indexing, stage-prefix timing, doorbell loop and the whole-token graph.
Sources: include/baloon/core_session.hpp, src/core/session.cpp
-/
set_option linter.unusedVariables false
set_option maxHeartbeats 400000

namespace SessionPort

-- § arena  (include/baloon/core_session.hpp, src/core/session.cpp)

/-- `SESSION_STATE_ALIGN`. -/
def sessionStateAlign : Nat := 256
/-- `kSessionRegions`: session_init rejects more parts than this. -/
def kSessionRegions : Nat := 7

/-- `align_up(uint64_t n, uint64_t a = SESSION_STATE_ALIGN)` = `(n + a - 1) / a * a`. -/
def alignUp (n : Nat) (a : Nat := sessionStateAlign) : Nat := (n + a - 1) / a * a

theorem alignUp_default (n : Nat) : alignUp n = alignUp n sessionStateAlign := rfl

theorem alignUp_bounds (n a : Nat) (ha : 0 < a) :
    n ≤ alignUp n a ∧ alignUp n a + 1 ≤ n + a := by
  unfold alignUp
  have h1 := Nat.div_add_mod (n + a - 1) a
  have h2 := Nat.mod_lt (n + a - 1) ha
  rw [Nat.mul_comm] at h1
  generalize (n + a - 1) / a * a = m at *
  generalize (n + a - 1) % a = r at *
  omega

theorem alignUp_mod (n a : Nat) : alignUp n a % a = 0 := by
  unfold alignUp; exact Nat.mul_mod_left _ _

/-- `session_bytes(parts)` = `align_up(Σ parts, SESSION_STATE_ALIGN) + 4096`. -/
def sessionBytes (parts : List Nat) : Nat := alignUp parts.sum + 4096

theorem sessionBytes_ge (parts : List Nat) : parts.sum + 4096 ≤ sessionBytes parts := by
  have := (alignUp_bounds parts.sum sessionStateAlign (by decide)).1
  unfold sessionBytes; omega

/-- `ple_hist_bytes(n_tokens, n_embd_ple)` = `align_up(n_tokens * n_embd_ple * 4, 16)`. -/
def pleHistBytes (nTok nEmbd : Nat) : Nat := alignUp (nTok * nEmbd * 4) 16

theorem pleHistBytes_mod16 (t e : Nat) : pleHistBytes t e % 16 = 0 := alignUp_mod _ _
theorem pleHistBytes_ge (t e : Nat) : t * e * 4 ≤ pleHistBytes t e :=
  (alignUp_bounds _ 16 (by decide)).1
/-- f32 history is already a multiple of 4 bytes; 16-alignment pads at most 12 bytes. -/
theorem pleHistBytes_pad (t e : Nat) : pleHistBytes t e ≤ t * e * 4 + 12 := by
  have := (alignUp_bounds (t * e * 4) 16 (by decide)).2
  have h2 := alignUp_mod (t * e * 4) 16
  unfold pleHistBytes
  generalize t * e = k at *
  generalize alignUp (k * 4) 16 = m at *
  omega

/-- session_init's cursor: `off[i] = used; used = align_up(used + parts[i], ALIGN)`. -/
def regionOffsets : Nat → List Nat → List Nat
  | _, [] => []
  | u, p :: ps => u :: regionOffsets (alignUp (u + p) sessionStateAlign) ps

/-- The cursor after the last region. -/
def regionEnd : Nat → List Nat → Nat
  | u, [] => u
  | u, p :: ps => regionEnd (alignUp (u + p) sessionStateAlign) ps

theorem regionOffsets_length (u : Nat) (ps : List Nat) :
    (regionOffsets u ps).length = ps.length := by
  induction ps generalizing u with
  | nil => rfl
  | cons _ _ ih => simp [regionOffsets, ih]

theorem regionOffsets_aligned (u : Nat) (ps : List Nat) (hu : u % 256 = 0) :
    ∀ o ∈ regionOffsets u ps, o % 256 = 0 := by
  induction ps generalizing u with
  | nil => simp [regionOffsets]
  | cons p ps ih =>
    intro o ho
    simp only [regionOffsets, List.mem_cons] at ho
    rcases ho with rfl | ho
    · exact hu
    · exact ih _ (alignUp_mod _ _) o ho

/-- Each region pads by < 256 bytes. -/
theorem regionEnd_le (u : Nat) (ps : List Nat) :
    regionEnd u ps ≤ u + ps.sum + 255 * ps.length := by
  induction ps generalizing u with
  | nil => simp [regionEnd]
  | cons p ps ih =>
    simp only [regionEnd, List.sum_cons, List.length_cons]
    have h1 := ih (alignUp (u + p) sessionStateAlign)
    have h2 := (alignUp_bounds (u + p) sessionStateAlign (by decide)).2
    simp only [sessionStateAlign] at h1 h2 ⊢
    omega

/-- Why session_bytes adds 4096: with at most kSessionRegions parts, the per-region
    aligned layout of session_init always fits in the arena it allocated. -/
theorem regionEnd_fits (ps : List Nat) (h : ps.length ≤ kSessionRegions) :
    regionEnd 0 ps ≤ sessionBytes ps := by
  have h1 := regionEnd_le 0 ps
  have h2 := sessionBytes_ge ps
  unfold kSessionRegions at h
  omega

example : sessionBytes [100, 300] = 4608 := by decide
example : pleHistBytes 3 5 = 64 := by decide

def qsaArena (nq rope plain : Nat) : Nat := match nq with | 0 => 0 | n + 1 => rope + n * plain

theorem qsaArena_zero : qsaArena 0 r p = 0 := rfl
theorem qsaArena_model : qsaArena 12 r p = r + 11 * p := rfl

-- § GDN/QSA classification  (core_layer.hpp is_qsa_layer, session.cpp gdn_point_at/qsa_point_at)

/-- C++ `l % 4` on an `int`: truncating, so a negative layer gives a non-positive remainder. -/
def cMod4 (l : Int) : Int := if l < 0 then -((-l) % 4) else l % 4

/-- `constexpr bool is_qsa_layer(int l) { return l % 4 == 3; }`. -/
def isQsaLayer (l : Int) : Bool := cMod4 l == 3

theorem isQsaLayer_neg (l : Int) (h : l < 0) : isQsaLayer l = false := by
  unfold isQsaLayer cMod4; rw [if_pos h]; simp <;> omega

theorem isQsaLayer_nat (n : Nat) : isQsaLayer n = (n % 4 == 3) := by
  unfold isQsaLayer cMod4
  rw [if_neg (by omega), Bool.eq_iff_iff]
  simp only [beq_iff_eq]
  omega

/-- GDN layers strictly below `l` (the loop in gdn_point_at). -/
def gdnBelow : Nat → Nat
  | 0 => 0
  | l + 1 => gdnBelow l + (if isQsaLayer l then 0 else 1)

/-- QSA layers strictly below `l` (the loop in qsa_point_at). -/
def qsaBelow : Nat → Nat
  | 0 => 0
  | l + 1 => qsaBelow l + (if isQsaLayer l then 1 else 0)

theorem below_partition (l : Nat) : gdnBelow l + qsaBelow l = l := by
  induction l with
  | zero => rfl
  | succ n ih => simp only [gdnBelow, qsaBelow]; split <;> omega

/-- `gdn_point_at(layer)`: -1 for a negative or QSA layer, else its index among GDN layers. -/
def gdnPointAt (layer : Int) : Int :=
  if layer < 0 || isQsaLayer layer then -1 else (gdnBelow layer.toNat : Int)

/-- `qsa_point_at(layer)`: -1 for a negative or GDN layer, else its index among QSA layers. -/
def qsaPointAt (layer : Int) : Int :=
  if layer < 0 || !isQsaLayer layer then -1 else (qsaBelow layer.toNat : Int)

/-- Every non-negative layer has exactly one of the two indices. -/
theorem point_exclusive (n : Nat) : (gdnPointAt n = -1) ≠ (qsaPointAt n = -1) := by
  unfold gdnPointAt qsaPointAt
  cases h : isQsaLayer (n : Int) <;> simp [h] <;> omega

theorem gdnPointAt_neg (l : Int) (h : l < 0) : gdnPointAt l = -1 := by
  unfold gdnPointAt; simp [h]

theorem gdnBelow_mono (a b : Nat) (h : a ≤ b) : gdnBelow a ≤ gdnBelow b := by
  induction b with
  | zero => have : a = 0 := by omega
            subst this; exact Nat.le_refl _
  | succ n ih =>
    rcases Nat.eq_or_lt_of_le h with rfl | hlt
    · exact Nat.le_refl _
    · have := ih (by omega); simp only [gdnBelow]; split <;> omega

/-- Distinct GDN layers get distinct indices: gdn_point_at is a valid slot index. -/
theorem gdnBelow_strict (a b : Nat) (h : a < b) (ha : isQsaLayer a = false) :
    gdnBelow a < gdnBelow b := by
  have h1 : gdnBelow (a + 1) = gdnBelow a + 1 := by simp [gdnBelow, ha]
  have := gdnBelow_mono (a + 1) b h; omega

theorem gdnBelow_48 : gdnBelow 48 = 36 := by decide
theorem qsaBelow_48 : qsaBelow 48 = 12 := by decide

-- § GDN slice

def gdnSlice (S nv C dconv : Nat) : Nat := S * (nv * S) + C * (dconv - 1)
def recBound (base S nv : Nat) : Nat := S * (nv * S) + base

theorem recConvPartition (base S nv C d : Nat) :
    recBound base S nv + C * (d - 1) = base + gdnSlice S nv C d := by
  unfold recBound gdnSlice
  generalize S * (nv * S) = x; generalize C * (d - 1) = y; omega

theorem consecutiveSlices (i F : Nat) : (i + 1) * F = i * F + F := Nat.succ_mul i F

-- § staging

def headPositions (nH base pos : Nat) : List Nat := List.replicate nH (base + pos)

theorem headPositions_uniform (nH b p : Nat) : ∀ x ∈ headPositions nH b p, x = b + p := by
  intro x hx; exact (List.mem_replicate.1 hx).2

theorem headPositions_count (nH b p : Nat) : (headPositions nH b p).length = nH := by
  simp [headPositions]

theorem headPositions_nonzero (nH b p : Nat) (hn : 0 < nH) (hp : 0 < p) :
    (headPositions nH b p).head? ≠ some b := by
  obtain ⟨k, rfl⟩ : ∃ k, nH = k + 1 := ⟨nH - 1, by omega⟩
  simp [headPositions, List.replicate_succ] <;> omega

-- § PLE reset

structure PleWindow where
  prev0 : Int
  prev1 : Int
  tok   : Int

def pleNull : PleWindow := { prev0 := -1, prev1 := -1, tok := -1 }
theorem pleNull_fields : pleNull = { prev0 := -1, prev1 := -1, tok := -1 } := rfl

def initResidual (width : Nat) (v : Option Nat) : List Nat := List.replicate width (v.getD 0)

theorem initResidual_uniform (w x : Nat) : ∀ y ∈ initResidual w (some x), y = x := by
  intro y hy; exact (List.mem_replicate.1 hy).2

-- § graph capture

def captureCount (split : Bool) : Nat := if split then 9 else 2

theorem captureCount_nosplit : captureCount false = 2 := rfl
theorem captureCount_split : captureCount true = 9 := rfl

-- § token graph  (session.cpp session_capture_token / session_run_token)

inductive Node where
  | embed
  | layer (l : Nat)
  | head
  deriving DecidableEq, Repr

/-- The captured nodes: embed, then `layer(l, 0)` for l = 0 … n_layers-1, then head. -/
def tokenNodes (n : Nat) : List Node := Node.embed :: ((List.range n).map Node.layer ++ [Node.head])

theorem tokenNodes_length (n : Nat) : (tokenNodes n).length = n + 2 := by
  simp [tokenNodes]

theorem tokenNodes_layer (n l : Nat) (h : l < n) : (tokenNodes n)[l + 1]? = some (Node.layer l) := by
  simp [tokenNodes, List.getElem?_append_left, h]

theorem tokenNodes_last (n : Nat) : (tokenNodes n)[n + 1]? = some Node.head := by
  simp [tokenNodes, List.getElem?_append_right]

-- § doorbell loop  (core_session.hpp spin_boundary, session.cpp session_loop)

/-- `spin_boundary(spins)` = `(spins + 1) % 1024 == 0`: where the loop escalates and yields. -/
def spinBoundary (s : Nat) : Bool := (s + 1) % 1024 == 0

/-- One run of session_loop's body. `bell s` is the doorbell value read when `spins = s`;
    `esc s` is what `escalate()` returns there (a missing escalate behaves as `true`).
    Layer `l` is consumed once the doorbell reaches `l + 1`. -/
def loopFrom (bell : Nat → Nat) (esc : Nat → Bool) (n maxSpins : Nat) :
    Nat → Nat → Nat → List Nat → Option (List Nat)
  | 0, _, _, _ => none
  | fuel + 1, l, spins, acc =>
    if n ≤ l then some acc.reverse
    else if l + 1 ≤ bell spins then loopFrom bell esc n maxSpins fuel (l + 1) spins (l :: acc)
    else if maxSpins ≤ spins then none
    else if spinBoundary spins && !esc spins then none
    else loopFrom bell esc n maxSpins fuel l (spins + 1) acc

/-- `session_loop`: false for `n_layers <= 0`, else the layers consumed (in order) or none. -/
def sessionLoop (bell : Nat → Nat) (esc : Nat → Bool) (n maxSpins : Nat) : Option (List Nat) :=
  if n = 0 then none else loopFrom bell esc n maxSpins (n + maxSpins + 2) 0 0 []

/-- A successful loop consumes exactly layers l, l+1, …, n-1 after those already consumed. -/
theorem loopFrom_ok (bell : Nat → Nat) (esc : Nat → Bool) (n maxSpins : Nat) :
    ∀ fuel l spins acc ls, loopFrom bell esc n maxSpins fuel l spins acc = some ls →
      ls = acc.reverse ++ List.range' l (n - l) := by
  intro fuel
  induction fuel with
  | zero => intro l spins acc ls h; simp [loopFrom] at h
  | succ f ih =>
    intro l spins acc ls h
    simp only [loopFrom] at h
    split at h
    · next hn => simp at h; subst h; simp [show n - l = 0 by omega]
    · next hn =>
      split at h
      · have := ih _ _ _ _ h
        rw [this, List.reverse_cons, List.append_assoc]
        congr 1
        rw [show n - l = (n - (l + 1)) + 1 by omega, List.range'_succ]
        rfl
      · split at h
        · simp at h
        · split at h
          · simp at h
          · exact ih _ _ _ _ h

theorem sessionLoop_ok (bell : Nat → Nat) (esc : Nat → Bool) (n maxSpins : Nat) (ls : List Nat)
    (h : sessionLoop bell esc n maxSpins = some ls) : ls = List.range n := by
  unfold sessionLoop at h
  split at h
  · simp at h
  · have := loopFrom_ok bell esc n maxSpins _ 0 0 [] ls h
    simpa [List.range_eq_range'] using this

/-- With a silent doorbell no layer is consumed. -/
theorem loopFrom_silent (esc : Nat → Bool) (n maxSpins : Nat) (hn : 0 < n) :
    ∀ fuel spins, loopFrom (fun _ => 0) esc n maxSpins fuel 0 spins [] = none := by
  intro fuel
  induction fuel with
  | zero => intro _; rfl
  | succ f ih =>
    intro spins
    simp only [loopFrom, if_neg (show ¬ n ≤ 0 by omega), if_neg (show ¬ (0 + 1 ≤ 0) by omega)]
    split
    · rfl
    · split
      · rfl
      · exact ih _

theorem sessionLoop_rejects_empty (bell esc m) : sessionLoop bell esc 0 m = none := rfl

example : sessionLoop (fun s => s / 3) (fun _ => true) 4 100 = some [0, 1, 2, 3] := by decide
example : sessionLoop (fun s => s / 3) (fun _ => true) 4 5 = none := by decide
set_option maxRecDepth 100000 in
example : sessionLoop (fun _ => 1) (fun _ => false) 2 5000 = none := by rfl
set_option maxRecDepth 100000 in
example : sessionLoop (fun s => if s < 1500 then 1 else 2) (fun _ => true) 2 5000 = some [0, 1] := by rfl

-- § stage prefixes  (session.cpp stage_diffs, stage_token, session_replay_stage_prefixes)

def prefixDiff : List Int → List Int
  | [a, b, c, d, e] => [a, b - a, c - b, d - c, e - d]
  | _ => []

theorem prefixDiff_total (a b c d e : Int) :
    (prefixDiff [a, b, c, d, e]).foldr (· + ·) 0 = e := by
  simp [prefixDiff] <;> omega

theorem prefixDiff_mixer (a b c d e : Int) :
    ((prefixDiff [a, b, c, d, e]).take 3).foldr (· + ·) 0 = c := by
  simp [prefixDiff] <;> omega

def kSessionPrefixes : Nat := 5

/-- `stage_token`'s guard: 1 ≤ stage_prefix ≤ kSessionPrefixes and that prefix graph captured. -/
def stageTokenOk (captured : Nat → Bool) (k : Int) : Bool :=
  decide (1 ≤ k) && decide (k ≤ kSessionPrefixes) && captured (k - 1).toNat

/-- `session_replay_stage_prefixes` succeeds only if every prefix graph 1..5 is captured. -/
def replayPrefixesOk (captured : Nat → Bool) : Bool := (List.range kSessionPrefixes).all captured

theorem replay_ok_stage_ok (captured : Nat → Bool) (h : replayPrefixesOk captured = true)
    (k : Nat) (h1 : 1 ≤ k) (h5 : k ≤ kSessionPrefixes) : stageTokenOk captured k = true := by
  unfold replayPrefixesOk at h
  rw [List.all_eq_true] at h
  have hk := h (k - 1) (List.mem_range.2 (by unfold kSessionPrefixes at h5 ⊢; omega))
  have e : ((k : Int) - 1).toNat = k - 1 := by omega
  unfold stageTokenOk
  rw [e, hk]
  unfold kSessionPrefixes at h5 ⊢
  simp only [Bool.and_true, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨?_, ?_⟩ <;> omega

theorem stageToken_rejects_zero (c : Nat → Bool) : stageTokenOk c 0 = false := by simp [stageTokenOk]
theorem stageToken_rejects_six (c : Nat → Bool) : stageTokenOk c 6 = false := by simp [stageTokenOk, kSessionPrefixes]


end SessionPort

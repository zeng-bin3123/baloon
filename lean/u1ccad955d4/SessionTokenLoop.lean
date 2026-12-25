/-!
# SessionTokenLoop
Session arena sizing, GDN/QSA state indexing, stage-prefix timing, doorbell loop and the whole-token graph.
Sources: include/baloon/core_session.hpp, src/core/session.cpp
-/
set_option linter.unusedVariables false
set_option maxHeartbeats 400000

namespace SessionPort

-- § arena

def roundUp256 (n : Nat) : Nat := (n + 255) / 256 * 256

theorem roundUp256_covers (n : Nat) : n ≤ roundUp256 n := by
  unfold roundUp256
  have h1 := Nat.div_add_mod (n + 255) 256
  have h2 := Nat.mod_lt (n + 255) (by decide : 0 < 256)
  rw [Nat.mul_comm] at h1; omega

def arenaTotal (rs : List Nat) : Nat := roundUp256 rs.sum + 4096

theorem arenaTotal_ge_parts (rs : List Nat) : rs.sum + 4096 ≤ arenaTotal rs :=
  Nat.add_le_add_right (roundUp256_covers rs.sum) 4096

def qsaArena (nq rope plain : Nat) : Nat := match nq with | 0 => 0 | n + 1 => rope + n * plain

theorem qsaArena_zero : qsaArena 0 r p = 0 := rfl
theorem qsaArena_model : qsaArena 12 r p = r + 11 * p := by simp [qsaArena]; ring

-- § GDN/QSA classification

def qsaTest (l : Nat) : Bool := l % 4 == 3

def gdnCount : Nat → Nat
  | 0 => 0
  | l + 1 => gdnCount l + (if qsaTest l then 0 else 1)

theorem gdnCount_step_gdn (l : Nat) (h : qsaTest l = false) : gdnCount (l + 1) = gdnCount l + 1 := by
  simp [gdnCount, h]

theorem gdnCount_step_qsa (l : Nat) (h : qsaTest l = true) : gdnCount (l + 1) = gdnCount l := by
  simp [gdnCount, h]

theorem gdnCount_nondecreasing : ∀ l, gdnCount l ≤ gdnCount (l + 1) := by
  intro l; simp [gdnCount]; split <;> omega

theorem gdnCount_injective (a b : Nat) (h : a < b) (ha : qsaTest a = false) :
    gdnCount a < gdnCount b := by
  have h1 := gdnCount_step_gdn a ha
  have h2 : gdnCount (a + 1) ≤ gdnCount b := by
    induction b with
    | zero => omega
    | succ n ih =>
      rcases Nat.eq_or_lt_of_le (Nat.lt_succ_iff.mp h) with rfl | hlt
      · exact Nat.le_refl _
      · exact Nat.le_trans (ih hlt) (gdnCount_nondecreasing n)
  omega

theorem gdnCount_48_layers : gdnCount 48 = 36 := by decide

-- § GDN slice

def gdnSlice (S nv C dconv : Nat) : Nat := S * (nv * S) + C * (dconv - 1)
def recBound (base S nv : Nat) : Nat := S * (nv * S) + base

theorem recConvPartition (base S nv C d : Nat) :
    recBound base S nv + C * (d - 1) = base + gdnSlice S nv C d := by
  simp [recBound, gdnSlice]; ring

theorem consecutiveSlices (i F : Nat) : (i + 1) * F = i * F + F := by ring

-- § staging

def headPositions (nH base pos : Nat) : List Nat := List.replicate nH (base + pos)

theorem headPositions_uniform (nH b p : Nat) : ∀ x ∈ headPositions nH b p, x = b + p := by
  intro x hx; simp [headPositions] at hx; exact hx.2

theorem headPositions_count (nH b p : Nat) : (headPositions nH b p).length = nH := by
  simp [headPositions]

theorem headPositions_nonzero (nH b p : Nat) (hn : 0 < nH) (hp : 0 < p) :
    (headPositions nH b p).head? ≠ some b := by
  obtain ⟨k, rfl⟩ : ∃ k, nH = k + 1 := ⟨nH - 1, by omega⟩
  simp [headPositions, List.replicate_succ]; omega

-- § PLE reset

structure PleWindow where
  prev0 : Int
  prev1 : Int
  tok   : Int

def pleNull : PleWindow := { prev0 := -1, prev1 := -1, tok := -1 }
theorem pleNull_fields : pleNull = { prev0 := -1, prev1 := -1, tok := -1 } := rfl

def initResidual (width : Nat) (v : Option Nat) : List Nat := List.replicate width (v.getD 0)

theorem initResidual_uniform (w x : Nat) : ∀ y ∈ initResidual w (some x), y = x := by
  intro y hy; simp [initResidual] at hy; exact hy.2

-- § graph capture

def captureCount (split : Bool) : Nat := if split then 9 else 2

theorem captureCount_nosplit : captureCount false = 2 := rfl
theorem captureCount_split : captureCount true = 9 := rfl

-- § doorbell loop

inductive LoopStep where
  | doPre  (layer : Nat)
  | doRing (layer : Nat)
  | doPool (layer : Nat)
  | doCopy (layer : Nat)
  | doPost (layer : Nat)
  deriving DecidableEq

def ringIdx (l : Nat) : Nat := 1 + 5 * l
def poolIdx (l : Nat) : Nat := 2 + 5 * l
def copyIdx (l : Nat) : Nat := 3 + 5 * l
def postIdx (l : Nat) : Nat := 4 + 5 * l
def priorPre (l : Nat) : Nat := if l ≠ 0 then 5 * l else 0

def stepAt (i : Nat) : LoopStep :=
  if i = 0 then .doPre 0
  else let j := i - 1
    match j % 5 with
    | 0 => .doRing (j / 5)
    | 1 => .doPool (j / 5)
    | 2 => .doCopy (j / 5)
    | 3 => .doPost (j / 5)
    | _ => .doPre  (j / 5 + 1)

theorem stepAt_ring (l : Nat) : stepAt (ringIdx l) = .doRing l := by
  unfold stepAt ringIdx
  rw [if_neg (by omega)]
  have h1 : (1 + 5 * l - 1) % 5 = 0 := by omega
  have h2 : (1 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem stepAt_pool (l : Nat) : stepAt (poolIdx l) = .doPool l := by
  unfold stepAt poolIdx
  rw [if_neg (by omega)]
  have h1 : (2 + 5 * l - 1) % 5 = 1 := by omega
  have h2 : (2 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem stepAt_copy (l : Nat) : stepAt (copyIdx l) = .doCopy l := by
  unfold stepAt copyIdx
  rw [if_neg (by omega)]
  have h1 : (3 + 5 * l - 1) % 5 = 2 := by omega
  have h2 : (3 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem stepAt_post (l : Nat) : stepAt (postIdx l) = .doPost l := by
  unfold stepAt postIdx
  rw [if_neg (by omega)]
  have h1 : (4 + 5 * l - 1) % 5 = 3 := by omega
  have h2 : (4 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem stepAt_pre (l : Nat) : stepAt (priorPre l) = .doPre l := by
  unfold stepAt priorPre
  by_cases hl : l ≠ 0
  · rw [if_pos hl, if_neg (by omega)]
    have h1 : (5 * l - 1) % 5 = 4 := by omega
    have h2 : (5 * l - 1) / 5 + 1 = l := by omega
    simp only [h1, h2]
  · push_neg at hl; subst hl; rfl

theorem ring_after_pre (l : Nat) : priorPre l < ringIdx l := by
  unfold priorPre ringIdx
  split <;> omega

theorem pool_after_ring (l : Nat) : ringIdx l < poolIdx l := by
  unfold ringIdx poolIdx; omega

theorem post_after_copy (l : Nat) : copyIdx l < postIdx l := by
  unfold copyIdx postIdx; omega

theorem next_pre_after_post (l : Nat) : postIdx l < priorPre (l + 1) := by
  unfold postIdx priorPre
  rw [if_pos (Nat.succ_ne_zero l)]
  omega

-- § doorbell protocol

def expectRing (l : Nat) : Nat := l + 1
theorem expectRing_increases (l : Nat) : expectRing l < expectRing (l + 1) := by simp [expectRing]

def missedRing (rang done : Bool) : Option Bool :=
  if rang then some (!done) else if done then none else some false

theorem missedRing_noSignal : missedRing false true = none := rfl

def syncCount (overlap : Bool) (nLayers : Nat) : Nat := if overlap then 1 else nLayers + 1
theorem syncCount_overlap (n : Nat) : syncCount true n = 1 := rfl

def seqTarget (l : Nat) : Nat := l + 1
theorem seqTarget_eq_expect (l : Nat) : seqTarget l = expectRing l := rfl

def bufferMatch (a b : Nat) : Bool := a == b
theorem bufferMatch_neq (a b : Nat) (h : a ≠ b) : bufferMatch a b = false := by
  simp [bufferMatch]; omega

def spinChecks (s : Nat) : Nat := s / 1024
theorem spinChecks_bound (s : Nat) : spinChecks s * 1024 ≤ s := by simp [spinChecks]; omega

def timeLimit (ms : Nat) : Bool := 20000 < ms
theorem timeLimit_safe (t : Nat) (h : t ≤ 20000) : timeLimit t = false := by
  simp [timeLimit]; omega

-- § stage prefixes

def prefixDiff : List Int → List Int
  | [a, b, c, d, e] => [a, b - a, c - b, d - c, e - d]
  | _ => []

theorem prefixDiff_total (a b c d e : Int) :
    (prefixDiff [a, b, c, d, e]).foldr (· + ·) 0 = e := by
  simp [prefixDiff]; omega

theorem prefixDiff_mixer (a b c d e : Int) :
    ((prefixDiff [a, b, c, d, e]).take 3).foldr (· + ·) 0 = c := by
  simp [prefixDiff]; omega

def prefixRestored (k : Nat) : Bool := k > 1
theorem prefixRestored_first : prefixRestored 1 = false := rfl

end SessionPort

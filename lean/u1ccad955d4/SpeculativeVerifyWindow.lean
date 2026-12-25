/-!
# SpeculativeVerifyWindow
Bump allocator, token-group split, stream order, doorbell rings, flag B, plan layout, staging, commit.
Sources: include/baloon/core_verify.hpp, src/core/verify.cpp (core::spec_window::Verifier)
-/
set_option linter.unusedVariables false

namespace VerifyPort

-- § bump allocator  (src/core/verify.cpp, struct Bump)

/-- `(n * sizeof(T) + 255) & ~255`: every request rounded up to a multiple of 256. -/
-- Bump.take rounds `bytes` up by the gap to the next 256-byte boundary.
-- gap(n) = (256 - n%256) % 256: zero when already aligned, 256 - r otherwise.
def padded (n : Nat) : Nat := n + (256 - n % 256) % 256

theorem padded_ge (n : Nat) : n ≤ padded n := by unfold padded; omega
theorem padded_mod (n : Nat) : padded n % 256 = 0 := by
  unfold padded
  have := Nat.mod_lt n (show 0 < 256 by decide)
  omega
theorem padded_lt (n : Nat) : padded n < n + 256 := by
  unfold padded
  have := Nat.mod_lt n (show 0 < 256 by decide)
  omega

/-- `Bump::take`: with a base (the real pass) the pointer `base + used`, with none (the counting pass) a null
pointer; either way `used` advances by the rounded request. -/
def take (base : Option Nat) (used bytes : Nat) : Option Nat × Nat := (base.map (· + used), used + padded bytes)

/-- init's carve: the same sequence of requests, run once to count and once over the arena. -/
def carve (base : Option Nat) : Nat → List Nat → List (Option Nat) × Nat
  | u, [] => ([], u)
  | u, s :: ss => let r := take base u s; let rest := carve base r.2 ss; (r.1 :: rest.1, rest.2)

/-- The offsets the carve hands out. -/
def offsets : Nat → List Nat → List Nat
  | _, [] => []
  | u, s :: ss => u :: offsets (u + padded s) ss

/-- Both passes end at the same `used`: the arena the counting pass sized is exactly what the real pass carves. -/
theorem carve_used_same (b b' : Option Nat) (u : Nat) (ss : List Nat) : (carve b u ss).2 = (carve b' u ss).2 := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp only [carve, take]; exact ih _

/-- The counting pass hands out no pointers. -/
theorem carve_counting_null (u : Nat) (ss : List Nat) : ∀ p ∈ (carve none u ss).1, p = none := by
  induction ss generalizing u with
  | nil => simp [carve]
  | cons s ss ih =>
    intro p hp
    simp only [carve, take, Option.map_none, List.mem_cons] at hp
    rcases hp with h | h
    · exact h
    · exact ih _ p h

/-- The real pass hands out `base + offset` for the offsets the counting pass walked. -/
theorem carve_real (B u : Nat) (ss : List Nat) : (carve (some B) u ss).1 = (offsets u ss).map (fun o => some (B + o)) := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp only [carve, take, offsets, Option.map_some, List.map_cons]; rw [ih]

theorem offsets_length (u : Nat) (ss : List Nat) : (offsets u ss).length = ss.length := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [offsets, ih]

/-- From an aligned start every buffer starts 256-aligned. -/
theorem offsets_aligned (u : Nat) (ss : List Nat) (hu : u % 256 = 0) : ∀ o ∈ offsets u ss, o % 256 = 0 := by
  induction ss generalizing u with
  | nil => simp [offsets]
  | cons s ss ih =>
    intro o ho
    simp only [offsets, List.mem_cons] at ho
    rcases ho with h | h
    · omega
    · exact ih _ (by have := padded_mod s; omega) o h

example : offsets 0 [100, 300, 10] = [0, 256, 768] := by decide
example : (carve none 0 [100, 300, 10]).2 = 1024 := by decide
example : (carve (some 4096) 0 [100, 300, 10]).1 = [some 4096, some 4352, some 4864] := by decide

-- § window size

def windowOk (maxT vMax cMax : Nat) : Prop := 2 ≤ maxT ∧ maxT ≤ vMax ∧ maxT ≤ cMax

theorem windowOk_bound (m a b : Nat) (h : windowOk m a b) : m ≤ min a b := by
  obtain ⟨_, _, _⟩ := h; omega

def verifyOk (T maxT pos0 ctx : Nat) : Prop := 1 ≤ T ∧ T ≤ maxT ∧ pos0 + T ≤ ctx

theorem verifyOk_cell (T m p c t : Nat) (h : verifyOk T m p c) (ht : t < T) : p + t < c := by
  obtain ⟨_, _, _⟩ := h; omega

-- § split window groups

def winBegin (T g : Nat) : Nat := if g ≠ 0 then (T + 1) / 2 else 0
def winEnd (G T g : Nat) : Nat := if g ≠ 0 then T else (if G ≠ 2 then T else (T + 1) / 2)

theorem groups_cover (T : Nat) :
    winBegin T 0 = 0 ∧ winEnd 2 T 0 = winBegin T 1 ∧ winEnd 2 T 1 = T := by
  simp [winBegin, winEnd]

theorem groups_exhaust (T : Nat) :
    (winEnd 2 T 0 - winBegin T 0) + (winEnd 2 T 1 - winBegin T 1) = T := by
  simp [winBegin, winEnd] <;> omega

theorem groups_balanced (T : Nat) (h : 2 ≤ T) :
    winEnd 2 T 1 - winBegin T 1 ≤ winEnd 2 T 0 - winBegin T 0 ∧
    1 ≤ winEnd 2 T 1 - winBegin T 1 := by
  simp [winBegin, winEnd] <;> omega

theorem singleGroup (T : Nat) : winBegin T 0 = 0 ∧ winEnd 1 T 0 = T := by
  simp [winBegin, winEnd]

-- § stream order (G*(l-1)+g form)

def prePos (G l g : Nat) : Nat := if l = 0 then g else G + 2 * (G * (l - 1) + g) + 1
def postPos (G l g : Nat) : Nat := G + 2 * (G * l + g)

theorem pre_lt_post (G l g : Nat) (hg : g < G) : prePos G l g < postPos G l g := by
  unfold prePos postPos
  cases l with
  | zero => simp <;> omega
  | succ n =>
    simp only [if_neg (Nat.succ_ne_zero n), Nat.succ_sub_one]
    have hmul : G * (n + 1) = G * n + G := Nat.mul_succ G n
    omega

theorem post_lt_nextPre (G l g : Nat) : postPos G l g < prePos G (l + 1) g := by
  unfold prePos postPos
  rw [if_neg (Nat.succ_ne_zero l), Nat.succ_sub_one]
  omega

theorem groupA_before_groupB (G l : Nat) (hG : 2 ≤ G) : prePos G l 0 < prePos G l 1 := by
  unfold prePos; split <;> omega

theorem interleaved (l : Nat) :
    postPos 2 l 0 < prePos 2 (l + 1) 0 ∧
    prePos 2 (l + 1) 0 < postPos 2 l 1 ∧
    postPos 2 l 1 < prePos 2 (l + 1) 1 := by
  unfold prePos postPos
  simp only [Nat.add_one_ne_zero, if_false, Nat.add_sub_cancel]
  omega

theorem postPre_disjoint (G l g l' g' : Nat) (hl : 0 < l') :
    postPos G l g ≠ prePos G l' g' := by
  unfold prePos postPos
  rw [if_neg (Nat.pos_iff_ne_zero.mp hl)]
  omega

-- § ring numbering  (window_verifier.hpp winv::ring_of, ring_of_k, layer_of, group_of)

/-- `ring_of(layer, grp, G)` = `layer * G + grp + 1`. -/
def ringOf (layer grp G : Nat) : Nat := layer * G + grp + 1
/-- `ring_of_k(k)` = `k + 1`. -/
def ringOfK (k : Nat) : Nat := k + 1
/-- `layer_of(k, G)` = `k / G`. -/
def winvLayerOf (k G : Nat) : Nat := k / G
/-- `group_of(k, G)` = `k % G`. -/
def winvGroupOf (k G : Nat) : Nat := k % G

/-- The two ring formulas agree: publish_plan (ring_of) and run (ring_of_k) raise the same value. -/
theorem ringOf_eq_ringOfK (k G : Nat) : ringOf (winvLayerOf k G) (winvGroupOf k G) G = ringOfK k := by
  unfold ringOf ringOfK winvLayerOf winvGroupOf
  have := Nat.div_add_mod k G
  rw [Nat.mul_comm] at this; omega

theorem ringOf_pos (l g G : Nat) : 0 < ringOf l g G := by unfold ringOf; omega
theorem ringOf_group_order (l g G : Nat) : ringOf l g G < ringOf l (g + 1) G := by unfold ringOf; omega
theorem ringOf_layer_order (l g G : Nat) (h : g < G) : ringOf l g G < ringOf (l + 1) 0 G := by
  unfold ringOf; rw [Nat.succ_mul]; omega
theorem groupOf_valid (k G : Nat) (hG : 0 < G) : winvGroupOf k G < G := Nat.mod_lt _ hG

-- § capture schedule  (verify.cpp Verifier::capture)

structure Step where
  layer : Nat
  group : Nat
  ring  : Nat
  deriving DecidableEq, Repr

/-- One captured step: Step{layer_of(k), group_of(k), ring_of_k(k)} (row range filled by run). -/
def stepOf (G k : Nat) : Step := { layer := winvLayerOf k G, group := winvGroupOf k G, ring := ringOfK k }

/-- capture(): the steps for k = 0 … n_layers * groups - 1. -/
def schedule (nLayers G : Nat) : List Step := (List.range (nLayers * G)).map (stepOf G)

theorem schedule_length (L G : Nat) : (schedule L G).length = L * G := by simp [schedule]

theorem schedule_ring (L G k : Nat) (h : k < L * G) :
    ((schedule L G)[k]?).map Step.ring = some (k + 1) := by
  simp [schedule, h, stepOf, ringOfK]

theorem schedule_layer_valid (L G k : Nat) (h : k < L * G) (hG : 0 < G) :
    ((schedule L G)[k]?).map Step.layer = some (k / G) ∧ k / G < L := by
  refine ⟨by simp [schedule, h, stepOf, winvLayerOf], ?_⟩
  exact (Nat.div_lt_iff_lt_mul hG).2 h

-- § monotone flag  (verify.cpp Verifier::raise_flag)

/-- raise_flag(v): the CAS loop stores v only while the flag is below it. -/
def raiseFlag (cur v : Nat) : Nat := if cur < v then v else cur

theorem raiseFlag_ge_old (c v : Nat) : c ≤ raiseFlag c v := by unfold raiseFlag; split <;> omega
theorem raiseFlag_ge_new (c v : Nat) : v ≤ raiseFlag c v := by unfold raiseFlag; split <;> omega
theorem raiseFlag_stale (c v : Nat) (h : v ≤ c) : raiseFlag c v = c := by unfold raiseFlag; split <;> omega

/-- The flag after run(): every step raises its ring in schedule order. -/
def flagAfterRun (start : Nat) (steps : List Step) : Nat := steps.foldl (fun f s => raiseFlag f s.ring) start

theorem flagAfterRun_ge (start : Nat) (steps : List Step) : start ≤ flagAfterRun start steps := by
  induction steps generalizing start with
  | nil => exact Nat.le_refl _
  | cons s ss ih => exact Nat.le_trans (raiseFlag_ge_old _ _) (ih _)

/-- After record_window (flag 0) and run(), the flag equals the last ring, n_layers * groups. -/
theorem flag_after_full_run (L G : Nat) : flagAfterRun 0 (schedule L G) = L * G := by
  unfold flagAfterRun schedule
  generalize L * G = K
  -- entering step m the flag is m (the previous step raised ring m)
  have key : ∀ n m, K - m = n →
      ((List.range' m n).map (stepOf G)).foldl (fun f s => raiseFlag f s.ring) m = max m K := by
    intro n
    induction n with
    | zero => intro m h; simp <;> omega
    | succ n ih =>
      intro m h
      rw [List.range'_succ, List.map_cons, List.foldl_cons]
      have r : raiseFlag m (stepOf G m).ring = m + 1 := by
        unfold raiseFlag stepOf ringOfK; simp
      rw [r, ih (m + 1) (by omega)]
      omega
  have := key K 0 (by omega)
  simpa [List.range_eq_range'] using this

-- § plan buffer layout

def planI32Count (cap : Nat) : Nat := 3 * cap + cap + 1 + 4
def ptrStart (cap : Nat) : Nat := (planI32Count cap + 1) / 2 * 2
def planSize (cap : Nat) : Nat := ptrStart cap + 4 * cap + (cap + 1) + 1

theorem ptrStart_even (cap : Nat) : ptrStart cap % 2 = 0 := by unfold ptrStart; omega
theorem ptrStart_range (cap : Nat) :
    planI32Count cap ≤ ptrStart cap ∧ ptrStart cap ≤ planI32Count cap + 1 := by
  unfold ptrStart; omega
theorem u64_layout (cap : Nat) :
    ptrStart cap + 2 * cap + 2 * cap = ptrStart cap + 4 * cap ∧
    ptrStart cap + 4 * cap + (cap + 1) < planSize cap := by unfold planSize; omega
theorem planSlot_nonoverlap (cap g : Nat) :
    g * planSize cap + planSize cap ≤ (g + 1) * planSize cap :=
  Nat.le_of_eq (Nat.succ_mul g (planSize cap)).symm

-- § window record  (verify.cpp Verifier::record_window)

structure WindowState where
  T : Nat
  fetches : Nat
  staged : Nat
  flag : Nat
  deriving DecidableEq, Repr

/-- record_window: rejects T = 0, T > max_t or an uninitialised verifier; otherwise keeps T and
    resets the fetch count, staged bytes and the flag to 0. -/
def recordWindow (inited : Bool) (maxT T : Nat) (st : WindowState) : Option WindowState :=
  if inited && decide (1 ≤ T) && decide (T ≤ maxT) then
    some { st with T := T, fetches := 0, staged := 0, flag := 0 }
  else none

theorem recordWindow_resets (i : Bool) (m T : Nat) (st st' : WindowState)
    (h : recordWindow i m T st = some st') : st'.fetches = 0 ∧ st'.staged = 0 ∧ st'.flag = 0 ∧ st'.T = T := by
  unfold recordWindow at h; split at h
  · simp at h; subst h; exact ⟨rfl, rfl, rfl, rfl⟩
  · simp at h

theorem recordWindow_bounds (i : Bool) (m T : Nat) (st st' : WindowState)
    (h : recordWindow i m T st = some st') : 1 ≤ T ∧ T ≤ m ∧ i = true := by
  unfold recordWindow at h; split at h
  · next hc =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
    exact ⟨hc.1.2, hc.2, hc.1.1⟩
  · simp at h

theorem recordWindow_rejects_empty (i : Bool) (m : Nat) (st : WindowState) : recordWindow i m 0 st = none := by
  simp [recordWindow]


-- § staging

def stagingHalf (G S : Nat) : Nat := if G ≠ 2 then S else S / 2

theorem stagingHalf_fits (G S g : Nat) (hG : G = 1 ∨ G = 2) (hg : g < G) :
    g * stagingHalf G S + stagingHalf G S ≤ S := by
  rcases hG with rfl | rfl
  · -- G=1: stagingHalf 1 S = S, g < 1 so g = 0
    have hg0 : g = 0 := by omega
    simp [stagingHalf, hg0]
  · -- G=2: stagingHalf 2 S = S/2, g ∈ {0,1}
    simp only [stagingHalf, show (2:Nat) ≠ 2 ↔ False from ⟨absurd rfl, False.elim⟩, if_false]
    rcases (by omega : g = 0 ∨ g = 1) with rfl | rfl
    · simp <;> exact Nat.div_le_self S 2
    · have := Nat.div_add_mod S 2; omega

-- § commit vector

def acceptVec (nk pos0 maxT : Nat) : List Int :=
  [(nk : Int), (nk : Int) - 1] ++
  (List.range maxT).map (fun t => if t < nk then ((pos0 + t : Nat) : Int) else -1)

theorem acceptVec_len (nk p m : Nat) : (acceptVec nk p m).length = 2 + m := by
  simp [acceptVec] <;> omega

theorem acceptVec_kept (nk p m t : Nat) (ht : t < m) (hn : t < nk) :
    (acceptVec nk p m)[t + 2]'(by rw [acceptVec_len]; omega) = ((p + t : Nat) : Int) := by
  simp [acceptVec, hn]

theorem acceptVec_reject (nk p m t : Nat) (ht : t < m) (hn : nk ≤ t) :
    (acceptVec nk p m)[t + 2]'(by rw [acceptVec_len]; omega) = -1 := by
  simp [acceptVec] <;> omega

theorem acceptVec_lastIdx (nk p m : Nat) :
    (acceptVec nk p m)[1]'(by rw [acceptVec_len]; omega) = (nk : Int) - 1 := by
  simp [acceptVec]

def keepOk (nk lastT : Nat) : Prop := 1 ≤ nk ∧ nk ≤ lastT

theorem keepOk_bound (n T : Nat) (h : keepOk n T) : n - 1 < T := by
  obtain ⟨_, _⟩ := h; omega

-- § PLE history

def histStep (tok : Int) (pr : Int × Int) : Int × Int := (pr.2, tok)

theorem hist_commit (xs : List Int) (x y : Int) (p : Int × Int) :
    (xs ++ [x, y]).foldl (fun acc t => histStep t acc) p = (x, y) := by
  simp [List.foldl_append, histStep]

theorem hist_single (p : Int × Int) (y : Int) :
    [y].foldl (fun acc t => histStep t acc) p = (p.2, y) := rfl

end VerifyPort

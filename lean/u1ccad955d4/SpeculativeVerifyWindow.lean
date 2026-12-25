/-!
# SpeculativeVerifyWindow
Bump allocator, token-group split, stream order, doorbell rings, flag B, plan layout, staging, commit.
Sources: include/baloon/core_verify.hpp, src/core/verify.cpp
-/
set_option linter.unusedVariables false

namespace VerifyPort

-- § bump allocator

def pad256 (x : Nat) : Nat := (x + 255) / 256 * 256

theorem pad256_ge (x : Nat) : x ≤ pad256 x := by
  unfold pad256
  have h1 := Nat.div_add_mod (x + 255) 256
  have h2 := Nat.mod_lt (x + 255) (by decide : 0 < 256)
  rw [Nat.mul_comm] at h1; omega

theorem pad256_aligned (x : Nat) : pad256 x % 256 = 0 := by unfold pad256; omega
theorem pad256_tight (x : Nat) : pad256 x < x + 256 := by unfold pad256; omega

def carveAt : Nat → List Nat → List Nat
  | _, [] => []
  | c, s :: ss => c :: carveAt (c + pad256 s) ss

def carveTotal : Nat → List Nat → Nat
  | c, [] => c
  | c, s :: ss => carveTotal (c + pad256 s) ss

theorem carveAt_len (c : Nat) (ss : List Nat) : (carveAt c ss).length = ss.length := by
  induction ss generalizing c with
  | nil => rfl
  | cons _ _ ih => simp [carveAt, ih]

theorem carveTotal_ge (c : Nat) (ss : List Nat) : c + ss.sum ≤ carveTotal c ss := by
  induction ss generalizing c with
  | nil => simp [carveTotal]
  | cons s ss ih =>
    simp only [carveTotal, List.sum_cons]
    have := ih (c + pad256 s); have := pad256_ge s; omega

theorem carveTotal_aligned (c : Nat) (ss : List Nat) (hc : c % 256 = 0) :
    carveTotal c ss % 256 = 0 := by
  induction ss generalizing c with
  | nil => simp [carveTotal]
  | cons s ss ih =>
    simp only [carveTotal]
    exact ih _ (by have := pad256_aligned s; omega)

theorem carve_shift (base c : Nat) (ss : List Nat) :
    carveAt (base + c) ss = (carveAt c ss).map (base + ·) := by
  induction ss generalizing c with
  | nil => rfl
  | cons s ss ih => simp [carveAt, Nat.add_assoc, ← ih]

theorem carveAt_in_arena (c : Nat) (ss : List Nat) :
    ∀ o ∈ carveAt c ss, c ≤ o ∧ o ≤ carveTotal c ss := by
  induction ss generalizing c with
  | nil => simp [carveAt]
  | cons s ss ih =>
    intro o ho
    simp only [carveAt, List.mem_cons] at ho
    rcases ho with rfl | ho
    · refine ⟨le_refl c, ?_⟩
      have h := carveTotal_ge (c + pad256 s) ss
      simp only [carveTotal]
      omega
    · have hih := ih (c + pad256 s) o ho
      refine ⟨?_, ?_⟩
      · have := pad256_ge s; omega
      · simp only [carveTotal]; exact hih.2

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
  simp [winBegin, winEnd]; omega

theorem groups_balanced (T : Nat) (h : 2 ≤ T) :
    winEnd 2 T 1 - winBegin T 1 ≤ winEnd 2 T 0 - winBegin T 0 ∧
    1 ≤ winEnd 2 T 1 - winBegin T 1 := by
  simp [winBegin, winEnd]; omega

theorem singleGroup (T : Nat) : winBegin T 0 = 0 ∧ winEnd 1 T 0 = T := by
  simp [winBegin, winEnd]

-- § stream order (G*(l-1)+g form)

def prePos (G l g : Nat) : Nat := if l = 0 then g else G + 2 * (G * (l - 1) + g) + 1
def postPos (G l g : Nat) : Nat := G + 2 * (G * l + g)

theorem pre_lt_post (G l g : Nat) (hg : g < G) : prePos G l g < postPos G l g := by
  unfold prePos postPos
  cases l with
  | zero => simp; omega
  | succ n =>
    simp only [if_neg (Nat.succ_ne_zero n), Nat.succ_sub_one]
    have hmul : G * (n + 1) = G * n + G := by ring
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
  rw [if_neg (Nat.succ_ne_zero l), Nat.succ_sub_one]
  omega

theorem postPre_disjoint (G l g l' g' : Nat) (hl : 0 < l') :
    postPos G l g ≠ prePos G l' g' := by
  unfold prePos postPos
  rw [if_neg (Nat.pos_iff_ne_zero.mp hl)]
  omega

-- § doorbell

def ringVal (G l g : Nat) : Nat := g + 1 + l * G

theorem ringVal_nonzero (G l g : Nat) : 1 ≤ ringVal G l g := by simp [ringVal]; omega
theorem ringVal_group_order (G l g : Nat) (h : g + 1 < G) :
    ringVal G l g < ringVal G l (g + 1) := by simp [ringVal]; omega
theorem ringVal_layer_order (G l g : Nat) (h : g < G) :
    ringVal G l g < ringVal G (l + 1) 0 := by simp [ringVal, Nat.succ_mul]; omega

def iterLayer (G k : Nat) : Nat := k / G
def iterGroup (G k : Nat) : Nat := k % G

theorem iter_matches_ringVal (G k : Nat) (hG : 0 < G) :
    ringVal G (iterLayer G k) (iterGroup G k) = k + 1 := by
  simp [ringVal, iterLayer, iterGroup]
  have := Nat.div_add_mod k G; rw [Nat.mul_comm]; omega

theorem iterGroup_valid (G k : Nat) (hG : 0 < G) : iterGroup G k < G := Nat.mod_lt _ hG

theorem iter_last (G L : Nat) (hG : 0 < G) (hL : 0 < L) :
    iterLayer G (L * G - 1) = L - 1 := by
  simp only [iterLayer]
  cases L with
  | zero => omega
  | succ L =>
    rw [Nat.succ_mul]
    have h : L * G + G - 1 = (G - 1) + G * L := by rw [Nat.mul_comm]; omega
    rw [h, Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt (by omega)]; omega

-- § monotone flag

def flagMax (cur v : Nat) : Nat := max cur v

theorem flagMax_ge_old (c v : Nat) : c ≤ flagMax c v := Nat.le_max_left _ _
theorem flagMax_ge_new (c v : Nat) : v ≤ flagMax c v := Nat.le_max_right _ _
theorem flagMax_idempotent (c v w : Nat) (h : v ≤ w) :
    flagMax (flagMax c w) v = flagMax c w := by simp [flagMax]; omega
theorem flagMax_commutative (c v w : Nat) :
    flagMax (flagMax c v) w = flagMax (flagMax c w) v := by simp [flagMax]; omega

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
    g * planSize cap + planSize cap ≤ (g + 1) * planSize cap := by rw [Nat.succ_mul]

def zeroCounts : List Nat := [0, 0, 0]
theorem zeroCounts_sum : zeroCounts.sum = 0 := rfl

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
    · simp; exact Nat.div_le_self S 2
    · have := Nat.div_add_mod S 2; omega

-- § commit vector

def acceptVec (nk pos0 maxT : Nat) : List Int :=
  [(nk : Int), (nk : Int) - 1] ++
  (List.range maxT).map (fun t => if t < nk then ((pos0 + t : Nat) : Int) else -1)

theorem acceptVec_len (nk p m : Nat) : (acceptVec nk p m).length = 2 + m := by
  simp [acceptVec]; omega

theorem acceptVec_kept (nk p m t : Nat) (ht : t < m) (hn : t < nk) :
    (acceptVec nk p m)[t + 2]'(by rw [acceptVec_len]; omega) = ((p + t : Nat) : Int) := by
  simp [acceptVec, hn]

theorem acceptVec_reject (nk p m t : Nat) (ht : t < m) (hn : nk ≤ t) :
    (acceptVec nk p m)[t + 2]'(by rw [acceptVec_len]; omega) = -1 := by
  simp [acceptVec]; omega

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

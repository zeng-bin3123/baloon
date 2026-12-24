/-!
# GroupedExpertTier
Port of include/ref/kernels/s2_expert_grouped.hpp — GPU resident expert evaluation.
Grouped launch, device-side hit selection, scatter/merge, activation scale, multi-token.
-/
set_option linter.unusedVariables false

namespace GrpExpert

-- Motivation arithmetic
theorem cpuPoolMs : 66360 / 40 = 1659 := by native_decide
theorem exposedPct : 100 * (19035 - 1055) / 19035 = 94 := by native_decide
theorem perExpertLaunches : 5 * 645 * 48 / 100 = 1548 := by native_decide
theorem perExpertUs : 1548 * 36 / 10000 = 5 ∧ 1548 * 36 = 55728 := by omega
theorem grpLaunches : 4 * 48 = 192 ∧ 192 < 1548 := by omega
theorem allResRare : 456 < 10000 / 20 := by omega

-- Scratch bytes: gate/up floats + Q8_0 staging.
def scratchSz (nh nf : Nat) : Nat := nh * 2 * nf * 4 + nh * (nf / 32) * 34

-- 10 hits × 640 FF.
theorem scratchVal : scratchSz 10 640 = 58000 := by rfl
-- Monotone in hits.
theorem scratchMono (a b f : Nat) (h : a ≤ b) : scratchSz a f ≤ scratchSz b f := by
  simp only [scratchSz]
  have : a * 2 * f * 4 ≤ b * 2 * f * 4 := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h))
  have : a * (f / 32) * 34 ≤ b * (f / 32) * 34 := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)
  omega

-- Blob address.
def blobAt (base stride slot : Nat) : Nat := base + slot * stride

-- Slots don't overlap.
theorem blobsDisjoint (base st s t : Nat) (h : s < t) : blobAt base st s + st ≤ blobAt base st t := by
  simp only [blobAt]; have : (s + 1) * st ≤ t * st := Nat.mul_le_mul_right _ h
  rw [Nat.add_mul, Nat.one_mul] at this; omega

-- Gate/up interleave: row 2r = gate, 2r+1 = up.
def guIdx (r : Nat) (isUp : Bool) : Nat := 2 * r + (if isUp then 1 else 0)

theorem guPair (r : Nat) : guIdx r true = guIdx r false + 1 ∧ guIdx r false = 2 * r := by
  simp [guIdx]

-- Output rows.
abbrev RowBuf := Nat → (Nat → Int)

-- Scatter: hits overwrite rows at their dst index.
def scatterHits (E : Nat → Nat → Int) : List (Nat × Nat) → RowBuf → RowBuf
  | [], buf => buf
  | (s, d) :: rest, buf => fun r => if r = d then E s else scatterHits E rest buf r

-- Hit lands on its dst row (destinations nodup).
theorem scatter_lands (E : Nat → Nat → Int) (hs : List (Nat × Nat)) (buf : RowBuf) (s d : Nat)
    (hm : (s, d) ∈ hs) (hu : (hs.map Prod.snd).Nodup) : scatterHits E hs buf d = E s := by
  induction hs with
  | nil => cases hm
  | cons p ps ih =>
    obtain ⟨s', d'⟩ := p
    simp only [List.map_cons, List.nodup_cons] at hu
    simp only [scatterHits]
    rcases List.mem_cons.mp hm with e | hmem
    · have ⟨h1, h2⟩ := Prod.mk.inj e; subst h1; subst h2; simp
    · have hne : d ≠ d' := by
        intro hd; subst hd; exact hu.1 (List.mem_map.mpr ⟨(s, d), hmem, rfl⟩)
      simp only [hne, ite_false]; exact ih hmem hu.2

-- Miss rows pass through.
theorem scatter_pass (E : Nat → Nat → Int) (hs : List (Nat × Nat)) (buf : RowBuf) (r : Nat)
    (h : r ∉ hs.map Prod.snd) : scatterHits E hs buf r = buf r := by
  induction hs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨s', d'⟩ := p
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [scatterHits, h.1, ite_false]; exact ih h.2

-- CPU + GPU merge: every routed row gets the correct expert output.
theorem merge_correct (E : Nat → Nat → Int) (ids : Nat → Nat) (hs : List (Nat × Nat)) (cpu : RowBuf) (r : Nat)
    (hcpu : r ∉ hs.map Prod.snd → cpu r = E (ids r))
    (hhit : ∀ s d, (s, d) ∈ hs → E s = E (ids d)) (hu : (hs.map Prod.snd).Nodup) :
    scatterHits E hs cpu r = E (ids r) := by
  by_cases hm : r ∈ hs.map Prod.snd
  · obtain ⟨⟨s, d⟩, hp, hd⟩ := List.mem_map.mp hm
    simp only at hd; subst hd
    rw [scatter_lands E hs cpu s d hp hu, hhit s d hp]
  · rw [scatter_pass E hs cpu r hm, hcpu hm]

-- Sequential placement is wrong.
theorem seqWrong : scatterHits (fun s _ => (s : Int)) [(7, 0)] (fun _ _ => 0) 3 0 ≠ (7 : Int) := by
  native_decide

-- Activation scale: fp32 scale replaces fp16 d when present.
def actSc (dF16 : Int) (xSc : Option Int) : Int := xSc.getD dF16

theorem nullScaleId (d : Int) : actSc d none = d := by rfl
theorem scaleReplace (d s : Int) : actSc d (some s) = s := by rfl
-- Hit = miss when fp32 scale is passed.
theorem hitEqMiss (dF16 cpuSc q : Int) : q * actSc dF16 (some cpuSc) = q * cpuSc := by rfl
-- Without it they can differ.
theorem fp16Gap (q d s : Int) (hq : q ≠ 0) (hds : d ≠ s) : q * actSc d none ≠ q * s := by
  simp only [actSc, Option.getD]; intro h; exact hds (Int.eq_of_mul_eq_mul_left hq h)

-- Device-side hit selection: entries whose expert is resident.
def selectHits (ids : Nat → Nat) (resRow : Nat → Int) (k : Nat) : List (Nat × Nat) :=
  ((List.range k).filter fun i => decide (resRow (ids i) ≥ 0)).map
    fun i => ((resRow (ids i)).toNat, i)

-- Count ≤ k.
theorem hitCntLe (ids : Nat → Nat) (res : Nat → Int) (k : Nat) :
    (selectHits ids res k).length ≤ k := by
  simp only [selectHits, List.length_map]
  exact (List.length_filter_le _ _).trans (Nat.le_of_eq List.length_range)

-- Slot matches resident row.
theorem hitSlotRes (ids : Nat → Nat) (res : Nat → Int) (k s d : Nat)
    (h : (s, d) ∈ selectHits ids res k) : (s : Int) = res (ids d) ∧ d < k := by
  simp only [selectHits, List.mem_map, List.mem_filter, List.mem_range,
    decide_eq_true_eq] at h
  obtain ⟨i, ⟨hi, hr⟩, e⟩ := h
  simp only [Prod.mk.injEq] at e; obtain ⟨e1, e2⟩ := e; subst e2
  exact ⟨by omega, hi⟩

-- Destinations are nodup.
theorem hitDstNodup (ids : Nat → Nat) (res : Nat → Int) (k : Nat) :
    ((selectHits ids res k).map Prod.snd).Nodup := by
  unfold selectHits; rw [List.map_map]
  have : Prod.snd ∘ (fun i => ((res (ids i)).toNat, i)) = id := by ext; simp
  rw [this, List.map_id]
  exact List.Nodup.filter _ List.nodup_range

-- Non-resident experts are excluded.
theorem missExcluded (ids : Nat → Nat) (res : Nat → Int) (k d : Nat) (h : res (ids d) < 0) :
    d ∉ (selectHits ids res k).map Prod.snd := by
  simp only [selectHits, List.map_map, List.mem_map, List.mem_filter, List.mem_range,
    decide_eq_true_eq]
  rintro ⟨i, ⟨_, hr⟩, e⟩
  have : (Prod.snd ∘ fun i => ((res (ids i)).toNat, i)) i = d := e
  simp at this; subst this; omega

-- Hit add: add hit rows where CPU left zeros.
def addHits (parts hitOut : RowBuf) (dsts : List Nat) : RowBuf :=
  fun r => if r ∈ dsts then (fun d => parts r d + hitOut r d) else parts r

theorem addExact (parts hitOut : RowBuf) (dsts : List Nat) (r d : Nat)
    (hr : r ∈ dsts) (hz : parts r d = 0) : addHits parts hitOut dsts r d = hitOut r d := by
  simp [addHits, hr, hz]

theorem addMiss (parts hitOut : RowBuf) (dsts : List Nat) (r : Nat) (hr : r ∉ dsts) :
    addHits parts hitOut dsts r = parts r := by simp [addHits, hr]

-- Multi-token: entry dst reads token dst / k_per_token.
def tokenOf (dst kpt : Nat) : Nat := dst / kpt

theorem tokMap10 : (List.range 20).map (tokenOf · 10) = List.replicate 10 0 ++ List.replicate 10 1 := by
  native_decide
theorem verifyEntryCap : 8 * 10 ≤ 128 := by omega

-- Group dedup: distinct expert ids.
def dedup : List Nat → List Nat
  | [] => []
  | i :: is => if i ∈ dedup is then dedup is else i :: dedup is

theorem dedupNodup (ids : List Nat) : (dedup ids).Nodup := by
  induction ids with
  | nil => exact List.nodup_nil
  | cons i is ih => simp only [dedup]; split <;> [exact ih; exact List.nodup_cons.mpr ⟨‹_›, ih⟩]

theorem dedupCover (ids : List Nat) (i : Nat) (h : i ∈ ids) : i ∈ dedup ids := by
  induction ids with
  | nil => cases h
  | cons j js ih =>
    simp only [dedup]; rcases List.mem_cons.mp h with rfl | e
    · split <;> simp_all
    · split <;> simp [ih e]

theorem dedupLe (ids : List Nat) : (dedup ids).length ≤ ids.length := by
  induction ids with
  | nil => simp [dedup]
  | cons i is ih => simp only [dedup]; split <;> simp <;> omega

theorem sharedGroup : dedup [3, 5, 3, 7] = [5, 3, 7] := by native_decide
-- MTP: slot = expert id.
theorem mtpAddr (base blob id : Nat) : blobAt base blob id = base + id * blob := by rfl

-- Trace layout: all gates before all ups.
def trIdx (nh ff h j : Nat) (up : Bool) : Nat := (if up then nh * ff else 0) + h * ff + j

theorem trGatesFirst (n ff h j h' j' : Nat) (hh : h < n) (hj : j < ff) :
    trIdx n ff h j false < trIdx n ff h' j' true := by
  simp only [trIdx, Bool.false_eq_true, ite_false, ite_true, Nat.zero_add]
  have : h * ff + j < n * ff := by
    have : (h + 1) * ff ≤ n * ff := Nat.mul_le_mul_right _ hh
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  omega

end GrpExpert

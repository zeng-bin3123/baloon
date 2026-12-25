/-! VRAM-resident expert cache (R4): slot arena, (layer,expert)→slot residency table, never-evicting
    admission with global or per-layer slot ranges, uniform/sized slots, fill/verify byte checks.
    Formalizes include/ref/core/expert_cache.hpp semantics. -/
namespace Baloon.ExpertSlotCache

section Measurements
theorem totalPairs : 48 * 512 = 24576 := by decide
theorem drainBandwidth : 40 * 162 ≤ 6636 ∧ 6636 ≤ 41 * 162 := by decide
theorem cpuExposure : 94 * 19035 ≤ (19035 - 1055) * 100 ∧ (19035 - 1055) * 100 < 95 * 19035 := by decide
theorem kfoldInterval : 6110 ≤ 6447 ∧ 6447 ≤ 6750 := by decide
theorem sampleOrdering : 6447 < 6573 ∧ 4720 < 6447 := by decide
theorem vramBudget : 5413 ≤ 6414 ∧ 6414 - 5413 = 1001 := by decide
theorem slotStorage : 4105 * 1382400 / 1048576 = 5411 ∧ 5411 ≤ 5413 := by decide
theorem layerHitPct : 455 ≤ 456 ∧ 456 < 465 := by decide
theorem profileVsCompulsory : 4864 < 6447 := by decide
theorem globalHitRate : 2965 * 60000 ≤ 1781 * 100000 ∧ 1781 * 100000 < 2975 * 60000 := by decide
theorem globalFillLayers : (256 + 9) / 10 = 26 := by decide
theorem perLayerVsGlobal : 297 < 2140 ∧ 2140 < 7040 := by decide
end Measurements

section ResidencyTable
def absent : Int := -1
theorem absent_val : absent = -1 := rfl

structure SlotCache where
  capacity : Nat
  layers   : Nat
  experts  : Nat
  table    : Nat → Nat → Int
  cursor   : Nat
  layered  : Bool
  layerCur : Nat → Nat
  count    : Nat

def lookup (c : SlotCache) (l e : Int) : Int :=
  if 0 ≤ l ∧ l < c.layers ∧ 0 ≤ e ∧ e < c.experts then c.table l.toNat e.toNat else absent

theorem lookup_oob_layer (c : SlotCache) (l e : Int) (h : l < 0 ∨ (c.layers : Int) ≤ l) :
    lookup c l e = absent := by unfold lookup; split <;> [rename_i h'; omega; rfl]

theorem lookup_oob_expert (c : SlotCache) (l e : Int) (h : e < 0 ∨ (c.experts : Int) ≤ e) :
    lookup c l e = absent := by unfold lookup; split <;> [rename_i h'; omega; rfl]

theorem lookup_valid (c : SlotCache) (l e : Nat) (hl : l < c.layers) (he : e < c.experts) :
    lookup c l e = c.table l e := by unfold lookup; rw [if_pos (by omega)]; simp

def residentCount (c : SlotCache) : Nat := if c.layered then c.count else c.cursor

theorem residentCount_global (c : SlotCache) (h : c.layered = false) :
    residentCount c = c.cursor := by simp [residentCount, h]
end ResidencyTable

section GlobalAdmission
def admitOne (c : SlotCache) (l e : Nat) : Int × SlotCache :=
  if l < c.layers ∧ e < c.experts then
    if c.cursor < c.capacity then
      ((c.cursor : Int),
        { c with table := fun l' e' => if l' = l ∧ e' = e then (c.cursor : Int) else c.table l' e',
                 cursor := c.cursor + 1 })
    else (absent, c)
  else (absent, c)

theorem admitOne_full (c : SlotCache) (l e : Nat) (hf : c.capacity ≤ c.cursor) :
    admitOne c l e = (absent, c) := by
  unfold admitOne; split <;> [rw [if_neg (by omega)]; rfl]

theorem admitOne_stable (c : SlotCache) (l e l' e' : Nat) (hne : ¬(l' = l ∧ e' = e)) :
    (admitOne c l e).2.table l' e' = c.table l' e' := by
  unfold admitOne; split <;> [split <;> [simp only [if_neg hne]; rfl]; rfl]

structure WellFormed (c : SlotCache) : Prop where
  cursorBound : c.cursor ≤ c.capacity
  entries : ∀ l e, c.table l e = -1 ∨ (0 ≤ c.table l e ∧ c.table l e < c.cursor)

theorem emptyWF (c : SlotCache) (h0 : c.cursor = 0) (hr : ∀ l e, c.table l e = -1) : WellFormed c :=
  ⟨by omega, fun l e => Or.inl (hr l e)⟩

theorem admitOne_wf (c : SlotCache) (l e : Nat) (h : WellFormed c) : WellFormed (admitOne c l e).2 := by
  unfold admitOne; split
  · split
    · rename_i _ hlt
      exact ⟨by simp; omega, fun l' e' => by
        simp only; split
        · right; omega
        · rcases h.entries l' e' with h1 | h1 <;> [left; exact h1; right; omega]⟩
    · exact h
  · exact h

theorem admitOne_inArena (c : SlotCache) (l e : Nat) (_ : WellFormed c)
    (hok : (admitOne c l e).1 ≠ absent) :
    0 ≤ (admitOne c l e).1 ∧ (admitOne c l e).1 < c.capacity := by
  unfold admitOne at hok ⊢
  by_cases h1 : l < c.layers ∧ e < c.experts
  · by_cases h2 : c.cursor < c.capacity
    · simp only [if_pos h1, if_pos h2]; constructor <;> omega
    · simp only [if_pos h1, if_neg h2] at hok; exact absurd rfl hok
  · simp only [if_neg h1] at hok; exact absurd rfl hok

theorem resident_bounded (c : SlotCache) (h : WellFormed c) (hp : c.layered = false) :
    residentCount c ≤ c.capacity := by rw [residentCount_global c hp]; exact h.cursorBound
end GlobalAdmission

section PerLayerRanges
def slotRange (totalSlots numLayers layer : Nat) : Nat × Nat :=
  (layer * (totalSlots / numLayers),
   if layer + 1 = numLayers then totalSlots else (layer + 1) * (totalSlots / numLayers))

theorem range_hi_bound (s n l : Nat) (hl : l < n) : (slotRange s n l).2 ≤ s := by
  unfold slotRange; simp only; split
  · exact Nat.le_refl _
  · have h1 : (l + 1) * (s / n) ≤ n * (s / n) := Nat.mul_le_mul_right _ (by omega)
    have h2 : n * (s / n) ≤ s := Nat.mul_div_le s n; omega

theorem range_wellFormed (s n l : Nat) (_ : l < n) : (slotRange s n l).1 ≤ (slotRange s n l).2 := by
  unfold slotRange; simp only; split
  · have h1 : l * (s / n) ≤ n * (s / n) := Nat.mul_le_mul_right _ (by omega)
    have h2 : n * (s / n) ≤ s := Nat.mul_div_le s n; omega
  · exact Nat.mul_le_mul_right _ (by omega)

theorem range_noOverlap (s n l₁ l₂ : Nat) (hlt : l₁ < l₂) (_ : l₂ < n) :
    (slotRange s n l₁).2 ≤ (slotRange s n l₂).1 := by
  unfold slotRange; simp only; split <;> [omega; exact Nat.mul_le_mul_right _ (by omega)]

theorem range_distinct (s n l₁ l₂ s₁ s₂ : Nat) (hlt : l₁ < l₂) (hn : l₂ < n)
    (hs₁ : s₁ < (slotRange s n l₁).2) (hs₂ : (slotRange s n l₂).1 ≤ s₂) : s₁ ≠ s₂ := by
  have := range_noOverlap s n l₁ l₂ hlt hn; omega

theorem range_256_first : slotRange 256 48 0 = (0, 5) := by decide
theorem range_256_last : slotRange 256 48 47 = (235, 256) := by decide

def admitLayered (c : SlotCache) (l e : Nat) : Int × SlotCache :=
  let r := slotRange c.capacity c.layers l
  if l < c.layers ∧ e < c.experts ∧ c.layerCur l < r.2 then
    ((c.layerCur l : Int),
      { c with table := fun l' e' => if l' = l ∧ e' = e then (c.layerCur l : Int) else c.table l' e',
               layerCur := fun l' => if l' = l then c.layerCur l + 1 else c.layerCur l',
               count := c.count + 1 })
  else (absent, c)

theorem admitLayered_stable (c : SlotCache) (l e l' e' : Nat) (hne : ¬(l' = l ∧ e' = e)) :
    (admitLayered c l e).2.table l' e' = c.table l' e' := by
  unfold admitLayered; simp only; split <;> [simp only [if_neg hne]; rfl]

theorem admitLayered_inRange (c : SlotCache) (l e : Nat)
    (hstart : (slotRange c.capacity c.layers l).1 ≤ c.layerCur l)
    (hok : (admitLayered c l e).1 ≠ absent) :
    ((slotRange c.capacity c.layers l).1 : Int) ≤ (admitLayered c l e).1 ∧
      (admitLayered c l e).1 < (slotRange c.capacity c.layers l).2 := by
  unfold admitLayered at hok ⊢; simp only at hok ⊢
  by_cases h1 : l < c.layers ∧ e < c.experts ∧ c.layerCur l < (slotRange c.capacity c.layers l).2
  · simp only [if_pos h1]; constructor <;> omega
  · simp only [if_neg h1] at hok; exact absurd rfl hok

theorem admitLayered_otherCounter (c : SlotCache) (l e l' : Nat) (hne : l' ≠ l) :
    (admitLayered c l e).2.layerCur l' = c.layerCur l' := by
  unfold admitLayered; simp only; split <;> [simp only [if_neg hne]; rfl]
end PerLayerRanges

section ArenaSize
def uniformBytes (slots blob : Nat) : Nat := slots * blob

def prefixSums : Nat → List Nat → List Nat
  | acc, [] => [acc]
  | acc, s :: rest => acc :: prefixSums (acc + s) rest

theorem prefixSums_len (a : Nat) (ss : List Nat) : (prefixSums a ss).length = ss.length + 1 := by
  induction ss generalizing a with
  | nil => rfl
  | cons _ _ ih => simp [prefixSums, ih]

theorem prefixSums_hd (a : Nat) (ss : List Nat) : (prefixSums a ss).head? = some a := by
  cases ss <;> rfl

def totalSize : List Nat → Nat
  | [] => 0
  | s :: rest => s + totalSize rest

theorem getLast?_cons_nonempty (a : Nat) (l : List Nat) (h : l ≠ []) :
    (a :: l).getLast? = l.getLast? := by cases l with | nil => exact absurd rfl h | cons _ _ => rfl

theorem prefixSums_last (a : Nat) (ss : List Nat) :
    (prefixSums a ss).getLast? = some (a + totalSize ss) := by
  induction ss generalizing a with
  | nil => rfl
  | cons s rest ih =>
    have hne : prefixSums (a + s) rest ≠ [] := by cases rest <;> simp [prefixSums]
    simp only [prefixSums, totalSize]
    rw [getLast?_cons_nonempty _ _ hne, ih]; congr 1; omega

theorem sizedEqualsUniform (n blob : Nat) : totalSize (List.replicate n blob) = uniformBytes n blob := by
  induction n with
  | zero => simp [totalSize, uniformBytes]
  | succ n ih => simp only [List.replicate, totalSize, ih, uniformBytes]; rw [Nat.succ_mul]; omega
end ArenaSize

section FillVerify
def fillOk (slot : Int) (cap bytes slotSz : Nat) : Bool :=
  decide (0 ≤ slot ∧ slot < cap ∧ (if bytes = 0 then slotSz else bytes) ≤ slotSz)

theorem fill_rejects_absent (cap bytes sz : Nat) : fillOk absent cap bytes sz = false := by
  simp [fillOk, absent]

theorem fill_rejects_overflow (cap bytes sz : Nat) (s : Int) (h : (cap : Int) ≤ s) :
    fillOk s cap bytes sz = false := by simp only [fillOk, decide_eq_false_iff_not]; omega

theorem fill_zero_means_whole (s : Int) (cap sz : Nat) (h0 : 0 ≤ s) (h1 : s < cap) :
    fillOk s cap 0 sz = true := by simp only [fillOk, decide_eq_true_eq, if_pos]; omega

def byteMatch (slot host : List UInt8) : Bool := slot == host
theorem byteMatch_iff (s h : List UInt8) : byteMatch s h = true ↔ s = h := by simp [byteMatch]
theorem byteMatch_rejects (s h : List UInt8) (hne : s ≠ h) : byteMatch s h = false := by
  simpa [byteMatch] using hne
end FillVerify

section ProfileFile
def profileOk (hL hE nL nE ranked : Nat) : Bool := decide (hL = nL ∧ hE = nE ∧ ranked ≤ nL * nE)

theorem profile_wrongLayers (hL hE nL nE r : Nat) (h : hL ≠ nL) : profileOk hL hE nL nE r = false := by
  simp [profileOk, h]
theorem profile_fullAccepted : profileOk 48 512 48 512 24576 = true := by decide

theorem defaultAdmitsNone (c : SlotCache) (h : c.capacity = 0) (l e : Nat) :
    (admitOne c l e).1 = absent := by rw [admitOne_full c l e (by omega)]
end ProfileFile

end Baloon.ExpertSlotCache

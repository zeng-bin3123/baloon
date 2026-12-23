/-!
# MODULE: expert_cache_residency
SOURCES: include/strata/core/expert_cache.hpp
The VRAM-resident expert tier (R4): a slot arena plus a `(layer, expert) → slot or -1` residency table,
filled by a never-evicting admission policy (global arrival order, or per-layer slot ranges since R4.2g),
with uniform or sized slots and a byte-for-byte read-back check.

## Source semantics
* `kNotResident = -1`; `slot_of` is bounds-checked and answers `-1` for any out-of-range layer or expert.
* `admit` claims the next free slot and returns `-1` when full; it never evicts, so every pair that was
  resident stays resident at the same slot.
* `resident()` is `admitted_` under per-layer admission and `next_free_` otherwise, and never exceeds `slots()`.
* Per-layer admission gives layer `l` the slots `[l*q, (l+1)*q)` with `q = slots / n_layers`, the last layer
  taking the remainder; the ranges are disjoint and lie inside the arena.
* Sized slots sit back to back: offsets are prefix sums (`slots + 1` entries) and `bytes()` is the last one;
  uniform slots take `slots * blob` bytes.
* `fill_slot` refuses out-of-range slots and blobs larger than the slot; `verify_slot` is true exactly when the
  slot's bytes equal the host blob.
* The measured figures in the header comment (VRAM fit, hit rates, drain cost) are checked as arithmetic.

## Form template identifiers
ExpertCache → Cache, kNotResident → kNotResident, slot_of → slotOf, admit → admitGlobal,
per-layer admit → admitPerLayer, layer_slot_range → layerRange, resident → resident, Inv → slot invariant,
open_sized / slot_offsets → offs, bytes → bytesUniform / bytesSized, fill_slot → fillAccepts,
verify_slot → verifySlot, read_expert_profile → profileHeaderOk
-/

namespace Strata.ExpertCacheResidency

-- § measurements quoted by the header

/-- The CPU pool holds 48 layers × 512 experts = 24,576 `(layer, expert)` pairs. -/
theorem pool_pairs : 48 * 512 = 24576 := by decide

/-- 663.6 MB per token drained in 16.2 ms is a bandwidth between 40 and 41 GB/s ("~40 GB/s"). -/
theorem drain_bandwidth_bracket : 40 * 162 ≤ 6636 ∧ 6636 ≤ 41 * 162 := by decide

/-- Hiding 1.055 ms of 19.035 ms leaves the CPU work at least 94% and under 95% exposed
(the quoted "96%" is slightly higher than these two figures give). -/
theorem exposed_fraction :
    94 * 19035 ≤ (19035 - 1055) * 100 ∧ (19035 - 1055) * 100 < 95 * 19035 := by decide

/-- The ten-fold leave-one-out hit rate 0.6447 lies inside its interval [0.6110, 0.6750]. -/
theorem kfold_in_interval : 6110 ≤ 6447 ∧ 6447 ≤ 6750 := by decide

/-- The in-sample 0.6573 is above the held-out 0.6447, and the single-prompt 0.4720 is below it. -/
theorem published_vs_heldout : 6447 < 6573 ∧ 4720 < 6447 := by decide

/-- 4,105 slots need 5413 MiB against 6414 MiB free: it fits with 1001 MiB (~1 GB) spare. -/
theorem vram_fits : 5413 ≤ 6414 ∧ 6414 - 5413 = 1001 := by decide

/-- 4,105 blobs of 1,382,400 B are 5411 MiB of slots, inside the quoted 5413 MiB. -/
theorem slots_bytes_4105 : 4105 * 1382400 / 1048576 = 5411 ∧ 5411 ≤ 5413 := by decide

/-- `h_layer = 0.0456` is 4.6% after rounding. -/
theorem h_layer_percent : 455 ≤ 456 ∧ 456 < 465 := by decide

/-- The frequency profile (0.6447) beats the compulsory-miss fill (0.4864). -/
theorem profile_beats_compulsory : 4864 < 6447 := by decide

/-- The global policy at 256 slots measured 1781 of 60000 = 2.97% (rounded). -/
theorem global_admission_hit_rate :
    2965 * 60000 ≤ 1781 * 100000 ∧ 1781 * 100000 < 2975 * 60000 := by decide

/-- 256 slots at 10 experts per layer fill ⌈25.6⌉ = 26 layers of position 0. -/
theorem global_fill_layers : (256 + 9) / 10 = 26 := by decide

/-- 8 slots per layer (21.4%) and 64 per layer (70.4%) both dwarf the global policy's 2.97%. -/
theorem per_layer_scores : 297 < 2140 ∧ 2140 < 7040 := by decide

-- § the residency table

/-- The "not resident" marker is `-1`. -/
def kNotResident : Int := -1

/-- The marker is the integer `-1`. -/
theorem kNotResident_eq : kNotResident = -1 := rfl

/-- The cache state: slot count, geometry, residency table, and the two admission counters. -/
structure Cache where
  slots : Nat
  nLayers : Nat
  nExpert : Nat
  res : Nat → Nat → Int
  nextFree : Nat
  perLayer : Bool
  layerNext : Nat → Nat
  admitted : Nat

/-- `slot_of`: bounds-checked lookup. -/
def slotOf (c : Cache) (l e : Int) : Int :=
  if 0 ≤ l ∧ l < c.nLayers ∧ 0 ≤ e ∧ e < c.nExpert then c.res l.toNat e.toNat else kNotResident

/-- A bad layer index answers `kNotResident` instead of reading adjacent table memory. -/
theorem slotOf_bad_layer (c : Cache) (l e : Int) (h : l < 0 ∨ (c.nLayers : Int) ≤ l) :
    slotOf c l e = kNotResident := by
  unfold slotOf; split
  · rename_i h'; omega
  · rfl

/-- A bad expert index answers `kNotResident`. -/
theorem slotOf_bad_expert (c : Cache) (l e : Int) (h : e < 0 ∨ (c.nExpert : Int) ≤ e) :
    slotOf c l e = kNotResident := by
  unfold slotOf; split
  · rename_i h'; omega
  · rfl

/-- In range, `slot_of` reads the table entry itself. -/
theorem slotOf_in_range (c : Cache) (l e : Nat) (hl : l < c.nLayers) (he : e < c.nExpert) :
    slotOf c l e = c.res l e := by
  unfold slotOf
  rw [if_pos (by omega)]
  simp

/-- `resident()`: `admitted_` under per-layer admission, else `next_free_`. -/
def resident (c : Cache) : Nat := if c.perLayer then c.admitted else c.nextFree

/-- With per-layer admission off (the default), `resident()` is the global counter. -/
theorem resident_default (c : Cache) (h : c.perLayer = false) : resident c = c.nextFree := by
  simp [resident, h]

-- § global admission (arrival order, no eviction)

/-- `admit` with one counter shared by every layer. -/
def admitGlobal (c : Cache) (l e : Nat) : Int × Cache :=
  if l < c.nLayers ∧ e < c.nExpert then
    if c.nextFree < c.slots then
      ((c.nextFree : Int),
        { c with res := fun l' e' => if l' = l ∧ e' = e then (c.nextFree : Int) else c.res l' e',
                 nextFree := c.nextFree + 1 })
    else (kNotResident, c)
  else (kNotResident, c)

/-- When the cache is full, `admit` answers `kNotResident` and changes nothing. -/
theorem admit_full_refuses (c : Cache) (l e : Nat) (h : c.slots ≤ c.nextFree) :
    admitGlobal c l e = (kNotResident, c) := by
  unfold admitGlobal
  split
  · rw [if_neg (by omega)]
  · rfl

/-- `admit` never evicts: every other pair keeps its slot. -/
theorem admit_no_eviction (c : Cache) (l e l' e' : Nat) (h : ¬(l' = l ∧ e' = e)) :
    (admitGlobal c l e).2.res l' e' = c.res l' e' := by
  unfold admitGlobal
  split
  · split
    · simp only [if_neg h]
    · rfl
  · rfl

/-- The slot invariant: the counter is within the arena and every entry is `-1` or a claimed slot. -/
def Inv (c : Cache) : Prop :=
  c.nextFree ≤ c.slots ∧ ∀ l e, c.res l e = -1 ∨ (0 ≤ c.res l e ∧ c.res l e < c.nextFree)

/-- The empty cache (all `-1`, counter 0) satisfies the invariant. -/
theorem empty_inv (c : Cache) (h0 : c.nextFree = 0) (hr : ∀ l e, c.res l e = -1) : Inv c :=
  ⟨by omega, fun l e => Or.inl (hr l e)⟩

/-- `admit` preserves the slot invariant. -/
theorem admit_preserves_inv (c : Cache) (l e : Nat) (h : Inv c) : Inv (admitGlobal c l e).2 := by
  unfold admitGlobal
  split
  · split
    · rename_i _ hlt
      refine ⟨by simp; omega, ?_⟩
      intro l' e'
      simp only
      split
      · right; omega
      · rcases h.2 l' e' with h1 | h1
        · left; exact h1
        · right; omega
    · exact h
  · exact h

/-- A successful `admit` returns a slot inside the arena. -/
theorem admit_slot_in_arena (c : Cache) (l e : Nat) (_h : Inv c)
    (hne : (admitGlobal c l e).1 ≠ kNotResident) :
    0 ≤ (admitGlobal c l e).1 ∧ (admitGlobal c l e).1 < c.slots := by
  unfold admitGlobal at hne ⊢
  by_cases h1 : l < c.nLayers ∧ e < c.nExpert
  · by_cases h2 : c.nextFree < c.slots
    · simp only [if_pos h1, if_pos h2]; constructor <;> omega
    · simp only [if_pos h1, if_neg h2] at hne; exact absurd rfl hne
  · simp only [if_neg h1] at hne; exact absurd rfl hne

/-- Under the invariant `resident()` never exceeds `slots()`. -/
theorem resident_le_slots (c : Cache) (h : Inv c) (hp : c.perLayer = false) :
    resident c ≤ c.slots := by
  rw [resident_default c hp]; exact h.1

-- § per-layer admission (R4.2g)

/-- `layer_slot_range`: `[l*q, (l+1)*q)`, the last layer taking the remainder. -/
def layerRange (slots nLayers l : Nat) : Nat × Nat :=
  (l * (slots / nLayers), if l + 1 = nLayers then slots else (l + 1) * (slots / nLayers))

/-- Every layer's range ends inside the arena. -/
theorem layerRange_hi_le (slots nLayers l : Nat) (hl : l < nLayers) :
    (layerRange slots nLayers l).2 ≤ slots := by
  unfold layerRange
  simp only
  split
  · exact Nat.le_refl _
  · have h1 : (l + 1) * (slots / nLayers) ≤ nLayers * (slots / nLayers) :=
      Nat.mul_le_mul_right _ (by omega)
    have h2 : nLayers * (slots / nLayers) ≤ slots := Nat.mul_div_le slots nLayers
    omega

/-- Every layer's range is well formed (`lo ≤ hi`). -/
theorem layerRange_lo_le_hi (slots nLayers l : Nat) (_hl : l < nLayers) :
    (layerRange slots nLayers l).1 ≤ (layerRange slots nLayers l).2 := by
  unfold layerRange
  simp only
  split
  · have h1 : l * (slots / nLayers) ≤ nLayers * (slots / nLayers) :=
      Nat.mul_le_mul_right _ (by omega)
    have h2 : nLayers * (slots / nLayers) ≤ slots := Nat.mul_div_le slots nLayers
    omega
  · exact Nat.mul_le_mul_right _ (by omega)

/-- Two different layers' ranges do not overlap: an earlier layer ends before a later one begins. -/
theorem layerRange_disjoint (slots nLayers l1 l2 : Nat) (h12 : l1 < l2) (h2 : l2 < nLayers) :
    (layerRange slots nLayers l1).2 ≤ (layerRange slots nLayers l2).1 := by
  unfold layerRange
  simp only
  split
  · omega
  · exact Nat.mul_le_mul_right _ (by omega)

/-- Hence a slot inside two different layers' ranges cannot exist: no slot is shared. -/
theorem per_layer_slots_distinct (slots nLayers l1 l2 s1 s2 : Nat) (h12 : l1 < l2) (h2 : l2 < nLayers)
    (hs1 : s1 < (layerRange slots nLayers l1).2) (hs2 : (layerRange slots nLayers l2).1 ≤ s2) :
    s1 ≠ s2 := by
  have := layerRange_disjoint slots nLayers l1 l2 h12 h2
  omega

/-- 256 slots over 48 layers: five slots each, layer 0 at `[0, 5)`. -/
theorem layerRange_256_first : layerRange 256 48 0 = (0, 5) := by decide

/-- …and the last layer takes the remainder `[235, 256)`. -/
theorem layerRange_256_last : layerRange 256 48 47 = (235, 256) := by decide

/-- Per-layer `admit`: claims the layer's next slot if it is still inside its range. -/
def admitPerLayer (c : Cache) (l e : Nat) : Int × Cache :=
  let r := layerRange c.slots c.nLayers l
  if l < c.nLayers ∧ e < c.nExpert ∧ c.layerNext l < r.2 then
    ((c.layerNext l : Int),
      { c with res := fun l' e' => if l' = l ∧ e' = e then (c.layerNext l : Int) else c.res l' e',
               layerNext := fun l' => if l' = l then c.layerNext l + 1 else c.layerNext l',
               admitted := c.admitted + 1 })
  else (kNotResident, c)

/-- Per-layer `admit` still never evicts another pair. -/
theorem admitPerLayer_no_eviction (c : Cache) (l e l' e' : Nat) (h : ¬(l' = l ∧ e' = e)) :
    (admitPerLayer c l e).2.res l' e' = c.res l' e' := by
  unfold admitPerLayer
  simp only
  split
  · simp only [if_neg h]
  · rfl

/-- A slot granted by per-layer `admit` lies in that layer's own range (when its counter started there). -/
theorem admitPerLayer_in_range (c : Cache) (l e : Nat)
    (hstart : (layerRange c.slots c.nLayers l).1 ≤ c.layerNext l)
    (hne : (admitPerLayer c l e).1 ≠ kNotResident) :
    ((layerRange c.slots c.nLayers l).1 : Int) ≤ (admitPerLayer c l e).1 ∧
      (admitPerLayer c l e).1 < (layerRange c.slots c.nLayers l).2 := by
  unfold admitPerLayer at hne ⊢
  simp only at hne ⊢
  by_cases h1 : l < c.nLayers ∧ e < c.nExpert ∧ c.layerNext l < (layerRange c.slots c.nLayers l).2
  · simp only [if_pos h1]; constructor <;> omega
  · simp only [if_neg h1] at hne; exact absurd rfl hne

/-- Per-layer `admit` leaves the other layers' counters untouched. -/
theorem admitPerLayer_other_counter (c : Cache) (l e l' : Nat) (h : l' ≠ l) :
    (admitPerLayer c l e).2.layerNext l' = c.layerNext l' := by
  unfold admitPerLayer
  simp only
  split
  · simp only [if_neg h]
  · rfl

-- § slot arena size

/-- Uniform slots: `slots * blob` bytes. -/
def bytesUniform (slots blob : Nat) : Nat := slots * blob

/-- Sized slots back to back: offsets are prefix sums. -/
def offs : Nat → List Nat → List Nat
  | acc, [] => [acc]
  | acc, s :: ss => acc :: offs (acc + s) ss

/-- There are `slots + 1` offsets. -/
theorem offs_length (acc : Nat) (ss : List Nat) : (offs acc ss).length = ss.length + 1 := by
  induction ss generalizing acc with
  | nil => rfl
  | cons s ss ih => simp [offs, ih]

/-- The first offset is the start of the arena. -/
theorem offs_head (acc : Nat) (ss : List Nat) : (offs acc ss).head? = some acc := by
  cases ss <;> rfl

/-- The sum of the slot sizes, i.e. the arena's size. -/
def sumSizes : List Nat → Nat
  | [] => 0
  | s :: ss => s + sumSizes ss

/-- Prepending to a nonempty list does not change its last element. -/
theorem getLast?_cons_ne (a : Nat) (l : List Nat) (h : l ≠ []) : (a :: l).getLast? = l.getLast? := by
  cases l with
  | nil => exact absurd rfl h
  | cons b l' => rfl

/-- The last offset is `bytes()`: the start plus the sum of all slot sizes. -/
theorem offs_last (acc : Nat) (ss : List Nat) : (offs acc ss).getLast? = some (acc + sumSizes ss) := by
  induction ss generalizing acc with
  | nil => rfl
  | cons s ss ih =>
    have hne : offs (acc + s) ss ≠ [] := by cases ss <;> simp [offs]
    simp only [offs, sumSizes]
    rw [getLast?_cons_ne _ _ hne, ih]; congr 1; omega

/-- Equal sizes reduce the sized arena to the uniform `slots * blob`. -/
theorem sized_uniform (n blob : Nat) : sumSizes (List.replicate n blob) = bytesUniform n blob := by
  induction n with
  | zero => simp [sumSizes, bytesUniform]
  | succ n ih =>
    simp only [List.replicate, sumSizes, ih, bytesUniform]
    rw [Nat.succ_mul]; omega

-- § filling and verifying

/-- `fill_slot`: refuses an out-of-range slot and a blob larger than the slot (`bytes = 0` means the slot). -/
def fillAccepts (slot : Int) (slots bytes slotBytes : Nat) : Bool :=
  decide (0 ≤ slot ∧ slot < slots ∧ (if bytes = 0 then slotBytes else bytes) ≤ slotBytes)

/-- Filling `kNotResident` (slot -1) is refused rather than writing before the arena. -/
theorem fill_refuses_negative (slots bytes slotBytes : Nat) :
    fillAccepts kNotResident slots bytes slotBytes = false := by
  simp [fillAccepts, kNotResident]

/-- Filling past the last slot is refused. -/
theorem fill_refuses_past_end (slots bytes slotBytes : Nat) (s : Int) (h : (slots : Int) ≤ s) :
    fillAccepts s slots bytes slotBytes = false := by
  simp only [fillAccepts, decide_eq_false_iff_not]; omega

/-- `bytes = 0` fills exactly the slot's own size. -/
theorem fill_default_whole_slot (s : Int) (slots slotBytes : Nat) (h0 : 0 ≤ s) (h1 : s < slots) :
    fillAccepts s slots 0 slotBytes = true := by
  simp only [fillAccepts, decide_eq_true_eq, if_pos]; omega

/-- `verify_slot`: byte-for-byte comparison of the read-back slot with the host blob. -/
def verifySlot (slot host : List UInt8) : Bool := slot == host

/-- `verify_slot` passes exactly when the slot holds the host blob's bytes. -/
theorem verify_iff (slot host : List UInt8) : verifySlot slot host = true ↔ slot = host := by
  simp [verifySlot]

/-- A slot that differs in any byte is refused, however right the index table is. -/
theorem verify_refuses_different (slot host : List UInt8) (h : slot ≠ host) :
    verifySlot slot host = false := by
  simpa [verifySlot] using h

-- § the profile file

/-- `profile.bin`'s header must match the engine's geometry and rank no more pairs than exist. -/
def profileHeaderOk (hL hE nL nE ranked : Nat) : Bool :=
  decide (hL = nL ∧ hE = nE ∧ ranked ≤ nL * nE)

/-- A profile written for another layer count is refused. -/
theorem profile_refuses_layers (hL hE nL nE r : Nat) (h : hL ≠ nL) :
    profileHeaderOk hL hE nL nE r = false := by
  simp [profileHeaderOk, h]

/-- The full 48 × 512 profile ranking all 24,576 pairs is accepted. -/
theorem profile_full_ok : profileHeaderOk 48 512 48 512 24576 = true := by decide

/-- `--expert-cache` defaults to 0 slots, so the default cache admits nothing. -/
theorem default_cache_admits_nothing (c : Cache) (h : c.slots = 0) (l e : Nat) :
    (admitGlobal c l e).1 = kNotResident := by
  rw [admit_full_refuses c l e (by omega)]

end Strata.ExpertCacheResidency

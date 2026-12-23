/-!
# MODULE: grouped_expert_tier
SOURCES: include/strata/kernels/s2_expert_grouped.hpp
R4's GPU expert tier: resident experts evaluated in ONE grouped launch per projection, their outputs scattered
by a device-side destination index onto the rows the CPU leaves for them, so the CPU misses and GPU hits meet
in one `(k, n_embd)` buffer; plus device-side hit selection, the hit add, the multi-token verify forms, the
resident grouping for the MTP layer and the CPU-order diagnostic variant. Experts are abstract functions.

## Source semantics
* The CPU expert pool costs ~663.6 MB per token at ~40 GB/s and is mostly exposed, so experts move to VRAM.
* A per-expert loop is ~5 launches × 6.45 hits × 48 layers ≈ 1,550 launches; grouped it is 4 launches per layer
  (gate+up, swiglu, quantize_q8_0, down). Only 4.6% of (layer, token) pairs are all-resident, so the hit list is
  data and the grid is sized for the maximum with a device count.
* Scratch: `n_hits·2·FF` floats plus `n_hits·(FF/32)·34` bytes, caller-owned (no allocation on the token path).
* Hit h reads the blob at `blob_base + slot[h]·blob_bytes` and writes `out + dst[h]·n_embd`; dst puts each hit on
  its routed row, so `moe_combine` needs no change. Gate/up codes interleave by row (2r gate, 2r+1 up).
* `x_scales` null keeps the old behaviour exactly; non-null fp32 scales replace the fp16 `d` so a hit and a miss
  produce the same number.
* `moe_hit_select` builds (slot, dst, count) from ids and the residency row; `moe_hit_add` adds each hit row into
  the rows the CPU left at zero; multi forms read token `dst / k_per_token`; `moe_group_resident` groups entries
  by expert so each blob row is read once for all its entries.

## Form template identifiers
moe_hit_grouped_scratch_bytes → `scratchBytes`; blob address → `blobAddr`; grouped evaluation → `scatter`;
moe_hit_select → `hitSelect`; moe_hit_add → `hitAdd`; CPU/GPU meet → `merged`; x_scales → `actScale`;
blob row interleave → `guRow`; multi token map → `tokOf`; moe_group_resident → `groupIds`.
-/

namespace Strata.ExpertTier

-- § motivation arithmetic

/-- "663.6 MB of expert bytes per token at ~40 GB/s" is 16.6 ms (in hundredths of a ms, 663.6 / 40). -/
theorem cpu_pool_cost : 66360 / 40 = 1659 ∧ 66360 / 1620 = 40 := by decide
/-- "hiding 1.055 ms of 19.035": more than 94% of the CPU work stays exposed. -/
theorem mostly_exposed : 100 * (19035 - 1055) / 19035 = 94 := by decide
/-- "five launches per expert at ~6.45 hits and 48 layers is ~1,550 launches per token". -/
theorem per_expert_launches : 5 * 645 * 48 / 100 = 1548 := by decide
/-- "… at ~3.6 us is 5.6 ms" (in tenths of a microsecond). -/
theorem per_expert_cost : 1548 * 36 / 10000 = 5 ∧ 1548 * 36 = 55728 := by decide
/-- "four launches per layer, not five per expert": 192 launches per token instead of ~1,548. -/
theorem grouped_launches : 4 * 48 = 192 ∧ 192 < 1548 := by decide
/-- "only 4.6% of (layer, token) pairs have all ten experts resident". -/
theorem all_resident_rare : 456 < 10000 / 20 := by decide

-- § scratch

/-- `moe_hit_grouped_scratch_bytes`: gate/up floats plus the Q8_0 intermediate. -/
def scratchBytes (nHits nFF : Nat) : Nat := nHits * 2 * nFF * 4 + nHits * (nFF / 32) * 34

/-- Real geometry, ten hits, FF = 640: 51,200 + 6,800 bytes. -/
theorem scratch_real : scratchBytes 10 640 = 58000 := rfl
/-- Scratch grows linearly in hits, so sizing for `cap` hits covers any smaller count. -/
theorem scratch_monotone (a b ff : Nat) (h : a ≤ b) : scratchBytes a ff ≤ scratchBytes b ff := by
  simp only [scratchBytes]
  have h1 : a * 2 * ff * 4 ≤ b * 2 * ff * 4 := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h))
  have h2 : a * (ff / 32) * 34 ≤ b * (ff / 32) * 34 := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)
  omega

-- § grouped evaluation

/-- Blob address of slot s: `blob_base + s * blob_bytes`. -/
def blobAddr (base blobBytes s : Nat) : Nat := base + s * blobBytes

/-- Slots are back to back and do not overlap. -/
theorem blobs_disjoint (base bb s t : Nat) (h : s < t) : blobAddr base bb s + bb ≤ blobAddr base bb t := by
  simp only [blobAddr]
  have : (s + 1) * bb ≤ t * bb := Nat.mul_le_mul_right _ h
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Gate/up row interleave inside the blob: row 2r is gate row r, row 2r+1 is up row r. -/
def guRow (r : Nat) (up : Bool) : Nat := 2 * r + (if up then 1 else 0)

/-- "Gate/up codes are interleaved by row (`2r` = gate, `2r+1` = up)": the two are adjacent and distinct. -/
theorem gu_interleave (r : Nat) : guRow r true = guRow r false + 1 ∧ guRow r false = 2 * r := by simp [guRow]

/-- Output buffer, one row of n_embd per routed index. -/
abbrev Rows := Nat → (Nat → Int)

/-- Grouped evaluation over the hit list (slot, dst): hit writes expert(slot) into row dst; other rows untouched. -/
def scatter (E : Nat → Nat → Int) : List (Nat × Nat) → Rows → Rows
  | [], out => out
  | (s, d) :: hs, out => fun r => if r = d then E s else scatter E hs out r

/-- Each hit lands on the row named by its dst, provided dst entries are distinct. -/
theorem scatter_hit (E : Nat → Nat → Int) (hs : List (Nat × Nat)) (out : Rows) (s d : Nat)
    (hmem : (s, d) ∈ hs) (huniq : (hs.map Prod.snd).Nodup) : scatter E hs out d = E s := by
  induction hs with
  | nil => cases hmem
  | cons p ps ih =>
    obtain ⟨s', d'⟩ := p
    simp only [List.map_cons, List.nodup_cons] at huniq
    simp only [scatter]
    rcases List.mem_cons.mp hmem with e | e
    · cases e; simp
    · have hne : d ≠ d' := by
        intro hd; subst hd; exact huniq.1 (List.mem_map.mpr ⟨(s, d), e, rfl⟩)
      simp only [hne, ite_false]; exact ih e huniq.2
/-- Rows not named by any hit are left exactly as the CPU wrote them. -/
theorem scatter_miss (E : Nat → Nat → Int) (hs : List (Nat × Nat)) (out : Rows) (r : Nat)
    (h : r ∉ hs.map Prod.snd) : scatter E hs out r = out r := by
  induction hs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨s', d'⟩ := p
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [scatter, h.1, ite_false]; exact ih h.2

/-- "THIS IS WHAT LETS THE TWO HALVES MEET": the CPU writes each miss at its routed row, the GPU scatters each hit
to its routed row, so the merged buffer holds expert(ids r) at every routed row r — the router's order. -/
theorem halves_meet (E : Nat → Nat → Int) (ids : Nat → Nat) (hs : List (Nat × Nat)) (cpu : Rows) (r : Nat)
    (hcpu : r ∉ hs.map Prod.snd → cpu r = E (ids r))
    (hhit : ∀ s d, (s, d) ∈ hs → E s = E (ids d)) (huniq : (hs.map Prod.snd).Nodup) :
    scatter E hs cpu r = E (ids r) := by
  by_cases hm : r ∈ hs.map Prod.snd
  · obtain ⟨⟨s, d⟩, hp, hd⟩ := List.mem_map.mp hm
    simp only at hd; subst hd
    rw [scatter_hit E hs cpu s d hp huniq, hhit s d hp]
  · rw [scatter_miss E hs cpu r hm, hcpu hm]

/-- Sequential placement (no dst) would land hit h on row h — on a miss's row in general. -/
theorem sequential_wrong : scatter (fun s _ => (s : Int)) [(7, 0)] (fun _ _ => 0) 3 0 ≠ (7 : Int) := by decide

-- § activation scale

/-- Activation multiplier: the fp32 scale when given, else the block's fp16 `d`. -/
def actScale (dF16 : Int) (xScale : Option Int) : Int := xScale.getD dF16

/-- "Pass null and this is bit-for-bit the kernel moe_hit_parity has always checked". -/
theorem null_scales_unchanged (d : Int) : actScale d none = d := rfl
/-- "they REPLACE the block's fp16 d as the activation multiplier". -/
theorem scales_replace (d s : Int) : actScale d (some s) = s := rfl
/-- "A HIT AND A MISS MUST PRODUCE THE SAME NUMBER": with the CPU's fp32 scale passed in, the GPU multiplier
equals the CPU's whatever the fp16 rounding of `d` was. -/
theorem hit_equals_miss (dF16 cpuScale : Int) (q : Int) : q * actScale dF16 (some cpuScale) = q * cpuScale := rfl
/-- Without it the two differ whenever fp16 rounding moved the scale (the measured 2^-11 gap). -/
theorem fp16_gap (q d s : Int) (hq : q ≠ 0) (hds : d ≠ s) : q * actScale d none ≠ q * s := by
  simp only [actScale, Option.getD]; intro h; exact hds (Int.eq_of_mul_eq_mul_left hq h)

-- § device-side hit selection

/-- `moe_hit_select`: entries i < k whose expert is resident (`res_row[ids i] ≥ 0`), as (slot, dst = i). -/
def hitSelect (ids : Nat → Nat) (resRow : Nat → Int) (k : Nat) : List (Nat × Nat) :=
  ((List.range k).filter (fun i => decide (0 ≤ resRow (ids i)))).map (fun i => ((resRow (ids i)).toNat, i))

/-- The count never exceeds k (the grid is sized for the maximum). -/
theorem hit_count_le (ids : Nat → Nat) (res : Nat → Int) (k : Nat) : (hitSelect ids res k).length ≤ k := by
  simp only [hitSelect, List.length_map]
  exact Nat.le_trans (List.length_filter_le _ _) (by simp)
/-- Every selected entry's slot is its expert's resident slot. -/
theorem hit_slot_resident (ids : Nat → Nat) (res : Nat → Int) (k s d : Nat) (h : (s, d) ∈ hitSelect ids res k) :
    (s : Int) = res (ids d) ∧ d < k := by
  simp only [hitSelect, List.mem_map, List.mem_filter, List.mem_range] at h
  obtain ⟨i, ⟨hi, hr⟩, e⟩ := h
  simp only [Prod.mk.injEq] at e; obtain ⟨e1, e2⟩ := e; subst e2
  simp at hr; exact ⟨by omega, hi⟩
/-- Destinations are distinct (one routed index each), as `scatter_hit` requires. -/
theorem hit_dst_nodup (ids : Nat → Nat) (res : Nat → Int) (k : Nat) : ((hitSelect ids res k).map Prod.snd).Nodup := by
  simp only [hitSelect, List.map_map]
  have : (Prod.snd ∘ fun i => ((res (ids i)).toNat, i)) = id := rfl
  rw [this, List.map_id]
  exact (List.nodup_range).filter _
/-- Non-resident experts are never selected. -/
theorem miss_not_selected (ids : Nat → Nat) (res : Nat → Int) (k d : Nat) (h : res (ids d) < 0) :
    d ∉ (hitSelect ids res k).map Prod.snd := by
  simp only [hitSelect, List.map_map, List.mem_map, List.mem_filter, List.mem_range]
  rintro ⟨i, ⟨_, hr⟩, e⟩
  simp at e; subst e; simp at hr; omega

/-- `moe_hit_add`: each hit row is added into parts, where the CPU left zeros. -/
def hitAdd (parts hitOut : Rows) (dsts : List Nat) : Rows :=
  fun r => if r ∈ dsts then (fun d => parts r d + hitOut r d) else parts r

/-- On a hit row the CPU left at zero, the add yields exactly the hit value. -/
theorem hit_add_exact (parts hitOut : Rows) (dsts : List Nat) (r d : Nat) (hr : r ∈ dsts) (hz : parts r d = 0) :
    hitAdd parts hitOut dsts r d = hitOut r d := by simp [hitAdd, hr, hz]
/-- Miss rows pass through unchanged. -/
theorem hit_add_miss (parts hitOut : Rows) (dsts : List Nat) (r : Nat) (hr : r ∉ dsts) :
    hitAdd parts hitOut dsts r = parts r := by simp [hitAdd, hr]

-- § multi-token forms and resident grouping

/-- "entry dst reads token dst / k_per_token's rows". -/
def tokOf (dst kPerTok : Nat) : Nat := dst / kPerTok

/-- With k = 10 per token, entries 0..9 read token 0 and 10..19 token 1. -/
theorem tok_map : (List.range 20).map (tokOf · 10) = List.replicate 10 0 ++ List.replicate 10 1 := by decide
/-- "n <= 128 routed entries (T tokens x k, flattened)": 8 tokens × 10 experts + slack fits. -/
theorem verify_entries : 8 * 10 ≤ 128 := by decide

/-- Distinct expert ids in routing order (one group each, so each blob row is read once). -/
def groupIds : List Nat → List Nat
  | [] => []
  | i :: is => if i ∈ groupIds is then groupIds is else i :: groupIds is

/-- No expert gets two groups. -/
theorem groups_nodup (ids : List Nat) : (groupIds ids).Nodup := by
  induction ids with
  | nil => exact List.nodup_nil
  | cons i is ih =>
    simp only [groupIds]; split
    · exact ih
    · next h => exact List.nodup_cons.mpr ⟨h, ih⟩
/-- Every routed expert has a group. -/
theorem groups_cover (ids : List Nat) (i : Nat) (h : i ∈ ids) : i ∈ groupIds ids := by
  induction ids with
  | nil => cases h
  | cons j js ih =>
    simp only [groupIds]
    rcases List.mem_cons.mp h with e | e
    · subst e; split <;> simp_all
    · split <;> simp [ih e]
/-- There are at most as many groups as entries (counts[0] ≤ counts[1]). -/
theorem groups_le_entries (ids : List Nat) : (groupIds ids).length ≤ ids.length := by
  induction ids with
  | nil => simp [groupIds]
  | cons i is ih => simp only [groupIds]; split <;> simp <;> omega
/-- Two tokens routing the same expert share one group. -/
theorem shared_expert_one_group : groupIds [3, 5, 3, 7] = [5, 3, 7] := by decide
/-- MTP residency: expert id lives at `base + id * blob` (slot = expert id). -/
theorem mtp_resident_addr (base blob id : Nat) : blobAddr base blob id = base + id * blob := rfl

/-- `gate_up_trace` layout: all gates first, then all ups (n hits × FF each). -/
def traceIdx (nHits ff h j : Nat) (up : Bool) : Nat := (if up then nHits * ff else 0) + h * ff + j
/-- "[all gates | all ups]": every up index lies after every gate index. -/
theorem trace_gates_first (n ff h j h' j' : Nat) (hh : h < n) (hj : j < ff) :
    traceIdx n ff h j false < traceIdx n ff h' j' true := by
  simp only [traceIdx, Bool.false_eq_true, ite_false, ite_true, Nat.zero_add]
  have : h * ff + j < n * ff := by
    have : (h + 1) * ff ≤ n * ff := Nat.mul_le_mul_right _ hh
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  omega

end Strata.ExpertTier

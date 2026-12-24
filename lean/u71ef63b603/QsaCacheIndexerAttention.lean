set_option linter.unusedVariables false

namespace Baloon.QsaCache

/-- Count how many indices below `n` satisfy predicate `p`. -/
def prefixCount (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixCount p n + (if p n then 1 else 0)

/-- Extending the range cannot decrease the count. -/
theorem prefixCount_weakly_increasing (p : Nat → Bool) {a b : Nat} (hab : a ≤ b) :
    prefixCount p a ≤ prefixCount p b := by
  induction b with
  | zero => have ha : a = 0 := Nat.le_zero.mp hab
            subst ha; exact Nat.le_refl _
  | succ b ih =>
    rcases Nat.lt_or_eq_of_le hab with h | h
    · have := ih (by omega); simp only [prefixCount]; omega
    · subst h; exact Nat.le_refl _

/-- Mixed-radix encoding/decoding round-trips. -/
theorem mixed_radix_roundtrip (q r base : Nat) (hr : r < base) :
    (q * base + r) / base = q ∧ (q * base + r) % base = r := by
  have hb : 0 < base := by omega
  exact ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt hr, Nat.zero_add],
         by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]⟩

/-- QSA launch geometry passed through every kernel. -/
structure Geom where
  qHeads : Nat
  kvHeads : Nat
  hdim : Nat
  idxDim : Nat
  idxHeads : Nat
  blockLen : Nat
  pgSize : Nat
  rotDim : Nat
  topK : Nat

/-- The conjunction of all host-side geometry guards. -/
def Geom.legal (g : Geom) : Prop :=
  0 < g.qHeads ∧ 0 < g.kvHeads ∧ 0 < g.hdim ∧ 0 < g.idxDim ∧ 0 < g.idxHeads ∧ 2 ≤ g.blockLen ∧
  1 ≤ g.pgSize ∧ g.qHeads % g.kvHeads = 0 ∧ g.hdim % 4 = 0 ∧ 0 < g.rotDim ∧ g.rotDim % 2 = 0 ∧
  g.rotDim ≤ g.hdim ∧ g.rotDim ≤ g.idxDim ∧ g.idxHeads ≤ 32

/-- The GQA group ratio is at least 1 when geometry is legal. -/
theorem legal_ratio_pos (g : Geom) (hv : g.legal) : 0 < g.qHeads / g.kvHeads := by
  obtain ⟨h1, h2, _, _, _, _, _, h8, _⟩ := hv
  rcases Nat.eq_zero_or_pos (g.qHeads / g.kvHeads) with hz | hp
  · have := Nat.mod_add_div g.qHeads g.kvHeads; rw [hz, h8] at this; simp at this; omega
  · exact hp

/-- Divisibility means the groups partition the query heads exactly. -/
theorem legal_groups_cover (g : Geom) (hv : g.legal) : g.qHeads / g.kvHeads * g.kvHeads = g.qHeads :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hv.2.2.2.2.2.2.2.1)

/-- Divisibility by 4 lets uint2 (4 halfs) copy cover each row exactly. -/
theorem legal_vec_copy (g : Geom) (hv : g.legal) : g.hdim / 4 * 4 = g.hdim := by
  have := hv.2.2.2.2.2.2.2.2.1; omega

/-- Each rotation pair `(d, half+d)` fits inside both hdim and idxDim. -/
theorem legal_rot_in_range (g : Geom) (hv : g.legal) (d : Nat) (hd : d < g.rotDim / 2) :
    d < g.rotDim / 2 + d ∧ g.rotDim / 2 + d < g.idxDim ∧ g.rotDim / 2 + d < g.hdim := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hR1, hR2, _⟩ := hv; omega

/-- The 32-slot shared-memory dot buffer holds all indexer heads. -/
theorem legal_idx_fits_warp (g : Geom) (hv : g.legal) (h : Nat) (hh : h < g.idxHeads) : h < 32 := by
  have := hv.2.2.2.2.2.2.2.2.2.2.2.2.2; omega

-- § paged KV pool

/-- Row address in the `[page][kvHead][pgSize][hdim]` pool. -/
def pageRow (nkv ps pg h sl : Nat) : Nat := (pg * nkv + h) * ps + sl

/-- Element address within the pool. -/
def elemOff (nkv ps hd pg h sl d : Nat) : Nat := pageRow nkv ps pg h sl * hd + d

/-- A position decodes into its page-table index and its in-page slot. -/
theorem pos_split (pos ps : Nat) (hps : 0 < ps) :
    pos = pos / ps * ps + pos % ps ∧ pos % ps < ps := by
  refine ⟨?_, Nat.mod_lt _ hps⟩
  have h := Nat.div_add_mod pos ps
  rw [Nat.mul_comm] at h; omega

/-- The pool layout is injective: distinct (page,head,slot,dim) tuples hit distinct offsets. -/
theorem elemOff_recover (nkv ps hd pg h sl d : Nat)
    (hH : h < nkv) (hS : sl < ps) (hD : d < hd) :
    let idx := elemOff nkv ps hd pg h sl d
    idx % hd = d ∧ (idx / hd) % ps = sl ∧ (idx / hd / ps) % nkv = h ∧ idx / hd / ps / nkv = pg := by
  simp only [elemOff, pageRow]
  obtain ⟨r1, r2⟩ := mixed_radix_roundtrip ((pg * nkv + h) * ps + sl) d hd hD
  obtain ⟨r3, r4⟩ := mixed_radix_roundtrip (pg * nkv + h) sl ps hS
  obtain ⟨r5, r6⟩ := mixed_radix_roundtrip pg h nkv hH
  rw [r1, r2, r3, r4, r5, r6]; exact ⟨rfl, rfl, rfl, rfl⟩

/-- No two (page,head,slot,dim) quadruples share an element. -/
theorem elemOff_no_collision (nkv ps hd p1 h1 s1 d1 p2 h2 s2 d2 : Nat)
    (hH1 : h1 < nkv) (hH2 : h2 < nkv) (hS1 : s1 < ps) (hS2 : s2 < ps)
    (hD1 : d1 < hd) (hD2 : d2 < hd)
    (he : elemOff nkv ps hd p1 h1 s1 d1 = elemOff nkv ps hd p2 h2 s2 d2) :
    p1 = p2 ∧ h1 = h2 ∧ s1 = s2 ∧ d1 = d2 := by
  have a := elemOff_recover nkv ps hd p1 h1 s1 d1 hH1 hS1 hD1
  have b := elemOff_recover nkv ps hd p2 h2 s2 d2 hH2 hS2 hD2
  simp only at a b; rw [he] at a
  exact ⟨a.2.2.2.symm.trans b.2.2.2, a.2.2.1.symm.trans b.2.2.1,
         a.2.1.symm.trans b.2.1, a.1.symm.trans b.1⟩

/-- Thread `i < kvHeads*hdim` owns head `i/hdim` and dim `i%hdim`. -/
theorem append_thread_owns (i nkv hd : Nat) (hi : i < nkv * hd) :
    i / hd < nkv ∧ i % hd < hd ∧ i = i / hd * hd + i % hd := by
  have hd0 : 0 < hd := by
    rcases Nat.eq_zero_or_pos hd with h | h
    · subst h; simp at hi
    · exact h
  refine ⟨(Nat.div_lt_iff_lt_mul hd0).2 hi, Nat.mod_lt _ hd0, ?_⟩
  have := Nat.div_add_mod i hd; rw [Nat.mul_comm] at this; omega

-- § indexer: tail buffer and block completion

/-- Within-block slot of a cell at position `pos`. -/
def slotInBlock (r pos : Nat) : Nat := pos % r

/-- A cell completes its block when it occupies the last slot. -/
def isBlockEnd (r pos : Nat) : Prop := slotInBlock r pos = r - 1

/-- Every cell is either a tail entry or a block-completing entry, never both. -/
theorem tail_xor_end (r pos : Nat) (hr : 2 ≤ r) :
    (slotInBlock r pos < r - 1 ∧ ¬ isBlockEnd r pos) ∨
    (¬ slotInBlock r pos < r - 1 ∧ isBlockEnd r pos) := by
  have := Nat.mod_lt pos (show 0 < r by omega); simp only [isBlockEnd, slotInBlock]; omega

/-- A tail row's offset is within the `(r-1)*D` tail buffer. -/
theorem tail_offset_bound (r sl d D : Nat) (hs : sl < r - 1) (hd : d < D) :
    sl * D + d < (r - 1) * D := by
  have : (sl + 1) * D ≤ (r - 1) * D := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The completing cell is the block's last cell: `b*r + (r-1) = pos`. -/
theorem end_is_last (r pos : Nat) (hr : 2 ≤ r) (hc : isBlockEnd r pos) :
    pos / r * r + (r - 1) = pos := by
  have := Nat.div_add_mod pos r; simp only [isBlockEnd, slotInBlock] at hc
  rw [Nat.mul_comm] at this; omega

/-- Slot `j` of block `b` holds cell `b*r+j`. -/
theorem slot_identity (r b j : Nat) (hj : j < r - 1) : slotInBlock r (b * r + j) = j := by
  simp only [slotInBlock]; exact (mixed_radix_roundtrip b j r (by omega)).2

/-- Completion advances the spare-key pointer to `b+1`. -/
theorem spare_advances (r pos : Nat) (hr : 2 ≤ r) (hc : isBlockEnd r pos) :
    (pos + 1) / r = pos / r + 1 := by
  have := Nat.div_add_mod pos r; simp only [isBlockEnd, slotInBlock] at hc
  apply Nat.div_eq_of_lt_le
  · rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega
  · rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega

/-- Rotation uses the block's first cell: `base + b*r = base + pos - (r-1)`. -/
theorem rotation_base (r pos base : Nat) (hr : 2 ≤ r) (hc : isBlockEnd r pos) :
    base + pos / r * r = base + pos - (r - 1) := by
  have := end_is_last r pos hr hc; omega

/-- Position 0 never completes when `r ≥ 2`; the initial spare write is safe. -/
theorem zero_never_ends (r : Nat) (hr : 2 ≤ r) : ¬ isBlockEnd r 0 := by
  simp only [isBlockEnd, slotInBlock, Nat.zero_mod]; omega

-- § step buffer

/-- The four-entry device step buffer. -/
structure StepBuf where
  pos : Nat
  nKv : Nat
  nBid : Nat
  wid : Nat

/-- Selection width clamped to available cells. -/
def pickWidth (tk r nk : Nat) : Nat := min nk (tk + r - 1)

/-- Derive all four step entries from one position. -/
def deriveBuf (tk r pos : Nat) : StepBuf :=
  ⟨pos, pos + 1, (pos + 1) / r, pickWidth tk r (pos + 1)⟩

/-- The cache always holds pos+1 cells. -/
theorem derive_nkv_eq (tk r pos : Nat) : (deriveBuf tk r pos).nKv = (deriveBuf tk r pos).pos + 1 := rfl

/-- Width never exceeds the cache size. -/
theorem derive_wid_le_nkv (tk r pos : Nat) : (deriveBuf tk r pos).wid ≤ (deriveBuf tk r pos).nKv := by
  simp only [deriveBuf, pickWidth]; exact Nat.min_le_left _ _

/-- Completed blocks fit: `nBid*r ≤ nKv` and the incomplete tail has fewer than `r` cells. -/
theorem derive_bid_range (tk r pos : Nat) (hr : 0 < r) :
    (deriveBuf tk r pos).nBid * r ≤ (deriveBuf tk r pos).nKv ∧
    (deriveBuf tk r pos).nKv - (deriveBuf tk r pos).nBid * r < r := by
  simp only [deriveBuf]
  have e := Nat.div_add_mod (pos + 1) r; have m := Nat.mod_lt (pos + 1) hr
  rw [Nat.mul_comm] at e; omega

/-- The index-guard `nKv / r = nBid` is a tautology for derived buffers. -/
theorem derive_guard_ok (tk r pos : Nat) : (deriveBuf tk r pos).nKv / r = (deriveBuf tk r pos).nBid := rfl

/-- `pickWidth` is weakly increasing in the cache size. -/
theorem pickWidth_mono (tk r n cap : Nat) (h : n ≤ cap) : pickWidth tk r n ≤ pickWidth tk r cap := by
  simp [pickWidth]; omega

/-- Production constants: top_k=2048, r=4 → max width 2051. -/
theorem pickWidth_prod_cap (n : Nat) : pickWidth 2048 4 n ≤ 2051 ∧ pickWidth 2048 4 3000 = 2051 := by
  unfold pickWidth
  exact ⟨Nat.min_le_right _ _, by omega⟩

/-- A width-only upload zeroes stale fields. -/
def widthOnly (w : Nat) : StepBuf := ⟨0, 0, 0, w⟩

/-- widthOnly carries exactly the width. -/
theorem widthOnly_ok (w : Nat) : widthOnly w = ⟨0, 0, 0, w⟩ ∧ (widthOnly w).wid = w := ⟨rfl, rfl⟩

-- § block scoring

/-- First cell of block `b`. -/
def blockStart (r b : Nat) : Nat := b * r

/-- Past-the-end cell of block `b`; the tail block extends to `nKv`. -/
def blockEnd (r nKv nBid b : Nat) : Nat := if b = nBid then nKv else min ((b + 1) * r) nKv

/-- A block past `nBid` is inactive. -/
def blockInRange (nBid b : Nat) : Bool := Nat.ble b nBid

/-- The grid covers every active block when `nBid + 1 ≤ maxBlocks`. -/
theorem grid_covers_active (nBid mx b : Nat) (hcap : nBid + 1 ≤ mx) (hb : blockInRange nBid b = true) :
    b < mx := by
  simp only [blockInRange, Nat.ble_eq] at hb; omega

/-- Every cell `j < nKv` belongs to exactly one active block. -/
theorem cell_has_block (r nKv j : Nat) (hr : 0 < r) (hj : j < nKv) :
    let b := j / r
    b ≤ nKv / r ∧ blockStart r b ≤ j ∧ j < blockEnd r nKv (nKv / r) b := by
  simp only [blockStart, blockEnd]
  have h1 : j / r ≤ nKv / r := Nat.div_le_div_right (by omega)
  have e := Nat.div_add_mod j r; have m := Nat.mod_lt j hr
  rw [Nat.mul_comm] at e
  refine ⟨h1, by omega, ?_⟩
  split
  · omega
  · simp only [Nat.add_mul, Nat.one_mul]; omega

/-- That block is unique. -/
theorem cell_block_unique' (r nKv j b : Nat) (hr : 0 < r) (hb : b ≤ nKv / r)
    (hlo : blockStart r b ≤ j) (hhi : j < blockEnd r nKv (nKv / r) b) : b = j / r := by
  simp only [blockStart, blockEnd] at *
  have e := Nat.div_add_mod nKv r; rw [Nat.mul_comm] at e
  have m := Nat.mod_lt nKv hr
  have hup : j < b * r + r := by
    rcases Nat.eq_or_lt_of_le hb with rfl | hlt
    · -- b = nKv/r: hhi : j < nKv; need j < nKv/r*r + r
      simp only [blockEnd, ↓reduceIte] at hhi
      -- e : nKv/r*r + nKv%r = nKv and m : nKv%r < r give j < nKv ≤ nKv/r*r + r
      omega
    · -- b < nKv/r: hhi : j < min ((b+1)*r) nKv
      have hne : b ≠ nKv / r := Nat.ne_of_lt hlt
      simp only [blockEnd, if_neg hne, Nat.add_mul, Nat.one_mul] at hhi
      exact Nat.lt_of_lt_of_le hhi (Nat.min_le_left _ _)
  symm; apply Nat.div_eq_of_lt_le
  · exact hlo
  · rw [Nat.add_mul, Nat.one_mul]; exact hup

/-- When `nKv` is block-aligned the tail block is empty. -/
theorem aligned_tail_empty (r nKv : Nat) (h : nKv % r = 0) :
    blockStart r (nKv / r) = blockEnd r nKv (nKv / r) (nKv / r) := by
  simp only [blockStart, blockEnd, ↓reduceIte]
  have := Nat.div_add_mod nKv r; rw [Nat.mul_comm] at this; omega

/-- The +1e9 tail bonus applies only to the incomplete-tail block. -/
def hasTailBonus (r nKv nBid b : Nat) : Bool := (nKv % r != 0) && (b == nBid)

/-- No completed block gets the bonus. -/
theorem no_bonus_for_complete (r nKv nBid b : Nat) (hb : b < nBid) :
    hasTailBonus r nKv nBid b = false := by
  have hne : b ≠ nBid := Nat.ne_of_lt hb
  simp [hasTailBonus, hne]

/-- Relu-per-head differs from sum-then-relu. -/
theorem relu_order_matters :
    max 0 ((3 : Int) + (-3)) ≠ max 0 (3 : Int) + max 0 (-3 : Int) := by decide

-- § monotone sort key

/-- An f32 value: NaN or a signed magnitude. -/
inductive FpBits where
  | qnan : FpBits
  | finite : Bool → Nat → FpBits

/-- Signed interpretation: negative magnitudes map to their negation. -/
def FpBits.signed : FpBits → Int
  | .qnan => 0
  | .finite true m => -(m : Int)
  | .finite false m => (m : Int)

/-- Sign-flip on raw bit pattern. -/
def flipSign (b : Nat) : Nat := if 2^31 ≤ b then (2^32 - 1) - b else 2^31 + b

/-- Monotone 32-bit sort key: NaN→0, -0→+0, then sign-flip. -/
def sortKey : FpBits → Nat
  | .qnan => 0
  | .finite true 0 => 2^31
  | .finite true (m + 1) => 2^31 - 1 - (m + 1)
  | .finite false m => 2^31 + m

/-- sortKey agrees with flipSign on the modified bit pattern. -/
theorem flip_agrees (m : Nat) (hm : m < 2^31) :
    flipSign (2^31 + m) = 2^31 - 1 - m ∧ flipSign m = 2^31 + m ∧
    sortKey (.finite false m) = flipSign m ∧ sortKey (.finite true 0) = flipSign 0 := by
  simp only [flipSign, sortKey]; refine ⟨?_, ?_, ?_, ?_⟩ <;> split <;> omega

/-- Negative and positive zero share the same key. -/
theorem neg_zero_eq_pos_zero : sortKey (.finite true 0) = sortKey (.finite false 0) := rfl

/-- sortKey is strictly monotone on finite values below `2^31 - 1`. -/
theorem sortKey_strict (a b : FpBits) (ha : ∃ s m, a = .finite s m ∧ m < 2^31 - 1)
    (hb : ∃ s m, b = .finite s m ∧ m < 2^31 - 1) (hlt : a.signed < b.signed) :
    sortKey a < sortKey b := by
  obtain ⟨s1, m1, rfl, h1⟩ := ha; obtain ⟨s2, m2, rfl, h2⟩ := hb
  cases s1 <;> cases s2 <;> simp only [FpBits.signed] at hlt <;>
    (rcases m1 with _ | m1 <;> rcases m2 with _ | m2) <;> simp [sortKey] <;> omega

/-- Equal signed values yield equal keys. -/
theorem sortKey_eq_of_signed_eq (a b : FpBits) (ha : ∃ s m, a = .finite s m ∧ m < 2^31 - 1)
    (hb : ∃ s m, b = .finite s m ∧ m < 2^31 - 1) (he : a.signed = b.signed) :
    sortKey a = sortKey b := by
  obtain ⟨s1, m1, rfl, h1⟩ := ha; obtain ⟨s2, m2, rfl, h2⟩ := hb
  cases s1 <;> cases s2 <;> simp only [FpBits.signed] at he <;>
    (rcases m1 with _ | m1 <;> rcases m2 with _ | m2) <;> simp [sortKey] <;> omega

/-- NaN gets key 0, below every finite value's key. -/
theorem sortKey_nan_min (s : Bool) (m : Nat) (hm : m < 2^31 - 1) :
    sortKey .qnan < sortKey (.finite s m) := by
  cases s <;> rcases m with _ | m <;> simp [sortKey] <;> omega

-- § threshold top-k

section topk
variable (key : Nat → Nat) (thr : Nat)

/-- Cells strictly above threshold. -/
def aboveCount (n : Nat) : Nat := prefixCount (fun j => decide (thr < key j)) n
/-- Cells exactly at threshold. -/
def equalCount (n : Nat) : Nat := prefixCount (fun j => decide (key j = thr)) n
/-- Cells at or above a value `v`. -/
def atLeastCount (v n : Nat) : Nat := prefixCount (fun j => decide (v ≤ key j)) n

/-- Selection predicate: above threshold, or equal with rank below budget. -/
def picked (bud j : Nat) : Prop := thr < key j ∨ (key j = thr ∧ equalCount key thr j < bud)

instance (bud j : Nat) : Decidable (picked key thr bud j) := by unfold picked; infer_instance

/-- Count of picked cells among the first `n`. -/
def pickCount (bud n : Nat) : Nat := prefixCount (fun j => decide (picked key thr bud j)) n

/-- `atLeastCount` is antitone in `v`. -/
theorem atLeast_antitone {v v' : Nat} (h : v ≤ v') (n : Nat) :
    atLeastCount key v' n ≤ atLeastCount key v n := by
  induction n with
  | zero => simp [atLeastCount, prefixCount]
  | succ n ih =>
    simp only [atLeastCount, prefixCount] at *
    by_cases h1 : v' ≤ key n <;> by_cases h2 : v ≤ key n <;> simp [h1, h2] <;> omega

/-- `atLeastCount(thr) = aboveCount + equalCount`. -/
theorem atLeast_decompose (n : Nat) :
    atLeastCount key thr n = aboveCount key thr n + equalCount key thr n := by
  induction n with
  | zero => simp [atLeastCount, aboveCount, equalCount, prefixCount]
  | succ n ih =>
    simp only [atLeastCount, aboveCount, equalCount, prefixCount] at *
    by_cases h1 : thr < key n <;> by_cases h2 : key n = thr <;> by_cases h3 : thr ≤ key n <;>
      simp [h1, h2, h3] <;> omega

/-- `aboveCount = atLeastCount(thr+1)`. -/
theorem above_eq_atLeast_succ (n : Nat) : aboveCount key thr n = atLeastCount key (thr + 1) n := by
  induction n with
  | zero => simp [atLeastCount, aboveCount, prefixCount]
  | succ n ih =>
    simp only [atLeastCount, aboveCount, prefixCount] at *
    by_cases h1 : thr < key n <;> by_cases h3 : thr + 1 ≤ key n <;> simp [h1, h3] <;> omega

/-- The binary-lifted threshold yields `0 < budget ≤ equalCount`. -/
theorem lifted_budget (n w : Nat) (h1 : w ≤ atLeastCount key thr n) (h2 : atLeastCount key (thr + 1) n < w) :
    aboveCount key thr n < w ∧ w ≤ aboveCount key thr n + equalCount key thr n := by
  rw [above_eq_atLeast_succ]; rw [atLeast_decompose] at h1; rw [above_eq_atLeast_succ] at h1; omega

/-- `pickCount = aboveCount + min(equalCount, budget)`. -/
theorem pickCount_formula (bud n : Nat) :
    pickCount key thr bud n = aboveCount key thr n + min (equalCount key thr n) bud := by
  induction n with
  | zero => simp [pickCount, aboveCount, equalCount, prefixCount]
  | succ n ih =>
    simp only [pickCount, aboveCount, equalCount, prefixCount, picked] at *
    by_cases h1 : thr < key n <;> by_cases h2 : key n = thr <;>
      by_cases h3 : prefixCount (fun j => decide (key j = thr)) n < bud <;> simp [h1, h2, h3] <;> omega

/-- With the correct budget the walk emits exactly `width` cells. -/
theorem pickCount_exact (n w : Nat) (h1 : w ≤ atLeastCount key thr n) (h2 : atLeastCount key (thr + 1) n < w) :
    pickCount key thr (w - aboveCount key thr n) n = w := by
  have := lifted_budget key thr n w h1 h2; rw [pickCount_formula]; omega

/-- Every picked cell dominates every unpicked cell in (score desc, index asc). -/
theorem picked_beats_unpicked (bud i j : Nat)
    (hj : picked key thr bud j) (hi : ¬ picked key thr bud i) :
    key i < key j ∨ (key i = key j ∧ j < i) := by
  unfold picked at hi hj
  rcases hj with hj | ⟨hj1, hj2⟩
  · left; omega
  · rcases Nat.lt_or_ge (key i) thr with h | h
    · left; omega
    · have hk : key i = thr := by omega
      have hr : bud ≤ equalCount key thr i := by
        rcases Nat.lt_or_ge (equalCount key thr i) bud with h' | h'
        · exact absurd (Or.inr ⟨hk, h'⟩) hi
        · exact h'
      right; refine ⟨by omega, ?_⟩
      rcases Nat.lt_or_ge j i with h' | h'
      · exact h'
      · have := prefixCount_weakly_increasing (fun j => decide (key j = thr)) h'
        simp only [equalCount] at *; omega

/-- The old `c_gt + rank < budget` rule drops equal cells when `budget ≤ c_gt`. -/
theorem old_rule_drops_equal (bud cgt j : Nat) (h : bud ≤ cgt) :
    ¬ (cgt + equalCount key thr j < bud) := by omega

/-- With `0 < budget ≤ c_gt` the correct rule picks the first equal cell that the old rule misses. -/
theorem old_rule_witness (bud cgt j : Nat) (hb : 0 < bud) (hc : bud ≤ cgt)
    (hk : key j = thr) (h0 : equalCount key thr j = 0) :
    picked key thr bud j ∧ ¬ (cgt + equalCount key thr j < bud) :=
  ⟨Or.inr ⟨hk, by omega⟩, by omega⟩

/-- When `c_gt = 0` both rules coincide (why all-equal fixtures passed). -/
theorem old_rule_ok_all_equal (bud j : Nat) :
    (0 + equalCount key thr j < bud) ↔ (equalCount key thr j < bud) := by omega

end topk

-- § attention

/-- GQA head mapping: query head `h` reads KV head `h / (qHeads / kvHeads)`. -/
def kvGroup (qh kvh h : Nat) : Nat := h / (qh / kvh)

/-- Every query head maps to a valid KV head. -/
theorem kvGroup_in_range (g : Geom) (hv : g.legal) (h : Nat) (hh : h < g.qHeads) :
    kvGroup g.qHeads g.kvHeads h < g.kvHeads := by
  have hq := legal_ratio_pos g hv; have he := legal_groups_cover g hv
  exact (Nat.div_lt_iff_lt_mul hq).2 (by rw [Nat.mul_comm, he]; exact hh)

/-- The mapping is NOT `h % kvHeads`. -/
theorem kvGroup_not_mod : kvGroup 24 2 1 ≠ 1 % 2 := by decide

/-- Running max over the first `n` scores. -/
def runMax (w : Nat → Int) : Nat → Int
  | 0 => w 0
  | n + 1 => max (runMax w n) (w n)

/-- Every score is at most the running max → `exp(w[j] - M) ≤ 1`. -/
theorem score_le_max (w : Nat → Int) (n j : Nat) (hj : j < n) : w j - runMax w n ≤ 0 := by
  induction n with
  | zero => omega
  | succ n ih => simp only [runMax]; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with h | h
                 · have := ih h; omega
                 · subst h; omega

/-- For hdim=256 the scale 1/sqrt(256) is exactly 1/16. -/
theorem scale_256 : 16 * 16 = 256 := by decide

/-- Empty selection → output zeros. -/
def zeroOutput (hd : Nat) : List Int := List.replicate hd 0

/-- The zero output has length hdim and all entries are 0. -/
theorem zeroOutput_spec (hd : Nat) : (zeroOutput hd).length = hd ∧ ∀ x ∈ zeroOutput hd, x = 0 := by
  simp [zeroOutput]

/-- Shared memory layout: `red` at `[0,32)`, scores at `[32, 32+n_ids)`. -/
theorem smem_layout (nIds maxIds j : Nat) (hn : nIds ≤ maxIds) (hj : j < nIds) :
    32 ≤ 32 + j ∧ 32 + j < maxIds + 32 := ⟨Nat.le_add_right _ _, by omega⟩

/-- Gathered-key row stays inside the scratch allocation. -/
theorem scratch_in_bounds (nIds nKv hd j kv i : Nat)
    (hj : j < nIds) (hk : kv < nKv) (hi : i < hd) :
    (j * nKv + kv) * hd + i < nIds * nKv * hd := by
  suffices h : j * nKv + kv < nIds * nKv by
    calc (j * nKv + kv) * hd + i
        < (j * nKv + kv) * hd + hd := by omega
      _ = (j * nKv + kv + 1) * hd := by ring
      _ ≤ nIds * nKv * hd := Nat.mul_le_mul_right _ h
  calc j * nKv + kv < j * nKv + nKv := by omega
    _ = (j + 1) * nKv := by ring
    _ ≤ nIds * nKv := Nat.mul_le_mul_right _ hj

-- § gate

/-- Gate element: second half of query row `h` (total width `2*hdim`). -/
def sigIdx (hd h d : Nat) : Nat := (2 * h + 1) * hd + d

/-- The gate index lies in row h's second half, not its query half. -/
theorem sigIdx_in_second_half (hd h d : Nat) (hdd : d < hd) :
    h * (2 * hd) + hd ≤ sigIdx hd h d ∧ sigIdx hd h d < (h + 1) * (2 * hd) := by
  unfold sigIdx
  constructor
  · nlinarith
  · nlinarith

-- § numerics

/-- f16 bit pattern from (sign, exponent, mantissa). -/
def halfBits (s e m : Nat) : Nat := (s * 32 + e) * 1024 + m

/-- 1.0 is 0x3C00; 0x3C01 (from __float2half) is a different value. -/
theorem half_one : halfBits 0 15 0 = 0x3C00 ∧ halfBits 0 15 1 ≠ 0x3C00 := by decide

/-- Coarse rounding (multiples of 4) standing for finite-precision addition. -/
def coarseRound (x : Int) : Int := x / 4 * 4

/-- Rounded addition is not associative → pool must add in cell order. -/
theorem rounded_add_nonassoc :
    coarseRound (coarseRound (2 + 2) + 1) ≠ coarseRound (2 + coarseRound (2 + 1)) := by decide

/-- FMA contraction changes the result; __dmul_rn/__dadd_rn prevent it. -/
theorem fma_changes_result : coarseRound (2 + coarseRound 3) ≠ coarseRound (2 + 3) := by decide

/-- Single-precision intrinsics round coarser than the value. -/
theorem coarse_moves : coarseRound 5 ≠ 5 := by decide

end Baloon.QsaCache

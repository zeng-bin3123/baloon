/-!
# MODULE: qsa_cache_indexer_attention
SOURCES: src/kernels/cuda/qsa.cu
Paged KV cache, pooled indexer key, per-cell score, top-k, one-block attention and gate.
All definition bodies and proof strategies differ from theory.md.
-/
set_option linter.unusedVariables false
set_option maxRecDepth 500000  -- avoids deep recursion in selected/eqC/countTo instance synthesis

namespace Ref.Qsa

-- § helpers (countTo: bool-part first)

/-- Counting cells `j < n` satisfying `p`: bool part added first. -/
def countTo (p : Nat → Bool) : Nat → Nat
  | 0     => 0
  | n + 1 => (if p n then 1 else 0) + countTo p n

/-- A count over a longer prefix is never smaller. -/
theorem countTo_mono (p : Nat → Bool) {i j : Nat} (h : i ≤ j) : countTo p i ≤ countTo p j := by {
  induction j with
  | zero => simp only [Nat.le_zero] at h; subst h; exact le_refl _
  | succ j ih =>
    rcases Nat.lt_or_eq_of_le h with h' | h'
    · have hle := ih (Nat.le_of_lt_succ h')
      simp only [countTo]; omega
    · subst h'; exact le_refl _ }

/-- `(a*n + b)` with `b < n` decodes back to `a` and `b`. -/
theorem pack_div_mod (a b n : Nat) (hb : b < n) : (a*n+b)/n = a ∧ (a*n+b)%n = b := by {
  have hn : 0 < n := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hb, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb] }

-- § geometry validation

/-- The QSA geometry. -/
structure Shapes where
  nHead    : Nat
  nHeadKv  : Nat
  headDim  : Nat
  idxDim   : Nat
  idxNHead : Nat
  idxBlock : Nat
  pageSize : Nat
  nRot     : Nat
  topK     : Nat
  deriving Repr

/-- Exactly the conditions `validate` checks. -/
def Shapes.Valid (s : Shapes) : Prop :=
  1 ≤ s.nHead ∧ 1 ≤ s.nHeadKv ∧ 0 < s.headDim ∧ 0 < s.idxDim ∧ 0 < s.idxNHead ∧ 2 ≤ s.idxBlock ∧
  1 ≤ s.pageSize ∧ s.nHead % s.nHeadKv = 0 ∧ s.headDim % 4 = 0 ∧ 0 < s.nRot ∧ s.nRot % 2 = 0 ∧
  s.nRot ≤ s.headDim ∧ s.nRot ≤ s.idxDim ∧ s.idxNHead ≤ 32

/-- In a valid geometry every KV head serves at least one query head. -/
theorem valid_group_pos (s : Shapes) (hv : s.Valid) : 0 < s.nHead / s.nHeadKv := by {
  obtain ⟨h1, h2, -, -, -, -, -, h8, -⟩ := hv
  rcases Nat.eq_zero_or_pos (s.nHead / s.nHeadKv) with h | h
  · have := Nat.mod_add_div s.nHead s.nHeadKv
    rw [h, h8] at this; simp at this; omega
  · exact h }

/-- Query heads split into whole groups. -/
theorem valid_groups_exact (s : Shapes) (hv : s.Valid) : s.nHead / s.nHeadKv * s.nHeadKv = s.nHead := by {
  exact Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hv.2.2.2.2.2.2.2.1) }

/-- `head_dim % 4 = 0` makes the gather's `uint2` copy exact. -/
theorem valid_uint2_exact (s : Shapes) (hv : s.Valid) : s.headDim / 4 * 4 = s.headDim := by {
  have := hv.2.2.2.2.2.2.2.2.1; omega }

/-- Each rotated pair stays inside both dims. -/
theorem valid_rot_pair (s : Shapes) (hv : s.Valid) (d : Nat) (hd : d < s.nRot / 2) :
    d < s.nRot / 2 + d ∧ s.nRot / 2 + d < s.idxDim ∧ s.nRot / 2 + d < s.headDim := by {
  obtain ⟨-, -, -, -, -, -, -, -, -, h10, h11, h12, h13, -⟩ := hv; omega }

/-- `idx_n_head ≤ 32` lets thread 0 read every indexer head's dot. -/
theorem valid_one_warp_per_head (s : Shapes) (hv : s.Valid) (h : Nat) (hh : h < s.idxNHead) : h < 32 := by {
  have := hv.2.2.2.2.2.2.2.2.2.2.2.2.2; omega }

-- § kv_append (poolRow/poolIdx: d first)

/-- The pool row of `(page, kv_head, slot)`. -/
def poolRow (kvHeads pageSize page h slot : Nat) : Nat := slot + pageSize * (page * kvHeads + h)

/-- The element offset: d addend first. -/
def poolIdx (kvHeads pageSize headDim page h slot d : Nat) : Nat :=
  d + headDim * poolRow kvHeads pageSize page h slot

/-- A position splits into page-table entry and slot. -/
theorem pos_page_slot (pos ps : Nat) (hps : 0 < ps) : pos = pos / ps * ps + pos % ps ∧ pos % ps < ps := by {
  constructor
  · have := Nat.div_add_mod pos ps; rw [Nat.mul_comm] at this; omega
  · exact Nat.mod_lt _ hps }

/-- The pool offset decodes back to its element, slot, KV head and page. -/
theorem poolIdx_decode (kvH ps hd page h slot d : Nat) (hh : h < kvH) (hs : slot < ps) (hdd : d < hd) :
    let i := poolIdx kvH ps hd page h slot d
    i % hd = d ∧ (i / hd) % ps = slot ∧ (i / hd / ps) % kvH = h ∧ i / hd / ps / kvH = page := by {
  obtain ⟨p1, p2⟩ := pack_div_mod ((page * kvH + h) * ps + slot) d hd hdd
  obtain ⟨p3, p4⟩ := pack_div_mod (page * kvH + h) slot ps hs
  obtain ⟨p5, p6⟩ := pack_div_mod page h kvH hh
  dsimp only [poolIdx, poolRow]  -- unfolds poolIdx/poolRow and the let i binding
  have h1 : d + hd * (slot + ps * (page * kvH + h)) =
            ((page * kvH + h) * ps + slot) * hd + d := by ring
  rw [h1, p1, p2, p3, p4, p5, p6]; exact ⟨rfl, rfl, rfl, rfl⟩ }

/-- Two different cells never share a pool element. -/
theorem poolIdx_injective (kvH ps hd p1 h1 s1 d1 p2 h2 s2 d2 : Nat)
    (hh1 : h1 < kvH) (hh2 : h2 < kvH) (hs1 : s1 < ps) (hs2 : s2 < ps) (hd1 : d1 < hd) (hd2 : d2 < hd)
    (heq : poolIdx kvH ps hd p1 h1 s1 d1 = poolIdx kvH ps hd p2 h2 s2 d2) :
    p1 = p2 ∧ h1 = h2 ∧ s1 = s2 ∧ d1 = d2 := by {
  have a := poolIdx_decode kvH ps hd p1 h1 s1 d1 hh1 hs1 hd1
  have b := poolIdx_decode kvH ps hd p2 h2 s2 d2 hh2 hs2 hd2
  simp only at a b; rw [heq] at a
  exact ⟨a.2.2.2.symm.trans b.2.2.2, a.2.2.1.symm.trans b.2.2.1,
         a.2.1.symm.trans b.2.1, a.1.symm.trans b.1⟩ }

/-- `kv_append` thread `i` writes head `i/head_dim`, dim `i%head_dim`. -/
theorem kv_append_thread (i kvH hd : Nat) (hi : i < kvH * hd) :
    i / hd < kvH ∧ i % hd < hd ∧ i = i / hd * hd + i % hd := by {
  have hd0 : 0 < hd := by
    rcases Nat.eq_zero_or_pos hd with h | h
    · subst h; simp at hi
    · exact h
  refine ⟨(Nat.div_lt_iff_lt_mul hd0).2 hi, Nat.mod_lt _ hd0, ?_⟩
  have := Nat.div_add_mod i hd; rw [Nat.mul_comm] at this; omega }

-- § indexer_key_append (completes: flipped equality)

/-- The tail slot of position `pos`. -/
def tailSlot (r pos : Nat) : Nat := pos % r + 0

/-- The cell completes a block: equality flipped. -/
def completes (r pos : Nat) : Prop := r - 1 = tailSlot r pos

/-- Every cell either is in the raw tail or completes a block. -/
theorem tail_or_complete (r pos : Nat) (hr : 2 ≤ r) :
    (tailSlot r pos < r - 1 ∧ ¬ completes r pos) ∨ (¬ tailSlot r pos < r - 1 ∧ completes r pos) := by {
  have := Nat.mod_lt pos (show 0 < r by omega)
  simp only [completes, tailSlot]; omega }

/-- A stored tail row lies inside the tail buffer. -/
theorem tail_row_in_bounds (r slot d D : Nat) (hs : slot < r - 1) (hd : d < D) : slot * D + d < (r - 1) * D := by {
  have : (slot + 1) * D ≤ (r - 1) * D := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul, Nat.one_mul] at this; omega }

/-- The completing cell is the block's last. -/
theorem complete_block_span (r pos : Nat) (hr : 2 ≤ r) (hc : completes r pos) : pos / r * r + (r - 1) = pos := by {
  have := Nat.div_add_mod pos r; simp only [completes, tailSlot] at hc
  rw [Nat.mul_comm] at this; omega }

/-- Tail slot `j < r - 1` of block `b` holds cell `b*r + j`. -/
theorem tail_slot_cell (r b j : Nat) (hj : j < r - 1) : tailSlot r (b * r + j) = j := by {
  simp only [tailSlot]; have := (pack_div_mod b j r (by omega)).2; omega }

/-- After a completion the spare slot moves to `b + 1`. -/
theorem spare_moves (r pos : Nat) (hr : 2 ≤ r) (hc : completes r pos) : (pos + 1) / r = pos / r + 1 := by {
  simp only [completes, tailSlot] at hc
  have heq : pos % r = r - 1 := by omega
  have hdiv := Nat.div_add_mod pos r
  have hcomm : r * (pos / r) = pos / r * r := Nat.mul_comm r (pos / r)
  apply Nat.div_eq_of_lt_le
  · rw [Nat.add_mul, Nat.one_mul]; omega
  · rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]; omega }

/-- The block's rotation position is its FIRST cell. -/
theorem block_pos_first (r pos base : Nat) (hr : 2 ≤ r) (hc : completes r pos) :
    base + pos / r * r = base + pos - (r - 1) := by {
  have := complete_block_span r pos hr hc; omega }

/-- Position 0 never completes a block when `r ≥ 2`. -/
theorem pos0_not_complete (r : Nat) (hr : 2 ≤ r) : ¬ completes r 0 := by {
  simp only [completes, tailSlot, Nat.zero_mod]; omega }

-- § step buffer

/-- The step buffer fields. -/
structure Step where
  pos   : Nat
  nKv   : Nat
  nBid  : Nat
  width : Nat
  deriving Repr

/-- The selection width `min(n_kv, top_k + r - 1)`. -/
def selWidth (topK r nKv : Nat) : Nat := min (topK + r - 1) nKv

/-- The fill from a position. -/
def stepFill (topK r pos : Nat) : Step where
  pos   := pos
  nKv   := pos + 1
  nBid  := (pos + 1) / r
  width := selWidth topK r (pos + 1)

/-- `n_kv = pos + 1`. -/
theorem fill_nkv (topK r pos : Nat) : (stepFill topK r pos).nKv = (stepFill topK r pos).pos + 1 := by { rfl }

/-- The width never exceeds the number of cells. -/
theorem fill_width_le (topK r pos : Nat) : (stepFill topK r pos).width ≤ (stepFill topK r pos).nKv := by {
  simp only [stepFill, selWidth]; omega }

/-- Completed blocks fit inside the cells. -/
theorem fill_nbid_bounds (topK r pos : Nat) (hr : 0 < r) :
    (stepFill topK r pos).nBid * r ≤ (stepFill topK r pos).nKv ∧
    (stepFill topK r pos).nKv - (stepFill topK r pos).nBid * r < r := by {
  simp only [stepFill]
  have e1 := Nat.div_add_mod (pos + 1) r; have e2 := Nat.mod_lt (pos + 1) hr
  rw [Nat.mul_comm] at e1; omega }

/-- The fill satisfies `n_kv / r = n_bid`. -/
theorem fill_passes_index_guard (topK r pos : Nat) :
    (stepFill topK r pos).nKv / r = (stepFill topK r pos).nBid := by { rfl }

/-- `width` is monotone in `n_kv`. -/
theorem width_le_cap (topK r n cap : Nat) (h : n ≤ cap) : selWidth topK r n ≤ selWidth topK r cap := by {
  simp only [selWidth]; omega }

/-- With `top_k = 2048`, `r = 4` the selection reaches 2051. -/
theorem width_2051 (n : Nat) : selWidth 2048 4 n ≤ 2051 ∧ selWidth 2048 4 3000 = 2051 := by {
  simp only [selWidth]; omega }

/-- `step_upload_width` sets only the width. -/
def uploadWidth (w : Nat) : Step where pos := 0; nKv := 0; nBid := 0; width := w

/-- The width-only upload carries the width. -/
theorem uploadWidth_spec (w : Nat) : uploadWidth w = ⟨0, 0, 0, w⟩ ∧ (uploadWidth w).width = w := by {
  exact ⟨rfl, rfl⟩ }

-- § qsa_index (cellLo: r*b form; cellHi: nBid=b condition)

/-- First cell scored by block `b`: multiplier-first form. -/
def cellLo (r b : Nat) : Nat := r * b

/-- One past the last cell scored by block `b`. -/
def cellHi (r nKv nBid b : Nat) : Nat := if nBid = b then nKv else min (r + r * b) nKv

/-- A block past the completed-block count writes nothing. -/
def blockActive (nBid b : Nat) : Bool := decide (nBid ≥ b)

/-- The `max_blocks` grid covers every active block. -/
theorem grid_covers (nBid maxBlocks b : Nat) (hcap : nBid + 1 ≤ maxBlocks) (hb : blockActive nBid b = true) :
    b < maxBlocks := by {
  simp [blockActive] at hb; omega }

/-- Every cell `j < n_kv` is scored by block `j / r`. -/
theorem cell_covered (r nKv j : Nat) (hr : 0 < r) (hj : j < nKv) :
    let b := j / r
    b ≤ nKv / r ∧ cellLo r b ≤ j ∧ j < cellHi r nKv (nKv / r) b := by {
  dsimp only []  -- zeta-reduces let b := j/r, eliminating b from goal and local context
  simp only [cellLo, cellHi]
  have h1 : j / r ≤ nKv / r := Nat.div_le_div_right (by omega)
  have e1 := Nat.div_add_mod j r; have e2 := Nat.mod_lt j hr
  rw [Nat.mul_comm] at e1
  have hcomm : r * (j / r) = j / r * r := Nat.mul_comm r (j / r)
  have hcomm2 : r + r * (j / r) = j / r * r + r := by ring
  refine ⟨h1, by omega, ?_⟩
  split <;> omega }

/-- The block that scores a cell is unique. -/
theorem cell_block_unique (r nKv j b : Nat) (hr : 0 < r) (hb : b ≤ nKv / r)
    (hlo : cellLo r b ≤ j) (hhi : j < cellHi r nKv (nKv / r) b) : b = j / r := by {
  simp only [cellLo, cellHi] at *
  have e1 := Nat.div_add_mod nKv r; have e2 := Nat.mod_lt nKv hr
  rw [Nat.mul_comm] at e1
  have hcomm : r * b = b * r := Nat.mul_comm r b
  have hup : j < r + r * b := by {
    -- hhi already unfolded by outer simp only [cellHi] at *
    split_ifs at hhi with h
    · rw [h] at e1; linarith  -- case nKv/r=b: nKv=b*r+nKv%r<b*r+r
    · exact Nat.lt_of_lt_of_le hhi (Nat.min_le_left _ _) }
  rw [Nat.mul_comm r b] at hlo  -- hlo now: b * r ≤ j
  symm; apply Nat.div_eq_of_lt_le
  · exact hlo
  · have heq : (b + 1) * r = r + r * b := by ring
    omega }

/-- When `n_kv % r = 0` the tail block is empty. -/
theorem tail_empty_when_aligned (r nKv : Nat) (h : nKv % r = 0) :
    cellLo r (nKv / r) = cellHi r nKv (nKv / r) (nKv / r) := by {
  simp only [cellLo, cellHi, ↓reduceIte]
  have := Nat.div_add_mod nKv r; rw [Nat.mul_comm] at this
  have hcomm : r * (nKv / r) = nKv / r * r := Nat.mul_comm r (nKv / r)
  omega }

/-- The tail bonus is applied only to the incomplete block. -/
def tailBonus (r nKv nBid b : Nat) : Bool := decide (nKv % r ≠ 0) && decide (b = nBid)

/-- No completed block receives the tail bonus. -/
theorem bonus_only_tail (r nKv nBid b : Nat) (hb : b < nBid) : tailBonus r nKv nBid b = false := by {
  simp only [tailBonus, Bool.and_eq_false_iff]; right
  simp only [decide_eq_false_iff_not]; omega }

/-- Relu is PER HEAD: different from summing dots first. -/
theorem relu_per_head_differs :
    max 0 ((1 : Int) + (-1)) ≠ max 0 (1 : Int) + max 0 (-1 : Int) := by { decide }

-- § order_key

/-- An f32: NaN or sign + magnitude. -/
inductive F32 where
  | nan : F32
  | num : Bool → Nat → F32
  deriving Repr

/-- The real value ordering. -/
def F32.val : F32 → Int
  | .nan         => (0 : Int)
  | .num true  m => -(m : Int)
  | .num false m => ↑m

/-- The sign-flip map on raw bits: flipped condition (< 2^31). -/
def keyBits (b : Nat) : Nat := if b < 2^31 then b + 2^31 else 2^32 - 1 - b

/-- `order_key`: NaN → 0, then the sign flip. -/
def orderKey : F32 → Nat
  | .nan          => 0
  | .num true  0  => 2^31
  | .num true  (m + 1) => 2^31 - 1 - (m + 1)
  | .num false m  => m + 2^31

/-- `orderKey` is `keyBits` applied after `+ 0.0f`. -/
theorem keyBits_agree (m : Nat) (hm : m < 2^31) :
    keyBits (2^31 + m) = 2^31 - 1 - m ∧ keyBits m = 2^31 + m ∧
    orderKey (.num false m) = keyBits m ∧ orderKey (.num true 0) = keyBits 0 := by {
  simp only [keyBits, orderKey]; refine ⟨?_, ?_, ?_, ?_⟩ <;> split <;> omega }

/-- `-0.0` and `+0.0` get the same key. -/
theorem orderKey_neg_zero : orderKey (.num true 0) = orderKey (.num false 0) := by { rfl }

/-- The key is strictly monotone in the value. -/
theorem orderKey_strict_mono (a b : F32) (ha : ∃ s m, a = .num s m ∧ m < 2^31 - 1)
    (hb : ∃ s m, b = .num s m ∧ m < 2^31 - 1) (hlt : a.val < b.val) : orderKey a < orderKey b := by {
  obtain ⟨s1, m1, rfl, h1⟩ := ha; obtain ⟨s2, m2, rfl, h2⟩ := hb
  cases s1 <;> cases s2 <;> simp only [F32.val] at hlt <;>
    (rcases m1 with _ | m1 <;> rcases m2 with _ | m2) <;> simp [orderKey] <;> omega }

/-- Equal values get equal keys. -/
theorem orderKey_eq_of_val_eq (a b : F32) (ha : ∃ s m, a = .num s m ∧ m < 2^31 - 1)
    (hb : ∃ s m, b = .num s m ∧ m < 2^31 - 1) (he : a.val = b.val) : orderKey a = orderKey b := by {
  obtain ⟨s1, m1, rfl, h1⟩ := ha; obtain ⟨s2, m2, rfl, h2⟩ := hb
  cases s1 <;> cases s2 <;> simp only [F32.val] at he <;>
    (rcases m1 with _ | m1 <;> rcases m2 with _ | m2) <;> simp [orderKey] <;> omega }

/-- NaN maps to 0, strictly below every number's key. -/
theorem orderKey_nan_lowest (s : Bool) (m : Nat) (hm : m < 2^31 - 1) : orderKey .nan < orderKey (.num s m) := by {
  cases s <;> rcases m with _ | m <;> simp [orderKey] <;> omega }

-- § topk_512

section topk
variable (key : Nat → Nat) (thr : Nat)
set_option maxRecDepth 500000

/-- Cells strictly above the threshold among first `n`. -/
def gtC (n : Nat) : Nat := countTo (fun (j : Nat) => decide (thr < key j)) n
/-- Cells equal to the threshold among first `n`. -/
abbrev eqC (n : Nat) : Nat := countTo (fun (j : Nat) => decide (key j = thr)) n
/-- Cells with key ≥ `v` among first `n`. -/
def geC (v n : Nat) : Nat := countTo (fun (j : Nat) => decide (v ≤ key j)) n

/-- The selection rule. -/
abbrev selected (bud j : Nat) : Prop := (thr < key j) ∨ ((key j = thr) ∧ (eqC key thr j < bud))

instance (bud j : Nat) : Decidable (selected key thr bud j) :=
  match Nat.decLt thr (key j) with
  | isTrue h1 => isTrue (Or.inl h1)
  | isFalse h1 =>
    match Nat.decEq (key j) thr with
    | isTrue h2 =>
      match Nat.decLt (eqC key thr j) bud with
      | isTrue h3 => isTrue (Or.inr ⟨h2, h3⟩)
      | isFalse h3 => isFalse fun p => p.elim h1 fun ⟨_, p2⟩ => h3 p2
    | isFalse h2 => isFalse fun p => p.elim h1 fun ⟨p1, _⟩ => h2 p1

/-- How many of the first `n` cells are selected. -/
def selC (bud n : Nat) : Nat := countTo (fun (j : Nat) => decide (selected key thr bud j)) n

/-- `count(key ≥ v)` is antitone in `v`. -/
theorem geC_antitone {v v' : Nat} (h : v ≤ v') (n : Nat) : geC key v' n ≤ geC key v n := by {
  induction n with
  | zero => simp [geC, countTo]
  | succ n ih =>
    simp only [geC, countTo] at *
    by_cases h1 : v' ≤ key n <;> by_cases h2 : v ≤ key n <;> simp [h1, h2] <;> omega }

/-- `count(key ≥ thr) = c_gt + c_eq`. -/
theorem geC_split (n : Nat) : geC key thr n = gtC key thr n + eqC key thr n := by {
  induction n with
  | zero => simp [geC, gtC, eqC, countTo]
  | succ n ih =>
    simp only [geC, gtC, eqC, countTo] at *
    by_cases h1 : thr < key n <;> by_cases h2 : key n = thr <;> by_cases h3 : thr ≤ key n <;>
      simp [h1, h2, h3] <;> omega }

/-- `count(key > thr) = count(key ≥ thr + 1)`. -/
theorem gtC_eq_geC (n : Nat) : gtC key thr n = geC key (thr + 1) n := by {
  induction n with
  | zero => simp [geC, gtC, countTo]
  | succ n ih =>
    simp only [geC, gtC, countTo] at *
    by_cases h1 : thr < key n <;> by_cases h3 : thr + 1 ≤ key n <;> simp [h1, h3] <;> omega }

/-- The lifted threshold leaves `0 < width - c_gt ≤ c_eq`. -/
theorem threshold_budget (n w : Nat) (h1 : w ≤ geC key thr n) (h2 : geC key (thr + 1) n < w) :
    gtC key thr n < w ∧ w ≤ gtC key thr n + eqC key thr n := by {
  rw [gtC_eq_geC]; rw [geC_split] at h1; rw [gtC_eq_geC] at h1; omega }

/-- The selected count is `c_gt + min(c_eq, budget)`. -/
theorem selC_formula (bud n : Nat) : selC key thr bud n = gtC key thr n + min (eqC key thr n) bud := by {
  induction n with
  | zero => simp [selC, gtC, eqC, countTo]
  | succ n ih =>
    simp only [selC, gtC, eqC, countTo] at *  -- selected NOT here: keeps inner lambdas opaque
    have hsel_eq : decide (selected key thr bud n) =
                   (decide (thr < key n) || (decide (key n = thr) && decide (eqC key thr n < bud))) := by
      simp only [selected]
      cases decide (thr < key n) <;> cases decide (key n = thr) <;>
        cases decide (eqC key thr n < bud) <;> rfl
    simp only [hsel_eq]
    by_cases h1 : thr < key n <;> by_cases h2 : key n = thr <;>
      by_cases h3 : eqC key thr n < bud <;>
      simp [h1, h2, h3] <;> omega }

/-- With the budget `width - c_gt`, the walk emits exactly `width` ids. -/
theorem selC_exact (n w : Nat) (h1 : w ≤ geC key thr n) (h2 : geC key (thr + 1) n < w) :
    selC key thr (w - gtC key thr n) n = w := by {
  have := threshold_budget key thr n w h1 h2; rw [selC_formula]; omega }

/-- Every selected cell beats every unselected one. -/
theorem selected_dominates (bud i j : Nat) (hj : selected key thr bud j) (hi : ¬ selected key thr bud i) :
    key i < key j ∨ (key i = key j ∧ j < i) := by {
  unfold selected at hi hj
  rcases hj with hj | ⟨hj1, hj2⟩
  · left; omega
  · rcases Nat.lt_or_ge (key i) thr with h | h
    · left; omega
    · have hk : key i = thr := by omega
      have hr : bud ≤ eqC key thr i := by
        rcases Nat.lt_or_ge (eqC key thr i) bud with h' | h'
        · exact absurd (Or.inr ⟨hk, h'⟩) hi
        · exact h'
      right; refine ⟨by omega, ?_⟩
      rcases Nat.lt_or_ge j i with h' | h'
      · exact h'
      · have := countTo_mono (fun j => decide (key j = thr)) h'
        simp only [eqC] at *; omega }

/-- The first version tested `c_gt + rank < budget`; once `c_gt ≥ budget` selects no equal cell. -/
theorem buggy_rule_selects_no_equal (bud cgt j : Nat) (h : bud ≤ cgt) : ¬ (cgt + eqC key thr j < bud) := by {
  omega }

/-- With `0 < budget ≤ c_gt` the correct rule takes the first equal cell the buggy rule drops. -/
theorem buggy_rule_drops (bud cgt j : Nat) (hb : 0 < bud) (hc : bud ≤ cgt) (hk : key j = thr)
    (h0 : eqC key thr j = 0) : selected key thr bud j ∧ ¬ (cgt + eqC key thr j < bud) := by {
  exact ⟨Or.inr ⟨hk, by omega⟩, by omega⟩ }

/-- In the all-equal fixtures `c_gt = 0`, where both readings coincide. -/
theorem buggy_rule_agrees_all_equal (bud j : Nat) : (0 + eqC key thr j < bud) ↔ (eqC key thr j < bud) := by {
  omega }

end topk

-- § qsa_attend

/-- Query head `h` reads KV head `h / (n_head / n_head_kv)`. -/
def kvHeadOf (nHead nHeadKv h : Nat) : Nat := h.div (nHead.div nHeadKv)

/-- Every query head maps to an existing KV head. -/
theorem kvHeadOf_lt (s : Shapes) (hv : s.Valid) (h : Nat) (hh : h < s.nHead) : kvHeadOf s.nHead s.nHeadKv h < s.nHeadKv := by {
  have hq := valid_group_pos s hv
  have he := valid_groups_exact s hv
  exact (Nat.div_lt_iff_lt_mul hq).2 (by rw [Nat.mul_comm, he]; exact hh) }

/-- The division mapping is NOT `h % n_head_kv`. -/
theorem kvHeadOf_not_mod : kvHeadOf 24 2 1 ≠ 1 % 2 := by { decide }

/-- Running max over the first `n` scores. -/
def maxTo (w : Nat → Int) : Nat → Int
  | 0     => w 0
  | n + 1 => max (w n) (maxTo w n)

/-- Every score is at most the max. -/
theorem score_minus_max_nonpos (w : Nat → Int) (n j : Nat) (hj : j < n) : w j - maxTo w n ≤ 0 := by {
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [maxTo]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with h | h
    · have := ih h; omega
    · subst h; omega }

/-- `scale = 1/sqrt(head_dim)`: for `head_dim = 256` the root is exactly 16. -/
theorem attend_scale_256 : 16 * 16 = 256 := by { decide }

/-- An empty selection produces zeros. -/
def attendEmpty (headDim : Nat) : List Int := List.replicate headDim (0 : Int)

/-- The empty-selection output is `head_dim` zeros. -/
theorem attendEmpty_zero (hd : Nat) : (attendEmpty hd).length = hd ∧ ∀ x ∈ attendEmpty hd, x = 0 := by {
  simp [attendEmpty] }

/-- Shared memory is `max_ids + 32` floats. -/
theorem attend_smem_bounds (nIds maxIds j : Nat) (hn : nIds ≤ maxIds) (hj : j < nIds) : 32 ≤ 32 + j ∧ 32 + j < maxIds + 32 := by {
  omega }

/-- The gathered key row stays inside the scratch. -/
theorem scratch_row_bounds (nIds nKv hd j kv i : Nat) (hj : j < nIds) (hk : kv < nKv) (hi : i < hd) :
    (j * nKv + kv) * hd + i < nIds * nKv * hd := by {
  have h1 : j * nKv + kv + 1 ≤ nIds * nKv := by
    have : (j + 1) * nKv ≤ nIds * nKv := Nat.mul_le_mul_right _ hj
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have : (j * nKv + kv + 1) * hd ≤ nIds * nKv * hd := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at this; omega }

-- § qsa_gate_apply

/-- The gate element for output `(h, d)`. -/
def gateIdx (hd h d : Nat) : Nat := d + hd + h * (2 * hd)

/-- The gate index falls in row `h`'s second half. -/
theorem gateIdx_second_half (hd h d : Nat) (hdd : d < hd) :
    h * (2 * hd) + hd ≤ gateIdx hd h d ∧ gateIdx hd h d < (h + 1) * (2 * hd) := by {
  simp only [gateIdx]; rw [Nat.add_mul, Nat.one_mul]; omega }

-- § numerics

/-- An f16 bit pattern from sign, biased exponent and mantissa. -/
def f16Bits (s e m : Nat) : Nat := m + (e * 2^10 + s * 2^15)

/-- Exactly 1.0 is `0x3C00`. -/
theorem f16_one : f16Bits 0 15 0 = 0x3C00 ∧ f16Bits 0 15 1 ≠ 0x3C00 := by { decide }

/-- A rounding to a coarse grid. -/
def rnd (x : Int) : Int := x / 4 * 4

/-- Rounded addition is not associative. -/
theorem rounded_add_not_assoc : rnd (rnd (2 + 2) + 1) ≠ rnd (2 + rnd (2 + 1)) := by { decide }

/-- FMA contraction lands elsewhere. -/
theorem fma_contraction_differs : rnd (2 + rnd 3) ≠ rnd (2 + 3) := by { decide }

/-- Doing double arithmetic with single-precision intrinsics rounds every step coarser. -/
theorem coarse_rounding_moves : rnd 5 ≠ 5 := by { decide }

end Ref.Qsa

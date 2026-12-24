/-!
# MODULE: qsa_cache_indexer_attention
SOURCES: src/kernels/cuda/qsa.cu
Paged KV cache, pooled indexer key, per-cell score, top-k, attention, sigmoid gate for QSA.
-/
set_option linter.unusedVariables false

namespace Ref.Qsa

/-- Counting cells `j < n` satisfying `p`. -/
def countTo (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => (if p n then 1 else 0) + countTo p n

/-- A count over a longer prefix is never smaller. -/
theorem countTo_mono (p : Nat → Bool) {i j : Nat} (h : i ≤ j) : countTo p i ≤ countTo p j := by
  induction j with
  | zero => have : i = 0 := Nat.eq_zero_of_le_zero h; subst this; exact Nat.le_refl _
  | succ j ih =>
    by_cases heq : i = j.succ
    · subst heq; exact Nat.le_refl _
    · have hlt : i ≤ j := Nat.lt_succ_iff.mp (Nat.lt_of_le_of_ne h heq)
      calc countTo p i ≤ countTo p j := ih hlt
        _ ≤ countTo p (j + 1) := by simp only [countTo]; omega

/-- `(a*n + b)` with `b < n` decodes back to `a` and `b`. -/
theorem pack_div_mod (a b n : Nat) (hb : b < n) : (a*n+b)/n = a ∧ (a*n+b)%n = b := by
  have hn : 0 < n := by omega
  refine ⟨?_, ?_⟩
  · conv_lhs => rw [Nat.add_comm]
    rw [Nat.add_mul_div_right b a hn, Nat.div_eq_of_lt hb, Nat.zero_add]
  · conv_lhs => rw [Nat.add_comm]
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

-- § geometry

/-- The QSA geometry. -/
structure Shapes where
  mk ::
  nHead : Nat
  nHeadKv : Nat
  headDim : Nat
  idxDim : Nat
  idxNHead : Nat
  idxBlock : Nat
  pageSize : Nat
  nRot : Nat
  topK : Nat

/-- Exactly the conditions `validate` checks. -/
def Shapes.Valid (s : Shapes) : Prop :=
  0 < s.nHead ∧ 0 < s.nHeadKv ∧ 0 < s.headDim ∧ 0 < s.idxDim ∧ 0 < s.idxNHead ∧ 2 ≤ s.idxBlock ∧
  1 ≤ s.pageSize ∧ s.nHeadKv ∣ s.nHead ∧ s.headDim % 4 = 0 ∧ 0 < s.nRot ∧ s.nRot % 2 = 0 ∧
  s.nRot ≤ s.headDim ∧ s.nRot ≤ s.idxDim ∧ s.idxNHead ≤ 32

/-- In a valid geometry every KV head serves at least one query head. -/
theorem valid_group_pos (s : Shapes) (hv : s.Valid) : 0 < s.nHead / s.nHeadKv := by
  have h1 := hv.1; have h2 := hv.2.1
  have hdvd : s.nHeadKv ∣ s.nHead := hv.2.2.2.2.2.2.2.1
  obtain ⟨k, hk⟩ := hdvd
  have hkpos : 0 < k := by
    rcases Nat.eq_zero_or_pos k with h | h
    · subst h; simp at hk; omega
    · exact h
  rw [hk, Nat.mul_div_cancel_left k h2]; exact hkpos

/-- `n_head % n_head_kv = 0` means query heads split into whole groups. -/
theorem valid_groups_exact (s : Shapes) (hv : s.Valid) : s.nHead / s.nHeadKv * s.nHeadKv = s.nHead :=
  Nat.div_mul_cancel hv.2.2.2.2.2.2.2.1

/-- `head_dim % 4 = 0` makes the gather's `uint2` copy cover each row exactly. -/
theorem valid_uint2_exact (s : Shapes) (hv : s.Valid) : s.headDim / 4 * 4 = s.headDim := by
  have h := hv.2.2.2.2.2.2.2.2.1; omega

/-- `n_rot` even: each rotated pair stays inside both dims. -/
theorem valid_rot_pair (s : Shapes) (hv : s.Valid) (d : Nat) (hd : d < s.nRot / 2) :
    d < s.nRot / 2 + d ∧ s.nRot / 2 + d < s.idxDim ∧ s.nRot / 2 + d < s.headDim := by
  obtain ⟨-, -, -, -, -, -, -, -, -, h10, h11, h12, h13, -⟩ := hv
  exact ⟨by omega, by omega, by omega⟩

/-- `idx_n_head ≤ 32` lets thread 0 read every indexer head's dot. -/
theorem valid_one_warp_per_head (s : Shapes) (hv : s.Valid) (h : Nat) (hh : h < s.idxNHead) : h < 32 :=
  Nat.lt_of_lt_of_le hh hv.2.2.2.2.2.2.2.2.2.2.2.2.2

-- § kv_append

/-- The pool row of `(page, kv_head, slot)`. -/
def poolRow (kvHeads pageSize page h slot : Nat) : Nat :=
  let rowBase : Nat := page * kvHeads + h
  rowBase * pageSize + slot

/-- The element offset `row * head_dim + d`. -/
def poolIdx (kvHeads pageSize headDim page h slot d : Nat) : Nat :=
  let row : Nat := poolRow kvHeads pageSize page h slot
  row * headDim + d

/-- A position splits into page-table entry and slot. -/
theorem pos_page_slot (pos ps : Nat) (hps : 0 < ps) : pos = pos / ps * ps + pos % ps ∧ pos % ps < ps :=
  ⟨by have := Nat.div_add_mod pos ps; have := Nat.mul_comm ps (pos / ps); omega,
   Nat.mod_lt _ hps⟩

/-- The pool offset decodes back to its element, slot, KV head and page. -/
theorem poolIdx_decode (kvH ps hd page h slot d : Nat) (hh : h < kvH) (hs : slot < ps) (hdd : d < hd) :
    let i := poolIdx kvH ps hd page h slot d
    i % hd = d ∧ (i / hd) % ps = slot ∧ (i / hd / ps) % kvH = h ∧ i / hd / ps / kvH = page := by
  simp only [poolIdx, poolRow]
  have h1 := pack_div_mod ((page * kvH + h) * ps + slot) d hd hdd
  have h2 := pack_div_mod (page * kvH + h) slot ps hs
  have h3 := pack_div_mod page h kvH hh
  rw [h1.1, h1.2, h2.1, h2.2, h3.1, h3.2]; exact ⟨rfl, rfl, rfl, rfl⟩

/-- Two different cells never share a pool element. -/
theorem poolIdx_injective (kvH ps hd p1 h1 s1 d1 p2 h2 s2 d2 : Nat)
    (hh1 : h1 < kvH) (hh2 : h2 < kvH) (hs1 : s1 < ps) (hs2 : s2 < ps) (hd1 : d1 < hd) (hd2 : d2 < hd)
    (heq : poolIdx kvH ps hd p1 h1 s1 d1 = poolIdx kvH ps hd p2 h2 s2 d2) :
    p1 = p2 ∧ h1 = h2 ∧ s1 = s2 ∧ d1 = d2 := by
  have a := poolIdx_decode kvH ps hd p1 h1 s1 d1 hh1 hs1 hd1
  have b := poolIdx_decode kvH ps hd p2 h2 s2 d2 hh2 hs2 hd2
  simp only at a b
  rw [heq] at a
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact a.2.2.2.symm.trans b.2.2.2
  · exact a.2.2.1.symm.trans b.2.2.1
  · exact a.2.1.symm.trans b.2.1
  · exact a.1.symm.trans b.1

/-- `kv_append` thread `i < kv_heads*head_dim` writes head `i/head_dim`, dim `i%head_dim`. -/
theorem kv_append_thread (i kvH hd : Nat) (hi : i < kvH * hd) :
    i / hd < kvH ∧ i % hd < hd ∧ i = i / hd * hd + i % hd := by
  have hd0 : 0 < hd := by
    rcases Nat.eq_zero_or_pos hd with h | h
    · subst h; simp at hi
    · exact h
  exact ⟨(Nat.div_lt_iff_lt_mul hd0).mpr hi, Nat.mod_lt _ hd0,
         by have h1 := Nat.div_add_mod i hd; have h2 := Nat.mul_comm hd (i / hd); omega⟩

-- § indexer_key_append

/-- The tail slot of position `pos`. Note: `pos % r + 0 = pos % r`. -/
def tailSlot (r pos : Nat) : Nat := pos % r + 0

/-- The cell completes a block when its slot is the last. -/
def completes (r pos : Nat) : Prop := r - 1 = tailSlot r pos

/-- Every cell either is in the raw tail or completes a block. -/
theorem tail_or_complete (r pos : Nat) (hr : 2 ≤ r) :
    (tailSlot r pos < r - 1 ∧ ¬ completes r pos) ∨ (¬ tailSlot r pos < r - 1 ∧ completes r pos) := by
  have hmod := Nat.div_add_mod pos r
  have hcomm := Nat.mul_comm r (pos / r)
  have hlt := Nat.mod_lt pos (show 0 < r by omega)
  simp only [completes, tailSlot]; omega

/-- A stored tail row lies inside the tail buffer. -/
theorem tail_row_in_bounds (r slot d D : Nat) (hs : slot < r - 1) (hd : d < D) : slot * D + d < (r - 1) * D := by
  nlinarith [Nat.mul_le_mul_right D (show slot + 1 ≤ r - 1 by omega)]

/-- The completing cell is the block's last. -/
theorem complete_block_span (r pos : Nat) (hr : 2 ≤ r) (hc : completes r pos) : pos / r * r + (r - 1) = pos := by
  have hmod := Nat.div_add_mod pos r
  have hcomm := Nat.mul_comm r (pos / r)
  simp only [completes, tailSlot] at hc; omega

/-- Tail slot `j < r - 1` of block `b` holds the cell `b*r + j`. -/
theorem tail_slot_cell (r b j : Nat) (hj : j < r - 1) : tailSlot r (b * r + j) = j :=
  show Nat.mod (b * r + j) r = j from (pack_div_mod b j r (by omega)).2

/-- After a completion the spare slot moves to `b + 1`. -/
theorem spare_moves (r pos : Nat) (hr : 2 ≤ r) (hc : completes r pos) : (pos + 1) / r = pos / r + 1 := by
  simp only [completes, tailSlot] at hc
  have hmod := Nat.div_add_mod pos r
  have hc' : pos % r + 1 = r := by omega
  have key0 : r * (pos / r) + r = pos + 1 := by linarith
  have hexpand : r * (pos / r + 1) = r * (pos / r) + r := by ring
  have key : pos + 1 = r * (pos / r + 1) := by linarith
  have hcomm := Nat.mul_comm r (pos / r)
  rw [key]
  exact Nat.mul_div_cancel_left (pos / r + 1) (show 0 < r by omega)

/-- The block's rotation position is its FIRST cell's position. -/
theorem block_pos_first (r pos base : Nat) (hr : 2 ≤ r) (hc : completes r pos) :
    base + pos / r * r = base + pos - (r - 1) := by
  have span := complete_block_span r pos hr hc; omega

/-- Position 0 never completes a block when `r ≥ 2`. -/
theorem pos0_not_complete (r : Nat) (hr : 2 ≤ r) : ¬ completes r 0 := by
  have h0 : (0 : Nat) % r = 0 := Nat.zero_mod r
  simp only [completes, tailSlot]; omega

-- § step buffer

/-- The step buffer fields. -/
def stepFill (pos topK r : Nat) : Nat × Nat × Nat × Nat :=
  let nKv := pos + 1
  let nBid := nKv / r
  (pos, nKv, nBid, min nKv (topK + r - 1))

-- § qsa_index

/-- Cell bounds for block `b`. -/
def cellLo (r b : Nat) : Nat := b * r
def cellHi (r b nKv : Nat) : Nat := min (b * r + r) nKv

/-- A cell is in block `b`. -/
theorem cell_in_block (r nKv b c : Nat) (hr : 0 < r) (hc : c < nKv) (hb : c / r = b) :
    cellLo r b ≤ c ∧ c < cellHi r b nKv := by
  simp only [cellLo, cellHi]
  have hmod := Nat.div_add_mod c r
  rw [hb] at hmod
  have hcomm : r * b = b * r := Nat.mul_comm r b
  have hmod2 : b * r + c % r = c := by rw [← hcomm]; exact hmod
  constructor
  · linarith [Nat.zero_le (c % r)]
  · exact lt_min (by linarith [Nat.mod_lt c hr]) hc

/-- The incomplete tail block has fewer than `r` cells. -/
theorem tail_incomplete (r nKv : Nat) (hr : 2 ≤ r) (htail : nKv % r ≠ 0) :
    cellHi r (nKv / r) nKv < cellLo r (nKv / r) + r := by
  simp only [cellHi, cellLo]
  have hmod := Nat.div_add_mod nKv r
  have hcomm := Nat.mul_comm r (nKv / r)
  have hlt := Nat.mod_lt nKv (show 0 < r by omega)
  have hpos : 0 < nKv % r := Nat.pos_of_ne_zero htail
  -- nKv = (nKv/r)*r + nKv%r, nKv%r < r → nKv < (nKv/r)*r + r
  have hlt2 : nKv < nKv / r * r + r := by linarith
  exact lt_of_le_of_lt (Nat.min_le_right _ _) hlt2

-- § order_key

/-- Monotone key: lifted non-negatives above complemented negatives. -/
def orderKey (u : Nat) : Nat :=
  if 2^31 ≤ u then 2^32 - 1 - u else u + 2^31

-- § qsa_attend

/-- Query head `h` is served by KV head `h / (n_head / n_head_kv)`. -/
def kvHeadOf (nHead nHeadKv h : Nat) : Nat := Nat.div h (Nat.div nHead nHeadKv)

/-- `kvHeadOf h < n_head_kv` when the geometry is valid. -/
theorem kvHeadOf_lt (s : Shapes) (hv : s.Valid) (h : Nat) (hh : h < s.nHead) :
    kvHeadOf s.nHead s.nHeadKv h < s.nHeadKv := by
  simp only [kvHeadOf]
  have hgrp := valid_group_pos s hv
  have hexact := valid_groups_exact s hv
  apply Nat.div_lt_iff_lt_mul hgrp |>.mpr
  calc h < s.nHead := hh
    _ = s.nHead / s.nHeadKv * s.nHeadKv := hexact.symm
    _ = s.nHeadKv * (s.nHead / s.nHeadKv) := Nat.mul_comm _ _

/-- Score buffer size. -/
def maxTo (maxIds : Nat) : Nat := maxIds + 32
theorem maxTo_ge (maxIds : Nat) : maxIds ≤ maxTo maxIds := Nat.le_add_right _ _

-- § qsa_gate_apply

/-- The gate index in the `2*head_dim` row. -/
def gateIdx (headDim h : Nat) : Nat := headDim + h
theorem gateIdx_range (headDim h : Nat) (hh : h < headDim) :
    headDim ≤ gateIdx headDim h ∧ gateIdx headDim h < 2 * headDim := by
  simp only [gateIdx]; omega

-- § rounding model

/-- `__dadd_rn` model. -/
def rnd (a b : Int) : Int := a + b
theorem rnd_comm (a b : Int) : rnd a b = rnd b a := by simp only [rnd]; ring

end Ref.Qsa

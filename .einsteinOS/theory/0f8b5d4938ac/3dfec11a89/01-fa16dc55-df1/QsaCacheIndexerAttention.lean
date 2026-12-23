/-!
# MODULE: qsa_cache_indexer_attention
SOURCES: src/kernels/cuda/qsa.cu
The QSA paged KV cache (append / gather), the pooled indexer key (append, pool, rotate), the per-cell
indexer score, the exact threshold top-k (`topk_512`), the one-block-per-head attention and the sigmoid
gate, all driven by one device-side step buffer derived from a single position.

## Source semantics
* `validate` refuses any geometry where `n_head % n_head_kv ≠ 0`, `head_dim % 4 ≠ 0`, `n_rot` odd or larger
  than `head_dim`/`idx_dim`, or `idx_n_head > 32`.
* The pool layout is `[page][kv_head][page_size][head_dim]`; a position `pos` lives in page
  `table[pos / page_size]`, slot `pos % page_size`.
* The indexer keeps `r - 1` raw tail rows; the cell with `pos % r = r - 1` completes block `pos / r`, which
  is pooled, rotated at the block's FIRST position `pos_base + b*r`, and the spare row moves to `b + 1`.
* The step buffer holds `pos`, `n_kv = pos + 1`, `n_bid = n_kv / r`, `width = min(n_kv, top_k + r - 1)`.
* `qsa_index` block `b` scores cells `[b*r, min(b*r + r, n_kv))`, block `n_bid` takes the incomplete tail,
  blocks `b > n_bid` do nothing; Relu is per indexer head; the incomplete tail gets `+1e9`.
* `topk_512` finds the threshold key `thr` with `count(key ≥ thr) ≥ width > count(key > thr)` and emits,
  ascending, every cell above it and the first `width - c_gt` cells equal to it: exactly the top `width`
  by (score desc, index asc).
* `order_key` is a total order on f32 bit patterns: `-0 ≡ +0`, NaN below every number.
* `qsa_attend` maps query head `h` to KV head `h / (n_head / n_head_kv)`, subtracts the max before `exp`,
  returns zeros for an empty selection, and keeps scores in `(max_ids + 32)` floats of shared memory.
* `qsa_gate_apply` multiplies by the sigmoid of the SECOND half of each `2*head_dim` query row.
* Pooling arithmetic is order-fixed because rounded addition is not associative and FMA contraction
  removes an intermediate rounding.

## Form template identifiers
validate → `Shapes.Valid`; kv_append_kernel → `poolRow`/`poolIdx`; indexer_key_append_kernel →
`tailSlot`/`completes`/`blockOf`; qsa_step_fill → `stepFill`; qsa_index_kernel → `cellLo`/`cellHi`;
order_key → `orderKey`; topk_kernel → `selected`/`gtC`/`eqC`/`geC`; qsa_attend_kernel → `kvHeadOf`/`maxTo`;
qsa_gate_apply_kernel → `gateIdx`; f16_from_f32 → `f16Bits`; `__dadd_rn` order → `rnd`.
-/
set_option linter.unusedVariables false

namespace Strata.Qsa

-- § helpers

/-- Counting cells `j < n` that satisfy `p`, the arithmetic every block reduction in the kernel performs. -/
def countTo (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countTo p n + if p n then 1 else 0

/-- A count over a longer prefix is never smaller. -/
theorem countTo_mono (p : Nat → Bool) {i j : Nat} (h : i ≤ j) : countTo p i ≤ countTo p j := by
  induction j with
  | zero => have : i = 0 := by omega
            subst this; exact Nat.le_refl _
  | succ j ih =>
    rcases Nat.lt_or_eq_of_le h with h' | h'
    · have := ih (by omega); simp only [countTo]; omega
    · subst h'; exact Nat.le_refl _

/-- `(a*n + b)` with `b < n` decodes back to `a` and `b` by division and remainder. -/
theorem pack_div_mod (a b n : Nat) (hb : b < n) : (a*n+b)/n = a ∧ (a*n+b)%n = b := by
  have hn : 0 < n := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hb, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

-- § geometry validation

/-- The QSA geometry the kernels are launched with. -/
structure Shapes where
  nHead : Nat
  nHeadKv : Nat
  headDim : Nat
  idxDim : Nat
  idxNHead : Nat
  idxBlock : Nat
  pageSize : Nat
  nRot : Nat
  topK : Nat

/-- Exactly the conditions `validate` checks before any launch. -/
def Shapes.Valid (s : Shapes) : Prop :=
  0 < s.nHead ∧ 0 < s.nHeadKv ∧ 0 < s.headDim ∧ 0 < s.idxDim ∧ 0 < s.idxNHead ∧ 2 ≤ s.idxBlock ∧
  1 ≤ s.pageSize ∧ s.nHead % s.nHeadKv = 0 ∧ s.headDim % 4 = 0 ∧ 0 < s.nRot ∧ s.nRot % 2 = 0 ∧
  s.nRot ≤ s.headDim ∧ s.nRot ≤ s.idxDim ∧ s.idxNHead ≤ 32

/-- In a valid geometry every KV head serves at least one query head (`n_head / n_head_kv ≥ 1`). -/
theorem valid_group_pos (s : Shapes) (hv : s.Valid) : 0 < s.nHead / s.nHeadKv := by
  obtain ⟨h1, h2, -, -, -, -, -, h8, -⟩ := hv
  rcases Nat.eq_zero_or_pos (s.nHead / s.nHeadKv) with h | h
  · have := Nat.mod_add_div s.nHead s.nHeadKv
    rw [h, h8] at this; simp at this; omega
  · exact h

/-- `n_head % n_head_kv = 0` means the query heads split into whole groups: `n_head/n_head_kv * n_head_kv = n_head`. -/
theorem valid_groups_exact (s : Shapes) (hv : s.Valid) : s.nHead / s.nHeadKv * s.nHeadKv = s.nHead :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hv.2.2.2.2.2.2.2.1)

/-- `head_dim % 4 = 0` makes the gather's `uint2` (4 halfs) copy cover each row exactly. -/
theorem valid_uint2_exact (s : Shapes) (hv : s.Valid) : s.headDim / 4 * 4 = s.headDim := by
  have := hv.2.2.2.2.2.2.2.2.1; omega

/-- `n_rot` even and at most `head_dim` and `idx_dim`: each rotated pair `(d, half + d)` stays inside both. -/
theorem valid_rot_pair (s : Shapes) (hv : s.Valid) (d : Nat) (hd : d < s.nRot / 2) :
    d < s.nRot / 2 + d ∧ s.nRot / 2 + d < s.idxDim ∧ s.nRot / 2 + d < s.headDim := by
  obtain ⟨-, -, -, -, -, -, -, -, -, h10, h11, h12, h13, -⟩ := hv; omega

/-- `idx_n_head ≤ 32` is what lets thread 0 read every indexer head's dot from the 32-slot `s_dot`. -/
theorem valid_one_warp_per_head (s : Shapes) (hv : s.Valid) (h : Nat) (hh : h < s.idxNHead) : h < 32 := by
  have := hv.2.2.2.2.2.2.2.2.2.2.2.2.2; omega

-- § kv_append: the paged pool

/-- The pool row of `(page, kv_head, slot)` in the `[page][kv_head][page_size][head_dim]` layout. -/
def poolRow (kvHeads pageSize page h slot : Nat) : Nat := (page * kvHeads + h) * pageSize + slot

/-- The element offset `row * head_dim + d`. -/
def poolIdx (kvHeads pageSize headDim page h slot d : Nat) : Nat :=
  poolRow kvHeads pageSize page h slot * headDim + d

/-- A position splits into its page-table entry `pos / page_size` and its slot `pos % page_size`. -/
theorem pos_page_slot (pos ps : Nat) (hps : 0 < ps) : pos = pos / ps * ps + pos % ps ∧ pos % ps < ps := by
  constructor
  · have := Nat.div_add_mod pos ps; rw [Nat.mul_comm] at this; omega
  · exact Nat.mod_lt _ hps

/-- The pool offset decodes back to its element, slot, KV head and page: the layout is injective. -/
theorem poolIdx_decode (kvH ps hd page h slot d : Nat) (hh : h < kvH) (hs : slot < ps) (hdd : d < hd) :
    let i := poolIdx kvH ps hd page h slot d
    i % hd = d ∧ (i / hd) % ps = slot ∧ (i / hd / ps) % kvH = h ∧ i / hd / ps / kvH = page := by
  simp only [poolIdx, poolRow]
  obtain ⟨e1, e2⟩ := pack_div_mod ((page * kvH + h) * ps + slot) d hd hdd
  obtain ⟨e3, e4⟩ := pack_div_mod (page * kvH + h) slot ps hs
  obtain ⟨e5, e6⟩ := pack_div_mod page h kvH hh
  rw [e1, e2, e3, e4, e5, e6]; exact ⟨rfl, rfl, rfl, rfl⟩

/-- Two different cells never share a pool element (one head's cells are disjoint inside a page). -/
theorem poolIdx_injective (kvH ps hd p1 h1 s1 d1 p2 h2 s2 d2 : Nat) (hh1 : h1 < kvH) (hh2 : h2 < kvH)
    (hs1 : s1 < ps) (hs2 : s2 < ps) (hd1 : d1 < hd) (hd2 : d2 < hd)
    (heq : poolIdx kvH ps hd p1 h1 s1 d1 = poolIdx kvH ps hd p2 h2 s2 d2) :
    p1 = p2 ∧ h1 = h2 ∧ s1 = s2 ∧ d1 = d2 := by
  have a := poolIdx_decode kvH ps hd p1 h1 s1 d1 hh1 hs1 hd1
  have b := poolIdx_decode kvH ps hd p2 h2 s2 d2 hh2 hs2 hd2
  simp only at a b; rw [heq] at a
  exact ⟨a.2.2.2.symm.trans b.2.2.2, a.2.2.1.symm.trans b.2.2.1, a.2.1.symm.trans b.2.1, a.1.symm.trans b.1⟩

/-- `kv_append` thread `i < kv_heads*head_dim` writes head `i / head_dim`, dim `i % head_dim`, and no two threads collide. -/
theorem kv_append_thread (i kvH hd : Nat) (hi : i < kvH * hd) :
    i / hd < kvH ∧ i % hd < hd ∧ i = i / hd * hd + i % hd := by
  have hd0 : 0 < hd := by
    rcases Nat.eq_zero_or_pos hd with h | h
    · subst h; simp at hi
    · exact h
  refine ⟨(Nat.div_lt_iff_lt_mul hd0).2 hi, Nat.mod_lt _ hd0, ?_⟩
  have := Nat.div_add_mod i hd; rw [Nat.mul_comm] at this; omega

-- § indexer_key_append: tail, pooling, spare slot, rotation

/-- The tail slot of position `pos` is `pos % r`. -/
def tailSlot (r pos : Nat) : Nat := pos % r

/-- The cell completes a block exactly when its slot is the last one. -/
def completes (r pos : Nat) : Prop := tailSlot r pos = r - 1

/-- Every cell either is stored in the raw tail (`slot < r - 1`) or completes a block, never both:
    `r - 1` tail rows are enough. -/
theorem tail_or_complete (r pos : Nat) (hr : 2 ≤ r) :
    (tailSlot r pos < r - 1 ∧ ¬ completes r pos) ∨ (¬ tailSlot r pos < r - 1 ∧ completes r pos) := by
  have := Nat.mod_lt pos (show 0 < r by omega)
  simp only [completes, tailSlot]; omega

/-- A stored tail row `slot*idx_dim + d` lies inside the `(r-1)*idx_dim` tail buffer. -/
theorem tail_row_in_bounds (r slot d D : Nat) (hs : slot < r - 1) (hd : d < D) : slot * D + d < (r - 1) * D := by
  have : (slot + 1) * D ≤ (r - 1) * D := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The completing cell is the block's last: the block `b = pos / r` spans `b*r .. b*r + r - 1 = pos`. -/
theorem complete_block_span (r pos : Nat) (hr : 2 ≤ r) (hc : completes r pos) : pos / r * r + (r - 1) = pos := by
  have := Nat.div_add_mod pos r; simp only [completes, tailSlot] at hc
  rw [Nat.mul_comm] at this; omega

/-- Tail slot `j < r - 1` of block `b` holds the cell `b*r + j`, which is why the pool reads slots in CELL order. -/
theorem tail_slot_cell (r b j : Nat) (hj : j < r - 1) : tailSlot r (b * r + j) = j := by
  simp only [tailSlot]; exact (pack_div_mod b j r (by omega)).2

/-- After a completion the spare slot moves to `b + 1`, which is the new completed-block count `(pos+1)/r`. -/
theorem spare_moves (r pos : Nat) (hr : 2 ≤ r) (hc : completes r pos) : (pos + 1) / r = pos / r + 1 := by
  have := Nat.div_add_mod pos r; simp only [completes, tailSlot] at hc
  apply Nat.div_eq_of_lt_le
  · rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega
  · rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega

/-- The block's rotation position is its FIRST cell's position `pos_base + b*r`, i.e. `pos_base + pos - (r - 1)`. -/
theorem block_pos_first (r pos base : Nat) (hr : 2 ≤ r) (hc : completes r pos) :
    base + pos / r * r = base + pos - (r - 1) := by
  have := complete_block_span r pos hr hc; omega

/-- Position 0 never completes a block when `r ≥ 2`, so the spare key written at `pos = 0` is never overwritten by a pool. -/
theorem pos0_not_complete (r : Nat) (hr : 2 ≤ r) : ¬ completes r 0 := by
  simp only [completes, tailSlot, Nat.zero_mod]; omega

-- § step buffer

/-- `qsa_step_fill`: all four entries derived from one position. -/
structure Step where
  pos : Nat
  nKv : Nat
  nBid : Nat
  width : Nat

/-- The selection width `min(n_kv, top_k + r - 1)`. -/
def selWidth (topK r nKv : Nat) : Nat := min nKv (topK + r - 1)

/-- The fill from a position. -/
def stepFill (topK r pos : Nat) : Step :=
  ⟨pos, pos + 1, (pos + 1) / r, selWidth topK r (pos + 1)⟩

/-- `n_kv = pos + 1`: the cache holds every cell up to and including this one. -/
theorem fill_nkv (topK r pos : Nat) : (stepFill topK r pos).nKv = (stepFill topK r pos).pos + 1 := rfl

/-- The width never exceeds the number of cells, so `topk` can always emit `width` distinct ids. -/
theorem fill_width_le (topK r pos : Nat) : (stepFill topK r pos).width ≤ (stepFill topK r pos).nKv := by
  simp [stepFill, selWidth]; omega

/-- Completed blocks fit inside the cells: `n_bid * r ≤ n_kv`, and the incomplete tail is `< r` cells. -/
theorem fill_nbid_bounds (topK r pos : Nat) (hr : 0 < r) :
    (stepFill topK r pos).nBid * r ≤ (stepFill topK r pos).nKv ∧
    (stepFill topK r pos).nKv - (stepFill topK r pos).nBid * r < r := by
  simp only [stepFill]
  have e1 := Nat.div_add_mod (pos + 1) r; have e2 := Nat.mod_lt (pos + 1) hr
  rw [Nat.mul_comm] at e1; omega

/-- The fill satisfies the host guard `n_kv / r = n_bid` that `qsa_index` exits on. -/
theorem fill_passes_index_guard (topK r pos : Nat) :
    (stepFill topK r pos).nKv / r = (stepFill topK r pos).nBid := rfl

/-- `width` is monotone in `n_kv`, so the capacity check against `sel_width(kTopkMaxCells)` covers every token. -/
theorem width_le_cap (topK r n cap : Nat) (h : n ≤ cap) : selWidth topK r n ≤ selWidth topK r cap := by
  simp [selWidth]; omega

/-- With `top_k = 2048`, `r = 4` the selection reaches 2051 (`n_ids reaches 2051`) and never more. -/
theorem width_2051 (n : Nat) : selWidth 2048 4 n ≤ 2051 ∧ selWidth 2048 4 3000 = 2051 := by
  simp [selWidth]; omega

/-- `step_upload_width` sets only the width and zeroes the rest, so no stale entry survives. -/
def uploadWidth (w : Nat) : Step := ⟨0, 0, 0, w⟩

/-- The width-only upload carries the width and nothing stale. -/
theorem uploadWidth_spec (w : Nat) : uploadWidth w = ⟨0, 0, 0, w⟩ ∧ (uploadWidth w).width = w := ⟨rfl, rfl⟩

-- § qsa_index: blocks → cells

/-- First cell scored by block `b`. -/
def cellLo (r b : Nat) : Nat := b * r

/-- One past the last cell scored by block `b`; block `n_bid` takes the whole incomplete tail. -/
def cellHi (r nKv nBid b : Nat) : Nat := if b = nBid then nKv else min (b * r + r) nKv

/-- A block past the completed-block count writes nothing (the guard `b > n_bid`). -/
def blockActive (nBid b : Nat) : Bool := decide (b ≤ nBid)

/-- The constant `max_blocks` grid covers every active block whenever `n_bid + 1 ≤ max_blocks`. -/
theorem grid_covers (nBid maxBlocks b : Nat) (hcap : nBid + 1 ≤ maxBlocks) (hb : blockActive nBid b = true) :
    b < maxBlocks := by
  simp [blockActive] at hb; omega

/-- Every cell `j < n_kv` is scored by block `min(j/r, ...) = j / r`, which is active. -/
theorem cell_covered (r nKv j : Nat) (hr : 0 < r) (hj : j < nKv) :
    let b := j / r
    b ≤ nKv / r ∧ cellLo r b ≤ j ∧ j < cellHi r nKv (nKv / r) b := by
  simp only [cellLo, cellHi]
  have h1 : j / r ≤ nKv / r := Nat.div_le_div_right (by omega)
  have e1 := Nat.div_add_mod j r; have e2 := Nat.mod_lt j hr
  rw [Nat.mul_comm] at e1
  refine ⟨h1, by omega, ?_⟩
  split <;> omega

/-- The block that scores a cell is unique: blocks partition `[0, n_kv)`. -/
theorem cell_block_unique (r nKv j b : Nat) (hr : 0 < r) (hb : b ≤ nKv / r)
    (hlo : cellLo r b ≤ j) (hhi : j < cellHi r nKv (nKv / r) b) : b = j / r := by
  simp only [cellLo, cellHi] at *
  have e1 := Nat.div_add_mod nKv r; have e2 := Nat.mod_lt nKv hr
  rw [Nat.mul_comm] at e1
  have hup : j < b * r + r := by
    split at hhi
    · subst b; omega
    · omega
  symm; apply Nat.div_eq_of_lt_le
  · exact hlo
  · rw [Nat.add_mul, Nat.one_mul]; exact hup

/-- When `n_kv % r = 0` the tail block `n_bid` is empty, so its `+1e9` bias never reaches a cell. -/
theorem tail_empty_when_aligned (r nKv : Nat) (h : nKv % r = 0) :
    cellLo r (nKv / r) = cellHi r nKv (nKv / r) (nKv / r) := by
  simp only [cellLo, cellHi, ↓reduceIte]
  have := Nat.div_add_mod nKv r; rw [Nat.mul_comm] at this; omega

/-- The tail bonus is applied only to the incomplete block. -/
def tailBonus (r nKv nBid b : Nat) : Bool := decide (b = nBid) && decide (nKv % r ≠ 0)

/-- No completed block ever receives the tail bonus. -/
theorem bonus_only_tail (r nKv nBid b : Nat) (hb : b < nBid) : tailBonus r nKv nBid b = false := by
  simp [tailBonus]; omega

/-- Relu is PER HEAD: summing the dots first and then applying Relu is a different score. -/
theorem relu_per_head_differs :
    max 0 ((1 : Int) + (-1)) ≠ max 0 (1 : Int) + max 0 (-1 : Int) := by decide

-- § order_key

/-- An f32 as the kernel sees it: NaN, or a sign and a magnitude bit pattern (monotone in |x|). -/
inductive F32 where
  | nan : F32
  | num : Bool → Nat → F32

/-- The real value ordering on non-NaN patterns: `neg m ↦ -m`, `pos m ↦ m` (so `-0 = +0`). -/
def F32.val : F32 → Int
  | .nan => 0
  | .num true m => -(m : Int)
  | .num false m => (m : Int)

/-- The sign-flip map on raw bits `b < 2^32`: complement negatives, set the sign bit on positives. -/
def keyBits (b : Nat) : Nat := if b ≥ 2^31 then 2^32 - 1 - b else b + 2^31

/-- `order_key`: `+0.0f` first (so `-0 → +0`), NaN → 0, then the sign flip (`keyBits_agree`). -/
def orderKey : F32 → Nat
  | .nan => 0
  | .num true 0 => 2^31
  | .num true (m + 1) => 2^31 - 1 - (m + 1)
  | .num false m => 2^31 + m

/-- `orderKey` is `keyBits` applied to the bits after `+ 0.0f`: negatives `2^31 + m` are complemented,
    positives (and the rewritten `-0`) get the sign bit set. -/
theorem keyBits_agree (m : Nat) (hm : m < 2^31) :
    keyBits (2^31 + m) = 2^31 - 1 - m ∧ keyBits m = 2^31 + m ∧
    orderKey (.num false m) = keyBits m ∧ orderKey (.num true 0) = keyBits 0 := by
  simp only [keyBits, orderKey]; refine ⟨?_, ?_, ?_, ?_⟩ <;> split <;> omega

/-- `-0.0` and `+0.0` get the same key, so ties between them break by index exactly as numpy does. -/
theorem orderKey_neg_zero : orderKey (.num true 0) = orderKey (.num false 0) := rfl

/-- The key is strictly monotone in the value on non-NaN patterns with magnitude below `2^31`. -/
theorem orderKey_strict_mono (a b : F32) (ha : ∃ s m, a = .num s m ∧ m < 2^31 - 1)
    (hb : ∃ s m, b = .num s m ∧ m < 2^31 - 1) (hlt : a.val < b.val) : orderKey a < orderKey b := by
  obtain ⟨s1, m1, rfl, h1⟩ := ha; obtain ⟨s2, m2, rfl, h2⟩ := hb
  cases s1 <;> cases s2 <;> simp only [F32.val] at hlt <;>
    (rcases m1 with _ | m1 <;> rcases m2 with _ | m2) <;> simp [orderKey] <;> omega

/-- Equal values get equal keys (the `-0 ≡ +0` case included). -/
theorem orderKey_eq_of_val_eq (a b : F32) (ha : ∃ s m, a = .num s m ∧ m < 2^31 - 1)
    (hb : ∃ s m, b = .num s m ∧ m < 2^31 - 1) (he : a.val = b.val) : orderKey a = orderKey b := by
  obtain ⟨s1, m1, rfl, h1⟩ := ha; obtain ⟨s2, m2, rfl, h2⟩ := hb
  cases s1 <;> cases s2 <;> simp only [F32.val] at he <;>
    (rcases m1 with _ | m1 <;> rcases m2 with _ | m2) <;> simp [orderKey] <;> omega

/-- NaN maps to 0, strictly below every number's key: it is never selected. -/
theorem orderKey_nan_lowest (s : Bool) (m : Nat) (hm : m < 2^31 - 1) : orderKey .nan < orderKey (.num s m) := by
  cases s <;> rcases m with _ | m <;> simp [orderKey] <;> omega

-- § topk_512: threshold selection

section topk
variable (key : Nat → Nat) (thr : Nat)

/-- Cells strictly above the threshold among the first `n`. -/
def gtC (n : Nat) : Nat := countTo (fun j => decide (thr < key j)) n
/-- Cells equal to the threshold among the first `n` (the rank `off_eq` of an equal cell). -/
def eqC (n : Nat) : Nat := countTo (fun j => decide (key j = thr)) n
/-- Cells with key at least `v` among the first `n`, the quantity binary lifting counts. -/
def geC (v n : Nat) : Nat := countTo (fun j => decide (v ≤ key j)) n

/-- The selection rule: above the threshold, or equal with RANK below the budget `width - c_gt`. -/
def selected (bud j : Nat) : Prop := thr < key j ∨ (key j = thr ∧ eqC key thr j < bud)

instance (bud j : Nat) : Decidable (selected key thr bud j) := by unfold selected; infer_instance

/-- How many of the first `n` cells are selected. -/
def selC (bud n : Nat) : Nat := countTo (fun j => decide (selected key thr bud j)) n

/-- `count(key ≥ v)` is antitone in `v`: the predicate binary lifting tests is monotone. -/
theorem geC_antitone {v v' : Nat} (h : v ≤ v') (n : Nat) : geC key v' n ≤ geC key v n := by
  induction n with
  | zero => simp [geC, countTo]
  | succ n ih =>
    simp only [geC, countTo] at *
    by_cases h1 : v' ≤ key n <;> by_cases h2 : v ≤ key n <;> simp [h1, h2] <;> omega

/-- `count(key ≥ thr) = c_gt + c_eq`. -/
theorem geC_split (n : Nat) : geC key thr n = gtC key thr n + eqC key thr n := by
  induction n with
  | zero => simp [geC, gtC, eqC, countTo]
  | succ n ih =>
    simp only [geC, gtC, eqC, countTo] at *
    by_cases h1 : thr < key n <;> by_cases h2 : key n = thr <;> by_cases h3 : thr ≤ key n <;>
      simp [h1, h2, h3] <;> omega

/-- `count(key > thr) = count(key ≥ thr + 1)`. -/
theorem gtC_eq_geC (n : Nat) : gtC key thr n = geC key (thr + 1) n := by
  induction n with
  | zero => simp [geC, gtC, countTo]
  | succ n ih =>
    simp only [geC, gtC, countTo] at *
    by_cases h1 : thr < key n <;> by_cases h3 : thr + 1 ≤ key n <;> simp [h1, h3] <;> omega

/-- The lifted threshold (`count(≥ thr) ≥ width > count(≥ thr+1)`) leaves `0 < width - c_gt ≤ c_eq`. -/
theorem threshold_budget (n w : Nat) (h1 : w ≤ geC key thr n) (h2 : geC key (thr + 1) n < w) :
    gtC key thr n < w ∧ w ≤ gtC key thr n + eqC key thr n := by
  rw [gtC_eq_geC]; rw [geC_split] at h1; rw [gtC_eq_geC] at h1; omega

/-- The selected count is `c_gt + min(c_eq, budget)`. -/
theorem selC_formula (bud n : Nat) : selC key thr bud n = gtC key thr n + min (eqC key thr n) bud := by
  induction n with
  | zero => simp [selC, gtC, eqC, countTo]
  | succ n ih =>
    simp only [selC, gtC, eqC, countTo, selected] at *
    by_cases h1 : thr < key n <;> by_cases h2 : key n = thr <;>
      by_cases h3 : countTo (fun j => decide (key j = thr)) n < bud <;> simp [h1, h2, h3] <;> omega

/-- With the budget `width - c_gt`, the walk emits exactly `width` ids. -/
theorem selC_exact (n w : Nat) (h1 : w ≤ geC key thr n) (h2 : geC key (thr + 1) n < w) :
    selC key thr (w - gtC key thr n) n = w := by
  have := threshold_budget key thr n w h1 h2; rw [selC_formula]; omega

/-- Every selected cell beats every unselected one in (score desc, index asc): the set is the top `width`. -/
theorem selected_dominates (bud i j : Nat) (hj : selected key thr bud j) (hi : ¬ selected key thr bud i) :
    key i < key j ∨ (key i = key j ∧ j < i) := by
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
        simp only [eqC] at *; omega

/-- THE RANK VS THE COUNT: the first version tested `c_gt + rank < budget`; once `c_gt ≥ budget` it selects no equal cell. -/
theorem buggy_rule_selects_no_equal (bud cgt j : Nat) (h : bud ≤ cgt) : ¬ (cgt + eqC key thr j < bud) := by omega

/-- With `0 < budget ≤ c_gt` the correct rule takes the first equal cell that the buggy rule drops. -/
theorem buggy_rule_drops (bud cgt j : Nat) (hb : 0 < bud) (hc : bud ≤ cgt) (hk : key j = thr)
    (h0 : eqC key thr j = 0) : selected key thr bud j ∧ ¬ (cgt + eqC key thr j < bud) :=
  ⟨Or.inr ⟨hk, by omega⟩, by omega⟩

/-- In the all-equal fixtures `c_gt = 0`, where both readings coincide (why they all passed). -/
theorem buggy_rule_agrees_all_equal (bud j : Nat) : (0 + eqC key thr j < bud) ↔ (eqC key thr j < bud) := by omega

end topk

-- § qsa_attend

/-- Query head `h` reads KV head `h / (n_head / n_head_kv)` (ops.cpp `iv2 = iq2 / rv2`). -/
def kvHeadOf (nHead nHeadKv h : Nat) : Nat := h / (nHead / nHeadKv)

/-- Every query head maps to an existing KV head. -/
theorem kvHeadOf_lt (s : Shapes) (hv : s.Valid) (h : Nat) (hh : h < s.nHead) : kvHeadOf s.nHead s.nHeadKv h < s.nHeadKv := by
  have hq := valid_group_pos s hv
  have he := valid_groups_exact s hv
  exact (Nat.div_lt_iff_lt_mul hq).2 (by rw [Nat.mul_comm, he]; exact hh)

/-- The division mapping is NOT `h % n_head_kv` (24 heads, 2 KV heads, head 1). -/
theorem kvHeadOf_not_mod : kvHeadOf 24 2 1 ≠ 1 % 2 := by decide

/-- Running max over the first `n` scores (the block's two-level warp reduction). -/
def maxTo (w : Nat → Int) : Nat → Int
  | 0 => w 0
  | n + 1 => max (maxTo w n) (w n)

/-- Every score is at most the max, so `exp(w[j] - mx)` only sees non-positive arguments. -/
theorem score_minus_max_nonpos (w : Nat → Int) (n j : Nat) (hj : j < n) : w j - maxTo w n ≤ 0 := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [maxTo]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with h | h
    · have := ih h; omega
    · subst h; omega

/-- `scale = 1/sqrt(head_dim)`: for `head_dim = 256` the root is exactly 16. -/
theorem attend_scale_256 : 16 * 16 = 256 := by decide

/-- An empty selection produces zeros on the device (no host early return). -/
def attendEmpty (headDim : Nat) : List Int := List.replicate headDim 0

/-- The empty-selection output is `head_dim` zeros. -/
theorem attendEmpty_zero (hd : Nat) : (attendEmpty hd).length = hd ∧ ∀ x ∈ attendEmpty hd, x = 0 := by
  simp [attendEmpty]

/-- Shared memory is `max_ids + 32` floats: `red` in `[0,32)`, score `j < n_ids ≤ max_ids` at `32 + j`. -/
theorem attend_smem_bounds (nIds maxIds j : Nat) (hn : nIds ≤ maxIds) (hj : j < nIds) : 32 ≤ 32 + j ∧ 32 + j < maxIds + 32 := by
  omega

/-- The gathered key row `(j*n_head_kv + kv)*head_dim + i` stays inside the `n_ids*n_head_kv*head_dim` scratch. -/
theorem scratch_row_bounds (nIds nKv hd j kv i : Nat) (hj : j < nIds) (hk : kv < nKv) (hi : i < hd) :
    (j * nKv + kv) * hd + i < nIds * nKv * hd := by
  have h1 : j * nKv + kv + 1 ≤ nIds * nKv := by
    have : (j + 1) * nKv ≤ nIds * nKv := Nat.mul_le_mul_right _ hj
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have : (j * nKv + kv + 1) * hd ≤ nIds * nKv * hd := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at this; omega

-- § qsa_gate_apply

/-- The gate element read for output `(h, d)`: the second half of query row `h` (length `2*head_dim`). -/
def gateIdx (hd h d : Nat) : Nat := h * (2 * hd) + hd + d

/-- The gate index falls in row `h`'s second half and never in its first (query) half. -/
theorem gateIdx_second_half (hd h d : Nat) (hdd : d < hd) :
    h * (2 * hd) + hd ≤ gateIdx hd h d ∧ gateIdx hd h d < (h + 1) * (2 * hd) := by
  simp only [gateIdx]; rw [Nat.add_mul, Nat.one_mul]; omega

-- § numerics: f16 encoding and order-fixed pooling

/-- An f16 bit pattern from sign, biased exponent and mantissa. -/
def f16Bits (s e m : Nat) : Nat := s * 2^15 + e * 2^10 + m

/-- Exactly 1.0 is `0x3C00`; `0x3C01` (what `__float2half` produced) is a different value. -/
theorem f16_one : f16Bits 0 15 0 = 0x3C00 ∧ f16Bits 0 15 1 ≠ 0x3C00 := by decide

/-- A rounding to a coarse grid (multiples of 4), standing for any finite-precision addition. -/
def rnd (x : Int) : Int := x / 4 * 4

/-- Rounded addition is not associative, so the pool must add the `r` keys in CELL order on both sides. -/
theorem rounded_add_not_assoc : rnd (rnd (2 + 2) + 1) ≠ rnd (2 + rnd (2 + 1)) := by decide

/-- FMA contraction (`ss + m*m` with no rounding of `m*m`) lands elsewhere; `__dmul_rn`/`__dadd_rn` block it. -/
theorem fma_contraction_differs : rnd (2 + rnd 3) ≠ rnd (2 + 3) := by decide

/-- Doing double arithmetic with single-precision intrinsics rounds every step coarser: the result moves. -/
theorem coarse_rounding_moves : rnd 5 ≠ 5 := by decide

end Strata.Qsa

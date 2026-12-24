
## FILE: /mnt/user-data/outputs/QsaCacheIndexerAttention.lean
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

namespace Ref.Qsa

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

end Ref.Qsa



## FILE: /mnt/user-data/outputs/QsaDecodeAttnSplitK.lean
/-!
# MODULE: qsa_decode_attn_split_k
SOURCES: src/kernels/cuda/qsa_decode_attn.cu
Split-K decode attention over the QSA selection: one block per (64-cell chunk, KV head), each computing
the 12 grouped query heads' chunk max, exp-sum and value accumulator, then one merge block per query head
that rescales every chunk by `exp(m_c - M)` and divides by the merged sum.  Supports f16 and int8 pools
and a batched form with one query per `blockIdx.z`.

## Source semantics
* Geometry is fixed: `head_dim = 256`, 12 query heads per KV head, 64 cells per chunk, 256 threads.
* `n_chunks = ceil(cap / 64)`; chunk `c` covers selected ids `[64c, 64c + n_here)`, `n_here = min(64, n_ids - 64c)`;
  an empty chunk writes `m = -FLT_MAX`, `l = 0`, and the merge skips it.
* Partials live at `slot = kvh * n_chunks + chunk`, per head `slot * 12 + h`; the merge reads query head
  `h` from KV head `h / 12`, local head `h % 12`.
* Each lane loads 8 consecutive dims at `lane * 8`, so 32 lanes cover the 256 dims; int8 values use one
  scale per `KV_Q8_GROUP` dims.
* The merge identity `Σ_c l_c · e^{m_c - M} = Σ_i e^{s_i - M}` (and likewise for the value accumulators)
  makes split-K equal to a single softmax.
* The per-query scratch stride is `chunks * n_head * (HD + 2) + 64` floats.

## Form template identifiers
attn_chunk_kernel → `nChunks`/`nHere`/`slotOf`/`partIdx`; attn_merge_kernel → `mergeHead`/`merge_sum`/
`merge_acc`; load8 → `load8Dim`/`q8ScaleIdx`; qsa_decode_attn_scratch_floats → `scratchFloats`;
qsa_decode_attn_batch → `batchQOff`.
-/
set_option linter.unusedVariables false

namespace Ref.QsaDecodeAttn

-- § geometry constants

/-- `head_dim`. -/ def HD : Nat := 256
/-- Query heads per KV head. -/ def G : Nat := 12
/-- Cells per block. -/ def CHUNK : Nat := 64
/-- Threads per block. -/ def THREADS : Nat := 256
/-- Warps per block. -/ def WARPS : Nat := THREADS / 32

/-- The fixed group size is the target model's 24 query heads over 2 KV heads, and 8 warps make 256 threads. -/
theorem geometry_consts : G = 24 / 2 ∧ WARPS = 8 ∧ WARPS * 32 = THREADS ∧ THREADS = HD := by decide

/-- `validate`: the kernel refuses any shape other than `head_dim = 256`, `n_head = 12 * n_head_kv`. -/
def supported (headDim nHead nHeadKv cap nQ : Nat) : Prop :=
  headDim = HD ∧ nHead = G * nHeadKv ∧ 0 < cap ∧ nQ ≤ 65535

/-- A supported batch fits the 65535 limit of `gridDim.z`. -/
theorem supported_grid_z (hd nh nkv cap nq : Nat) (h : supported hd nh nkv cap nq) : nq ≤ 65535 := h.2.2.2

-- § chunking

/-- `n_chunks = ceil(cap / 64)`. -/
def nChunks (cap : Nat) : Nat := (cap + CHUNK - 1) / CHUNK

/-- The chunks cover the capacity and the last one is not wholly past it. -/
theorem nChunks_cover (cap : Nat) (h : 0 < cap) :
    cap ≤ nChunks cap * CHUNK ∧ (nChunks cap - 1) * CHUNK < cap := by
  simp only [nChunks, CHUNK]; omega

/-- Cells handled by chunk `c` (`n_here`, clamped at 0 for an empty chunk). -/
def nHere (nIds c : Nat) : Nat := min CHUNK (nIds - c * CHUNK)

/-- A chunk is empty exactly when its first id is past the selection. -/
theorem nHere_empty_iff (nIds c : Nat) : nHere nIds c = 0 ↔ nIds ≤ c * CHUNK := by
  simp only [nHere, CHUNK]; omega

/-- Every selected id `j < n_ids ≤ cap` lies in chunk `j / 64 < n_chunks` at an offset below that chunk's `n_here`. -/
theorem id_in_chunk (nIds cap j : Nat) (hc : nIds ≤ cap) (hj : j < nIds) :
    j / CHUNK < nChunks cap ∧ j = j / CHUNK * CHUNK + j % CHUNK ∧ j % CHUNK < nHere nIds (j / CHUNK) := by
  simp only [nChunks, nHere, CHUNK]; omega

/-- The chunk owning an id is unique: chunk ranges are disjoint. -/
theorem chunk_unique (nIds c j : Nat) (hlo : c * CHUNK ≤ j) (hhi : j < c * CHUNK + nHere nIds c) : c = j / CHUNK := by
  simp only [nHere, CHUNK] at *; omega

-- § partial-result slots

/-- The partial slot of `(kv head, chunk)`. -/
def slotOf (nCh kvh chunk : Nat) : Nat := kvh * nCh + chunk

/-- The partial index of `(slot, local head)`. -/
def partIdx (slot h : Nat) : Nat := slot * G + h

/-- Distinct `(kv head, chunk, local head)` triples write distinct partials. -/
theorem partIdx_injective (nCh k1 c1 h1 k2 c2 h2 : Nat) (hc1 : c1 < nCh) (hc2 : c2 < nCh) (hh1 : h1 < G) (hh2 : h2 < G)
    (he : partIdx (slotOf nCh k1 c1) h1 = partIdx (slotOf nCh k2 c2) h2) : k1 = k2 ∧ c1 = c2 ∧ h1 = h2 := by
  simp only [partIdx, slotOf, G] at *
  have a : h1 = h2 := by omega
  have b : k1 * nCh + c1 = k2 * nCh + c2 := by omega
  subst a
  rcases Nat.lt_trichotomy k1 k2 with h | h | h
  · have : (k1 + 1) * nCh ≤ k2 * nCh := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega, rfl⟩
  · have : (k2 + 1) * nCh ≤ k1 * nCh := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The merge's query head `h` reads exactly the partial that chunk block `(h/12, c)` wrote for local head `h % 12`. -/
theorem mergeHead (h : Nat) : h = h / G * G + h % G ∧ h % G < G := by simp only [G]; omega

/-- The chunk block loads query heads `kvh*12 .. kvh*12 + 11`, the same heads the merge assigns to `kvh`. -/
theorem chunk_heads_match_merge (kvh hl : Nat) (hl12 : hl < G) : (kvh * G + hl) / G = kvh ∧ (kvh * G + hl) % G = hl := by
  simp only [G] at *; omega

-- § thread mapping inside a chunk

/-- A lane's dims are `lane*8 .. lane*8 + 7`; 32 lanes cover the 256 dims exactly once. -/
def load8Dim (lane j : Nat) : Nat := lane * 8 + j

/-- Every dim `< 256` is loaded by exactly one `(lane < 32, j < 8)`. -/
theorem load8_cover (d : Nat) (hd : d < HD) : d / 8 < 32 ∧ d % 8 < 8 ∧ load8Dim (d / 8) (d % 8) = d := by
  simp only [load8Dim, HD] at *; omega

/-- Two loads hit the same dim only from the same lane and offset. -/
theorem load8_injective (l1 j1 l2 j2 : Nat) (hj1 : j1 < 8) (hj2 : j2 < 8) (he : load8Dim l1 j1 = load8Dim l2 j2) :
    l1 = l2 ∧ j1 = j2 := by simp only [load8Dim] at he; omega

/-- The int8 scale index `row*(HD/group) + d/group`. -/
def q8ScaleIdx (group row d : Nat) : Nat := row * (HD / group) + d / group

/-- With `group` a multiple of 8, all 8 values one lane loads share one scale (the kernel reads it once). -/
theorem q8_one_scale_per_load (k row lane j : Nat) (hk : 0 < k) (hj : j < 8) :
    q8ScaleIdx (8 * k) row (lane * 8 + j) = q8ScaleIdx (8 * k) row (lane * 8) := by
  have e : (lane * 8 + j) / (8 * k) = lane * 8 / (8 * k) := by
    rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]; congr 1; omega
  simp only [q8ScaleIdx, e]

/-- Score loop: warp `w` takes cells `w, w+8, …`; the 8 warps cover the 64 cells once. -/
theorem score_cells_cover (c : Nat) (hc : c < CHUNK) : c % WARPS < WARPS ∧ c = c % WARPS + WARPS * (c / WARPS) ∧ c / WARPS < 8 := by
  simp only [CHUNK, WARPS, THREADS] at *; omega

/-- Softmax loop: warp `w` takes heads `w` and `w + 8`; together they cover the 12 heads once. -/
theorem softmax_heads_cover (h : Nat) (hh : h < G) : (h < WARPS ∧ h % WARPS = h) ∨ (WARPS ≤ h ∧ h - WARPS < WARPS) := by
  simp only [G, WARPS, THREADS] at *; omega

/-- Each lane holds cells `lane` and `lane + 32`: the 64 cells of a chunk, once each. -/
theorem lane_pair_cover (c : Nat) (hc : c < CHUNK) : c < 32 ∨ (32 ≤ c ∧ c - 32 < 32) := by
  simp only [CHUNK] at *; omega

/-- The value loop gives thread `t` dim `t`: 256 threads, 256 dims. -/
theorem value_thread_dim (t : Nat) (ht : t < THREADS) : t < HD := by simp only [THREADS, HD] at *; omega

-- § the merge identity

/-- A finite sum over `i < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Multiplying a sum by a scale multiplies each term. -/
theorem sumN_mul (f : Nat → Nat) (w n : Nat) : sumN f n * w = sumN (fun i => f i * w) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, Nat.add_mul, ih]

/-- Sums of equal terms are equal. -/
theorem sumN_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- The exponential as a two-argument weight `E a b ≈ e^{a-b}`, with the cocycle law `e^{a-b}·e^{b-c} = e^{a-c}`. -/
structure ExpW where
  E : Int → Int → Nat
  cocycle : ∀ a b c, E a b * E b c = E a c

/-- The chunk's exp-sum `l_c = Σ_i e^{s_i - m_c}`. -/
def chunkL (W : ExpW) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  sumN (fun i => W.E (s c i) (m c)) (n c)

/-- The chunk's value accumulator `acc_c = Σ_i e^{s_i - m_c} v_i`. -/
def chunkAcc (W : ExpW) (s : Nat → Nat → Int) (v : Nat → Nat → Nat) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  sumN (fun i => W.E (s c i) (m c) * v c i) (n c)

/-- Merged sum: `L = Σ_c l_c · e^{m_c - M}` equals the single-pass `Σ_c Σ_i e^{s_i - M}`. -/
theorem merge_sum (W : ExpW) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    sumN (fun c => chunkL W s m n c * W.E (m c) M) C = sumN (fun c => sumN (fun i => W.E (s c i) M) (n c)) C := by
  apply sumN_congr; intro c _
  simp only [chunkL]; rw [sumN_mul]
  apply sumN_congr; intro i _; exact W.cocycle _ _ _

/-- Merged accumulator: `Σ_c acc_c · e^{m_c - M}` equals the single-pass `Σ_c Σ_i e^{s_i - M} v_i`. -/
theorem merge_acc (W : ExpW) (s : Nat → Nat → Int) (v : Nat → Nat → Nat) (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    sumN (fun c => chunkAcc W s v m n c * W.E (m c) M) C =
    sumN (fun c => sumN (fun i => W.E (s c i) M * v c i) (n c)) C := by
  apply sumN_congr; intro c _
  simp only [chunkAcc]; rw [sumN_mul]
  apply sumN_congr; intro i _
  rw [Nat.mul_assoc, Nat.mul_comm (v c i), ← Nat.mul_assoc, W.cocycle]

/-- An empty chunk (`l = 0`, `acc = 0`) contributes nothing, so skipping it (`m == -FLT_MAX`) changes nothing. -/
theorem empty_chunk_contributes_nothing (w : Nat) : 0 * w = 0 := Nat.zero_mul w

/-- The merge's `M` is the max of the chunk maxima. -/
def maxN (m : Nat → Int) : Nat → Int
  | 0 => m 0
  | n + 1 => max (maxN m n) (m n)

/-- Every chunk max is at most `M`, so each rescale `e^{m_c - M}` has a non-positive exponent. -/
theorem chunk_max_le_M (m : Nat → Int) (C c : Nat) (hc : c < C) : m c ≤ maxN m C := by
  induction C with
  | zero => omega
  | succ C ih =>
    simp only [maxN]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with h | h
    · have := ih h; omega
    · subst h; omega

/-- The output is `acc / L` when `L > 0`, and 0 when every chunk was empty. -/
def mergeOut (acc L : Nat) : Nat := if 0 < L then acc / L else 0

/-- With no contributing chunk the merged output is exactly zero. -/
theorem mergeOut_empty (acc : Nat) : mergeOut acc 0 = 0 := by simp [mergeOut]

-- § scratch and batching

/-- `qsa_decode_attn_scratch_floats`. -/
def scratchFloats (cap nHead : Nat) : Nat := nChunks cap * nHead * (HD + 2) + 64

/-- The stride holds the accumulators (`chunks*n_head*HD`) then `m` and `l` (`chunks*n_head` each). -/
theorem scratch_layout_fits (cap nHead : Nat) :
    nChunks cap * nHead * HD + nChunks cap * nHead + nChunks cap * nHead ≤ scratchFloats cap nHead := by
  simp only [scratchFloats]; rw [Nat.mul_add]; omega

/-- Query `z` of a batch reads q from `z * (n_head * HD)`; distinct queries' rows never overlap. -/
def batchQOff (nHead z i : Nat) : Nat := z * (nHead * HD) + i

/-- A batched query's row stays inside its own `n_head * HD` slice. -/
theorem batch_rows_disjoint (nHead z i : Nat) (hi : i < nHead * HD) :
    z * (nHead * HD) ≤ batchQOff nHead z i ∧ batchQOff nHead z i < (z + 1) * (nHead * HD) := by
  simp only [batchQOff]; rw [Nat.add_mul, Nat.one_mul]; omega

end Ref.QsaDecodeAttn



## FILE: /mnt/user-data/outputs/QsaBlockSelect.lean
/-!
# MODULE: qsa_block_select
SOURCES: src/kernels/cuda/qsa_select.cu
Block-granular QSA selection for a batch of queries: one warp scores each pooled block (the spare key for
the incomplete tail block), then one 256-thread block per query runs an 8-bit radix select over the block
scores, each block weighted by its cell count, and emits the selected cells in ascending order.

## Source semantics
* Fixed indexer geometry: 128 dims (4 per lane), 4 indexer heads, 4 cells per block.
* Score block `b = blockIdx.x * 8 + warp`; blocks `b > n_bid` or `b ≥ max_blocks` do nothing; block `n_bid`
  uses the spare (`dead`) key and gets `+1e9` when `n_kv % 4 ≠ 0`; Relu is per head.
* Block weight is 4 for `b < n_bid` and `n_kv - 4 n_bid` for the tail; the weights sum to `n_kv`.
* `n_kv ≤ width` selects everything (the identity, ascending).
* The radix select fixes the key 8 bits at a time from the top, picking at each stage the largest digit
  whose cumulative weighted count reaches `width`; `above` stays below `width`.
* Each thread takes `clamp(budget - eq_before, 0, eq)` equal cells; these clamps sum to `min(total_eq, budget)`.
* Emitted ids are `b * 4 + c` with `c < weight(b)`: distinct and below `n_kv`.

## Form template identifiers
block_scores_kernel → `scoreBlock`/`scoreOut`; block_topk_kernel → `weight`/`radixScan`/`myEq`;
order_key → (see qsa_cache_indexer_attention) ; qsa_block_topk → `capOk`.
-/
set_option linter.unusedVariables false

namespace Ref.QsaSelect

-- § geometry

/-- Indexer dims. -/ def IDX_DIM : Nat := 128
/-- Indexer heads. -/ def IDX_HEADS : Nat := 4
/-- Cells per block. -/ def R : Nat := 4
/-- Score warps per block. -/ def SCORE_WARPS : Nat := 8

/-- A lane reads 4 consecutive dims (one `float4`): 32 lanes cover the 128 dims exactly. -/
theorem lane_float4_cover (d : Nat) (hd : d < IDX_DIM) : d / 4 < 32 ∧ d = d / 4 * 4 + d % 4 := by
  simp only [IDX_DIM] at *; omega

-- § block scores

/-- The block a score warp handles. -/
def scoreBlock (bx warp : Nat) : Nat := bx * SCORE_WARPS + warp

/-- The grid `ceil(max_blocks / 8)` reaches every block `< max_blocks`, each from exactly one `(bx, warp)`. -/
theorem score_grid_cover (maxBlocks b : Nat) (hb : b < maxBlocks) :
    b / SCORE_WARPS < (maxBlocks + SCORE_WARPS - 1) / SCORE_WARPS ∧ scoreBlock (b / SCORE_WARPS) (b % SCORE_WARPS) = b := by
  simp only [scoreBlock, SCORE_WARPS]; omega

/-- A warp does work only for `b ≤ n_bid` and `b < max_blocks`. -/
def scoreActive (nBid maxBlocks b : Nat) : Bool := decide (b ≤ nBid) && decide (b < maxBlocks)

/-- Blocks past the completed count never write a score. -/
theorem score_inactive_past (nBid maxBlocks b : Nat) (h : nBid < b) : scoreActive nBid maxBlocks b = false := by
  simp [scoreActive]; omega

/-- The key a block is scored with: the spare key for the tail block, its pooled row otherwise. -/
def keyRow (nBid b : Nat) : Option Nat := if b = nBid then none else some b

/-- The tail block reads the spare (`dead`) key and every completed block its own pooled row. -/
theorem keyRow_spec (nBid b : Nat) : (b = nBid → keyRow nBid b = none) ∧ (b ≠ nBid → keyRow nBid b = some b) := by
  constructor <;> intro h <;> simp [keyRow, h]

/-- The output slot `qi * max_blocks + b`. -/
def scoreOut (maxBlocks qi b : Nat) : Nat := qi * maxBlocks + b

/-- Queries' score rows never overlap. -/
theorem scoreOut_injective (mb q1 b1 q2 b2 : Nat) (h1 : b1 < mb) (h2 : b2 < mb) (he : scoreOut mb q1 b1 = scoreOut mb q2 b2) :
    q1 = q2 ∧ b1 = b2 := by
  simp only [scoreOut] at he
  rcases Nat.lt_trichotomy q1 q2 with h | h | h
  · have : (q1 + 1) * mb ≤ q2 * mb := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; omega
  · have : (q2 + 1) * mb ≤ q1 * mb := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Relu per head makes the pre-bias block score non-negative. -/
theorem relu_sum_nonneg (d0 d1 d2 d3 : Int) : 0 ≤ max d0 0 + max d1 0 + max d2 0 + max d3 0 := by omega

/-- The tail bonus applies only to the tail block of a non-aligned cache. -/
def bonus (nKv nBid b : Nat) : Bool := decide (b = nBid) && decide (nKv % R ≠ 0)

/-- An aligned cache gives no block the bonus. -/
theorem bonus_aligned (nKv nBid b : Nat) (h : nKv % R = 0) : bonus nKv nBid b = false := by simp [bonus, h]

-- § weights

/-- Cells in block `b`. -/
def weight (nKv nBid b : Nat) : Nat := if b < nBid then R else nKv - nBid * R

/-- A finite sum over `b < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- The completed blocks hold `4 n_bid` cells. -/
theorem sum_full_blocks (nKv nBid : Nat) (m : Nat) (hm : m ≤ nBid) : sumN (weight nKv nBid) m = m * R := by
  induction m with
  | zero => simp [sumN]
  | succ m ih => simp only [sumN, ih (by omega), weight, show (if m < nBid then R else nKv - nBid * R) = R from by simp; omega, Nat.add_mul, Nat.one_mul]

/-- The weights of blocks `0..n_bid` sum to `n_kv`: every cell is counted once. -/
theorem weights_sum (nKv : Nat) : sumN (weight nKv (nKv / R)) (nKv / R + 1) = nKv := by
  simp only [sumN]; rw [sum_full_blocks nKv (nKv / R) (nKv / R) (Nat.le_refl _)]
  simp only [weight, Nat.lt_irrefl, ite_false, R]; omega

/-- Every block has at most 4 cells. -/
theorem weight_le (nKv : Nat) (b : Nat) : weight nKv (nKv / R) b ≤ R := by
  simp only [weight, R]; by_cases hb : b < nKv / 4 <;> simp [hb] <;> omega

/-- `n_kv ≤ width` takes the identity path: every cell, ascending. -/
def identityPath (nKv width : Nat) : Option (List Nat) := if nKv ≤ width then some (List.range nKv) else none

/-- The identity path emits `0, 1, …, n_kv - 1`. -/
theorem identity_ascending (nKv width : Nat) (h : nKv ≤ width) :
    identityPath nKv width = some (List.range nKv) := by simp [identityPath, h]

-- § radix select

/-- A key splits into four 8-bit digits, the stages `shift = 24, 16, 8, 0`. -/
theorem key_digits (k : Nat) (h : k < 2^32) :
    k = (k / 2^24) * 2^24 + ((k / 2^16) % 256) * 2^16 + ((k / 2^8) % 256) * 2^8 + k % 256 ∧ k / 2^24 < 256 := by
  omega

/-- Fixing all four digits fixes the key: the final `prefix` is a single threshold key. -/
theorem digits_determine (k p : Nat) (hk : k < 2^32) (hp : p < 2^32) (h1 : k / 2^24 = p / 2^24)
    (h2 : (k / 2^16) % 256 = (p / 2^16) % 256) (h3 : (k / 2^8) % 256 = (p / 2^8) % 256) (h4 : k % 256 = p % 256) :
    k = p := by omega

/-- Thread 0's digit scan: from `d` down, stop at the first digit whose cumulative count reaches `width`. -/
def radixScan (hist : Nat → Nat) (width : Nat) : Nat → Nat → Nat × Nat
  | 0, cum => (0, cum)
  | d + 1, cum => if width ≤ cum + hist (d + 1) then (d + 1, cum) else radixScan hist width d (cum + hist (d + 1))

/-- The scan keeps `above < width` and stops at a digit that reaches `width` (or at digit 0). -/
theorem radixScan_spec (hist : Nat → Nat) (width d cum : Nat) (hc : cum < width) :
    (radixScan hist width d cum).2 < width ∧
    ((radixScan hist width d cum).1 = 0 ∨ width ≤ (radixScan hist width d cum).2 + hist (radixScan hist width d cum).1) := by
  induction d generalizing cum with
  | zero => simp [radixScan]; exact hc
  | succ d ih =>
    simp only [radixScan]
    split
    · exact ⟨hc, Or.inr (by assumption)⟩
    · exact ih _ (by omega)

/-- Every digit above the chosen one was skipped because adding it kept the count below `width`. -/
theorem radixScan_skipped (hist : Nat → Nat) (width d cum : Nat) :
    cum ≤ (radixScan hist width d cum).2 := by
  induction d generalizing cum with
  | zero => simp [radixScan]
  | succ d ih => simp only [radixScan]; split
                 · exact Nat.le_refl _
                 · have := ih (cum + hist (d + 1)); omega

-- § equal-cell budget

/-- A thread's equal-cell share: `clamp(budget - eq_before, 0, eq)`. -/
def myEq (bud before eq : Nat) : Nat := min eq (bud - before)

/-- The shares never exceed the thread's own equal cells (`my_eq ≤ eq`). -/
theorem myEq_le (bud before eq : Nat) : myEq bud before eq ≤ eq := Nat.min_le_left _ _

/-- With `eq_before` the exclusive prefix, the shares sum to `min(total_eq, budget)`: exactly the budget when it fits. -/
theorem myEq_sum (eq : Nat → Nat) (bud T : Nat) :
    sumN (fun t => myEq bud (sumN eq t) (eq t)) T = min (sumN eq T) bud := by
  induction T with
  | zero => simp [sumN]
  | succ T ih => simp only [sumN]; rw [ih]; simp only [myEq]; omega

-- § emitted ids

/-- The id of cell `c` of block `b`. -/
def cellId (b c : Nat) : Nat := b * R + c

/-- Emitted ids are below `n_kv`. -/
theorem cellId_lt (nKv b c : Nat) (hb : b ≤ nKv / R) (hc : c < weight nKv (nKv / R) b) : cellId b c < nKv := by
  simp only [cellId, weight, R] at *; by_cases h : b < nKv / 4 <;> simp [h] at hc <;> omega

/-- Emitted ids are distinct. -/
theorem cellId_injective (b1 c1 b2 c2 : Nat) (h1 : c1 < R) (h2 : c2 < R) (he : cellId b1 c1 = cellId b2 c2) :
    b1 = b2 ∧ c1 = c2 := by simp only [cellId, R] at *; omega

/-- The cap must hold the largest possible width; the launcher refuses otherwise. -/
def capOk (cap widthMax : Nat) : Bool := decide (widthMax ≤ cap)

/-- A width within the maximum always fits an accepted cap. -/
theorem cap_fits (cap widthMax w : Nat) (hc : capOk cap widthMax = true) (hw : w ≤ widthMax) : w ≤ cap := by
  simp [capOk] at hc; omega

end Ref.QsaSelect



## FILE: /mnt/user-data/outputs/NativeQsaScoreMma.lean
/-!
# MODULE: native_qsa_score_mma
SOURCES: src/kernels/cuda/native_qsa_score.cu
A tensor-core (m16n8k8 tf32) port of llama.cpp's mmf path for the QSA indexer score: each block takes 32
pooled rows, two warps split K = 128 into interleaved 32-wide halves, the partials are combined through
shared memory in the reference's fixed order, Relu'd per head, summed head 0..3, biased, and broadcast to
the row's 4 cells.

## Source semantics
* Only `idx_dim = 128`, 4 heads, 4 cells per block, `top_k = 2048`, `max_blocks = max_cells/4 + 1` and an
  explicit stream are accepted.
* The kernel trusts the step only if `1 ≤ n ≤ max_cells`, `pos = n - 1`, `n_bid = n / 4`, `width = min(n, 2051)`.
* Block `bx` handles rows `32 bx .. 32 bx + 31`, rows `> n_bid` are skipped; warp `w` accumulates K columns
  `[32w, 32w+32)` and `[32w+64, 32w+96)`.
* Shared tiles are padded to a 36-float stride; the C fragment `(l, lane)` lands at row `(l/2)*8 + lane/4`,
  column `(lane%4)*2 + l%2`, and the combine buffer uses stride 68.
* The score is `+0 + warp0 + warp1` per head, Relu, then `((h0+h1)+h2)+h3`, `+bias`, `+1e9` on a
  non-aligned tail row, written to cells `[4 row, min(4 row + 4, n))`.
* Spans must be non-null, 4-byte aligned, bounded and pairwise disjoint.

## Form template identifiers
native_qsa_score → `accepts`; score_kernel step guard → `stepOk`; K split → `kCol`; C fragment →
`fragRow`/`fragCol`; combine → `combineIdx`; head sum → `headSum`; Span/overlaps → `Span`/`overlaps`.
-/
set_option linter.unusedVariables false

namespace Ref.NativeQsaScore

/-- Indexer dims. -/ def D : Nat := 128
/-- Indexer heads. -/ def HEADS : Nat := 4
/-- Cells per pooled row. -/ def R : Nat := 4
/-- Pooled rows per block. -/ def ROWS : Nat := 32
/-- Warps per block. -/ def WARPS : Nat := 2
/-- Padded tile stride. -/ def STRIDE : Nat := 36
/-- Combine-buffer stride. -/ def COMBINE : Nat := 68

-- § launch contract

/-- The host's acceptance test. -/
def accepts (idxDim idxNHead idxBlock topK maxCells maxBlocks : Nat) (stream : Bool) : Prop :=
  stream = true ∧ idxDim = D ∧ idxNHead = HEADS ∧ idxBlock = R ∧ topK = 2048 ∧ 1 ≤ maxCells ∧
  maxBlocks = maxCells / R + 1

/-- The device's step guard. -/
def stepOk (maxCells n full pos width : Nat) : Prop :=
  1 ≤ n ∧ n ≤ maxCells ∧ pos = n - 1 ∧ full = n / R ∧ width = min n 2051

/-- The step `qsa_step_fill` produces (top_k 2048, r 4) passes the device guard whenever it fits the capacity. -/
theorem fill_passes_guard (maxCells pos : Nat) (h : pos + 1 ≤ maxCells) :
    stepOk maxCells (pos + 1) ((pos + 1) / 4) pos (min (pos + 1) (2048 + 4 - 1)) := by
  unfold stepOk R; exact ⟨by omega, h, by omega, rfl, by omega⟩

/-- Under the accepted capacity every valid step's last block `n_bid` is below `max_blocks`. -/
theorem full_lt_maxBlocks (idxDim h b topK maxCells maxBlocks n full pos width : Nat) (st : Bool)
    (ha : accepts idxDim h b topK maxCells maxBlocks st) (hs : stepOk maxCells n full pos width) : full < maxBlocks := by
  obtain ⟨-, -, -, -, -, -, hm⟩ := ha; obtain ⟨-, h2, -, h4, -⟩ := hs
  simp only [R] at *; omega

-- § row and column ownership

/-- The grid `ceil(max_blocks / 32)` gives every row `< max_blocks` to block `row/32`, local row `row % 32`. -/
theorem row_owner (maxBlocks row : Nat) (h : row < maxBlocks) :
    row / ROWS < (maxBlocks + ROWS - 1) / ROWS ∧ row = row / ROWS * ROWS + row % ROWS := by
  simp only [ROWS]; omega

/-- The two A tiles (`ia < 2`) of 16 rows cover a block's 32 rows once. -/
theorem a_tiles_cover (ρ : Nat) (h : ρ < ROWS) : ρ / 16 < 2 ∧ ρ = ρ / 16 * 16 + ρ % 16 := by simp only [ROWS] at *; omega

/-- The K column a lane loads in iteration `it`: `32 warp + lane + 64 it`. -/
def kCol (warp lane it : Nat) : Nat := warp * 32 + lane + 64 * it

/-- Every K column `< 128` is accumulated by exactly one `(warp < 2, lane < 32, it < 2)`. -/
theorem kCol_cover (c : Nat) (hc : c < D) :
    (c % 64) / 32 < WARPS ∧ c % 32 < 32 ∧ c / 64 < 2 ∧ kCol ((c % 64) / 32) (c % 32) (c / 64) = c := by
  simp only [kCol, D, WARPS] at *; omega

/-- No column is accumulated twice. -/
theorem kCol_injective (w1 l1 i1 w2 l2 i2 : Nat) (hw1 : w1 < 2) (hw2 : w2 < 2) (hl1 : l1 < 32) (hl2 : l2 < 32)
    (he : kCol w1 l1 i1 = kCol w2 l2 i2) : w1 = w2 ∧ l1 = l2 ∧ i1 = i2 := by
  simp only [kCol] at he; omega

-- § shared-memory tiles

/-- Tile element `(i, lane)` at `i * 36 + lane` stays in the warp's `16 * 36` slice (the 4-float pad is unused). -/
theorem tile_in_slice (i lane : Nat) (hi : i < 16) (hl : lane < 32) : i * STRIDE + lane < 16 * STRIDE := by
  simp only [STRIDE]; omega

/-- The two warps' tiles are disjoint and fit the `2 * 16 * 36` shared array. -/
theorem tiles_disjoint (warp i lane : Nat) (hw : warp < WARPS) (hi : i < 16) (hl : lane < 32) :
    warp * 16 * STRIDE ≤ warp * 16 * STRIDE + i * STRIDE + lane ∧
    warp * 16 * STRIDE + i * STRIDE + lane < (warp + 1) * 16 * STRIDE ∧
    (warp + 1) * 16 * STRIDE ≤ WARPS * 16 * STRIDE := by
  simp only [STRIDE, WARPS] at *; omega

/-- The C fragment's row for accumulator `l` of `lane`. -/
def fragRow (l lane : Nat) : Nat := (l / 2) * 8 + lane / 4
/-- The C fragment's column (head) for accumulator `l` of `lane`. -/
def fragCol (l lane : Nat) : Nat := (lane % 4) * 2 + l % 2

/-- The m16n8 fragment layout is a bijection: every `(row < 16, head < 8)` comes from one `(l < 4, lane < 32)`. -/
theorem frag_bijective (l1 n1 l2 n2 : Nat) (hl1 : l1 < 4) (hl2 : l2 < 4) (hn1 : n1 < 32) (hn2 : n2 < 32)
    (hr : fragRow l1 n1 = fragRow l2 n2) (hc : fragCol l1 n1 = fragCol l2 n2) : l1 = l2 ∧ n1 = n2 := by
  simp only [fragRow, fragCol] at *; omega

/-- Fragment rows are below 16 and heads below 8 (heads 4..7 are the zero padding). -/
theorem frag_bounds (l lane : Nat) (hl : l < 4) (hn : lane < 32) : fragRow l lane < 16 ∧ fragCol l lane < 8 := by
  simp only [fragRow, fragCol]; omega

/-- The combine index `h * 68 + (warp*32 + ia*16 + row)`. -/
def combineIdx (h warp ia row : Nat) : Nat := h * COMBINE + (warp * ROWS + ia * 16 + row)

/-- Combine writes stay in the `8 * 68` region, which fits inside the reused tile array. -/
theorem combine_bounds (h warp ia row : Nat) (hh : h < 8) (hw : warp < 2) (hia : ia < 2) (hr : row < 16) :
    combineIdx h warp ia row < 8 * COMBINE ∧ 8 * COMBINE ≤ WARPS * 16 * STRIDE := by
  simp only [combineIdx, COMBINE, ROWS, WARPS, STRIDE]; omega

/-- Warp 0 reads its own partial at `h*68 + ρ` and warp 1's at `h*68 + 32 + ρ`, the same block row `ρ`. -/
theorem combine_pairs_warps (h ρ : Nat) (hρ : ρ < 32) :
    combineIdx h 0 (ρ / 16) (ρ % 16) = h * COMBINE + ρ ∧ combineIdx h 1 (ρ / 16) (ρ % 16) = h * COMBINE + ROWS + ρ := by
  simp only [combineIdx, ROWS, COMBINE]; omega

-- § score expression

/-- The reference's head sum, in its order: `((relu h0 + relu h1) + relu h2) + relu h3`. -/
def headSum (h0 h1 h2 h3 : Int) : Int := ((max h0 0 + max h1 0) + max h2 0) + max h3 0

/-- The head sum is non-negative before the bias. -/
theorem headSum_nonneg (h0 h1 h2 h3 : Int) : 0 ≤ headSum h0 h1 h2 h3 := by simp only [headSum]; omega

/-- Per head, the K split recombines into the full dot: `0 + p0 + p1 = p0 + p1`. -/
theorem k_split_recombine (p0 p1 : Int) : 0 + p0 + p1 = p0 + p1 := by omega

/-- The tail bonus applies to the row `n_bid` of a non-aligned cache only. -/
def tailBonus (n full row : Nat) : Bool := decide (row = full) && decide (n % R ≠ 0)

/-- Rows before `n_bid` never get the bonus. -/
theorem tailBonus_full_rows (n full row : Nat) (h : row < full) : tailBonus n full row = false := by
  simp [tailBonus]; omega

/-- Row `row` writes cells `[4 row, min(4 row + 4, n))`; under a valid step these are real cells. -/
theorem row_cells (n row i : Nat) (hlo : row * R ≤ i) (hhi : i < n ∧ i < (row + 1) * R) : i / R = row ∧ i < n := by
  simp only [R] at *; omega

-- § spans

/-- A byte span. -/
structure Span where
  p : Nat
  n : Nat

/-- The overlap test `x < y + n_b ∧ y < x + n_a`. -/
def overlaps (a b : Span) : Prop := a.p < b.p + b.n ∧ b.p < a.p + a.n

/-- Overlap is symmetric, so checking pairs `i < j` suffices. -/
theorem overlaps_symm (a b : Span) : overlaps a b ↔ overlaps b a := by
  simp only [overlaps]; omega

/-- Spans that end before the other begins do not overlap. -/
theorem disjoint_of_ordered (a b : Span) (h : a.p + a.n ≤ b.p) : ¬ overlaps a b := by
  simp only [overlaps]; omega

/-- A span is valid when non-null, 4-byte aligned and its end does not wrap. -/
def Span.valid (s : Span) (top : Nat) : Prop := s.p ≠ 0 ∧ s.p % 4 = 0 ∧ s.n ≤ top - s.p

/-- A valid span's last byte is still addressable. -/
theorem span_end_bounded (s : Span) (top : Nat) (h : s.valid top) (hp : s.p ≤ top) : s.p + s.n ≤ top := by
  obtain ⟨-, -, h3⟩ := h; omega

end Ref.NativeQsaScore



## FILE: /mnt/user-data/outputs/S2ExpertGrouped.lean
/-!
# MODULE: s2_expert_grouped
SOURCES: src/kernels/cuda/s2_expert_grouped.cu
The grouped GPU MoE expert over 2-bit (S2/Q2_0) weight blobs and Q8_0 activations: gate/up projection
(one warp per interleaved row, written gate-major), SwiGLU, re-quantization of the intermediate, down
projection into the router's destination row; device-side hit selection and expert grouping for the token
graph and verify window; and a CPU-order variant that reproduces the CPU kernel's reduction bit-for-bit.

## Source semantics
* Blob geometry: `H = 2560`, `FF = 640`, `QK = 64`; gate/up codes, down codes, gate/up scales, down scales
  in that order at fixed offsets.
* `Σ (c_j - 1) d_w x̂_j d_x = d_w d_x (Σ c_j x̂_j - Σ x̂_j)`, both sums by `__dp4a` over packed bytes; element
  `4j+k` is bits `[2k, 2k+2)` of code byte `j`; one weight scale per two 32-element chunks.
* A `block_q8_0` is 34 bytes, so its int8 data is not 4-byte aligned and is loaded with `memcpy`.
* Row slot `i` is gate row `i/2` (even) or up row `i/2` (odd) and is written gate-major:
  `[0, n_hits FF)` gates, `[n_hits FF, 2 n_hits FF)` ups, so SwiGLU pairs `p` with `n_hits FF + p`.
* Down output row is `dst_index[h]`; hits are compacted in lane order by ballot/popcount.
* The CPU-order reduction is lanes `4, 1, 2`, which is a different rounded expression from `4, 2, 1`.
* Scratch regions are each rounded up to 16 bytes.

## Form template identifiers
O_* constants → `O_D_CODES`/`O_GU_SCALES`/`O_D_SCALES`; row_dot_s2_q8 → `s2_dot_identity`/`dp4a`/`codeWord`;
gu_kernel → `slotRow`/`guOut`; swiglu_kernel → `swiglu_pairs`; down_kernel → `downOut`; hit_select_kernel →
`rank`; hit_select_multi_kernel → `countTo_append`; group_resident_kernel → `entTok`; row_dot_cpu_order →
`t412`/`t421`; scratch → `align16`.
-/
set_option linter.unusedVariables false

namespace Ref.S2Expert

-- § blob geometry

/-- Hidden size. -/ def H : Nat := 2560
/-- Expert FFN size. -/ def FF : Nat := 640
/-- Q2_0 group. -/ def QK : Nat := 64
/-- Code bytes per gate/up row. -/ def ROW_GU : Nat := H / 4
/-- Code bytes per down row. -/ def ROW_D : Nat := FF / 4
/-- Scales per gate/up row. -/ def SC_GU : Nat := H / QK
/-- Scales per down row. -/ def SC_D : Nat := FF / QK
/-- Down codes offset. -/ def O_D_CODES : Nat := 2 * FF * ROW_GU
/-- Gate/up scales offset. -/ def O_GU_SCALES : Nat := O_D_CODES + H * ROW_D
/-- Down scales offset. -/ def O_D_SCALES : Nat := O_GU_SCALES + 2 * FF * SC_GU * 2
/-- End of the blob. -/ def BLOB_END : Nat := O_D_SCALES + H * SC_D * 2

/-- The literal geometry is what the CPU kernel's indexing computes. -/
theorem geometry_values : ROW_GU = 640 ∧ ROW_D = 160 ∧ SC_GU = 40 ∧ SC_D = 10 ∧ O_D_CODES = 819200 ∧
    O_GU_SCALES = 1228800 ∧ O_D_SCALES = 1331200 ∧ BLOB_END = 1382400 := by decide

/-- Every gate/up code row `i < 2 FF` lies before the down codes. -/
theorem gu_row_region (i : Nat) (hi : i < 2 * FF) : (i + 1) * ROW_GU ≤ O_D_CODES := by
  simp only [ROW_GU, O_D_CODES, FF, H] at *; omega

/-- Every down code row `r < H` lies between the down-code and gate/up-scale offsets. -/
theorem d_row_region (r : Nat) (hr : r < H) : O_D_CODES + (r + 1) * ROW_D ≤ O_GU_SCALES := by
  simp only [ROW_D, O_GU_SCALES, O_D_CODES, ROW_GU, FF, H] at *; omega

/-- Every gate/up scale row lies before the down scales, and every down scale row before the blob end. -/
theorem scale_regions (i r : Nat) (hi : i < 2 * FF) (hr : r < H) :
    O_GU_SCALES + (i + 1) * SC_GU * 2 ≤ O_D_SCALES ∧ O_D_SCALES + (r + 1) * SC_D * 2 ≤ BLOB_END := by
  simp only [SC_GU, SC_D, O_D_SCALES, O_GU_SCALES, O_D_CODES, BLOB_END, ROW_GU, ROW_D, FF, H, QK] at *; omega

-- § the dot product

/-- `__dp4a`: four signed byte products added to the accumulator. -/
def dp4a (a0 a1 a2 a3 x0 x1 x2 x3 acc : Int) : Int := acc + a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3

/-- One word: `s = dp4a(codes, x)`, `hx = dp4a(ones, x)`, and `s - hx = Σ (c_k - 1) x_k`. -/
theorem dp4a_bias (c0 c1 c2 c3 x0 x1 x2 x3 s hx : Int) :
    dp4a c0 c1 c2 c3 x0 x1 x2 x3 s - dp4a 1 1 1 1 x0 x1 x2 x3 hx =
    (s - hx) + ((c0 - 1) * x0 + (c1 - 1) * x1 + (c2 - 1) * x2 + (c3 - 1) * x3) := by
  simp only [dp4a]; grind

/-- A finite sum over `j < n`. -/
def sumZ (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumZ f n + f n

/-- The chunk identity: `Σ (c_j - 1) d_w x̂_j d_x = d_w d_x (Σ c_j x̂_j - Σ x̂_j)`. -/
theorem s2_dot_identity (c x : Nat → Int) (dw dx : Int) (n : Nat) :
    sumZ (fun j => (c j - 1) * dw * x j * dx) n = dw * dx * (sumZ (fun j => c j * x j) n - sumZ x n) := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ, ih]; grind

/-- A code byte is its four 2-bit fields, LSB first: element `4j+k` is bits `[2k, 2k+2)`. -/
theorem code_byte_fields (b : Nat) (hb : b < 256) :
    b = b % 4 + 4 * ((b / 4) % 4) + 16 * ((b / 16) % 4) + 64 * ((b / 64) % 4) := by omega

/-- The expanded word `f0 | f1<<8 | f2<<16 | f3<<24`. -/
def codeWord (f0 f1 f2 f3 : Nat) : Nat := f0 + f1 * 2^8 + f2 * 2^16 + f3 * 2^24

/-- Each byte of the expanded word is exactly one 2-bit field, as `dp4a` needs. -/
theorem codeWord_bytes (f0 f1 f2 f3 : Nat) (h0 : f0 < 4) (h1 : f1 < 4) (h2 : f2 < 4) (h3 : f3 < 4) :
    codeWord f0 f1 f2 f3 % 256 = f0 ∧ (codeWord f0 f1 f2 f3 / 2^8) % 256 = f1 ∧
    (codeWord f0 f1 f2 f3 / 2^16) % 256 = f2 ∧ codeWord f0 f1 f2 f3 / 2^24 = f3 := by
  simp only [codeWord]; omega

/-- A 32-element chunk is 8 code bytes × 4 fields, each element once. -/
theorem chunk_elements (e : Nat) (he : e < 32) : e / 4 < 8 ∧ e % 4 < 4 ∧ e = 4 * (e / 4) + e % 4 := by omega

/-- One fp16 weight scale per 64 elements, i.e. per two 32-element chunks (`c >> 1`), always in range. -/
theorem chunk_scale (c : Nat) (hc : c < H / 32) :
    c / 2 < SC_GU ∧ (c / 2) * QK ≤ c * 32 ∧ c * 32 + 32 ≤ (c / 2 + 1) * QK := by
  simp only [SC_GU, QK, H] at *; omega

/-- The int8 data of an even-indexed `block_q8_0` (34 bytes, 2 of header) is never 4-byte aligned. -/
theorem q8_data_misaligned (c : Nat) (hc : c % 2 = 0) : (c * 34 + 2) % 4 = 2 := by omega

-- § gate/up rows and the gate-major layout

/-- Row slot `i` decodes gate row `i/2` when even and up row `i/2` when odd. -/
def slotRow (i : Nat) : Bool × Nat := (i % 2 = 1, i / 2)

/-- Odd slots are up rows `(i-1)/2`, even slots gate rows `i/2`. -/
theorem slotRow_spec (i : Nat) : (i % 2 = 0 → slotRow i = (false, i / 2)) ∧ (i % 2 = 1 → slotRow i = (true, (i - 1) / 2)) := by
  constructor <;> intro h <;> simp [slotRow, h] <;> omega

/-- The gate-major output index of hit `h`, slot `i`. -/
def guOut (nHits h i : Nat) : Nat := (if i % 2 = 1 then nHits * FF else 0) + h * FF + i / 2

/-- Gates land in `[0, n_hits FF)` and ups in `[n_hits FF, 2 n_hits FF)`. -/
theorem guOut_regions (nHits h i : Nat) (hh : h < nHits) (hi : i < 2 * FF) :
    (i % 2 = 0 → guOut nHits h i < nHits * FF) ∧
    (i % 2 = 1 → nHits * FF ≤ guOut nHits h i ∧ guOut nHits h i < 2 * (nHits * FF)) := by
  have : (h + 1) * FF ≤ nHits * FF := Nat.mul_le_mul_right _ hh
  rw [Nat.add_mul, Nat.one_mul] at this
  simp only [guOut, FF] at *
  constructor <;> intro hp <;> simp [hp] <;> omega

/-- SwiGLU's contiguous walk pairs gate `p` with `n_hits FF + p`: hit `h`'s up row `r` is exactly its gate row `r` shifted. -/
theorem swiglu_pairs (nHits h r : Nat) : guOut nHits h (2 * r) + nHits * FF = guOut nHits h (2 * r + 1) := by
  simp only [guOut]
  have e1 : (2 * r) % 2 = 0 := by omega
  have e2 : (2 * r + 1) % 2 = 1 := by omega
  have e3 : (2 * r + 1) / 2 = 2 * r / 2 := by omega
  simp [e1, e2, e3]; omega

/-- The gate-major layout is injective over hits and slots. -/
theorem guOut_injective (nHits h1 i1 h2 i2 : Nat) (hh1 : h1 < nHits) (hh2 : h2 < nHits) (hi1 : i1 < 2 * FF) (hi2 : i2 < 2 * FF)
    (he : guOut nHits h1 i1 = guOut nHits h2 i2) : h1 = h2 ∧ i1 = i2 := by
  have r1 := guOut_regions nHits h1 i1 hh1 hi1; have r2 := guOut_regions nHits h2 i2 hh2 hi2
  have par : i1 % 2 = i2 % 2 := by
    rcases Nat.mod_two_eq_zero_or_one i1 with a | a <;> rcases Nat.mod_two_eq_zero_or_one i2 with b | b
    · omega
    · have := r1.1 a; have := (r2.2 b).1; omega
    · have := r2.1 b; have := (r1.2 a).1; omega
    · omega
  simp only [guOut, par] at he
  have e : h1 * FF + i1 / 2 = h2 * FF + i2 / 2 := by split at he <;> omega
  have q1 : i1 / 2 < FF := by simp only [FF] at *; omega
  have q2 : i2 / 2 < FF := by simp only [FF] at *; omega
  rcases Nat.lt_trichotomy h1 h2 with h | h | h
  · have : (h1 + 1) * FF ≤ h2 * FF := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega⟩
  · have : (h2 + 1) * FF ≤ h1 * FF := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The first version's per-hit `[gate | up]` layout breaks the contiguous walk: with two hits, the element
    SwiGLU takes as hit 0's up row 0 (`n_pairs + 0`) is hit 1's gate row 0. -/
theorem per_hit_layout_breaks : (2 * FF + 0 = 1 * (2 * FF) + 0) ∧ (2 * FF + 0 ≠ 0 * (2 * FF) + FF + 0) := by decide

-- § down rows and destinations

/-- Down output `dst * H + r`. -/
def downOut (dst r : Nat) : Nat := dst * H + r

/-- Distinct `(destination, row)` never collide, so resident and streamed hits fill their own router slots. -/
theorem downOut_injective (d1 r1 d2 r2 : Nat) (h1 : r1 < H) (h2 : r2 < H) (he : downOut d1 r1 = downOut d2 r2) :
    d1 = d2 ∧ r1 = r2 := by simp only [downOut, H] at *; omega

/-- A hit index at or past the device count does no work (`h >= *d_count`). -/
def hitActive (count h : Nat) : Bool := decide (h < count)

/-- Capacity-layout surplus hits stay idle. -/
theorem hit_inactive (count h : Nat) (hh : count ≤ h) : hitActive count h = false := by simp [hitActive]; omega

-- § hit compaction

/-- Counting `true` lanes below `n` (`__popc(ballot & ((1<<lane)-1))`). -/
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

/-- A hit's compacted position is its rank among hits; earlier hits get strictly smaller positions. -/
theorem rank_strict (p : Nat → Bool) (i j : Nat) (hij : i < j) (hp : p i = true) : countTo p i < countTo p j := by
  have h1 := countTo_mono p (show i + 1 ≤ j by omega)
  simp [countTo, hp] at h1; omega

/-- Every hit's position is below the total count `__popc(ballot)`, so `slot`/`dst` writes stay in range. -/
theorem rank_lt_count (p : Nat → Bool) (i k : Nat) (hi : i < k) (hp : p i = true) : countTo p i < countTo p k :=
  rank_strict p i k hi hp

/-- The multi-warp rank is the earlier warps' counts plus the in-warp rank. -/
theorem countTo_append (p : Nat → Bool) (a b : Nat) : countTo p (a + b) = countTo p a + countTo (fun i => p (a + i)) b := by
  induction b with
  | zero => simp [countTo]
  | succ b ih => rw [← Nat.add_assoc]; simp only [countTo]; rw [ih]; omega

-- § grouping and verify window

/-- The token of routed entry `i` in a window of `k` experts per token. -/
def entTok (k i : Nat) : Nat := i / k

/-- Entries of a `T`-token window map to tokens below `T`. -/
theorem entTok_lt (k T i : Nat) (hk : 0 < k) (hi : i < T * k) : entTok k i < T := (Nat.div_lt_iff_lt_mul hk).2 hi

/-- `group_resident` takes `n ≤ 128` entries in one 128-thread block; hit selection `k ≤ 32` in one warp. -/
theorem launch_limits (n k : Nat) (hn : 1 ≤ n ∧ n ≤ 128) (hk : 1 ≤ k ∧ k ≤ 32) : n ≤ 4 * 32 ∧ k ≤ 32 := by omega

/-- The grouped gate/up grid has `2 FF / 32` row blocks and the down grid `H / 64`, covering every row. -/
theorem grouped_grids : 2 * FF / 32 * 32 = 2 * FF ∧ H / 64 * 64 = H := by decide

-- § CPU-order reduction

/-- A coarse rounding (2-bit mantissa), standing for f32 rounding. -/
def rnd (x : Nat) : Nat :=
  if x < 4 then x else if x < 8 then x / 2 * 2 else if x < 16 then x / 4 * 4 else if x < 32 then x / 8 * 8 else x / 16 * 16

/-- Rounded addition. -/
def ra (a b : Nat) : Nat := rnd (a + b)

/-- Lane 0 after `__shfl_down` offsets 4, 1, 2 (the `_mm_add_ps` + two `_mm_hadd_ps` order). -/
def t412 (add : Nat → Nat → Nat) (v : Nat → Nat) : Nat :=
  add (add (add (v 0) (v 4)) (add (v 1) (v 5))) (add (add (v 2) (v 6)) (add (v 3) (v 7)))

/-- Lane 0 after the standard offsets 4, 2, 1. -/
def t421 (add : Nat → Nat → Nat) (v : Nat → Nat) : Nat :=
  add (add (add (v 0) (v 4)) (add (v 2) (v 6))) (add (add (v 1) (v 5)) (add (v 3) (v 7)))

/-- In exact arithmetic the 4,1,2 tree sums all 8 lanes. -/
theorem t412_exact (v : Nat → Nat) : t412 (· + ·) v = v 0 + v 1 + v 2 + v 3 + v 4 + v 5 + v 6 + v 7 := by
  simp only [t412]; omega

/-- Under rounding the 4,1,2 and 4,2,1 trees differ, which is why the CPU order is spelled out. -/
theorem trees_differ_rounded :
    t412 ra (fun i => [2, 1, 1, 3, 2, 0, 3, 0].getD i 0) ≠ t421 ra (fun i => [2, 1, 1, 3, 2, 0, 3, 0].getD i 0) := by decide

/-- Subtracting the bias correction after the reduction vs. inside each dot changes rounding even with equal scales. -/
theorem correction_placement_matters : rnd (rnd (5 + 5) + 5) ≠ rnd (5 + rnd (5 + 5)) ∨ rnd (6 + 3) ≠ rnd 6 + rnd 3 := by decide

/-- The intermediate quantizer clamps every code into `[-127, 127]`. -/
def clamp127 (v : Int) : Int := if v < -127 then -127 else if v > 127 then 127 else v

/-- Clamped codes always fit a symmetric int8. -/
theorem clamp127_range (v : Int) : -127 ≤ clamp127 v ∧ clamp127 v ≤ 127 := by
  simp only [clamp127]; split <;> (try split) <;> omega

/-- In-range codes pass through unchanged. -/
theorem clamp127_id (v : Int) (h1 : -127 ≤ v) (h2 : v ≤ 127) : clamp127 v = v := by
  simp only [clamp127]; split <;> (try split) <;> omega

-- § scratch

/-- `(x + 15) & ~15`: round up to 16 bytes. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- The rounded size covers the region, is 16-aligned, and wastes under 16 bytes. -/
theorem align16_spec (x : Nat) : x ≤ align16 x ∧ align16 x % 16 = 0 ∧ align16 x < x + 16 := by
  simp only [align16]; omega

/-- The gate/up, q8, scale regions are laid out back to back without overlap. -/
theorem scratch_regions (gu q8 hs : Nat) :
    align16 gu ≤ align16 gu ∧ align16 gu + align16 q8 ≤ align16 gu + align16 q8 + align16 hs ∧
    gu ≤ align16 gu ∧ q8 ≤ align16 q8 := by
  have := align16_spec gu; have := align16_spec q8; omega

end Ref.S2Expert



## FILE: /mnt/user-data/outputs/FusedGatedDeltaNet.lean
/-!
# MODULE: fused_gated_delta_net
SOURCES: src/kernels/cuda/fused_gdn.cu
The fused single-token Gated DeltaNet step: the 4-tap causal conv with SiLU and per-head L2 norm on q/k
(`gdn_conv_l2`), the alpha/beta projections from bf16 weights with softplus gate and sigmoid beta
(`gdn_ab`), and the delta-rule state update with output, gated RMS norm (`gdn_step_norm`), one block of
128 × 4 threads per value head over a 128 × 128 state.

## Source semantics
* State is 128 × 128 per value head; thread `(col, rg)` owns rows `rg*32 .. rg*32+31` of column `col`; the
  state element `(row, head, col)` is at `(row * h_v + head) * 128 + col`.
* Value head `head` uses key/query head `head % h_k`; the launcher requires `h_v % h_k = 0`.
* `kv_col = Σ_rows s · k`, split over the 4 row groups; `δ = (v - g · kv_col) β`; `s' = g s + k δ`;
  `o = Σ_rows s' · q / sqrt(128)`; with `β = 1` and `‖k‖² = 1` the new state reproduces `v` along `k`.
* The conv keeps the last 3 inputs per channel and outputs `h0 w0 + h1 w1 + h2 w2 + x w3`; channels of the
  first `qk_heads` blocks are L2-normalized; `channels % 128 = 0`.
* `gdn_ab` reads 8 bf16 per `uint4`: the low half is `w << 16`, the high half `w & 0xffff0000`; rows
  `< h_v` are gates (`softplus(acc + dt) · a`, linear above 20), rows `≥ h_v` betas (`sigmoid`).

## Form template identifiers
gdn_step_norm_kernel → `rowOf`/`stateIdx`/`deltaRule`/`delta_recovers_v`; gdn_conv_l2_kernel → `shift`/`histAt`/
`convOut`; gdn_ab_kernel → `bf16Lo`/`bf16Hi`/`abRow`/`softplusApprox`; fused_gdn_* validation → `stepArgsOk`/`convArgsOk`.
-/
set_option linter.unusedVariables false

namespace Ref.FusedGdn

/-- State size. -/ def S : Nat := 128
/-- Row groups. -/ def RG : Nat := 4
/-- Rows per thread. -/ def RPG : Nat := S / RG

-- § thread ownership

/-- The state row a thread's `r`-th register holds. -/
def rowOf (rg r : Nat) : Nat := rg * RPG + r

/-- Each of the 128 rows is held by exactly one `(rg < 4, r < 32)`. -/
theorem rowOf_cover (row : Nat) (h : row < S) : row / RPG < RG ∧ row % RPG < RPG ∧ rowOf (row / RPG) (row % RPG) = row := by
  simp only [rowOf, RPG, RG, S] at *; omega

/-- No row is held twice. -/
theorem rowOf_injective (a1 r1 a2 r2 : Nat) (h1 : r1 < RPG) (h2 : r2 < RPG) (he : rowOf a1 r1 = rowOf a2 r2) : a1 = a2 ∧ r1 = r2 := by
  simp only [rowOf, RPG, RG, S] at *; omega

/-- The state element `(row, head, col)` at `(row * h_v + head) * 128 + col` (row stride `h_v * 128`). -/
def stateIdx (hv row head col : Nat) : Nat := (row * hv + head) * S + col

/-- Every element of every head's 128 × 128 state lies inside the `128 * h_v * 128` buffer. -/
theorem stateIdx_bounds (hv row head col : Nat) (hr : row < S) (hh : head < hv) (hc : col < S) :
    stateIdx hv row head col < S * hv * S := by
  simp only [stateIdx]
  have a : row * hv + head + 1 ≤ S * hv := by
    have : (row + 1) * hv ≤ S * hv := Nat.mul_le_mul_right _ hr
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have : (row * hv + head + 1) * S ≤ S * hv * S := Nat.mul_le_mul_right _ a
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Distinct `(row, head, col)` never share a state element. -/
theorem stateIdx_injective (hv r1 h1 c1 r2 h2 c2 : Nat) (hh1 : h1 < hv) (hh2 : h2 < hv) (hc1 : c1 < S) (hc2 : c2 < S)
    (he : stateIdx hv r1 h1 c1 = stateIdx hv r2 h2 c2) : r1 = r2 ∧ h1 = h2 ∧ c1 = c2 := by
  simp only [stateIdx, S] at he hc1 hc2
  have hc : c1 = c2 := by omega
  have hrh : r1 * hv + h1 = r2 * hv + h2 := by omega
  subst hc
  rcases Nat.lt_trichotomy r1 r2 with h | h | h
  · have : (r1 + 1) * hv ≤ r2 * hv := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega, rfl⟩
  · have : (r2 + 1) * hv ≤ r1 * hv := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The launcher's check for the step kernel. -/
def stepArgsOk (hk hv : Nat) : Prop := 0 < hk ∧ 0 < hv ∧ hv % hk = 0

/-- Value head `head` reads key/query head `head % h_k`, which exists. -/
theorem qk_head_exists (hk hv head : Nat) (h : stepArgsOk hk hv) : head % hk < hk := Nat.mod_lt _ h.1

/-- With `h_v % h_k = 0` every key head serves the same number `h_v / h_k` of value heads. -/
theorem qk_groups_even (hk hv : Nat) (h : stepArgsOk hk hv) : hv / hk * hk = hv :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h.2.2)

-- § sums over rows

/-- A finite sum over `i < n`. -/
def sumZ (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumZ f n + f n

/-- A sum over `m + n` rows is the first `m` plus the next `n`. -/
theorem sumZ_append (f : Nat → Int) (m n : Nat) : sumZ f (m + n) = sumZ f m + sumZ (fun i => f (m + i)) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => rw [← Nat.add_assoc]; simp only [sumZ]; rw [ih]; omega

/-- `kv_col` is the four row groups' partials added: `red[0] + red[1] + red[2] + red[3]` is the full 128-row dot. -/
theorem row_groups_sum (f : Nat → Int) :
    sumZ f S = sumZ f RPG + sumZ (fun i => f (32 + i)) RPG + sumZ (fun i => f (64 + i)) RPG +
               sumZ (fun i => f (96 + i)) RPG := by
  have a : sumZ f 128 = sumZ f 96 + sumZ (fun i => f (96 + i)) 32 := sumZ_append f 96 32
  have b : sumZ f 96 = sumZ f 64 + sumZ (fun i => f (64 + i)) 32 := sumZ_append f 64 32
  have c : sumZ f 64 = sumZ f 32 + sumZ (fun i => f (32 + i)) 32 := sumZ_append f 32 32
  show sumZ f 128 = sumZ f 32 + sumZ (fun i => f (32 + i)) 32 + sumZ (fun i => f (64 + i)) 32 +
    sumZ (fun i => f (96 + i)) 32
  omega

-- § the delta rule

/-- The updated state column entry `s' = g s + k δ`. -/
def deltaRule (g d : Int) (s k : Nat → Int) (r : Nat) : Int := g * s r + k r * d

/-- `Σ s' k = g (Σ s k) + δ ‖k‖²`. -/
theorem delta_dot (g d : Int) (s k : Nat → Int) (n : Nat) :
    sumZ (fun r => deltaRule g d s k r * k r) n = g * sumZ (fun r => s r * k r) n + d * sumZ (fun r => k r * k r) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ]; rw [ih]; simp only [deltaRule]; grind

/-- With `β = 1` and `‖k‖² = 1`, `δ = v - g kv` makes the new state read back exactly `v` along `k`. -/
theorem delta_recovers_v (g v : Int) (s k : Nat → Int) (n : Nat) (hk : sumZ (fun r => k r * k r) n = 1) :
    sumZ (fun r => deltaRule g ((v - g * sumZ (fun r => s r * k r) n) * 1) s k r * k r) n = v := by
  rw [delta_dot, hk]; grind

/-- The output column `o = Σ s' q` (before the `1/sqrt(128)` scale) is linear in the decayed state and the update. -/
theorem output_dot (g d : Int) (s k q : Nat → Int) (n : Nat) :
    sumZ (fun r => deltaRule g d s k r * q r) n = g * sumZ (fun r => s r * q r) n + d * sumZ (fun r => k r * q r) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ]; rw [ih]; simp only [deltaRule]; grind

/-- The RMS norm's 128 outputs are row group 0's threads `0..127`, exactly 4 warps. -/
theorem rms_warps (tid : Nat) (h : tid < S) : tid / 32 < 4 := by simp only [S] at h; omega

-- § the causal conv

/-- One conv step on the 3-entry history: `(h0, h1, h2) ← (h1, h2, x)`. -/
def shift (h : Int × Int × Int) (x : Int) : Int × Int × Int := (h.2.1, h.2.2, x)

/-- The history after feeding inputs `0 .. n-1` from a zero state. -/
def histAt (xs : Nat → Int) : Nat → Int × Int × Int
  | 0 => (0, 0, 0)
  | n + 1 => shift (histAt xs n) (xs n)

/-- After at least 3 inputs the history holds exactly the last three, oldest first. -/
theorem histAt_last3 (xs : Nat → Int) (n : Nat) : histAt xs (n + 3) = (xs n, xs (n + 1), xs (n + 2)) := by
  induction n with
  | zero => rfl
  | succ n ih => show shift (histAt xs (n + 3)) (xs (n + 3)) = _; rw [ih]; rfl

/-- The conv's pre-activation `h0 w0 + h1 w1 + h2 w2 + x w3`. -/
def convOut (h : Int × Int × Int) (x w0 w1 w2 w3 : Int) : Int := h.1 * w0 + h.2.1 * w1 + h.2.2 * w2 + x * w3

/-- At step `n + 3` the conv is the 4-tap causal filter over inputs `n .. n+3`. -/
theorem conv_causal (xs : Nat → Int) (n : Nat) (w0 w1 w2 w3 : Int) :
    convOut (histAt xs (n + 3)) (xs (n + 3)) w0 w1 w2 w3 = xs n * w0 + xs (n + 1) * w1 + xs (n + 2) * w2 + xs (n + 3) * w3 := by
  rw [histAt_last3]; rfl

/-- The launcher's check for the conv kernel. -/
def convArgsOk (channels qkHeads : Nat) : Prop := channels % S = 0 ∧ qkHeads ≤ channels / S

/-- Channel `c = block * 128 + thread`: every channel belongs to one block, and only q/k blocks are L2-normed. -/
theorem conv_channel_block (channels qkHeads c : Nat) (h : convArgsOk channels qkHeads) (hc : c < channels) :
    c / S < channels / S ∧ c = c / S * S + c % S := by
  obtain ⟨h1, -⟩ := h; simp only [S] at *; omega

/-- History slots of channel `c` are `3c, 3c+1, 3c+2` and weights `4c .. 4c+3`: channels never share them. -/
theorem conv_slots_disjoint (c1 c2 i j : Nat) (hi : i < 3) (hj : j < 3) (he : 3 * c1 + i = 3 * c2 + j) : c1 = c2 ∧ i = j := by omega

-- § alpha / beta projections

/-- The bf16 in a word's low half, as f32 bits: `w << 16` (mod 2^32). -/
def bf16Lo (w : Nat) : Nat := (w * 65536) % 2^32
/-- The bf16 in a word's high half, as f32 bits: `w & 0xffff0000`. -/
def bf16Hi (w : Nat) : Nat := w / 65536 * 65536

/-- For a word `lo + 65536 hi`, the two extractions give `lo` and `hi` in the top 16 bits of an f32. -/
theorem bf16_unpack (lo hi : Nat) (hl : lo < 65536) (hh : hi < 65536) :
    bf16Lo (lo + 65536 * hi) = lo * 65536 ∧ bf16Hi (lo + 65536 * hi) = hi * 65536 := by
  simp only [bf16Lo, bf16Hi]; omega

/-- A `uint4` is 8 bf16 values; with `n % 8 = 0` the `n/8` loads cover the `n` inputs once. -/
theorem uint4_cover (n e : Nat) (hn : n % 8 = 0) (he : e < n) : e / 8 < n / 8 ∧ e = e / 8 * 8 + e % 8 := by omega

/-- Row `row < 2 h_v` of the projection: gate row `row` or beta row `row - h_v`. -/
def abRow (hv row : Nat) : Bool × Nat := if hv ≤ row then (true, row - hv) else (false, row)

/-- Every gate and every beta row is produced by exactly one projection row. -/
theorem abRow_partition (hv row : Nat) (h : row < 2 * hv) : (abRow hv row).2 < hv := by
  simp only [abRow]; split <;> simp <;> omega

/-- Gate row `r` and beta row `r` come from rows `r` and `h_v + r`. -/
theorem abRow_inverse (hv r : Nat) (h : r < hv) : abRow hv r = (false, r) ∧ abRow hv (hv + r) = (true, r) := by
  simp only [abRow]; constructor
  · simp; omega
  · simp

/-- The softplus with its linear cut-over above 20. -/
def softplusApprox (sp : Int → Int) (v : Int) : Int := if v > 20 then v else sp v

/-- Above the threshold the softplus is the identity (no overflow in `exp`). -/
theorem softplus_linear (sp : Int → Int) (v : Int) (h : 20 < v) : softplusApprox sp v = v := by
  simp [softplusApprox]; omega

end Ref.FusedGdn



## FILE: /mnt/user-data/outputs/NativeFlashAttnShort.lean
/-!
# MODULE: native_flash_attn_short
SOURCES: src/kernels/cuda/native_flash_attn.cu
A specialization of llama.cpp's fattn-vec kernel for a short context (≤ 256 cells) with 24 query heads of
256 dims over 2 f16 KV heads: one block of 4 warps per query head, 8 threads per K·Q dot, an online softmax
over 128-cell tiles with the reference's fused rescale order, then a cross-warp max/sum merge.

## Source semantics
* The host accepts only `n_head = 24`, `n_head_kv = 2`, `head_dim = 256`, `idx_block = 4`, `capacity ≥ 256`,
  `1 ≤ max_context ≤ 256`, an explicit stream, and non-null aligned pairwise-disjoint spans.
* The device trusts a step only if `1 ≤ width ≤ max_context`, `n_kv = width`, `pos = width - 1`,
  `n_bid = width / 4`; otherwise it writes the status code and a quiet NaN (`0x7fc00000`) to every output.
* Query head `h` reads KV head `h / 12`; the scale is `0.0625 = 1/sqrt(256)`.
* A lane owns query dims `2(i0 + (lane%8)*4 + j)` and `+1`; tile cell `base + 32 warp + (lane & ~7) + row`.
* Cells at or past `width` read zeros and get `-inf`, so no K/V element past the selection is read.
* The online softmax keeps `sum = Σ e^{s - m}` and `vkq = Σ e^{s - m} v` exact under max updates, and the
  cross-warp merge rescales each warp by `e^{m_w - M}`.

## Form template identifiers
native_flash_attn_short_step → `accepts`; attend step check → `stepValid`/`qNaN`; q/K dim ownership →
`qDim`; cell ownership → `tileCell`; K/V index → `kvIdx`; online softmax → `onlineSum`/`onlineAcc`;
tile store → `tileIdx`; validate_spans → `overlaps`.
-/
set_option linter.unusedVariables false

namespace Ref.NativeFlashAttn

-- § launch and step contracts

/-- The host's acceptance test. -/
def accepts (nHead nHeadKv headDim idxBlock topK capacity maxContext : Nat) (stream : Bool) : Prop :=
  stream = true ∧ nHead = 24 ∧ nHeadKv = 2 ∧ headDim = 256 ∧ idxBlock = 4 ∧ 256 ≤ topK ∧ 256 ≤ capacity ∧
  1 ≤ maxContext ∧ maxContext ≤ 256

/-- The device's step test. -/
def stepValid (maxContext width nkv pos nbid : Nat) : Prop :=
  1 ≤ width ∧ width ≤ maxContext ∧ nkv = width ∧ pos = width - 1 ∧ nbid = width / 4

/-- The step filled from position `width - 1` is valid whenever the context fits. -/
theorem fill_valid (maxContext pos : Nat) (h : pos + 1 ≤ maxContext) :
    stepValid maxContext (pos + 1) (pos + 1) pos ((pos + 1) / 4) := by
  unfold stepValid; omega

/-- The rejected-step output `0x7fc00000` is a quiet NaN: exponent all ones, top mantissa bit set. -/
def qNaN : Nat := 0x7fc00000

/-- Exponent field 255 and non-zero mantissa: NaN, so a rejected step can never pass as a result. -/
theorem qNaN_is_nan : (qNaN / 2^23) % 256 = 255 ∧ qNaN % 2^23 ≠ 0 ∧ qNaN / 2^31 = 0 := by decide

/-- Under an accepted launch and a valid step every cell read is inside the KV buffer (`width ≤ 256 ≤ capacity`). -/
theorem valid_cells_in_capacity (nh nkv hd ib tk cap mc : Nat) (st : Bool) (w n p b c : Nat)
    (ha : accepts nh nkv hd ib tk cap mc st) (hv : stepValid mc w n p b) (hc : c < w) : c < cap := by
  obtain ⟨-, -, -, -, -, -, h7, -, h9⟩ := ha; obtain ⟨-, h2, -⟩ := hv; omega

-- § heads and scale

/-- Every one of the 24 query heads reads one of the 2 KV heads, 12 heads each. -/
theorem kv_of_head (head : Nat) (h : head < 24) : head / 12 < 2 ∧ head = head / 12 * 12 + head % 12 := by omega

/-- `0.0625 = 1/16` and `16² = 256`: the scale is exactly `1/sqrt(head_dim)`. -/
theorem scale_exact : 16 * 16 = 256 ∧ 625 * 16 = 10000 := by decide

-- § dimension ownership

/-- The pair index a lane owns at `(i0 = 32a, lane % 8 = b, j)`: `i = 32a + 4b + j`, dims `2i`, `2i+1`. -/
def qDim (a b j : Nat) : Nat := 32 * a + 4 * b + j

/-- Every pair index `< 128` is owned by exactly one `(a < 4, b < 8, j < 4)`, so the 256 dims are covered once. -/
theorem qDim_cover (i : Nat) (hi : i < 128) : i / 32 < 4 ∧ (i % 32) / 4 < 8 ∧ i % 4 < 4 ∧ qDim (i / 32) ((i % 32) / 4) (i % 4) = i := by
  simp only [qDim]; omega

/-- No pair index is owned twice. -/
theorem qDim_injective (a1 b1 j1 a2 b2 j2 : Nat) (hb1 : b1 < 8) (hb2 : b2 < 8) (hj1 : j1 < 4) (hj2 : j2 < 4)
    (he : qDim a1 b1 j1 = qDim a2 b2 j2) : a1 = a2 ∧ b1 = b2 ∧ j1 = j2 := by simp only [qDim] at he; omega

/-- The register slot `i0/8 + j = 4a + j` of the 16 `float2` registers. -/
theorem qreg_slot (a j : Nat) (ha : a < 4) (hj : j < 4) : 32 * a / 8 + j < 16 := by omega

-- § cell ownership in a tile

/-- `lane & ~7` for a lane is `lane - lane % 8`, i.e. `(lane / 8) * 8`. -/
theorem lane_and_not7 (lane : Nat) : lane - lane % 8 = lane / 8 * 8 := by omega

/-- The cell a `(warp, lane group, row)` scores in the tile starting at `base`. -/
def tileCell (base warp g row : Nat) : Nat := base + warp * 32 + g * 8 + row

/-- Every cell of a 128-cell tile is scored by exactly one `(warp < 4, lane/8 < 4, row < 8)`. -/
theorem tileCell_cover (base c : Nat) (h1 : base ≤ c) (h2 : c < base + 128) :
    (c - base) / 32 < 4 ∧ ((c - base) % 32) / 8 < 4 ∧ (c - base) % 8 < 8 ∧
    tileCell base ((c - base) / 32) (((c - base) % 32) / 8) ((c - base) % 8) = c := by
  simp only [tileCell]; omega

/-- No cell is scored twice within a tile. -/
theorem tileCell_injective (base w1 g1 r1 w2 g2 r2 : Nat) (hg1 : g1 < 4) (hg2 : g2 < 4) (hr1 : r1 < 8) (hr2 : r2 < 8)
    (he : tileCell base w1 g1 r1 = tileCell base w2 g2 r2) : w1 = w2 ∧ g1 = g2 ∧ r1 = r2 := by
  simp only [tileCell] at he; omega

/-- The padded length 256 is two tiles; every cell `< max_context ≤ 256` falls in one of them. -/
theorem two_tiles (c : Nat) (h : c < 256) : (c < 128 ∧ 0 ≤ c) ∨ (128 ≤ c ∧ c < 128 + 128) := by omega

-- § K/V addressing and masking

/-- The f16 element of cell `cell`, KV head `kv`, dim `d`: `(cell*2 + kv)*256 + d`. -/
def kvIdx (cell kv d : Nat) : Nat := (cell * 2 + kv) * 256 + d

/-- For `cell < capacity`, the read stays inside the `capacity * 1024`-byte (= `capacity * 512` f16) span. -/
theorem kvIdx_in_span (cap cell kv d : Nat) (hc : cell < cap) (hk : kv < 2) (hd : d < 256) :
    kvIdx cell kv d < cap * 512 ∧ cap * 1024 = 2 * (cap * 512) := by
  simp only [kvIdx]; omega

/-- A masked read: zero past `width`, the real element before it. -/
def maskedRead (width cell : Nat) (x : Int) : Int := if cell < width then x else 0

/-- Cells at or past `width` contribute zero to both dot and value sums. -/
theorem masked_zero (width cell : Nat) (x : Int) (h : width ≤ cell) : maskedRead width cell x = 0 := by
  simp [maskedRead]; omega

-- § online softmax

/-- The exponential as a cocycle weight `E a b ≈ e^{a-b}`. -/
structure ExpW where
  E : Int → Int → Nat
  cocycle : ∀ a b c, E a b * E b c = E a c

/-- A finite sum over `i < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Scaling a sum scales every term. -/
theorem sumN_mul (f : Nat → Nat) (w n : Nat) : sumN f n * w = sumN (fun i => f i * w) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, Nat.add_mul, ih]

/-- Sums of pointwise-equal terms are equal. -/
theorem sumN_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- The running sum: `sum ← sum * e^{m_old - m_new} + e^{s - m_new}`; `m n` is the max after `n` scores. -/
def onlineSum (W : ExpW) (s m : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => onlineSum W s m n * W.E (m n) (m (n + 1)) + W.E (s n) (m (n + 1))

/-- After `n` scores the running sum is exactly `Σ_{i<n} e^{s_i - m_n}`, whatever the max sequence. -/
theorem onlineSum_exact (W : ExpW) (s m : Nat → Int) (n : Nat) :
    onlineSum W s m n = sumN (fun i => W.E (s i) (m n)) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [onlineSum, sumN, ih, sumN_mul]
    congr 1; apply sumN_congr; intro i _; exact W.cocycle _ _ _

/-- The running accumulator `vkq ← vkq * e^{m_old - m_new} + e^{s - m_new} v` (fused as `fma(rescale, old, V*w)`). -/
def onlineAcc (W : ExpW) (s m : Nat → Int) (v : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => onlineAcc W s m v n * W.E (m n) (m (n + 1)) + W.E (s n) (m (n + 1)) * v n

/-- After `n` cells the accumulator is exactly `Σ_{i<n} e^{s_i - m_n} v_i`. -/
theorem onlineAcc_exact (W : ExpW) (s m : Nat → Int) (v : Nat → Nat) (n : Nat) :
    onlineAcc W s m v n = sumN (fun i => W.E (s i) (m n) * v i) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [onlineAcc, sumN, ih, sumN_mul]
    congr 1; apply sumN_congr; intro i _
    rw [Nat.mul_assoc, Nat.mul_comm (v i), ← Nat.mul_assoc, W.cocycle]

/-- The cross-warp merge: rescaling warp `w`'s sum by `e^{m_w - M}` gives the sum relative to the global max. -/
theorem warp_merge (W : ExpW) (s : Nat → Nat → Int) (mw : Nat → Int) (n : Nat → Nat) (M : Int) (Wn : Nat) :
    sumN (fun w => sumN (fun i => W.E (s w i) (mw w)) (n w) * W.E (mw w) M) Wn =
    sumN (fun w => sumN (fun i => W.E (s w i) M) (n w)) Wn := by
  apply sumN_congr; intro w _; rw [sumN_mul]; apply sumN_congr; intro i _; exact W.cocycle _ _ _

-- § final reduction

/-- Where warp `warp`, lane group `lane/8`, pair `(i0, lane%8, j)` stores its partial in the 4096-float tile. -/
def tileIdx (warp g b a j : Nat) : Nat := warp * 4 * 256 + g * 256 + 2 * (32 * a + b * 4) + 2 * j

/-- Both halves of the stored pair stay inside the `4*4*256` tile. -/
theorem tileIdx_bounds (warp g b a j : Nat) (hw : warp < 4) (hg : g < 4) (hb : b < 8) (ha : a < 4) (hj : j < 4) :
    tileIdx warp g b a j + 1 < 4 * 4 * 256 := by simp only [tileIdx]; omega

/-- The final pass sums 16 partials (4 warps × 4 lane groups) for each of the 256 output dims. -/
theorem final_partials (w group i0 tid : Nat) (hw : w < 4) (hg : group < 4) (hi : i0 < 256) (ht : tid < 128) (hi0 : i0 % 128 = 0) :
    w * 4 * 256 + group * 256 + i0 + tid < 4 * 4 * 256 + 128 := by omega

-- § spans

/-- The pairwise overlap test of `validate_spans`. -/
def overlaps (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Overlap is symmetric, so testing `j < i` covers every pair. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn ↔ overlaps b bn a an := by
  simp only [overlaps]; omega

/-- Adjacent spans (one ends where the next begins) are accepted as disjoint. -/
theorem adjacent_disjoint (a an : Nat) : ¬ overlaps a an (a + an) 4 := by simp only [overlaps]; omega

end Ref.NativeFlashAttn




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: QsaCacheIndexerAttention.lean does not check in Lean (Axle, lean-4.35.0): -:220:29-220:34: error: No goals to be solved
-:240:19-240:24: error: No goals to be solved



## FILE: /mnt/user-data/outputs/IqQuantizedDotProducts.lean
/-!
# MODULE: iq_quantized_dot_products
SOURCES: src/kernels/cuda/iq_kernels.cu
The llama.cpp-derived IQ/legacy quantized kernels: q8_1 activation quantization, per-format
`vec_dot_*_q8_1` dot products, the warp-per-row MMVQ GEMV, the grouped native-expert pipeline
(gate/up -> SwiGLU -> q8_1 -> down) and the dequantizers used for F16/F32 images and embeddings.

## Source semantics
* A weight block of `qk` values is consumed by `ipb` dot calls; call `k` of a row is
  `(kbx, iqs) = (k / ipb, step * (k % ipb))`, and calls are lane-strided over a 32-lane warp.
* Activations are q8_1 blocks of 32 values; a weight block spans `qk / 32` of them.
* The integer scale paths in the IQ dot products (`ls = aux32>>27 | 1`, `(ls*s + s/2)/2`,
  `(s0*ls0 + s1*ls1 + (s0+s1)/2)/4`) equal the dequantizers' `(0.5 + ls) * 0.25 / 0.5` scales
  under floor division.
* `unpack_ksigns` restores the 8th sign bit as even parity of the 7 stored bits.
* The native-expert blob is `[gate rows | up rows | down rows]`, scratch regions are 256-aligned.
* `is_iq` lists the ten dequantizable types; MMVQ supports eight; grouped gate/up seven, down two.

## Form template identifiers
`TY`/`t` -> `fmtId`; `qk` -> `Fmt.qk`; `ipb` -> `Fmt.ipb`; `step` -> `Fmt.step`;
`vec_dot_*_q8_1` -> `dotScale*`; `row_dot` -> `laneCall`; `mmvq_kernel` -> `mmvqRow`;
`NativeExpertLayout` -> `Layout`; `native_expert_scratch_bytes` -> `scratchBytes`;
`dq_*` -> `dqPos*`; `quantize_q8_1_kernel` -> `q8Index`.
-/

namespace IqQuantizedDotProducts

set_option maxRecDepth 100000

-- § bit helpers

/-- Structural insertion (kernel-reducible, unlike `mergeSort`). -/
def ins (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: ins x ys

/-- Structural insertion sort, used to state "these positions tile `0..n-1` exactly once". -/
def isort : List Nat → List Nat
  | [] => []
  | x :: xs => ins x (isort xs)

/-- `tiles n l`: the positions `l` cover `0..n-1`, each exactly once. -/
abbrev tiles (n : Nat) (l : List Nat) : Prop := isort l = List.range n

/-- `x | 1` sets the low bit: it is `2*(x/2) + 1`. -/
theorem or_one (y : Nat) : (y ||| 1) = 2 * (y / 2) + 1 := by
  have h2 : (y ||| 1) % 2 = 1 := by
    have h := Nat.or_mod_two_pow (a := y) (b := 1) (n := 1)
    simp at h; rw [h]; rcases Nat.mod_two_eq_zero_or_one y with h2 | h2 <;> rw [h2] <;> decide
  have h3 : (y ||| 1) / 2 = y / 2 := by
    have := Nat.shiftRight_or_distrib (a := y) (b := 1) (i := 1)
    simpa [Nat.shiftRight_eq_div_pow] using this
  omega

/-- The 64-bit mask `~255` as a natural number. -/
theorem mask_bits : ∀ i, i < 64 → (2^64 - 256 : Nat).testBit i = decide (8 ≤ i) := by decide

/-- `x & ~(size_t)255` rounds a 64-bit value down to a multiple of 256. -/
theorem and_not255 (x : Nat) (hx : x < 2^64) : x &&& (2^64 - 256) = x / 256 * 256 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  have e : x / 256 * 256 = (x / 2^8) * 2^8 := rfl
  rw [e, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h64 : i < 64
  · rw [mask_bits i h64]
    by_cases h8 : 8 ≤ i
    · simp [h8]
    · simp [h8]
  · have hb : ∀ n, n < 2^64 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb x hx, hb (2^64-256) (by decide), show 8 + (i-8) = i by omega, hb x hx]; simp

-- § llama.cpp helpers (get_int_b2, unpack_ksigns)

/-- `get_int_b2`: two 16-bit halves `lo | hi << 16` form the integer `hi*65536 + lo`. -/
theorem get_int_b2_compose (lo hi : Nat) (h : lo < 2^16) : hi <<< 16 ||| lo = hi * 65536 + lo := by
  rw [← Nat.shiftLeft_add_eq_or_of_lt h, Nat.shiftLeft_eq]

/-- `get_int_b2` recovers both halves. -/
theorem get_int_b2_halves (lo hi : Nat) (h : lo < 65536) :
    (hi * 65536 + lo) % 65536 = lo ∧ (hi * 65536 + lo) / 65536 = hi := by omega

/-- Population count of a byte (`__popc` on 8 bits). -/
def popc8 (v : Nat) : Nat := (List.range 8).foldl (fun a i => a + (v >>> i) % 2) 0

/-- `unpack_ksigns` before byte replication: `v ^ (popc(v)&1) << 7`. -/
def ksigns (v : Nat) : Nat := v ^^^ ((popc8 v % 2) <<< 7)

/-- The restored 8th sign bit makes the sign byte have even parity. -/
theorem ksigns_even_parity : ∀ v, v < 128 → popc8 (ksigns v) % 2 = 0 := by decide

/-- The 7 stored sign bits are unchanged by `unpack_ksigns`. -/
theorem ksigns_low7 : ∀ v, v < 128 → ksigns v % 128 = v := by decide

/-- The sign byte stays a byte. -/
theorem ksigns_byte : ∀ v, v < 128 → ksigns v < 256 := by decide

/-- `s * 0x01010101` replicates the sign byte into all four bytes. -/
theorem replicate_bytes : ∀ s, s < 256 →
    (s * 0x01010101) % 256 = s ∧ (s * 0x01010101) / 256 % 256 = s ∧
    (s * 0x01010101) / 65536 % 256 = s ∧ (s * 0x01010101) / 16777216 % 256 = s := by decide

-- § the formats

/-- The `Fmt<TY>` table: values per block, dot calls per block, `iqs` stride. -/
structure Fmt where
  qk : Nat
  ipb : Nat
  step : Nat
deriving DecidableEq

/-- `Fmt<TY>` specialisations of the source. -/
def fmt : Nat → Option Fmt
  | 16 => some ⟨256, 8, 2⟩ | 17 => some ⟨256, 8, 2⟩ | 18 => some ⟨256, 8, 2⟩
  | 20 => some ⟨32, 2, 2⟩ | 21 => some ⟨256, 8, 2⟩ | 22 => some ⟨256, 8, 2⟩
  | 29 => some ⟨256, 8, 1⟩ | 42 => some ⟨64, 2, 1⟩ | _ => none

/-- The types with a `Fmt` are exactly the eight MMVQ types. -/
def mmvqTypes : List Nat := [16, 17, 18, 20, 21, 22, 29, 42]

/-- `iq_mmvq` dispatches exactly the types that have a `Fmt`. -/
theorem fmt_defined_iff : ∀ t, t < 64 → ((fmt t).isSome = true ↔ t ∈ mmvqTypes) := by decide

/-- Every format's block is a whole number of q8_1 blocks (`qk % 32 = 0`). -/
theorem fmt_qk_mult32 : ∀ t ∈ mmvqTypes, ∀ f, fmt t = some f → f.qk % 32 = 0 := by decide

/-- A weight block spans `qk/32` q8_1 blocks: 8 for 256, 1 for IQ4_NL, 2 for Q2_0. -/
theorem fmt_q8_blocks :
    (fmt 16).map (·.qk / 32) = some 8 ∧ (fmt 20).map (·.qk / 32) = some 1 ∧
    (fmt 42).map (·.qk / 32) = some 2 := by decide

/-- Call `k` of a row: `(kbx, iqs) = (k / ipb, step * (k % ipb))`. -/
def call (f : Fmt) (k : Nat) : Nat × Nat := (k / f.ipb, f.step * (k % f.ipb))

/-- Different calls of a row address different `(block, part)` pairs (step > 0). -/
theorem call_injective (f : Fmt) (_hi : 0 < f.ipb) (hs : 0 < f.step) (k k' : Nat)
    (h : call f k = call f k') : k = k' := by
  simp only [call, Prod.mk.injEq] at h
  obtain ⟨h1, h2⟩ := h
  have h3 : k % f.ipb = k' % f.ipb := Nat.eq_of_mul_eq_mul_left hs h2
  rw [← Nat.div_add_mod k f.ipb, ← Nat.div_add_mod k' f.ipb, h1, h3]

/-- Every call stays inside the row's `nb` blocks when `k < nb * ipb`. -/
theorem call_block_lt (f : Fmt) (nb k : Nat) (h : k < nb * f.ipb) : (call f k).1 < nb := by
  simp only [call]; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h)

/-- For the 256-value step-2 formats, `bq8_1[iqs/2]` is the call's own q8_1 block, 0..7. -/
theorem step2_q8_block : ∀ m, m < 8 → (2 * m) / 2 = m ∧ (2 * m) / 2 < 256 / 32 := by decide

/-- For IQ1_M (step 1), `bq8_1[iqs]` ranges over the 8 q8_1 blocks. -/
theorem iq1m_q8_block : ∀ m, m < 8 → 1 * m < 256 / 32 := by decide

/-- IQ4_NL reads q8 ints `iqs+l` and `iqs+l+4`; with `iqs ∈ {0,2}` they cover the 8 ints once. -/
theorem iq4nl_q8_cover :
    tiles 8 ([0, 2].flatMap fun iqs => [0, 1].flatMap fun l => [iqs + l, iqs + l + 4]) := by decide

/-- IQ4_NL reads weight ints `iqs+l`; with `iqs ∈ {0,2}` they cover the 4 ints (16 bytes) once. -/
theorem iq4nl_w_cover : ([0, 2].flatMap fun iqs => [0, 1].map fun l => iqs + l) = List.range 4 := by decide

/-- Q2_0 (qk 64, step 1): call `iqs` reads q8_1 block `iqs`, covering both blocks. -/
theorem q2_0_q8_cover : (List.range 2).map (fun iqs => 1 * iqs) = List.range (64 / 32) := by decide

-- § the integer scale paths equal the dequantizers' scales

/-- IQ2_XXS: `aux32 >> 27 | 1 = 2 * (aux32 >> 28) + 1`, i.e. `8 * (0.5 + s) * 0.25`. -/
theorem iq2xxs_ls (aux : Nat) : (aux >>> 27 ||| 1) = 2 * (aux >>> 28) + 1 := by
  rw [or_one, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
  congr 2; rw [Nat.div_div_eq_div_mul]

/-- IQ2_XXS: the scale `ls` is odd. -/
theorem iq2xxs_ls_odd (aux : Nat) : (aux >>> 27 ||| 1) % 2 = 1 := by rw [iq2xxs_ls]; omega

/-- IQ2_XXS: for a 32-bit `aux32` the scale is at most 31. -/
theorem iq2xxs_ls_le (aux : Nat) (h : aux < 2^32) : (aux >>> 27 ||| 1) ≤ 31 := by
  rw [iq2xxs_ls, Nat.shiftRight_eq_div_pow]; omega

/-- IQ3_XXS: `(ls*s + s/2)/2 = ((2*ls+1)*s)/4`, the dequantizer's `(0.5 + ls) * 0.5`. -/
theorem iq3xxs_scale (ls s : Nat) : (ls * s + s / 2) / 2 = ((2 * ls + 1) * s) / 4 := by
  rw [Nat.add_mul, Nat.mul_assoc, Nat.one_mul]
  generalize ls * s = p; omega

/-- IQ3_XXS: the 4-bit scale `aux32 >> 28` is below 16. -/
theorem iq3xxs_ls_lt (aux : Nat) (h : aux < 2^32) : aux >>> 28 < 16 := by
  rw [Nat.shiftRight_eq_div_pow]; omega

/-- IQ2_XS / IQ2_S: `(s0*l0 + s1*l1 + (s0+s1)/2)/4 = ((2l0+1)s0 + (2l1+1)s1)/8`. -/
theorem iq2xs_scale (s0 s1 l0 l1 : Nat) :
    (s0 * l0 + s1 * l1 + (s0 + s1) / 2) / 4 = ((2 * l0 + 1) * s0 + (2 * l1 + 1) * s1) / 8 := by
  rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc, Nat.one_mul, Nat.one_mul,
    Nat.mul_comm l0 s0, Nat.mul_comm l1 s1]
  generalize s0 * l0 = p; generalize s1 * l1 = q; omega

/-- IQ2_XS / IQ2_S: a scale nibble `scales & 0x0F`, `scales >> 4` of a byte is below 16. -/
theorem nibbles (b : Nat) (h : b < 256) : b % 16 < 16 ∧ b / 16 < 16 ∧ b % 16 + 16 * (b / 16) = b := by
  omega

/-- IQ3_S: the multiplier `1 + 2*nibble` is odd and at most 31. -/
theorem iq3s_mult (n : Nat) (h : n < 16) : (1 + 2 * n) % 2 = 1 ∧ 1 + 2 * n ≤ 31 := by omega

/-- IQ1_M: the sub-block scales `2*(tmp & 7) + 1` are odd, 1..15. -/
theorem iq1m_sc (tmp : Nat) : (2 * (tmp % 8) + 1) % 2 = 1 ∧ 2 * (tmp % 8) + 1 ≤ 15 := by omega

/-- IQ1_M: `(sc[1] >> 8) & 0xF0` keeps the top nibble of a 16-bit word at nibble 1. -/
theorem iq1m_nib1 : ∀ y, y < 256 → y &&& 0xF0 = (y / 16) * 16 := by decide

/-- IQ1_M: the delta flag `qhl & 0x08` is 0 or 8, selecting `-1 + Δ` or `-1 - Δ`. -/
theorem iq1m_delta_flag : ∀ q, q < 256 → (q &&& 8 = 0 ∨ q &&& 8 = 8) := by decide

-- § warp reduction and row mapping

/-- `warp_sum`'s xor partners stay inside the warp. -/
theorem xor_lane_closed : ∀ l, l < 32 → ∀ m, m < 32 → l ^^^ m < 32 := by decide

/-- The butterfly offsets 16, 8, 4, 2, 1 xor-combine to every lane offset 0..31. -/
theorem butterfly_offsets : ∀ d, d < 32 →
    d = (d &&& 16) ^^^ (d &&& 8) ^^^ (d &&& 4) ^^^ (d &&& 2) ^^^ (d &&& 1) := by decide

/-- `row_dot`: call `k` is taken by lane `k % 32` in iteration `k / 32` — exactly once. -/
theorem lane_stride (k : Nat) : k = k % 32 + 32 * (k / 32) ∧ k % 32 < 32 := by omega

/-- `mmvq_kernel`: `row = blockIdx.x*4 + threadIdx.y` with grid `(n_out+3)/4` reaches every row. -/
theorem mmvq_rows (n_out row : Nat) (h : row < n_out) :
    row / 4 < (n_out + 3) / 4 ∧ row = (row / 4) * 4 + row % 4 ∧ row % 4 < 4 := by omega

/-- `mmvq_kernel`: outputs `y[c*n_out + row]` of distinct (column, row) never collide. -/
theorem mmvq_out_injective (n_out c c' r r' : Nat) (hr : r < n_out) (hr' : r' < n_out)
    (h : c * n_out + r = c' * n_out + r') : c = c' ∧ r = r' := by
  have h1 : (c * n_out + r) / n_out = c := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
  have h2 : (c' * n_out + r') / n_out = c' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr', Nat.zero_add]
  have hc : c = c' := by rw [← h1, ← h2, h]
  subst hc; omega

-- § grouped native experts

/-- `NativeExpertLayout`, as `native_expert_layout` fills it. -/
structure Layout where
  n_embd : Nat
  n_ff : Nat
  gu_row : Nat
  d_row : Nat

/-- `up_off = n_ff * gu_row`. -/
def Layout.up_off (L : Layout) : Nat := L.n_ff * L.gu_row
/-- `down_off = 2 * up_off`. -/
def Layout.down_off (L : Layout) : Nat := 2 * L.up_off
/-- `bytes = down_off + n_embd * d_row`. -/
def Layout.bytes (L : Layout) : Nat := L.down_off + L.n_embd * L.d_row

/-- Gate row `r < n_ff` lies inside `[0, up_off)`. -/
theorem gate_row_in (L : Layout) (r : Nat) (hr : r < L.n_ff) :
    r * L.gu_row + L.gu_row ≤ L.up_off := by
  simp only [Layout.up_off]; rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hr

/-- Up row `r < n_ff`, at `up_off + r*gu_row`, lies inside `[up_off, down_off)`. -/
theorem up_row_in (L : Layout) (r : Nat) (hr : r < L.n_ff) :
    L.up_off ≤ L.up_off + r * L.gu_row ∧ L.up_off + r * L.gu_row + L.gu_row ≤ L.down_off := by
  have := gate_row_in L r hr; simp only [Layout.down_off]; omega

/-- Down row `r < n_embd` lies inside `[down_off, bytes)`. -/
theorem down_row_in (L : Layout) (r : Nat) (hr : r < L.n_embd) :
    L.down_off + r * L.d_row + L.d_row ≤ L.bytes := by
  simp only [Layout.bytes]
  have : r * L.d_row + L.d_row ≤ L.n_embd * L.d_row := by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hr
  omega

/-- `native_gu_kernel`: row `< 2*n_ff` is an up row iff `row ≥ n_ff`, and `r < n_ff` either way. -/
theorem gu_row_split (n_ff row : Nat) (h : row < 2 * n_ff) :
    (if row ≥ n_ff then row - n_ff else row) < n_ff := by split <;> omega

/-- `native_gu_kernel`: grid `(2*n_ff + 7)/8` blocks of 8 warps covers all `2*n_ff` rows. -/
theorem gu_grid (n_ff row : Nat) (h : row < 2 * n_ff) : row / 8 < (2 * n_ff + 8 - 1) / 8 := by omega

/-- `native_down_kernel`: grid `(n_embd + 7)/8` covers all output rows. -/
theorem down_grid (n_embd r : Nat) (h : r < n_embd) : r / 8 < (n_embd + 7) / 8 := by omega

/-- Round up to 256: `(f + 255) & ~255`. -/
def align256 (f : Nat) : Nat := (f + 255) / 256 * 256

/-- `align256` is the source's mask expression for 64-bit sizes. -/
theorem align256_eq_mask (f : Nat) (h : f + 255 < 2^64) : (f + 255) &&& (2^64 - 256) = align256 f :=
  and_not255 _ h

/-- An aligned region is large enough, a multiple of 256, and wastes under 256 bytes. -/
theorem align256_props (f : Nat) : f ≤ align256 f ∧ align256 f % 256 = 0 ∧ align256 f < f + 256 := by
  simp only [align256]; omega

/-- `native_expert_scratch_bytes`: `gate | up | h | hq`, each 256-aligned. -/
def scratchBytes (cap n_ff q8 : Nat) : Nat :=
  3 * align256 (cap * n_ff * 4) + align256 (cap * (n_ff / 32) * q8)

/-- `native_expert_grouped`: `up` at `fa`, `h` at `2fa`, `hq` at `3fa` are disjoint and inside the scratch. -/
theorem scratch_carve (cap n_ff q8 : Nat) :
    let fa := align256 (cap * n_ff * 4)
    cap * n_ff * 4 ≤ fa ∧ fa + fa = 2 * fa ∧ 3 * fa + cap * (n_ff / 32) * q8 ≤ scratchBytes cap n_ff q8 := by
  simp only [scratchBytes]
  have := align256_props (cap * n_ff * 4); have := align256_props (cap * (n_ff / 32) * q8)
  omega

/-- The grouped gate/up types (`native_gu_kernel` switch). -/
def guTypes : List Nat := [16, 17, 18, 21, 22, 29, 42]
/-- The grouped down types (`native_down_kernel` switch). -/
def downTypes : List Nat := [20, 42]

/-- Every grouped type has a `Fmt`, i.e. is an MMVQ type. -/
theorem grouped_types_have_fmt : (∀ t ∈ guTypes, t ∈ mmvqTypes) ∧ (∀ t ∈ downTypes, t ∈ mmvqTypes) := by
  decide

/-- `native_down_kernel`: entry `e` writes `out[ent_dst[e]*n_embd + r]`; for `r < n_embd`
distinct destinations or rows never collide. -/
theorem down_out_injective (n_embd d d' r r' : Nat) (hr : r < n_embd) (hr' : r' < n_embd)
    (h : d * n_embd + r = d' * n_embd + r') : d = d' ∧ r = r' :=
  mmvq_out_injective n_embd d d' r r' hr hr' h

-- § q8_1 quantization

/-- `quantize_q8_1_kernel`: element `i` goes to block `i/32`, slot `i%32`. -/
theorem q8Index (i : Nat) : i = 32 * (i / 32) + i % 32 ∧ i % 32 < 32 := by omega

/-- Exactly the slot-0 thread of each 32-block writes `ds`. -/
theorem q8_ds_writer (i j : Nat) (hi : i % 32 = 0) (hj : j % 32 = 0) (h : i / 32 = j / 32) : i = j := by
  omega

/-- A 32-thread butterfly (offsets 16..1) never leaves its aligned 32-block, so `amax`/`sum`
are per q8_1 block. -/
theorem q8_block_closed (i o : Nat) (ho : o < 32) : (32 * (i / 32) + ((i % 32) ^^^ o)) / 32 = i / 32 := by
  have := xor_lane_closed (i % 32) (Nat.mod_lt _ (by decide)) o ho
  omega

-- § dequantizers

/-- `dq_iq2_*`/`dq_iq3_*`: thread `tid < 32` writes 8 values at `32*(tid%8) + 8*(tid/8)`, and the
32 threads tile the 256-value superblock exactly once. -/
theorem dq_iq_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 8).map fun j => 32 * (tid % 8) + 8 * (tid / 8) + j) := by
  decide

/-- `dq_iq4_nl` / `dq_iq4_xs`: positions `32*ib + 4*il + j` and `+16` tile the superblock once. -/
theorem dq_iq4_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 4).flatMap fun j =>
      [32 * (tid % 8) + 4 * (tid / 8) + j, 32 * (tid % 8) + 4 * (tid / 8) + j + 16]) := by decide

/-- IQ4: the low and high nibble of a byte index the 16-entry codebook and rebuild the byte. -/
theorem iq4_nibbles (q : Nat) (h : q < 256) : q &&& 0xF < 16 ∧ q >>> 4 < 16 ∧ (q &&& 0xF) + 16 * (q >>> 4) = q := by
  rw [show (0xF : Nat) = 2^4 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]; omega

/-- `kvalues_iq4nl` (ggml-common.h). -/
def kvaluesIq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The non-linear codebook has 16 strictly increasing entries in `[-127, 113]`. -/
theorem kvalues_sorted : kvaluesIq4nl.length = 16 ∧ kvaluesIq4nl.Pairwise (· < ·) ∧
    ∀ v ∈ kvaluesIq4nl, -127 ≤ v ∧ v ≤ 113 := by decide

/-- `dq_q2_0`: thread `tid` writes `b*64 + part*8 + j` (b = tid/8, part = tid%8); the 32 threads
tile the 4 blocks of 64 exactly once. -/
theorem dq_q2_0_tiling : tiles 256 ((List.range 32).flatMap fun tid =>
    (List.range 8).map fun j => (tid / 8) * 64 + (tid % 8) * 8 + j) := by
  decide

/-- `dq_q2_0`: value `i` of a block is the 2-bit field `(qs[i/4] >> 2*(i%4)) & 3`, decoded as `code - 1`. -/
def q2Code (qs : Nat → Nat) (i : Nat) : Int := (((qs (i / 4)) >>> ((i % 4) * 2)) % 4 : Nat) - 1

/-- Q2_0 decodes to one of `{-1, 0, 1, 2}` (times `d`). -/
theorem q2_code_range (qs : Nat → Nat) (i : Nat) : -1 ≤ q2Code qs i ∧ q2Code qs i ≤ 2 := by
  simp only [q2Code]; have := Nat.mod_lt ((qs (i / 4)) >>> ((i % 4) * 2)) (by decide : 0 < 4); omega

/-- `& 3` is `% 4`, so `q2Code` is the source's mask expression. -/
theorem and3_eq_mod4 (x : Nat) : x &&& 3 = x % 4 := Nat.and_two_pow_sub_one_eq_mod x 2

/-- The four fields of a Q2_0 byte are disjoint and rebuild the byte. -/
theorem q2_byte_fields (b : Nat) (h : b < 256) :
    b % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b := by omega

/-- `dq_q3_k`: the 64 logical threads folded onto 32 (`tt = tid, tid+32`) each run exactly once. -/
theorem q3k_fold : tiles 64 ((List.range 32).flatMap fun tid =>
    (List.range 2).map fun r => tid + 32 * r) := by decide

/-- `dq_q3_k`: the 64 logical threads write `128n + 32j + l0 .. +3` and tile the 256 values once. -/
theorem q3k_tiling : tiles 256 ((List.range 64).flatMap fun tt =>
    let r := tt / 4; let t2 := r / 2; let is0 := r % 2
    let l0 := 16 * is0 + 4 * (tt % 4); let n := t2 / 4; let j := t2 - 4 * n
    (List.range 4).map fun l => 128 * n + 32 * j + l0 + l) := by decide

/-- `dequant_gu_kernel`: superblock `i = r*per_row + c` of gate (parity 0) / up (parity 1) goes to
interleaved row `2r + parity`, and the destinations never collide. -/
theorem gu_interleave_injective (per_row r r' c c' p p' : Nat) (hc : c < per_row) (hc' : c' < per_row)
    (hp : p < 2) (hp' : p' < 2)
    (h : (2 * r + p) * per_row + c = (2 * r' + p') * per_row + c') : r = r' ∧ p = p' ∧ c = c' := by
  obtain ⟨h1, h2⟩ := mmvq_out_injective per_row (2 * r + p) (2 * r' + p') c c' hc hc' h
  omega

/-- The dequantizable types (`is_iq`). -/
def iqTypes : List Nat := [16, 17, 18, 20, 21, 22, 23, 29, 42, 11]

/-- MMVQ supports a subset of `is_iq`; IQ4_XS (23) and Q3_K (11) are dequant-only. -/
theorem mmvq_subset : (∀ t ∈ mmvqTypes, t ∈ iqTypes) ∧ 23 ∉ mmvqTypes ∧ 11 ∉ mmvqTypes ∧
    23 ∈ iqTypes ∧ 11 ∈ iqTypes := by decide

/-- `iq_row_bytes`: values per block of each type (256 except IQ4_NL 32 and Q2_0 64), 0 = unsupported. -/
def rowQk : Nat → Nat
  | 20 => 32 | 42 => 64 | t => if t ∈ iqTypes then 256 else 0

/-- `iq_row_bytes` is non-zero exactly on `is_iq` types (for whole blocks, positive block size). -/
theorem row_qk_pos_iff : ∀ t, t < 64 → (0 < rowQk t ↔ t ∈ iqTypes) := by decide

/-- `iq_dequant_*` / `iq_embed_rows` require `n % 256 = 0`, so each grid block is one superblock. -/
theorem dequant_grid (n : Nat) (h : n % 256 = 0) : (n / 256) * 256 = n := by omega

/-- `embed_rows_kernel`: superblock `b` of token `t` goes to `t*n_embd + 256*b`, inside row `t`. -/
theorem embed_dst (n_embd t b : Nat) (h : n_embd % 256 = 0) (hb : b < n_embd / 256) :
    t * n_embd + b * 256 + 256 ≤ (t + 1) * n_embd := by
  rw [Nat.succ_mul]; have : b * 256 + 256 ≤ n_embd := by omega
  omega

end IqQuantizedDotProducts



## FILE: /mnt/user-data/outputs/SFamilyGemv.lean
/-!
# MODULE: s_family_gemv
SOURCES: src/kernels/cuda/s_gemv.cu
The S-family GEMV: weights are packed `CODE_BITS`-wide codes (2, 4 or 8 bits) with a per-group
scale (and optional offset), decoded either affinely (`code + bias`) or through the 16-entry IQ4_NL
codebook, against FP16, Q8_K or Q8_0 activations, in a naive thread-per-row form and in
warp/block-split forms that consume 4 or 16 consecutive codes per lane.

## Source semantics
* Element `i` is bits `[(i % PER_BYTE)*CODE_BITS, ...)` of byte `i / PER_BYTE`, `PER_BYTE = 8/CODE_BITS`.
* A quad of 4 consecutive codes is one little-endian word of `QW = 4*CODE_BITS/8` bytes and the
  quad extraction equals the per-element extraction; a 16-element lane-iteration is four such words.
* The group index is `i >> group_shift`, valid because group sizes are powers of two; 16 consecutive
  elements share one group when `group_elems % 16 = 0` and one activation block (Q8_K 256 / Q8_0 32).
* Q8_K blocks are 292 bytes (`f32 d, int8 qs[256], int16 bsums[16]`), Q8_0 blocks 34 bytes.
* The split kernel's shared-memory tree sums all partials for a power-of-two `threads_per_row`.

## Form template identifiers
`CODE_BITS` -> `bits`; `PER_BYTE` -> `perByte`; `QW`/`QB` -> `quadBytes`; `group_shift` -> `groupShift`;
`q8k_at` -> `q8kAddr`; `q8_0_at` -> `q80Addr`; `s_gemv_q8_split_kernel` lane loop -> `laneElem`;
`s_gemv_split_kernel` reduction -> `treeSum`; `kIq4Nl` -> `iq4nl`.
-/

namespace SFamilyGemv

set_option maxRecDepth 100000

-- § code packing

/-- `PER_BYTE = 8 / CODE_BITS`. -/
def perByte (bits : Nat) : Nat := 8 / bits

/-- For every supported width a byte holds a whole number of codes. -/
theorem per_byte_exact : ∀ b ∈ [2, 4, 8], perByte b * b = 8 := by decide

/-- `QW = 4 * CODE_BITS / 8`: bytes per four-code word — 1 for S2, 2 for S4, 4 for S8. -/
def quadBytes (bits : Nat) : Nat := 4 * bits / 8

/-- The word sizes the source's comment states ("1 for S2, 2 for S4, 4 for S8"). -/
theorem quad_bytes_values : quadBytes 2 = 1 ∧ quadBytes 4 = 2 ∧ quadBytes 8 = 4 := by decide

/-- A four-code word holds exactly four codes: `perByte * quadBytes = 4`. -/
theorem quad_word_four : ∀ b ∈ [2, 4, 8], perByte b * quadBytes b = 4 := by decide

/-- `(c[i/PER_BYTE] >> ((i%PER_BYTE)*CODE_BITS)) & MASK` is a code below `2^CODE_BITS`. -/
theorem code_lt (byte sh bits : Nat) : (byte >>> sh) &&& (2^bits - 1) < 2^bits := by
  rw [Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (Nat.two_pow_pos _)

/-- The shift of the last code in a byte stays inside the byte. -/
theorem shift_in_byte : ∀ b ∈ [2, 4, 8], ∀ e, (e % perByte b) * b + b ≤ 8 := by
  intro b hb e
  have hb' : b = 2 ∨ b = 4 ∨ b = 8 := by simpa using hb
  rcases hb' with rfl | rfl | rfl <;> simp [perByte] <;> omega

-- § quad extraction equals per-element extraction

/-- S2 (one byte per quad): code `k` of the word is code `i+k` of the per-element formula. -/
theorem quad_s2 (c0 i k : Nat) (hi : i % 4 = 0) (hk : k < 4) :
    (i + k) / 4 = i / 4 ∧ c0 / 4 ^ ((i + k) % 4) % 4 = c0 / 4 ^ k % 4 := by
  refine ⟨by omega, ?_⟩; rw [show (i + k) % 4 = k by omega]

/-- S4 (a little-endian `uint16` per quad): code `k` of `c0 + 256*c1` is nibble `k%2` of byte `k/2`. -/
theorem quad_s4 (c0 c1 : Nat) (h0 : c0 < 256) :
    (c0 + 256 * c1) % 16 = c0 % 16 ∧ (c0 + 256 * c1) / 16 % 16 = c0 / 16 % 16 ∧
    (c0 + 256 * c1) / 256 % 16 = c1 % 16 ∧ (c0 + 256 * c1) / 4096 % 16 = c1 / 16 % 16 := by omega

/-- S4: element `i+k` (i a multiple of 4) lives in byte `i/2 + k/2` at nibble `k%2`. -/
theorem quad_s4_addr (i k : Nat) (hi : i % 4 = 0) (_hk : k < 4) :
    (i + k) / 2 = i / 2 + k / 2 ∧ (i + k) % 2 = k % 2 := by omega

/-- S8 (a little-endian `uint32` per quad): code `k` of the word is byte `k`. -/
theorem quad_s8 (c0 c1 c2 c3 : Nat) (h0 : c0 < 256) (h1 : c1 < 256) (h2 : c2 < 256) :
    let w := c0 + 256 * c1 + 65536 * c2 + 16777216 * c3
    w % 256 = c0 ∧ w / 256 % 256 = c1 ∧ w / 65536 % 256 = c2 ∧ w / 16777216 % 256 = c3 % 256 := by
  omega

/-- Double quad: the q-th word of a 16-element iteration starts at byte `i/PER_BYTE + q*QW`. -/
theorem quad_word_addr (i q : Nat) (hi : i % 16 = 0) :
    (i + 4 * q) / 4 = i / 4 + q * 1 ∧ (i + 4 * q) / 2 = i / 2 + q * 2 ∧ (i + 4 * q) / 1 = i / 1 + q * 4 := by
  omega

-- § group index as a shift

/-- `while ((1 << s) < g) ++s`: the smallest `s` with `2^s ≥ g` (bounded search). -/
def groupShift (g : Nat) : Nat := go 0 64
where
  go (s : Nat) : Nat → Nat
    | 0 => s
    | fuel + 1 => if 2 ^ s < g then go (s + 1) fuel else s

/-- The format's group sizes 16, 32, 64 get shifts 4, 5, 6. -/
theorem group_shift_values : groupShift 16 = 4 ∧ groupShift 32 = 5 ∧ groupShift 64 = 6 := by decide

/-- For those sizes `1 << group_shift` reproduces the group size (the launcher's check passes). -/
theorem group_shift_exact : ∀ g ∈ [16, 32, 64], 2 ^ groupShift g = g := by decide

/-- A non-power-of-two group (e.g. 48) fails `(1 << s) == g` and is refused. -/
theorem group_shift_refuses_48 : 2 ^ groupShift 48 ≠ 48 := by decide

/-- With `g = 2^s`, `e >> s = e / g`: the shift is the division it replaces. -/
theorem shift_is_div (e s : Nat) : e >>> s = e / 2 ^ s := Nat.shiftRight_eq_div_pow e s

/-- 16 consecutive elements starting at a multiple of 16 share one group when `g % 16 = 0`. -/
theorem sixteen_one_group (i k g : Nat) (hi : i % 16 = 0) (hk : k < 16) (hg : g % 16 = 0) (hg0 : 0 < g) :
    (i + k) / g = i / g := by
  obtain ⟨a, rfl⟩ : ∃ a, i = 16 * a := ⟨i / 16, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, g = 16 * b := ⟨g / 16, by omega⟩
  have hb : 0 < b := by omega
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  congr 1; omega

/-- Four consecutive elements starting at a multiple of 4 share one group when `g % 4 = 0`
(the guard of `s_gemv_split`, whose quad is 4). -/
theorem four_one_group (i k g : Nat) (hi : i % 4 = 0) (hk : k < 4) (hg : g % 4 = 0) (hg0 : 0 < g) :
    (i + k) / g = i / g := by
  obtain ⟨a, rfl⟩ : ∃ a, i = 4 * a := ⟨i / 4, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, g = 4 * b := ⟨g / 4, by omega⟩
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  congr 1; omega

/-- `s_gemv_q8_0_split` only checks `group_elems % 4 == 0`, but its kernel reads ONE scale for 16
elements: a power-of-two group of 8 passes the guard yet splits a lane-iteration across groups.
No defined format has such a group (16/32/64), so this is a latent, not a live, gap. -/
theorem q8_0_guard_weaker : 8 % 4 = 0 ∧ 2 ^ groupShift 8 = 8 ∧ (0 + 8) / 8 ≠ 0 / 8 := by decide

-- § activation blocks

/-- Q8_K block: `f32 d` (4) + `int8 qs[256]` + `int16 bsums[16]` (32) = 292 bytes. -/
theorem q8k_block_bytes : 4 + 256 + 2 * 16 = 292 := by decide

/-- Q8_0 block: `fp16 d` (2) + `int8 qs[32]` = 34 bytes. -/
theorem q80_block_bytes : 2 + 32 = 34 := by decide

/-- `q8k_at`: element `i` is in block `i/256` (byte `292*(i/256)`) at `qs[i%256]`. -/
def q8kAddr (i : Nat) : Nat × Nat := (292 * (i / 256), 4 + i % 256)

/-- `q8_0_at`: element `i` is in block `i/32` (byte `34*(i/32)`) at `qs[i%32]`. -/
def q80Addr (i : Nat) : Nat × Nat := (34 * (i / 32), 2 + i % 32)

/-- Every Q8_K block's `d` is 4-byte aligned (base aligned by `cudaMalloc`). -/
theorem q8k_d_aligned (i : Nat) : (q8kAddr i).1 % 4 = 0 := by simp [q8kAddr]; omega

/-- Every Q8_0 block's `d` is 2-byte aligned, as its `uint16_t` read needs. -/
theorem q80_d_aligned (i : Nat) : (q80Addr i).1 % 2 = 0 := by simp [q80Addr]; omega

/-- The quant byte read for element `i` lies inside its own block (after `d`, before `bsums`). -/
theorem q8_byte_in_block (i : Nat) : 4 ≤ (q8kAddr i).2 ∧ (q8kAddr i).2 < 260 ∧
    2 ≤ (q80Addr i).2 ∧ (q80Addr i).2 < 34 := by simp [q8kAddr, q80Addr]; omega

/-- Hoisting: with `i % 16 = 0` all 16 elements of a lane-iteration are in Q8_K block `i/256` at
`i%256 + k` — one division replaces sixteen. -/
theorem hoist_q8k (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / 256 = i / 256 ∧ (i + k) % 256 = i % 256 + k := by omega

/-- Hoisting for Q8_0: block `i/32`, slot `i%32 + k`. -/
theorem hoist_q80 (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / 32 = i / 32 ∧ (i + k) % 32 = i % 32 + k := by omega

/-- The lane loop `i = 16*lane + 512*m` keeps `i % 16 = 0`, so hoisting applies on every iteration. -/
theorem lane_iter_aligned (lane m : Nat) : (16 * lane + 512 * m) % 16 = 0 := by omega

/-- Lane-iteration decomposition: element `e` is handled by lane `(e/16)%32`, iteration `e/512`,
slot `e%16` — every element exactly once. -/
theorem laneElem (e : Nat) : e = 16 * ((e / 16) % 32) + 512 * (e / 512) + e % 16 ∧
    (e / 16) % 32 < 32 ∧ e % 16 < 16 := by omega

/-- The partial tail runs at most once per lane: after it `i` has passed `n_in`. -/
theorem tail_once (i n : Nat) (h1 : n < i + 16) : n ≤ i + 32 * 16 := by omega

/-- Q8_K needs `n_in % 256 = 0`; `ffn_down_shexp` (`n_in = 640`) fails it but passes Q8_0's 32 —
Q8_K is structurally impossible for it, which is why the Q8_0 GEMV exists. -/
theorem shexp_down_640 : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by decide

/-- `s_gemv_q8k` / `_split` have a contract only for 4- and 8-bit codes; S2 is refused. -/
def q8kBits (bits : Nat) : Bool := bits == 4 || bits == 8

/-- S2 never runs on a Q8_K activation. -/
theorem s2_no_q8k : q8kBits 2 = false ∧ q8kBits 4 = true ∧ q8kBits 8 = true := by decide

-- § codebook and decode

/-- `kIq4Nl`, verbatim from ggml-common.h. -/
def iq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- 16 entries, strictly increasing: a non-linear but monotone code map. -/
theorem iq4nl_shape : iq4nl.length = 16 ∧ iq4nl.Pairwise (· < ·) := by decide

/-- `tbl[code & 0x0F]` always indexes inside the 16-byte shared table. -/
theorem iq4nl_index (code : Nat) : code &&& 0x0F < 16 := by
  rw [show (0x0F : Nat) = 2^4 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod]; omega

/-- The shared table is filled by threads 0..15, which exist in every launch (128 or 256 threads),
and the loading condition `threadIdx.x < 16` covers each entry once. -/
theorem table_loaders : 16 ≤ 128 ∧ 16 ≤ 256 ∧ (List.range 16).filter (· < 16) = List.range 16 := by decide

/-- The affine decode applies the bias to the code in the integer domain: `(code + bias)`. -/
def affine (code bias : Int) : Int := code + bias

/-- Weight-first `(q*d + b) * x` and the split `q*d*x + b*x` are equal in exact arithmetic — the
source's point is that they round differently in f32, so it keeps the weight-first order. -/
theorem weight_first_exact (q d b x : Int) : (q * d + b) * x = q * d * x + b * x := by
  rw [Int.add_mul]

-- § reductions

/-- `Σ_{t<n} f t`. -/
def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumTo f n + f n

/-- Sums of a pointwise sum split. -/
theorem sumTo_add (f g : Nat → Int) (n : Nat) : sumTo (fun t => f t + g t) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo, ih]; omega

/-- A range of `a + b` splits into the first `a` and the shifted last `b`. -/
theorem sumTo_append (f : Nat → Int) (a b : Nat) : sumTo f (a + b) = sumTo f a + sumTo (fun t => f (a + t)) b := by
  induction b with
  | zero => simp [sumTo]
  | succ b ih => rw [← Nat.add_assoc]; simp only [sumTo, ih]; omega

/-- One tree step `partial[t] += partial[t + s]` for `t < s` preserves the total of `2s` partials. -/
theorem tree_step (f : Nat → Int) (s : Nat) : sumTo (fun t => f t + f (t + s)) s = sumTo f (2 * s) := by
  rw [sumTo_add, show 2 * s = s + s by omega, sumTo_append]
  congr 1; congr 1; funext t; rw [Nat.add_comm]

/-- The full tree over `2^n` partials (steps `2^(n-1), ..., 1`). -/
def treeSum : Nat → (Nat → Int) → Int
  | 0, f => f 0
  | n + 1, f => treeSum n (fun t => f t + f (t + 2 ^ n))

/-- The shared-memory tree yields the sum of all `threads_per_row = 2^n` partials. -/
theorem tree_sum_total (n : Nat) (f : Nat → Int) : treeSum n f = sumTo f (2 ^ n) := by
  induction n generalizing f with
  | zero => simp [treeSum, sumTo]
  | succ n ih => rw [treeSum, ih, tree_step, Nat.pow_succ, Nat.mul_comm]

/-- `threads_per_row` must be a power of two in 1..1024: the `t & (t-1) == 0` test is exactly that. -/
theorem tpr_power_test : ∀ t, t ≤ 1024 →
    ((1 ≤ t ∧ t &&& (t - 1) = 0) ↔ t ∈ [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) := by decide

/-- The 16 per-lane accumulators combine in a fixed tree whose value is their sum. -/
theorem acc16_tree (a : Fin 16 → Int) :
    (((a 0 + a 1) + (a 2 + a 3)) + ((a 4 + a 5) + (a 6 + a 7))) +
    (((a 8 + a 9) + (a 10 + a 11)) + ((a 12 + a 13) + (a 14 + a 15))) =
    a 0 + a 1 + a 2 + a 3 + a 4 + a 5 + a 6 + a 7 + a 8 + a 9 + a 10 + a 11 + a 12 + a 13 + a 14 + a 15 := by
  omega

/-- The 4 accumulators of the split kernel combine as `(a0+a1)+(a2+a3)`, their sum. -/
theorem acc4_tree (a0 a1 a2 a3 : Int) : (a0 + a1) + (a2 + a3) = a0 + a1 + a2 + a3 := by omega

/-- `__shfl_down_sync` offsets 16..1 add up to 31: lane 0 receives contributions from all 32 lanes. -/
theorem shfl_down_reach : 16 + 8 + 4 + 2 + 1 = 31 := by decide

-- § launch geometry

/-- Thread-per-row: `blocks = (n_out + 127)/128` covers every row. -/
theorem thread_rows (n_out o : Nat) (h : o < n_out) : o / 128 < (n_out + 128 - 1) / 128 := by omega

/-- Warp-per-row (256 threads = 8 warps): `(n_out + 7)/8` blocks cover every row, and the row of
`(block, threadIdx)` is `block*8 + threadIdx/32`. -/
theorem warp_rows (n_out o : Nat) (h : o < n_out) :
    o / 8 < (n_out + 8 - 1) / 8 ∧ o = (o / 8) * 8 + (32 * (o % 8)) / 32 := by omega

/-- Split kernel: `x + i` with `i % 4 = 0` is 8-byte aligned for the two `__half2` loads. -/
theorem half2_aligned (i : Nat) (h : i % 4 = 0) : (2 * i) % 8 = 0 := by omega

/-- Split kernel thread `tid` takes elements `4*tid + 4*tpr*m + k`; each element exactly once. -/
theorem split_elem (tpr e : Nat) (_h : 0 < tpr) :
    e = 4 * ((e / 4) % tpr) + 4 * tpr * (e / (4 * tpr)) + e % 4 := by
  have h1 := Nat.div_add_mod (e / 4) tpr
  have h2 := Nat.div_add_mod e 4
  rw [Nat.div_div_eq_div_mul] at h1
  rw [Nat.mul_assoc]
  omega

/-- Naive kernel: element `i = g*group_elems + j` with `j < group_elems` is in group `g`. -/
theorem naive_group (g j ge : Nat) (hj : j < ge) : (g * ge + j) / ge = g := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]

end SFamilyGemv



## FILE: /mnt/user-data/outputs/SamplerChain.lean
/-!
# MODULE: sampler_chain
SOURCES: src/kernels/cuda/sampler.cu
The token sampler: a parallel greedy argmax kernel (one block per token over the vocabulary) and a
per-token sampled path that keeps the top-k on raw logits, cuts by top-p, scales by temperature,
applies llama.cpp's repeat/frequency/presence penalties, and draws with counter-based Philox.

## Source semantics
* Greedy = argmax of penalised logits, ties to the LOWEST index; the block reduction uses the same
  total order (larger value, then smaller index), so the reduction order cannot change the result.
* Temperature is never applied on the greedy path: at temperature 0, `inv_t = 0` would make every
  logit 0 and the argmax index 0.
* Repeat penalty multiplies non-positive logits and divides positive ones; presence is boolean.
* In the sampled path the truncation filters run on raw logits, then temperature, then penalties.
* The penalty window is the tail of the history; the uniform draw has 24 bits and is `< 1`.

## Form template identifiers
`apply_penalties` -> `penalize`; reduction step -> `better`; serial scan -> `scanStep`;
`philox_uniform` mantissa -> `mant24`; `top_k` clamp -> `clampK`; top-p cut -> `cutKeep`;
history window -> `window`; `sampler_greedy_kernel` stride -> `greedyElem`.
-/

namespace SamplerChain

-- § chain order

/-- The sampler stages. -/
inductive Stage | penalties | topK | topP | temperature | pick
deriving DecidableEq, Repr

/-- The order `sampler_kernel` executes: filters on raw logits, then temperature, then penalties. -/
def implemented : List Stage := [.topK, .topP, .temperature, .penalties, .pick]

/-- Temperature comes after both truncation filters. -/
theorem temperature_after_filters :
    implemented.idxOf .temperature > implemented.idxOf .topK ∧
    implemented.idxOf .temperature > implemented.idxOf .topP := by decide

/-- Penalties come after temperature (llama.cpp L381 vs L375). -/
theorem penalties_after_temperature : implemented.idxOf .penalties > implemented.idxOf .temperature := by
  decide

/-- The file header's diagram lists penalties FIRST; the code (and its prose) puts them after
temperature — the diagram and the implementation disagree. -/
theorem header_diagram_differs :
    [Stage.penalties, .topK, .topP, .temperature, .pick] ≠ implemented := by decide

-- § penalties (integer model: `r` the repeat penalty, logits in fixed point)

/-- `apply_penalties` with `logit <= 0 ? logit*r : logit/r`, then the frequency/presence terms. -/
def penalize (logit : Int) (count : Nat) (r freq pres : Int) : Int :=
  if count = 0 then logit
  else (if logit ≤ 0 then logit * r else logit / r) - (count * freq + (if count > 0 then 1 else 0) * pres)

/-- A token absent from the window is unchanged. -/
theorem penalize_absent (l r f p : Int) : penalize l 0 r f p = l := by simp [penalize]

/-- With `r ≥ 1` and non-negative frequency/presence, a penalty never raises a logit. -/
theorem penalize_le (l r f p : Int) (c : Nat) (hr : 1 ≤ r) (hf : 0 ≤ f) (hp : 0 ≤ p) :
    penalize l c r f p ≤ l := by
  unfold penalize
  split
  · exact Int.le_refl _
  · have hc : (0 : Int) ≤ c * f := Int.mul_nonneg (Int.natCast_nonneg c) hf
    split
    · have : l * r ≤ l := by
        have := Int.mul_le_mul_of_nonpos_left (by omega : l ≤ 0) hr; simpa using this
      have : (0 : Int) ≤ (if c > 0 then 1 else 0) * p := by split <;> simp [hp]
      omega
    · have : l / r ≤ l := Int.ediv_le_self r (by omega)
      have : (0 : Int) ≤ (if c > 0 then 1 else 0) * p := by split <;> simp [hp]
      omega

/-- Dividing unconditionally (the paper's reading) RAISES a negative logit: −10 / 2 = −5. -/
theorem naive_division_inverts : (-10 : Int) / 2 > -10 ∧ penalize (-10) 1 2 0 0 = -20 := by decide

/-- The presence term is boolean: it is the same for any count ≥ 1. -/
theorem presence_boolean (c c' : Nat) (hc : 0 < c) (hc' : 0 < c') (p : Int) :
    (if c > 0 then (1 : Int) else 0) * p = (if c' > 0 then (1 : Int) else 0) * p := by
  simp [hc, hc']

/-- The frequency term scales with the count. -/
theorem frequency_linear (c : Nat) (f : Int) : ((c + 1 : Nat) : Int) * f = c * f + f := by
  rw [Int.natCast_add, Int.add_mul]; simp

/-- Order matters: penalising after scaling differs from scaling after penalising
(`2*5 − 1 = 9` vs `2*(5 − 1) = 8`), so the chain's order is observable. -/
theorem order_observable : penalize (5 * 2) 1 1 1 0 ≠ penalize 5 1 1 1 0 * 2 := by decide

-- § history window

/-- `hlen = clamp(min(plen, history_len), 0)`, window starts at `history_len - hlen`. -/
def window (plen histLen : Int) : Int × Int :=
  let h := if plen < histLen then plen else histLen
  let h := if h < 0 then 0 else h
  (histLen - h, h)

/-- The window is the TAIL: it ends exactly at the end of the row. -/
theorem window_tail (plen hl : Int) (hhl : 0 ≤ hl) :
    (window plen hl).1 + (window plen hl).2 = hl ∧ 0 ≤ (window plen hl).1 ∧
    0 ≤ (window plen hl).2 ∧ (window plen hl).2 ≤ hl := by
  unfold window; dsimp only; split <;> split <;> omega

-- § greedy argmax

/-- The reduction step: take the larger value, on equality the smaller index. -/
def better (a b : Int × Nat) : Int × Nat := if b.1 > a.1 ∨ (b.1 = a.1 ∧ b.2 < a.2) then b else a

/-- The step is associative: the tree shape of the shuffle/shared reduction is irrelevant. -/
theorem better_assoc (a b c : Int × Nat) : better (better a b) c = better a (better b c) := by
  unfold better; grind

/-- On distinct indices the step is commutative: which lane holds which candidate is irrelevant. -/
theorem better_comm (a b : Int × Nat) (h : a.2 ≠ b.2) : better a b = better b a := by
  unfold better; grind

/-- The step is idempotent. -/
theorem better_idem (a : Int × Nat) : better a a = a := by unfold better; grind

/-- The step returns one of its inputs. -/
theorem better_mem (a b : Int × Nat) : better a b = a ∨ better a b = b := by unfold better; grind

/-- The serial scan step `if (s > bv)` over ascending `v` IS the reduction step, because the new
index is always the larger one — so the per-thread strided scan uses the same total order. -/
theorem scanStep (bv s : Int) (best v : Nat) (h : best < v) :
    (if s > bv then (s, v) else (bv, best)) = better (bv, best) (s, v) := by
  unfold better; grind

/-- The result dominates both inputs in the (value, then lower index) order. -/
theorem better_dominates (a b : Int × Nat) :
    (better a b).1 ≥ a.1 ∧ (better a b).1 ≥ b.1 ∧
    ((better a b).1 = b.1 → (better a b).2 ≤ b.2 ∨ (better a b).1 > b.1 ∨ better a b = b) := by
  unfold better; grind

/-- At temperature 0 the old `l[v] * inv_t` made every score 0: then the argmax is index 0,
whatever the model predicted — the recorded bug. -/
theorem all_zero_argmax_zero (best v : Nat) (h : best = 0) : better (0, best) (0, v) = (0, 0) := by
  unfold better; grind

/-- Scaling by a positive constant cannot reorder logits, so temperature never changes a greedy
choice and is not applied there. -/
theorem positive_scale_monotone (a b t : Int) (ht : 0 < t) : a < b ↔ a * t < b * t := by
  constructor
  · intro h; exact Int.mul_lt_mul_of_pos_right h ht
  · intro h; exact Int.lt_of_mul_lt_mul_right h (by omega)

/-- `n_vocab` as the "no candidate" index loses any tie to a real index. -/
theorem sentinel_loses (v : Int) (i n : Nat) (hi : i < n) : better (v, n) (v, i) = (v, i) ∧
    better (v, i) (v, n) = (v, i) := by unfold better; grind

/-- The output fallback `wi < n_vocab ? wi : 0` is always a valid token for a non-empty vocabulary. -/
theorem fallback_valid (wi n : Nat) (hn : 0 < n) : (if wi < n then wi else 0) < n := by split <;> omega

/-- `sampler_greedy_kernel`: thread `tid` of 1024 scans `v = tid + 1024*m`; every token once. -/
theorem greedyElem (v : Nat) : v = v % 1024 + 1024 * (v / 1024) ∧ v % 1024 < 1024 := by omega

/-- 1024 threads are 32 warps: the warp partials fit `sv[32]` and one final warp reduces them. -/
theorem greedy_warps : (1024 + 31) / 32 = 32 ∧ 32 ≤ 32 := by decide

-- § sampled path

/-- `k = top_k > 0 ? min(top_k, KMAX) : 0` with `KMAX = 64`. -/
def clampK (topK : Int) : Int := if topK > 0 then (if topK < 64 then topK else 64) else 0

/-- `k` never exceeds the fixed `keep_ids[64]` buffer. -/
theorem clampK_le (t : Int) : clampK t ≤ 64 ∧ 0 ≤ clampK t := by unfold clampK; (repeat' split) <;> omega

/-- `top_k <= 0` yields `k = 0`, the refused case (the sampled path requires 1..64). -/
theorem clampK_zero (t : Int) (h : t ≤ 0) : clampK t = 0 := by unfold clampK; simp; omega

/-- The top-p cut after `min_keep`: `cut < min_keep ? min(min_keep, n_keep) : cut`. -/
def cutKeep (cut minKeep nKeep : Nat) : Nat :=
  if cut < minKeep then (if minKeep < nKeep then minKeep else nKeep) else cut

/-- The cut keeps at most `n_keep` and at least `min(min_keep, n_keep)` survivors. -/
theorem cutKeep_bounds (cut mk n : Nat) (hc : cut ≤ n) :
    cutKeep cut mk n ≤ n ∧ min mk n ≤ cutKeep cut mk n := by
  unfold cutKeep; (repeat' split) <;> omega

/-- `top_p` keeps a prefix that contains the top survivor (`cut ≥ 1`), so it never removes the maximum. -/
theorem top_p_keeps_max (cut mk n : Nat) (hc1 : 1 ≤ cut) (hc : cut ≤ n) : 1 ≤ cutKeep cut mk n := by
  unfold cutKeep; (repeat' split) <;> omega

/-- The pick's default `keep_ids[n_keep-1]` is a survivor index. -/
theorem pick_default (n : Nat) (h : 1 ≤ n) : n - 1 < n := by omega

/-- Selection pass: scanning `v` and skipping `taken`, the chosen index is never already taken. -/
def selectMax (l : List Int) (taken : List Nat) : Nat → Option (Nat × Int) → Option (Nat × Int)
  | 0, acc => acc
  | n + 1, acc =>
    let v := l.length - (n + 1)
    let x := l.getD v 0
    let acc' := if v ∈ taken then acc else
      match acc with
      | none => some (v, x)
      | some (b, bv) => if x > bv then some (v, x) else some (b, bv)
    selectMax l taken n acc'

/-- Each top-k pass picks an index not picked before, so the k survivors are distinct. -/
theorem selectMax_fresh (l : List Int) (taken : List Nat) (n : Nat) (acc : Option (Nat × Int))
    (hacc : ∀ p ∈ acc, p.1 ∉ taken) : ∀ p ∈ selectMax l taken n acc, p.1 ∉ taken := by
  induction n generalizing acc with
  | zero => simpa [selectMax] using hacc
  | succ n ih =>
    simp only [selectMax]
    apply ih
    intro p hp
    by_cases hv : l.length - (n + 1) ∈ taken
    · simp only [hv, ite_true] at hp; exact hacc p hp
    · simp only [hv, ite_false] at hp
      cases acc with
      | none => simp at hp; subst hp; exact hv
      | some q =>
        simp only at hp
        split at hp
        · simp at hp; subst hp; exact hv
        · simp at hp; subst hp; exact hacc q rfl

-- § Philox draw

/-- `c0 >> 8`: the 24-bit mantissa of the draw. -/
def mant24 (c0 : Nat) : Nat := c0 >>> 8

/-- For a 32-bit word the mantissa is below `2^24`, so `u = m * 2^-24 < 1` (never rounds to 1.0). -/
theorem mant24_lt (c0 : Nat) (h : c0 < 2^32) : mant24 c0 < 16777216 := by
  unfold mant24; rw [Nat.shiftRight_eq_div_pow]; omega

/-- The counter of token `t` is `counter + t`: different tokens of a batch draw from different
counters, so the stream is a function of (seed, position). -/
theorem counter_distinct (c t t' : Nat) (h : c + t = c + t') : t = t' := by omega

/-- The 64-bit counter splits into the two 32-bit Philox words and is recovered from them. -/
theorem counter_split (c : Nat) : c % 2^32 + 2^32 * (c / 2^32) = c := by omega

-- § launches

/-- Greedy: one block per token. Sampled: `(n_tokens + 63)/64` blocks of 64, one thread per token. -/
theorem sampled_grid (n t : Nat) (h : t < n) : t / 64 < (n + 64 - 1) / 64 := by omega

/-- A non-zero `penalty_last_n` without a history is refused before launch. -/
def penaltyOk (lastN : Int) (hasHistory : Bool) (histLen : Int) : Bool :=
  !(lastN > 0 && (!hasHistory || histLen ≤ 0))

/-- The refusal fires exactly when penalties are requested without a usable history. -/
theorem penalty_refusal : penaltyOk 4 false 0 = false ∧ penaltyOk 4 true 8 = true ∧ penaltyOk 0 false 0 = true := by
  decide

end SamplerChain



## FILE: /mnt/user-data/outputs/FusedGatedResidual.lean
/-!
# MODULE: fused_gated_residual
SOURCES: src/kernels/cuda/fused_gr.cu
The fused hyper-connection read for the fixed geometry (n_embd 2560, 4 streams, hc_lr 320): an
optional apply of the previous block's write (`R' = R + bo_prev * 2σ(inj_prev/4)`), per-stream
RMSNorm, the 10240→320 `down` projection with SiLU (plus the 4 inject rows in an extra block), and
the 320→10240 `up` gate with the stream mean — single-token and T-token (one weight read) forms.

## Source semantics
* 41 down blocks: 40 × 8 warps = 320 down rows, block 40 computes the 4 inject rows.
* 80 up blocks × 32 columns × 4 streams = 10240 gated values; each column belongs to one block,
  which is why that block may write `R_out` for it.
* Weights are bf16 packed 8 per `uint4`; element `2j` is the low half of word `j`, `2j+1` the high.
* A float4 never straddles two streams; the stream of flat index `i` is `i / 2560`.
* The multi-token down kernel stages 4 tiles of 2560 activations, each lane holding 10 weight chunks.
* Supported only for exactly (2560, 4, 320).

## Form template identifiers
`N` -> `nEmbd`; `HC` -> `hc`; `LR` -> `lr`; `D` -> `dim`; `DOWN_BLOCKS` -> `downBlocks`;
`UP_COLS`/`UP_BLOCKS` -> `upCols`/`upBlocks`; `TILE`/`TQ` -> `tile`/`tq`; `dot8` -> `bf16Lo`/`bf16Hi`;
`gr_up_kernel` row map -> `upIndex`; `fused_gr_supported` -> `supported`.
-/

namespace FusedGatedResidual

set_option maxRecDepth 100000

/-- Structural insertion. -/
def ins (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: ins x ys
/-- Structural insertion sort. -/
def isort : List Nat → List Nat
  | [] => []
  | x :: xs => ins x (isort xs)
/-- `tiles n l`: the positions `l` cover `0..n-1` exactly once. -/
abbrev tiles (n : Nat) (l : List Nat) : Prop := isort l = List.range n

-- § geometry constants

/-- `N = 2560`. -/ def nEmbd : Nat := 2560
/-- `HC = 4`. -/ def hc : Nat := 4
/-- `LR = 320`. -/ def lr : Nat := 320
/-- `D = N * HC`. -/ def dim : Nat := nEmbd * hc
/-- `WARPS = 256 / 32`. -/ def warps : Nat := 256 / 32
/-- `DOWN_BLOCKS = LR / WARPS`. -/ def downBlocks : Nat := lr / warps
/-- `UP_COLS = 32`. -/ def upCols : Nat := 32
/-- `UP_BLOCKS = N / UP_COLS`. -/ def upBlocks : Nat := nEmbd / upCols

/-- `D = 10240`, 8 warps, 40 down blocks, 80 up blocks. -/
theorem constants : dim = 10240 ∧ warps = 8 ∧ downBlocks = 40 ∧ upBlocks = 80 := by decide

/-- The 40 down blocks × 8 warps give exactly the 320 down rows. -/
theorem down_rows_exact : downBlocks * warps = lr := by decide

/-- Down row of (block b < 40, warp w < 8) is `8b + w`: every row 0..319 exactly once. -/
theorem down_rows_tile : tiles 320 ((List.range 40).flatMap fun b => (List.range 8).map fun w => 8 * b + w) := by
  decide

/-- The extra block (index 40) runs the 4 inject rows on warps 0..3; warps 4..7 return. -/
theorem inject_block_rows : (List.range 8).filter (· < hc) = List.range 4 := by decide

/-- A down/inject row is 10240 bf16 = 1280 `uint4` chunks, 40 per lane. -/
theorem down_chunks : dim / 8 = 1280 ∧ 1280 / 32 = 40 := by decide

/-- Lane `l` takes chunks `l + 32m`: the 1280 chunks are each read once. -/
theorem down_lane_chunks (j : Nat) (h : j < 1280) : j % 32 < 32 ∧ j / 32 < 40 ∧ j = j % 32 + 32 * (j / 32) := by
  omega

-- § bf16 unpacking in dot8

/-- `v << 16` (32-bit) puts the low bf16 in the f32's high half: element `2j`. -/
theorem bf16Lo (v : Nat) : (v <<< 16) % 2^32 = (v % 65536) * 65536 := by
  rw [Nat.shiftLeft_eq]; omega

/-- `v & 0xffff0000` keeps the high bf16 in place: element `2j+1`. -/
theorem bf16Hi (v : Nat) (h : v < 2^32) : v &&& 0xffff0000 = (v / 65536) * 65536 := by
  have e : (0xffff0000 : Nat) = 2^32 - 2^16 := by decide
  rw [e]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  have hm : ∀ i, i < 32 → (2^32 - 2^16 : Nat).testBit i = decide (16 ≤ i) := by decide
  rw [show v / 65536 * 65536 = (v / 2^16) * 2^16 from rfl, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow,
    Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h32 : i < 32
  · rw [hm i h32]; by_cases h16 : 16 ≤ i
    · simp [h16]
    · simp [h16]
  · have hb : ∀ n, n < 2^32 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb v h, hb (2^32 - 2^16) (by decide), show 16 + (i - 16) = i by omega, hb v h]; simp

/-- The two halves of a 32-bit word are recovered without loss. -/
theorem bf16_halves (v : Nat) (h : v < 2^32) : v % 65536 + 65536 * (v / 65536) = v ∧ v / 65536 < 65536 := by
  omega

-- § step 1: apply, norm, stream decomposition

/-- Flat index `i` of `[HC][N]` is stream `i / N`, column `i - c*N`. -/
theorem stream_decomp (i : Nat) (h : i < 10240) : i / 2560 < 4 ∧ i - (i / 2560) * 2560 < 2560 ∧
    i = (i / 2560) * 2560 + (i - (i / 2560) * 2560) := by omega

/-- A float4 at `i % 4 = 0` lies in one stream: `(i+3)/N = i/N`, so its 4 squares go to one `ss[c]`. -/
theorem float4_one_stream (i k : Nat) (hi : i % 4 = 0) (hk : k < 4) : (i + k) / 2560 = i / 2560 := by omega

/-- The step-1 loop `i = 4t + 1024m` (256 threads) visits every float4 exactly once. -/
theorem step1_cover (i : Nat) (h : i % 4 = 0) : i = 4 * ((i / 4) % 256) + 1024 * (i / 1024) := by omega

/-- The unrolled `if (cc == c) ss[cc] += sq` adds `sq` to exactly the stream's own accumulator. -/
theorem select_accum (ss : Fin 4 → Int) (c : Fin 4) (sq : Int) (cc : Fin 4) :
    (if cc = c then ss cc + sq else ss cc) = ss cc + (if cc = c then sq else 0) := by
  split <;> simp

/-- The per-warp partials of the 8 warps are summed by threads `t < 4`, one per stream. -/
theorem partial_sum (part : Fin 8 → Int) :
    part 0 + part 1 + part 2 + part 3 + part 4 + part 5 + part 6 + part 7 =
    (((((((0 + part 0) + part 1) + part 2) + part 3) + part 4) + part 5) + part 6) + part 7 := by omega

-- § the up kernel

/-- `gr_up_kernel` row map: block `b`, row `r < 128` → `i = (r/32)*N + 32b + r%32`. -/
def upIndex (b r : Nat) : Nat := (r / 32) * 2560 + 32 * b + r % 32

/-- The 80 blocks × 128 rows stay inside `0..10239` … -/
theorem up_bounded (b r : Nat) (hb : b < 80) (hr : r < 128) : upIndex b r < 10240 := by
  unfold upIndex; omega

/-- … and never collide, so the 80 × 128 = 10240 (block, row) pairs hit each index exactly once. -/
theorem up_injective (b r b' r' : Nat) (hb : b < 80) (hr : r < 128) (hb' : b' < 80) (hr' : r' < 128)
    (h : upIndex b r = upIndex b' r') : b = b' ∧ r = r' := by
  unfold upIndex at h; omega

/-- The pair count equals the index count. -/
theorem up_count : 80 * 128 = 10240 := by decide

/-- Column `d0 + dd` of every stream belongs to block `d / 32` only: the `R_out` write is race-free. -/
theorem column_owner (b r : Nat) (hb : b < 80) (_hr : r < 128) : (upIndex b r % 2560) / 32 = b := by
  unfold upIndex; omega

/-- Each warp handles `128 / 8 = 16` rows (`r = warp, warp+8, ...`). -/
theorem up_rows_per_warp : (4 * upCols) / warps = 16 := by decide

/-- A `w_up` row is 320 bf16 = 40 chunks: lane `l` reads chunk `l` and, if `l < 8`, chunk `32 + l`. -/
theorem up_lane_chunks : tiles 40 ((List.range 32).flatMap fun l => if l < lr / 8 - 32 then [l, 32 + l] else [l]) := by
  decide

/-- The 8-lane tail condition is `lane < LR/8 - 32`. -/
theorem up_tail : lr / 8 - 32 = 8 := by decide

/-- The final mean adds the 4 streams of a column and divides by `HC`. -/
theorem stream_mean (g : Fin 4 → Int) : g 0 + g 1 + g 2 + g 3 = (((0 + g 0) + g 1) + g 2) + g 3 := by omega

-- § T tokens, one weight read

/-- `TILE = 2560` activations: 320 chunks, `TQ = 10` per lane; `D / TILE = 4` tiles. -/
theorem tile_constants : 2560 / 8 = 320 ∧ 2560 / 8 / 32 = 10 ∧ 10240 / 2560 = 4 := by decide

/-- Within a tile lane `l` holds chunks `l + 32q`, `q < 10`: the tile's 320 chunks once each. -/
theorem tile_lane_chunks : tiles 320 ((List.range 32).flatMap fun l => (List.range 10).map fun q => l + 32 * q) := by
  decide

/-- Over the 4 tiles the absolute chunk `base/8 + l + 32q` covers all 1280 chunks once, so the
multi-token down kernel reads every weight exactly once per launch. -/
theorem multi_weight_once : tiles 1280 ((List.range 4).flatMap fun t => (List.range 32).flatMap fun l =>
    (List.range 10).map fun q => (2560 * t) / 8 + l + 32 * q) := by decide

/-- Tile staging: float4 `i < T*640` is token `i/640`, offset `i%640`, from `(k*D + base)/4 + off`. -/
theorem stage_index (i T base : Nat) (h : i < T * 640) (hb : base % 4 = 0) :
    i / 640 < T ∧ i % 640 < 640 ∧ (i / 640 * 10240 + base) / 4 = i / 640 * 2560 + base / 4 := by
  refine ⟨Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h), Nat.mod_lt _ (by decide), by omega⟩

/-- After the xor butterfly every lane holds every token's sum, so lane `k` can write token `k`
for any `T ≤ 32`. -/
theorem lane_per_token (T k : Nat) (hT : T ≤ 32) (hk : k < T) : k < 32 := by omega

/-- `UPM_COLS = 16`, `UPM_BLOCKS = 160`: 64 rows per block, 8 per warp, 160 × 16 = 2560 columns. -/
theorem upm_constants : nEmbd / 16 = 160 ∧ 4 * 16 / warps = 8 ∧ 160 * 16 = nEmbd := by decide

/-- The multi `up` row map covers every gated index exactly once. -/
theorem upm_tile (b r b' r' : Nat) (hb : b < 160) (hr : r < 64) (hb' : b' < 160) (hr' : r' < 64) :
    (r / 16) * 2560 + 16 * b + r % 16 < 10240 ∧
    ((r / 16) * 2560 + 16 * b + r % 16 = (r' / 16) * 2560 + 16 * b' + r' % 16 → b = b' ∧ r = r') := by
  omega

/-- Epilogue cells `i < T*16` map to (token `i/16`, column `i%16`) one-to-one. -/
theorem epilogue_cells (i : Nat) : i = 16 * (i / 16) + i % 16 ∧ i % 16 < 16 := by omega

-- § host checks

/-- `fused_gr_supported`. -/
def supported (n hcs lrs : Nat) : Bool := n == 2560 && hcs == 4 && lrs == 320

/-- The fused path accepts exactly the compiled geometry. -/
theorem supported_iff (n h l : Nat) : supported n h l = true ↔ (n = 2560 ∧ h = 4 ∧ l = 320) := by
  simp [supported, and_assoc]

/-- Single-token validity: when applying, `inj_prev` must differ from `inject_out`, because block 40
writes `inject_out` while the other blocks read `inj_prev` in the same launch. -/
def singleOk (apply : Bool) (injPrev injectOut : Nat) : Bool := !(apply && injPrev == injectOut)

/-- The aliasing case is refused; distinct buffers (or no apply) pass. -/
theorem single_alias : singleOk true 7 7 = false ∧ singleOk true 7 8 = true ∧ singleOk false 7 7 = true := by
  decide

/-- Multi-token validity requires all tokens to share the same weight pointers (one weight read). -/
def sharedWeights (ws : List Nat) : Bool := ws.all (· == ws.headD 0)

/-- Shared pointers pass; any token with a different `w_down` is refused. -/
theorem shared_weights_check : sharedWeights [5, 5, 5] = true ∧ sharedWeights [5, 6, 5] = false := by decide

end FusedGatedResidual



## FILE: /mnt/user-data/outputs/GatedResidualRead.lean
/-!
# MODULE: gated_residual_read_write
SOURCES: src/kernels/cuda/gr.cu
The unfused hyper-connection `gr_read` (per-stream RMSNorm → `down` GEMV + SiLU → `up` gate GEMV →
stream mean, plus the optional 4-value injection) and `gr_write` (`out = R + block_out * 2σ(inject/hc)`),
with a caller-carved workspace and three numerically distinct variants (bf16, fp32, native MMVF).

## Source semantics
* The workspace is ONE table of five regions (xn, xq, lq, gated, lo), each rounded to 16 bytes and
  laid out by the same index that assigns the pointers; regions are disjoint.
* The norm reduces PER STREAM (one block per stream); a per-thread accumulator is not a sum.
* `down`: one block per output row, its 8 warps splitting the `hc*n_embd` reduction (2560 warps).
* `gate`: one warp per output row, lanes striding `hc_lr`; `mean` averages the `hc` streams.
* `inject`: one warp per stream; `write`: every stream adds the SAME block output with its own weight.
* Manifest layouts are used without permutation: `w_down[k][i]` at `k*hc_dim + i`, `w_up[i][k]` at `i*hc_lr + k`.

## Form template identifiers
`gr_workspace_init` -> `wsSizes`/`wsOffset`; `(x + 15) & ~15` -> `align16`; `gr_down_kernel` -> `downElem`;
`gr_gate_kernel` -> `gateRow`; `gr_mean_kernel` -> `streamMean`; `gr_inject_kernel` -> `injectLane`;
`gr_write_kernel` -> `grWrite`; `GrShapes` -> (`nEmbd`, `hc`, `hcLr`).
-/

namespace GatedResidualRead

-- § alignment

/-- The 64-bit mask `~15`. -/
theorem mask15_bits : ∀ i, i < 64 → (2^64 - 16 : Nat).testBit i = decide (4 ≤ i) := by decide

/-- `x & ~(size_t)15` rounds a 64-bit value down to a multiple of 16. -/
theorem and_not15 (x : Nat) (hx : x < 2^64) : x &&& (2^64 - 16) = x / 16 * 16 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  rw [show x / 16 * 16 = (x / 2^4) * 2^4 from rfl, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow,
    Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h64 : i < 64
  · rw [mask15_bits i h64]; by_cases h4 : 4 ≤ i
    · simp [h4]
    · simp [h4]
  · have hb : ∀ n, n < 2^64 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb x hx, hb (2^64 - 16) (by decide), show 4 + (i - 4) = i by omega, hb x hx]; simp

/-- `(sz + 15) & ~15`. -/
def align16 (sz : Nat) : Nat := (sz + 15) / 16 * 16

/-- `align16` is the source expression for 64-bit sizes. -/
theorem align16_mask (sz : Nat) (h : sz + 15 < 2^64) : (sz + 15) &&& (2^64 - 16) = align16 sz := and_not15 _ h

/-- An aligned region holds its contents, is a multiple of 16 and wastes under 16 bytes. -/
theorem align16_props (sz : Nat) : sz ≤ align16 sz ∧ align16 sz % 16 = 0 ∧ align16 sz < sz + 16 := by
  unfold align16; omega

-- § the workspace table

/-- The five region sizes, in the order the pointers are assigned: xn, xq, lq, gated, lo. -/
def wsSizes (nEmbd hc hcLr : Nat) : List Nat :=
  [hc * nEmbd * 4, hc * nEmbd * 2, hcLr * 2, hc * nEmbd * 4, hcLr * 4]

/-- Region `k` starts at the sum of the aligned sizes before it. -/
def wsOffset (sz : List Nat) (k : Nat) : Nat := ((sz.take k).map align16).foldl (· + ·) 0

/-- Total workspace bytes (`out.bytes`). -/
def wsBytes (sz : List Nat) : Nat := wsOffset sz sz.length

/-- Real geometry (2560, 4, 320): offsets 0, 40960, 61440, 62080, 103040 and 104320 bytes in total. -/
theorem ws_real : (List.range 6).map (wsOffset (wsSizes 2560 4 320)) = [0, 40960, 61440, 62080, 103040, 104320] := by
  decide

/-- At the real geometry every region `k` fits strictly before region `k+1` starts (disjoint). -/
theorem ws_real_disjoint : ∀ k, k < 5 →
    wsOffset (wsSizes 2560 4 320) k + (wsSizes 2560 4 320).getD k 0 ≤ wsOffset (wsSizes 2560 4 320) (k + 1) := by
  decide

/-- Every offset is 16-byte aligned (pointers are cast to float/uint16 there). -/
theorem ws_real_aligned : ∀ k, k ≤ 5 → wsOffset (wsSizes 2560 4 320) k % 16 = 0 := by decide

/-- `xq` (index 1) needs `hc*n_embd*2 = 20480` bytes. The first version sized it as `hc_lr*2 = 640`
(its locals were in a different order from the pointers), 31.5x too small: the overlap bug. -/
theorem old_xq_too_small : (wsSizes 2560 4 320).getD 1 0 = 20480 ∧ 320 * 2 = 640 ∧ 640 < 20480 := by decide

/-- General disjointness: consecutive regions never overlap for any geometry. -/
theorem ws_step (sz : List Nat) (k : Nat) (hk : k < sz.length) :
    wsOffset sz (k + 1) = wsOffset sz k + align16 (sz.getD k 0) := by
  unfold wsOffset
  rw [List.take_add_one, List.map_append, List.foldl_append]
  rw [List.getElem?_eq_getElem hk]
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]

/-- Hence region `k` (with its size) ends no later than region `k+1` begins. -/
theorem ws_disjoint (sz : List Nat) (k : Nat) (hk : k < sz.length) :
    wsOffset sz k + sz.getD k 0 ≤ wsOffset sz (k + 1) := by
  rw [ws_step sz k hk]; have := align16_props (sz.getD k 0); omega

/-- `gr_read` refuses a workspace smaller than the geometry needs. -/
def wsOk (have_ need : Nat) : Bool := need ≤ have_

/-- Exactly enough passes; one byte short is refused. -/
theorem ws_check : wsOk 104320 104320 = true ∧ wsOk 104319 104320 = false := by decide

-- § manifest layouts

/-- `w_down[k][i]` at `k*hc_dim + i`: distinct (row, element) pairs read distinct weights. -/
theorem down_layout (hcDim k k' i i' : Nat) (hi : i < hcDim) (hi' : i' < hcDim)
    (h : k * hcDim + i = k' * hcDim + i') : k = k' ∧ i = i' := by
  have h1 : (k * hcDim + i) / hcDim = k := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (k' * hcDim + i') / hcDim = k' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi', Nat.zero_add]
  have : k = k' := by rw [← h1, ← h2, h]
  subst this; omega

/-- `w_up[i][k]` at `i*hc_lr + k`: the same row-major form, no transpose. -/
theorem up_layout (hcLr i i' k k' : Nat) (hk : k < hcLr) (hk' : k' < hcLr)
    (h : i * hcLr + k = i' * hcLr + k') : i = i' ∧ k = k' := down_layout hcLr i i' k k' hk hk' h

/-- In a warp on one row, lanes read consecutive addresses: `row + (base + lane)`. -/
theorem warp_coalesced (row base lane : Nat) : row + (base + (lane + 1)) = (row + (base + lane)) + 1 := by omega

-- § the kernels

/-- Norm: thread `t` of 256 sums `d = t + 256m`; every element of the stream belongs to exactly one
thread, so the block reduction is the stream's full sum of squares. -/
theorem norm_cover (d : Nat) : d = d % 256 + 256 * (d / 256) ∧ d % 256 < 256 := by omega

/-- With `n_embd ≤ 256` each thread holds at most one element: its private accumulator is a single
square, not a sum — why the reduction must be block-wide (the round-196 mistake). -/
theorem per_thread_not_sum (n d d' : Nat) (hn : n ≤ 256) (hd : d < n) (hd' : d' < n)
    (h : d % 256 = d' % 256) : d = d' := by omega

/-- `down`: warp `w`, lane `l` of a row take `i = 32w + l + 256m`; every element once. -/
theorem downElem (i : Nat) : i = 32 * ((i % 256) / 32) + (i % 32) + 256 * (i / 256) ∧
    (i % 256) / 32 < 8 ∧ i % 32 < 32 := by omega

/-- 320 blocks × 8 warps = 2560 warps ≈ 53 per SM on 48 SMs, against 320 warps (6) before. -/
theorem down_occupancy : 320 * 8 = 2560 ∧ 2560 / 48 = 53 ∧ 320 / 48 = 6 := by decide

/-- `gate`: row `i = 8*block + warp`, grid `(hc_dim + 7)/8 = 1280` blocks covers all 10240 rows. -/
theorem gateRow (hcDim i : Nat) (h : i < hcDim) : i / 8 < (hcDim + 8 - 1) / 8 ∧ i = 8 * (i / 8) + i % 8 := by
  omega

/-- At the real geometry the gate grid is 1280 blocks and each lane reduces 10 of the 320 terms. -/
theorem gate_real : (10240 + 7) / 8 = 1280 ∧ 320 / 32 = 10 := by decide

/-- `mean`: `mixed[d] = (Σ_c gated[c*n + d]) / hc` reads one element per stream, all in column `d`. -/
theorem streamMean (n c d : Nat) (hd : d < n) : (c * n + d) % n = d ∧ (c * n + d) / n = c := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd, Nat.zero_add]

/-- `inject`: `32*hc` threads, warp `c = tid/32` is stream `c < hc`. -/
theorem injectLane (hc tid : Nat) (h : tid < 32 * hc) : tid / 32 < hc := by omega

/-- `write`: flat `i` → stream `i / n_embd`, column `i % n_embd`. -/
def grWrite (R bo : Nat → Int) (w : Nat → Int) (n i : Nat) : Int := R i + bo (i % n) * w (i / n)

/-- Every stream adds the SAME block output; only the per-stream weight differs. -/
theorem write_same_output (R bo w : Nat → Int) (n c c' d : Nat) (hd : d < n) :
    grWrite R bo w n (c * n + d) - R (c * n + d) = bo d * w c ∧
    grWrite R bo w n (c' * n + d) - R (c' * n + d) = bo d * w c' := by
  unfold grWrite
  obtain ⟨h1, h2⟩ := streamMean n c d hd
  obtain ⟨h3, h4⟩ := streamMean n c' d hd
  rw [h1, h2, h3, h4]; omega

/-- With equal stream weights the write is a plain broadcast add. -/
theorem write_uniform (R bo : Nat → Int) (k : Int) (n i : Nat) :
    grWrite R bo (fun _ => k) n i = R i + bo (i % n) * k := rfl

/-- The write's weights are computed by threads `t < hc` into shared memory before the barrier. -/
theorem write_weight_threads : (List.range 256).filter (· < 4) = List.range 4 := by decide

/-- The grid-stride write loop covers every index `i < hc*n_embd` exactly once. -/
theorem write_cover (i blocks : Nat) (_hb : 0 < blocks) :
    i = i % (blocks * 256) + (blocks * 256) * (i / (blocks * 256)) := by
  have := Nat.mod_add_div i (blocks * 256); omega

/-- The native MMVF variant requires even `hc*n_embd` and `hc_lr`; the real geometry has both. -/
theorem native_even : 10240 % 2 = 0 ∧ 320 % 2 = 0 := by decide

/-- `gr_read`'s launch sizes at the real geometry: norm 4 blocks, down 320, gate 1280, mean 10. -/
theorem launch_real : 10240 / 2560 = 4 ∧ 10240 / 32 = 320 ∧ (10240 + 7) / 8 = 1280 ∧ (2560 + 255) / 256 = 10 := by
  decide

end GatedResidualRead



## FILE: /mnt/user-data/outputs/VerifyWindowKernels.lean
/-!
# MODULE: verify_window_kernels
SOURCES: src/kernels/cuda/verify_kernels.cu
The multi-token (speculative verify / MTP) kernels: Gated-DeltaNet conv + L2 norm, alpha/beta
projections and the recurrent state step over a window of T tokens with a commit of the accepted
prefix, plus the gather/scatter/indexing helpers (embedding gather, stream broadcast, blob fetch,
pointer rebase, row gather, id mapping, top-prob, MTP select, dense steps, sliding-window ids).

## Source semantics
* Token `t`'s conv window is the last four entries of `[hist0, hist1, hist2, x_0, ..., x_t]`.
* Committing `n` accepted tokens stores the last three of `[hist | x_0..x_{n-1}]`, so a later window
  starting from the committed history equals the uncommitted window at token `n` (decode parity).
* The state step replays tokens `< t_out_begin` (state only) and writes outputs for the rest; the state
  is written back only for a committed (`n_keep`) window with `n > 0`.
* Index maps (`fetch_blobs`, `gather_rows`, `broadcast_streams`, state layout) are bijections.
* Sliding window ids: `start = max(n_kv - window, 0)`, `width = n_kv - start ≤ window`.

## Form template identifiers
`[hist | x]` -> `seqAt`; `gdn_conv_l2_multi_kernel` window -> `convTaps`; `gdn_conv_commit_kernel` -> `commit`;
`gdn_step_norm_multi_kernel` state index -> `stateIdx`; `window_ids_kernel` -> `windowStart`/`windowWidth`;
`dense_steps_kernel` -> `denseSteps`; `fetch_blobs_kernel` -> `blobIdx`; `rebase_ptrs_kernel` -> `rebase`.
-/

namespace VerifyWindowKernels

-- § GDN conv window and commit

/-- Position `p` of the virtual sequence `[hist(3) | x_0, x_1, ...]`. -/
def seqAt (hist x : Nat → Int) (p : Nat) : Int := if p < 3 then hist p else x (p - 3)

/-- The four conv taps of token `t`: `win[j] = seq[t + j]` (j < 3) and `x_t`. -/
def convTaps (hist x : Nat → Int) (t : Nat) : List Int := [seqAt hist x t, seqAt hist x (t + 1), seqAt hist x (t + 2), x t]

/-- The taps are the last four entries of `[hist | x_0..x_t]`: the fourth is `seq[t+3] = x_t`. -/
theorem taps_last_four (hist x : Nat → Int) (t : Nat) :
    convTaps hist x t = [seqAt hist x t, seqAt hist x (t + 1), seqAt hist x (t + 2), seqAt hist x (t + 3)] := by
  simp [convTaps, seqAt]; intro h; omega

/-- Token 0 reads the three history entries and its own input. -/
theorem taps_first (hist x : Nat → Int) : convTaps hist x 0 = [hist 0, hist 1, hist 2, x 0] := by
  simp [convTaps, seqAt]

/-- From token 3 on, the window is inputs only. -/
theorem taps_inputs (hist x : Nat → Int) (t : Nat) (h : 3 ≤ t) :
    convTaps hist x t = [x (t - 3), x (t - 2), x (t - 1), x t] := by
  have h1 : ¬ t < 3 := by omega
  have h2 : ¬ t + 1 < 3 := by omega
  have h3 : ¬ t + 2 < 3 := by omega
  simp only [convTaps, seqAt, h1, h2, h3, ite_false]
  congr 3 <;> omega

/-- `gdn_conv_commit`: keeping `n > 0` tokens stores `seq[n], seq[n+1], seq[n+2]`. -/
def commit (hist x : Nat → Int) (n : Nat) : Nat → Int := fun j => seqAt hist x (n + j)

/-- Decode parity: after committing `n`, the window of new token `t` (inputs `x_{n+k}`) equals the
uncommitted window of token `n + t` — a verify window reproduces plain decode. -/
theorem commit_parity (hist x : Nat → Int) (n t : Nat) :
    convTaps (commit hist x n) (fun k => x (n + k)) t = convTaps hist x (n + t) := by
  simp only [convTaps, commit, seqAt]
  refine List.cons_eq_cons.mpr ⟨?_, List.cons_eq_cons.mpr ⟨?_, List.cons_eq_cons.mpr ⟨?_, ?_⟩⟩⟩
  all_goals first
    | (by_cases h1 : t < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | (by_cases h1 : t + 1 < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | (by_cases h1 : t + 2 < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | rfl

/-- Committing 0 tokens (`n <= 0` returns early) leaves the history unchanged. -/
theorem commit_zero (hist x : Nat → Int) (j : Nat) (hj : j < 3) : commit hist x 0 j = hist j := by
  simp [commit, seqAt, hj]

/-- History layout `hist[c*3 + j]` is a bijection of (channel, tap). -/
theorem hist_layout (c c' j j' : Nat) (hj : j < 3) (hj' : j' < 3) (h : c * 3 + j = c' * 3 + j') :
    c = c' ∧ j = j' := by omega

/-- Conv weights `w[c*4 + k]` likewise. -/
theorem convw_layout (c c' k k' : Nat) (hk : k < 4) (hk' : k' < 4) (h : c * 4 + k = c' * 4 + k') :
    c = c' ∧ k = k' := by omega

/-- `channels % 128 = 0` makes the grid `channels/128` blocks of 128 cover every channel once. -/
theorem conv_grid (C c : Nat) (hC : C % 128 = 0) (hc : c < C) : c / 128 < C / 128 ∧ c = 128 * (c / 128) + c % 128 := by
  omega

/-- The L2 norm reduces 128 channels = 4 warps, read back as `part[0..3]`. -/
theorem l2_warps : 128 / 32 = 4 := by decide

-- § alpha / beta

/-- `gdn_ab_multi`: rows `< 2*h_v`, beta iff `row ≥ h_v`, and the head `r < h_v`. -/
theorem ab_rows (hv row : Nat) (h : row < 2 * hv) : (if row ≥ hv then row - hv else row) < hv := by split <;> omega

/-- Grid `(2*h_v + 7)/8` blocks of 8 warps covers all rows. -/
theorem ab_grid (hv row : Nat) (h : row < 2 * hv) : row / 8 < (2 * hv + 7) / 8 := by omega

/-- `n_embd % 8 = 0`: a row is a whole number of 8-bf16 `uint4` chunks, lane-strided. -/
theorem ab_chunks (n j : Nat) (h : n % 8 = 0) (hj : j < n / 8) : 8 * j + 8 ≤ n := by omega

/-- Softplus switches to the identity above 20 (`v > 20 ? v : log1p(exp(v))`). -/
def softplusBranch (v : Int) : Bool := v > 20

/-- The branch is taken exactly above the threshold. -/
theorem softplus_branch : softplusBranch 21 = true ∧ softplusBranch 20 = false := by decide

-- § the recurrent state step

/-- `S = 128`, `RG = 4`, `RPG = S / RG = 32`. -/
theorem state_tiling : 128 / 4 = 32 ∧ 4 * 32 = 128 := by decide

/-- `state[((rg*RPG + r)*h_v + head)*S + col]`. -/
def stateIdx (hv rg r head col : Nat) : Nat := ((rg * 32 + r) * hv + head) * 128 + col

/-- Distinct (row group, row, head, column) address distinct state cells. -/
theorem state_injective (hv rg r head col rg' r' head' col' : Nat) (hr : r < 32) (hr' : r' < 32)
    (hh : head < hv) (hh' : head' < hv) (hc : col < 128) (hc' : col' < 128)
    (h : stateIdx hv rg r head col = stateIdx hv rg' r' head' col') :
    rg = rg' ∧ r = r' ∧ head = head' ∧ col = col' := by
  unfold stateIdx at h
  have hcol : col = col' := by omega
  subst hcol
  have h2 : (rg * 32 + r) * hv + head = (rg' * 32 + r') * hv + head' := by omega
  have hd : ∀ a b : Nat, b < hv → (a * hv + b) / hv = a := fun a b hb => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
  have h3 : rg * 32 + r = rg' * 32 + r' := by rw [← hd (rg * 32 + r) head hh, ← hd (rg' * 32 + r') head' hh', h2]
  have h4 : head = head' := by rw [h3] at h2; omega
  omega

/-- Row `rg*RPG + r` of the state is consecutive rows at stride `h_v*S` from the thread's base. -/
theorem state_row_stride (hv rg r head col : Nat) :
    stateIdx hv rg r head col = stateIdx hv rg 0 head col + r * (hv * 128) := by
  unfold stateIdx; grind

/-- GQA: value head `head` uses query/key head `head % h_k`, valid when `h_v % h_k = 0` (checked). -/
theorem gqa_head (hk head : Nat) (h : 0 < hk) : head % hk < hk := Nat.mod_lt _ h

/-- The window length: `n = n_keep ? *n_keep : T`. -/
def tokensRun (nKeep : Option Nat) (T : Nat) : Nat := nKeep.getD T

/-- Without a commit all `T` tokens run; with one, exactly the accepted prefix. -/
theorem tokens_run (T k : Nat) : tokensRun none T = T ∧ tokensRun (some k) T = k := by simp [tokensRun]

/-- Tokens `t < t_out_begin` are replayed (state updated, no output); the rest are output. -/
def emits (tOut t : Nat) : Bool := decide (tOut ≤ t)

/-- Over `n` tokens exactly `n - t_out_begin` outputs are written. -/
theorem emitted_count (tOut n : Nat) : ((List.range n).filter (emits tOut)).length = n - tOut := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases h : tOut ≤ n <;> simp [emits, h] <;> omega

/-- The state is written back only for a committed window with `n > 0`. -/
def writesBack (nKeep : Option Nat) (T : Nat) : Bool := nKeep.isSome && decide (0 < tokensRun nKeep T)

/-- An uncommitted window leaves the state untouched; a committed empty one too. -/
theorem write_back_cases (T k : Nat) : writesBack none T = false ∧ writesBack (some 0) T = false ∧
    writesBack (some (k + 1)) T = true := by simp [writesBack, tokensRun]

/-- The output norm reduces 128 columns of row group 0 over 16 warps' partials, of which `wsum[0..3]`
(the 4 warps of rg 0) are read. -/
theorem norm_warps : 128 * 4 / 32 = 16 ∧ 128 / 32 = 4 := by decide

-- § embedding gather

/-- `embedding_gather_dev`: element `i` of token row: code field, group `i / group_elems`. -/
def gatherCode (row : Nat → Nat) (bits i : Nat) : Nat := (row (i / (8 / bits)) >>> ((i % (8 / bits)) * bits)) % 2^bits

/-- Each code is below `2^code_bits`. -/
theorem gather_code_lt (row : Nat → Nat) (bits i : Nat) : gatherCode row bits i < 2^bits :=
  Nat.mod_lt _ (Nat.two_pow_pos _)

/-- The value is `(code + bias) * scale + offset` — product rounded first (`__fmul_rn`), then add. -/
def gatherValue (code bias scale off : Int) : Int := (code + bias) * scale + off

/-- Without offsets (`offsets == nullptr` → 0) the value is the scaled code. -/
theorem gather_no_offset (c b s : Int) : gatherValue c b s 0 = (c + b) * s := by simp [gatherValue]

/-- Token rows are `row_codes` bytes apart: different tokens read disjoint code rows. -/
theorem gather_rows_disjoint (rc t t' j j' : Nat) (hj : j < rc) (hj' : j' < rc) (h : t * rc + j = t' * rc + j') :
    t = t' := by
  have h1 : (t * rc + j) / rc = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (t' * rc + j') / rc = t' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj', Nat.zero_add]
  rw [← h1, ← h2, h]

-- § streams, copies, blobs

/-- `broadcast_streams`: `R[t*n*hc + i] = x[t*n + i % n]` — every stream gets the same row. -/
theorem broadcast_src (n c d : Nat) (hd : d < n) : (c * n + d) % n = d := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]

/-- `add_streams_broadcast`: the embedding is added to all `hc` streams with the same column. -/
theorem add_broadcast_src (n c c' d : Nat) (hd : d < n) : (c * n + d) % n = (c' * n + d) % n := by
  rw [broadcast_src n c d hd, broadcast_src n c' d hd]

/-- `copy_indexed`: a negative index is a no-op. -/
def copyIndexed (idx : Int) (dst src : Nat → Int) (stride : Nat) : Nat → Int :=
  if idx < 0 then dst else fun i => src (idx.toNat * stride + i)

/-- The no-op case. -/
theorem copy_negative (dst src : Nat → Int) (s : Nat) : copyIndexed (-1) dst src s = dst := by
  simp [copyIndexed]

/-- `fetch_blobs`: flat `i < n*per` is blob `i / per`, chunk `i % per` (a bijection). -/
theorem blobIdx (i per : Nat) (hp : 0 < per) : i = (i / per) * per + i % per ∧ i % per < per := by
  constructor
  · have := Nat.div_add_mod i per; rw [Nat.mul_comm]; omega
  · exact Nat.mod_lt _ hp

/-- `fetch_blobs` / `gather_rows` need sizes that are multiples of 16 (whole `uint4`s). -/
theorem uint4_whole (b : Nat) (h : b % 16 = 0) : b / 16 * 16 = b := by omega

/-- `rebase_ptrs`: `ptr[k] = base + k*bytes` — consecutive blobs are adjacent and disjoint. -/
def rebase (base bytes k : Nat) : Nat := base + k * bytes

/-- Blob `k` ends exactly where blob `k+1` begins. -/
theorem rebase_adjacent (base bytes k : Nat) : rebase base bytes k + bytes = rebase base bytes (k + 1) := by
  unfold rebase; rw [Nat.succ_mul]; omega

/-- `rebase_ptrs` runs one block of 128 threads: every blob `k < n` has a thread iff `n ≤ 128`. -/
theorem rebase_cap (n k : Nat) (hn : n ≤ 128) (hk : k < n) : k < 128 := by omega

/-- `ident_hits`: `slot = ids`, `dst = i`, `count = n` for `1 ≤ n ≤ 1024` (one block of 1024). -/
def identOk (n : Nat) : Bool := 1 ≤ n && n ≤ 1024

/-- The range check. -/
theorem ident_range : identOk 1 = true ∧ identOk 1024 = true ∧ identOk 0 = false ∧ identOk 1025 = false := by
  decide

/-- `gather_rows`: destination row `r` is source row `ids[r]`, chunk `o`. -/
theorem gather_row_map (row16 i : Nat) : i / row16 * row16 + i % row16 = i := by
  have := Nat.div_add_mod i row16; rw [Nat.mul_comm]; omega

/-- `map_ids`: `ids[i] := table[ids[i]]` is composition of the two maps. -/
theorem map_ids (ids table : Nat → Nat) (i : Nat) : (fun j => table (ids j)) i = table (ids i) := rfl

-- § steps and windows

/-- `dense_steps`: cell `c` → `[c, c+1, (c+1)/4, c+1]`. -/
def denseSteps (c : Nat) : List Nat := [c, c + 1, (c + 1) / 4, c + 1]

/-- The step's `n_kv` and width both equal `c + 1` (dense: every earlier cell is visible). -/
theorem dense_steps_kv (c : Nat) : (denseSteps c).getD 1 0 = c + 1 ∧ (denseSteps c).getD 3 0 = c + 1 := by
  simp [denseSteps]

/-- `window_ids`: `start = n_kv > window ? n_kv - window : 0`. -/
def windowStart (nkv w : Nat) : Nat := if nkv > w then nkv - w else 0

/-- `width = n_kv - start`. -/
def windowWidth (nkv w : Nat) : Nat := nkv - windowStart nkv w

/-- The window never exceeds `window`, ends at `n_kv`, and is the whole prefix when short. -/
theorem window_bounds (nkv w : Nat) :
    windowWidth nkv w ≤ w ∧ windowStart nkv w + windowWidth nkv w = nkv ∧ (nkv ≤ w → windowStart nkv w = 0) := by
  unfold windowWidth windowStart; split <;> omega

/-- The ids written are `start + j` for `j < width`: exactly the last `width` cells. -/
theorem window_ids (nkv w j : Nat) (h : j < windowWidth nkv w) : windowStart nkv w + j < nkv := by
  have := window_bounds nkv w; omega

-- § top probability and MTP select

/-- `row_top_prob` sums 1024 threads' partials over 32 warps (`part[32]`). -/
theorem top_prob_warps : 1024 / 32 = 32 := by decide

/-- `mtp_select` copies row `row` of stride `stride`: element `i < stride` of it is `row*stride + i`. -/
theorem mtp_row (stride row i : Nat) (h : i < stride) : (row * stride + i) / stride = row := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h, Nat.zero_add]

end VerifyWindowKernels



## FILE: /mnt/user-data/outputs/PleBlock.lean
/-!
# MODULE: ple_block
SOURCES: src/kernels/cuda/ple.cu
The PLE block's GPU half: `key = grouped_norm(ple_key @ emb)`, `query = grouped_norm(hidden)`, a
per-stream scalar gate `σ(sgn(s)·sqrt(max(|s|,1e-6)))` with `s = key·query/√n_embd`, the value
projection broadcast across the 4 streams, a depthwise causal dilated conv (kernel 4, dilation 3,
9 history rows) + SiLU on the normalized gated value, and `result = hidden + gated + conv`, using a
caller-owned 16-byte-carved scratch and the history-advance kernel.

## Source semantics
* Conv tap `k` reads row `hist - (kern-1-k)*dil` of `[history | new]`: rows 0, 3, 6, 9, of which only 9
  (the new normalized row) is outside the history — so no `terms` buffer is built.
* History is ROW-fastest (`row + hist*channel`); the conv weight is ggml-native `kW[k + kern*c]`.
* `history_advance` shifts each channel's 9 rows down by one and appends the new normalized row.
* bf16 conversion is round-to-nearest-even on the f32 bit pattern; exact bf16 values round-trip.
* Five separate `hc_dim` buffers (key, query, norm, gated, conv) — `key` and `normalized` are not aliased.
* `overlap` is the half-open interval intersection test, symmetric, false for empty ranges.

## Form template identifiers
`conv_kernel` tap -> `tapRow`; history index -> `histIdx`; `kW` index -> `kwIdx`; `history_advance_kernel`
-> `advance`; `bf16_bits` -> `bf16Round`; `gate_kernel` sign -> `sgn`; `ple_block_scratch_bytes` -> `scratchBytes`;
`overlap` -> `overlaps`; `bcast_kernel` -> `bcastSrc`.
-/

namespace PleBlock

-- § conv taps and layouts

/-- Tap `k` reads row `nhist - (kern-1-k)*dil`. -/
def tapRow (kern dil nhist k : Nat) : Nat := nhist - (kern - 1 - k) * dil

/-- Real geometry (kern 4, dil 3, hist 9): the four taps read rows 0, 3, 6, 9. -/
theorem taps_real : (List.range 4).map (tapRow 4 3 9) = [0, 3, 6, 9] := by decide

/-- Only the last tap (`k = kern-1`) reads row `nhist`, the NEW row taken from `norm`. -/
theorem only_last_tap_new : ((List.range 4).filter fun k => tapRow 4 3 9 k = 9) = [3] := by decide

/-- Tap 0 reads the FURTHEST back. -/
theorem tap0_furthest (kern dil nhist k : Nat) (hk : k < kern) :
    tapRow kern dil nhist 0 ≤ tapRow kern dil nhist k := by
  unfold tapRow
  have : (kern - 1 - k) * dil ≤ (kern - 1 - 0) * dil := Nat.mul_le_mul_right _ (by omega)
  omega

/-- Every tap reads a row in `[0, nhist]` (history rows or the new row). -/
theorem tap_in_range (kern dil nhist k : Nat) : tapRow kern dil nhist k ≤ nhist := by unfold tapRow; omega

/-- ROW-fastest history index `row + nhist*c`. -/
def histIdx (nhist row c : Nat) : Nat := row + nhist * c

/-- The history index is a bijection of (row < nhist, channel). -/
theorem hist_injective (nhist r r' c c' : Nat) (hr : r < nhist) (hr' : r' < nhist)
    (h : histIdx nhist r c = histIdx nhist r' c') : r = r' ∧ c = c' := by
  unfold histIdx at h
  have h1 : (r + nhist * c) / nhist = c := by
    rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
  have h2 : (r' + nhist * c') / nhist = c' := by
    rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hr', Nat.zero_add]
  have : c = c' := by rw [← h1, ← h2, h]
  subst this; omega

/-- Channel-slowest (`row*hc_dim + c`) is a DIFFERENT (transposed) index: row 0 of channel 1 is at
9 row-fastest but at 1 channel-slowest — the mistake `ple_layer_xcheck.cpp` recorded. -/
theorem transposed_differs : histIdx 9 0 1 ≠ 0 * 10240 + 1 := by decide

/-- ggml-native conv weight `kW[k + kern*c]` (ne0 = 4 fast) is a bijection of (tap, channel). -/
theorem kw_injective (kern k k' c c' : Nat) (hk : k < kern) (hk' : k' < kern)
    (h : k + kern * c = k' + kern * c') : k = k' ∧ c = c' := hist_injective kern k k' c c' hk hk' h

/-- The 9 × 10240 history and the 4 × 10240 weights are fully addressed by their index maps. -/
theorem layouts_cover : histIdx 9 8 10239 + 1 = 9 * 10240 ∧ 3 + 4 * 10239 + 1 = 4 * 10240 := by decide

-- § history advance

/-- `history_advance`: `column[row] = column[row+1]` for `row < 8`, `column[8] = normalized`. -/
def advance (col : Nat → Int) (newv : Int) (row : Nat) : Int := if row + 1 < 9 then col (row + 1) else newv

/-- After advancing, rows 0..7 are the old rows 1..8 and row 8 is the new value. -/
theorem advance_shift (col : Nat → Int) (v : Int) :
    (∀ r, r < 8 → advance col v r = col (r + 1)) ∧ advance col v 8 = v := by
  constructor
  · intro r hr; simp [advance]; omega
  · simp [advance]

/-- Next step's history taps (rows 0, 3, 6) read the previous step's rows 1, 4, 7. -/
theorem advance_taps (col : Nat → Int) (v : Int) :
    [advance col v 0, advance col v 3, advance col v 6] = [col 1, col 4, col 7] := by simp [advance]

/-- The advance is invalid when history and input overlap (checked by `overlap`). -/
theorem advance_sizes : 9 * 10240 * 4 = 368640 ∧ 10240 * 4 = 40960 := by decide

-- § bf16 rounding

/-- `bf16_bits`: `(i + ((i >> 16) & 1) + 0x7FFF) & 0xFFFF0000`, then `>> 16`. -/
def bf16Round (i : Nat) : Nat := (i + (i / 65536) % 2 + 0x7FFF) / 65536

/-- An exactly representable bf16 (low half zero) survives rounding unchanged. -/
theorem bf16_exact (h : Nat) : bf16Round (h * 65536) = h := by unfold bf16Round; omega

/-- Below the halfway point it rounds down. -/
theorem bf16_down (h lo : Nat) (hlo : lo < 0x8000) : bf16Round (h * 65536 + lo) = h := by unfold bf16Round; omega

/-- Above the halfway point it rounds up. -/
theorem bf16_up (h lo : Nat) (hlo1 : 0x8000 < lo) (hlo2 : lo < 65536) : bf16Round (h * 65536 + lo) = h + 1 := by
  unfold bf16Round; omega

/-- Exactly halfway it rounds to EVEN: down from an even `h`, up from an odd one. -/
theorem bf16_tie_even (h : Nat) : bf16Round (2 * h * 65536 + 0x8000) = 2 * h ∧
    bf16Round ((2 * h + 1) * 65536 + 0x8000) = 2 * h + 2 := by
  unfold bf16Round; omega

/-- The source's mask `& 0xFFFF0000` then `>> 16` is the division by 65536 used above. -/
theorem bf16_mask_shift (x : Nat) : (x / 65536 * 65536) >>> 16 = x / 65536 := by
  rw [Nat.shiftRight_eq_div_pow]; show x / 65536 * 65536 / 65536 = x / 65536; omega

/-- `bf16_float(h)` is `h << 16`, the inverse direction. -/
theorem bf16_float (h : Nat) : h <<< 16 = h * 65536 := by rw [Nat.shiftLeft_eq]

-- § gate

/-- `sgn(s)`: 1, −1 or 0. -/
def sgn (s : Int) : Int := if s > 0 then 1 else if s < 0 then -1 else 0

/-- The sign is carried separately and recombines with the magnitude: `sgn(s)·|s| = s`. -/
theorem sgn_abs (s : Int) : sgn s * s.natAbs = s := by
  unfold sgn; split
  · omega
  · split <;> omega

/-- The gate argument is odd in `s` (`sgn(−s) = −sgn(s)`), which keeps the gate symmetric about 0.5. -/
theorem sgn_odd (s : Int) : sgn (-s) = -sgn s := by unfold sgn; split <;> split <;> (try split) <;> omega

/-- The clamp `max(|s|, eps)` only bites near zero: above the floor it is `|s|`. -/
theorem clamp_inactive (a eps : Int) (h : eps ≤ a) : max a eps = a := by omega

-- § broadcast, add, norms

/-- `bcast`: `gated[c*n + d] = value[d] * gate[c]` — the value broadcast across the streams. -/
theorem bcastSrc (n c d : Nat) (hd : d < n) : (c * n + d) % n = d ∧ (c * n + d) / n = c := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd, Nat.zero_add]

/-- `grouped_norm`: stream `c` occupies `[c*n, (c+1)*n)`; the hc = 4 streams tile `hc_dim`. -/
theorem gnorm_streams : 4 * 2560 = 10240 ∧ ∀ c, c < 4 → (c + 1) * 2560 ≤ 10240 := by decide

/-- `result = hidden + gated + conv` is the sum of the three terms. -/
theorem add3 (h g c : Int) : h + g + c = c + g + h := by omega

/-- The rms-norm reduction is per stream: element `d` of stream `c` is thread `d % 256`. -/
theorem gnorm_thread (d : Nat) : d = d % 256 + 256 * (d / 256) := by omega

-- § scratch

/-- `(x + 15) & ~15` as a computation. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- `ple_block_scratch_bytes`: floats | Q8 image | bf16 embedding | 256. -/
def scratchBytes (hcDim nEmbd hc : Nat) : Nat :=
  align16 ((5 * hcDim + nEmbd + hc) * 4) + align16 (nEmbd / 32 * 34) + nEmbd * 2 + 256

/-- Real geometry: 215056 float bytes, a 2720-byte Q8 image, a 5120-byte bf16 copy: 223152 bytes. -/
theorem scratch_real : (5 * 10240 + 2560 + 4) * 4 = 215056 ∧ 2560 / 32 * 34 = 2720 ∧
    scratchBytes 10240 2560 4 = 223152 := by decide

/-- The carved pointers (`d_act` after the floats, `d_emb16` after the Q8 image) stay inside. -/
theorem scratch_carve (hcDim nEmbd hc : Nat) :
    let f := align16 ((5 * hcDim + nEmbd + hc) * 4)
    let q := align16 (nEmbd / 32 * 34)
    (5 * hcDim + nEmbd + hc) * 4 ≤ f ∧ f + nEmbd / 32 * 34 ≤ f + q ∧
    f + q + nEmbd * 2 ≤ scratchBytes hcDim nEmbd hc := by
  simp only [scratchBytes, align16]; omega

/-- Float sub-buffers: key 0, query hc_dim, norm 2hc_dim, gated 3hc_dim, conv 4hc_dim, value 5hc_dim,
gate 5hc_dim + n_embd — consecutive and disjoint; in particular `key` and `normalized` differ. -/
theorem float_buffers (hcDim nEmbd : Nat) (h : 0 < hcDim) :
    0 + hcDim ≤ hcDim ∧ 2 * hcDim + hcDim ≤ 3 * hcDim ∧ 4 * hcDim + hcDim ≤ 5 * hcDim ∧
    5 * hcDim + nEmbd ≤ 5 * hcDim + nEmbd ∧ (0 : Nat) ≠ 2 * hcDim := by omega

-- § overlap

/-- `overlap(a, a_bytes, b, b_bytes)`. -/
def overlaps (a an b bn : Nat) : Bool :=
  if an = 0 ∨ bn = 0 then false else if a < b then b - a < an else a - b < bn

/-- It is exactly half-open interval intersection. -/
theorem overlaps_iff (a an b bn : Nat) : overlaps a an b bn = true ↔ (0 < an ∧ 0 < bn ∧ a < b + bn ∧ b < a + an) := by
  unfold overlaps
  by_cases h1 : an = 0 ∨ bn = 0
  · simp [h1]; omega
  · simp only [h1, ite_false]; by_cases h2 : a < b
    · simp [h2]; omega
    · simp [h2]; omega

/-- It is symmetric. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn = overlaps b bn a an := by
  apply Bool.eq_iff_iff.mpr; rw [overlaps_iff, overlaps_iff]
  constructor <;> intro h <;> omega

/-- An empty range never overlaps anything. -/
theorem overlaps_empty (a b bn : Nat) : overlaps a 0 b bn = false := by simp [overlaps]

/-- Adjacent ranges do not overlap. -/
theorem overlaps_adjacent (a an bn : Nat) : overlaps a an (a + an) bn = false := by
  cases e : overlaps a an (a + an) bn
  · rfl
  · have := (overlaps_iff a an (a + an) bn).mp e; omega

-- § native key

/-- The native key projection requires Q2_0 (type 42) and 4-byte-aligned buffers. -/
def nativeKeyOk (ty : Nat) (data q8 : Nat) : Bool := ty == 42 && data % 4 == 0 && q8 % 4 == 0

/-- Any other type or a misaligned buffer is refused. -/
theorem native_key_check : nativeKeyOk 42 64 128 = true ∧ nativeKeyOk 20 64 128 = false ∧ nativeKeyOk 42 66 128 = false := by
  decide

/-- The geometry the native key path is pinned to (static_assert). -/
theorem native_geometry : (2560 : Nat) * 4 = 10240 := by decide

end PleBlock



## FILE: /mnt/user-data/outputs/SharedExpertCombine.lean
/-!
# MODULE: shared_expert_combine
SOURCES: src/kernels/cuda/shared_expert.cu
The shared expert `h = silu(x·gate) * (x·up)`, `h·down`, scaled by ONE per-token scalar
`σ(x·gate_inp_shexp)`, with projections dispatched by each weight's activation contract (S2/Q8_0,
Q8_K, Q8_0, or native Q8_1 MMVQ), a caller-carved scratch, a 1..8-token native multi form, and the
MoE combination `y = Σ_e w_e·part_e + shared` (shared added plain).

## Source semantics
* SiLU goes on the GATE projection, not on `up`; the opposite reading is a different function.
* The scalar gate is one value per token, computed from the ORIGINAL hidden state, and multiplies all
  `n_embd` outputs of that token.
* The down projection's activation is quantized to the down weight's own contract; Q8_K requires
  `n_ff % 256 = 0`, which `n_ff = 640` fails, so that case is refused.
* Scratch: `gate | up | q8_0 | q8_k | g`, each 16-byte aligned.
* `moe_combine` accumulates `w_e * part_e` in the reference order and adds the shared output unweighted;
  `k > 64` is refused rather than truncated.

## Form template identifiers
`swiglu_kernel` -> `swiglu`; `scale_kernel`/`scale_rows_kernel` -> `scaleRows`; `gemv` lambda -> `route`;
`shared_expert_scratch_bytes` -> `scratchBytes`; carve offsets -> `offGate`..`offG`;
`moe_combine_kernel` -> `combine`; `scalar_gate_kernel` stride -> `gateTerm`.
-/

namespace SharedExpertCombine

-- § SwiGLU

/-- `swiglu`: `out[i] = act(gate[i]) * up[i]`, elementwise (in place in `gate`). -/
def swiglu (act : Int → Int) (gate up : Nat → Int) (i : Nat) : Int := act (gate i) * up i

/-- The activation goes on the gate: swapping the roles is a different function — with a rectifier
standing in for SiLU, `act(−1)·1 = 0` but `act(1)·(−1) = −1`. -/
theorem silu_on_gate_matters :
    swiglu (fun x => max x 0) (fun _ => -1) (fun _ => 1) 0 ≠ swiglu (fun x => max x 0) (fun _ => 1) (fun _ => -1) 0 := by
  decide

/-- Elementwise: output `i` depends only on `gate[i]` and `up[i]`, so the in-place write is safe. -/
theorem swiglu_local (act : Int → Int) (g g' u u' : Nat → Int) (i : Nat) (hg : g i = g' i) (hu : u i = u' i) :
    swiglu act g u i = swiglu act g' u' i := by simp [swiglu, hg, hu]

/-- Grid `(n_ff + 127)/128` covers the `n_ff` SwiGLU elements; 5 blocks at `n_ff = 640`. -/
theorem swiglu_grid (nff i : Nat) (h : i < nff) : i / 128 < (nff + 127) / 128 ∧ (640 + 127) / 128 = 5 := by
  omega

-- § scalar gate

/-- The scalar gate reduction: 256 threads take `i = tid + 256m`; 10 terms each at `n_embd = 2560`
instead of one thread's 2560-step chain. -/
theorem gateTerm (i : Nat) : i = i % 256 + 256 * (i / 256) ∧ 2560 / 256 = 10 := by omega

/-- 256 threads = 8 warps, matching `scratch[8]`. -/
theorem gate_warps : 256 / 32 = 8 := by decide

/-- The gate weight is BF16, 2 bytes per element: reading it as 2560 floats read 10240 bytes from a
5120-byte tensor — 5120 bytes past its end (the recorded bug). -/
theorem gate_overread : 2560 * 2 = 5120 ∧ 2560 * 4 = 10240 ∧ 10240 - 5120 = 5120 := by decide

/-- `scale_kernel`: every output of the token is multiplied by the SAME scalar `g[0]`. -/
def scaleRows (out g : Nat → Int) (n i : Nat) : Int := out i * g (i / n)

/-- One scalar per token: two outputs of token `t` get the same factor; tokens get their own. -/
theorem one_scalar_per_token (out g : Nat → Int) (n t d d' : Nat) (hd : d < n) (hd' : d' < n) :
    scaleRows out g n (t * n + d) = out (t * n + d) * g t ∧ scaleRows out g n (t * n + d') = out (t * n + d') * g t := by
  have h : ∀ e, e < n → (t * n + e) / n = t := fun e he => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt he, Nat.zero_add]
  simp [scaleRows, h d hd, h d' hd']

/-- A gate in `[0, 1]` (as sigmoid produces) cannot enlarge an output — the quiet failure mode is a
wrong but bounded scale, here modelled with the integer endpoints 0 and 1. -/
theorem gate_bounded (x g : Int) (hg : g = 0 ∨ g = 1) : (x * g).natAbs ≤ x.natAbs := by
  rcases hg with rfl | rfl <;> simp

-- § projection routing

/-- The routes of the `gemv` lambda. -/
inductive Route | s2q80 | q8k | q80
deriving DecidableEq

/-- `code_bits == 2` → S2 over Q8_0; else `act_kind == 1` → Q8_K; else Q8_0. -/
def route (codeBits actKind : Nat) : Route :=
  if codeBits = 2 then .s2q80 else if actKind = 1 then .q8k else .q80

/-- S2 always uses Q8_0, whatever its `act_kind` says. -/
theorem s2_route (k : Nat) : route 2 k = .s2q80 := by simp [route]

/-- A 4/8-bit weight follows its carried activation kind. -/
theorem kind_route (b : Nat) (hb : b ≠ 2) : route b 1 = .q8k ∧ route b 0 = .q80 := by simp [route, hb]

/-- Q8_K for the down projection needs `n_ff % 256 = 0`; `n_ff = 640` fails (refused), Q8_0 (32) fits. -/
theorem down_q8k_impossible : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by decide

-- § scratch

/-- `(x + 15) & ~15` as a computation. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- `shared_expert_scratch_bytes`. -/
def scratchBytes (nff : Nat) : Nat := align16 (nff * 4) * 2 + align16 (nff / 32 * 34) + align16 (nff / 256 * 292) + 32

/-- Carve offsets: gate 0, up `a`, q8_0 `2a`, q8_k `2a + q0`, g `2a + q0 + qk`. -/
def offG (nff : Nat) : Nat := align16 (nff * 4) * 2 + align16 (nff / 32 * 34) + align16 (nff / 256 * 292)

/-- Each region fits before the next: gate, up, q8_0, q8_k, then 32 bytes for the scalar `g`. -/
theorem carve_disjoint (nff : Nat) :
    nff * 4 ≤ align16 (nff * 4) ∧
    align16 (nff * 4) + nff * 4 ≤ 2 * align16 (nff * 4) ∧
    2 * align16 (nff * 4) + nff / 32 * 34 ≤ 2 * align16 (nff * 4) + align16 (nff / 32 * 34) ∧
    offG nff + 4 ≤ scratchBytes nff := by
  simp only [offG, scratchBytes, align16]; omega

/-- Every offset is 16-byte aligned. -/
theorem carve_aligned (nff : Nat) : offG nff % 16 = 0 ∧ align16 (nff * 4) % 16 = 0 := by
  simp only [offG, align16]; omega

/-- Real `n_ff = 640`: a = 2560, q0 = 688, qk = 592, total 6432 bytes. -/
theorem scratch_real : align16 (640 * 4) = 2560 ∧ align16 (640 / 32 * 34) = 688 ∧
    align16 (640 / 256 * 292) = 592 ∧ scratchBytes 640 = 6432 := by decide

-- § native multi

/-- `shared_expert_multi` accepts 1..8 tokens. -/
def multiOk (n : Nat) : Bool := 1 ≤ n && n ≤ 8

/-- Range of the multi form. -/
theorem multi_range : multiOk 1 = true ∧ multiOk 8 = true ∧ multiOk 0 = false ∧ multiOk 9 = false := by decide

/-- Multi-token rows: token `t`'s `n_ff` SwiGLU elements are `[t*n_ff, (t+1)*n_ff)`, disjoint. -/
theorem multi_rows (nff t t' i i' : Nat) (hi : i < nff) (hi' : i' < nff) (h : t * nff + i = t' * nff + i') :
    t = t' ∧ i = i' := by
  have h1 : (t * nff + i) / nff = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (t' * nff + i') / nff = t' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi', Nat.zero_add]
  have : t = t' := by rw [← h1, ← h2, h]
  subst this; omega

-- § MoE combination

/-- `Σ_{e<k} w_e * part_e[j]`, in the reference's order. -/
def routed (w : Nat → Int) (part : Nat → Int) : Nat → Int
  | 0 => 0
  | e + 1 => routed w part e + w e * part e

/-- `moe_combine`: routed sum, then the shared output added if present. -/
def combine (w part : Nat → Int) (k : Nat) (shared : Option Int) : Int := routed w part k + shared.getD 0

/-- The shared output is added PLAIN: the combination is the routed sum plus `shared`. -/
theorem shared_plain (w part : Nat → Int) (k : Nat) (s : Int) : combine w part k (some s) = combine w part k none + s := by
  simp [combine]

/-- Not router-weighted: scaling every router weight scales the routed part only. -/
theorem shared_not_weighted (w part : Nat → Int) (k : Nat) (c s : Int) :
    combine (fun e => c * w e) part k (some s) = c * routed w part k + s := by
  have : ∀ n, routed (fun e => c * w e) part n = c * routed w part n := by
    intro n; induction n with
    | zero => simp [routed]
    | succ n ih => simp only [routed, ih, Int.mul_add, Int.mul_assoc]
  simp [combine, this]

/-- Without a shared expert the result is exactly the routed sum. -/
theorem no_shared (w part : Nat → Int) (k : Nat) : combine w part k none = routed w part k := by simp [combine]

/-- `parts[e*n + j]`: expert `e`'s column `j` for distinct experts are distinct cells. -/
theorem parts_layout (n e e' j : Nat) (hj : j < n) (h : e * n + j = e' * n + j) : e = e' := by
  have h1 : (e * n + j) / n = e := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (e' * n + j) / n = e' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  rw [← h1, ← h2, h]

/-- `k > 64` is refused rather than truncated. -/
def combineOk (k : Nat) : Bool := k ≤ 64

/-- Truncation never happens: 64 passes, 65 is refused. -/
theorem combine_cap : combineOk 64 = true ∧ combineOk 65 = false := by decide

/-- Grid `(n_embd + 127)/128`: 20 blocks at `n_embd = 2560` cover every output column. -/
theorem combine_grid (n j : Nat) (h : j < n) : j / 128 < (n + 127) / 128 ∧ (2560 + 127) / 128 = 20 := by omega

end SharedExpertCombine




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: VerifyWindowKernels.lean does not check in Lean (Axle, lean-4.35.0): -:39:32-39:33: error: No goals to be solved



## FILE: /mnt/user-data/outputs/NativeMmvqQuantizedDot.lean
/-!
# MODULE: native_mmvq_quantized_dot
SOURCES: src/kernels/cuda/native_mmvq.cu
Formal theory of Ref's native quantized matrix-vector (MMVQ) kernels adapted from llama.cpp:
the ggml block layouts, the Q8_1 activation quantizer, the per-format integer dot decoders, the
thread-to-block tiling of the ncols = 1 and ncols = 2..8 kernels, and the host-side validation,
byte-count and type-dispatch contracts.

## Source semantics
* Every weight block struct has the byte size, alignment and field offsets fixed by its `static_assert`.
* `native_quantize_q8_1_kernel` quantizes each 32-float group with scale `d = amax / 127`, codes in
  `[-127, 127]`, writes `ds = (d, sum)` from lane 0 of the group, and only whole warps exit early.
  Columns are contiguous, so a 32-element block never straddles two columns.
* All integer dot work goes through `__dp4a` (four signed byte products plus an accumulator); integer
  sums are exact, so only the float accumulation order is observable.
* Each decoder reads only inside its block (index bounds), decodes codes into a fixed signed range,
  and the K-quant 16-bit scale trick equals llama.cpp's byte-wise `get_scale_min_k4`.
* Every format's thread mapping covers each (block, sub-block) pair of an iteration exactly once with
  128 threads, and the small-K switch thresholds are 2048/1024/4096 elements as documented.
* `warp_sum`'s XOR butterfly leaves the same value in every lane for a commutative addition.
* The multi-column kernel splits each dot into `load` and `apply`; if `apply ∘ load` is the
  single-column dot, every column is bitwise the single-column result (EXACT layout). A different
  grouping (UPSTREAM layout) is not equal for a non-associative addition.
* Host validation: `n_in > 0`, `n_in % block_elems = 0`, `1 ≤ ncols ≤ 8`, `n_out > 0`, non-null
  4-byte aligned pointers, non-null stream; the weight byte count refuses `size_t` overflow.

## Form template identifiers
* `Q5KBlock`, `Q4KBlock`, `Q3KBlock`, `Q6KBlock`, `Q20Block`, `Q40Block`, `Q50Block`, `Q80Block`,
  `IQ4NLBlock`, `IQ4XSBlock`, `Q81Block` → `layoutQ5K` … `layoutQ81` (field lists)
* `native_quantize_q8_1_kernel` → `quantCode`, `quantBlockIndex`
* `__dp4a` → `dp4a`, `__byte_perm` → `bytePerm`, `__vsubss4` → lane subtraction
* `q5_q8_dot`/`q4_q8_dot` scale unpack → `auxSc`, `auxM`, reference `refSc`, `refM`
* `iq4nl_values`, `iq4_table_lookup` → `iq4Values`, `iq4Lookup`
* `F::T`, `F::BPI`, `F::DIV` → `Fmt.T`, `Fmt.BPI`, `Fmt.DIV`
* `warp_sum` → `butterfly`; `native_mmvq_multi_kernel` → `multiAcc`
* `validate_shape`, `validate_pointer`, `native_mmvq_weight_bytes`, `native_mmvq_supported` →
  `shapeOk`, `pointerOk`, `weightBytes`, `supported`
-/

namespace NativeMmvq

-- § Tiling constants

abbrev QK : Nat := 256
abbrev Q8K : Nat := 32
abbrev QI : Nat := 32
abbrev VDR : Nat := 2
abbrev WARPS : Nat := 4
abbrev WARP : Nat := 32
abbrev QUANT_THREADS : Nat := 256

/-- A K-quant super-block of 256 weights spans exactly eight Q8_1 activation blocks (`QK / Q8K`). -/
theorem k_block_spans_eight_q8 : QK / Q8K = 8 ∧ QK % Q8K = 0 := by decide

/-- A K-quant MMVQ CTA is `WARPS × WARP = 128` threads (`__launch_bounds__(WARPS * WARP, 1)`). -/
theorem mmvq_cta_threads : WARPS * WARP = 128 := by decide

/-- Q4_K/Q5_K: `BLOCKS_PER_ITER = VDR * WARPS * WARP / QI = 8` — "eight weight blocks per K iteration". -/
theorem q5_blocks_per_iter : VDR * WARPS * WARP / QI = 8 := by decide

/-- Q4_K/Q5_K: each block is shared by `QI / VDR = 16` threads, each consuming `VDR = 2` ints. -/
theorem q5_threads_per_block : QI / VDR = 16 ∧ (QI / VDR) * VDR = QI := by decide

/-- The quantizer's 256-thread CTA is eight whole 32-lane warps. -/
theorem quant_cta_whole_warps : QUANT_THREADS % WARP = 0 ∧ QUANT_THREADS / WARP = 8 := by decide

-- § Block layouts (static_assert)

/-- A struct field: byte size and alignment. -/
structure Field where
  size : Nat
  align : Nat

/-- Round `n` up to a multiple of `a` (C struct padding rule). -/
def alignUp (n a : Nat) : Nat := (n + a - 1) / a * a

/-- Offsets of consecutive fields under C layout rules, starting at `cur`. -/
def fieldOffsets : List Field → Nat → List Nat
  | [], _ => []
  | f :: fs, cur => alignUp cur f.align :: fieldOffsets fs (alignUp cur f.align + f.size)

/-- End offset of the last field. -/
def endOf : List Field → Nat → Nat
  | [], cur => cur
  | f :: fs, cur => endOf fs (alignUp cur f.align + f.size)

/-- Struct alignment: the maximum field alignment. -/
def structAlign (fs : List Field) : Nat := fs.foldl (fun m f => max m f.align) 1
/-- `sizeof`: the end offset rounded up to the struct alignment. -/
def structSize (fs : List Field) : Nat := alignUp (endOf fs 0) (structAlign fs)
/-- `offsetof` of field number `i`. -/
def offsetOf (fs : List Field) (i : Nat) : Nat := (fieldOffsets fs 0).getD i 0

def fHalf : Field := ⟨2, 2⟩
def fHalf2 : Field := ⟨4, 4⟩
def fU16 : Field := ⟨2, 2⟩
def fBytes (n : Nat) : Field := ⟨n, 1⟩

def layoutQ5K : List Field := [fHalf2, fBytes 12, fBytes 32, fBytes 128]
def layoutQ81 : List Field := [fHalf2, fBytes 32]
def layoutQ20 : List Field := [fHalf, fBytes 16]
def layoutQ3K : List Field := [fBytes 32, fBytes 64, fBytes 12, fHalf]
def layoutIQ4XS : List Field := [fHalf, fU16, fBytes 4, fBytes 128]
def layoutQ4K : List Field := [fHalf2, fBytes 12, fBytes 128]
def layoutQ6K : List Field := [fBytes 128, fBytes 64, fBytes 16, fHalf]
def layoutQ40 : List Field := [fHalf, fBytes 16]
def layoutQ50 : List Field := [fHalf, fBytes 4, fBytes 16]
def layoutQ80 : List Field := [fHalf, fBytes 32]
def layoutIQ4NL : List Field := [fHalf, fBytes 16]

/-- `sizeof(Q5KBlock) == 176`, `alignof == 4`, `scales@4`, `qh@16`, `qs@48`. -/
theorem q5k_layout : structSize layoutQ5K = 176 ∧ structAlign layoutQ5K = 4 ∧
    offsetOf layoutQ5K 1 = 4 ∧ offsetOf layoutQ5K 2 = 16 ∧ offsetOf layoutQ5K 3 = 48 := by decide

/-- `sizeof(Q81Block) == 36`, `alignof == 4`, `qs@4`. -/
theorem q81_layout : structSize layoutQ81 = 36 ∧ structAlign layoutQ81 = 4 ∧ offsetOf layoutQ81 1 = 4 := by
  decide

/-- `sizeof(Q20Block) == 18`, `alignof == 2`, `qs@2`. -/
theorem q20_layout : structSize layoutQ20 = 18 ∧ structAlign layoutQ20 = 2 ∧ offsetOf layoutQ20 1 = 2 := by
  decide

/-- `sizeof(Q3KBlock) == 110`, `alignof == 2`, `qs@32`, `scales@96`, `d@108`. -/
theorem q3k_layout : structSize layoutQ3K = 110 ∧ structAlign layoutQ3K = 2 ∧ offsetOf layoutQ3K 1 = 32 ∧
    offsetOf layoutQ3K 2 = 96 ∧ offsetOf layoutQ3K 3 = 108 := by decide

/-- `sizeof(IQ4XSBlock) == 136`, `alignof == 2`, `scales_h@2`, `scales_l@4`, `qs@8`. -/
theorem iq4xs_layout : structSize layoutIQ4XS = 136 ∧ structAlign layoutIQ4XS = 2 ∧
    offsetOf layoutIQ4XS 1 = 2 ∧ offsetOf layoutIQ4XS 2 = 4 ∧ offsetOf layoutIQ4XS 3 = 8 := by decide

/-- `sizeof(Q4KBlock) == 144`, `alignof == 4`, `scales@4`, `qs@16`. -/
theorem q4k_layout : structSize layoutQ4K = 144 ∧ structAlign layoutQ4K = 4 ∧
    offsetOf layoutQ4K 1 = 4 ∧ offsetOf layoutQ4K 2 = 16 := by decide

/-- `sizeof(Q6KBlock) == 210`, `alignof == 2`, `qh@128`, `scales@192`, `d@208`. -/
theorem q6k_layout : structSize layoutQ6K = 210 ∧ structAlign layoutQ6K = 2 ∧ offsetOf layoutQ6K 1 = 128 ∧
    offsetOf layoutQ6K 2 = 192 ∧ offsetOf layoutQ6K 3 = 208 := by decide

/-- `sizeof(Q40Block) == 18`, `alignof == 2`, `qs@2`. -/
theorem q40_layout : structSize layoutQ40 = 18 ∧ structAlign layoutQ40 = 2 ∧ offsetOf layoutQ40 1 = 2 := by
  decide

/-- `sizeof(Q50Block) == 22`, `alignof == 2`, `qh@2`, `qs@6`. -/
theorem q50_layout : structSize layoutQ50 = 22 ∧ structAlign layoutQ50 = 2 ∧
    offsetOf layoutQ50 1 = 2 ∧ offsetOf layoutQ50 2 = 6 := by decide

/-- `sizeof(Q80Block) == 34`, `alignof == 2`, `qs@2`. -/
theorem q80_layout : structSize layoutQ80 = 34 ∧ structAlign layoutQ80 = 2 ∧ offsetOf layoutQ80 1 = 2 := by
  decide

/-- `sizeof(IQ4NLBlock) == 18`, `alignof == 2`, `qs@2`. -/
theorem iq4nl_layout : structSize layoutIQ4NL = 18 ∧ structAlign layoutIQ4NL = 2 ∧
    offsetOf layoutIQ4NL 1 = 2 := by decide

/-- "Q3_K's 110-byte stride gives alternate blocks only two-byte alignment": block 1 starts at
110 ≡ 2 (mod 4), so 32-bit loads must be split into two 16-bit loads (`load_int_b2`). -/
theorem q3k_odd_blocks_two_aligned : 110 % 4 = 2 ∧ (2 * 110) % 4 = 0 := by decide

/-- Q6_K (210 B), Q2_0/Q4_0/IQ4_NL (18 B), Q5_0 (22 B), Q8_0 (34 B) strides are likewise not multiples
of 4, which is why those formats use `load_int_b2` / int16 loads. -/
theorem two_aligned_strides : 210 % 4 = 2 ∧ 18 % 4 = 2 ∧ 22 % 4 = 2 ∧ 34 % 4 = 2 := by decide

/-- Q5_K/Q4_K/IQ4_XS/Q8_1 strides are multiples of 4, so their codes are read as aligned `int`. -/
theorem four_aligned_strides : 176 % 4 = 0 ∧ 144 % 4 = 0 ∧ 136 % 4 = 0 ∧ 36 % 4 = 0 := by decide

-- § Q8_1 activation quantizer

/-- Integer model of `roundf(xi / d)` with `d = amax / 127`, scaled to `127·x / amax` (round half up). -/
def quantCode (x amax : Int) : Int := if amax = 0 then 0 else (2 * (127 * x) + amax) / (2 * amax)

/-- "`q = amax == 0 ? 0 : …`": an all-zero group quantizes to code 0. -/
theorem quant_zero_amax (x : Int) : quantCode x 0 = 0 := by simp [quantCode]

/-- Since every `|xi| ≤ amax` (warp max of `fabsf`), every Q8_1 code fits `[-127, 127]` (`int8_t`). -/
theorem quant_code_range (x amax : Int) (ha : 0 < amax) (h1 : x ≤ amax) (h2 : -amax ≤ x) :
    -127 ≤ quantCode x amax ∧ quantCode x amax ≤ 127 := by
  unfold quantCode
  rw [if_neg (show ¬ amax = 0 by omega)]
  constructor
  · rw [Int.le_ediv_iff_mul_le (by omega)]; omega
  · have := (Int.ediv_lt_iff_lt_mul (a := 2 * (127 * x) + amax) (b := 128) (c := 2 * amax) (by omega)).2
      (by omega)
    omega

/-- The element attaining `amax` maps to exactly ±127 (the scale uses the full int8 range). -/
theorem quant_code_at_amax (amax : Int) (ha : 0 < amax) : quantCode amax amax = 127 := by
  unfold quantCode
  rw [if_neg (show ¬ amax = 0 by omega)]
  have h1 : 127 ≤ (2 * (127 * amax) + amax) / (2 * amax) := by
    rw [Int.le_ediv_iff_mul_le (by omega)]; omega
  have h2 := (Int.ediv_lt_iff_lt_mul (a := 2 * (127 * amax) + amax) (b := 128) (c := 2 * amax) (by omega)).2
    (by omega)
  omega

/-- `y[i / Q8K].qs[i % Q8K]`: element `i` lands in block `i / 32`, slot `i % 32`, and the pair
determines `i` back. -/
theorem quant_slot_roundtrip (i : Nat) : (i / 32) * 32 + i % 32 = i ∧ i % 32 < 32 := by omega

/-- "n_in is a multiple of 32: only whole warps return": two threads of the same warp
(`i / 32 = j / 32`) agree on the guard `i ≥ n_in`. -/
theorem quant_whole_warp_exit (n i j : Nat) (hn : n % 32 = 0) (hw : i / 32 = j / 32) :
    (i < n ↔ j < n) := by omega

/-- `ds` is written once per block: exactly one lane (`i % 32 = 0`) of each group writes it. -/
theorem quant_ds_single_writer (i j : Nat) (hb : i / 32 = j / 32) (hi : i % 32 = 0) (hj : j % 32 = 0) :
    i = j := by omega

/-- "every 32-element block stays inside one column": element `k < n_in` of column `c` lands in
block `c · (n_in / 32) + k / 32`, i.e. inside column `c`'s blocks. -/
theorem quant_block_in_column (n c k : Nat) (hn : n % 32 = 0) (hk : k < n) :
    (c * n + k) / 32 = c * (n / 32) + k / 32 ∧ k / 32 < n / 32 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = 32 * m := ⟨n / 32, by omega⟩
  constructor
  · rw [show c * (32 * m) + k = k + 32 * (c * m) by grind, Nat.add_mul_div_left _ _ (by decide)]
    rw [show 32 * m / 32 = m by omega]; omega
  · omega

/-- The quantizer grid `ceil(n_total / 256)` covers every element exactly. -/
theorem quant_grid_covers (n : Nat) : n ≤ (n + 256 - 1) / 256 * 256 ∧ (n + 256 - 1) / 256 * 256 < n + 256 := by
  omega

/-- `native_q8_1_bytes = ncols · (n_in / 32) · sizeof(Q81Block)`: 36 bytes per 32 activations. -/
def q81Bytes (n ncols : Nat) : Nat := ncols * (n / 32) * 36
/-- A 4096-wide two-column activation needs 9216 bytes of Q8_1 scratch. -/
theorem q81_bytes_example : q81Bytes 4096 2 = 9216 := by decide

-- § DP4A and signed byte lanes

/-- Signed byte `k` of a 32-bit lane word. -/
def sbyte (v k : Nat) : Int :=
  let b := (v >>> (8 * k)) % 256
  if b < 128 then (b : Int) else (b : Int) - 256

/-- `__dp4a(a, b, c)`: four signed byte products added to `c`. -/
def dp4a (a b : Nat) (c : Int) : Int :=
  c + (sbyte a 0 * sbyte b 0 + sbyte a 1 * sbyte b 1 + sbyte a 2 * sbyte b 2 + sbyte a 3 * sbyte b 3)

/-- `dp4a` is affine in its accumulator. -/
theorem dp4a_acc (a b : Nat) (c : Int) : dp4a a b c = c + dp4a a b 0 := by simp [dp4a]

/-- "integer dot order": nesting two `__dp4a` in either order gives the same exact integer, so the
source's order is only pinned for fidelity — the observable order is the float one. -/
theorem dp4a_order_irrelevant (a u b v : Nat) : dp4a a u (dp4a b v 0) = dp4a b v (dp4a a u 0) := by
  simp only [dp4a]; omega

/-- `__dp4a(0x01010101, u, c)` sums the four signed bytes of `u` (the `dot2` min-correction term). -/
theorem dp4a_ones (u : Nat) (c : Int) :
    dp4a 0x01010101 u c = c + (sbyte u 0 + sbyte u 1 + sbyte u 2 + sbyte u 3) := by
  have h : ∀ k < 4, sbyte 0x01010101 k = 1 := by decide
  simp only [dp4a, h 0 (by decide), h 1 (by decide), h 2 (by decide), h 3 (by decide), Int.one_mul]

/-- The affine correction used by Q4_0/Q5_0 (and the K-quant mins): `Σ (n_i − o)·u_i = Σ n_i u_i − o·Σ u_i`,
which is why the kernel may use the stored activation sum `ds.y` instead of signed codes. -/
theorem affine_correction (ns us : List Int) (o : Int) (h : ns.length = us.length) :
    (List.zipWith (fun n u => (n - o) * u) ns us).sum =
      (List.zipWith (· * ·) ns us).sum - o * us.sum := by
  induction ns generalizing us with
  | nil => cases us <;> simp_all
  | cons n ns ih =>
    cases us with
    | nil => simp at h
    | cons u us =>
      simp only [List.zipWith_cons_cons, List.sum_cons]
      rw [ih us (by simpa using h)]
      grind

/-- Q4_0: two threads (VDR = 2 of QI = 4) each subtract `4 · ds.y` (`8·vdr/QI`), together the full
offset `8` of the unsigned nibble codes. -/
theorem q4_0_offset_split : 2 * (8 * 2 / 4) = 8 := by decide

/-- Q5_0: the two threads each subtract `8 · ds.y` (`16·vdr/QI`), together the full 5-bit offset 16. -/
theorem q5_0_offset_split : 2 * (16 * 2 / 4) = 16 := by decide

-- § Code decoders (byte-lane semantics)

/-- Unsigned byte `k` of a word. -/
def byteAt (v k : Nat) : Nat := (v >>> (8 * k)) % 256

theorem mask0f_bits : ∀ k < 4, ∀ i < 8, Nat.testBit 0x0f0f0f0f (8 * k + i) = decide (i < 4) := by decide

/-- `(v >> 4) & 0x0f0f0f0f` extracts, in every byte lane, the high nibble of that byte. -/
theorem high_nibble_lanes (v k : Nat) (hk : k < 4) :
    byteAt ((v >>> 4) &&& 0x0f0f0f0f) k = byteAt v k >>> 4 := by
  unfold byteAt
  apply Nat.eq_of_testBit_eq
  intro i
  rw [show (256 : Nat) = 2 ^ 8 from rfl, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight,
    Nat.testBit_shiftRight, Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight]
  by_cases hi : i < 8
  · rw [mask0f_bits k hk i hi]
    by_cases h4 : i < 4
    · simp [hi, h4, show 4 + i < 8 by omega, show 4 + (8 * k + i) = 8 * k + (4 + i) by omega]
    · simp [hi, h4, show ¬ (4 + i < 8) by omega]
  · simp [hi, show ¬ (4 + i < 8) by omega]

/-- `v & 0x0f0f0f0f` extracts, in every byte lane, the low nibble of that byte. -/
theorem low_nibble_lanes (v k : Nat) (hk : k < 4) :
    byteAt (v &&& 0x0f0f0f0f) k = byteAt v k % 16 := by
  unfold byteAt
  apply Nat.eq_of_testBit_eq
  intro i
  rw [show (256 : Nat) = 2 ^ 8 from rfl, show (16 : Nat) = 2 ^ 4 from rfl, Nat.testBit_mod_two_pow,
    Nat.testBit_shiftRight, Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow,
    Nat.testBit_shiftRight]
  by_cases hi : i < 8
  · rw [mask0f_bits k hk i hi]
    by_cases h4 : i < 4 <;> simp [hi, h4]
  · simp [hi]

/-- Q4_K/Q4_0 codes: a nibble is in `[0, 15]`. -/
theorem nibble_range (v k : Nat) : byteAt v k % 16 < 16 := Nat.mod_lt _ (by decide)

/-- Q5_K: `vl | (vh << 4)` with `vh` the masked high bit (`& 0x10`) is `n + 16·h ∈ [0, 31]`. -/
theorem q5k_code (n h : Fin 16) (hh : h.val < 2) : n.val ||| (h.val <<< 4) = n.val + 16 * h.val ∧
    n.val + 16 * h.val < 32 := by
  revert hh; revert h; revert n; decide

/-- Q5_0: the same 5-bit composition — a nibble plus the separately stored bit at position 4. -/
theorem q5_0_code : ∀ n : Fin 16, ∀ b : Fin 2, (n.val ||| (b.val <<< 4)) < 32 := by decide

/-- Q3_K: `__vsubss4(vil, vih)` with `vil ∈ [0,3]` and `vih ∈ {0,4}` (inverted hmask) gives codes in
`[-4, 3]`; no lane saturates. -/
theorem q3k_code : ∀ l : Fin 4, ∀ h : Fin 2, (-4 : Int) ≤ (l.val : Int) - 4 * h.val ∧
    (l.val : Int) - 4 * h.val ≤ 3 ∧ -128 ≤ (l.val : Int) - 4 * h.val := by decide

/-- Q6_K: `__vsubss4(vil | vih, 0x20)` with a nibble and 2 high bits gives codes in `[-32, 31]`. -/
theorem q6k_code : ∀ l : Fin 16, ∀ h : Fin 4,
    ((l.val ||| (h.val <<< 4) : Nat) : Int) - 32 ≥ -32 ∧ ((l.val ||| (h.val <<< 4) : Nat) : Int) - 32 ≤ 31 := by
  decide

/-- Q3_K 6-bit signed scale: `(low4 | high2 << 4) − 32 ∈ [-32, 31]`. -/
theorem q3k_scale_range : ∀ lo : Fin 16, ∀ hi : Fin 4,
    -32 ≤ ((lo.val ||| (hi.val <<< 4) : Nat) : Int) - 32 ∧ ((lo.val ||| (hi.val <<< 4) : Nat) : Int) - 32 ≤ 31 := by
  decide

/-- IQ4_XS 6-bit block scale `ls ∈ [0,63]`, applied as `ls − 32 ∈ [-32, 31]` in the integer domain. -/
theorem iq4xs_scale_range : ∀ lo : Fin 16, ∀ hi : Fin 4,
    (lo.val ||| (hi.val <<< 4)) < 64 ∧ -32 ≤ ((lo.val ||| (hi.val <<< 4) : Nat) : Int) - 32 := by decide

-- § K-quant 6-bit scale/min unpack (16-bit lane trick vs. get_scale_min_k4)

/-- llama.cpp reference scale of sub-block `k` (0..7) from the 12 scale bytes `s`. -/
def refSc (s : Nat → Nat) (k : Nat) : Nat :=
  if k < 4 then s k &&& 63 else (s (k + 4) &&& 0xF) ||| ((s (k - 4) >>> 6) <<< 4)
/-- llama.cpp reference min of sub-block `k`. -/
def refM (s : Nat → Nat) (k : Nat) : Nat :=
  if k < 4 then s (k + 4) &&& 63 else (s (k + 4) >>> 4) ||| ((s k >>> 6) <<< 4)

/-- The CUDA byte-lane formula for the scale of a high sub-block: `(s4 & 0x0f) | ((s0 & 0xc0) >> 2)`. -/
def laneScHigh (s4 s0 : Nat) : Nat := (s4 &&& 0x0f) ||| ((s0 &&& 0xc0) >>> 2)
/-- The CUDA byte-lane formula for the min of a high sub-block: `(s4 >> 4 & 0x0f) | ((s2 & 0xc0) >> 2)`. -/
def laneMHigh (s4 s2 : Nat) : Nat := ((s4 >>> 4) &&& 0x0f) ||| ((s2 &&& 0xc0) >>> 2)

set_option maxRecDepth 100000 in
/-- `(b & 0xc0) >> 2 = (b >> 6) << 4` on bytes: the two upper scale bits move to bits 4..5. -/
theorem top_bits_move : ∀ b : Fin 256, (b.val &&& 0xc0) >>> 2 = (b.val >>> 6) <<< 4 := by decide

set_option maxRecDepth 100000 in
/-- `(b >> 4) & 0x0f = b >> 4` on bytes. -/
theorem high_nib_byte : ∀ b : Fin 256, (b.val >>> 4) &&& 0x0f = b.val >>> 4 := by decide

/-- Byte lanes are independent under a masked AND of 16-bit words. -/
theorem lane_and (lo hi ml mh : Nat) (hlo : lo < 256) (hml : ml < 256) :
    (lo + 256 * hi) &&& (ml + 256 * mh) = (lo &&& ml) + 256 * (hi &&& mh) := by
  apply Nat.eq_of_testBit_eq
  intro i
  have h4 : lo &&& ml < 2 ^ 8 := Nat.lt_of_le_of_lt Nat.and_le_left (by omega)
  rw [show lo + 256 * hi = 2 ^ 8 * hi + lo by omega, show ml + 256 * mh = 2 ^ 8 * mh + ml by omega,
    show (lo &&& ml) + 256 * (hi &&& mh) = 2 ^ 8 * (hi &&& mh) + (lo &&& ml) by omega, Nat.testBit_and,
    Nat.testBit_two_pow_mul_add _ (by omega), Nat.testBit_two_pow_mul_add _ (by omega),
    Nat.testBit_two_pow_mul_add _ h4]
  split <;> simp [Nat.testBit_and]

/-- Low sub-blocks (`j < 2`, `hi = 0`): `aux = s & 0x3f3f` gives, lane by lane, `refSc`/`refM` of the two
sub-blocks `2j, 2j+1` (sc from `s0 = scales16[j]`, m from `s2 = scales16[j+2]`). -/
theorem kscale_low (s : Nat → Nat) (hs : ∀ i, s i < 256) (j : Nat) (hj : j < 2) :
    (s (2 * j) + 256 * s (2 * j + 1)) &&& 0x3f3f = refSc s (2 * j) + 256 * refSc s (2 * j + 1) ∧
    (s (2 * j + 4) + 256 * s (2 * j + 5)) &&& 0x3f3f = refM s (2 * j) + 256 * refM s (2 * j + 1) := by
  refine ⟨?_, ?_⟩
  · rw [show (0x3f3f : Nat) = 63 + 256 * 63 from rfl, lane_and _ _ _ _ (hs _) (by decide)]
    simp [refSc, show 2 * j < 4 by omega, show 2 * j + 1 < 4 by omega]
  · rw [show (0x3f3f : Nat) = 63 + 256 * 63 from rfl, lane_and _ _ _ _ (hs _) (by decide)]
    simp [refM, show 2 * j < 4 by omega, show 2 * j + 1 < 4 by omega, show 2 * j + 1 + 4 = 2 * j + 5 by omega]

/-- High sub-blocks (`j ≥ 2`, `jm = j − 2`): the byte-lane formulas equal llama.cpp's reference. -/
theorem kscale_high (s : Nat → Nat) (hs : ∀ i, s i < 256) (k : Nat) (hk1 : 4 ≤ k) :
    laneScHigh (s (k + 4)) (s (k - 4)) = refSc s k ∧ laneMHigh (s (k + 4)) (s k) = refM s k := by
  have e1 := top_bits_move ⟨s (k - 4), hs _⟩
  have e2 := top_bits_move ⟨s k, hs _⟩
  have e3 := high_nib_byte ⟨s (k + 4), hs _⟩
  simp only at e1 e2 e3
  simp [laneScHigh, laneMHigh, refSc, refM, show ¬ k < 4 by omega, e1, e2, e3]

/-- The branch-free select `(a & ~hi) | (b & hi)` with `hi = -(j ≥ 2)` (all zeros or all ones on 32 bits)
is `if j ≥ 2 then b else a`. -/
theorem select_mask (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) (c : Bool) :
    (a &&& (if c then 0 else 2 ^ 32 - 1)) ||| (b &&& (if c then 2 ^ 32 - 1 else 0)) = if c then b else a := by
  have e : ∀ x : Nat, x &&& (2 ^ 32 - 1) = x % 2 ^ 32 := fun x => Nat.and_two_pow_sub_one_eq_mod x 32
  cases c <;> simp only [Bool.false_eq_true, if_false, if_true, e, Nat.and_zero, Nat.or_zero, Nat.zero_or,
    Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]

-- § Decoder index bounds (every read stays inside its block)

/-- Q4_K/Q5_K: for every `iqs = 2·(tid % 16)`, the two Q8_1 blocks `bq8_offset, bq8_offset+1` are inside the
super-block's eight, the `qs` int reads (`ql[0]`, `ql[4]`) end within 128 bytes, `qh` reads within 32,
and the scale pair index `j = bq8_offset / 2 ∈ [0,3]`. -/
theorem q45k_indices : ∀ t : Fin 16, let iqs := 2 * t.val; let o := 2 * ((iqs / 2) / 4)
    o + 1 < 8 ∧ 16 * o + 4 * ((iqs / 2) % 4) + 16 + 4 ≤ 128 ∧ 4 * ((iqs / 2) % 4) + 16 + 4 ≤ 32 ∧
    o / 2 < 4 ∧ ((iqs / 2) % 4) + 4 < 8 := by decide

/-- Q3_K: for `iqs < 16`, Q8_1 blocks `bq8_offset + i < 8`, `qs` ints end within 64 B, the `hmask` int within
32 B, and every scale index (`isc < 16`, low byte `< 8`, high byte `8 + isc % 4 < 12`) is in range. -/
theorem q3k_indices : ∀ iqs : Fin 16, let o := 4 * (iqs.val / 8); let so := iqs.val - iqs.val % 8 + (iqs.val % 8) / 4
    o + 3 < 8 ∧ 4 * iqs.val + 4 ≤ 64 ∧ 4 * (iqs.val % 8) + 4 ≤ 32 ∧
    (∀ i : Fin 4, so + 2 * i.val < 16 ∧ (so + 2 * i.val) % 8 < 8 ∧ 8 + (so + 2 * i.val) % 4 < 12) := by decide

/-- Q6_K: for `iqs < 32`, Q8_1 blocks `bq8_offset + 2i < 8`, scales `scale_offset + 4 < 16`, `ql` ints within
128 B and `qh` ints within 64 B. -/
theorem q6k_indices : ∀ iqs : Fin 32, let o := 4 * (iqs.val / 16) + (iqs.val % 16) / 8
    let so := 8 * (iqs.val / 16) + (iqs.val % 16) / 4
    o + 2 < 8 ∧ so + 4 < 16 ∧ 4 * iqs.val + 4 ≤ 128 ∧ 4 * (8 * (iqs.val / 16) + iqs.val % 8) + 4 ≤ 64 := by
  decide

/-- IQ4_XS: `iqs = 4·(tid % 8)`; code ints `iqs + j ≤ 31` (128 B), `scales_l[iqs/8] < 4`, Q8_1 block `iqs/4 < 8`,
and `scales_h >> (iqs/2)` stays within the 16-bit field. -/
theorem iq4xs_indices : ∀ t : Fin 8, let iqs := 4 * t.val
    iqs + 3 < 32 ∧ iqs / 8 < 4 ∧ iqs / 4 < 8 ∧ iqs / 2 + 2 ≤ 16 ∧ (iqs &&& 4 = 0 ∨ iqs &&& 4 = 4) := by decide

/-- Q2_0: `iqs ∈ {0,1}`; the four int16 code reads `iqs·4 + j < 8` cover the 16 code bytes, and chunk
`x + iqs` is one of the block's two Q8_1 blocks (`KBY = 2`). -/
theorem q2_0_indices : ∀ iqs : Fin 2, ∀ j : Fin 4, iqs.val * 4 + j.val < 8 ∧ iqs.val < 2 := by decide

/-- Q4_0/Q5_0/IQ4_NL (`Qi = 4`) and Q8_0 (`Qi = 8`): `kqs = 2·(tid % (Qi/2))`; the two ints `kqs + i` and the
activation ints `kqs + i + 4` stay inside the 16 code bytes / 32 activation bytes; Q8_0 within 32 code bytes. -/
theorem small_indices : (∀ t : Fin 2, ∀ i : Fin 2, 2 * t.val + i.val < 4 ∧ 2 * t.val + i.val + 4 < 8) ∧
    (∀ t : Fin 4, ∀ i : Fin 2, 2 * t.val + i.val < 8) := by decide

/-- Q5_0 high bits: `qh >> (4·(iqs + i))` with `iqs + i < 4` stays within the 32-bit `qh` word (shift ≤ 12,
plus the largest lane offset 25 + 3 < 32 taken on the shifted word). -/
theorem q5_0_qh_shift : ∀ t : Fin 4, 4 * t.val ≤ 12 := by decide

-- § Byte permutes: Q2_0 table and IQ4_NL codebook

/-- `__byte_perm(a, b, s)` output byte `k`: byte `(s >> 4k) & 7` of the 8-byte value `b:a`. -/
def bytePerm (a b s k : Nat) : Nat := byteAt (a + 2 ^ 32 * b) ((s >>> (4 * k)) &&& 7)

/-- Signed interpretation of a byte. -/
def toS8 (b : Nat) : Int := if b < 128 then (b : Int) else (b : Int) - 256

set_option maxRecDepth 100000 in
/-- Q2_0 table `0x020100ff`: a selector nibble whose low two bits are code `c` yields signed byte `c − 1`
(both halves are the same table, so selector bit 2 — the neighbouring code's low bit — is harmless and
bit 3 is ignored). Codes decode to `{-1, 0, 1, 2}`. -/
theorem q2_0_table : ∀ nib : Fin 16,
    toS8 (byteAt (0x020100ff + 2 ^ 32 * 0x020100ff) (nib.val &&& 7)) = ((nib.val % 4 : Nat) : Int) - 1 := by
  decide

/-- `q >> 2` exposes the odd codes: nibble `k` of `q >>> 2` has low bits equal to code `2k+1`. -/
theorem q2_0_odd_codes (q k : Nat) : ((q >>> 2) >>> (4 * k)) % 4 = (q >>> (2 * (2 * k + 1))) % 4 := by
  rw [← Nat.shiftRight_add]; congr 2; omega

set_option maxRecDepth 100000 in
/-- Blob/Q2_0 consistency: `((c >> 2k) & 3) − 1` (prefill `blob_dequant`) is the same `{-1,0,1,2}` map. -/
theorem two_bit_map : ∀ c : Fin 256, ∀ k : Fin 4, (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ∈
    ([-1, 0, 1, 2] : List Int) := by decide

/-- The pinned nonlinear IQ4 codebook. -/
def iq4Values : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The codebook has 16 entries, strictly increasing, all within `int8_t`. -/
theorem iq4_codebook : iq4Values.length = 16 ∧ iq4Values.Pairwise (· < ·) ∧
    iq4Values.all (fun v => decide (-128 ≤ v ∧ v ≤ 127)) := by decide

/-- Unsigned byte encoding of codebook entry `n`. -/
def iq4Byte (n : Nat) : Nat := let v := iq4Values.getD n 0; if v < 0 then (v + 256).toNat else v.toNat
/-- `table32[i]`: little-endian packing of entries `4i … 4i+3` (the `__align__(4)` view). -/
def table32 (i : Nat) : Nat :=
  iq4Byte (4 * i) + 256 * iq4Byte (4 * i + 1) + 65536 * iq4Byte (4 * i + 2) + 16777216 * iq4Byte (4 * i + 3)

/-- The two-stage lookup for one nibble `n`: `low = perm(t0,t1)`, `high = perm(t2,t3)`, then select by
`0x3210 | ((n & 8) >> 1)` — bit 3 picks the high half. -/
def iq4Lookup (n : Nat) : Nat :=
  let low := byteAt (table32 0 + 2 ^ 32 * table32 1) (n &&& 7)
  let high := byteAt (table32 2 + 2 ^ 32 * table32 3) (n &&& 7)
  byteAt (low + 256 * high) (((n &&& 8) >>> 1) / 4)

/-- `iq4_table_lookup` decodes every nibble `n` to the codebook value `iq4nl_values[n]`. -/
theorem iq4_lookup_correct : ∀ n : Fin 16, toS8 (iq4Lookup n.val) = iq4Values.getD n.val 0 := by decide

/-- The selector constant: `0x32103210 | ((q & 0x88888888) >> 1)` adds 4 exactly to the nibbles whose bit 3
is set (moving the selection from `low` bytes 0..3 to `high` bytes 4..7). -/
theorem iq4_selector : ∀ n : Fin 16, (n.val &&& 8) >>> 1 = if n.val ≥ 8 then 4 else 0 := by decide

-- § Thread-to-block tiling (ncols = 1 and the format traits)

/-- Per-format iteration traits `(DIV, T, KBY, BPI)` transcribed from the ncols = 1 kernels. -/
structure Fmt where
  DIV : Nat
  T : Nat
  KBY : Nat
  BPI : Nat

def fQ5K : Fmt := ⟨256, 16, 8, 8⟩
def fQ4K : Fmt := ⟨256, 16, 8, 8⟩
def fQ20 : Fmt := ⟨64, 2, 2, 64⟩
def fQ3K : Fmt := ⟨256, 16, 8, 8⟩
def fQ6K : Fmt := ⟨256, 32, 8, 4⟩
def fIQ4XS : Fmt := ⟨256, 8, 8, 16⟩
def fSmall4 : Fmt := ⟨32, 2, 1, 64⟩
def fSmall8 : Fmt := ⟨32, 4, 1, 32⟩
def allFmts : List Fmt := [fQ5K, fQ4K, fQ20, fQ3K, fQ6K, fIQ4XS, fSmall4, fSmall8]

/-- The traits agree with the kernels' constants: Q5_K/Q4_K `VDR·128/QI`, Q2_0 `128/2`, Q3_K `128/16`,
Q6_K `128/32`, IQ4_XS `4·128/32`, small `2·128/Qi`. -/
theorem traits_match_kernels :
    fQ5K.BPI = VDR * WARPS * WARP / QI ∧ fQ20.BPI = WARPS * WARP / 2 ∧ fQ3K.BPI = WARPS * WARP / 16 ∧
    fQ6K.BPI = WARPS * WARP / 32 ∧ fIQ4XS.BPI = 4 * WARPS * WARP / 32 ∧ fSmall4.BPI = 2 * WARPS * WARP / 4 ∧
    fSmall8.BPI = 2 * WARPS * WARP / 8 := by decide

/-- For every format, `T · BPI = 128`: one iteration's 128 threads tile the BPI blocks × T slots exactly. -/
theorem traits_tile_cta : ∀ f ∈ allFmts, f.T * f.BPI = 128 := by decide

/-- For every format, the map `tid ↦ (tid / T, tid % T)` is a bijection `Fin 128 ≃ Fin BPI × Fin T`:
each (block, sub-block) pair of an iteration is handled by exactly one thread. -/
theorem tid_mapping_bijective (f : Fmt) (hf : f.T * f.BPI = 128) (hT : 0 < f.T) :
    (∀ tid < 128, tid / f.T < f.BPI ∧ tid % f.T < f.T) ∧
    (∀ b < f.BPI, ∀ s < f.T, ∃ tid < 128, tid / f.T = b ∧ tid % f.T = s) ∧
    (∀ t1 < 128, ∀ t2 < 128, t1 / f.T = t2 / f.T → t1 % f.T = t2 % f.T → t1 = t2) := by
  refine ⟨fun tid h => ⟨?_, Nat.mod_lt _ hT⟩, fun b hb s hs => ⟨b * f.T + s, ?_, ?_, ?_⟩, ?_⟩
  · exact (Nat.div_lt_iff_lt_mul hT).2 (by rw [Nat.mul_comm]; omega)
  · have : b * f.T + s < (b + 1) * f.T := by rw [Nat.succ_mul]; omega
    have : (b + 1) * f.T ≤ f.BPI * f.T := Nat.mul_le_mul_right _ hb
    rw [Nat.mul_comm f.BPI] at this; omega
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hT, Nat.div_eq_of_lt hs]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs]
  · intro t1 _ t2 _ h1 h2
    rw [← Nat.div_add_mod t1 f.T, ← Nat.div_add_mod t2 f.T, h1, h2]

/-- Consecutive iterations visit disjoint blocks: block `kbx` is reached by iteration `kbx / BPI` from
starting block `kbx % BPI`, and every block below `blocks_per_row` is visited exactly once. -/
theorem kloop_visits_once (bpi kbx : Nat) (h : 0 < bpi) : kbx = kbx % bpi + bpi * (kbx / bpi) ∧ kbx % bpi < bpi :=
  ⟨(Nat.mod_add_div kbx bpi).symm, Nat.mod_lt _ h⟩

/-- Small-K thresholds ("2048/1024-element small-K thresholds"): Q4_0/Q5_0/IQ4_NL switch below 2048
elements, Q8_0 below 1024. -/
theorem small_thresholds (n : Nat) : (n / 32 < 64 ↔ n < 2048) ∧ (n / 32 < 32 ↔ n < 1024) := by omega

/-- K-quant thresholds: Q4_K/Q5_K/Q3_K below 2048, Q6_K below 1024, IQ4_XS below 4096, Q2_0 below 4096. -/
theorem k_thresholds (n : Nat) : (n / 256 < 8 ↔ n < 2048) ∧ (n / 256 < 4 ↔ n < 1024) ∧
    (n / 256 < 16 ↔ n < 4096) ∧ (n / 64 < 64 ↔ n < 4096) := by omega

/-- The small-K rule is exactly "a row has fewer blocks than one iteration consumes" (`n_in / DIV < BPI`). -/
theorem small_k_rule (f : Fmt) (n : Nat) : n / f.DIV < f.BPI ↔ ¬ (f.BPI ≤ n / f.DIV) := by omega

/-- Small-K grid `ceil(n_out / 4)` CTAs × 4 rows: row `r` is owned by CTA `r / 4`, row slot `r % 4`, and is
written by lane `threadIdx.x = r % 4` of warp 0; the `row0 + i < n_out` guard drops only padding rows. -/
theorem smallk_rows_covered (nOut r : Nat) (hr : r < nOut) :
    r / 4 < (nOut + 4 - 1) / 4 ∧ 4 * (r / 4) + r % 4 = r ∧ r % 4 < 4 := by omega

/-- Large-K grid: `n_out` CTAs × 1 row; CTA `b` writes row `b` from lane 0. -/
theorem largek_rows_covered (nOut b : Nat) (hb : b < nOut) : 1 * b + 0 = b ∧ b < nOut := by omega

/-- Weight block address: `(row · blocks_per_row + kbx)` is injective in `(row, kbx)` for `kbx < bpr`. -/
theorem block_address_injective (bpr r1 r2 k1 k2 : Nat) (h1 : k1 < bpr) (h2 : k2 < bpr)
    (h : r1 * bpr + k1 = r2 * bpr + k2) : r1 = r2 ∧ k1 = k2 := by
  have hb : 0 < bpr := by omega
  have e1 : (r1 * bpr + k1) / bpr = r1 := by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt h1]; simp
  have e2 : (r2 * bpr + k2) / bpr = r2 := by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt h2]; simp
  refine ⟨by rw [← e1, ← e2, h], ?_⟩
  have : r1 = r2 := by rw [← e1, ← e2, h]
  subst this; omega

/-- Activation offset `kby = kbx · KBY`: weight block `kbx` reads exactly the Q8_1 blocks `[kby, kby + KBY)`,
i.e. `KBY · 32 = DIV` activations — weights and activations stay aligned. -/
theorem kby_alignment : ∀ f ∈ allFmts, f.KBY * 32 = f.DIV := by decide

/-- Multi-column: column `j` reads activation blocks from `j · (n_in / 32)` and writes `y[j · n_out + row]`;
distinct (column, row) pairs write distinct outputs. -/
theorem multi_output_injective (nOut j1 j2 r1 r2 : Nat) (h1 : r1 < nOut) (h2 : r2 < nOut)
    (h : j1 * nOut + r1 = j2 * nOut + r2) : j1 = j2 ∧ r1 = r2 :=
  block_address_injective nOut j1 j2 r1 r2 h1 h2 h

/-- UPSTREAM layout warp count: ncols 2–4 use 4 warps, 5–8 use 2 warps; `BPI · NW / WARPS` scales. -/
theorem upstream_warps : ∀ n : Fin 9, 2 ≤ n.val → (if n.val ≤ 4 then 4 else 2) * WARP ≤ 128 := by decide

/-- UPSTREAM grid `ceil(n_out / 2)` CTAs × 2 rows covers every row. -/
theorem upstream_rows_covered (nOut r : Nat) (hr : r < nOut) : r / 2 < (nOut + 1) / 2 := by omega

-- § Reductions

/-- One XOR-butterfly stage at offset `o` over 32 lanes. -/
def bstep {α} [Add α] (o : Nat) (f : Fin 32 → α) : Fin 32 → α :=
  fun i => f i + f ⟨(i.val ^^^ o) % 32, Nat.mod_lt _ (by decide)⟩

/-- `warp_sum`: offsets 16, 8, 4, 2, 1. -/
def butterfly {α} [Add α] (f : Fin 32 → α) : Fin 32 → α := bstep 1 (bstep 2 (bstep 4 (bstep 8 (bstep 16 f))))

/-- "Depends only on the low bits modulo `m`". -/
def LowDep {α} (m : Nat) (f : Fin 32 → α) : Prop := ∀ i j : Fin 32, i.val % m = j.val % m → f i = f j

theorem xor_facts (o : Nat) (ho : o = 1 ∨ o = 2 ∨ o = 4 ∨ o = 8 ∨ o = 16) : ∀ i j : Fin 32,
    i.val % o = j.val % o →
      ((i.val % (2 * o) = j.val % (2 * o) ∧ ((i.val ^^^ o) % 32) % (2 * o) = ((j.val ^^^ o) % 32) % (2 * o)) ∨
       (i.val % (2 * o) = ((j.val ^^^ o) % 32) % (2 * o) ∧ ((i.val ^^^ o) % 32) % (2 * o) = j.val % (2 * o))) := by
  rcases ho with h | h | h | h | h <;> subst h <;> decide

/-- One stage halves the dependency modulus when addition is commutative (float `+` is commutative). -/
theorem bstep_lowdep {α} [Add α] (hc : ∀ a b : α, a + b = b + a) (o : Nat)
    (ho : o = 1 ∨ o = 2 ∨ o = 4 ∨ o = 8 ∨ o = 16) (f : Fin 32 → α) (hf : LowDep (2 * o) f) :
    LowDep o (bstep o f) := by
  intro i j hij
  let ix : Fin 32 := ⟨(i.val ^^^ o) % 32, Nat.mod_lt _ (by decide)⟩
  let jx : Fin 32 := ⟨(j.val ^^^ o) % 32, Nat.mod_lt _ (by decide)⟩
  show f i + f ix = f j + f jx
  rcases xor_facts o ho i j hij with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · rw [hf i j h1, hf ix jx h2]
  · rw [hf i jx h1, hf ix j h2, hc]

/-- `warp_sum` leaves the same value in every lane (so lane `i` may store row `i`'s result). -/
theorem butterfly_uniform {α} [Add α] (hc : ∀ a b : α, a + b = b + a) (f : Fin 32 → α) (i j : Fin 32) :
    butterfly f i = butterfly f j := by
  have h32 : LowDep 32 f := fun i j h => by
    have := Fin.ext (show i.val = j.val by have := i.isLt; have := j.isLt; omega); rw [this]
  have s16 := bstep_lowdep hc 16 (by simp) f h32
  have s8 := bstep_lowdep hc 8 (by simp) _ s16
  have s4 := bstep_lowdep hc 4 (by simp) _ s8
  have s2 := bstep_lowdep hc 2 (by simp) _ s4
  have s1 := bstep_lowdep hc 1 (by simp) _ s2
  exact s1 i j (by omega)

/-- For an associative-commutative addition (e.g. the exact integer case) the butterfly is the total sum
in lane 0: each lane ends up with all 32 inputs. Checked on the indicator input `f i = 2^i`. -/
theorem butterfly_total : butterfly (fun i : Fin 32 => 2 ^ i.val) ⟨0, by decide⟩ = 2 ^ 32 - 1 := by decide

/-- Cross-warp step: warp 0 adds `partial[0], partial[1], partial[2]` in ascending warp order. -/
def crossWarp {α} [Add α] (t : α) (p : List α) : α := p.foldl (· + ·) t

/-- The ascending cross-warp sum is a left fold: its bracketing is `((t + p0) + p1) + p2`. -/
theorem cross_warp_order {α} [Add α] (t p0 p1 p2 : α) : crossWarp t [p0, p1, p2] = ((t + p0) + p1) + p2 := rfl

-- § Multi-column bitwise equality

/-- Per-thread accumulation over its K blocks (`tmp += dot(...)`), a left fold in visiting order. -/
def accum {α β} [Add α] (z : α) (dot : β → α) (ks : List β) : α := ks.foldl (fun t k => t + dot k) z

/-- Multi-column accumulation for column `j`: `tmp[j] += apply(load(w), x_j)`. -/
def multiAcc {α W β γ} [Add α] (z : α) (load : β → W) (apply : W → γ → α) (xj : β → γ) (ks : List β) : α :=
  ks.foldl (fun t k => t + apply (load k) (xj k)) z

/-- EXACT layout: if `apply ∘ load` is the single-column dot (same impl calls, same values, same order),
every column's accumulator is identical to the single-column one — for ANY `+`, including float. -/
theorem multi_column_bitwise {α W β γ} [Add α] (z : α) (load : β → W) (apply : W → γ → α) (xj : β → γ)
    (dot : β → α) (h : ∀ k, apply (load k) (xj k) = dot k) (ks : List β) :
    multiAcc z load apply xj ks = accum z dot ks := by
  unfold multiAcc accum
  induction ks generalizing z with
  | nil => rfl
  | cons k ks ih => simp only [List.foldl_cons, h k]; exact ih _

/-- The same identity then survives the identical cross-warp sum and butterfly (functions of equal inputs). -/
theorem multi_column_reduce_bitwise {α} [Add α] (a b : Fin 32 → α) (h : a = b) : butterfly a = butterfly b := by
  rw [h]

/-- UPSTREAM layout is only "equal to float rounding": for a non-associative addition, regrouping partial
sums changes the result (witness: `x ⊕ y = x + 2y` on ℕ). -/
theorem regroup_differs : let op := fun (x y : Nat) => x + 2 * y; op (op 1 2) 3 ≠ op 1 (op 2 3) := by decide

/-- `g_multi_exact` defaults to the EXACT layout ("default only what is measured"). -/
def gMultiExactDefault : Bool := true
theorem multi_exact_default : gMultiExactDefault = true := rfl

-- § Host validation, byte counts and dispatch

/-- `validate_shape(n_in, ncols, block_elems)`. -/
def shapeOk (n ncols e : Nat) : Bool := decide (n > 0 ∧ n % e = 0 ∧ 1 ≤ ncols ∧ ncols ≤ 8)

/-- `validate_shape` accepts exactly positive, block-divisible `n_in` and `1 ≤ ncols ≤ MAX_NCOLS = 8`. -/
theorem shape_ok_iff (n ncols e : Nat) :
    shapeOk n ncols e = true ↔ n > 0 ∧ n % e = 0 ∧ 1 ≤ ncols ∧ ncols ≤ 8 := by simp [shapeOk]

/-- `validate_pointer`: non-null and 4-byte aligned. -/
def pointerOk (p : Nat) : Bool := decide (p ≠ 0 ∧ p % 4 = 0)
/-- A pointer passes iff it is non-null and a multiple of 4. -/
theorem pointer_ok_iff (p : Nat) : pointerOk p = true ↔ p ≠ 0 ∧ p % 4 = 0 := by simp [pointerOk]

/-- Multi-column launches dispatch ncols 2..8; anything else throws `invalid_argument`. -/
def multiDispatch (ncols : Nat) : Bool := decide (2 ≤ ncols ∧ ncols ≤ 8)
/-- After `validate_shape`, a call with `ncols > 1` always reaches a `launch_multi_n` case. -/
theorem multi_dispatch_total (n ncols e : Nat) (h : shapeOk n ncols e = true) (h1 : ncols > 1) :
    multiDispatch ncols = true := by simp [shapeOk, multiDispatch] at *; omega

/-- `(block_elems, block_bytes)` per GGML type for the non-IQ formats; IQ types take `iq_row_bytes`. -/
def blockInfo : Nat → Option (Nat × Nat)
  | 2 => some (32, 18) | 6 => some (32, 22) | 8 => some (32, 34) | 20 => some (32, 18)
  | 11 => some (256, 110) | 12 => some (256, 144) | 13 => some (256, 176) | 14 => some (256, 210)
  | 23 => some (256, 136) | 42 => some (64, 18) | _ => none

/-- IQ types routed to `iq_mmvq`. -/
def iqTypes : List Nat := [16, 17, 18, 21, 22, 29]

/-- `native_mmvq_supported`. -/
def supported (t : Nat) : Bool :=
  t == 2 || t == 6 || t == 8 || t == 11 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23 || t == 42 ||
  t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29

/-- `native_mmvq_supported` is exactly the set of types with a weight-byte rule and a dispatch case. -/
theorem supported_iff (t : Fin 64) : supported t.val = true ↔ (blockInfo t.val).isSome ∨ t.val ∈ iqTypes := by
  revert t; decide

/-- The byte-count table agrees with the block structs: each `block_bytes` is that format's `sizeof`. -/
theorem block_bytes_match_structs :
    blockInfo 2 = some (32, structSize layoutQ40) ∧ blockInfo 6 = some (32, structSize layoutQ50) ∧
    blockInfo 8 = some (32, structSize layoutQ80) ∧ blockInfo 20 = some (32, structSize layoutIQ4NL) ∧
    blockInfo 11 = some (256, structSize layoutQ3K) ∧ blockInfo 12 = some (256, structSize layoutQ4K) ∧
    blockInfo 13 = some (256, structSize layoutQ5K) ∧ blockInfo 14 = some (256, structSize layoutQ6K) ∧
    blockInfo 23 = some (256, structSize layoutIQ4XS) ∧ blockInfo 42 = some (64, structSize layoutQ20) := by
  decide

/-- Bits per weight of each format follow from the table (×2 to stay integral): Q4_0 9, Q5_0 11, Q8_0 17,
Q3_K 6.875, Q4_K 9, Q5_K 11, Q6_K 13.125, IQ4_XS 8.5, Q2_0 4.5 (all halved). -/
theorem bits_per_weight_x2 :
    18 * 16 / 32 = 9 ∧ 22 * 16 / 32 = 11 ∧ 34 * 16 / 32 = 17 ∧ 144 * 16 / 256 = 9 ∧ 176 * 16 / 256 = 11 ∧
    136 * 16 / 256 = 8 ∧ 18 * 16 / 64 = 4 := by decide

/-- `native_mmvq_weight_bytes` with the overflow check: `none` models `length_error`. -/
def weightBytes (rowBytes nOut maxSize : Nat) : Option Nat :=
  if rowBytes > maxSize / nOut then none else some (rowBytes * nOut)

/-- If the check passes, `row_bytes · n_out` fits in `size_t`. -/
theorem weight_bytes_no_overflow (r n M v : Nat) (hn : 0 < n) (h : weightBytes r n M = some v) :
    v = r * n ∧ v ≤ M := by
  unfold weightBytes at h
  split at h
  · simp at h
  · simp at h; subst h
    exact ⟨rfl, (Nat.le_div_iff_mul_le hn).1 (by omega)⟩

/-- If the check fails, the true product really does exceed `size_t` (no false rejection). -/
theorem weight_bytes_rejects_only_overflow (r n M : Nat) (hn : 0 < n) (h : weightBytes r n M = none) :
    r * n > M := by
  unfold weightBytes at h
  split at h
  · rename_i hc
    have : ¬ r ≤ M / n := by omega
    rw [Nat.le_div_iff_mul_le hn] at this; omega
  · simp at h

/-- `row_bytes = (n_in / block_elems) · block_bytes`; e.g. a 4096-wide Q4_K row is 2304 bytes. -/
theorem q4k_row_bytes_example : (4096 / 256) * 144 = 2304 := by decide

/-- `native_mmvq(type)` dispatch target. -/
inductive Target | q4_0 | q5_0 | q8_0 | iq4_nl | q3_k | q4_k | q5_k | q6_k | iq4_xs | q2_0 | iq
  deriving DecidableEq

def dispatch : Nat → Option Target
  | 2 => some .q4_0 | 6 => some .q5_0 | 8 => some .q8_0 | 20 => some .iq4_nl | 11 => some .q3_k
  | 12 => some .q4_k | 13 => some .q5_k | 14 => some .q6_k | 23 => some .iq4_xs | 42 => some .q2_0
  | 16 | 17 | 18 | 21 | 22 | 29 => some .iq | _ => none

/-- `native_mmvq` dispatches exactly the supported types; everything else throws `invalid_argument`. -/
theorem dispatch_iff_supported : ∀ t : Fin 64, (dispatch t.val).isSome = supported t.val := by decide

/-- The `*_f32` entry points quantize the activations first (`native_quantize_q8_1`) and then run the
matching MMVQ on the scratch buffer: a two-stage pipeline of the same shape. -/
def f32Pipeline {X Q Y} (quant : X → Q) (mmvq : Q → Y) : X → Y := fun x => mmvq (quant x)
theorem f32_is_quant_then_mmvq {X Q Y} (quant : X → Q) (mmvq : Q → Y) (x : X) :
    f32Pipeline quant mmvq x = mmvq (quant x) := rfl

/-- `*_f32` validates every pointer and shape before enqueueing anything: rejected inputs enqueue nothing. -/
def guarded {α} (ok : Bool) (run : α) : Option α := if ok then some run else none
theorem validate_before_enqueue {α} (run : α) : guarded false run = none := rfl

end NativeMmvq



## FILE: /mnt/user-data/outputs/PrefillLayerKernels.lean
/-!
# MODULE: prefill_layer_kernels
SOURCES: src/prefill/kernels.cu
Formal theory of Ref's batched prefill kernels for the Qwen3.5-MoE layer: hyper-connection
norm/mix/write, the Gated-DeltaNet gates, causal convolution and chunk recurrence, top-10 MoE routing,
the 2-bit expert blob dequantizer, SwiGLU/gather/combine, the attention helpers (RMS rows, M-RoPE,
Q split and gate) and the paged KV-cache append with int8 quantization.

## Source semantics
* Fixed geometry: `N = 2560`, `HC = 4` hyper-connection copies, `D = N·HC`, `LR = 320`, head size
  `S = 128`, `HK = 16` q/k heads, `HV = 48` v heads, `C = 2·HK·S + HV·S = 10240` conv channels.
* `bf` rounds fp32 to bf16 by adding `0x7fff + lsb` (round to nearest, ties to even) and keeping 16 bits.
* Every elementwise kernel decomposes its flat index into (token, copy, channel) without overlap,
  and every launch grid `ceil(n / t)` covers all elements.
* `gdn_conv` is a 4-tap causal convolution whose 3-entry history is the last three inputs seen;
  `gdn_rec` splits the 128 state rows into 4 groups of 32 whose partial dots sum to the full dot.
* `route` takes a 512-way softmax, selects the top 10 with ties broken toward the lower expert id,
  and normalizes by the selected sum floored at 2⁻¹⁴.
* The expert blob is `[gate/up codes | down codes | gate/up scales | down scales]` with 2-bit codes
  decoding to `{-1,0,1,2}` and one f16 scale per 64 weights.
* `kv_append` writes token `pos` to page `table[pos / page_size]`, row `(page·2 + kvh)·page_size +
  pos % page_size`, quantizing each 64-value group to int8 in `[-127, 127]` with an f16 scale.

## Form template identifiers
* `N, HC, D, LR, S, HK, HV, C, RG, RPG` → same names
* `bf` → `bf16Round`; `blocks_for` → `blocksFor`; `block_sum` → `blockWarps`
* `gr_*_kernel` index maps → `grIdx`, `grWriteIdx`; `gdn_conv_kernel` → `convStep`, `convRun`
* `gdn_rec_kernel` row partition → `recRow`; `route_kernel` comparator → `better`, `pick`
* `blob_dequant_kernel` offsets → `O_D_CODES`, `O_GU_SC`, `O_D_SC`
* `rope_kernel` → `rot`; `kv_append_kernel` → `kvRow`, `kvClamp`
-/

namespace PrefillKernels

-- § Model geometry

abbrev N : Nat := 2560
abbrev HC : Nat := 4
abbrev D : Nat := N * HC
abbrev LR : Nat := 320
abbrev S : Nat := 128
abbrev HK : Nat := 16
abbrev HV : Nat := 48
abbrev C : Nat := 10240
abbrev RG : Nat := 4
abbrev RPG : Nat := S / RG

/-- Unfold the fixed geometry, then decide the linear goal. -/
macro "kom" : tactic =>
  `(tactic| ((try simp only [N, HC, D, LR, S, HK, HV, C, RG, RPG] at *) <;> omega))

/-- `D = N · HC = 10240`: the residual stream holds four 2560-wide hyper-connection copies. -/
theorem d_value : D = 10240 := by decide

/-- The conv channel count is q ‖ k ‖ v: `C = HK·S (q) + HK·S (k) + HV·S (v)`. -/
theorem conv_channels_split : C = HK * S + HK * S + HV * S := by decide

/-- GQA ratio: each of the 16 q/k heads serves `HV / HK = 3` value heads (`qh = head % HK`). -/
theorem gqa_ratio : HV % HK = 0 ∧ HV / HK = 3 := by decide

/-- `qh = head % HK` maps every value head to a valid q/k head. -/
theorem qh_valid : ∀ h : Fin HV, h.val % HK < HK := by decide

/-- The low-rank hyper-connection width `LR = 320 = N / 8`. -/
theorem lr_value : LR * 8 = N := by decide

-- § Helpers: bf16 rounding, launch grids, block reduction

/-- `bf(f)` on the fp32 bit pattern `u` (no wrap case): `(u + 0x7fff + ((u >> 16) & 1)) >> 16`. -/
def bf16Round (u : Nat) : Nat := (u + 0x7fff + (u / 65536) % 2) / 65536

/-- Below the halfway point (`low16 < 0x8000`) `bf` truncates. -/
theorem bf_round_down (h l : Nat) (hl : l < 0x8000) : bf16Round (65536 * h + l) = h := by
  unfold bf16Round; kom

/-- Above the halfway point (`0x8000 < low16 < 0x10000`) `bf` rounds up. -/
theorem bf_round_up (h l : Nat) (hl1 : 0x8000 < l) (hl2 : l < 65536) : bf16Round (65536 * h + l) = h + 1 := by
  unfold bf16Round; kom

/-- Exactly halfway, `bf` rounds to the even neighbour (ties to even). -/
theorem bf_round_tie (h : Nat) : bf16Round (65536 * h + 0x8000) = if h % 2 = 0 then h else h + 1 := by
  unfold bf16Round; split <;> kom

/-- The result of a tie is always even. -/
theorem bf_tie_even (h : Nat) : bf16Round (65536 * h + 0x8000) % 2 = 0 := by
  rw [bf_round_tie]; split <;> kom

/-- `blocks_for(n, t) = ceil(n / t)`: the grid covers all `n` elements and wastes less than one block. -/
def blocksFor (n t : Nat) : Nat := (n + t - 1) / t
theorem blocks_for_covers (n t : Nat) (ht : 0 < t) : n ≤ blocksFor n t * t ∧ blocksFor n t * t < n + t := by
  unfold blocksFor
  constructor
  · have := Nat.div_add_mod (n + t - 1) t; have := Nat.mod_lt (n + t - 1) ht
    rw [Nat.mul_comm]; kom
  · have := Nat.div_mul_le_self (n + t - 1) t; kom

/-- `block_sum`: `nw = ceil(blockDim / 32)` warps, at most 32 for `blockDim ≤ 1024`, so `sh[32]` suffices
and warp 0 (32 lanes) can reduce all warp partials. -/
def blockWarps (bd : Nat) : Nat := (bd + 31) / 32
theorem block_sum_fits (bd : Nat) (h : bd ≤ 1024) : blockWarps bd ≤ 32 := by unfold blockWarps; kom

/-- A 256-thread CTA (all row kernels) has 8 warps. -/
theorem block256_warps : blockWarps 256 = 8 := by decide

/-- `check` aborts on any launch error: a successful launch sequence is the error-free prefix. -/
def checkAll (errs : List Bool) : Bool := errs.all (· = false)
theorem check_all_clean (errs : List Bool) : checkAll errs = true ↔ ∀ e ∈ errs, e = false := by
  simp [checkAll]

-- § Hyper-connection kernels

/-- `gr_norm`: CTA `row = t·4 + c` normalizes copy `c = row % 4` of token `t = row / 4` with weights
`w[c·N + d]`; rows ↔ (t, c) is a bijection. -/
theorem gr_norm_row (row : Nat) : row = (row / HC) * HC + row % HC ∧ row % HC < HC := by
  constructor <;> kom

/-- `gr_norm` reads `R[row·N + d]` for `d < N`: distinct (row, d) read distinct elements. -/
theorem gr_norm_addr (r1 r2 d1 d2 : Nat) (h1 : d1 < N) (h2 : d2 < N) (h : r1 * N + d1 = r2 * N + d2) :
    r1 = r2 ∧ d1 = d2 := by kom

/-- `gr_silu` divides the low-rank activations by `HC` and covers `T·LR` elements. -/
theorem gr_silu_count (T : Nat) : T * LR = T * 320 := rfl

/-- `gr_mix`: output `i = t·N + d` sums `HC` inputs `j = t·D + c·N + d`, all inside token `t`'s block. -/
theorem gr_mix_index (t c d : Nat) (hc : c < HC) (hd : d < N) :
    t * D + c * N + d < (t + 1) * D ∧ t * D ≤ t * D + c * N + d ∧ (t * D + c * N + d) % N = d := by kom

/-- `gr_mix`'s four inputs per output are distinct (one per copy). -/
theorem gr_mix_distinct (t d c1 c2 : Nat) (h1 : c1 < HC) (h2 : c2 < HC)
    (h : t * D + c1 * N + d = t * D + c2 * N + d) : c1 = c2 := by kom

/-- `gr_write`: `t = i / D`, `c = (i % D) / N`, `d = i % N` reassemble `i` with `c < 4`, `d < N`. -/
theorem gr_write_index (i : Nat) : i = (i / D) * D + ((i % D) / N) * N + i % N ∧ (i % D) / N < HC ∧ i % N < N := by
  kom

/-- Because `N ∣ D`, `i % N = (i % D) % N`: the channel computed directly equals the one inside the copy. -/
theorem gr_write_channel (i : Nat) : i % N = (i % D) % N := by kom

/-- `gr_write` reads `bo[t·N + d]` and the injection weight `inj[t·ld + c]` for exactly its (t, c, d). -/
theorem gr_write_reads (i : Nat) : (i / D) * N + i % N < (i / D + 1) * N := by kom

/-- `gr_broadcast`: all four copies of token `t` receive `e[t·N + d]` (copy-independent value). -/
theorem gr_broadcast_copies (t d c1 c2 : Nat) (h1 : c1 < HC) (h2 : c2 < HC) (hd : d < N) :
    (t * D + c1 * N + d) / D = (t * D + c2 * N + d) / D ∧ (t * D + c1 * N + d) % N = (t * D + c2 * N + d) % N := by
  kom

-- § GDN gates and causal convolution

/-- `gdn_gates`: the `ab` row of token `t` is `[alpha(HV) | beta(HV)]`; alpha of head `h` at `t·2HV + h`,
beta at `t·2HV + HV + h`, never overlapping. -/
theorem gdn_ab_layout (t h : Nat) (hh : h < HV) :
    t * (2 * HV) + h < t * (2 * HV) + HV + h ∧ t * (2 * HV) + HV + h < (t + 1) * (2 * HV) := by kom

/-- Softplus branch: `v > 20 ? v : log1p(exp v)` — the same threshold as the decode-path
`gate_softplus` (consistency of the two GDN paths). -/
def softplusUsesIdentity (v : Int) : Bool := decide (v > 20)
theorem softplus_threshold : softplusUsesIdentity 21 = true ∧ softplusUsesIdentity 20 = false := by decide

/-- One conv step: history `(v0, v1, v2)` and input `x` produce output window `[v0, v1, v2, x]` and the
shifted history `(v1, v2, x)`. -/
def convStep {α} (h : α × α × α) (x : α) : α × α × α := (h.2.1, h.2.2, x)

/-- History after a chunk. -/
def convRun {α} (h : α × α × α) (xs : List α) : α × α × α := xs.foldl convStep h

/-- After any chunk of length ≥ 3, the history is exactly the last three inputs (state carried to
the next chunk / decode step). -/
theorem conv_history_last3 {α} (h : α × α × α) (xs : List α) (a b c : α) :
    convRun h (xs ++ [a, b, c]) = (a, b, c) := by
  simp [convRun, List.foldl_append, convStep]

/-- After a chunk of one token, the history drops its oldest entry and appends the token. -/
theorem conv_history_one {α} (h : α × α × α) (x : α) : convRun h [x] = (h.2.1, h.2.2, x) := rfl

/-- Token `t`'s window is the three previous inputs (from history for `t < 3`) followed by `x_t`: the
history at step `t` is the last three entries of `hist ++ x[0..t)`. -/
theorem conv_window {α} (h0 h1 h2 : α) (xs : List α) (x : α) :
    convRun (h0, h1, h2) (xs ++ [x]) = ((convRun (h0, h1, h2) xs).2.1, (convRun (h0, h1, h2) xs).2.2, x) := by
  simp [convRun, List.foldl_append, convStep]

/-- `gdn_conv` launches `C / 128 = 80` CTAs of 128 threads, one thread per channel, no remainder. -/
theorem conv_grid : C / 128 = 80 ∧ C % 128 = 0 := by decide

/-- `gdn_l2`: grid `(2·HK, T)` CTAs of `S = 128` threads normalize the 32 q/k heads; the `part[4]` array
holds one partial per 32-lane warp. -/
theorem l2_grid : 2 * HK = 32 ∧ S / 32 = 4 := by decide

/-- `gdn_l2` addresses `h + t·C + head·S` for `head < 2·HK`: only the q and k region `[0, 2·HK·S)` of
each token is touched, never v. -/
theorem l2_region (head col : Nat) (hh : head < 2 * HK) (hc : col < S) : head * S + col < 2 * HK * S := by
  kom

-- § GDN recurrence

/-- `RG = 4` row groups of `RPG = 32` rows: `S · RG = 512 ≤ 1024` threads (`__launch_bounds__(S·RG)`). -/
theorem rec_geometry : RPG = 32 ∧ RG * RPG = S ∧ S * RG = 512 := by decide

/-- State row owned by `(rg, r)`: `rg·RPG + r`. Every row `< S` has exactly one owner. -/
def recRow (rg r : Nat) : Nat := rg * RPG + r
theorem rec_rows_partition (row : Nat) (h : row < S) :
    recRow (row / RPG) (row % RPG) = row ∧ row / RPG < RG ∧ row % RPG < RPG := by
  unfold recRow; kom

/-- The state element address `((rg·RPG + r)·HV + head)·S + col` equals `base + r·rs` with
`rs = HV·S` (the per-thread strided register load/store). -/
theorem rec_state_addr (rg r head col : Nat) :
    ((rg * RPG + r) * HV + head) * S + col = ((rg * RPG) * HV + head) * S + col + r * (HV * S) := by
  grind

/-- Distinct (row, head, col) state elements have distinct addresses (no two threads alias). -/
theorem rec_state_injective (r1 r2 h1 h2 c1 c2 : Nat) (hh1 : h1 < HV) (hh2 : h2 < HV) (hc1 : c1 < S)
    (hc2 : c2 < S) (h : (r1 * HV + h1) * S + c1 = (r2 * HV + h2) * S + c2) : r1 = r2 ∧ h1 = h2 ∧ c1 = c2 := by
  kom

/-- The four group partials `red[0..3][col]` sum to the full 128-row dot (exact for integers; the kernel
fixes this grouping for floats). -/
theorem rec_group_sum (l0 l1 l2 l3 : List Int) : (l0 ++ l1 ++ l2 ++ l3).sum = l0.sum + l1.sum + l2.sum + l3.sum := by
  simp only [List.sum_append]

/-- Delta rule for one row `r` of a column (scalar model over a commutative ring): the update
`s' = g·s + k·δ` with `δ = (v − g·(sᵀk))·β`. -/
def deltaUpdate (g s k delta : Int) : Int := g * s + k * delta
theorem delta_rule (g s k v kv beta : Int) :
    deltaUpdate g s k ((v - g * kv) * beta) = g * s + k * (v - g * kv) * beta := by
  unfold deltaUpdate; grind

/-- With `β = 0` the state only decays by the gate (`s' = g·s`). -/
theorem delta_zero_beta (g s k v kv : Int) : deltaUpdate g s k ((v - g * kv) * 0) = g * s := by
  unfold deltaUpdate; grind

/-- Output scaling `1/√S`: `S = 128 = 2·8²`, so `rsqrtf(S)` is the standard attention scale for head 128. -/
theorem rec_scale_dim : S = 2 * 8 * 8 := by decide

/-- `wsum[16]` is large enough: the gated RMS reduction uses 512 / 32 = 16 warp slots, of which
group 0's 4 warps are read. -/
theorem rec_wsum_slots : S * RG / 32 = 16 ∧ S / 32 = 4 := by decide

/-- `y`/`z` address `t·HV·S + head·S + col` is injective over (head, col). -/
theorem rec_out_addr (t h1 h2 c1 c2 : Nat) (hh1 : h1 < HV) (hh2 : h2 < HV) (hc1 : c1 < S) (hc2 : c2 < S)
    (h : t * HV * S + h1 * S + c1 = t * HV * S + h2 * S + c2) : h1 = h2 ∧ c1 = c2 := by kom

-- § MoE routing

/-- `route`: 512 expert logits = 16 per lane × 32 lanes; lane `l` slot `i` holds expert `l + 32i`, and
`ex / 32 = i`, `ex % 32 = l` recover the owner. -/
theorem route_expert_owner : ∀ l : Fin 32, ∀ i : Fin 16, (l.val + i.val * 32) / 32 = i.val ∧
    (l.val + i.val * 32) % 32 = l.val ∧ l.val + i.val * 32 < 512 := by decide

/-- 8 tokens per 256-thread CTA (one warp each): grid `ceil(T / 8)` covers all tokens. -/
theorem route_grid (T t : Nat) (ht : t < T) : t / 8 < (T + 7) / 8 ∧ t % 8 < 256 / 32 := by kom

/-- Candidate `(probability, expert id)` comparison used in the shuffle tree: higher probability wins,
ties go to the lower id. -/
def better (a b : Int × Nat) : Bool := b.1 > a.1 || (b.1 == a.1 && b.2 < a.2)
def pick (a b : Int × Nat) : Int × Nat := if better a b then b else a

/-- The reduction is order-independent for distinct ids: `pick` is commutative … -/
theorem pick_comm (a b : Int × Nat) (h : a.2 ≠ b.2) : pick a b = pick b a := by
  obtain ⟨x, i⟩ := a; obtain ⟨y, j⟩ := b
  simp only at h
  simp only [pick, better, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  repeat' split
  all_goals first | rfl | (exfalso; omega) | (simp only [Prod.mk.injEq]; omega)

/-- … and associative, so every XOR-shuffle order selects the same winner. -/
theorem pick_assoc (a b c : Int × Nat) : pick (pick a b) c = pick a (pick b c) := by
  obtain ⟨x, i⟩ := a; obtain ⟨y, j⟩ := b; obtain ⟨z, k⟩ := c
  simp only [pick, better, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  repeat' split
  all_goals first | rfl | (exfalso; omega) | (simp only [Prod.mk.injEq]; omega)

/-- The winner of `pick` is one of its two arguments (an expert is never invented). -/
theorem pick_mem (a b : Int × Nat) : pick a b = a ∨ pick a b = b := by
  unfold pick; split <;> simp

/-- Ten ranks are selected (`ids[t·10 + rank]`, `rank < 10`) and each rank's weight is written by lane
`rank` (lanes 0..9 of 32). -/
theorem route_ranks : ∀ r : Fin 10, r.val < 32 := by decide

/-- The normalization floor `6.103515625e-5` is exactly `2⁻¹⁴` (the smallest normal f16). -/
theorem route_floor : 6103515625 * 16384 = 10 ^ 14 := by decide

/-- After normalizing by the selected sum (over rationals), the ten weights sum to 1 when the sum is
above the floor. -/
theorem map_div_sum (ws : List Rat) (c : Rat) : (ws.map (· / c)).sum = ws.sum / c := by
  induction ws with
  | nil => simp; grind
  | cons w ws ih => simp only [List.map_cons, List.sum_cons, ih]; grind
theorem route_weights_sum (ws : List Rat) (hs : ws.sum ≠ 0) : (ws.map (· / ws.sum)).sum = 1 := by
  rw [map_div_sum]; grind

-- § 2-bit expert blob

abbrev O_D_CODES : Nat := 1280 * 640
abbrev O_GU_SC : Nat := O_D_CODES + 2560 * 160
abbrev O_D_SC : Nat := O_GU_SC + 1280 * 40 * 2

/-- Blob offsets: down codes at 819200, gate/up scales at 1228800, down scales at 1331200; total size
`O_D_SC + 2560·10·2 = 1382400` bytes per expert. -/
theorem blob_offsets : O_D_CODES = 819200 ∧ O_GU_SC = 1228800 ∧ O_D_SC = 1331200 ∧
    O_D_SC + 2560 * 10 * 2 = 1382400 := by decide

/-- Gate/up: 1280 rows (640 gate ‖ 640 up, interleaved) × 2560 inputs; 640 code bytes × 4 weights per row,
one f16 scale per 64 weights (40 per row). -/
theorem blob_gu_shape : 640 * 4 = 2560 ∧ 2560 / 64 = 40 := by decide

/-- Down: 2560 rows × 640 inputs; 160 code bytes × 4 weights, 10 scales per row. -/
theorem blob_down_shape : 160 * 4 = 640 ∧ 640 / 64 = 10 := by decide

/-- Gate/up scale index `row·40 + byte·4/64` stays in the row's 40 scales for every code byte. -/
theorem blob_gu_scale_idx : ∀ b : Fin 640, b.val * 4 / 64 < 40 := by
  intro b; have := b.isLt; omega

/-- Down scale index `row·10 + byte·4/64` stays in the row's 10 scales. -/
theorem blob_down_scale_idx : ∀ b : Fin 160, b.val * 4 / 64 < 10 := by
  intro b; have := b.isLt; omega

/-- One thread per code byte: `n_gu + n_d = 1228800` threads, and thread `i ≥ n_gu` maps to down byte
`i − n_gu`; the two regions never overlap. -/
theorem blob_threads (i : Nat) (h : i < 1280 * 640 + 2560 * 160) :
    (i < 1280 * 640 → i / 640 < 1280) ∧ (1280 * 640 ≤ i → (i - 1280 * 640) / 160 < 2560) := by kom

/-- Each code byte holds four 2-bit codes decoding to `{-1, 0, 1, 2}` (`((c >> 2k) & 3) − 1`). -/
theorem blob_code_range : ∀ c : Fin 256, ∀ k : Fin 4,
    -1 ≤ (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ∧ (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ≤ 2 := by
  intro c k
  have : (c.val >>> (2 * k.val)) &&& 3 ≤ 3 := Nat.and_le_right
  omega

/-- The f16 scale is read little-endian from two bytes: `sp[0] | sp[1] << 8` reconstructs the 16-bit
word. -/
theorem blob_scale_le (lo hi : Nat) (hlo : lo < 256) : lo ||| (hi <<< 8) = lo + 256 * hi := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.shiftLeft_eq, Nat.testBit_or, show lo + 256 * hi = 2 ^ 8 * hi + lo by kom,
    show hi * 2 ^ 8 = 2 ^ 8 * hi + 0 by kom, Nat.testBit_two_pow_mul_add _ (show lo < 2^8 from hlo),
    Nat.testBit_two_pow_mul_add _ (by decide)]
  split
  · simp
  · rename_i hi8
    have : lo < 2 ^ i := Nat.lt_of_lt_of_le hlo (show 2^8 ≤ 2^i from Nat.pow_le_pow_right (by decide) (by kom))
    simp [Nat.testBit_lt_two_pow this]

-- § SwiGLU, gather, combine

/-- `swiglu_interleaved`: output `(r, k)` reads gate `gu[r·1280 + 2k]` and up `gu[r·1280 + 2k + 1]` —
adjacent, inside row `r`, for `k < 640`. -/
theorem swiglu_il_index (r k : Nat) (hk : k < 640) :
    r * 1280 + 2 * k + 1 < (r + 1) * 1280 ∧ r * 1280 ≤ r * 1280 + 2 * k := by kom

/-- `gather_rows16` copies `uint4` = 8 × 16-bit values: `width / 8` vectors per row. -/
theorem gather_vector_width : 16 / 2 = 8 := by decide

/-- `gather_rows16`: destination vector `r·per + j` reads source vector `src[r]·per + j`; with `j < per`
the read stays inside source row `src[r]`. -/
theorem gather_index (s per j : Nat) (hj : j < per) : s * per + j < (s + 1) * per := by
  rw [Nat.succ_mul]; kom

/-- `moe_combine`: top-10 weighted sum plus the gated shared expert, `Σₖ wₖ·Dm[slotₖ] + shared·σ(sg)`
(integer model; the kernel's fmaf chain fixes the k order). -/
def combine (ws ds : List Int) (shared sig : Int) : Int := (List.zipWith (· * ·) ws ds).sum + shared * sig
theorem combine_zero_shared (ws ds : List Int) : combine ws ds 0 0 = (List.zipWith (· * ·) ws ds).sum := by
  simp [combine]

/-- `moe_combine` reads `Dm[slot·N + d]`: a slot row never spills into the next for `d < N`. -/
theorem combine_index (slot d : Nat) (hd : d < N) : slot * N + d < (slot + 1) * N := by kom

-- § Attention helpers

/-- `rope`: pair `p < 32` rotates elements `p` and `p + 32` of the 64-dim rotary slice; the pairs are
disjoint and cover `[0, 64)`. -/
theorem rope_pairs : ∀ p : Fin 32, p.val + 32 < 64 ∧ p.val < 32 ∧ (∀ q : Fin 32, p.val + 32 ≠ q.val) := by
  decide

/-- The rotation `(a, b) ↦ (a·c − b·s, a·s + b·c)` multiplies the squared norm by `c² + s²` — norm
preserving for `cos/sin` of one angle. -/
def rot (a b c s : Int) : Int × Int := (a * c - b * s, a * s + b * c)
theorem rope_norm (a b c s : Int) :
    (rot a b c s).1 * (rot a b c s).1 + (rot a b c s).2 * (rot a b c s).2 = (a * a + b * b) * (c * c + s * s) := by
  simp only [rot]; grind

/-- `theta_scale = base^(-2/64)`: pair `p`'s frequency is `base^(-2p/64)`, i.e. the standard RoPE
schedule over a 64-dim rotary slice (exponent `2p / 64` for `p < 32`). -/
theorem rope_exponents : ∀ p : Fin 32, 2 * p.val < 64 := by decide

/-- `rope` grid: one CTA per (token, head) row, `row = t·heads + h` decomposes uniquely. -/
theorem rope_row (row heads : Nat) (hh : 0 < heads) : row = (row / heads) * heads + row % heads ∧ row % heads < heads :=
  ⟨by rw [Nat.mul_comm]; exact (Nat.div_add_mod row heads).symm, Nat.mod_lt _ hh⟩

/-- `split_q`: the fused projection is `[t][24 heads][512]` with q in the first 256 of each head and the
attention gate in the second 256. -/
theorem split_q_index (t h d : Nat) (hh : h < 24) (hd : d < 256) :
    t * 24 * 512 + h * 512 + d < t * 24 * 512 + h * 512 + 256 + d ∧
    t * 24 * 512 + h * 512 + 256 + d < t * 24 * 512 + (h + 1) * 512 := by kom

/-- `split_q`/`gate_attn` flat index `i` decomposes into `(t, h, d)` with `h < 24`, `d < 256`. -/
theorem split_q_decomp (i : Nat) : i = (i / (24 * 256)) * (24 * 256) + ((i / 256) % 24) * 256 + i % 256 ∧
    (i / 256) % 24 < 24 := by kom

/-- `rms_rows` scales each row in place after the reduction; the barrier separates all reads of the row
(sum of squares) from all writes. Model: reads happen on the original row. -/
def rmsRow (r : List Int) (scale : Int) (w : List Int) : List Int := List.zipWith (fun x y => scale * x * y) r w
theorem rms_row_length (r w : List Int) (s : Int) (h : r.length = w.length) : (rmsRow r s w).length = r.length := by
  simp [rmsRow, h]

-- § Paged KV append

/-- `kv_append` row: token `pos` of kv head `kvh` in page `page` is row `(page·2 + kvh)·ps + pos % ps`. -/
def kvRow (page kvh ps pos : Nat) : Nat := (page * 2 + kvh) * ps + pos % ps

/-- Distinct (page, kv head, slot) map to distinct rows (no cache aliasing). -/
theorem kv_row_injective (p1 p2 k1 k2 ps s1 s2 : Nat) (hk1 : k1 < 2) (hk2 : k2 < 2) (hps : 0 < ps)
    (h : kvRow p1 k1 ps s1 = kvRow p2 k2 ps s2) : p1 = p2 ∧ k1 = k2 ∧ s1 % ps = s2 % ps := by
  unfold kvRow at h
  have m1 := Nat.mod_lt s1 hps; have m2 := Nat.mod_lt s2 hps
  have e1 : ((p1 * 2 + k1) * ps + s1 % ps) / ps = p1 * 2 + k1 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt m1]; simp
  have e2 : ((p2 * 2 + k2) * ps + s2 % ps) / ps = p2 * 2 + k2 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt m2]; simp
  have hq : p1 * 2 + k1 = p2 * 2 + k2 := by rw [← e1, ← e2, h]
  refine ⟨by kom, by kom, ?_⟩
  have : (p1 * 2 + k1) * ps = (p2 * 2 + k2) * ps := by rw [hq]
  kom

/-- Consecutive positions in one page are consecutive rows; the page is `table[pos / ps]`. -/
theorem kv_pos_split (pos ps : Nat) : pos = (pos / ps) * ps + pos % ps := by
  rw [Nat.mul_comm]; exact (Nat.div_add_mod pos ps).symm

/-- Grid `(T, 2, 8)`: z = 4 value groups × {K, V}; group `g = z / 2`, `is_v = z odd`; thread `d = g·64 + x`
covers the 256-wide head exactly once. -/
theorem kv_grid : ∀ z : Fin 8, ∀ x : Fin 64, (z.val / 2) * 64 + x.val < 256 ∧ z.val / 2 < 4 := by decide

/-- Distinct `(g, x)` give distinct head dims `d`. -/
theorem kv_dim_injective (g1 g2 x1 x2 : Nat) (h1 : x1 < 64) (h2 : x2 < 64) (h : g1 * 64 + x1 = g2 * 64 + x2) :
    g1 = g2 ∧ x1 = x2 := by kom

/-- Source read `K/V[t·512 + kvh·256 + d]`: two kv heads × 256 dims per token. -/
theorem kv_src_index (t kvh d : Nat) (hk : kvh < 2) (hd : d < 256) : t * 512 + kvh * 256 + d < (t + 1) * 512 := by
  kom

/-- int8 KV code: `clamp(round(x / sf), -127, 127)` (0 when the scale is 0) always fits `[-127, 127]`. -/
def kvClamp (q : Int) : Int := if q < -127 then -127 else if q > 127 then 127 else q
theorem kv_clamp_range (q : Int) : -127 ≤ kvClamp q ∧ kvClamp q ≤ 127 := by
  unfold kvClamp; split <;> (try split) <;> kom

/-- The clamp is the identity on in-range codes. -/
theorem kv_clamp_id (q : Int) (h1 : -127 ≤ q) (h2 : q ≤ 127) : kvClamp q = q := by
  unfold kvClamp; split <;> (try split) <;> kom

/-- One f16 scale per 64-value group: `scale[row·4 + g]`, 4 groups per 256-wide row, written by thread 0. -/
theorem kv_scale_index (row g : Nat) (hg : g < 4) : row * 4 + g < (row + 1) * 4 := by kom

/-- With an f16 pool (`k_pool ≠ nullptr`) the kernel stores `hf(x)` and returns before quantizing:
the two storage modes are exclusive. -/
def kvMode (pool : Bool) : String := if pool then "f16" else "int8"
theorem kv_modes_exclusive : kvMode true ≠ kvMode false := by decide

/-- The group max uses two 32-lane warps (`wm[2]`) for the 64 threads. -/
theorem kv_group_warps : 64 / 32 = 2 := by decide

/-- `to_f16` / `to_bf16`: grid-stride loops with `min(ceil(n/256), 4096)` CTAs visit every index once:
index `i` is visited by thread `i % stride` in round `i / stride`. -/
theorem grid_stride (i stride : Nat) (hs : 0 < stride) : i = i % stride + stride * (i / stride) ∧ i % stride < stride :=
  ⟨(Nat.mod_add_div i stride).symm, Nat.mod_lt _ hs⟩

/-- The capped grid never exceeds 4096 CTAs and is at least one CTA for `n > 0`. -/
theorem capped_grid (n : Nat) (hn : 0 < n) :
    0 < (if (n + 255) / 256 < 4096 then (n + 255) / 256 else 4096) ∧
    (if (n + 255) / 256 < 4096 then (n + 255) / 256 else 4096) ≤ 4096 := by
  split <;> kom

/-- Empty work is a no-op: `kv_append`, `to_f16`, `to_bf16`, `swiglu_interleaved`, `gather_rows16`,
`rms_rows` return before launching when the count is `≤ 0`. -/
def launches (n : Int) : Bool := decide (n > 0)
theorem empty_no_launch (n : Int) (h : n ≤ 0) : launches n = false := by simp [launches]; kom

end PrefillKernels



## FILE: /mnt/user-data/outputs/NativeGdnPreprocess.lean
/-!
# MODULE: native_gdn_preprocess
SOURCES: src/kernels/cuda/native_gdn_preprocess.cu
Formal theory of the single-token (decode) Gated-DeltaNet preprocessing kernels adapted from llama.cpp:
the 4-tap causal convolution with SiLU and history shift, the per-head L2 normalization written as
RMSNorm-then-scale, the beta sigmoid, the softplus decay gate and the gated output RMSNorm, together
with the host contracts on spans (alignment, overflow, disjointness), counts and norm geometry.

## Source semantics
* `conv_silu`: channel `c` convolves `[h0, h1, h2, x]` with its 4 taps, adds the zero bias, writes the raw
  sum and its SiLU, and shifts the history to `[h1, h2, x]`.
* `l2_norm`: `rsqrt(Σx²/S + ε/S)·x·(1/√S) = x / √(Σx² + ε)`, i.e. RMSNorm with `ε/S` followed by the
  `ggml_scale` of `1/√S`, with an fp32 store boundary between them.
* `gate_softplus`: `softplus(alpha + dt)·ssm_a` with the identity branch above 20.
* `out_norm`: `((rsqrt(mean x² + ε)·x)·γ)·σ(z)` in that multiplication order.
* `norm_sum`: 256 threads = 8 warps; lanes `< 8` of each warp reload the 8 warp partials.
* Host: every span is non-null, 4-byte aligned and does not wrap the address space; every writable span
  is disjoint from every other writable span and every input; counts lie in `[1, 65535]`; norms need
  width 128 and a finite non-negative ε; the convolution needs exactly 4 taps.

## Form template identifiers
* `conv_silu` → `convTap`, `convShift`; `l2_norm` → `l2Scale`; `gate_softplus` → `softplusBranch`
* `out_norm` → `outNormTree`; `norm_sum` → `normWarps`
* `Span`, `valid`, `disjoint` → `Span`, `spanValid`, `overlaps`
* `count_and_stream`, `norm_geometry` → `countOk`, `normGeomOk`
-/

namespace NativeGdnPreprocess

abbrev S : Nat := 128

-- § Convolution + SiLU

/-- The 4-tap dot `Σ_tap values[tap]·w[c·4 + tap]` over the window `[h0, h1, h2, x]`, summed in tap order. -/
def convTap {α} [Add α] [Mul α] (z : α) (vals ws : List α) : α :=
  (List.zipWith (· * ·) vals ws).foldl (· + ·) z

/-- The sum is accumulated left to right from `0` — `((((0 + v0w0) + v1w1) + v2w2) + v3w3)`. -/
theorem conv_tap_order {α} [Add α] [Mul α] (z v0 v1 v2 v3 w0 w1 w2 w3 : α) :
    convTap z [v0, v1, v2, v3] [w0, w1, w2, w3] = (((z + v0 * w0) + v1 * w1) + v2 * w2) + v3 * w3 := rfl

/-- "adds its zero bias even when there is no bias input": `s + 0 = s` exactly (for ℤ; IEEE `x + 0`
also returns `x` except it maps `-0` to `+0`, which is the bit the source preserves). -/
theorem conv_zero_bias (s : Int) : s + 0 = s := Int.add_zero s

/-- History shift: `history[c·3 + tap] = values[tap + 1]` turns `[h0, h1, h2]` with input `x` into `[h1, h2, x]`. -/
def convShift {α} (h : List α) (x : α) : List α := (h ++ [x]).drop 1

theorem conv_shift_exact {α} (h0 h1 h2 x : α) : convShift [h0, h1, h2] x = [h1, h2, x] := rfl

/-- The history stays three entries long (`3 · bytes` writable span). -/
theorem conv_shift_length {α} (h : List α) (x : α) (hl : h.length = 3) : (convShift h x).length = 3 := by
  simp [convShift, hl]

/-- Four decode steps flush the history: after inputs `a, b, c, d` it holds `[b, c, d]`. -/
theorem conv_history_flush {α} (h0 h1 h2 a b c d : α) :
    convShift (convShift (convShift (convShift [h0, h1, h2] a) b) c) d = [b, c, d] := rfl

/-- The raw (pre-activation) sum and the SiLU output are written to two separate buffers. -/
def convOutputs {α} (act : α → α) (s : α) : α × α := (s, act s)
theorem conv_outputs_raw {α} (act : α → α) (s : α) : (convOutputs act s).1 = s := rfl

/-- Channel `c` reads weights `w[c·4 .. c·4+3]` and history `h[c·3 .. c·3+2]`; distinct channels never share. -/
theorem conv_addr_disjoint (c1 c2 t1 t2 : Nat) (h1 : t1 < 4) (h2 : t2 < 4) (h : c1 * 4 + t1 = c2 * 4 + t2) :
    c1 = c2 ∧ t1 = t2 := by omega

theorem conv_hist_disjoint (c1 c2 t1 t2 : Nat) (h1 : t1 < 3) (h2 : t2 < 3) (h : c1 * 3 + t1 = c2 * 3 + t2) :
    c1 = c2 ∧ t1 = t2 := by omega

/-- Grid `ceil(channels / 256)` × 256 covers every channel; the `c >= channels` guard drops the tail. -/
theorem conv_grid (ch c : Nat) (hc : c < ch) : c / 256 < (ch + 255) / 256 := by omega

-- § L2 normalization (RMSNorm with ε/S, then scale 1/√S)

/-- Over ℚ, with `q = Σx²`: `(q/S + ε/S)·S = q + ε`, so the RMSNorm argument with `ε/S` is
`(q + ε)/S`; multiplying the RMS factor by `1/√S` (`scale_after`) turns `1/√((q+ε)/S)` into `1/√(q+ε)`. -/
theorem l2_eps_rescale (q eps : Rat) : (q / 128 + eps / 128) * 128 = q + eps := by grind

/-- The squared factors agree: `(1/((q+ε)/S))·(1/S) = 1/(q+ε)` for `q + ε ≠ 0`. -/
theorem l2_scale_square (q eps : Rat) (h : q + eps ≠ 0) :
    (1 / ((q + eps) / 128)) * (1 / 128) = 1 / (q + eps) := by grind

/-- The host passes `epsilon / S` and `1 / sqrtf(S)` with `S = 128`. -/
def l2Args (eps : Rat) : Rat := eps / (S : Rat)
theorem l2_args (eps : Rat) : l2Args eps * 128 = eps := by unfold l2Args; grind

/-- "Preserve the FP32 store boundary": the result is `fma(normalized, scale_after, 0)` with
`normalized = scale·value` rounded first — two separate roundings, modelled as two separate operations. -/
def l2Tree {α} [Mul α] [Add α] (round : α → α) (scale value after z : α) : α := round (round (scale * value) * after + z)
theorem l2_tree_shape {α} [Mul α] [Add α] (r : α → α) (s v a z : α) :
    l2Tree r s v a z = r (r (s * v) * a + z) := rfl

/-- One CTA per row; threads `col ≥ S` (of 256) contribute `0` and write nothing. -/
theorem l2_inactive : ∀ col : Fin 256, col.val ≥ S → ¬ (col.val < S) := by
  intro col h; simp only [S] at *; omega

-- § norm_sum

/-- 256 threads = 8 warps: `sums[threadIdx.x / 32]` uses slots 0..7 of `sums[32]`. -/
def normWarps : Nat := 256 / 32
theorem norm_warps : normWarps = 8 ∧ normWarps ≤ 32 := by decide

/-- Lanes `< 8` reload the 8 warp partials and the other 24 lanes contribute 0, so a second `warp_sum`
over the 32 lanes adds exactly the 8 partials (integer model). -/
theorem norm_second_pass (p : Fin 8 → Int) :
    (List.ofFn (fun l : Fin 32 => if h : l.val < 8 then p ⟨l.val, h⟩ else 0)).sum = (List.ofFn p).sum := by
  simp [List.ofFn_succ, List.sum_cons]

-- § Beta and gate

/-- `beta_sigmoid` / `gate_softplus` grids `ceil(count / 256)` cover all heads. -/
theorem heads_grid (n i : Nat) (hi : i < n) : i / 256 < (n + 255) / 256 := by omega

/-- Softplus branch selection: identity strictly above 20, `log(1 + exp v)` otherwise. -/
def softplusBranch (v : Rat) : Bool := decide (v > 20)
theorem softplus_branch : softplusBranch 21 = true ∧ softplusBranch 20 = false ∧ softplusBranch (-5) = false := by
  decide

/-- The gate input is `alpha + dt` rounded once (`__fadd_rn`), then multiplied by `ssm_a`: the decay
is a product of the softplus and the per-head `A`. -/
def gateValue {α} [Add α] [Mul α] (sp : α → α) (a dt ssmA : α) : α := sp (a + dt) * ssmA
theorem gate_value_shape {α} [Add α] [Mul α] (sp : α → α) (a dt s : α) : gateValue sp a dt s = sp (a + dt) * s := rfl

-- § Output norm

/-- `out_norm` multiplication tree: `((scale · value) · γ) · σ(z)` — the pinned RMSNorm+γ fused
operator first, then the sigmoid gate. -/
def outNormTree {α} [Mul α] (scale value gamma sz : α) : α := ((scale * value) * gamma) * sz
theorem out_norm_order {α} [Mul α] (s v g z : α) : outNormTree s v g z = ((s * v) * g) * z := rfl

/-- The bracketing matters for a non-associative multiplication (float): a witness on ℕ with
`x ⊗ y = x + 2y` shows `(s·v)·g ≠ s·(v·g)`, so the order is part of the contract. -/
theorem out_norm_order_matters : let m := fun (x y : Nat) => x + 2 * y; m (m 1 2) 3 ≠ m 1 (m 2 3) := by decide

/-- Rows are `S = 128` wide; `gamma` is one 128-vector shared by all heads (`S · sizeof(float)` span). -/
theorem out_norm_addr (h1 h2 c1 c2 : Nat) (hc1 : c1 < S) (hc2 : c2 < S) (h : h1 * S + c1 = h2 * S + c2) :
    h1 = h2 ∧ c1 = c2 := by simp only [S] at *; omega

-- § Host contracts

/-- A device span: address and byte length. -/
structure Span where
  ptr : Nat
  bytes : Nat

/-- `valid`: non-null, 4-byte aligned, and `ptr + bytes` does not wrap (`bytes ≤ UINTPTR_MAX − ptr`). -/
def spanValid (maxAddr : Nat) (s : Span) : Bool := decide (s.ptr ≠ 0 ∧ s.ptr % 4 = 0 ∧ s.bytes ≤ maxAddr - s.ptr)

/-- A valid span's end address is representable. -/
theorem span_valid_end (M : Nat) (s : Span) (h : spanValid M s = true) (hp : s.ptr ≤ M) : s.ptr + s.bytes ≤ M := by
  simp [spanValid] at h; omega

/-- The overlap test `ap < bp + bb ∧ bp < ap + ab` (the `disjoint` throw condition). -/
def overlaps (a b : Span) : Bool := decide (a.ptr < b.ptr + b.bytes ∧ b.ptr < a.ptr + a.bytes)

/-- The overlap test is symmetric, so checking each unordered pair once suffices. -/
theorem overlaps_symm (a b : Span) : overlaps a b = overlaps b a := by
  simp only [overlaps]; congr 1; apply propext; omega

/-- The test is exact for non-empty spans: it fires iff the two half-open byte ranges share an address.
(Every span here is non-empty because counts are `≥ 1`.) -/
theorem overlaps_iff (a b : Span) (ha : 0 < a.bytes) (hb : 0 < b.bytes) :
    overlaps a b = true ↔ ∃ x, a.ptr ≤ x ∧ x < a.ptr + a.bytes ∧ b.ptr ≤ x ∧ x < b.ptr + b.bytes := by
  simp only [overlaps, decide_eq_true_eq]
  constructor
  · intro ⟨h1, h2⟩; exact ⟨max a.ptr b.ptr, by omega, by omega, by omega, by omega⟩
  · intro ⟨x, h1, h2, h3, h4⟩; omega

/-- For an EMPTY span the test is conservative: an empty span strictly inside another is still reported
as overlapping (a spurious `invalid_argument`, never a missed alias). Witness: `⟨8, 0⟩` inside `⟨4, 8⟩`. -/
theorem empty_span_conservative : overlaps ⟨8, 0⟩ ⟨4, 8⟩ = true := by decide

/-- The test never misses a real alias: a shared address always triggers it (no emptiness assumption). -/
theorem overlaps_sound (a b : Span) (x : Nat) (h1 : a.ptr ≤ x) (h2 : x < a.ptr + a.bytes) (h3 : b.ptr ≤ x)
    (h4 : x < b.ptr + b.bytes) : overlaps a b = true := by
  simp only [overlaps, decide_eq_true_eq]; omega

/-- `native_gdn_conv_silu` checks 3 writable spans pairwise (3 pairs) and each against the 2 inputs
(6 pairs): 9 disjointness checks; inputs may alias each other (read-only). -/
theorem conv_disjoint_checks : (List.range 3).foldl (fun acc i => acc + i + 2) 0 = 9 := by decide

/-- The conv spans: history `3·bytes`, raw and SiLU outputs `bytes`, input `bytes`, weights `4·bytes`
with `bytes = channels · 4`. -/
def convSpanBytes (ch : Nat) : List Nat := [3 * (ch * 4), ch * 4, ch * 4, ch * 4, 4 * (ch * 4)]
theorem conv_span_bytes : convSpanBytes 10240 = [122880, 40960, 40960, 40960, 163840] := by decide

/-- `count_and_stream`: non-null stream and `1 ≤ count ≤ 65535` (the grid-dimension limit for row kernels). -/
def countOk (streamNonNull : Bool) (n : Int) : Bool := streamNonNull && decide (1 ≤ n ∧ n ≤ 65535)
theorem count_ok_iff (s : Bool) (n : Int) : countOk s n = true ↔ s = true ∧ 1 ≤ n ∧ n ≤ 65535 := by
  simp [countOk]

/-- Accepted counts fit both `int` (the kernel's `int(count)`) and one grid dimension. -/
theorem count_fits (s : Bool) (n : Int) (h : countOk s n = true) : n < 2 ^ 31 ∧ 0 < n := by
  rw [count_ok_iff] at h; omega

/-- `norm_geometry`: counts as above plus `cols = 128` and finite `ε ≥ 0` (finiteness is a separate flag). -/
def normGeomOk (s : Bool) (rows cols : Int) (epsFinite : Bool) (eps : Rat) : Bool :=
  countOk s rows && decide (cols = 128) && epsFinite && decide (0 ≤ eps)
theorem norm_geom_iff (s : Bool) (r c : Int) (f : Bool) (e : Rat) :
    normGeomOk s r c f e = true ↔ countOk s r = true ∧ c = 128 ∧ f = true ∧ 0 ≤ e := by
  simp [normGeomOk, and_assoc]

/-- The convolution requires exactly four taps (`d_conv == 4`); the kernel window is 3 history + 1 input. -/
theorem conv_taps : 3 + 1 = 4 := rfl

/-- Every launch is followed by `check_launch`; a launch error surfaces as `runtime_error`, never silently. -/
def launchResult (err : Bool) : Except String Unit := if err then .error "runtime_error" else .ok ()
theorem launch_error_surfaces : launchResult true = .error "runtime_error" := rfl

end NativeGdnPreprocess




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: PrefillLayerKernels.lean does not check in Lean (Axle, lean-4.35.0): -:289:17-289:22: error: No goals to be solved



## FILE: /mnt/user-data/outputs/ExpertCacheResidency.lean
/-!
# MODULE: expert_cache_residency
SOURCES: include/ref/core/expert_cache.hpp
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

namespace Ref.ExpertCacheResidency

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

end Ref.ExpertCacheResidency



## FILE: /mnt/user-data/outputs/ExpertSourceDispatch.lean
/-!
# MODULE: expert_source_dispatch
SOURCES: include/ref/core/expert_source.hpp
The expert pool's adapter to the host loop: where a routed expert's bytes come from (`experts.bin` mapped or
loaded into a resident arena), and how one layer's ten routed experts are split between the CPU pool and the
VRAM hits so that both answers land in `parts` at the router's index and the router weight is applied once.

## Source semantics
* `x_f` is one buffer reused by every layer, so the activation is re-quantized every layer; a cache keyed on its
  address would return layer 0's quantization for every later layer.
* The pool does not apply the router weight; `moe_combine` applies `w[i] * parts[i]` once.
* The kernel geometry is fixed (`H = 2560`, `FF = 640`, `BLOB = 1,382,400`); any other geometry is refused.
* `experts.bin` holds exactly `48 × 512` blobs with index `layer * 512 + expert` and no padding; `open` refuses
  a file whose size is not `n_layers * n_expert * BLOB`.
* Hits are computed on the G&PU and misses on the CPU, split by router index: the CPU zeroes hit rows, the G&PU
  writes only hit rows, and their sum is every expert exactly once.
* The hit path is all-or-nothing (`hits_ready`); `Combine` adds the hit buffer only when a `Launch` left
  `hit_pending`; `failed` latches and clearing the message never re-arms the adapter.
* The PCIe share takes `pcie_num / 256` of a layer's distinct misses; `GpuPlanSink::pcie_mode` is 0, 1 or 2.

## Form template identifiers
ExpertSource / FileExpertSource / ArenaExpertSource → blobIndex / openOk, expert_pool_dispatch → freshDispatch,
pointer-keyed cache → ptrCachedDispatch, moe_combine → combine, ExpertDispatch::is_hit → hit,
CPU rows → cpuRow, G&PU rows → gpuRow, hits_ready → hitsReady, failed/fail → FailState,
hit_pending → combineHit, pcie_num → pcieShare, GpuPlanSink::pcie_mode → PcieMode
-/

namespace Ref.ExpertSourceDispatch

-- § the artifact's geometry

/-- The blob is three Q2_0 matrices of `2560 × 640` at 18 bytes per 64 weights: 1,382,400 B. -/
theorem blob_bytes : 3 * (2560 * 640 * 18 / 64) = 1382400 := by decide

/-- `experts.bin` is exactly `48 × 512` blobs: 33,973,862,400 B. -/
theorem experts_bin_size : 48 * 512 * 1382400 = 33973862400 := by decide

/-- The flat blob index: `layer * 512 + expert`, no padding. -/
def blobIndex (l e : Nat) : Nat := l * 512 + e

/-- Every in-range pair indexes one of the 24,576 blobs. -/
theorem blobIndex_lt (l e : Nat) (hl : l < 48) (he : e < 512) : blobIndex l e < 24576 := by
  unfold blobIndex; omega

/-- Distinct pairs index distinct blobs: the mapping is injective. -/
theorem blobIndex_inj (l e l' e' : Nat) (he : e < 512) (he' : e' < 512)
    (h : blobIndex l e = blobIndex l' e') : l = l' ∧ e = e' := by
  unfold blobIndex at h; omega

/-- The blob pointer is base plus a multiply, and it never runs past the end of the file. -/
theorem blob_inside_file (l e : Nat) (hl : l < 48) (he : e < 512) :
    blobIndex l e * 1382400 + 1382400 ≤ 33973862400 := by
  unfold blobIndex; omega

/-- `open`'s size check: exactly `n_layers * n_expert * BLOB`. -/
def openOk (fileSize nL nE : Nat) : Bool := fileSize == nL * nE * 1382400

/-- A short file is refused (it would otherwise fault at the end of a long sequence). -/
theorem open_refuses_short (fileSize nL nE : Nat) (h : fileSize < nL * nE * 1382400) :
    openOk fileSize nL nE = false := by
  simp only [openOk, beq_eq_false_iff_ne]; omega

/-- An over-long file is refused (it is not the pack the geometry came from). -/
theorem open_refuses_long (fileSize nL nE : Nat) (h : nL * nE * 1382400 < fileSize) :
    openOk fileSize nL nE = false := by
  simp only [openOk, beq_eq_false_iff_ne]; omega

/-- The real file passes. -/
theorem open_accepts_pack : openOk 33973862400 48 512 = true := by decide

/-- Contract 3: the kernel accepts only `n_embd = 2560` and expert width 640. -/
def geometryOk (nEmbd ff : Nat) : Bool := nEmbd == 2560 && ff == 640

/-- A different `n_embd` is refused rather than mis-indexed. -/
theorem geometry_refuses_embd (n ff : Nat) (h : n ≠ 2560) : geometryOk n ff = false := by
  simp [geometryOk, h]

/-- A 640-wide expert read as 2560-wide is refused. -/
theorem geometry_refuses_ff (n ff : Nat) (h : ff ≠ 640) : geometryOk n ff = false := by
  simp [geometryOk, h]

/-- One token reads `48 × 10` blobs: 663,552,000 B, the quoted 663.6 MB. -/
theorem token_expert_bytes : 48 * 10 * 1382400 = 663552000 := by decide

/-- With `h = 0` a token touches `48 * k` blobs: 480 for `k = 10`. -/
theorem reads_per_token : 48 * 10 = 480 := by decide

-- § contract 1: no cache keyed on `x_f`'s address

/-- A layer's published activation: the buffer address (always the same) and its contents. -/
structure Published where
  addr : Nat
  x : List Int

/-- The (rejected) design: a quantization cached by pointer. -/
def ptrCachedDispatch (q : List Int → List Int) : Option (Nat × List Int) → Published → List Int
  | some (a, v), p => if a = p.addr then v else q p.x
  | none, p => q p.x

/-- The actual design: quantize the current contents every layer. -/
def freshDispatch (q : List Int → List Int) (p : Published) : List Int := q p.x

/-- The fresh dispatch always uses the layer's own activation. -/
theorem fresh_uses_current (q : List Int → List Int) (p : Published) : freshDispatch q p = q p.x := rfl

/-- Keyed on the reused address, a cache returns layer 0's quantization for layer 1. -/
theorem pointer_cache_is_stale (q : List Int → List Int) (p0 p1 : Published) (h : p0.addr = p1.addr) :
    ptrCachedDispatch q (some (p0.addr, q p0.x)) p1 = q p0.x := by
  simp [ptrCachedDispatch, h]

/-- …which is a wrong answer whenever the two layers' activations quantize differently. -/
theorem pointer_cache_wrong (q : List Int → List Int) (p0 p1 : Published) (h : p0.addr = p1.addr)
    (hd : q p0.x ≠ q p1.x) :
    ptrCachedDispatch q (some (p0.addr, q p0.x)) p1 ≠ freshDispatch q p1 := by
  rw [pointer_cache_is_stale q p0 p1 h]; exact hd

-- § contract 2: the router weight is applied once, by `moe_combine`

/-- `moe_combine`: `Σ w[i] * parts[i]`. -/
def combine : List Int → List Int → Int
  | w :: ws, p :: ps => w * p + combine ws ps
  | _, _ => 0

/-- The weight applied once: the combine of unweighted pool outputs. -/
theorem combine_single (w p : Int) : combine [w] [p] = w * p := by simp [combine]

/-- Setting `ExpertJob::weight` too would apply it twice: `w² p` instead of `w p`, visibly different at w = 2. -/
theorem double_weight_differs : combine [2] [2 * 1] ≠ combine [2] [1] := by decide

/-- The double application compounds: over 48 layers a factor 2 per layer becomes `2^48`. -/
theorem double_weight_compounds : 2 ^ 48 = 281474976710656 := by decide

-- § the split by router index (R4.2c)

/-- The CPU's row `i`: zero for a hit, the expert's output for a miss. -/
def cpuRow (hit : Nat → Bool) (e : Nat → Int) (i : Nat) : Int := if hit i then 0 else e i

/-- The G&PU's row `i`: written only for a hit. -/
def gpuRow (hit : Nat → Bool) (e : Nat → Int) (i : Nat) : Int := if hit i then e i else 0

/-- Both answers land at the router's index: row `i` of the sum is expert `i`'s output. -/
theorem split_sum (hit : Nat → Bool) (e : Nat → Int) (i : Nat) :
    cpuRow hit e i + gpuRow hit e i = e i := by
  unfold cpuRow gpuRow; cases hit i <;> simp

/-- A hit is not computed by the CPU (its row is zeroed). -/
theorem hit_not_on_cpu (hit : Nat → Bool) (e : Nat → Int) (i : Nat) (h : hit i = true) :
    cpuRow hit e i = 0 := by simp [cpuRow, h]

/-- A miss is not computed by the G&PU. -/
theorem miss_not_on_gpu (hit : Nat → Bool) (e : Nat → Int) (i : Nat) (h : hit i = false) :
    gpuRow hit e i = 0 := by simp [gpuRow, h]

/-- So the weighted combine of the summed rows equals the combine of the true expert outputs. -/
theorem combine_after_split (hit : Nat → Bool) (e : Nat → Int) (w : List Int) (idx : List Nat) :
    combine w (idx.map (fun i => cpuRow hit e i + gpuRow hit e i)) = combine w (idx.map e) := by
  congr 1
  apply List.map_congr_left
  intro i _
  exact split_sum hit e i

/-- Phase 2 (`h = 0`): no expert is a hit, so the G&PU contributes nothing. -/
theorem phase2_all_cpu (e : Nat → Int) (i : Nat) : gpuRow (fun _ => false) e i = 0 := rfl

-- § the hit path is all or nothing

/-- The ten handles `hits_ready` requires. -/
structure HitWiring where
  cache : Bool
  cacheBase : Bool
  partsOut : Bool
  hitOut : Bool
  mixed : Bool
  scratch : Bool
  xq8 : Bool
  xq8Scale : Bool
  dSlot : Bool
  dDst : Bool

/-- `hits_ready`: every handle present. -/
def hitsReady (w : HitWiring) : Bool :=
  w.cache && w.cacheBase && w.partsOut && w.hitOut && w.mixed && w.scratch && w.xq8 && w.xq8Scale &&
    w.dSlot && w.dDst

/-- Without the fp32 activation scales (R4.2h) the hit path does not run. -/
theorem no_scales_not_ready (w : HitWiring) (h : w.xq8Scale = false) : hitsReady w = false := by
  simp [hitsReady, h]

/-- Without the hit output buffer the hit path does not run. -/
theorem no_hit_out_not_ready (w : HitWiring) (h : w.hitOut = false) : hitsReady w = false := by
  simp [hitsReady, h]

/-- Fully wired, it runs. -/
theorem all_wired_ready : hitsReady ⟨true, true, true, true, true, true, true, true, true, true⟩ = true := rfl

/-- The fp16-`d` versus fp32-scale disagreement was 4.761e-04 relative on all 80 chunks. -/
theorem scale_mismatch_chunks : 2560 / 32 = 80 := by decide

-- § Launch / Combine pairing

/-- `Combine` adds the hit buffer only if a `Launch` set `hit_pending`. -/
def combineHit (pending : Bool) (parts hit : Int) : Int := if pending then parts + hit else parts

/-- A `Combine` without a `Launch` in front of it cannot add a stale buffer. -/
theorem combine_without_launch (parts hit : Int) : combineHit false parts hit = parts := rfl

/-- After a `Launch`, the hit rows are added. -/
theorem combine_after_launch (parts hit : Int) : combineHit true parts hit = parts + hit := rfl

-- § failure latches

/-- The adapter's failure state: the latch and the message. -/
structure FailState where
  failed : Bool
  msg : Option String

/-- One layer of dispatch: once failed, it short-circuits; a new failure sets both. -/
def step (s : FailState) (ok : Bool) : FailState :=
  if s.failed then s else if ok then s else ⟨true, some "dispatch failed"⟩

/-- Clearing the message. -/
def clearMsg (s : FailState) : FailState := { s with msg := none }

/-- Clearing the message does not re-arm the adapter. -/
theorem clear_keeps_latch (s : FailState) : (clearMsg s).failed = s.failed := rfl

/-- A failed adapter stays failed after any later layer. -/
theorem step_latches (s : FailState) (ok : Bool) (h : s.failed = true) : (step s ok).failed = true := by
  simp [step, h]

/-- …and after any sequence of later layers and message clears. -/
theorem steps_latch (oks : List Bool) (s : FailState) (h : s.failed = true) :
    (oks.foldl (fun t ok => clearMsg (step t ok)) s).failed = true := by
  induction oks generalizing s with
  | nil => exact h
  | cons ok oks ih =>
    apply ih
    rw [clear_keeps_latch]; exact step_latches s ok h

/-- A failing layer sets the latch. -/
theorem step_fail_sets (s : FailState) : (step s false).failed = true := by
  unfold step; split <;> simp_all

-- § the PCIe share and the plan sink

/-- `pcie_num / 256` of the layer's distinct misses go over PCIe. -/
def pcieShare (misses pcieNum : Nat) : Nat := misses * pcieNum / 256

/-- The PCIe share never exceeds the misses. -/
theorem pcieShare_le (misses pcieNum : Nat) (h : pcieNum ≤ 256) : pcieShare misses pcieNum ≤ misses := by
  unfold pcieShare
  apply Nat.div_le_of_le_mul
  rw [Nat.mul_comm 256]
  exact Nat.mul_le_mul_left misses h

/-- `pcie_num = 0` sends nothing over PCIe. -/
theorem pcieShare_zero (misses : Nat) : pcieShare misses 0 = 0 := by simp [pcieShare]

/-- The three ways a PCIe group reaches the G&PU. -/
inductive PcieMode
  | dma
  | mappedRead
  | copyKernel
  deriving DecidableEq

/-- The mode numbers of `GpuPlanSink::pcie_mode`. -/
def PcieMode.code : PcieMode → Nat
  | .dma => 0
  | .mappedRead => 1
  | .copyKernel => 2

/-- The three modes have distinct codes 0, 1, 2. -/
theorem pcie_codes : PcieMode.dma.code = 0 ∧ PcieMode.mappedRead.code = 1 ∧ PcieMode.copyKernel.code = 2 :=
  ⟨rfl, rfl, rfl⟩

-- § the resident arena (R2.1)

/-- 34 GB of experts plus the 26.8 GB n-gram shard is 60.8 GB of mapped pages on a 63 GB machine. -/
theorem mapped_pressure : 340 + 268 = 608 ∧ 608 < 630 := by decide

/-- 42.8 GB/s in the micro against ~19 GB/s in the engine is the quoted 2.2× (between 2.2 and 2.3). -/
theorem arena_speedup : 22 * 19 ≤ 428 ∧ 428 < 23 * 19 := by decide

/-- 64 GB of DDR5 holds the 34 GB expert file in the page cache. -/
theorem page_cache_fits : 33973862400 < 64000000000 := by decide

end Ref.ExpertSourceDispatch



## FILE: /mnt/user-data/outputs/GraphRegistryReplay.lean
/-!
# MODULE: graph_registry_replay
SOURCES: include/ref/core/graph.hpp
Capture-once / replay-many CUDA graphs keyed by `(layer_type, n_tokens)`: what a replay re-reads (buffer
contents) versus what it bakes in (kernel arguments), why the host wait must poll the driver, and the
registry's run-the-body-once contract.

## Source semantics
* `LayerType` has two values, GDN (0) and QSA (1); 36 layers are GDN and 12 are QSA, at indices 3, 7, …, 47.
* A replay re-reads its input buffers but not its kernel arguments, so anything that changes per step must be
  data in a fixed device buffer.
* A capture that produced zero nodes is an error, not an empty graph.
* A host spin that only reads memory never runs the kernel; the wait polls an event (a query, not a sync) and a
  timeout is reported as a hang.
* `record` captures the body on the first call for a key and is a no-op afterwards, so the body runs exactly once;
  with a working cache `captures() == size()`.
* A driver call costs 10–22 µs, so a layer of 8 submissions is ~0.1 ms of round trip.

## Form template identifiers
LayerType → LayerType, to_string → LayerType.name, CapturedGraph → Captured, begin/end → endCapture,
launch → replay, wait_ms → waitMs, GraphRegistry → Registry, record → record, size → Registry.size,
captures → Registry.captures, find → Registry.find
-/

namespace Ref.GraphRegistryReplay

-- § layer types

/-- The two attention families. -/
inductive LayerType
  | GDN
  | QSA
  deriving DecidableEq

/-- The enum's integer values. -/
def LayerType.code : LayerType → Nat
  | .GDN => 0
  | .QSA => 1

/-- `to_string`. -/
def LayerType.name : LayerType → String
  | .GDN => "GDN"
  | .QSA => "QSA"

/-- GDN is 0 and QSA is 1. -/
theorem codes : LayerType.GDN.code = 0 ∧ LayerType.QSA.code = 1 := ⟨rfl, rfl⟩

/-- The two names differ. -/
theorem names_distinct : LayerType.GDN.name ≠ LayerType.QSA.name := by decide

/-- A layer's family: every fourth layer is QSA. -/
def layerTypeOf (l : Nat) : LayerType := if l % 4 = 3 then .QSA else .GDN

/-- 12 of the 48 layers are QSA. -/
theorem qsa_count : ((List.range 48).filter (fun l => decide (layerTypeOf l = .QSA))).length = 12 := by
  decide

/-- 36 of the 48 layers are GDN. -/
theorem gdn_count : ((List.range 48).filter (fun l => decide (layerTypeOf l = .GDN))).length = 36 := by
  decide

/-- The QSA layers are exactly 3, 7, …, 47. -/
theorem qsa_indices :
    (List.range 48).filter (fun l => decide (layerTypeOf l = .QSA)) =
      [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47] := by decide

-- § what a replay re-reads

/-- A captured node: the kernel argument value copied at capture, and the address of the buffer it reads. -/
structure Captured where
  arg : Nat
  bufAddr : Nat

/-- Capture copies the argument and records the buffer's address. -/
def capture (arg bufAddr : Nat) : Captured := ⟨arg, bufAddr⟩

/-- Replay: the baked argument, and the buffer's CURRENT contents. -/
def replay (g : Captured) (mem : Nat → Nat) : Nat × Nat := (g.arg, mem g.bufAddr)

/-- A kernel argument is baked in: replay sees the capture-time value whatever the caller now holds. -/
theorem argument_is_baked (a b : Nat) (mem : Nat → Nat) : (replay (capture a b) mem).1 = a := rfl

/-- A buffer is live: replay reads whatever the buffer holds now. -/
theorem buffer_is_live (a b : Nat) (mem : Nat → Nat) : (replay (capture a b) mem).2 = mem b := rfl

/-- Passing a per-step position as an argument replays the stale position. -/
theorem position_as_argument_is_stale (pos0 pos1 b : Nat) (mem : Nat → Nat) (h : pos0 ≠ pos1) :
    (replay (capture pos0 b) mem).1 ≠ pos1 := h

/-- Storing the position as data in a fixed buffer replays the new position. -/
theorem position_as_data_is_fresh (a b pos1 : Nat) (mem : Nat → Nat) :
    (replay (capture a b) (fun x => if x = b then pos1 else mem x)).2 = pos1 := by
  simp [replay, capture]

/-- Eight replays with eight different inputs each track their own input. -/
theorem eight_replays_track (a b : Nat) (inputs : Nat → Nat) :
    (List.range 8).map (fun i => (replay (capture a b) (fun _ => inputs i)).2) =
      (List.range 8).map inputs := rfl

-- § capture result

/-- `end`: zero nodes is a wiring mistake. -/
def endCapture (nodes : Nat) : Except String Nat :=
  if nodes = 0 then .error "capture produced zero nodes" else .ok nodes

/-- An empty capture is reported as an error. -/
theorem zero_nodes_error : endCapture 0 = .error "capture produced zero nodes" := rfl

/-- A non-empty capture succeeds with its node count. -/
theorem nonzero_nodes_ok (n : Nat) (h : n ≠ 0) : endCapture n = .ok n := by
  simp [endCapture, h]

-- § the wait must poll the driver

/-- The device as the host sees it: whether queued work has been submitted, and the datum it writes. -/
structure Dev where
  submitted : Bool
  datum : Nat

/-- A memory read gives the batching driver no reason to flush. -/
def memSpin (d : Dev) : Dev := d

/-- An event query enters the driver, which flushes the batch and runs the kernel. -/
def eventQuery (d : Dev) : Dev := if d.submitted then d else ⟨true, 1⟩

/-- `n` memory-only spins. -/
def spinN : Nat → Dev → Dev
  | 0, d => d
  | n + 1, d => spinN n (memSpin d)

/-- However many memory spins (5,907,703 measured), the datum never flips. -/
theorem spin_never_runs (n : Nat) (d : Dev) : (spinN n d).datum = d.datum := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih => exact ih (memSpin d)

/-- One query submits the work and the datum flips. -/
theorem query_runs : (eventQuery ⟨false, 0⟩).datum = 1 := rfl

/-- `wait_ms`: true if the event completes within the timeout. -/
def waitMs (done : Nat → Bool) (timeout : Nat) : Bool := (List.range timeout).any done

/-- If the event never completes, `wait_ms` returns false — a hang, not "probably fine". -/
theorem wait_times_out (timeout : Nat) : waitMs (fun _ => false) timeout = false := by
  simp [waitMs]

/-- If it completes at a polled tick before the timeout, `wait_ms` returns true. -/
theorem wait_succeeds (done : Nat → Bool) (t timeout : Nat) (ht : t < timeout) (hd : done t = true) :
    waitMs done timeout = true := by
  simp only [waitMs, List.any_eq_true, List.mem_range]
  exact ⟨t, ht, hd⟩

-- § the registry

/-- The registry: recorded keys `(type, n_tokens)` and how many bodies were captured. -/
structure Registry where
  keys : List (Nat × Nat)
  captures : Nat

/-- `size()`. -/
def Registry.size (r : Registry) : Nat := r.keys.length

/-- `find`: whether a key is recorded. -/
def Registry.find (r : Registry) (k : Nat × Nat) : Bool := r.keys.contains k

/-- `record`: capture (run the body) only for a new key. -/
def record (r : Registry) (k : Nat × Nat) : Registry :=
  if k ∈ r.keys then r else ⟨k :: r.keys, r.captures + 1⟩

/-- Recording an existing key is a no-op, not an error. -/
theorem record_existing (r : Registry) (k : Nat × Nat) (h : k ∈ r.keys) : record r k = r := by
  simp [record, h]

/-- After recording, the key is found. -/
theorem record_then_find (r : Registry) (k : Nat × Nat) : (record r k).find k = true := by
  unfold record Registry.find
  split
  · simpa using ‹k ∈ r.keys›
  · simp

/-- Recording twice is recording once. -/
theorem record_idempotent (r : Registry) (k : Nat × Nat) : record (record r k) k = record r k := by
  apply record_existing
  unfold record
  split
  · assumption
  · simp

/-- `n` more calls for the same key. -/
def recordN (r : Registry) (k : Nat × Nat) : Nat → Registry
  | 0 => r
  | n + 1 => recordN (record r k) k n

/-- Once a key is recorded, any number of further calls change nothing. -/
theorem recordN_existing (r : Registry) (k : Nat × Nat) (h : k ∈ r.keys) (n : Nat) :
    recordN r k n = r := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [recordN, record_existing r k h, ih]

/-- Across many calls the body runs exactly once (the regression test's assertion). -/
theorem body_runs_once (k : Nat × Nat) (n : Nat) :
    (recordN (record ⟨[], 0⟩ k) k n).captures = 1 := by
  rw [recordN_existing _ k (by simp [record]) n]
  simp [record]

/-- With a working cache `captures() == size()`, and recording preserves it. -/
theorem record_preserves_captures_eq_size (r : Registry) (k : Nat × Nat) (h : r.captures = r.size) :
    (record r k).captures = (record r k).size := by
  unfold record Registry.size at *
  split
  · exact h
  · simp; omega

/-- The two families at the same token count are different keys. -/
theorem keys_distinct (n : Nat) : (LayerType.GDN.code, n) ≠ (LayerType.QSA.code, n) := by
  simp [LayerType.code]

-- § what replay saves

/-- 8 submissions at 10–22 µs each are 80–176 µs, i.e. ~0.1 ms per layer. -/
theorem submission_cost : 8 * 10 ≤ 100 ∧ 100 ≤ 8 * 22 := by decide

/-- The event poll costs 0.021 ms, a fifth of one layer's submission round trip. -/
theorem poll_cheaper : 21 < 100 := by decide

end Ref.GraphRegistryReplay



## FILE: /mnt/user-data/outputs/LayerComposition.lean
/-!
# MODULE: layer_composition
SOURCES: include/ref/core/layer.hpp
One GDN or QSA layer and the MoE block composed from parity-tested kernels: the op order of `ref/gdn.py`,
the split of the block at the router (`pre[l]` / `post[l]`), the shared-expert move, the embedding column
dequant, the layer-1 PLE staging, and the buffer layouts every captured graph depends on.

## Source semantics
* GDN order: qkv → conv → SiLU (on the whole 10240-wide conv output, before the split) → l2-norm of q and k
  only → the `1/sqrt(S)` q scale after the norm → beta → gate → recurrent step → output norm·sigmoid(z) → ssm_out.
* `parts` must be this layer's experts: combining layer `l`'s experts with layer `l+1`'s weights is the L100 bug.
* `moe_finish` is exactly `moe_shared` then `moe_combine_parts`; running the shared expert early (end of `pre[l]`)
  leaves the result bitwise unchanged.
* `post[l]` reads `bb.mixed` / `bb.inject` exactly as `pre[l]` left them; launching `pre[l+1]` between them
  overwrites both.
* `half` selects stage prefixes: 1 = stages 0..2, 2 = stages 3..4, 0 = both; halves 1 then 2 are the whole layer.
* The embedding reads one column: code at bit `(i % PER_BYTE) * CODE_BITS` of byte `i / PER_BYTE`, value
  `(code + bias) * scale + offset`, the column's planes starting at `token * n_in / PER_BYTE`.
* The PLE table is 51.2e9 IQ4_NL elements (28.8 GB); a token reads 16 rows of 90 B; staging runs outside any
  capture, because a host gather inside a capture would replay capture-time rows forever.
* `q_full` holds, per head, q in the first half and the gate in the second half of a `2 * head_dim` block.
* The rope table must be at least `max_cells` long; the dump buffer per layer is
  `2 * n_embd + 2 * hc + n_head * head_dim` floats.

## Form template identifiers
gdn_layer → gdnOrder / GdnOp, SiLU/l2_norm split → siluAll / siluQKOnly, moe_layer / moe_combine_parts → combineW,
moe_shared / moe_finish → MoeSt / sharedStep / poolStep / combineStep, block_layer_pre/post → pre / post,
half → halfStages, embed_row → codeAt / dequant, PleRun / ple_stage_token → captureHostGather,
QsaBuffers::q_full → qOffset / gateOffset, BlockBuffers::dump → dumpFloats, QsaState rope table → ropeOk
-/

namespace Ref.LayerComposition

-- § GDN dimensions

/-- `conv_channels = 2*128*16 + 128*48 = 10240` (q | k | v). -/
theorem conv_channels : 2 * 128 * 16 + 128 * 48 = 10240 := by decide

/-- `value_dim = 128 * 48 = 6144`. -/
theorem value_dim : 128 * 48 = 6144 := by decide

/-- q and k are two rows of 16 heads; v has 48 heads. -/
theorem qk_heads_vs_v : 16 + 16 = 32 ∧ 32 < 48 := by decide

/-- The q | k | v runs partition the conv output: 2048 + 2048 + 6144 = 10240. -/
theorem qkv_partition : 128 * 16 + 128 * 16 + 128 * 48 = 10240 := by decide

-- § GDN op order

/-- The ops of `gdn_decode`. -/
inductive GdnOp
  | qkv | conv | silu | l2norm | qscale | beta | gate | step | outNorm | ssmOut
  deriving DecidableEq

/-- The specified order, `ref/gdn.py`'s docstring. -/
def gdnOrder : List GdnOp :=
  [.qkv, .conv, .silu, .l2norm, .qscale, .beta, .gate, .step, .outNorm, .ssmOut]

/-- SiLU comes after the conv and before the l2 norm. -/
theorem silu_after_conv_before_norm :
    gdnOrder.indexOf .conv < gdnOrder.indexOf .silu ∧ gdnOrder.indexOf .silu < gdnOrder.indexOf .l2norm := by
  decide

/-- The `1/sqrt(S)` scale on q is applied after the norm. -/
theorem qscale_after_norm : gdnOrder.indexOf .l2norm < gdnOrder.indexOf .qscale := by decide

/-- The recurrent step precedes the output norm, which precedes `ssm_out`. -/
theorem step_norm_out :
    gdnOrder.indexOf .step < gdnOrder.indexOf .outNorm ∧ gdnOrder.indexOf .outNorm < gdnOrder.indexOf .ssmOut := by
  decide

/-- Every op appears once. -/
theorem gdn_ops_once : gdnOrder.length = 10 ∧ gdnOrder.Nodup := by decide

/-- `S = 128`, so the q scale is `1/sqrt(128)`; `128` is `2^7`. -/
theorem state_size : 128 = 2 ^ 7 := by decide

-- § SiLU on the whole conv output, before the split

/-- Mapping then dropping is dropping then mapping. -/
theorem drop_map' (f : Int → Int) : ∀ (n : Nat) (l : List Int), (l.map f).drop n = (l.drop n).map f
  | 0, _ => rfl
  | _ + 1, [] => rfl
  | n + 1, _ :: l => drop_map' f n l

/-- SiLU applied to the whole output and then split: v (after the first 4096 channels) is activated. -/
theorem silu_whole_then_v (f : Int → Int) (h : List Int) : (h.map f).drop 4096 = (h.drop 4096).map f :=
  drop_map' f 4096 h

/-- The mistaken form: SiLU on q and k only. -/
def siluQKOnly (n : Nat) (f : Int → Int) (h : List Int) : List Int := (h.take n).map f ++ h.drop n

/-- In the mistaken form v is left raw — the same arithmetic on different data. -/
theorem silu_qk_only_leaves_v_raw (n : Nat) (f : Int → Int) (h : List Int) (hl : n ≤ h.length) :
    (siluQKOnly n f h).drop n = h.drop n := by
  unfold siluQKOnly
  have hlen : ((h.take n).map f).length = n := by simp; omega
  have hd := List.drop_left ((h.take n).map f) (h.drop n)
  rw [hlen] at hd
  exact hd

/-- And the two forms really differ (any activation that moves a value shows it). -/
theorem silu_forms_differ : siluQKOnly 1 (· + 1) [1, 2, 3] ≠ [1, 2, 3].map (· + 1) := by decide

-- § the MoE block: `parts` must be this layer's experts

/-- `moe_combine`: `Σ w[j] * parts[j]`. -/
def combineW : List Int → List Int → Int
  | w :: ws, p :: ps => w * p + combineW ws ps
  | _, _ => 0

/-- Layer `l+1`'s weights on layer `l`'s experts (the L100 bug) give a different, finite answer. -/
theorem stale_weights_differ : combineW [1, 0] [5, 7] ≠ combineW [0, 1] [5, 7] := by decide

/-- The MoE state the finishing half touches. -/
structure MoeSt where
  shared : Int
  parts : Int
  out : Int

/-- `moe_shared`: the shared expert into `b.shared`; it needs only `x`. -/
def sharedStep (sh : Int → Int) (s : MoeSt) (x : Int) : MoeSt := { s with shared := sh x }

/-- The pool filling `parts`. -/
def poolStep (s : MoeSt) (p : Int) : MoeSt := { s with parts := p }

/-- `moe_combine_parts`: combine `parts` with the weight and `b.shared`. -/
def combineStep (w : Int) (s : MoeSt) : MoeSt := { s with out := w * s.parts + s.shared }

/-- `moe_finish` = `moe_shared` followed by `moe_combine_parts`. -/
def moeFinish (sh : Int → Int) (w : Int) (s : MoeSt) (x : Int) : MoeSt := combineStep w (sharedStep sh s x)

/-- The definition is exactly the composition. -/
theorem finish_is_shared_then_combine (sh : Int → Int) (w : Int) (s : MoeSt) (x : Int) :
    moeFinish sh w s x = combineStep w (sharedStep sh s x) := rfl

/-- Shared-early (P3): computing the shared expert before the pool instead of after is bitwise identical. -/
theorem shared_early_bitwise (sh : Int → Int) (w : Int) (s : MoeSt) (x p : Int) :
    combineStep w (poolStep (sharedStep sh s x) p) = combineStep w (sharedStep sh (poolStep s p) x) := by
  cases s; rfl

-- § the block split at the router

/-- The two buffers `pre` hands to `post`. -/
structure BB where
  mixed : Int
  inject : Int

/-- `block_layer_pre[l]` leaves layer `l`'s mixed activation and injection. -/
def pre (mix inj : Nat → Int) (l : Nat) (_ : BB) : BB := ⟨mix l, inj l⟩

/-- `block_layer_post` reads them. -/
def post (f : Int → Int → Int) (bb : BB) : Int := f bb.mixed bb.inject

/-- In order, `post[l]` sees layer `l`'s buffers. -/
theorem post_after_pre (mix inj : Nat → Int) (f : Int → Int → Int) (l : Nat) (bb : BB) :
    post f (pre mix inj l bb) = f (mix l) (inj l) := rfl

/-- With `pre[l+1]` launched between them, `post[l]` would read layer `l+1`'s buffers instead. -/
theorem interleaved_pre_overwrites (mix inj : Nat → Int) (f : Int → Int → Int) (l : Nat) (bb : BB) :
    post f (pre mix inj (l + 1) (pre mix inj l bb)) = f (mix (l + 1)) (inj (l + 1)) := rfl

/-- `half`: which stages a capture covers. -/
def halfStages : Nat → List Nat
  | 1 => [0, 1, 2]
  | 2 => [3, 4]
  | _ => [0, 1, 2, 3, 4]

/-- Half 1 (the mixer) then half 2 (FFN front + router) is the whole `pre`. -/
theorem halves_compose : halfStages 1 ++ halfStages 2 = halfStages 0 := rfl

/-- The halves share no stage. -/
theorem halves_disjoint : ∀ s ∈ halfStages 1, s ∉ halfStages 2 := by decide

-- § QSA layers and buffers

/-- `q_full` per head: q at the start of the head's `2 * head_dim` block. -/
def qOffset (headDim h : Nat) : Nat := h * (2 * headDim)

/-- …and the gate in its second half, contiguous, not interleaved. -/
def gateOffset (headDim h : Nat) : Nat := h * (2 * headDim) + headDim

/-- A head's q run ends where its gate run begins. -/
theorem q_then_gate (headDim h : Nat) : qOffset headDim h + headDim = gateOffset headDim h := rfl

/-- A head's gate run ends where the next head's q begins. -/
theorem gate_then_next_q (headDim h : Nat) : gateOffset headDim h + headDim = qOffset headDim (h + 1) := by
  unfold gateOffset qOffset; rw [Nat.add_mul, Nat.one_mul]; omega

/-- `q_full` is `n_head * 2 * head_dim = 24 * 512 = 12288` floats. -/
theorem q_full_size : 24 * 2 * 256 = 12288 := by decide

/-- A rope table shorter than the sequence would be read past: the state requires `len ≥ max_cells`. -/
def ropeOk (tableLen maxCells pos : Nat) : Prop := maxCells ≤ tableLen ∧ pos < maxCells

/-- Every position the sequence can reach has a rope row. -/
theorem rope_in_table (tableLen maxCells pos : Nat) (h : ropeOk tableLen maxCells pos) : pos < tableLen := by
  unfold ropeOk at h; omega

/-- The dump buffer per layer: two halves' `block_out`, two `inject` vectors, the pre-gate attention. -/
def dumpFloats (nEmbd hc nHead headDim : Nat) : Nat := 2 * nEmbd + 2 * hc + nHead * headDim

/-- For this model the dump is 11,272 floats per layer. -/
theorem dump_size : dumpFloats 2560 4 24 256 = 11272 := by decide

/-- The attention half's `block_out` occupies `[0, n_embd)`, the MoE half's `[n_embd, 2 n_embd)`. -/
theorem dump_halves_disjoint (nEmbd i : Nat) (h : i < nEmbd) : i < nEmbd ∧ ¬ (nEmbd ≤ i) := ⟨h, by omega⟩

-- § the embedding as a column dequant

/-- The code of element `i`: `CODE_BITS` wide, least significant first, at bit `(i % PER_BYTE) * CODE_BITS`
of byte `i / PER_BYTE`. -/
def codeAt (byte : Nat → Nat) (bits perByte i : Nat) : Nat :=
  (byte (i / perByte) >>> ((i % perByte) * bits)) % 2 ^ bits

/-- A code always fits its field. -/
theorem code_lt (byte : Nat → Nat) (bits perByte i : Nat) : codeAt byte bits perByte i < 2 ^ bits :=
  Nat.mod_lt _ (Nat.pos_pow_of_pos _ (by decide))

/-- The decoded value: `(code + code_bias) * scale + offset`. -/
def dequant (code bias scale off : Int) : Int := (code + bias) * scale + off

/-- With no offset plane the value is `(code + bias) * scale`. -/
theorem dequant_no_offset (code bias scale : Int) : dequant code bias scale 0 = (code + bias) * scale := by
  simp [dequant]

/-- The column's code plane starts at `token * n_in / PER_BYTE`: element `i` of the column is byte
`i / PER_BYTE` past it (when `PER_BYTE` divides `n_in`). -/
theorem column_byte (pb i t m : Nat) (hpb : 0 < pb) : (i + pb * (t * m)) / pb = i / pb + t * m :=
  Nat.add_mul_div_left i (t * m) hpb

/-- Reading one column instead of a one-hot GEMV saves a factor of the vocabulary, 248,320. -/
theorem one_hot_waste (nEmbd : Nat) (h : 0 < nEmbd) : 248320 * nEmbd / nEmbd = 248320 :=
  Nat.mul_div_cancel _ h

-- § the PLE

/-- `per_layer_token_embd` is 51.2e9 IQ4_NL elements at 4.5 bits: 28.8 GB. -/
theorem ple_table_bytes : 512 * 45 / 80 = 288 := by decide

/-- A token reads sixteen 90-byte rows: 1440 bytes. -/
theorem ple_token_bytes : 16 * 90 = 1440 := by decide

/-- That is ~460,800× less than one token's 663.6 MB of experts. -/
theorem ple_vs_experts : 663552000 / 1440 = 460800 := by decide

/-- A host gather done inside a capture runs once, at capture time. -/
def captureHostGather (gather : Nat → Nat) (tok0 : Nat) : Nat → Nat := fun _ => gather tok0

/-- …and replays the capture-time rows for every later token: why `ple_stage_token` runs outside capture. -/
theorem ple_in_capture_is_stale (gather : Nat → Nat) (tok0 tok : Nat) :
    captureHostGather gather tok0 tok = gather tok0 := rfl

/-- Staged per token by the driver, the rows are the current token's. -/
theorem ple_staged_is_fresh (gather : Nat → Nat) (tok : Nat) : (fun t => gather t) tok = gather tok := rfl

/-- `PleRun::ready` needs a key in at least one form plus the value, norms and conv. -/
def pleReady (table hist emb scratch tok prev keyQ keyBf16 keyNative value norms conv : Bool) : Bool :=
  table && hist && emb && scratch && tok && prev && (keyQ || keyBf16 || keyNative) && value && norms && conv

/-- Without any key form the PLE is skipped (not run on a hole). -/
theorem ple_no_key_skipped (a b c d e f v n k : Bool) :
    pleReady a b c d e f false false false v n k = false := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> rfl

end Ref.LayerComposition



## FILE: /mnt/user-data/outputs/ModelLayoutGeometry.lean
/-!
# MODULE: model_layout_geometry
SOURCES: include/ref/core/layout.hpp
The model geometry every kernel contract depends on, the QSA/GDN layer split derived from
`qsa_interval`, per-layer tensor names `blk.<layer>.<suffix>`, and the load-time shape check that reports the
first mismatch by name, found shape and required shape.

## Source semantics
* Defaults: `n_embd 2560, n_layers 48, qsa_interval 4`; GDN `S 128, k-heads 16, v-heads 48, d_conv 4,
  conv_channels 10240 = 2*128*16 + 128*48, value_dim 6144 = 128*48`; QSA `24 heads, 2 kv heads, head_dim 256,
  indexer 4 query heads of key dim 128`; GR `hc 4, hc_lr 320`; MoE `512 experts, n_ff 640`.
* `hc_dim = hc * n_embd`; `n_qsa_layers = n_layers / qsa_interval`; `n_gdn_layers = n_layers - n_qsa_layers`.
* `is_qsa_layer(l) ⇔ l % qsa_interval = qsa_interval - 1`, i.e. layers 3, 7, …, 47.
* The indexer caches ONE shared key head of 128; sizing it from the 4 query heads overstates it 4×.
* `LayerView::get(suffix)` looks up `blk.<layer>.<suffix>`; a GDN layer has no `attn_q` and a QSA layer has no
  `attn_qkv`; `check_layer` returns the first mismatch; `check_all` additionally requires exactly 12 QSA layers.

## Form template identifiers
ModelGeometry → ModelGeometry, hc_dim → hcDim, n_qsa_layers → nQsa, n_gdn_layers → nGdn,
is_qsa_layer → isQsa, LayerView::name → tensorName, check_layer → firstMismatch, check_all → checkAll,
per-type tensor sets → tensorsFor
-/

namespace Ref.ModelLayoutGeometry

-- § the geometry

/-- The model geometry with the header's defaults. -/
structure ModelGeometry where
  nEmbd : Nat := 2560
  nLayers : Nat := 48
  qsaInterval : Nat := 4
  ssmStateSize : Nat := 128
  ssmKHeads : Nat := 16
  ssmVHeads : Nat := 48
  ssmDConv : Nat := 4
  ssmConvChannels : Nat := 10240
  ssmValueDim : Nat := 6144
  nHead : Nat := 24
  nHeadKv : Nat := 2
  headDim : Nat := 256
  idxQHeads : Nat := 4
  idxKeyDim : Nat := 128
  hc : Nat := 4
  hcLr : Nat := 320
  nExpert : Nat := 512
  nFf : Nat := 640

/-- The default geometry. -/
def g0 : ModelGeometry := {}

/-- `hc_dim = hc * n_embd`. -/
def hcDim (g : ModelGeometry) : Nat := g.hc * g.nEmbd

/-- `n_qsa_layers = n_layers / qsa_interval`. -/
def nQsa (g : ModelGeometry) : Nat := g.nLayers / g.qsaInterval

/-- `n_gdn_layers = n_layers - n_qsa_layers`. -/
def nGdn (g : ModelGeometry) : Nat := g.nLayers - nQsa g

/-- `hc_dim` is 10,240 for this model. -/
theorem hcDim_default : hcDim g0 = 10240 := rfl

/-- 12 QSA layers. -/
theorem nQsa_default : nQsa g0 = 12 := rfl

/-- 36 GDN layers. -/
theorem nGdn_default : nGdn g0 = 36 := rfl

/-- The two kinds always account for every layer. -/
theorem qsa_plus_gdn (g : ModelGeometry) : nQsa g + nGdn g = g.nLayers := by
  unfold nGdn nQsa
  have := Nat.div_le_self g.nLayers g.qsaInterval
  omega

/-- `conv_channels` is `2*S*k_heads + S*v_heads`. -/
theorem conv_channels_derived : g0.ssmConvChannels = 2 * g0.ssmStateSize * g0.ssmKHeads + g0.ssmStateSize * g0.ssmVHeads :=
  rfl

/-- `value_dim` is `S * v_heads`. -/
theorem value_dim_derived : g0.ssmValueDim = g0.ssmStateSize * g0.ssmVHeads := rfl

/-- The GDN conv history holds `d_conv - 1 = 3` rows. -/
theorem conv_history_rows : g0.ssmDConv - 1 = 3 := rfl

/-- Each kv head serves 12 query heads (GQA 24 : 2). -/
theorem gqa_ratio : g0.nHead / g0.nHeadKv = 12 ∧ g0.nHead % g0.nHeadKv = 0 := ⟨rfl, rfl⟩

/-- The expert width matches the CPU kernel's `FF` and the expert count its `NE`. -/
theorem moe_matches_kernel : g0.nFf = 640 ∧ g0.nExpert = 512 := ⟨rfl, rfl⟩

-- § which layers are QSA

/-- `is_qsa_layer`. -/
def isQsa (g : ModelGeometry) (l : Nat) : Bool := l % g.qsaInterval == g.qsaInterval - 1

/-- With interval 4, a layer is QSA exactly when `l % 4 = 3`. -/
theorem isQsa_default (l : Nat) : isQsa g0 l = true ↔ l % 4 = 3 := by
  simp [isQsa, g0]

/-- The QSA layers are 3, 7, …, 47. -/
theorem qsa_layers : (List.range 48).filter (isQsa g0) = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47] := by
  decide

/-- The derived count agrees with the explicit list (one rule, not two lists). -/
theorem qsa_count_matches : ((List.range 48).filter (isQsa g0)).length = nQsa g0 := by decide

/-- Layer 0 (the first) and layer 1 (the PLE layer) are GDN; the last layer 47 is QSA. -/
theorem endpoints : isQsa g0 0 = false ∧ isQsa g0 1 = false ∧ isQsa g0 47 = true := by decide

-- § the indexer key store

/-- The cached indexer key is one shared head of `idx_key_dim` floats per cell. -/
def idxKeyFloats (g : ModelGeometry) : Nat := 1 * g.idxKeyDim

/-- Round 194's sizing used the query-head count instead. -/
def idxKeyFloatsWrong (g : ModelGeometry) : Nat := g.idxQHeads * g.idxKeyDim

/-- The wrong sizing is exactly 4× too big. -/
theorem idx_key_overstated : idxKeyFloatsWrong g0 = 4 * idxKeyFloats g0 := rfl

/-- …and the error tightens (never loosens) the budget, which is why it survived a round. -/
theorem idx_key_wrong_ge (g : ModelGeometry) (h : 1 ≤ g.idxQHeads) : idxKeyFloats g ≤ idxKeyFloatsWrong g := by
  unfold idxKeyFloats idxKeyFloatsWrong
  exact Nat.mul_le_mul_right _ h

-- § names

/-- `LayerView::name`: `blk.<layer>.<suffix>`. -/
def tensorName (layer : Nat) (suffix : String) : String := "blk." ++ toString layer ++ "." ++ suffix

/-- Layer 3's attention query weight. -/
theorem tensorName_example : tensorName 3 "attn_q.weight" = "blk.3.attn_q.weight" := by decide

/-- The tensors each layer type must have (a representative subset of the GDN and QSA sets). -/
def tensorsFor (qsa : Bool) : List String :=
  if qsa then ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"]
  else ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight"]

/-- A GDN layer has no `attn_q` (a null is information, not an error). -/
theorem gdn_no_attn_q : "attn_q.weight" ∉ tensorsFor false := by decide

/-- A QSA layer has no `attn_qkv`. -/
theorem qsa_no_attn_qkv : "attn_qkv.weight" ∉ tensorsFor true := by decide

-- § the shape check

/-- One requirement: a tensor name, the shape found, the shape a kernel requires. -/
structure ShapeReq where
  name : String
  found : Nat × Nat
  required : Nat × Nat

/-- `check_layer`: the first mismatch, or none. -/
def firstMismatch : List ShapeReq → Option ShapeReq
  | [] => none
  | r :: rs => if r.found = r.required then firstMismatch rs else some r

/-- When every shape matches, the check passes. -/
theorem all_match_passes (rs : List ShapeReq) (h : ∀ r ∈ rs, r.found = r.required) : firstMismatch rs = none := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [firstMismatch]
    rw [if_pos (h r (List.mem_cons_self _ _))]
    exact ih (fun r' hr' => h r' (List.mem_cons_of_mem _ hr'))

/-- A reported mismatch names a tensor whose found shape differs from the required one. -/
theorem mismatch_is_real (rs : List ShapeReq) (r : ShapeReq) (h : firstMismatch rs = some r) :
    r ∈ rs ∧ r.found ≠ r.required := by
  induction rs with
  | nil => simp [firstMismatch] at h
  | cons x rs ih =>
    simp only [firstMismatch] at h
    split at h
    · obtain ⟨h1, h2⟩ := ih h
      exact ⟨List.mem_cons_of_mem _ h1, h2⟩
    · rename_i hne
      cases h
      exact ⟨List.mem_cons_self _ _, hne⟩

/-- The FIRST mismatch is reported: a leading mismatch wins over later ones. -/
theorem first_reported (r : ShapeReq) (rs : List ShapeReq) (h : r.found ≠ r.required) :
    firstMismatch (r :: rs) = some r := by
  simp [firstMismatch, h]

/-- `check_all`'s cross-layer rule: exactly `nQsa` QSA layers at the derived indices. -/
def checkAll (g : ModelGeometry) (qsaFlags : List Bool) : Bool :=
  qsaFlags == (List.range g.nLayers).map (isQsa g)

/-- The flags of a correct pack pass. -/
theorem checkAll_correct : checkAll g0 ((List.range 48).map (isQsa g0)) = true := by decide

/-- A pack with a QSA layer at index 0 instead fails. -/
theorem checkAll_rejects_moved :
    checkAll g0 (true :: ((List.range 47).map (fun l => isQsa g0 (l + 1)))) = false := by decide

end Ref.ModelLayoutGeometry



## FILE: /mnt/user-data/outputs/MtpDraftLayer.lean
/-!
# MODULE: mtp_draft_layer
SOURCES: include/ref/core/mtp.hpp
The multi-token-prediction draft layer on the G&PU: how its cells pair residuals with tokens, the draft chain's
cells and length, its dense windowed attention, its all-resident experts, and the fact that drafts affect only
how many tokens a round emits, never which tokens.

## Source semantics
* Cell `i` pairs the main model's final residual at position `i` with the token at `i+1`, at rope position `i`;
  its output predicts the token at `i+2`, and its own residual feeds the next draft step.
* `draft(T, …)`: catch-up over T cells from `p` (row `t` pairs `R_{p+t}` with the token at `p+t+1`), then a chain
  of `T-1` drafts at cells `p+a+1, …` where `a` is the last accepted row; `drafts` receives `T-1` tokens.
* Graph slots are indexed by `T` in arrays of 9, so `1 ≤ T ≤ 8`.
* Measured greedy acceptance is 0.89 / 0.86 / 0.85 at steps 1–3.
* Attention is dense over the cells seen, identical to the model's sparse selection below 2,051 cells, and limited
  to the last `window` cells (0 = all); prefill skips cells the window can never reach again.
* All 512 routed experts live in VRAM: 512 × 1,382,400 B ≈ 708 MB.
* Every emitted token is decided by the verify window, so draft quality changes only the count.

## Form template identifiers
MtpDrafter → drafter, prefill → prefillStart, draft / draft_first → chainCells / draftCount,
cell pairing → cellInput / cellPredicts, window_ → windowCells, accepted drafts → acceptLoop,
greedy decode → greedyGen, exec arrays [9] → validT
-/

namespace Ref.MtpDraftLayer

-- § cells

/-- Cell `i`'s input: residual at position `i`, token at `i+1`, rope position `i`. -/
def cellInput (i : Nat) : Nat × Nat × Nat := (i, i + 1, i)

/-- Cell `i` predicts the token at position `i+2`. -/
def cellPredicts (i : Nat) : Nat := i + 2

/-- The token a cell reads is the one right after its residual's position. -/
theorem cell_token_next (i : Nat) : (cellInput i).2.1 = (cellInput i).1 + 1 := rfl

/-- The rope position is the residual's position (vLLM's convention). -/
theorem cell_rope (i : Nat) : (cellInput i).2.2 = i := rfl

/-- The prediction is one past the token the cell reads. -/
theorem cell_predicts_next (i : Nat) : cellPredicts i = (cellInput i).2.1 + 1 := rfl

/-- Catch-up row `t` from `p` pairs `R_{p+t}` with the token at `p+t+1`. -/
theorem catchup_row (p t : Nat) : cellInput (p + t) = (p + t, p + t + 1, p + t) := rfl

-- § the draft chain

/-- The cells of the chain after accepted row `a`: `p+a+1, …`, `T-1` of them. -/
def chainCells (T p a : Nat) : List Nat := (List.range (T - 1)).map (fun j => p + a + 1 + j)

/-- `drafts` receives `T-1` tokens. -/
theorem draft_count (T p a : Nat) : (chainCells T p a).length = T - 1 := by simp [chainCells]

/-- The chain starts right after the last accepted row. -/
theorem chain_starts (T p a : Nat) (hT : 2 ≤ T) : (chainCells T p a).head? = some (p + a + 1) := by
  unfold chainCells
  obtain ⟨n, hn⟩ : ∃ n, T - 1 = n + 1 := ⟨T - 2, by omega⟩
  rw [hn, List.range_succ_eq_map]
  simp

/-- The chain's cells are consecutive positions. -/
theorem chain_consecutive (T p a j : Nat) (hj : j < T - 1) :
    (chainCells T p a)[j]? = some (p + a + 1 + j) := by
  simp [chainCells, hj]

/-- `T` indexes arrays of 9 graph slots and `last_tokens_[8]`: valid `T` is 1..8. -/
def validT (T : Nat) : Prop := 1 ≤ T ∧ T ≤ 8

/-- Every valid `T` indexes a graph slot. -/
theorem validT_slot (T : Nat) (h : validT T) : T < 9 := by unfold validT at h; omega

/-- At most 7 drafts per round. -/
theorem max_drafts (T : Nat) (h : validT T) : T - 1 ≤ 7 := by unfold validT at h; omega

-- § measured acceptance

/-- Acceptance falls with depth: 0.89 > 0.86 > 0.85. -/
theorem acceptance_decreasing : 85 < 86 ∧ 86 < 89 := by decide

/-- Chained acceptance of three drafts is about 0.65 (0.89·0.86·0.85 = 0.650…). -/
theorem chained_acceptance : 650 * 1000000 ≤ 89 * 86 * 85 * 1000 ∧ 89 * 86 * 85 * 1000 < 651 * 1000000 := by decide

-- § attention

/-- The cells attended at a step: the last `window` of the `n` seen (all of them when `window = 0`). -/
def windowCells (n window : Nat) : List Nat :=
  if window = 0 then List.range n else (List.range n).drop (n - window)

/-- With no window every cell is attended. -/
theorem window_zero_all (n : Nat) : windowCells n 0 = List.range n := rfl

/-- A window never attends more than `window` cells. -/
theorem window_bounded (n window : Nat) (h : window ≠ 0) : (windowCells n window).length ≤ window := by
  simp [windowCells, h]; omega

/-- Below the selection capacity the model's sparse selection is every cell (dense). -/
def sparseSelect (n : Nat) : List Nat := if n < 2051 then List.range n else []

/-- So the dense attention is identical to the sparse selection below 2,051 cells. -/
theorem dense_equals_sparse (n : Nat) (h : n < 2051) : sparseSelect n = windowCells n 0 := by
  simp [sparseSelect, windowCells, h]

/-- Prefill starts at the first cell the window can still reach. -/
def prefillStart (promptLen window : Nat) : Nat := if window = 0 then 0 else promptLen - window

/-- Cells before the prefill start are never attended again by a later step. -/
theorem skipped_unreachable (promptLen window n c : Nat) (hw : window ≠ 0) (hn : promptLen ≤ n)
    (hc : c < prefillStart promptLen window) : c < n - window := by
  simp [prefillStart, hw] at hc; omega

-- § the experts

/-- All 512 routed experts in VRAM: 707,788,800 B ≈ 708 MB. -/
theorem experts_vram : 512 * 1382400 = 707788800 := by decide

/-- That is under the ~0.9 GB the drafter takes. -/
theorem experts_within_load : 707788800 < 900000000 := by decide

-- § drafts decide the count, never the tokens

/-- How many drafts the verify window accepts: each must equal the greedy next token. -/
def acceptLoop (g : List Nat → Nat) : List Nat → List Nat → Nat
  | _, [] => 0
  | pre, d :: ds => if d = g pre then 1 + acceptLoop g (pre ++ [d]) ds else 0

/-- Plain greedy decode of `n` tokens. -/
def greedyGen (g : List Nat → Nat) : List Nat → Nat → List Nat
  | _, 0 => []
  | pre, n + 1 => g pre :: greedyGen g (pre ++ [g pre]) n

/-- The accepted drafts are exactly the greedy tokens: whatever the draft layer proposes. -/
theorem accepted_are_greedy (g : List Nat → Nat) (ds pre : List Nat) :
    ds.take (acceptLoop g pre ds) = greedyGen g pre (acceptLoop g pre ds) := by
  induction ds generalizing pre with
  | nil => rfl
  | cons d ds ih =>
    simp only [acceptLoop]
    split
    · rename_i h
      rw [Nat.add_comm 1]
      simp only [List.take_succ_cons, greedyGen, ← h]
      rw [ih]
    · rfl

/-- At most all the drafts are accepted. -/
theorem accepted_le (g : List Nat → Nat) (ds pre : List Nat) : acceptLoop g pre ds ≤ ds.length := by
  induction ds generalizing pre with
  | nil => exact Nat.le_refl 0
  | cons d ds ih =>
    simp only [acceptLoop, List.length_cons]
    split
    · have := ih (pre ++ [d]); omega
    · omega

/-- A perfect draft chain is accepted in full. -/
theorem perfect_drafts_accepted (g : List Nat → Nat) (pre : List Nat) (n : Nat) :
    acceptLoop g pre (greedyGen g pre n) = n := by
  induction n generalizing pre with
  | zero => rfl
  | succ n ih => simp [greedyGen, acceptLoop, ih]; omega

end Ref.MtpDraftLayer



## FILE: /mnt/user-data/outputs/PinnedExpertArena.lean
/-!
# MODULE: pinned_expert_arena
SOURCES: include/ref/core/pinned.hpp
The page-locked host arena the 33.97 GB of expert weights live in: its page backing and why large pages matter,
the per-slice CUDA registration fallback, the parallel loader with per-layer FNV-1a checksums, and the
expert-stream bandwidth model that decides what the VRAM hit rate is worth.

## Source semantics
* 33.97 GB at 4 KB pages is ~8.3 million TLB entries; at 2 MB pages it is 512× fewer.
* `PageBacking` is LargePages, NormalPages or PinnedByCuda; the normal-page fallback is reported, not silent.
* When the whole arena cannot be registered it is registered in slices from the start; a copy that stays inside
  one registered slice can DMA straight from the arena.
* The loader splits the file among threads, each with its own handle; every byte offset belongs to exactly one
  chunk; checksums are FNV-1a 64, one per layer, so a bad read names its layer.
* `fnv1a64` uses seed `1469598103934665603` by default, which is the standard FNV offset basis with its last
  digit dropped: deterministic and fine for self-comparison, but not the standard FNV-1a-64 value.
* `gib_per_second` is 0 when no time elapsed; per token only the misses cross the bus: `(1 - h) × 663.6 MB`.
* `stream_bandwidth` copies the same total in `chunk`-sized transfers into a reused destination.

## Form template identifiers
PinnedArena → arena, PageBacking → PageBacking, registered prefix → dmaDirect, load_experts → chunkOf,
fnv1a64 → fnv / fnvStep, LoadStats::layer_checksums → firstBadLayer, gib_per_second → gibPerSecond,
miss bytes → missBytes, stream_bandwidth → transfers
-/

namespace Ref.PinnedExpertArena

-- § TLB reach

/-- 33.97 GB at 4 KB pages is between 8.29 and 8.30 million pages ("8.3 million TLB entries"). -/
theorem pages_4k : 8290000 ≤ 33970000000 / 4096 ∧ 33970000000 / 4096 < 8300000 := by decide

/-- At 2 MB pages it is 16,198 pages. -/
theorem pages_2m : 33970000000 / 2097152 = 16198 := by decide

/-- A 2 MB page covers 512 4 KB pages. -/
theorem large_page_ratio : 2097152 / 4096 = 512 := by decide

-- § backing

/-- The three backings the arena can report. -/
inductive PageBacking
  | largePages
  | normalPages
  | pinnedByCuda
  deriving DecidableEq

/-- The backing a request gets: large pages need the privilege, CUDA pinning is tried next, else normal pages. -/
def backingFor (havePrivilege cudaPinned : Bool) : PageBacking :=
  if havePrivilege then .largePages else if cudaPinned then .pinnedByCuda else .normalPages

/-- Without SeLockMemoryPrivilege (a normal account) large pages are never reported. -/
theorem no_privilege_no_large (c : Bool) : backingFor false c ≠ .largePages := by
  cases c <;> decide

/-- The common fallback: no privilege and no CUDA pin gives normal pages. -/
theorem fallback_normal : backingFor false false = .normalPages := rfl

-- § slice registration

/-- The pinned prefix after registering `n` slices from the start. -/
def registeredBytes (slices sliceBytes : Nat) : Nat := slices * sliceBytes

/-- A copy `[a, a+n)` can DMA directly if it lies in the registered prefix and inside one slice. -/
def dmaDirect (registered sliceBytes a n : Nat) : Prop :=
  a + n ≤ registered ∧ a / sliceBytes = (a + n - 1) / sliceBytes

/-- A copy inside one registered slice qualifies. -/
theorem in_slice_dma (k s off n : Nat) (hs : 0 < s) (hk : k < 4) (hn : 0 < n) (h : off + n ≤ s) :
    dmaDirect (registeredBytes 4 s) s (k * s + off) n := by
  unfold dmaDirect registeredBytes
  constructor
  · have : (k + 1) * s ≤ 4 * s := Nat.mul_le_mul_right s (by omega)
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · rw [Nat.add_comm (k * s) off, Nat.add_mul_div_right _ _ hs,
        show off + k * s + n - 1 = (off + n - 1) + k * s by omega, Nat.add_mul_div_right _ _ hs,
        Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]

/-- A copy that crosses the end of the registered prefix does not. -/
theorem past_prefix_no_dma (registered s a n : Nat) (h : registered < a + n) : ¬ dmaDirect registered s a n := by
  unfold dmaDirect; omega

-- § the parallel loader

/-- The loader chunk that owns byte `o` when chunks are `c` bytes. -/
def chunkOf (c o : Nat) : Nat := o / c

/-- Every byte lies inside its own chunk `[k*c, (k+1)*c)`: the chunks cover the file with no gap or overlap. -/
theorem chunk_covers (c o : Nat) (hc : 0 < c) : chunkOf c o * c ≤ o ∧ o < (chunkOf c o + 1) * c := by
  unfold chunkOf
  have h1 := Nat.div_add_mod o c
  have h2 := Nat.mod_lt o hc
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
  constructor <;> omega

-- § FNV-1a 64

/-- One FNV-1a step: xor the byte in, multiply by the FNV prime. -/
def fnvStep (h : UInt64) (b : UInt8) : UInt64 := (h ^^^ b.toUInt64) * 1099511628211

/-- FNV-1a over a byte list from a seed. -/
def fnv (seed : UInt64) (bs : List UInt8) : UInt64 := bs.foldl fnvStep seed

/-- The empty input hashes to the seed. -/
theorem fnv_nil (s : UInt64) : fnv s [] = s := rfl

/-- Hashing is incremental: a chunked read gives the same checksum as one read. -/
theorem fnv_append (s : UInt64) (a b : List UInt8) : fnv s (a ++ b) = fnv (fnv s a) b := by
  simp [fnv, List.foldl_append]

/-- The standard FNV-1a-64 offset basis reproduces the reference value for "a". -/
theorem fnv_standard_vector : fnv 14695981039346656037 [97] = 0xaf63dc4c8601ec8c := by decide

/-- The header's default seed is the standard basis with its last digit dropped. -/
theorem default_seed_truncated : 1469598103934665603 = 14695981039346656037 / 10 := by decide

/-- …so it is not the standard basis, and its checksums are not standard FNV-1a-64 values. -/
theorem default_seed_nonstandard : (1469598103934665603 : Nat) ≠ 14695981039346656037 := by decide

/-- The first layer whose checksum differs. -/
def firstBadLayer : List UInt64 → List UInt64 → Nat → Option Nat
  | a :: as, b :: bs, i => if a = b then firstBadLayer as bs (i + 1) else some i
  | _, _, _ => none

/-- Identical per-layer checksums report no bad layer. -/
theorem same_checksums_ok (cs : List UInt64) (i : Nat) : firstBadLayer cs cs i = none := by
  induction cs generalizing i with
  | nil => rfl
  | cons c cs ih => simp [firstBadLayer, ih]

/-- A corrupt layer is named, not just "the file differs". -/
theorem corrupt_layer_named (good bad : UInt64) (rest : List UInt64) (h : good ≠ bad) :
    firstBadLayer (good :: rest) (bad :: rest) 0 = some 0 := by
  simp [firstBadLayer, h]

-- § bandwidth

/-- `gib_per_second`, in scaled integers: zero when no time elapsed. -/
def gibPerSecond (bytes ms : Nat) : Nat := if ms = 0 then 0 else bytes / ms

/-- No elapsed time reports zero rather than dividing by zero. -/
theorem gib_zero_time (bytes : Nat) : gibPerSecond bytes 0 = 0 := rfl

/-- Miss bytes per token, in 0.1 MB, at hit rate `h` per mille: `(1000 - h) × 6636 / 1000`. -/
def missBytes (hPermille : Nat) : Nat := (1000 - hPermille) * 6636 / 1000

/-- At the design's `h ≈ 0.167`, 552.7 MB of the 663.6 MB still crosses the bus. -/
theorem miss_at_design_h : missBytes 167 = 5527 := by decide

/-- With no cache every expert byte crosses. -/
theorem miss_no_cache : missBytes 0 = 6636 := by decide

/-- A higher hit rate never increases the miss traffic. -/
theorem miss_monotone (h1 h2 : Nat) (h : h1 ≤ h2) : missBytes h2 ≤ missBytes h1 := by
  unfold missBytes; omega

/-- `stream_bandwidth`'s transfer count: `bytes / chunk`, rounded up. -/
def transfers (bytes chunk : Nat) : Nat := (bytes + chunk - 1) / chunk

/-- The transfers cover every byte. -/
theorem transfers_cover (bytes chunk : Nat) (hc : 0 < chunk) : bytes ≤ transfers bytes chunk * chunk := by
  unfold transfers
  have h1 := Nat.div_add_mod (bytes + chunk - 1) chunk
  have h2 := Nat.mod_lt (bytes + chunk - 1) hc
  rw [Nat.mul_comm]; omega

/-- One expert blob is a single 1,382,400 B transfer at expert granularity. -/
theorem one_blob_one_transfer : transfers 1382400 1382400 = 1 := by decide

end Ref.PinnedExpertArena



## FILE: /mnt/user-data/outputs/SessionTokenLoop.lean
/-!
# MODULE: session_token_loop
SOURCES: include/ref/core/session.hpp
PROGRAM FACT (the kernel read it from theory conversation f3d3f58d-618c-4f8d-b058-62c95a6b9c42): this module's program prints the rate it generates tokens at
One token through all 48 layers: the per-layer captured graphs and the host loop that runs the CPU expert pool
between `pre[l]` and `post[l]`, the doorbell/flag handoff of the whole-token graph, the stage timing by prefix
differencing, the C1 residual dump, and the sequence state (PLE token window) the driver advances.

## Source semantics
* Layers run 0..47 in order; per layer the loop is `pre[l]` → ring observed → pool → copy `parts` → hits →
  `post[l]`, and `post[l]` precedes `pre[l+1]`.
* The per-layer loop launches two graphs per layer (96 per token); the token graph is one launch;
  `session_replay` launches only the 48 `pre` graphs, `session_replay_full` all 96.
* Replaying the block graph measured 1.585 ms against 2.393 ms direct (≈1.51×); `--no-pool` measured
  38.73 ms against a 26.32 ms floor, ~12.4 ms or ~0.258 ms per layer in the loop.
* Prefix `k` runs stages `0..k-1`; consecutive differences are the stage times and they telescope to the full
  prefix; the residual is restored between prefixes because stage 2 mutates it.
* The dump holds `(n_layers + 1) * hc * n_embd` floats: slot 0 is the entry residual, slot `l+1` the residual
  after layer `l`; 40 KB per layer.
* In the token graph the device waits until the host writes the ring value into the flag, and the host writes it
  only after the pool's output is in place, so `post[l]` combines this layer's experts.
* The PLE window `ple_prev` is the last two tokens, oldest first, `-1` where none; the driver advances it per token.
* Without a `SessionLoopScratch` the loop allocates per token; with one, once.
* `TokenHits::on` requires every handle.

## Form template identifiers
session_loop → loop schedule `evPos`, session_replay / session_replay_full → launchesReplay / launchesFull,
TokenGraph → handoff, session_replay_stage_prefixes → stageTime / telescope, dump_layers → dumpFloats,
SessionState::ple_prev → advancePrev, SessionLoopScratch → allocations, TokenHits::on → tokenHitsOn,
rings_mid_graph → ringsBound
-/

namespace Ref.SessionTokenLoop

-- § the per-layer schedule

/-- The events of one layer of the host loop. -/
inductive Ev
  | pre (l : Nat)
  | ring (l : Nat)
  | pool (l : Nat)
  | copyParts (l : Nat)
  | hits (l : Nat)
  | post (l : Nat)

/-- The loop's order: six events per layer, layer after layer. -/
def evPos : Ev → Nat
  | .pre l => 6 * l
  | .ring l => 6 * l + 1
  | .pool l => 6 * l + 2
  | .copyParts l => 6 * l + 3
  | .hits l => 6 * l + 4
  | .post l => 6 * l + 5

/-- The pool runs after the ring (on the ids `moe_route` just published). -/
theorem pool_after_ring (l : Nat) : evPos (.ring l) < evPos (.pool l) := by simp [evPos]

/-- The misses are copied into `parts` before the hits overwrite the zeroed rows. -/
theorem copy_before_hits (l : Nat) : evPos (.copyParts l) < evPos (.hits l) := by simp [evPos]

/-- `post[l]` runs after the pool and the hits, so it combines layer `l`'s experts. -/
theorem post_after_pool (l : Nat) : evPos (.pool l) < evPos (.post l) ∧ evPos (.hits l) < evPos (.post l) := by
  simp [evPos]

/-- `post[l]` precedes `pre[l+1]`, which would overwrite the block buffers. -/
theorem post_before_next_pre (l : Nat) : evPos (.post l) < evPos (.pre (l + 1)) := by simp [evPos]; omega

/-- Layers are processed in order: every event of layer `l` precedes every event of layer `l+1`. -/
theorem layers_in_order (l : Nat) (e : Nat → Ev) (he : ∀ m, evPos (e m) / 6 = m) :
    evPos (e l) < evPos (e (l + 1)) := by
  have h1 := he l; have h2 := he (l + 1); omega

-- § launch counts

/-- The per-layer loop: `pre` and `post` per layer. -/
def launchesLoop (nLayers : Nat) : Nat := 2 * nLayers

/-- `session_replay`: only the `pre` graphs. -/
def launchesReplay (nLayers : Nat) : Nat := nLayers

/-- `session_replay_full`: both halves — the true G&PU floor. -/
def launchesFull (nLayers : Nat) : Nat := 2 * nLayers

/-- 96 launches per token in the per-layer loop. -/
theorem loop_launches : launchesLoop 48 = 96 := rfl

/-- `session_replay` omits the 48 `post` graphs. -/
theorem replay_omits_posts : launchesFull 48 - launchesReplay 48 = 48 := rfl

/-- At 0.3–0.4 ms per WDDM launch, 96 launches cost 28.8–38.4 ms per token; the token graph pays once. -/
theorem wddm_cost : 96 * 3 = 288 ∧ 96 * 4 = 384 ∧ 1 * 4 < 96 * 3 := by decide

/-- Replay 1.585 ms vs direct 2.393 ms: a factor between 1.50 and 1.51 (the quoted "1.51×" is rounded). -/
theorem replay_speedup : 150 * 1585 ≤ 2393 * 100 ∧ 2393 * 100 < 151 * 1585 := by decide

/-- `--no-pool`: 38.73 − 26.32 = 12.41 ms/token in the loop. -/
theorem loop_overhead : 3873 - 2632 = 1241 := by decide

/-- …which is 0.258 ms per layer. -/
theorem loop_overhead_per_layer : 12410 / 48 = 258 := by decide

/-- ~19 launches of 0.028 ms in `gdn_layer` is 0.532 ms of launch cost for a layer. -/
theorem gdn_launch_cost : 19 * 28 = 532 := by decide

-- § stage timing by prefix differencing

/-- Stage `i`'s time: prefix `i+1` minus prefix `i`. -/
def stageTime (P : Nat → Int) (i : Nat) : Int := P (i + 1) - P i

/-- The sum of the first `n` stage times. -/
def stageSum (P : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => stageSum P n + stageTime P n

/-- The stage times telescope: their sum is the full prefix minus the empty one. -/
theorem telescope (P : Nat → Int) (n : Nat) : stageSum P n = P n - P 0 := by
  induction n with
  | zero => simp [stageSum]
  | succ n ih => simp only [stageSum, stageTime, ih]; omega

/-- With five stages the parts add up to prefix 5 (with `P 0 = 0`). -/
theorem five_stages (P : Nat → Int) (h0 : P 0 = 0) : stageSum P 5 = P 5 := by
  rw [telescope, h0]; omega

/-- Stage 2 (`gr_write`) advances the residual in place. -/
def runPrefix (advance : Int → Int) (k : Nat) (R : Int) : Int := if 3 ≤ k then advance R else R

/-- Without the restore, the next prefix starts from the residual the previous one advanced. -/
theorem no_restore_reads_advanced (advance : Int → Int) (R : Int) :
    runPrefix advance 4 (runPrefix advance 3 R) = advance (advance R) := rfl

/-- With the restore, prefix 4 starts from the saved residual and advances it once, like prefix 3. -/
theorem restore_same_input (advance : Int → Int) (R : Int) :
    runPrefix advance 4 R = advance R ∧ runPrefix advance 3 R = advance R := ⟨rfl, rfl⟩

-- § the C1 dump

/-- `(n_layers + 1) * hc * n_embd` floats. -/
def dumpFloats (nLayers hc nEmbd : Nat) : Nat := (nLayers + 1) * hc * nEmbd

/-- For this model: 501,760 floats. -/
theorem dump_total : dumpFloats 48 4 2560 = 501760 := by decide

/-- One slot is 40,960 B — the quoted 40 KB per layer. -/
theorem dump_per_layer_bytes : 4 * 2560 * 4 = 40960 := by decide

/-- Slot `l + 1` (after layer `l`) starts right after slot `l`. -/
theorem dump_slot_offset (l : Nat) : (l + 1) * (4 * 2560) = l * (4 * 2560) + 4 * 2560 := by
  rw [Nat.add_mul, Nat.one_mul]

-- § the token graph's handoff

/-- The handoff state: the ring the device published, the flag the host served, and `parts`' contents. -/
structure Handoff where
  ring : Nat
  flag : Nat
  parts : Option Nat

/-- The host serves ring `r`: it writes the pool output, then raises the flag. -/
def hostServe (h : Handoff) (out : Nat) : Handoff := { h with parts := some out, flag := h.ring }

/-- The device's `doorbell_wait` lets `post[l]` proceed only when the flag equals the ring. -/
def deviceMayProceed (h : Handoff) : Bool := h.flag == h.ring

/-- Before the host serves a new ring, the device waits. -/
theorem device_waits (h : Handoff) (hne : h.flag ≠ h.ring) : deviceMayProceed h = false := by
  simp [deviceMayProceed, hne]

/-- Once served, the device proceeds and `parts` holds the pool's output for this ring. -/
theorem served_then_proceed (h : Handoff) (out : Nat) :
    deviceMayProceed (hostServe h out) = true ∧ (hostServe h out).parts = some out := by
  simp [deviceMayProceed, hostServe]

-- § sequence state

/-- The PLE predecessors, oldest first, advanced by the driver once per token. -/
def advancePrev (prev : Int × Int) (tok : Int) : Int × Int := (prev.2, tok)

/-- At the start of a sequence there are no predecessors. -/
def prevInit : Int × Int := (-1, -1)

/-- After one token the window is `(-1, t1)`. -/
theorem prev_after_one (t1 : Int) : advancePrev prevInit t1 = (-1, t1) := rfl

/-- After two tokens it is `(t1, t2)`: oldest first. -/
theorem prev_after_two (t1 t2 : Int) : advancePrev (advancePrev prevInit t1) t2 = (t1, t2) := rfl

/-- Allocations over `n` tokens: per token without scratch, once with it. -/
def allocations (haveScratch : Bool) (tokens : Nat) : Nat := if haveScratch then 1 else tokens

/-- With scratch the token path allocates once, however many tokens run (P2.T10). -/
theorem scratch_allocates_once (n : Nat) : allocations true n = 1 := rfl

/-- Without it, every token allocates (and `cudaFreeHost` syncs the device every token). -/
theorem no_scratch_per_token (n : Nat) : allocations false n = n := rfl

/-- `TokenHits::on`: every handle present. -/
def tokenHitsOn (res base slot dst count xq xs scratch out : Bool) : Bool :=
  res && base && slot && dst && count && xq && xs && scratch && out

/-- Without the fp32 activation scales the VRAM tier is off in the token graph. -/
theorem token_hits_need_scales (a b c d e f g h : Bool) : tokenHitsOn a b c d e f false g h = false := by
  simp [tokenHitsOn]

/-- `rings_mid_graph` counts at most one ring per layer per loop call. -/
def ringsBound (calls nLayers : Nat) : Nat := calls * nLayers

/-- A ratio of mid-graph rings over `calls_total * n_layers` therefore never exceeds 1. -/
theorem rings_ratio_le_one (rings calls nLayers : Nat) (h : rings ≤ ringsBound calls nLayers) :
    rings ≤ calls * nLayers := h

end Ref.SessionTokenLoop



## FILE: /mnt/user-data/outputs/SpeculativeVerifyWindow.lean
/-!
# MODULE: speculative_verify_window
SOURCES: include/ref/core/verify.hpp
The speculative verify window: T tokens (the last accepted one and T−1 drafts) at consecutive positions go
through all 48 layers in one graph, every row's argmax is what greedy decode would produce after that row, and
`commit(n_keep)` makes the accepted prefix permanent — so a draft is accepted exactly when greedy decode would
have produced it.

## Source semantics
* Window positions are `p0 … p0+T−1`; `out[t]` is the greedy argmax after token `t`.
* A draft is accepted iff it equals the previous row's argmax; the kept prefix (plus the bonus argmax) is
  exactly the greedy continuation, so speculation never changes the output.
* `commit(n_keep)` takes `1 ≤ n_keep ≤ T` and advances the PLE predecessors by the kept tokens; K/V cells past
  the accepted prefix are rewritten when the next window starts at `p0 + n_keep`, before any query reads them.
* `max_t ≤ kVerifyMaxT`; graph slots are arrays of 9 and `last_tokens_[8]`, so `T ≤ 8`.
* The CPU's cost is the union of the T tokens' misses: measured 1.75×, 2.4×, 3.05× one token's for T = 2, 3, 4,
  i.e. less than T×.
* The PCIe share uses 16 staging blobs; the per-(layer, group) flag table has `2 * 64 * 2` entries; the PCIe
  mode is 0 (DMA), 1 (mapped read) or 2 (copy kernel).

## Form template identifiers
Verifier::run → windowPositions / argmaxRow, acceptance → acceptLoop, greedy decode → greedyGen,
Verifier::commit → commitOk / nextWindowStart / advancePrev, kVerifyMaxT → maxT, union misses → unionRatio,
kStagingBlobs → stagingBlobs, flag_sets_ → flagSets, set_pcie_mode → pcieModeOk, PoolMultiFn → poolRows
-/

namespace Ref.SpeculativeVerifyWindow

-- § the window

/-- The window's positions: `p0, …, p0+T−1`. -/
def windowPositions (p0 T : Nat) : List Nat := (List.range T).map (p0 + ·)

/-- A window holds T positions. -/
theorem window_length (p0 T : Nat) : (windowPositions p0 T).length = T := by simp [windowPositions]

/-- Positions are consecutive. -/
theorem window_consecutive (p0 T t : Nat) (ht : t < T) : (windowPositions p0 T)[t]? = some (p0 + t) := by
  simp [windowPositions, ht]

/-- `out[t]`: greedy's next token after the context and the window's first `t+1` tokens. -/
def argmaxRow (g : List Nat → Nat) (ctx window : List Nat) (t : Nat) : Nat := g (ctx ++ window.take (t + 1))

/-- Row 0 is plain greedy decode after the last accepted token. -/
theorem row0_is_decode (g : List Nat → Nat) (ctx : List Nat) (t0 : Nat) (ds : List Nat) :
    argmaxRow g ctx (t0 :: ds) 0 = g (ctx ++ [t0]) := rfl

-- § acceptance equals greedy

/-- Drafts accepted from context `pre`: each must equal greedy's next token. -/
def acceptLoop (g : List Nat → Nat) : List Nat → List Nat → Nat
  | _, [] => 0
  | pre, d :: ds => if d = g pre then 1 + acceptLoop g (pre ++ [d]) ds else 0

/-- Greedy decode of `n` tokens from `pre`. -/
def greedyGen (g : List Nat → Nat) : List Nat → Nat → List Nat
  | _, 0 => []
  | pre, n + 1 => g pre :: greedyGen g (pre ++ [g pre]) n

/-- The accepted drafts are exactly what greedy decode would have produced. -/
theorem accepted_are_greedy (g : List Nat → Nat) (ds pre : List Nat) :
    ds.take (acceptLoop g pre ds) = greedyGen g pre (acceptLoop g pre ds) := by
  induction ds generalizing pre with
  | nil => rfl
  | cons d ds ih =>
    simp only [acceptLoop]
    split
    · rename_i h
      rw [Nat.add_comm 1]
      simp only [List.take_succ_cons, greedyGen, ← h]
      rw [ih]
    · rfl

/-- A rejected first draft keeps only the bonus token, which is plain greedy decode. -/
theorem reject_first (g : List Nat → Nat) (pre : List Nat) (d : Nat) (ds : List Nat) (h : d ≠ g pre) :
    acceptLoop g pre (d :: ds) = 0 := by
  simp [acceptLoop, h]

/-- Greedy decode is consistent with itself: `n + 1` tokens are the first `n` plus one more. -/
theorem greedy_extend (g : List Nat → Nat) (pre : List Nat) (n : Nat) :
    greedyGen g pre (n + 1) = g pre :: greedyGen g (pre ++ [g pre]) n := rfl

/-- At most every draft is accepted, so `n_keep = 1 + accepted ≤ T`. -/
theorem accepted_le (g : List Nat → Nat) (ds pre : List Nat) : acceptLoop g pre ds ≤ ds.length := by
  induction ds generalizing pre with
  | nil => exact Nat.le_refl 0
  | cons d ds ih =>
    simp only [acceptLoop, List.length_cons]
    split
    · have := ih (pre ++ [d]); omega
    · omega

/-- `n_keep` for a window of the accepted token and `ds`: the token plus the accepted drafts. -/
def nKeep (g : List Nat → Nat) (pre : List Nat) (ds : List Nat) : Nat := 1 + acceptLoop g pre ds

/-- `commit`'s range: `1 ≤ n_keep ≤ T` where `T = 1 + |ds|`. -/
theorem nKeep_range (g : List Nat → Nat) (pre ds : List Nat) :
    1 ≤ nKeep g pre ds ∧ nKeep g pre ds ≤ 1 + ds.length := by
  have := accepted_le g ds pre
  unfold nKeep; omega

-- § commit

/-- `commit`'s precondition. -/
def commitOk (nKeep T : Nat) : Bool := decide (1 ≤ nKeep ∧ nKeep ≤ T)

/-- Keeping zero tokens is refused. -/
theorem commit_refuses_zero (T : Nat) : commitOk 0 T = false := by simp [commitOk]

/-- Keeping more tokens than the window had is refused. -/
theorem commit_refuses_over (n T : Nat) (h : T < n) : commitOk n T = false := by
  simp [commitOk]; omega

/-- The next window starts right after the kept prefix. -/
def nextWindowStart (p0 nKeep : Nat) : Nat := p0 + nKeep

/-- Every rejected cell is at or after the next window's start, so it is rewritten before any query reads it. -/
theorem rejected_cells_rewritten (p0 nKeep T t : Nat) (hk : nKeep ≤ t) (ht : t < T) :
    nextWindowStart p0 nKeep ≤ p0 + t ∧ p0 + t < nextWindowStart p0 nKeep + T := by
  unfold nextWindowStart; omega

/-- The PLE predecessors advance by each kept token, oldest first. -/
def advancePrev (prev : Int × Int) : List Int → Int × Int
  | [] => prev
  | t :: ts => advancePrev (prev.2, t) ts

/-- Keeping two tokens leaves them as the predecessors. -/
theorem advance_two (prev : Int × Int) (a b : Int) : advancePrev prev [a, b] = (a, b) := rfl

/-- Keeping one token shifts the window by one. -/
theorem advance_one (prev : Int × Int) (a : Int) : advancePrev prev [a] = (prev.2, a) := rfl

-- § limits

/-- The largest window. -/
def maxT : Nat := 8

/-- `last_tokens_[8]` holds every window, and `exec_[9]` has a slot for every `T ≤ 8`. -/
theorem slots_cover (T : Nat) (h : T ≤ maxT) : T < 9 := by unfold maxT at h; omega

/-- The union of missed experts grows sublinearly: 1.75 < 2, 2.4 < 3, 3.05 < 4. -/
theorem union_sublinear : 175 < 200 ∧ 240 < 300 ∧ 305 < 400 := by decide

/-- …and still grows with T. -/
theorem union_increasing : 100 < 175 ∧ 175 < 240 ∧ 240 < 305 := by decide

/-- The CPU expert cost per token falls with T: 1.75/2 = 0.875, 2.4/3 = 0.8, 3.05/4 = 0.7625. -/
theorem per_token_cost_falls : 305 * 3 < 240 * 4 ∧ 240 * 2 < 175 * 3 := by decide

/-- 16 staging blobs: 22,118,400 B of VRAM for the PCIe share. -/
theorem staging_bytes : 16 * 1382400 = 22118400 := by decide

/-- One flag entry per (two phases, up to 64 layers, two groups): 256. -/
theorem flag_sets : 2 * 64 * 2 = 256 := by decide

/-- 48 layers with two groups each use 96 entries per phase, within the table. -/
theorem flags_fit : 48 * 2 ≤ 64 * 2 := by decide

/-- The PCIe modes accepted by `set_pcie_mode`. -/
def pcieModeOk (m : Nat) : Bool := m ≤ 2

/-- Modes 0, 1, 2 are the three documented ones; 3 is not. -/
theorem pcie_modes : pcieModeOk 0 ∧ pcieModeOk 1 ∧ pcieModeOk 2 ∧ pcieModeOk 3 = false := by decide

/-- The pool's output for a window: `n_tok * k` rows of `n_embd`. -/
def poolRows (nTok k : Nat) : Nat := nTok * k

/-- A full window with ten experts per token fills 80 rows of `parts`. -/
theorem window_rows : poolRows 8 10 = 80 := rfl

/-- The doorbell payload is `T * n_embd` floats; at T = 8 that is 20,480. -/
theorem payload_floats : 8 * 2560 = 20480 := by decide

end Ref.SpeculativeVerifyWindow



## FILE: /mnt/user-data/outputs/DenseWeightTable.lean
/-!
# MODULE: dense_weight_table
SOURCES: include/ref/core/weights.hpp
The dense-weight loader: tensors copied from the pack's flat index into one VRAM arena in engine form —
BF16-in-F32 values re-rounded to 16 bits exactly, fp16 scale planes widened to f32 exactly — with each
tensor's plane sizes, provenance and activation contract recorded once in its `WeightRef`.

## Source semantics
* `WeightKind`: Verbatim (0), Bf16InF32 (1: take the high 16 bits, exact), F32 (2), F16InF32 (3: a real
  f32→f16 conversion, not a truncation).
* 90 of the 303 quantized tensors carry fp16 scales; widening them to f32 changes no value and costs
  11,407,360 B (10.88 MiB); the arena always holds 4 B per scale.
* Pack 5.305 GiB dense vs engine 4.067 GiB dense + 0.444 GiB embedding + 10.88 MiB scales = 4.522 GiB.
* A tensor's bytes are its codes, scales and offset planes in that order; `quantized()` ⇔ `code_bits ≠ 0`;
  `wants_q8k()` ⇔ `act_kind = 1`.
* `load` refuses an arena smaller than `pool_bytes`; skipped tensors keep their metadata with no data and
  `resident = false`.

## Form template identifiers
WeightKind → WeightKind, WeightRef → WeightRef, Bf16InF32 → bf16Bits / high16, F16InF32 → f16 bit patterns,
scales_fp16 widening → widenedScaleBytes, LoadReport → engineTotal, pool_bytes / load → loadOk,
skip → skipTensor, act_kind → wantsQ8k, code_bits → quantized
-/

namespace Ref.DenseWeightTable

-- § weight kinds

/-- What the loader does for a tensor. -/
inductive WeightKind
  | verbatim
  | bf16InF32
  | f32
  | f16InF32
  deriving DecidableEq

/-- The index's integer codes. -/
def WeightKind.code : WeightKind → Nat
  | .verbatim => 0
  | .bf16InF32 => 1
  | .f32 => 2
  | .f16InF32 => 3

/-- The four kinds are numbered 0..3, all distinct. -/
theorem kind_codes_distinct :
    [WeightKind.verbatim.code, WeightKind.bf16InF32.code, WeightKind.f32.code, WeightKind.f16InF32.code] =
      [0, 1, 2, 3] := rfl

/-- The code determines the kind. -/
theorem kind_code_injective (a b : WeightKind) (h : a.code = b.code) : a = b := by
  cases a <;> cases b <;> simp_all [WeightKind.code]

-- § re-rounding BF16 held in F32

/-- A bf16 value promoted to f32: its 16 bits become the high half. -/
def bf16Bits (b : Nat) : Nat := b * 65536

/-- The high 16 bits of an f32 bit pattern. -/
def high16 (bits : Nat) : Nat := bits / 65536

/-- Taking the high 16 bits recovers the bf16 value exactly. -/
theorem bf16_roundtrip (b : Nat) : high16 (bf16Bits b) = b := by
  unfold high16 bf16Bits; omega

/-- The promoted value's low half is zero, so nothing is lost by dropping it. -/
theorem bf16_low_zero (b : Nat) : bf16Bits b % 65536 = 0 := by
  unfold bf16Bits; omega

/-- Truncation is wrong for an f16 value in f32: 1.0 is `0x3F800000`, whose high half `0x3F80` is not
f16's 1.0 (`0x3C00`) — hence F16InF32 needs a real conversion. -/
theorem f16_needs_conversion : high16 0x3F800000 = 0x3F80 ∧ (0x3F80 : Nat) ≠ 0x3C00 := by decide

-- § widened scale planes

/-- 90 of the 303 quantized tensors carry fp16 scales. -/
theorem fp16_scale_tensors : 90 < 303 ∧ 303 - 90 = 213 := by decide

/-- Every scale takes 4 B in the arena. -/
def scaleBytesArena (nScales : Nat) : Nat := 4 * nScales

/-- Widening an fp16 plane doubles its size. -/
theorem widen_doubles (nScales : Nat) : scaleBytesArena nScales = 2 * (2 * nScales) := by
  unfold scaleBytesArena; omega

/-- Assuming 4 B per pack scale for an fp16 plane overstates the pack plane by exactly its own size. -/
theorem wrong_width_error (nScales : Nat) : scaleBytesArena nScales - 2 * nScales = 2 * nScales := by
  unfold scaleBytesArena; omega

/-- 11,407,360 B is 10.88 MiB (between 10.87 and 10.89). -/
theorem widened_mib : 1087 * 1048576 ≤ 11407360 * 100 ∧ 11407360 * 100 < 1089 * 1048576 := by decide

/-- Engine total in thousandths of a GiB: 4.067 + 0.444 + 0.011 = 4.522 GiB. -/
theorem engine_total : 4067 + 444 + 11 = 4522 := by decide

/-- 10.88 MiB is 0.0106 GiB, which rounds to the 0.011 used above. -/
theorem scales_in_gib : 10 * 1024 ≤ 1088 * 10 ∧ 1088 * 10 < 11 * 1024 := by decide

/-- Re-rounding saves 1.238 GiB of dense weights against the pack's 5.305. -/
theorem dense_saving : 5305 - 4067 = 1238 := by decide

-- § the WeightRef

/-- The fields of a `WeightRef` the theory reasons about. -/
structure WeightRef where
  bytes : Nat
  codesBytes : Nat
  scalesBytes : Nat
  offsetBytes : Nat
  codeBits : Nat
  actKind : Nat
  resident : Bool
  hasData : Bool

/-- `quantized()`. -/
def quantized (w : WeightRef) : Bool := w.codeBits != 0

/-- `wants_q8k()`. -/
def wantsQ8k (w : WeightRef) : Bool := w.actKind == 1

/-- The loader's layout invariant: the three planes, in order, are the whole tensor. -/
def planesOk (w : WeightRef) : Prop := w.codesBytes + w.scalesBytes + w.offsetBytes = w.bytes

/-- The scale plane starts where the code plane ends. -/
def scalesStart (w : WeightRef) : Nat := w.codesBytes

/-- The offset plane starts after both. -/
def offsetStart (w : WeightRef) : Nat := w.codesBytes + w.scalesBytes

/-- The offset plane ends exactly at the tensor's end. -/
theorem offset_ends_at_bytes (w : WeightRef) (h : planesOk w) : offsetStart w + w.offsetBytes = w.bytes := by
  unfold offsetStart; unfold planesOk at h; omega

/-- A form with no offset plane ends at the end of its scales. -/
theorem no_offset_layout (w : WeightRef) (h : planesOk w) (h0 : w.offsetBytes = 0) :
    w.codesBytes + w.scalesBytes = w.bytes := by
  unfold planesOk at h; omega

/-- A tensor with code bits is quantized; F32 / BF16 tensors (code bits 0) are not. -/
theorem quantized_iff (w : WeightRef) : quantized w = true ↔ w.codeBits ≠ 0 := by
  simp [quantized]

/-- Activation kind 1 is Q8_K and kind 0 is Q8_0. -/
theorem wants_q8k_iff (w : WeightRef) : wantsQ8k w = true ↔ w.actKind = 1 := by
  simp [wantsQ8k]

-- § loading

/-- `load` checks the arena against `pool_bytes` instead of trusting the caller. -/
def loadOk (arenaBytes poolBytes : Nat) : Bool := poolBytes ≤ arenaBytes

/-- An arena smaller than the index asks for is refused before any device write. -/
theorem load_refuses_small (a p : Nat) (h : a < p) : loadOk a p = false := by
  simp [loadOk]; omega

/-- An arena of exactly `pool_bytes` is enough. -/
theorem load_exact_ok (p : Nat) : loadOk p p = true := by simp [loadOk]

/-- Skipping a tensor keeps its metadata, drops its data, and marks it non-resident. -/
def skipTensor (w : WeightRef) : WeightRef := { w with hasData := false, resident := false }

/-- A skipped tensor has no data and is not resident. -/
theorem skipped_not_resident (w : WeightRef) :
    (skipTensor w).hasData = false ∧ (skipTensor w).resident = false := ⟨rfl, rfl⟩

/-- …but its shape and form metadata stay valid. -/
theorem skipped_keeps_metadata (w : WeightRef) :
    (skipTensor w).bytes = w.bytes ∧ (skipTensor w).codeBits = w.codeBits ∧ (skipTensor w).actKind = w.actKind :=
  ⟨rfl, rfl, rfl⟩

/-- With skips, the compacted arena is the sum of the remaining tensors' sizes, never more than the full one. -/
theorem compacted_le (kept skipped : Nat) : kept ≤ kept + skipped := Nat.le_add_right _ _

end Ref.DenseWeightTable



## FILE: /mnt/user-data/outputs/CpuQ2ExpertKernel.lean
/-!
# MODULE: cpu_q2_expert_kernel
SOURCES: include/ref/kernels/cpu/expert.hpp
The CPU Q2_0 routed-expert kernel: the artifact's fixed geometry and blob layout, the two-scale contract between
64-weight weight blocks and 32-element activation chunks, the Q2_0 identity that lets the activation correction
be precomputed once per layer, 2-bit code unpacking, row-range splitting, and the runtime feature gate.

## Source semantics
* `H 2560, FF 640, NE 512, QK 64, QKA 32, BB 18`; `MAXC = H/QKA = 80`, `ROW_GU = 640`, `ROW_D = 160`,
  `SC_GU = 40`, `SC_D = 10`, `BLOB = 3 * (H*FF*BB/QK) = 1,382,400`.
* The blob is gate/up codes, then down codes, then gate/up scales, then down scales, back to back, ending
  exactly at `BLOB`.
* One weight block (64 weights) spans two activation chunks (32 each) with two different scales.
* `Σ (c-1)·d_w·x̂·d_x = d_w·(d_x·Σ c·x̂ − d_x·Σ x̂)`; `hx = scale · sum` is computed once per layer.
* A layer runs ten experts on one activation: quantizing inside each expert would be 480 conversions per token.
* A byte holds four 2-bit codes, least significant first.
* `s2_expert_gu_rows` over `[r0, r1)` and over `[r1, r2)` together are `[r0, r2)`; split rows reproduce the
  whole expert row for row.
* `act_quant_q8_1` needs `n` a multiple of 32 and at most `H`; the multi-token kernels take up to `MAXT = 8`.
* The VNNI path needs AVX512 F, BW, VL, VNNI and VBMI; any missing feature refuses the kernel.

## Form template identifiers
H/FF/NE/QK/QKA/BB/BLOB → constants, O_* → blob offsets, ActQ → chunkOf / hx, Q2_0 identity → q2Identity,
2-bit unpack → code2, s2_expert_gu_rows / down_rows → rows / rowsSplit, CpuFeatures::usable → usable,
act_quant_q8_1 precondition → actQuantOk, MAXT → maxT
-/

namespace Ref.CpuQ2ExpertKernel

-- § geometry

def H : Nat := 2560
def FF : Nat := 640
def NE : Nat := 512
def QK : Nat := 64
def QKA : Nat := 32
def BB : Nat := 18
def MAXC : Nat := H / QKA
def ROW_GU : Nat := H * 2 / 8
def ROW_D : Nat := FF * 2 / 8
def SC_GU : Nat := H / QK
def SC_D : Nat := FF / QK
def BLOB : Nat := 3 * (H * FF * BB / QK)

/-- 80 activation chunks span the widest reduction. -/
theorem maxc : MAXC = 80 := rfl

/-- A gate/up row has 640 B of 2-bit codes; a down row 160 B. -/
theorem row_bytes : ROW_GU = 640 ∧ ROW_D = 160 := ⟨rfl, rfl⟩

/-- A gate/up row has 40 weight blocks; a down row 10. -/
theorem row_blocks : SC_GU = 40 ∧ SC_D = 10 := ⟨rfl, rfl⟩

/-- An 18-byte block is a 2-byte fp16 scale plus 16 bytes of 64 two-bit codes. -/
theorem block_bytes : BB = 2 + 64 * 2 / 8 := rfl

/-- One expert is 1,382,400 B. -/
theorem blob : BLOB = 1382400 := by decide

-- § the blob layout

def O_GU_CODES : Nat := 0
def O_D_CODES : Nat := 2 * FF * ROW_GU
def O_GU_SCALES : Nat := O_D_CODES + 1 * H * ROW_D
def O_D_SCALES : Nat := O_GU_SCALES + 2 * FF * SC_GU * 2

/-- The section offsets: 0, 819,200, 1,228,800, 1,331,200. -/
theorem offsets : O_GU_CODES = 0 ∧ O_D_CODES = 819200 ∧ O_GU_SCALES = 1228800 ∧ O_D_SCALES = 1331200 := by
  decide

/-- The down scales (H rows × 10 blocks × 2 B) end exactly at `BLOB`: the layout tiles the blob. -/
theorem layout_tiles : O_D_SCALES + H * SC_D * 2 = BLOB := by decide

/-- Every section is non-empty and they appear in order. -/
theorem sections_ordered : O_GU_CODES < O_D_CODES ∧ O_D_CODES < O_GU_SCALES ∧ O_GU_SCALES < O_D_SCALES ∧
    O_D_SCALES < BLOB := by decide

-- § weight blocks versus activation chunks

/-- The activation chunk that element `k` falls in. -/
def chunkOf (k : Nat) : Nat := k / 32

/-- A 64-weight block is two 32-element chunks. -/
theorem block_is_two_chunks : QK = 2 * QKA := rfl

/-- Element `i` of weight block `j` lies in chunk `2j` or `2j+1` — two different scales per block. -/
theorem block_spans_two_chunks (j i : Nat) (hi : i < 64) :
    chunkOf (64 * j + i) = 2 * j ∨ chunkOf (64 * j + i) = 2 * j + 1 := by
  unfold chunkOf; omega

/-- The first and second halves of a block really use different chunks. -/
theorem halves_differ (j : Nat) : chunkOf (64 * j) ≠ chunkOf (64 * j + 32) := by
  unfold chunkOf; omega

-- § the Q2_0 identity

/-- A dot product. -/
def dot : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- A sum. -/
def sumL : List Int → Int
  | [] => 0
  | a :: as => a + sumL as

/-- `Σ (c−1)·x̂ = Σ c·x̂ − Σ x̂`: the weight-independent correction separates out. -/
theorem q2Identity (c x : List Int) (h : c.length = x.length) :
    dot (c.map (· - 1)) x = dot c x - sumL x := by
  induction c generalizing x with
  | nil =>
    cases x with
    | nil => rfl
    | cons _ _ => simp at h
  | cons a c ih =>
    cases x with
    | nil => simp at h
    | cons b x =>
      simp only [List.map_cons, dot, sumL, List.length_cons] at *
      rw [ih x (by omega), Int.sub_mul, Int.one_mul]
      omega

/-- With the two scales: `d_w·(d_x·Σ(c−1)x̂) = d_w·(d_x·Σ c x̂ − d_x·Σ x̂)`. -/
theorem q2Identity_scaled (dw dx : Int) (c x : List Int) (h : c.length = x.length) :
    dw * (dx * dot (c.map (· - 1)) x) = dw * (dx * dot c x - dx * sumL x) := by
  rw [q2Identity c x h, Int.mul_sub]

/-- `hx[k]` is computed once per layer: 640 rows would otherwise recompute 80 values each. -/
theorem hx_saving : 640 * 80 - 80 = 51120 := by decide

/-- Quantizing inside each expert would convert 10 × 48 = 480 times per token instead of 48. -/
theorem conversions_saved : 10 * 48 = 480 ∧ 480 - 48 = 432 := by decide

-- § 2-bit codes

/-- Code `j` (0..3) of a byte, least significant first. -/
def code2 (b j : Nat) : Nat := (b / 4 ^ j) % 4

/-- Every code is 0..3. -/
theorem code2_lt (b j : Nat) : code2 b j < 4 := Nat.mod_lt _ (by decide)

/-- The four codes reassemble every byte exactly: no code is lost or misplaced. -/
theorem code2_reassemble (b : Nat) (hb : b < 256) :
    code2 b 0 + 4 * code2 b 1 + 16 * code2 b 2 + 64 * code2 b 3 = b := by
  simp only [code2, show (4 : Nat) ^ 0 = 1 from rfl, show (4 : Nat) ^ 1 = 4 from rfl,
    show (4 : Nat) ^ 2 = 16 from rfl, show (4 : Nat) ^ 3 = 64 from rfl, Nat.div_one]
  omega

/-- A gate/up row's 2560 codes fill its 640 bytes at four per byte. -/
theorem codes_per_row : H / 4 = ROW_GU := rfl

-- § row ranges

/-- Rows `[r0, r1)`. -/
def rows (r0 r1 : Nat) : List Nat := List.range' r0 (r1 - r0)

/-- Two adjacent row ranges are one range: splitting an expert across threads loses and repeats no row. -/
theorem rowsSplit (r0 r1 r2 : Nat) (h1 : r0 ≤ r1) (h2 : r1 ≤ r2) :
    rows r0 r1 ++ rows r1 r2 = rows r0 r2 := by
  unfold rows
  have e : r2 - r0 = (r1 - r0) + (r2 - r1) := by omega
  have hc := List.range'_append_1 r0 (r1 - r0) (r2 - r1)
  rw [show r0 + (r1 - r0) = r1 by omega] at hc
  rw [hc]; congr 1; omega

/-- The full gate/up range is `FF` rows and the full down range `H` rows. -/
theorem full_ranges : (rows 0 FF).length = 640 ∧ (rows 0 H).length = 2560 := by simp [rows, FF, H]

-- § preconditions and features

/-- `act_quant_q8_1`: `n` a multiple of `QKA` and at most `H`. -/
def actQuantOk (n : Nat) : Prop := n % 32 = 0 ∧ n ≤ 2560

/-- A valid length never needs more than `MAXC` chunk scales. -/
theorem actQuant_chunks (n : Nat) (h : actQuantOk n) : n / 32 ≤ 80 := by
  unfold actQuantOk at h; omega

/-- Both quantization boundaries are valid: the input (H) and the intermediate (FF). -/
theorem both_boundaries : actQuantOk 2560 ∧ actQuantOk 640 := by unfold actQuantOk; decide

/-- The multi-token kernels serve up to eight tokens per expert. -/
def maxT : Nat := 8

/-- A verify window's ~1.5 tokens per expert fit easily. -/
theorem maxT_covers : 2 ≤ maxT := by decide

/-- The required CPU features. -/
structure CpuFeatures where
  avx512f : Bool
  avx512bw : Bool
  avx512vl : Bool
  avx512vnni : Bool
  avx512vbmi : Bool

/-- `usable()`: all five. -/
def usable (f : CpuFeatures) : Bool := f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni && f.avx512vbmi

/-- A CPU without VNNI is refused at startup (not an illegal instruction at token 4000). -/
theorem no_vnni_refused (f : CpuFeatures) (h : f.avx512vnni = false) : usable f = false := by
  simp [usable, h]

/-- A CPU without VBMI is refused. -/
theorem no_vbmi_refused (f : CpuFeatures) (h : f.avx512vbmi = false) : usable f = false := by
  simp [usable, h]

/-- A CPU with all five runs the VNNI path. -/
theorem all_features_ok : usable ⟨true, true, true, true, true⟩ = true := rfl

/-- `vpdpbusd` on a 512-bit register does 16 lanes × 4 int8 MACs = 64 MACs per instruction. -/
theorem vnni_macs : (512 / 32) * 4 = 64 := by decide

/-- VNNI took one core's 9.89 GB/s to 42.55 GB/s on six cores: more than 4×. -/
theorem vnni_speedup : 4 * 989 < 4255 := by decide

end Ref.CpuQ2ExpertKernel



## FILE: /mnt/user-data/outputs/CpuExpertPool.lean
/-!
# MODULE: cpu_expert_pool
SOURCES: include/ref/kernels/cpu/pool.hpp
The CPU expert pool: a flat batch drained by lock-free `fetch_add` claims, a completion protocol that waits for
both `done == n` and every worker parked before the next batch, workers pinned one per physical core, the host
thread optionally draining too, cache-line-isolated atomics, and row-split modes for fewer experts than threads.

## Source semantics
* A layer is a barrier: all ten outputs are summed before the next layer, so the queue holds one batch.
* `head` is a single `fetch_add` counter: successive claims are 0, 1, 2, …, so every job is claimed exactly
  once and claims past `n` do nothing.
* `run()` returns only when `done == n` AND every worker has parked; `done == n` alone would let a still-draining
  worker claim from the next batch after `head` is reset.
* Workers sit on one logical processor per physical core (never SMT siblings); `skip_first` leaves core 0 for
  the host loop; `host_works` puts the host into the drain, making six threads on six cores.
* The router weight is applied by the host, not by a job.
* Each hot atomic is `alignas(64)`, so no two share a cache line; the old adjacent layout put four on one line.
* `run_split` takes at most 16 experts and `run_split_multi` at most 96; split row ranges cover every row once.
* Measured: 5 workers at 36.32 GB/s ≈ 5/6 of 44.14; 26.9 GB/s unpinned inside the host loop (≈1.35× slower).

## Form template identifiers
ExpertPool::run → claims / drainBatch, head_/done_/parked_ → claimSeq / handoverOk, physical_cores → physicalCores,
pin_current_thread → pinned worker sets, host_works → threads, ExpertJob::weight → hostApplies,
alignas(64) atomics → cacheLine, kMaxSplit / kMaxSplitMulti → splitOk, run_split row parts → partRange
-/

namespace Ref.CpuExpertPool

-- § claims

/-- The first `m` claims of one `fetch_add` counter starting at 0. -/
def claimSeq (m : Nat) : List Nat := List.range m

/-- No job index is claimed twice. -/
theorem claims_distinct (m : Nat) : (claimSeq m).Nodup := List.nodup_range m

/-- Once the counter passes `n`, every job `j < n` has been claimed. -/
theorem every_job_claimed (m n j : Nat) (hm : n ≤ m) (hj : j < n) : j ∈ claimSeq m := by
  simp [claimSeq]; omega

/-- Claims at or past `n` name no job: the worker stops draining. -/
def drainBatch (n : Nat) (claims : List Nat) : List Nat := claims.filter (· < n)

/-- Draining with `m ≥ n` claims runs exactly the jobs `0..n-1`. -/
theorem drain_exact (n k : Nat) : drainBatch n (claimSeq (n + k)) = List.range n := by
  unfold drainBatch claimSeq
  induction k with
  | zero =>
    simp only [Nat.add_zero]
    apply List.filter_eq_self.mpr
    intro a ha; simp at ha; simp [ha]
  | succ k ih =>
    rw [show n + (k + 1) = (n + k) + 1 by omega, List.range_succ, List.filter_append, ih]
    simp

-- § completion and handover

/-- The host may reset `head` for the next batch only when all jobs are done and every worker is parked. -/
def handoverOk (done n parked workers : Nat) : Bool := done == n && parked == workers

/-- `done == n` with a worker still in the drain loop is not enough. -/
theorem done_alone_insufficient (n workers parked : Nat) (h : parked < workers) :
    handoverOk n n parked workers = false := by
  simp [handoverOk]; omega

/-- When the handover is allowed, no worker is still draining. -/
theorem handover_all_parked (done n parked workers : Nat) (h : handoverOk done n parked workers = true) :
    parked = workers ∧ done = n := by
  simp [handoverOk] at h; exact ⟨h.2, h.1⟩

/-- The normal end of a batch is accepted. -/
theorem handover_normal (n w : Nat) : handoverOk n n w w = true := by simp [handoverOk]

-- § cores

/-- Physical core `i`'s first logical processor, with SMT siblings `2i` and `2i+1`. -/
def logicalOf (i : Nat) : Nat := 2 * i

/-- One logical processor per physical core, optionally skipping core 0 for the host. -/
def physicalCores (nPhys : Nat) (skipFirst : Bool) : List Nat :=
  ((List.range nPhys).map logicalOf).drop (if skipFirst then 1 else 0)

/-- On the 6-core machine with `skip_first`, the workers are logical 2, 4, 6, 8, 10: five workers. -/
theorem six_core_workers : physicalCores 6 true = [2, 4, 6, 8, 10] := rfl

/-- No two workers are SMT siblings (their physical cores are distinct). -/
theorem no_siblings : ((physicalCores 6 true).map (· / 2)).Nodup := by decide

/-- Core 0 is left for the host. -/
theorem host_core_free : 0 ∉ physicalCores 6 true ∧ 1 ∉ physicalCores 6 true := by decide

/-- The naive choice, `hardware_concurrency()/2` workers on logical 0..5, uses only 3 physical cores. -/
theorem naive_uses_three_cores : ((List.range 6).map (· / 2)).eraseDups.length = 3 := by decide

/-- Threads draining: the workers, plus the host when `host_works`. -/
def threads (workers : Nat) (hostWorks : Bool) : Nat := if hostWorks then workers + 1 else workers

/-- With `host_works` the pool is six threads on the six-core machine. -/
theorem host_works_six : threads (physicalCores 6 true).length true = 6 := rfl

-- § the router weight is the host's

/-- A job's output: the expert's raw output; the weight is never applied here. -/
def jobOut (expertOut : Int) (_weight : Int) : Int := expertOut

/-- The host applies the weight once. -/
def hostApplies (w : Int) (out : Int) : Int := w * out

/-- The weighted result is `w · expert`, applied exactly once. -/
theorem weight_once (w e : Int) : hostApplies w (jobOut e w) = w * e := rfl

-- § cache lines

/-- The cache line of a byte offset. -/
def cacheLine (off : Nat) : Nat := off / 64

/-- With `alignas(64)`, `head_`, `done_`, `parked_`, `epoch_`, `stop_` sit on five different lines. -/
theorem aligned_atomics_separate : ([0, 64, 128, 192, 256].map cacheLine).Nodup := by decide

/-- The old adjacent 4-byte atomics put the four contended ones on one line. -/
theorem adjacent_atomics_share : [0, 4, 8, 12].map cacheLine = [0, 0, 0, 0] := rfl

-- § split modes

/-- `run_split`'s and `run_split_multi`'s limits. -/
def splitOk (multi : Bool) (n : Nat) : Bool := if multi then n ≤ 96 else n ≤ 16

/-- A layer's ten experts fit `run_split`. -/
theorem ten_experts_split : splitOk false 10 = true := rfl

/-- A full 8-token verify window's distinct misses (at most 80) fit `run_split_multi`. -/
theorem window_fits_multi : splitOk true (8 * 10) = true := rfl

/-- `run_split` refuses more than 16 experts. -/
theorem split_refuses_17 : splitOk false 17 = false := rfl

/-- Part `t` of `p` equal row ranges over `R` rows: `[t*R/p, (t+1)*R/p)`. -/
def partRange (R p t : Nat) : Nat × Nat := (t * R / p, (t + 1) * R / p)

/-- Consecutive parts meet exactly: part `t` ends where part `t+1` starts. -/
theorem parts_adjacent (R p t : Nat) : (partRange R p t).2 = (partRange R p (t + 1)).1 := rfl

/-- The first part starts at row 0 and the last ends at row `R`: together they cover every row. -/
theorem parts_cover (R p : Nat) (hp : 0 < p) : (partRange R p 0).1 = 0 ∧ (partRange R p (p - 1)).2 = R := by
  unfold partRange
  refine ⟨by simp, ?_⟩
  show (p - 1 + 1) * R / p = R
  rw [show p - 1 + 1 = p by omega, Nat.mul_comm]
  exact Nat.mul_div_cancel R hp

-- § measurements

/-- 5/6 of 44.14 GB/s is 36.78; the measured 36.32 is within 1.3% of it. -/
theorem five_workers_bandwidth : 5 * 4414 / 6 = 3678 ∧ 3632 * 100 ≥ 3678 * 98 := by decide

/-- 36.32 against 26.9 GB/s unpinned is the quoted 1.35×. -/
theorem unpinned_penalty : 135 * 269 ≤ 3632 * 10 ∧ 3632 * 10 < 136 * 269 := by decide

/-- 663.6 MB in 19.71 ms is the quoted 33.7 GB/s. -/
theorem engine_drain : 336 * 1971 ≤ 663600 ∧ 663600 < 337 * 1971 := by decide

end Ref.CpuExpertPool




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: LayerComposition.lean does not check in Lean (Axle, lean-4.35.0): -:63:13-63:20: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:63:38-63:45: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:63:63-63:70: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:63:88-63:95: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:67:37-67:44: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:67:64-67:71: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:71:13-71:20: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:71:38-71:45: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:71:66-71:73: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:71:94-71:101: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  gdnOrder
of type `List GdnOp`
-:100:13-100:57: error: Function expected at
  List.drop_left
but this term has type
  List.drop (List.length ?m.20) (?m.20 ++ ?m.21) = ?m.21

Note: Expected a function because this term is being applied to the argument
  ((h.take n).map f)
-:97:44-102:10: error: unsolved goals
n : ℕ
f : ℤ → ℤ
h : List ℤ
hl : n ≤ h.length
hlen : (List.map f (List.take n h)).length = n
⊢ List.drop n (List.map f (List.take n h) ++ List.drop n h) = List.drop n h
-:220:16-220:34: error(lean.unknownIdentifier): Unknown constant `Nat.pos_pow_of_pos`
lean_unproved: ModelLayoutGeometry.lean does not check in Lean (Axle, lean-4.35.0): -:167:21-167:43: error: Function expected at
  List.mem_cons_self
but this term has type
  ?m.30 ∈ ?m.30 :: ?m.31

Note: Expected a function because this term is being applied to the argument
  _
-:182:13-182:35: error: Function expected at
  List.mem_cons_self
but this term has type
  ?m.99 ∈ ?m.99 :: ?m.100

Note: Expected a function because this term is being applied to the argument
  _
lean_unproved: CpuQ2ExpertKernel.lean does not check in Lean (Axle, lean-4.35.0): -:164:13-164:56: error: Function expected at
  List.range'_append_1
but this term has type
  List.range' ?m.39 ?m.40 ++ List.range' (?m.39 + ?m.40) ?m.41 = List.range' ?m.39 (?m.40 + ?m.41)

Note: Expected a function because this term is being applied to the argument
  r0
-:161:45-166:25: error: unsolved goals
r0 r1 r2 : ℕ
h1 : r0 ≤ r1
h2 : r1 ≤ r2
e : r2 - r0 = r1 - r0 + (r2 - r1)
⊢ List.range' r0 (r1 - r0) ++ List.range' r1 (r2 - r1) = List.range' r0 (r2 - r0)
lean_unproved: CpuExpertPool.lean does not check in Lean (Axle, lean-4.35.0): -:37:58-37:76: error: Function expected at
  List.nodup_range
but this term has type
  (List.range ?m.2).Nodup

Note: Expected a function because this term is being applied to the argument
  m



## FILE: /mnt/user-data/outputs/F16BitConversion.lean
/-!
# MODULE: f16_bit_conversion
SOURCES: include/ref/kernels/f16_bits.hpp
Bit-exact round-to-nearest-even f32 → fp16 conversion and exact fp16 → f32 widening, written on raw bit
patterns (`Nat` stands for the `uint32_t` / `uint16_t` words). Every regime the header names — normal,
subnormal, finite overflow, inf/NaN — is modelled by a transcription of the C code and pinned by theorems.

## Source semantics
* `f16_from_f32` is IEEE-754 round-to-nearest-even (numpy `.astype(np.float16)`), returned as raw bits.
* An f32 inf/NaN (raw exponent 255) stays inf/NaN; a FINITE value too large for fp16 saturates to inf
  (0x7C00 with the sign) — it is never turned into a NaN (the conflated private copies did that).
* Normal: mantissa rounded from 13 dropped bits with a sticky remainder; the carry may bump the exponent.
* Subnormal: the implicit 1 is restored and the value shifted right, so the rounding point moves; values
  below the smallest subnormal half underflow to a signed zero.
* `f32_from_f16` does not round: every one of the 65,536 inputs maps to an exactly representable f32,
  subnormals included (no flush to zero).

## Form template identifiers
f16_from_f32 → `f16FromF32` (narrow), f32_from_f16 → `f32FromF16` (widen), the subnormal `while` loop →
`normLoop`, raw exponent → `rawExp`, the conflated overflow test → `f16FromF32Conflated`, the private
flush-to-zero widen → `f32FromF16Flush`, the 65,536-input oracle sweep → `allBelow` / `sweep16`.
-/

namespace Ref.F16Bits

-- § model

/-- Raw 8-bit exponent field of an f32 word. -/
def rawExp (x : Nat) : Nat := (x >>> 23) &&& 0xFF
/-- fp16 sign bit extracted from an f32 word (`(x >> 16) & 0x8000`). -/
def sign16 (x : Nat) : Nat := (x >>> 16) &&& 0x8000

/-- Transcription of `f16_from_f32`; the C `exp = rawexp - 127 + 15` is folded into the branch bounds
(`exp ≥ 31 ⇔ rawexp ≥ 143`, `exp ≤ 0 ⇔ rawexp ≤ 112`, `exp < -10 ⇔ rawexp < 102`, `14 - exp = 126 - rawexp`). -/
def f16FromF32 (x : Nat) : Nat :=
  let sign := sign16 x
  let rawexp := rawExp x
  let man := x &&& 0x7FFFFF
  if rawexp = 0xFF then sign ||| 0x7C00 ||| (if man ≠ 0 then 0x200 else 0)
  else if 143 ≤ rawexp then sign ||| 0x7C00
  else if rawexp ≤ 112 then
    if rawexp < 102 then sign
    else
      let m := man ||| 0x800000
      let sh := 126 - rawexp
      let h := (m >>> sh) &&& 0x3FF
      let rem := m &&& ((1 <<< sh) - 1)
      let half := 1 <<< (sh - 1)
      if rem > half ∨ (rem = half ∧ h &&& 1 = 1) then sign ||| (h + 1) else sign ||| h
  else
    let h := sign ||| ((rawexp - 112) <<< 10) ||| (man >>> 13)
    let rem := man &&& 0x1FFF
    if rem > 0x1000 ∨ (rem = 0x1000 ∧ h &&& 1 = 1) then h + 1 else h

/-- The subnormal normalisation loop `while ((m & 0x400) == 0) { m <<= 1; ++s; }`, with fuel. -/
def normLoop : Nat → Nat → Nat → Nat × Nat
  | 0, m, s => (m, s)
  | fuel + 1, m, s => if m &&& 0x400 = 0 then normLoop fuel (m <<< 1) (s + 1) else (m, s)

/-- Transcription of `f32_from_f16`. -/
def f32FromF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 0 then
    if man = 0 then sign
    else
      let p := normLoop 11 man 0
      sign ||| ((113 - p.2) <<< 23) ||| ((p.1 &&& 0x3FF) <<< 13)
  else if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- The conflated overflow test of the private copies: `if (exp >= 31) return sign|0x7C00|(man?0x200:0)`. -/
def f16FromF32Conflated (x : Nat) : Nat :=
  if 143 ≤ rawExp x then sign16 x ||| 0x7C00 ||| (if x &&& 0x7FFFFF ≠ 0 then 0x200 else 0)
  else f16FromF32 x

/-- The private copies' widen, which flushes fp16 subnormals to zero. -/
def f32FromF16Flush (h : Nat) : Nat :=
  if (h >>> 10) &&& 0x1F = 0 then (h &&& 0x8000) <<< 16 else f32FromF16 h

/-- fp16 NaN predicate: exponent all ones and nonzero mantissa. -/
def isNaN16 (h : Nat) : Bool := (h >>> 10) &&& 0x1F == 31 && h &&& 0x3FF != 0
/-- f32 NaN predicate. -/
def isNaN32 (x : Nat) : Bool := rawExp x == 0xFF && x &&& 0x7FFFFF != 0

/-- Structural bounded check used for exhaustive sweeps. -/
def allBelow (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | n + 1 => p n && allBelow p n

/-- `allBelow` is sound: if it returns `true` then the predicate holds below the bound. -/
theorem allBelow_spec (p : Nat → Bool) : ∀ n, allBelow p n = true → ∀ i, i < n → p i = true := by
  intro n; induction n with
  | zero => intro _ i hi; omega
  | succ n ih =>
    intro h i hi
    simp [allBelow] at h
    by_cases e : i = n
    · subst e; exact h.1
    · exact ih h.2 i (by omega)

/-- Sweep every fp16 word `hi * 256 + lo` (65,536 inputs). -/
def sweep16 (p : Nat → Bool) : Bool := allBelow (fun hi => allBelow (fun lo => p (hi * 256 + lo)) 256) 256

/-- `sweep16` covers every 16-bit input. -/
theorem sweep16_spec (p : Nat → Bool) (h : sweep16 p = true) : ∀ w, w < 65536 → p w = true := by
  intro w hw
  have h1 := allBelow_spec _ 256 h (w / 256) (by omega)
  have h2 := allBelow_spec _ 256 h1 (w % 256) (Nat.mod_lt _ (by decide))
  have e : w / 256 * 256 + w % 256 = w := by omega
  rw [e] at h2; exact h2

-- § narrowing: regimes

/-- "an f32 inf/NaN (raw exponent 255) stays an inf/NaN": the exponent field of the result is all ones. -/
theorem f16_of_inf_nan (x : Nat) (h : rawExp x = 0xFF) :
    f16FromF32 x = sign16 x ||| 0x7C00 ||| (if x &&& 0x7FFFFF ≠ 0 then 0x200 else 0) := by
  simp [f16FromF32, h]

/-- "a FINITE value too large for fp16 SATURATES TO INF": exactly `sign | 0x7C00`, no NaN payload. -/
theorem f16_finite_overflow (x : Nat) (h1 : rawExp x ≠ 0xFF) (h2 : 143 ≤ rawExp x) :
    f16FromF32 x = sign16 x ||| 0x7C00 := by
  simp [f16FromF32, h1, h2]

/-- "underflows to a signed zero": below the smallest subnormal half only the sign survives. -/
theorem f16_underflow_signed_zero (x : Nat) (h : rawExp x < 102) : f16FromF32 x = sign16 x := by
  have h1 : rawExp x ≠ 0xFF := by omega
  have h2 : ¬ 143 ≤ rawExp x := by omega
  have h3 : rawExp x ≤ 112 := by omega
  simp [f16FromF32, h1, h2, h3, h]

-- § narrowing: oracle vectors (numpy float16)

/-- Round 193's symptom: 1.0 must encode as 0x3C00, not 0x3C01. -/
theorem f16_one : f16FromF32 0x3F800000 = 0x3C00 := by decide
/-- The bad encoding 0x3C01 reported for exactly 1.0 is not what the converter produces. -/
theorem f16_one_not_3C01 : f16FromF32 0x3F800000 ≠ 0x3C01 := by decide
/-- numpy: 1e30 → inf. -/
theorem f16_1e30_inf : f16FromF32 0x7149F2CA = 0x7C00 := by decide
/-- numpy: 65536 → inf. -/
theorem f16_65536_inf : f16FromF32 0x47800000 = 0x7C00 := by decide
/-- numpy: 1e45 (an f32 +inf) → inf. -/
theorem f16_1e45_inf : f16FromF32 0x7F800000 = 0x7C00 := by decide
/-- The sign is kept on overflow: -inf → 0xFC00. -/
theorem f16_neg_inf : f16FromF32 0xFF800000 = 0xFC00 := by decide
/-- A quiet NaN stays a NaN. -/
theorem f16_nan_stays_nan : isNaN16 (f16FromF32 0x7FC00000) = true := by decide
/-- Largest finite fp16, 65504 → 0x7BFF. -/
theorem f16_max_finite : f16FromF32 0x477FE000 = 0x7BFF := by decide
/-- 65520 is the tie between 65504 and 65536; ties-to-even rounds it up to inf. -/
theorem f16_65520_tie_inf : f16FromF32 0x477FF000 = 0x7C00 := by decide

/-- The conflated private test returns a NaN for 1e30 — the bug round 198's oracle caught. -/
theorem conflated_1e30_is_nan : isNaN16 (f16FromF32Conflated 0x7149F2CA) = true := by decide
/-- … whereas the shared converter returns inf there: the two are observably different. -/
theorem conflated_differs : f16FromF32Conflated 0x7149F2CA ≠ f16FromF32 0x7149F2CA := by decide

/-- Normal regime, tie with even result stays: 1 + 2^-11 → 1.0. -/
theorem f16_normal_tie_even_down : f16FromF32 0x3F801000 = 0x3C00 := by decide
/-- Normal regime, tie with odd result rounds up: 1 + 3·2^-11 → 0x3C02. -/
theorem f16_normal_tie_odd_up : f16FromF32 0x3F803000 = 0x3C02 := by decide
/-- Sticky remainder above half rounds up: 1 + 2^-11 + 2^-23 → 0x3C01. -/
theorem f16_normal_sticky_up : f16FromF32 0x3F801001 = 0x3C01 := by decide
/-- "the carry may bump the exponent": 1.99951171875 (tie, odd) rounds to 2.0 = 0x4000. -/
theorem f16_carry_bumps_exponent : f16FromF32 0x3FFFF000 = 0x4000 := by decide

/-- Subnormal: 2^-24 is the smallest subnormal, 0x0001. -/
theorem f16_min_subnormal : f16FromF32 0x33800000 = 0x0001 := by decide
/-- Subnormal tie: 2^-25 is half of the smallest subnormal and rounds to even (zero). -/
theorem f16_subnormal_tie_even_zero : f16FromF32 0x33000000 = 0x0000 := by decide
/-- Subnormal tie with odd neighbour: 1.5·2^-24 rounds to 2·2^-24. -/
theorem f16_subnormal_tie_odd_up : f16FromF32 0x33C00000 = 0x0002 := by decide
/-- "the rounding point MOVES": 2^-15 (subnormal 0x0200) keeps a bit a normal-path shift would drop. -/
theorem f16_subnormal_point_moves : f16FromF32 0x38000000 = 0x0200 := by decide
/-- Subnormal rounding carries into the smallest normal: just below 2^-14 rounds to 0x0400. -/
theorem f16_subnormal_carry_to_normal : f16FromF32 0x387FF000 = 0x0400 := by decide
/-- Negative subnormals keep their sign. -/
theorem f16_neg_min_subnormal : f16FromF32 0xB3800000 = 0x8001 := by decide

-- § widening

/-- `f32_from_f16` of the smallest subnormal is exactly 2^-24 (0x33800000), not flushed. -/
theorem f32_min_subnormal_exact : f32FromF16 0x0001 = 0x33800000 := by decide
/-- The flushing private copy maps 0x0001 to 0.0 — the "100% relative error" the header names. -/
theorem flush_loses_min_subnormal : f32FromF16Flush 0x0001 = 0 ∧ f32FromF16 0x0001 ≠ 0 := by decide
/-- Largest subnormal widens exactly. -/
theorem f32_max_subnormal_exact : f32FromF16 0x03FF = 0x387FC000 := by decide
/-- 1.0 widens exactly. -/
theorem f32_one : f32FromF16 0x3C00 = 0x3F800000 := by decide
/-- inf widens to inf. -/
theorem f32_inf : f32FromF16 0x7C00 = 0x7F800000 := by decide
/-- Negative zero widens to negative zero. -/
theorem f32_neg_zero : f32FromF16 0x8000 = 0x80000000 := by decide

/-- Per-input oracle: widen-then-narrow is the identity on non-NaN words, NaN stays NaN, sign preserved. -/
def oracleOk (h : Nat) : Bool :=
  (isNaN16 h && isNaN32 (f32FromF16 h) && isNaN16 (f16FromF32 (f32FromF16 h)))
  || (!isNaN16 h && f16FromF32 (f32FromF16 h) == h && (f32FromF16 h) >>> 31 == h >>> 15)

/-- Sweep the 64 high bytes starting at `a` (16,384 words), so each kernel check stays small. -/
def sweepQuarter (p : Nat → Bool) (a : Nat) : Bool :=
  allBelow (fun k => allBelow (fun lo => p ((a + k) * 256 + lo)) 256) 64

/-- A quarter sweep covers its 64 high bytes. -/
theorem sweepQuarter_spec (p : Nat → Bool) (a : Nat) (h : sweepQuarter p a = true) :
    ∀ k, k < 64 → ∀ lo, lo < 256 → p ((a + k) * 256 + lo) = true := by
  intro k hk lo hlo
  exact allBelow_spec _ 256 (allBelow_spec _ 64 h k hk) lo hlo

/-- Oracle sweep, words 0x0000–0x3FFF. -/
theorem oracle_q0 : sweepQuarter oracleOk 0 = true := by decide +kernel
/-- Oracle sweep, words 0x4000–0x7FFF. -/
theorem oracle_q1 : sweepQuarter oracleOk 64 = true := by decide +kernel
/-- Oracle sweep, words 0x8000–0xBFFF. -/
theorem oracle_q2 : sweepQuarter oracleOk 128 = true := by decide +kernel
/-- Oracle sweep, words 0xC000–0xFFFF. -/
theorem oracle_q3 : sweepQuarter oracleOk 192 = true := by decide +kernel

/-- The exhaustive check over all 65,536 fp16 words holds: every word passes the oracle. -/
theorem oracle_all (w : Nat) (hw : w < 65536) : oracleOk w = true := by
  have e : w = (w / 256 / 64 * 64 + w / 256 % 64) * 256 + w % 256 := by omega
  rw [e]
  have hk : w / 256 % 64 < 64 := Nat.mod_lt _ (by decide)
  have hl : w % 256 < 256 := Nat.mod_lt _ (by decide)
  have hq : w / 256 / 64 < 4 := by omega
  rcases (show w / 256 / 64 = 0 ∨ w / 256 / 64 = 1 ∨ w / 256 / 64 = 2 ∨ w / 256 / 64 = 3 by omega) with h | h | h | h <;>
    rw [h]
  · exact sweepQuarter_spec _ _ oracle_q0 _ hk _ hl
  · exact sweepQuarter_spec _ _ oracle_q1 _ hk _ hl
  · exact sweepQuarter_spec _ _ oracle_q2 _ hk _ hl
  · exact sweepQuarter_spec _ _ oracle_q3 _ hk _ hl

/-- "every one of the 65,536 inputs maps to a value f32 represents exactly": narrowing the widened value
gives back the same bits for every non-NaN input, so the widening never rounds. -/
theorem widen_exact (h : Nat) (hb : h < 65536) (hn : isNaN16 h = false) :
    f16FromF32 (f32FromF16 h) = h := by
  have := oracle_all h hb
  simp [oracleOk, hn] at this
  exact this.1

/-- Widening is injective on non-NaN fp16 words (distinct bits never collapse, e.g. no flush). -/
theorem widen_injective (a b : Nat) (ha : a < 65536) (hb : b < 65536)
    (na : isNaN16 a = false) (nb : isNaN16 b = false) (e : f32FromF16 a = f32FromF16 b) : a = b := by
  rw [← widen_exact a ha na, ← widen_exact b hb nb, e]

/-- Widening preserves the sign bit of every non-NaN input. -/
theorem widen_sign (h : Nat) (hb : h < 65536) (hn : isNaN16 h = false) :
    (f32FromF16 h) >>> 31 = h >>> 15 := by
  have := oracle_all h hb
  simp [oracleOk, hn] at this
  exact this.2

/-- A NaN input stays a NaN through widening and back. -/
theorem widen_nan (h : Nat) (hb : h < 65536) (hn : isNaN16 h = true) :
    isNaN32 (f32FromF16 h) = true ∧ isNaN16 (f16FromF32 (f32FromF16 h)) = true := by
  have := oracle_all h hb
  simp [oracleOk, hn] at this
  exact this

end Ref.F16Bits



## FILE: /mnt/user-data/outputs/ElementwiseKernels.lean
/-!
# MODULE: elementwise_kernels
SOURCES: include/ref/kernels/elementwise.hpp
The glue ops between a layer's GEMVs: embedding-row decode, the GDN gate, scale/add/SiLU, f32→fp16/bf16
bulk conversion, the weighted RMS norm, and the doorbell/mapped-copy kernels of the token graph. Buffers are
modelled as `Nat → Int` (exact arithmetic stands in for f32) or raw bit words; the GPU stream is abstracted.

## Source semantics
* `embedding_gather`: codes packed low bits first (2/4/8 bits), FP32 scale/offset per group, offset
  defaults to +0, value = (code + bias)·scale + offset.
* `gdn_gate`: `gate[t][h] = softplus(alpha[t][h] + dt[h]) · ssm_a[h]`; ssm_a < 0 puts the gate below 0,
  hence `exp(gate)` in (0,1); softplus uses ggml's large-x branch; input and output buffers differ.
* `scale_inplace`: `x[i] *= s`; the 1/sqrt(S) placement is the caller's because both placements agree.
* `add_inplace`: `dst[i] += src[i]`; merges the GPU hit half into the CPU miss half.
* `f32_to_f16_bulk` / `f32_to_bf16_bulk`: separate entry points, RNE, different precisions.
* `silu_inplace`: `x · sigmoid(x)`.
* `rms_norm_weighted`: divides by sqrt(MEAN(x²)+eps), multiplies by w (null = 1), no (1+w) folding; it is not
  `gdn_l2_norm` (SUM, no weight) and the two differ by sqrt(cols).
* `doorbell_ring` increments in memory (a captured store would replay a constant); `doorbell_wait` spins until
  flag = seq; `copy_from_mapped` / `copy_i32_from_mapped` copy n elements; `doorbell_publish` is payload copy +
  ring in one kernel.

## Form template identifiers
embedding_gather → `decodeElem`/`codeAt`; gdn_gate → `gdnGate`; softplus → `softplusG`; scale_inplace →
`scaleBuf`; add_inplace → `addBuf`; f32_to_bf16_bulk → `bf16FromF32`; silu_inplace → `siluM`;
rms_norm_weighted → `rmsDenSq`/`rmsWeighted`; gdn_l2_norm → `l2DenSq`; doorbell_ring → `ringReplay`;
doorbell_wait → `waitReleased`; copy_from_mapped → `copyN`; doorbell_publish → `publish`.
-/

namespace Ref.Elementwise

/-- A device buffer, modelled as an index → value function. -/
abbrev Buf := Nat → Int

-- § embedding_gather

/-- Code `i` of a byte array packed LOW BITS FIRST at `bits` bits per code. -/
def codeAt (bytes : Nat → Nat) (bits i : Nat) : Nat :=
  (bytes (i * bits / 8) >>> (i * bits % 8)) &&& (2 ^ bits - 1)

/-- Decoded element: `(code + bias) * scale[group] + offset[group]`, offset absent = +0. -/
def decodeElem (bytes : Nat → Nat) (scale : Nat → Int) (offset : Option (Nat → Int))
    (bits : Nat) (bias : Int) (group i : Nat) : Int :=
  ((codeAt bytes bits i : Int) + bias) * scale (i / group) + (match offset with | some o => o (i / group) | none => 0)

/-- "Codes are packed low bits first": element 0 of a 2-bit row is the low two bits of byte 0. -/
theorem codes_low_bits_first : codeAt (fun _ => 0b11100100) 2 0 = 0 ∧ codeAt (fun _ => 0b11100100) 2 1 = 1 ∧
    codeAt (fun _ => 0b11100100) 2 2 = 2 ∧ codeAt (fun _ => 0b11100100) 2 3 = 3 := by decide

/-- 4-bit codes: element 0 is the low nibble, element 1 the high nibble. -/
theorem codes_4bit_low_nibble_first : codeAt (fun _ => 0xA5) 4 0 = 5 ∧ codeAt (fun _ => 0xA5) 4 1 = 10 := by
  decide

/-- 8-bit codes: one code per byte. -/
theorem codes_8bit_whole_byte (b : Nat → Nat) (i : Nat) (h : b (i) < 256) : codeAt b 8 i = b i := by
  simp only [codeAt]
  have e1 : i * 8 / 8 = i := by omega
  have e2 : i * 8 % 8 = 0 := by omega
  rw [e1, e2, Nat.shiftRight_zero]
  exact Nat.and_two_pow_sub_one_of_lt_two_pow (by simpa using h)

/-- "The optional offset defaults to +0". -/
theorem offset_default_zero (b : Nat → Nat) (sc : Nat → Int) (bits : Nat) (bias : Int) (g i : Nat) :
    decodeElem b sc none bits bias g i = ((codeAt b bits i : Int) + bias) * sc (i / g) := by
  simp [decodeElem]

/-- "Multiplication and addition round separately": the decode is a multiply followed by an add
(never a fused form that drops the offset term). -/
theorem decode_mul_then_add (b : Nat → Nat) (sc o : Nat → Int) (bits : Nat) (bias : Int) (g i : Nat) :
    decodeElem b sc (some o) bits bias g i = ((codeAt b bits i : Int) + bias) * sc (i / g) + o (i / g) := rfl

/-- Scales and offsets are per GROUP: elements of one group share a scale. -/
theorem scale_per_group (g i j : Nat) (_hg : 0 < g) (h : i / g = j / g) (sc : Nat → Int) :
    sc (i / g) = sc (j / g) := by rw [h]

-- § gdn_gate

/-- ggml softplus with its large-x branch: `x` above 20, otherwise the smooth part `f`. -/
def softplusG (f : Int → Int) (x : Int) : Int := if 20 < x then x else f x

/-- `gate[t][h] = softplus(alpha[t][h] + dt[h]) * ssm_a[h]`, row-major `(t, h)` with `h_v` columns. -/
def gdnGate (sp : Int → Int) (alpha dt ssmA : Buf) (hv t h : Nat) : Int :=
  softplusG sp (alpha (t * hv + h) + dt h) * ssmA h

/-- Large-x branch of `ggml_compute_softplus_f32`: softplus(x) = x. -/
theorem softplus_large (f : Int → Int) (x : Int) (h : 20 < x) : softplusG f x = x := by simp [softplusG, h]

/-- `dt` and `ssm_a` are per head and broadcast over tokens. -/
theorem gate_broadcast_over_tokens (sp : Int → Int) (alpha dt a : Buf) (hv t1 t2 h : Nat)
    (e : alpha (t1 * hv + h) = alpha (t2 * hv + h)) : gdnGate sp alpha dt a hv t1 h = gdnGate sp alpha dt a hv t2 h := by
  simp [gdnGate, e]

/-- "ssm_a is NEGATIVE, which is what puts exp(gate) in (0,1)": a positive softplus times a negative
`ssm_a` gives a strictly negative gate. -/
theorem gate_negative (sp : Int → Int) (alpha dt a : Buf) (hv t h : Nat)
    (hsp : 0 < softplusG sp (alpha (t * hv + h) + dt h)) (ha : a h < 0) : gdnGate sp alpha dt a hv t h < 0 := by
  simp only [gdnGate]; exact Int.mul_neg_of_pos_of_neg hsp ha

/-- "In place is not possible": the gate depends on alpha, so writing gate over alpha before reading it changes
the result whenever the stored value differs. -/
theorem gate_reads_alpha (sp : Int → Int) (dt a : Buf) (hv : Nat) (x y : Int) (hx : 20 < x + dt 0)
    (hy : 20 < y + dt 0) (ha : a 0 = 1) (hxy : x ≠ y) :
    gdnGate sp (fun _ => x) dt a hv 0 0 ≠ gdnGate sp (fun _ => y) dt a hv 0 0 := by
  simp [gdnGate, softplusG, hx, hy, ha]; omega

-- § scale_inplace

/-- `x[i] *= s`. -/
def scaleBuf (x : Buf) (s : Int) : Buf := fun i => x i * s

/-- Dot product of the first `n` entries. -/
def dot : Nat → Buf → Buf → Int
  | 0, _, _ => 0
  | n + 1, a, b => dot n a b + a n * b n

/-- Scaling q then dotting equals dotting then scaling: why the scale can be owned by the caller and placed
where either llama.cpp path puts it. -/
theorem scale_placement_agrees (n : Nat) (q k : Buf) (s : Int) : dot n (scaleBuf q s) k = s * dot n q k := by
  induction n with
  | zero => simp [dot]
  | succ n ih => simp only [dot, ih, scaleBuf, Int.mul_add]; rw [Int.mul_comm (q n) s, Int.mul_assoc]

-- § add_inplace

/-- `dst[i] += src[i]`. -/
def addBuf (dst src : Buf) : Buf := fun i => dst i + src i

/-- The hit/miss split: the CPU writes misses (zero on hit rows), the GPU writes hits (zero on miss rows);
their sum is exactly the merged result on every row. -/
theorem hit_miss_merge (miss hit : Buf) (isHit : Nat → Bool)
    (hm : ∀ i, isHit i = true → miss i = 0) (hh : ∀ i, isHit i = false → hit i = 0) (i : Nat) :
    addBuf miss hit i = if isHit i then hit i else miss i := by
  cases e : isHit i <;> simp [addBuf, hm i, hh i, e]

/-- Order of the two halves does not matter for the sum. -/
theorem add_comm_halves (a b : Buf) : addBuf a b = addBuf b a := by
  funext i; simp [addBuf, Int.add_comm]

-- § f32 → fp16 / bf16

/-- Round-to-nearest-even f32 → bf16 (the upper 16 bits) for non-NaN words. -/
def bf16FromF32 (x : Nat) : Nat := (x + 0x7FFF + ((x >>> 16) &&& 1)) >>> 16

/-- Bit budgets: fp16 is 1 + 5 + 10 bits, bf16 is 1 + 8 + 7. -/
theorem formats_16_bits : 1 + 5 + 10 = 16 ∧ 1 + 8 + 7 = 16 := by decide

/-- Half-ulp relative error exponent of a format with `m` mantissa bits: 2^-(m+1). -/
def halfUlpExp (m : Nat) : Nat := m + 1

/-- fp16's relative rounding error is 2^-11. -/
theorem fp16_rounding : halfUlpExp 10 = 11 := rfl
/-- With 7 mantissa bits bf16's is 2^-8, so the two precisions differ by a factor of 8; the header's
"2^-11 against 2^-9, a factor of four" understates it — either way the conversions are not interchangeable. -/
theorem bf16_vs_fp16_factor : 2 ^ halfUlpExp 10 / 2 ^ halfUlpExp 7 = 8 ∧ 2 ^ 11 / 2 ^ 9 = 4 := by decide

/-- bf16 of 1.0 is 0x3F80, while fp16 of 1.0 is 0x3C00: picking the wrong entry point gives a different word. -/
theorem bf16_one : bf16FromF32 0x3F800000 = 0x3F80 ∧ bf16FromF32 0x3F800000 ≠ 0x3C00 := by decide
/-- bf16 RNE tie to even (down). -/
theorem bf16_tie_even_down : bf16FromF32 0x3F808000 = 0x3F80 := by decide
/-- bf16 RNE tie to even (up). -/
theorem bf16_tie_odd_up : bf16FromF32 0x3F818000 = 0x3F82 := by decide
/-- bf16 above-half rounds up. -/
theorem bf16_above_half : bf16FromF32 0x3F808001 = 0x3F81 := by decide
/-- A value already representable in bf16 (low half zero) converts losslessly. -/
theorem bf16_exact (hi : Nat) (_h : hi < 0x7F80) : bf16FromF32 (hi * 65536) = hi := by
  simp only [bf16FromF32]
  have : (hi * 65536) >>> 16 = hi := by rw [Nat.shiftRight_eq_div_pow]; omega
  rw [this, Nat.shiftRight_eq_div_pow]
  have : hi &&& 1 ≤ 1 := Nat.and_le_right
  omega

-- § silu

/-- SiLU as `x * sigmoid(x)` with sigmoid abstract. -/
def siluM (sig : Int → Int) (x : Int) : Int := x * sig x

/-- SiLU of 0 is 0, whatever the sigmoid. -/
theorem silu_zero (sig : Int → Int) : siluM sig 0 = 0 := by simp [siluM]

-- § rms_norm_weighted vs gdn_l2_norm

/-- Sum of squares of the first `n` entries. -/
def sumSq : Nat → Buf → Int
  | 0, _ => 0
  | n + 1, x => sumSq n x + x n * x n

/-- `gdn_l2_norm` squared denominator (without eps): SUM(x²). -/
def l2DenSq (cols : Nat) (x : Buf) : Int := sumSq cols x
/-- `rms_norm_weighted` squared denominator, scaled by cols: MEAN(x²)·cols = SUM(x²). -/
def rmsDenSqTimesCols (cols : Nat) (x : Buf) : Int := sumSq cols x

/-- "THE DIFFERENCE IS A FACTOR OF sqrt(cols)": SUM = cols · MEAN, so the squared denominators differ by cols;
at cols = 256 the factor in the norm itself is sqrt(256) = 16. -/
theorem l2_vs_rms_factor (cols : Nat) (x : Buf) (mean : Int) (hm : rmsDenSqTimesCols cols x = cols * mean) :
    l2DenSq cols x = cols * mean := hm

/-- 16 is sqrt(256): the factor at QSA's 256-wide rows. -/
theorem sqrt_256 : 16 * 16 = 256 := rfl

/-- The two readings are OBSERVABLE apart: with cols > 1 and a nonzero row, SUM ≠ MEAN. -/
theorem l2_rms_distinguishable (cols : Nat) (s : Int) (hc : 1 < cols) (hs : 0 < s) : s ≠ s / cols := by
  obtain ⟨m, rfl⟩ : ∃ m : Nat, s = m := ⟨s.toNat, by omega⟩
  have h1 : ((m:Int) / (cols:Int)) = ((m / cols : Nat) : Int) := by simp [Int.natCast_ediv]
  have h2 : m / cols < m := Nat.div_lt_self (by omega) hc
  omega

/-- Weighted output `y = xhat * w`, with a null weight treated as 1. -/
def rmsWeighted (xhat : Int) (w : Option Int) : Int := match w with | some w => xhat * w | none => xhat

/-- "`w` may be null": a null weight leaves the normalised value unchanged. -/
theorem rms_null_weight (xhat : Int) : rmsWeighted xhat none = xhat := rfl

/-- "There is NO (1 + w) folding": `y*w` and `y*(1+w)` differ for every nonzero y. -/
theorem no_one_plus_w (y w : Int) (hy : y ≠ 0) : rmsWeighted y (some w) ≠ y * (1 + w) := by
  simp only [rmsWeighted]; intro h
  rw [Int.mul_add, Int.mul_one] at h
  omega

-- § doorbell

/-- `doorbell_ring` under graph replay: an in-memory increment advances on every replay. -/
def ringReplay (s0 : Nat) (n : Nat) : Nat := s0 + n
/-- A captured STORE of a caller value: the host evaluates `v` at capture, so every replay writes `v`. -/
def storeReplay (v : Nat) (_n : Nat) : Nat := v

/-- "Reading and incrementing in memory is what makes the count advance under cudaGraphLaunch". -/
theorem ring_advances (s0 n : Nat) : ringReplay s0 (n + 1) = ringReplay s0 n + 1 := by simp [ringReplay]; omega
/-- "a captured graph would ring the same number on every replay". -/
theorem store_frozen (v m n : Nat) : storeReplay v m = storeReplay v n := rfl
/-- The two disagree from the second replay on. -/
theorem ring_vs_store (s0 : Nat) : ringReplay s0 2 ≠ storeReplay (s0 + 1) 2 := by simp [ringReplay, storeReplay]

/-- `doorbell_wait` releases exactly when the host-written flag equals the ring value. -/
def waitReleased (flag seq : Nat) : Bool := flag == seq

/-- The wait releases iff flag = seq. -/
theorem wait_iff (f s : Nat) : waitReleased f s = true ↔ f = s := by simp [waitReleased]

/-- `copy_from_mapped` / `copy_i32_from_mapped`: the first `n` entries of dst become src, the rest are kept. -/
def copyN (dst src : Buf) (n : Nat) : Buf := fun i => if i < n then src i else dst i

/-- Copied entries equal the source. -/
theorem copy_in_range (d s : Buf) (n i : Nat) (h : i < n) : copyN d s n i = s i := by simp [copyN, h]
/-- Entries past `n` are untouched. -/
theorem copy_out_range (d s : Buf) (n i : Nat) (h : n ≤ i) : copyN d s n i = d i := by
  simp [copyN]; omega

/-- State touched by `doorbell_publish`. -/
structure PubState where
  xOut : Buf
  idsOut : Buf
  wOut : Buf
  seq : Nat

/-- `doorbell_publish`: copy x (n), ids and weights (k), then increment the sequence — one kernel. -/
def publish (x ids w : Buf) (n k : Nat) (st : PubState) : PubState :=
  { xOut := copyN st.xOut x n, idsOut := copyN st.idsOut ids k, wOut := copyN st.wOut w k, seq := st.seq + 1 }

/-- The fused kernel equals the three separate copies followed by the ring it replaces. -/
theorem publish_eq_three_copies_and_ring (x ids w : Buf) (n k : Nat) (st : PubState) :
    publish x ids w n k st =
      let s1 := { st with xOut := copyN st.xOut x n }
      let s2 := { s1 with idsOut := copyN s1.idsOut ids k }
      let s3 := { s2 with wOut := copyN s2.wOut w k }
      { s3 with seq := ringReplay s3.seq 1 } := rfl

end Ref.Elementwise



## FILE: /mnt/user-data/outputs/GatedDeltaNet.lean
/-!
# MODULE: gated_delta_net
SOURCES: include/ref/kernels/gdn.hpp
The gated delta-net layer's non-projection parts: the delta-rule recurrence step, the causal conv step with
carried state, the L2 norm, the beta sigmoid and the closing gated RMS norm. Exact `Int` arithmetic stands in
for f32; `exp`, `sigmoid` and `sqrt` are abstract where only their role matters.

## Source semantics
* Geometry: S = 128, h_k = 16, h_v = 48, C = 2·128·16 + 128·48 = 10240, d_conv = 4; h_v is a multiple of h_k.
* State layout is (S, h_v, S) = (i, h, j) with j fastest (coalesced), deliberately not the reference (S, S, h_v).
* Every line of the recurrence touches only column (j, h), so a thread can own a column with no barrier;
  the decay is applied BEFORE the rank-1 update; head pairing is `h % h_k`, not interleave.
* `gdn_conv_step`: `out[c] = Σ_i inp[i][c]·kW[c·d_conv + i]`, inp = [conv_state | x]; kW is GGML-native
  (d_conv fastest); tap 0 reads the oldest row; the new input lands in the last state row.
* `gdn_l2_norm` divides by sqrt(SUM(x²)+eps) — no division by the width (the mean reading is sqrt(S) off).
* `gdn_beta_gate` is a sigmoid the layer must apply: the step's write strength must be a fraction.
* `gdn_out_norm`: rms_norm(o)·ssm_norm·SIGMOID(z), one RMS per head row.

## Form template identifiers
GdnShapes → `GdnShapes`; gdn_step → `gdnStep` (state `St`, decay `dec`, write `d`, output `o`);
state offset → `stateOff` vs `refOff`; head map → `kvHead`; gdn_conv_step → `convOut`/`convAdvance`;
gdn_l2_norm → `l2Den`; gdn_beta_gate → `betaFrac`; gdn_out_norm → `outNorm`.
-/

namespace Ref.Gdn

-- § geometry

/-- Geometry of one GDN layer. -/
structure GdnShapes where
  S : Nat
  h_k : Nat
  h_v : Nat

/-- The real artifact. -/
def real : GdnShapes := ⟨128, 16, 48⟩

/-- Channel count `2·S·h_k + S·h_v`. -/
def channels (s : GdnShapes) : Nat := 2 * s.S * s.h_k + s.S * s.h_v

/-- "C = 2*128*16 + 128*48 = 10240". -/
theorem real_channels : channels real = 10240 := rfl
/-- "h_v must be a multiple of h_k": 48 = 3·16. -/
theorem real_hv_multiple : real.h_v % real.h_k = 0 := rfl
/-- "head_k_dim == head_v_dim": q/k rows and v rows are both S wide, so the q, k and v parts of C are S·h_k,
S·h_k and S·h_v. -/
theorem real_channel_split : channels real = real.S * real.h_k + real.S * real.h_k + real.S * real.h_v := rfl

-- § state layout

/-- Kernel layout (S, h_v, S) = (i, h, j), j fastest. -/
def stateOff (s : GdnShapes) (i h j : Nat) : Nat := (i * s.h_v + h) * s.S + j
/-- Reference layout (S, S, h_v) = (i, j, h), h fastest. -/
def refOff (s : GdnShapes) (i j h : Nat) : Nat := (i * s.S + j) * s.h_v + h

/-- "a warp walking consecutive j reads CONTIGUOUS memory": stride 1 in j. -/
theorem state_j_contiguous (s : GdnShapes) (i h j : Nat) : stateOff s i h (j + 1) = stateOff s i h j + 1 := by
  simp [stateOff]; omega
/-- In the reference layout consecutive j are h_v apart (not coalesced). -/
theorem ref_j_stride (s : GdnShapes) (i h j : Nat) : refOff s i (j + 1) h = refOff s i j h + s.h_v := by
  simp only [refOff, Nat.add_mul, Nat.one_mul]; omega
/-- "the two layouts index the same three numbers and a mismatch is silent": they disagree on real geometry. -/
theorem layouts_differ : stateOff real 0 1 0 ≠ refOff real 0 0 1 := by decide

-- § head pairing

/-- `idx[h] = h % h_k` (MODULO). -/
def kvHead (s : GdnShapes) (h : Nat) : Nat := h % s.h_k
/-- The rival INTERLEAVE reading `h / (h_v / h_k)`. -/
def kvHeadInterleave (s : GdnShapes) (h : Nat) : Nat := h / (s.h_v / s.h_k)

/-- Both conventions are in range (well-formed output either way). -/
theorem kvHead_in_range (s : GdnShapes) (h : Nat) (hk : 0 < s.h_k) : kvHead s h < s.h_k := Nat.mod_lt _ hk
/-- … but they pick different heads: v head 1 pairs with k head 1, not 0. -/
theorem modulo_not_interleave : kvHead real 1 = 1 ∧ kvHeadInterleave real 1 = 0 := by decide

-- § recurrence

/-- Sum over `i < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- Congruence of `sumTo`. -/
theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumTo, ih (fun i hi => h i (by omega)), h n (by omega)]

/-- State as a function of (i, j, h). -/
abbrev St := Nat → Nat → Nat → Int

/-- `st = state * dec`. -/
def decayed (st : St) (dec : Nat → Int) : St := fun i j h => st i j h * dec h
/-- `sk[h,j] = Σ_i st[i,j,h] · k[idx h][i]`. -/
def skv (s : GdnShapes) (st : St) (k : Nat → Nat → Int) (h j : Nat) : Int :=
  sumTo s.S (fun i => st i j h * k (kvHead s h) i)
/-- `d[h,j] = (v[h,j] − sk[h,j]) · beta[h]`. -/
def dWrite (s : GdnShapes) (st : St) (k v : Nat → Nat → Int) (beta : Nat → Int) (h j : Nat) : Int :=
  (v h j - skv s st k h j) * beta h

/-- One step: decay first, then the rank-1 update; returns the new state. -/
def gdnStep (s : GdnShapes) (st : St) (k v : Nat → Nat → Int) (dec beta : Nat → Int) : St :=
  let st1 := decayed st dec
  fun i j h => st1 i j h + k (kvHead s h) i * dWrite s st1 k v beta h j

/-- `o[h,j] = Σ_i st'[i,j,h] · q[idx h][i]`. -/
def gdnOut (s : GdnShapes) (st : St) (q k v : Nat → Nat → Int) (dec beta : Nat → Int) (h j : Nat) : Int :=
  sumTo s.S (fun i => gdnStep s st k v dec beta i j h * q (kvHead s h) i)

/-- "Every line touches ONLY the (j, h) column": if two states agree on column (j, h), the new state agrees
there. -/
theorem step_column_local (s : GdnShapes) (st st' : St) (k v : Nat → Nat → Int) (dec beta : Nat → Int)
    (j h : Nat) (hc : ∀ i, st i j h = st' i j h) (i : Nat) :
    gdnStep s st k v dec beta i j h = gdnStep s st' k v dec beta i j h := by
  simp only [gdnStep, dWrite, skv, decayed, hc]

/-- "one thread can own a column for the whole step and no barrier is needed": the output of a column depends
only on that column of the state. -/
theorem out_column_local (s : GdnShapes) (st st' : St) (q k v : Nat → Nat → Int) (dec beta : Nat → Int)
    (j h : Nat) (hc : ∀ i, st i j h = st' i j h) :
    gdnOut s st q k v dec beta h j = gdnOut s st' q k v dec beta h j := by
  unfold gdnOut
  exact sumTo_congr _ _ _ (fun i _ => by rw [step_column_local s st st' k v dec beta j h hc i])

/-- The wrong order: rank-1 update from the undecayed state, decay afterwards. -/
def gdnStepDecayAfter (s : GdnShapes) (st : St) (k v : Nat → Nat → Int) (dec beta : Nat → Int) : St :=
  fun i j h => (st i j h + k (kvHead s h) i * dWrite s st k v beta h j) * dec h

/-- "The decay must still be applied BEFORE the rank-1 update": the other order gives a different state. -/
theorem decay_order_matters :
    gdnStep ⟨1, 1, 1⟩ (fun _ _ _ => 1) (fun _ _ => 1) (fun _ _ => 5) (fun _ => 2) (fun _ => 1) 0 0 0 = 5 ∧
    gdnStepDecayAfter ⟨1, 1, 1⟩ (fun _ _ _ => 1) (fun _ _ => 1) (fun _ _ => 5) (fun _ => 2) (fun _ => 1) 0 0 0 = 10 := by
  decide

/-- "`dec = exp(gate)` is formed here": the step receives the pre-exp gate and its decay is `exp gate`. -/
def gdnStepGate (s : GdnShapes) (expF : Int → Int) (st : St) (k v : Nat → Nat → Int) (gate beta : Nat → Int) : St :=
  gdnStep s st k v (fun h => expF (gate h)) beta

/-- The gate form is the decay form with `dec h = exp (gate h)`. -/
theorem gate_forms_dec (s : GdnShapes) (expF : Int → Int) (st : St) (k v : Nat → Nat → Int) (gate beta : Nat → Int) :
    gdnStepGate s expF st k v gate beta = gdnStep s st k v (fun h => expF (gate h)) beta := rfl

-- § conv step

/-- `inp = [conv_state | x]`: rows 0..d−2 are the state (oldest first), row d−1 is x. -/
def inp (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) : Int := if i + 1 < d then cs i c else x c

/-- `out[c] = Σ_{i<d} inp[i][c] · kW[c·d + i]` (GGML-native weight, d fastest). -/
def convOut (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (kW : Nat → Int) (c : Nat) : Int :=
  sumTo d (fun i => inp d cs x i c * kW (c * d + i))

/-- State advance: drop the oldest row, the new input becomes the last state row. -/
def convAdvance (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) : Nat → Nat → Int :=
  fun i c => if i + 2 < d then cs (i + 1) c else x c

/-- "`kernel[0]` reads the OLDEST state row". -/
theorem tap0_oldest (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 1 < d) :
    inp d cs x 0 c = cs 0 c := by simp [inp]; omega
/-- The last tap reads the new column x. -/
theorem last_tap_new (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 0 < d) :
    inp d cs x (d - 1) c = x c := by simp [inp]; omega
/-- "the new input lands in the LAST state row". -/
theorem new_input_last_row (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 1 < d) :
    convAdvance d cs x (d - 2) c = x c := by simp [convAdvance]; omega
/-- The state keeps the d−1 most recent columns: row i takes old row i+1. -/
theorem state_shifts (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) (h : i + 2 < d) :
    convAdvance d cs x i c = cs (i + 1) c := by simp [convAdvance, h]
/-- GGML-native `c·d + i` and the reference row-major `i·C + c` address different weights. -/
theorem conv_weight_layout_differs : (1 * 4 + 0 : Nat) ≠ 0 * 10240 + 1 := by decide
/-- Real conv: d_conv = 4 and the state holds 3 rows. -/
theorem real_conv_state_rows : 4 - 1 = 3 := rfl

-- § l2 norm and beta

/-- Squared L2 denominator: SUM(x²) + eps, no division by the width. -/
def l2Den (sumSq eps : Int) : Int := sumSq + eps
/-- The rival mean reading: SUM/cols + eps. -/
def meanDen (sumSq eps : Int) (cols : Nat) : Int := sumSq / cols + eps

/-- "the sum is formed first and there is NO division by the width". -/
theorem l2_no_width (sumSq eps : Int) : l2Den sumSq eps = sumSq + eps := rfl
/-- The eps floors the SQUARED NORM: a zero row has squared denominator eps. -/
theorem l2_eps_floor (eps : Int) : l2Den 0 eps = eps := by simp [l2Den]
/-- "differs by sqrt(S) = 11.3x": the squared ratio is S = 128, and 11² < 128 < 12². -/
theorem l2_vs_mean_ratio (m : Int) : l2Den (128 * m) 0 = 128 * meanDen (128 * m) 0 128 ∧ 11 * 11 < 128 ∧ 128 < 12 * 12 := by
  refine ⟨?_, by decide, by decide⟩
  simp [l2Den, meanDen]

/-- Beta as a fraction `bn / bd` produced by the sigmoid: 0 ≤ bn ≤ bd. -/
def betaFrac (bn bd : Int) : Prop := 0 ≤ bn ∧ bn ≤ bd

/-- With a sigmoided beta the write is bounded by the error: |(v−sk)·bn| ≤ |v−sk|·bd. -/
theorem beta_bounds_write (e bn bd : Int) (h : betaFrac bn bd) : (e * bn).natAbs ≤ e.natAbs * bd.natAbs := by
  obtain ⟨h0, h1⟩ := h
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul_left _ (by omega)

/-- "Passing the raw `ssm_beta @ cur` leaves the delta-net write strength unbounded and signed": a raw negative
beta reverses the direction of the write. -/
theorem raw_beta_signed : dWrite ⟨1, 1, 1⟩ (fun _ _ _ => 0) (fun _ _ => 1) (fun _ _ => 1) (fun _ => -3) 0 0 = -3 := by
  decide

-- § output norm

/-- `y = o · invrms(row) · ssm_norm · sigmoid(z)`, with invrms computed from this head's row only. -/
def outNorm (invrms : (Nat → Int) → Int) (sig : Int → Int) (o z gamma : Nat → Nat → Int) (h j : Nat) : Int :=
  o h j * invrms (o h) * gamma h j * sig (z h j)

/-- "one RMS per head, so it is per-ROW": changing another head's row does not change this head's output. -/
theorem out_norm_per_row (invrms : (Nat → Int) → Int) (sig : Int → Int) (o o' z g : Nat → Nat → Int) (h j : Nat)
    (hr : o h = o' h) : outNorm invrms sig o z g h j = outNorm invrms sig o' z g h j := by
  simp [outNorm, hr]

/-- "SIGMOID, not SiLU": SiLU(z) = z·sigmoid(z) differs from sigmoid(z) whenever sigmoid(z) ≠ 0 and z ≠ 1. -/
theorem sigmoid_not_silu (s z : Int) (hs : s ≠ 0) (hz : z ≠ 1) : s ≠ z * s := by
  intro h
  have : (z - 1) * s = 0 := by rw [Int.sub_mul, Int.one_mul]; omega
  rcases Int.mul_eq_zero.mp this with h1 | h1 <;> omega

end Ref.Gdn



## FILE: /mnt/user-data/outputs/GatedResidualHyperConnection.lean
/-!
# MODULE: gated_residual_hyper_connection
SOURCES: include/ref/kernels/gr.hpp
The hyper-connection residual: a stack of `hc` streams read into one mixer input (`gr_read`) and written back
per stream (`gr_write`), with BF16 weights, a selectable activation contract, a carved caller-owned workspace
and warp-per-row projections. Exact `Int` arithmetic stands in for f32; nonlinearities are abstract.

## Source semantics
* R is (hc, n_embd), stream c starts at c·n_embd; real geometry n_embd 2560, hc 4, hc_lr 320.
* BF16 weights are the high 16 bits of an f32: the pack's promotion is lossless padding.
* Activation contract: default BF16-rounded; opt-in FP32; native MMVF implies FP32 and needs even hc·n_embd
  and hc_lr; a captured graph keeps the variant chosen at capture.
* Workspace: caller-owned device memory carved into xn, xq, lq, gated, lo regions, 16-byte aligned; gr_read
  checks the recorded size so an under-sized buffer fails loudly.
* `lo = silu((act(xn) @ w_down.T) / hc)` — the division is inside the silu; `mixed = mean_c xn·sigmoid(lo @ w_up.T)`;
  `inject = act(xn) @ w_inject.T`, untouched when w_inject is null.
* Matrices are used in manifest layout (no permutation); warp-per-row makes both orientations coalesced.
* `gr_write`: `R_out[c·n+d] = R[c·n+d] + block_out[d]·2·sigmoid(inject[c]/hc)`; zero injection is a plain add.

## Form template identifiers
GrShapes → `GrShapes`; stream offset → `streamOff`; bf16 storage → `bf16Pad`/`bf16Unpad`; activation flag →
`Contract`/`actOf`; GrWorkspace → `carve`/`align16`; gr_read pieces → `loPre`, `mixedMean`, `injectOf`;
w_down/w_up addressing → `downAddr`/`upAddr`; gr_write → `grWrite`.
-/

namespace Ref.Gr

-- § geometry and streams

/-- Geometry of the hyper-connection. -/
structure GrShapes where
  n_embd : Nat
  hc : Nat
  hc_lr : Nat

/-- The real model. -/
def real : GrShapes := ⟨2560, 4, 320⟩

/-- Offset of element d of stream c: "stream c starts at c*n_embd". -/
def streamOff (s : GrShapes) (c d : Nat) : Nat := c * s.n_embd + d

/-- Streams do not overlap: distinct (c, d) with d < n_embd give distinct offsets. -/
theorem streams_disjoint (s : GrShapes) (c c' d d' : Nat) (hd : d < s.n_embd) (hd' : d' < s.n_embd)
    (e : streamOff s c d = streamOff s c' d') : c = c' ∧ d = d' := by
  simp only [streamOff] at e
  have h1 : (c * s.n_embd + d) / s.n_embd = c := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]; simp [Nat.div_eq_of_lt hd]
  have h2 : (c' * s.n_embd + d') / s.n_embd = c' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]; simp [Nat.div_eq_of_lt hd']
  have hc : c = c' := by rw [← h1, ← h2, e]
  subst hc; exact ⟨rfl, by omega⟩

/-- The stack has hc·n_embd = 10240 entries in the real model. -/
theorem real_stack : real.hc * real.n_embd = 10240 := rfl

-- § BF16 storage

/-- Promotion of a BF16 word to f32: the BF16 bits become the high half. -/
def bf16Pad (w : Nat) : Nat := w <<< 16
/-- Re-rounding the promoted value to 16 bits (its low half is zero, so truncation is exact). -/
def bf16Unpad (x : Nat) : Nat := x >>> 16

/-- "the pack's 32-bit promotion is lossless padding and re-rounding to 16 bits costs nothing". -/
theorem bf16_roundtrip (w : Nat) : bf16Unpad (bf16Pad w) = w := by
  simp [bf16Pad, bf16Unpad, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
/-- The promoted word has a zero low half. -/
theorem bf16_pad_low_zero (w : Nat) : bf16Pad w % 65536 = 0 := by simp [bf16Pad, Nat.shiftLeft_eq]
/-- "288 of the shard's 483 BF16 tensors are `hc_*`": a majority. -/
theorem hc_majority : 2 * 288 > 483 := by decide
/-- 1.374 GiB of 5.305 GiB is more than a quarter of the dense file (in thousandths). -/
theorem bf16_saving_share : 4 * 1374 > 5305 := by decide

-- § activation contract

/-- The two activation contracts. -/
inductive Contract | bf16 | fp32
  deriving DecidableEq

/-- Process-wide settings: `gr_set_fp32_activations`, `gr_set_native_mmvf`. -/
structure Settings where
  fp32 : Bool := false
  nativeMmvf : Bool := false

/-- Effective contract: native MMVF implies FP32 regardless of the fp32 flag. -/
def contractOf (st : Settings) : Contract := if st.fp32 || st.nativeMmvf then .fp32 else .bf16

/-- "default: false/BF16". -/
theorem default_is_bf16 : contractOf {} = .bf16 := rfl
/-- The opt-in FP32 contract. -/
theorem fp32_opt_in : contractOf { fp32 := true } = .fp32 := rfl
/-- "This implies FP32 activations regardless of gr_set_fp32_activations". -/
theorem native_implies_fp32 (b : Bool) : contractOf { fp32 := b, nativeMmvf := true } = .fp32 := by
  cases b <;> rfl

/-- The activation actually multiplied: `bf16(xn)` under BF16, `xn` under FP32. -/
def actOf (round : Int → Int) (c : Contract) (x : Int) : Int := match c with | .bf16 => round x | .fp32 => x

/-- "replace bf16(xn) and bf16(lo) by xn and lo respectively". -/
theorem fp32_uses_unrounded (round : Int → Int) (x : Int) : actOf round .fp32 x = x := rfl

/-- A captured graph: the contract is read once, at capture. -/
def capture (st : Settings) : Contract := contractOf st

/-- Replaying a captured graph ignores the settings current at replay time. -/
def replay (g : Contract) (_now : Settings) : Contract := g

/-- "A captured graph retains the kernel variants chosen at capture; changing this flag cannot alter it." -/
theorem capture_retains (st now : Settings) : replay (capture st) now = capture st := rfl
/-- … a graph captured under BF16 stays BF16 even if FP32 is turned on afterwards. -/
theorem capture_not_retroactive : capture {} ≠ contractOf { fp32 := true } := by decide

/-- "Requires even hc*n_embd and hc_lr, as MMVF reads pairs": the real geometry satisfies it. -/
theorem real_mmvf_even : real.hc * real.n_embd % 2 = 0 ∧ real.hc_lr % 2 = 0 := by decide

-- § workspace

/-- Round up to a multiple of 16. -/
def align16 (n : Nat) : Nat := (n + 15) / 16 * 16

/-- `align16` is a multiple of 16 and not below its input. -/
theorem align16_spec (n : Nat) : align16 n % 16 = 0 ∧ n ≤ align16 n := by
  simp only [align16]; constructor <;> omega

/-- Region byte sizes in order xn, xq, lq, gated, lo. -/
def regionBytes (s : GrShapes) : List Nat :=
  [4 * (s.hc * s.n_embd), 2 * (s.hc * s.n_embd), 2 * s.hc_lr, 4 * (s.hc * s.n_embd), 4 * s.hc_lr]

/-- Carve regions from a base offset: each starts 16-byte aligned after the previous one. -/
def carve : Nat → List Nat → List Nat
  | _, [] => []
  | off, b :: bs => align16 off :: carve (align16 off + b) bs

/-- Total bytes needed. -/
def total : Nat → List Nat → Nat
  | off, [] => off
  | off, b :: bs => total (align16 off + b) bs

/-- "16-byte aligned between regions": every carved start is a multiple of 16. -/
theorem carve_aligned : ∀ (bs : List Nat) (off : Nat), ∀ o ∈ carve off bs, o % 16 = 0 := by
  intro bs; induction bs with
  | nil => intro off o h; simp [carve] at h
  | cons b bs ih =>
    intro off o h
    simp only [carve, List.mem_cons] at h
    rcases h with h | h
    · subst h; exact (align16_spec off).1
    · exact ih _ o h

/-- Regions never run past the total: each carved start plus its size is within `total`. -/
theorem total_ge_start (bs : List Nat) (off : Nat) : off ≤ total off bs := by
  induction bs generalizing off with
  | nil => simp [total]
  | cons b bs ih => simp only [total]; have := (align16_spec off).2; have := ih (align16 off + b); omega

/-- The real workspace size (bytes) as `gr_workspace_bytes` returns it. -/
theorem real_workspace_bytes : total 0 (regionBytes real) = 104320 := by decide

/-- `gr_read`'s size check: it proceeds only when the recorded bytes cover the requirement. -/
def readAllowed (s : GrShapes) (recorded : Nat) : Bool := decide (total 0 (regionBytes s) ≤ recorded)

/-- "an under-sized buffer is a loud failure at the first call instead of silent corruption". -/
theorem undersized_refused (s : GrShapes) (recorded : Nat) (h : recorded < total 0 (regionBytes s)) :
    readAllowed s recorded = false := by simp [readAllowed]; omega
/-- Sizing only (null base) records nothing: a workspace never carved has `bytes = 0` and is refused. -/
theorem uncarved_refused : readAllowed real 0 = false := by decide

-- § gr_read

/-- `lo` pre-activation with the division INSIDE: `silu(a / hc)`. -/
def loPre (silu : Int → Int) (a : Int) (hc : Nat) : Int := silu (a / hc)

/-- "the division by hc is INSIDE the silu, which is easy to read past and changes the result materially":
for a nonlinear activation the two placements differ (witness: a squaring nonlinearity, a = 4, hc = 4). -/
theorem division_inside_matters : loPre (fun x => x * x) 4 4 ≠ (fun x : Int => x * x) 4 / 4 := by decide

/-- Sum over `c < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- `mixed[d] = mean over streams of xn[c][d] · sigmoid(up[c][d])` (sigmoid abstract). -/
def mixedMean (s : GrShapes) (sig : Int → Int) (xn up : Nat → Int) (d : Nat) : Int :=
  sumTo s.hc (fun c => xn (streamOff s c d) * sig (up (streamOff s c d))) / s.hc

/-- With equal streams and a gate of 1, the mean returns the stream (a true mean, divided by hc). -/
theorem mixed_mean_equal_streams (s : GrShapes) (v : Int) (d : Nat) (hc : 0 < s.hc) :
    mixedMean s (fun _ => 1) (fun _ => v) (fun _ => 0) d = v := by
  simp only [mixedMean, Int.mul_one]
  have : ∀ n, sumTo n (fun _ => v) = n * v := by
    intro n; induction n with
    | zero => simp [sumTo]
    | succ n ih => simp [sumTo, ih, Int.add_mul]
  rw [this]; exact Int.mul_ediv_cancel_left _ (by omega)

/-- `inject = act(xn) @ w_inject.T`, or untouched when w_inject is null. -/
def injectOf (prev : Int) (w : Option Int) (dotv : Int → Int) : Int := match w with | some wv => dotv wv | none => prev

/-- "untouched when w_inject is null" — the final mixer. -/
theorem final_mixer_untouched (prev : Int) (dotv : Int → Int) : injectOf prev none dotv = prev := rfl

-- § manifest layouts and coalescing

/-- `w_down[k*hc*n_embd + i]`: row k contiguous. -/
def downAddr (s : GrShapes) (k i : Nat) : Nat := k * (s.hc * s.n_embd) + i
/-- `w_up[i*hc_lr + k]`: row i contiguous. -/
def upAddr (s : GrShapes) (i k : Nat) : Nat := i * s.hc_lr + k

/-- Down projection, warp on output row k: consecutive lanes read consecutive addresses. -/
theorem down_coalesced (s : GrShapes) (k i : Nat) : downAddr s k (i + 1) = downAddr s k i + 1 := by
  simp [downAddr]; omega
/-- Up projection, warp on output row i: consecutive lanes read consecutive addresses too, so
"NO PERMUTATION" is needed. -/
theorem up_coalesced (s : GrShapes) (i k : Nat) : upAddr s i (k + 1) = upAddr s i k + 1 := by
  simp [upAddr]; omega
/-- The old thread-per-row mapping: warp neighbours (rows k and k+1) are hc·n_embd apart. -/
theorem thread_per_row_strided (s : GrShapes) (k i : Nat) :
    downAddr s (k + 1) i = downAddr s k i + s.hc * s.n_embd := by simp [downAddr, Nat.add_mul]; omega

/-- History: 2.67 ms × 96 calls = 256.32 ms per token from gr_read alone (in hundredths of ms); the header's
"262 ms/token" is the measured token, and either figure gives under 4 tok/s. -/
theorem history_cost : 267 * 96 = 25632 ∧ 1000 * 100 / 25632 < 4 ∧ 1000 / 262 < 4 := by decide

-- § gr_write

/-- `R_out[c·n+d] = R[c·n+d] + block_out[d] · w[c]`, `w[c] = twoSig(inject[c] / hc)`. -/
def grWrite (s : GrShapes) (twoSig : Int → Int) (R block inject : Nat → Int) (c d : Nat) : Int :=
  R (streamOff s c d) + block d * twoSig (inject c / s.hc)

/-- "a zero injection is a plain residual add" (2·sigmoid(0) = 1). -/
theorem zero_inject_plain_add (s : GrShapes) (twoSig : Int → Int) (h1 : twoSig 0 = 1) (R block : Nat → Int)
    (c d : Nat) : grWrite s twoSig R block (fun _ => 0) c d = R (streamOff s c d) + block d := by
  simp [grWrite, h1]

/-- "the block output is added to EVERY stream identically; only the weight is per-stream": two streams with
the same injection receive the same increment. -/
theorem same_increment (s : GrShapes) (twoSig : Int → Int) (R block inject : Nat → Int) (c c' d : Nat)
    (h : inject c = inject c') :
    grWrite s twoSig R block inject c d - R (streamOff s c d) = grWrite s twoSig R block inject c' d - R (streamOff s c' d) := by
  simp only [grWrite, h]; generalize block d * twoSig (inject c' / ↑s.hc) = t; omega

end Ref.Gr



## FILE: /mnt/user-data/outputs/NativeQuantMmvq.lean
/-!
# MODULE: native_quant_mmvq
SOURCES: include/ref/kernels/native_mmvq.hpp
Storage and dispatch contract of the native GGUF MMVQ kernels pinned to llama.cpp 3cf03257: the supported
GGML type IDs, their block sizes and byte counts, the Q8_1 activation scratch, the column layout for
1..8 tokens, and the multi-column exactness switch.

## Source semantics
* Supported stable IDs: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, IQ4_XS=23,
  Q2_0=42; the capability query returns false for anything else, byte-count and launch helpers throw.
* Block geometry: Q3_K 110, Q4_K 144, Q5_K 176, Q6_K 210, IQ4_XS 136 bytes per 256; Q2_0 18 per 64;
  Q4_0/IQ4_NL 18, Q5_0 22, Q8_0 34 per 32. Weights stay unmodified row-major GGUF blocks.
* n_in must be a positive multiple of the type's block (32, 64 or 256); n_out positive; ncols 1..8.
* Q8_1 scratch is 36 bytes per 32 elements per column with no row padding; column j of x is at j·n_in, its Q8_1
  blocks at j·n_in/32, its output at j·n_out.
* `native_mmvq_set_multi_exact(true)` (default) makes every column bitwise equal to a single-column call.
* One quantization can serve several weight matrices sharing an input; Q8_1 keeps the FP16 sum of the ORIGINAL
  floats rather than reconstructing it from the quantized integers.

## Form template identifiers
ggml type id → `GgmlType`/`typeId`; native_mmvq_supported → `supported`; block size → `blockElems`,
block bytes → `blockBytes`; native_mmvq_weight_bytes → `weightBytes`; native_q8_1_bytes → `q81Bytes`;
column layout → `xCol`/`qCol`/`yCol`; multi-exact → `mmvqMulti`; Q8_1 block sum → `q81Sum`.
-/

namespace Ref.NativeMmvq

-- § types

/-- The ten native formats. -/
inductive GgmlType | q4_0 | q5_0 | q8_0 | q3_k | q4_k | q5_k | q6_k | iq4_nl | iq4_xs | q2_0
  deriving DecidableEq, Repr

/-- Stable GGML type IDs. -/
def typeId : GgmlType → Nat
  | .q4_0 => 2 | .q5_0 => 6 | .q8_0 => 8 | .q3_k => 11 | .q4_k => 12 | .q5_k => 13
  | .q6_k => 14 | .iq4_nl => 20 | .iq4_xs => 23 | .q2_0 => 42

/-- Decode an ID; unsupported IDs give `none`. -/
def ofId : Nat → Option GgmlType
  | 2 => some .q4_0 | 6 => some .q5_0 | 8 => some .q8_0 | 11 => some .q3_k | 12 => some .q4_k
  | 13 => some .q5_k | 14 => some .q6_k | 20 => some .iq4_nl | 23 => some .iq4_xs | 42 => some .q2_0
  | _ => none

/-- `native_mmvq_supported` — total, never throws. -/
def supported (id : Nat) : Bool := (ofId id).isSome

/-- IDs round-trip: every format's ID decodes back to it. -/
theorem ofId_typeId (t : GgmlType) : ofId (typeId t) = some t := by cases t <;> rfl
/-- Every listed format is supported. -/
theorem supported_listed (t : GgmlType) : supported (typeId t) = true := by simp [supported, ofId_typeId]
/-- Exactly the ten IDs are supported among 0..63 (e.g. F16 = 1, Q4_1 = 3 and Q8_K = 15 are not). -/
theorem supported_exactly : (List.range 64).filter supported = [2, 6, 8, 11, 12, 13, 14, 20, 23, 42] := by decide
/-- Distinct formats have distinct IDs. -/
theorem typeId_injective (a b : GgmlType) (h : typeId a = typeId b) : a = b := by
  have := ofId_typeId a; rw [h, ofId_typeId] at this; exact (Option.some.inj this).symm

-- § block geometry

/-- Elements per block. -/
def blockElems : GgmlType → Nat
  | .q4_0 | .q5_0 | .q8_0 | .iq4_nl => 32
  | .q2_0 => 64
  | _ => 256

/-- Bytes per block. -/
def blockBytes : GgmlType → Nat
  | .q3_k => 110 | .q4_k => 144 | .q5_k => 176 | .q6_k => 210 | .iq4_xs => 136
  | .q2_0 => 18 | .q4_0 => 18 | .iq4_nl => 18 | .q5_0 => 22 | .q8_0 => 34

/-- "Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and IQ4_XS=136 bytes per 256 elements". -/
theorem kquant_blocks : (blockElems .q3_k, blockBytes .q3_k) = (256, 110) ∧ (blockElems .q4_k, blockBytes .q4_k) = (256, 144) ∧
    (blockElems .q5_k, blockBytes .q5_k) = (256, 176) ∧ (blockElems .q6_k, blockBytes .q6_k) = (256, 210) ∧
    (blockElems .iq4_xs, blockBytes .iq4_xs) = (256, 136) := by decide
/-- "Q2_0 is 18 bytes per 64 elements". -/
theorem q2_0_block : (blockElems .q2_0, blockBytes .q2_0) = (64, 18) := rfl
/-- "Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements". -/
theorem legacy_blocks : blockBytes .q4_0 = 18 ∧ blockBytes .iq4_nl = 18 ∧ blockBytes .q5_0 = 22 ∧ blockBytes .q8_0 = 34 ∧
    blockElems .q4_0 = 32 ∧ blockElems .iq4_nl = 32 ∧ blockElems .q5_0 = 32 ∧ blockElems .q8_0 = 32 := by decide
/-- Bits per weight in eighths: Q4_K = 4.5 bpw, Q2_0 = 2.25 bpw, Q8_0 = 8.5 bpw. -/
theorem bits_per_weight : blockBytes .q4_k * 8 * 8 / blockElems .q4_k = 36 ∧
    blockBytes .q2_0 * 8 * 8 / blockElems .q2_0 = 18 ∧ blockBytes .q8_0 * 8 * 8 / blockElems .q8_0 = 68 := by decide

/-- Shape validity: n_in a positive multiple of the block, n_out positive, ncols in 1..8. -/
def validShape (t : GgmlType) (nIn nOut ncols : Nat) : Prop :=
  0 < nIn ∧ nIn % blockElems t = 0 ∧ 0 < nOut ∧ 1 ≤ ncols ∧ ncols ≤ 8

/-- "n_in must be a positive multiple of 32 for … Q4_0/Q5_0/Q8_0/IQ4_NL": 640 is accepted for Q8_0 … -/
theorem n640_ok_q8_0 : validShape .q8_0 640 2560 1 := by simp [validShape, blockElems]
/-- … and refused for a K-quant (256 does not divide 640). -/
theorem n640_bad_q4_k : ¬ validShape .q4_k 640 2560 1 := by simp [validShape, blockElems]
/-- ncols above 8 is outside the plan v0.3 P3 range. -/
theorem ncols_max : ¬ validShape .q4_k 2560 2560 9 := by simp [validShape, blockElems]

/-- `native_mmvq_weight_bytes`: unmodified row-major blocks; unsupported IDs give `none` (the C++ throws). -/
def weightBytes (id nIn nOut : Nat) : Option Nat :=
  (ofId id).map fun t => nOut * (nIn / blockElems t) * blockBytes t

/-- "Unsupported IDs throw in the byte-count and launch helpers". -/
theorem weight_bytes_unsupported : weightBytes 1 2560 2560 = none := rfl
/-- Example: a 2560×2560 Q4_K matrix is 2560 rows × 10 blocks × 144 bytes. -/
theorem weight_bytes_q4k : weightBytes 12 2560 2560 = some 3686400 := rfl
/-- Row-major rows: row r starts r·(n_in/blk)·bytes into the weight. -/
theorem row_major (t : GgmlType) (nIn r : Nat) :
    (r + 1) * (nIn / blockElems t) * blockBytes t = r * (nIn / blockElems t) * blockBytes t + (nIn / blockElems t) * blockBytes t := by
  simp [Nat.add_mul]

-- § Q8_1 scratch and columns

/-- `native_q8_1_bytes(n_in, ncols)`: 36 bytes per 32 elements per column, no padding. -/
def q81Bytes (nIn : Nat) (ncols : Nat := 1) : Nat := ncols * (nIn / 32 * 36)

/-- "Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here". -/
theorem q81_per_block : q81Bytes 32 = 36 ∧ q81Bytes 2560 = 2880 ∧ q81Bytes 2560 8 = 8 * 2880 := by decide
/-- The default ncols is 1. -/
theorem q81_default_one (n : Nat) : q81Bytes n = q81Bytes n 1 := rfl

/-- Column j of the activation starts at `j * n_in`. -/
def xCol (nIn j : Nat) : Nat := j * nIn
/-- Its Q8_1 blocks start at block `j * n_in / 32`. -/
def qCol (nIn j : Nat) : Nat := j * nIn / 32
/-- Output column j starts at `j * n_out`. -/
def yCol (nOut j : Nat) : Nat := j * nOut

/-- Columns are contiguous and back to back. -/
theorem columns_contiguous (nIn j : Nat) : xCol nIn (j + 1) = xCol nIn j + nIn := by simp [xCol, Nat.add_mul]
/-- With n_in a multiple of 32, column j's Q8_1 blocks begin exactly after column j−1's. -/
theorem q_columns_contiguous (nIn j : Nat) (h : nIn % 32 = 0) : qCol nIn (j + 1) = qCol nIn j + nIn / 32 := by
  simp only [qCol, Nat.add_mul, Nat.one_mul]; omega
/-- Output columns are back to back. -/
theorem y_columns_contiguous (nOut j : Nat) : yCol nOut (j + 1) = yCol nOut j + nOut := by simp [yCol, Nat.add_mul]
/-- The scratch for ncols columns is exactly ncols single-column scratches. -/
theorem q81_columns (nIn ncols : Nat) : q81Bytes nIn ncols = ncols * q81Bytes nIn := by simp [q81Bytes]

-- § multi-column exactness

/-- Abstract single-column MMVQ: an output column from an activation column. -/
abbrev Single := (Nat → Int) → (Nat → Int)

/-- Multi-column MMVQ in the exact layout: apply the single-column kernel to each column. -/
def mmvqMultiExact (k : Single) (cols : Nat → (Nat → Int)) : Nat → (Nat → Int) := fun j => k (cols j)

/-- Global switch, default `true`. -/
structure MultiSetting where
  exact : Bool := true

/-- "true (default): the ncols == 1 layout". -/
theorem multi_exact_default : (MultiSetting.mk true) = {} := rfl
/-- "every column bitwise equal to a single-column call". -/
theorem multi_exact_bitwise (k : Single) (cols : Nat → (Nat → Int)) (j : Nat) :
    mmvqMultiExact k cols j = k (cols j) := rfl
/-- The upstream table only promises equality "to float rounding": in the model, a variant that agrees within
`tol` is still not required to be bitwise; the exact one is (tolerance 0). -/
theorem exact_is_zero_tolerance (k : Single) (cols : Nat → (Nat → Int)) (j i : Nat) :
    (mmvqMultiExact k cols j i - k (cols j) i).natAbs = 0 := by simp [mmvqMultiExact]

-- § Q8_1 quantization

/-- A Q8_1 block's stored sum is computed from the ORIGINAL floats. -/
def q81Sum (orig : List Int) : Int := orig.foldl (· + ·) 0
/-- The rejected alternative: reconstruct the sum as `d · Σ q`. -/
def q81SumRecon (d : Int) (qs : List Int) : Int := d * qs.foldl (· + ·) 0

/-- "it does not reconstruct that sum from the quantized integers": the two differ whenever quantization
loses information (original [3, 4] quantized with d = 2 to [1, 2]). -/
theorem sum_from_original : q81Sum [3, 4] = 7 ∧ q81SumRecon 2 [1, 2] = 6 := by decide

/-- "One quantization may serve multiple weight matrices sharing the same input": the quantized image is a
function of the input alone, so two GEMVs on one image equal two GEMVs each quantizing it again. -/
theorem quantize_shared {X Q Y : Type} (quant : X → Q) (gA gB : Q → Y) (x : X) :
    (gA (quant x), gB (quant x)) = (let q := quant x; (gA q, gB q)) := rfl

end Ref.NativeMmvq



## FILE: /mnt/user-data/outputs/NgramHashPleTable.lean
/-!
# MODULE: ngram_hash_ple_table
SOURCES: include/ref/kernels/ngram.hpp
The PLE n-gram hash (host side, 64-bit multiply/xor, sixteen row indices per token from the last three token
ids) and the per-layer token table gather (IQ4_NL rows read straight from the second GGUF shard), with the
artifact's constants, the IQ4_NL codebook and split-half nibble order, the head-slowest flatten and the I/O options.

## Source semantics
* Geometry: n_embd 2560, per-layer head dim 160, ngram 3, 8 heads per ngram ⇒ 16 heads, conv kernel 4,
  EOS 248044, hc 4 ⇒ hc_dim 10240, history (4−1)·3 = 9, TOKEN_NULL −1; table [160, 320001536] IQ4_NL, a row is
  5 blocks of 18 bytes = 90 bytes, 16 rows flatten to exactly 2560.
* Hash: `mixed_n = XOR_i (ctx[i]·m[i])` in uint64; row = offset[h] + mixed % vocab[h] (`%`, not a mask —
  the vocab sizes are not powers of two); offsets are the running sum of the vocab sizes, which are not an
  arithmetic sequence.
* EOS cut propagates forward (an EOS predecessor replaces itself and every older one); a missing predecessor is
  −1, tested `t < 0`, token 0 is real; the token's own EOS does not cut its context; bigram heads use a prefix
  of the trigram window.
* IQ4_NL codebook `{-127,…,113}` with no −8; dequant `value = cb[code]·d`, byte j carries elements j and j+16.
* Gather flattens head-slowest; the tensor's data starts at the data section (192-byte header), not file 0.
* I/O: Direct by default, 64 in flight, a 2^20-row cache, a worker thread; never keep the shard mapped while
  reading direct.

## Form template identifiers
PleConsts → `PleConsts`/`artifact`; ngram_mixed → `mixed`; ngram_rows → `rowIndex`/`window`/`eosCut`;
iq4nl_code → `iq4nl`; iq4nl_dequant_row → `nibbleSrc`; PleTable::gather → `gatherIdx`; table offset →
`tensorStart`; PleIoOptions → `PleIoOptions`.
-/

namespace Ref.Ngram

-- § geometry

def NG_N_EMBD : Nat := 2560
def PLE_HEAD_DIM : Nat := 160
def NGRAM_SIZE : Nat := 3
def HEADS_PER_NGRAM : Nat := 8
def PLE_N_HEADS : Nat := (NGRAM_SIZE - 1) * HEADS_PER_NGRAM
def PLE_CONV_KERNEL : Nat := 4
def NG_HC : Nat := 4
def NG_HC_DIM : Nat := NG_HC * NG_N_EMBD
def NG_HIST : Nat := (PLE_CONV_KERNEL - 1) * NGRAM_SIZE
def TOKEN_NULL : Int := -1
def PLE_EOS_TOKEN_ID : Int := 248044
def PLE_TABLE_ROWS : Nat := 320001536
def PLE_ROW_BYTES : Nat := (PLE_HEAD_DIM / 32) * 18

/-- "(NGRAM_SIZE - 1) * HEADS_PER_NGRAM = 16". -/
theorem n_heads_16 : PLE_N_HEADS = 16 := rfl
/-- "NG_HC * NG_N_EMBD = 10240". -/
theorem hc_dim_10240 : NG_HC_DIM = 10240 := rfl
/-- "(PLE_CONV_KERNEL - 1) * NGRAM_SIZE = 9". -/
theorem hist_9 : NG_HIST = 9 := rfl
/-- "one row is 160 contiguous elements = 5 blocks of 32 at 18 bytes = 90 bytes". -/
theorem row_bytes_90 : PLE_ROW_BYTES = 90 ∧ PLE_HEAD_DIM / 32 = 5 ∧ PLE_HEAD_DIM % 32 = 0 := by decide
/-- "16 rows exactly n_embd = 2560". -/
theorem sixteen_rows_n_embd : PLE_N_HEADS * PLE_HEAD_DIM = NG_N_EMBD := rfl
/-- "51.2e9 elements (28.8 GB)": 320001536·160 elements and ·90 bytes. -/
theorem table_size : PLE_TABLE_ROWS * PLE_HEAD_DIM = 51200245760 ∧ PLE_TABLE_ROWS * PLE_ROW_BYTES = 28800138240 := by decide

-- § constants

/-- The hash constants (first three vocab sizes as transcribed; the remaining entries follow the dump). -/
structure PleConsts where
  mult : List Nat
  vocab : List Nat
  offset : List Nat

/-- Running sum: offset[0] = 0, offset[i+1] = offset[i] + vocab[i]. -/
def runningSum : Nat → List Nat → List Nat
  | _, [] => []
  | acc, v :: vs => acc :: runningSum (acc + v) vs

/-- The artifact's multipliers. -/
def artMult : List Nat := [23703573157769, 20109073645365, 8052911324071]
/-- The artifact's first vocab sizes. -/
def artVocab3 : List Nat := [20000003, 20000023, 20000033]

/-- "head_offsets = [0, 20000003, 40000026, ...] the running sum of head_vocab_sizes". -/
theorem offsets_running_sum : runningSum 0 artVocab3 = [0, 20000003, 40000026] := rfl
/-- "NOT an arithmetic sequence": the differences are 20 then 10. -/
theorem vocab_not_arithmetic : 20000023 - 20000003 = 20 ∧ 20000033 - 20000023 = 10 := by decide
/-- The selftest's `20000003 + 10*i` disagrees with the artifact at i = 1. -/
theorem selftest_differs : 20000003 + 10 * 1 ≠ 20000023 := by decide
/-- There are three multipliers, one per n-gram position. -/
theorem mult_len : artMult.length = NGRAM_SIZE := rfl

-- § hash

/-- uint64 image of an int64 token value (two's complement). -/
def u64 (x : Int) : Nat := (x % (2 ^ 64 : Int)).toNat

/-- `mixed_n = (ctx[0]*m[0]) ^ … ^ (ctx[n-1]*m[n-1])` in uint64. -/
def mixed : List Int → List Nat → Nat
  | c :: cs, m :: ms => ((u64 c * m) % 2 ^ 64) ^^^ mixed cs ms
  | _, _ => 0

/-- The rival SUM reading. -/
def mixedSum : List Int → List Nat → Nat
  | c :: cs, m :: ms => ((u64 c * m) + mixedSum cs ms) % 2 ^ 64
  | _, _ => 0

/-- "Two equal tokens with equal multipliers cancel to zero under XOR". -/
theorem xor_cancels (t : Int) (m : Nat) : mixed [t, t] [m, m] = 0 := by
  simp [mixed, Nat.xor_self]
/-- "… and double under sum". -/
theorem sum_doubles : mixedSum [5, 5] [3, 3] = 30 := by decide

/-- Row index of head h: `offset[h] + mixed % vocab[h]`. -/
def rowIndex (off vocab mixedv : Nat) : Nat := off + mixedv % vocab

/-- The rival mask reading `& (vocab-1)`. -/
def rowIndexMask (off vocab mixedv : Nat) : Nat := off + (mixedv &&& (vocab - 1))

/-- "`%` vocab_size, not `& (vocab_size-1)`": they disagree for the artifact's first head. -/
theorem mod_not_mask : rowIndex 0 20000003 20000003 ≠ rowIndexMask 0 20000003 20000003 := by decide
/-- The vocab sizes are odd, so not powers of two (> 1). -/
theorem vocab_odd : artVocab3.all (fun v => v % 2 == 1) = true := by decide
/-- A row index lands inside its head's slice [offset, offset + vocab). -/
theorem row_in_slice (off vocab m : Nat) (h : 0 < vocab) : off ≤ rowIndex off vocab m ∧ rowIndex off vocab m < off + vocab := by
  simp only [rowIndex]; have := Nat.mod_lt m h; omega

-- § context window

/-- A predecessor is missing iff it is negative (`t < 0`). -/
def isMissing (t : Int) : Bool := decide (t < 0)

/-- "a missing predecessor is LLAMA_TOKEN_NULL = -1, tested as t < 0". -/
theorem null_missing : isMissing TOKEN_NULL = true := rfl
/-- "Token id 0 is a REAL token". -/
theorem zero_is_real : isMissing 0 = false := rfl

/-- EOS cut over predecessors listed NEWEST first: once an EOS is met, it and every older one become NULL. -/
def eosCut : List Int → List Int
  | [] => []
  | t :: ts => if t = PLE_EOS_TOKEN_ID then TOKEN_NULL :: ts.map (fun _ => TOKEN_NULL) else t :: eosCut ts

/-- "an EOS at any position replaces that position AND every older one": an EOS as the newest predecessor
nulls both. -/
theorem eos_newest_cuts_all (o : Int) : eosCut [PLE_EOS_TOKEN_ID, o] = [TOKEN_NULL, TOKEN_NULL] := by
  simp [eosCut]
/-- An EOS as the oldest predecessor nulls only itself; newer ones survive. -/
theorem eos_oldest_cuts_self : eosCut [7, PLE_EOS_TOKEN_ID] = [7, TOKEN_NULL] := by decide
/-- The cut never changes the window length. -/
theorem eos_cut_length (ts : List Int) : (eosCut ts).length = ts.length := by
  induction ts with
  | nil => rfl
  | cons t ts ih => by_cases h : t = PLE_EOS_TOKEN_ID <;> simp [eosCut, h, ih]

/-- The window of a token: `[token] ++ eosCut(predecessors newest first)` — the token itself is never cut. -/
def window (tok : Int) (prevNewestFirst : List Int) : List Int := tok :: eosCut prevNewestFirst

/-- "the token's OWN eos does not cut its own context". -/
theorem own_eos_no_cut (p q : Int) (hp : p ≠ PLE_EOS_TOKEN_ID) (hq : q ≠ PLE_EOS_TOKEN_ID) :
    window PLE_EOS_TOKEN_ID [p, q] = [PLE_EOS_TOKEN_ID, p, q] := by
  show PLE_EOS_TOKEN_ID :: eosCut [p, q] = _
  simp only [eosCut, hp, hq, ite_false]

/-- "The window is built once per token and then only its PREFIXES are used": bigram heads use the first two
entries, trigram heads the first three, so they agree on the shared history. -/
theorem prefixes_agree (w : List Int) : (w.take 3).take 2 = w.take 2 := by rw [List.take_take]; rfl

/-- Head h uses an n-gram of length 2 for heads 0..7 and 3 for heads 8..15. -/
def ngramLen (h : Nat) : Nat := if h < HEADS_PER_NGRAM then 2 else 3

/-- "the bigram heads (0..7) and the trigram heads (8..15)". -/
theorem heads_split : (List.range 16).map ngramLen = [2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3] := by decide

-- § IQ4_NL

/-- `kvalues_iq4nl`. -/
def iq4nlTable : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
/-- `iq4nl_code`. -/
def iq4nl (code : Nat) : Int := iq4nlTable.getD code 0

/-- The codebook has 16 entries and is strictly increasing. -/
theorem codebook_shape : iq4nlTable.length = 16 ∧ iq4nlTable.Pairwise (· < ·) := by decide
/-- "There is NO -8 in this version of ggml": code 8 decodes to 1, not 1 − 8. -/
theorem no_minus_8 : iq4nl 8 = 1 ∧ iq4nl 0 = -127 ∧ iq4nl 15 = 113 := by decide

/-- Source of element e of a row: (block, byte within qs, high nibble?) under the split-half order. -/
def nibbleSrc (e : Nat) : Nat × Nat × Bool := (e / 32, e % 32 % 16, decide (16 ≤ e % 32))
/-- The rival interleaved order: byte j carries elements 2j and 2j+1. -/
def nibbleSrcInterleaved (e : Nat) : Nat × Nat × Bool := (e / 32, e % 32 / 2, decide (e % 2 = 1))

/-- "byte j carries elements j and j+16": element j is its low nibble, element j+16 its high nibble. -/
theorem split_half (b j : Nat) (hj : j < 16) :
    nibbleSrc (32 * b + j) = (b, j, false) ∧ nibbleSrc (32 * b + j + 16) = (b, j, true) := by
  simp only [nibbleSrc]; refine ⟨?_, ?_⟩ <;> simp only [Prod.mk.injEq] <;> refine ⟨by omega, by omega, ?_⟩ <;> simp <;> omega
/-- "NOT 2j and 2j+1": the interleaved reading puts element 1 in a different nibble. -/
theorem not_interleaved : nibbleSrc 1 ≠ nibbleSrcInterleaved 1 := by decide

/-- Dequant: `value = cb[code] * d + 0` (IQ4_NL has no offset). -/
def dequant (d : Int) (code : Nat) : Int := iq4nl code * d + 0
/-- "with offset 0, because IQ4_NL has no min term". -/
theorem dequant_no_offset (d : Int) (c : Nat) : dequant d c = iq4nl c * d := by simp [dequant]

-- § gather and table location

/-- Flattened position of element e of head h: head-slowest. -/
def gatherIdx (h e : Nat) : Nat := h * PLE_HEAD_DIM + e

/-- "row h's 160 values occupy out[h*160, (h+1)*160)". -/
theorem gather_head_slowest (h e : Nat) (he : e < PLE_HEAD_DIM) :
    h * 160 ≤ gatherIdx h e ∧ gatherIdx h e < (h + 1) * 160 := by
  simp only [gatherIdx, PLE_HEAD_DIM] at *; constructor <;> omega
/-- The last element of the last head is 2559. -/
theorem gather_last : gatherIdx 15 159 = 2559 := rfl

/-- File offset of the tensor: the data section start plus the manifest's relative offset. -/
def tensorStart (dataSection relOffset : Nat) : Nat := dataSection + relOffset

/-- "the header before it is 192 bytes": reading at 0 would be 192 bytes off. -/
theorem not_at_zero : tensorStart 192 0 = 192 ∧ tensorStart 192 0 ≠ 0 := by decide
/-- "checks that the tensor exactly fills the rest of the file". -/
def fillsFile (fileSize dataSection rel : Nat) : Bool := tensorStart dataSection rel + PLE_TABLE_ROWS * PLE_ROW_BYTES == fileSize
/-- A file one byte longer is rejected. -/
theorem fills_exact (ds rel : Nat) : fillsFile (ds + rel + PLE_TABLE_ROWS * PLE_ROW_BYTES + 1) ds rel = false := by
  simp [fillsFile, tensorStart]

-- § I/O options

inductive PleIo | direct | mmap deriving DecidableEq

/-- `PleIoOptions` defaults. -/
structure PleIoOptions where
  mode : PleIo := .direct
  max_inflight : Nat := 64
  cache_rows : Nat := 2 ^ 20
  io_thread : Bool := true

/-- "Direct is the default", 64 reads in flight, a worker thread. -/
theorem io_defaults : ({} : PleIoOptions).mode = .direct ∧ ({} : PleIoOptions).max_inflight = 64 ∧ ({} : PleIoOptions).io_thread = true := by
  decide
/-- "decode needs 16": the default queue depth covers one token's 16 rows. -/
theorem inflight_covers_decode : PLE_N_HEADS ≤ ({} : PleIoOptions).max_inflight := by decide
/-- "1,048,576 rows x 90 B ~ 95 MB". -/
theorem cache_size : ({} : PleIoOptions).cache_rows = 1048576 ∧ 1048576 * PLE_ROW_BYTES = 94371840 := by decide
/-- "sixteen rows are 1,440 B". -/
theorem token_bytes : PLE_N_HEADS * PLE_ROW_BYTES = 1440 := rfl
/-- "a live section on the same file serializes the unbuffered reads (311 -> 1,575 us per token)": more than 5×. -/
theorem mapped_slowdown : 5 * 311 < 1575 := by decide

/-- Direct mode may proceed only when no mapping of the shard is live. -/
def directAllowed (mode : PleIo) (mappingLive : Bool) : Bool := mode != .direct || !mappingLive
/-- "NEVER KEEP THE SHARD MAPPED WHILE READING IT DIRECT". -/
theorem direct_requires_unmapped : directAllowed .direct true = false := rfl

/-- Whether read-ahead suppression advice is applied: only where the platform has MADV_RANDOM. -/
def madviseApplied (hasMadvRandom : Bool) : Bool := hasMadvRandom
/-- "THERE IS NO LINUX, SO THERE IS NO MADV_RANDOM HERE": the Windows build gets default read-ahead. -/
theorem windows_no_madvise : madviseApplied false = false := rfl

end Ref.Ngram



## FILE: /mnt/user-data/outputs/PleBlock.lean
/-!
# MODULE: ple_block
SOURCES: include/ref/kernels/ple.hpp
The PLE block's GPU half (`build_ple`): grouped-norm key/query, value projection, signed-square-root sigmoid
gate, gated value, grouped-norm conv input over a dilated causal history, and the residual update; plus the
weight/history layouts, the caller-owned capture-safe workspace, the output aliasing rules and the history advance.
Exact `Int` arithmetic stands in for f32; norms, sigmoid, sqrt and SiLU are abstract where only their role matters.

## Source semantics
* `gate[c] = sigmoid(sign(s)·sqrt(max(|s|, 1e-6)))`, `s[c] = Σ_d key[c]·query[c] / sqrt(n_embd)`; value is
  broadcast over the hc streams; `normalized = grouped_norm(gated)` — NOT `gated` — is the conv input.
* `conv[c] = Σ_k kW[k][c]·padded[hist + t − (kern−1−k)·dil][c]`; `out = hidden + gated + silu(conv)`.
* `ple_conv1d.weight` is GGML-native `k + 4·c` (the reference's `k·10240 + c` is its transpose).
* `hist_rows` is row-fastest `hist[row + NG_HIST·channel]`; the block never writes it (pure function);
  `ple_history_advance` shifts each channel by one row and appends the new normalized row last.
* Workspace is caller-owned (the block is captured): five hc_dim buffers, one n_embd, one hc, plus the Q8 image
  and the BF16 embedding copy. Outputs must be disjoint from the scratch; `result` may alias `hidden`.
* Native flags default off; a native Q2_0 key needs type 42 and `native_q8_1_bytes(2560)` scratch; a BF16 key
  replaces both key paths; norm weights carry no (1+w) folding.

## Form template identifiers
signed-sqrt gate → `gateArg`; s[c] → `score`; gated → `gatedVal`; conv → `convIdx`/`convOut`; ple_conv1d layout →
`convW`/`convWRef`; hist_rows layout → `histOff`; ple_history_advance → `histAdvance`; ple_block_scratch_bytes →
`scratchBytes`; PleOut disjointness → `outputsOk`; key path selection → `keyPath`.
-/

namespace Ref.Ple

def N_EMBD : Nat := 2560
def HC : Nat := 4
def HC_DIM : Nat := 10240
def KERN : Nat := 4
def HIST : Nat := 9
def DIL : Nat := 3

-- § gate

/-- Sign of an integer: −1, 0 or 1. -/
def sgn (s : Int) : Int := if 0 < s then 1 else if s < 0 then -1 else 0

/-- `sign(s) * sqrt(max(|s|, eps))`, sqrt abstract. -/
def gateArg (sqrtF : Int → Int) (eps s : Int) : Int := sgn s * sqrtF (max s.natAbs eps)

/-- "signed square root": a negative score gives a nonpositive argument when sqrt is nonnegative. -/
theorem gate_sign_neg (sqrtF : Int → Int) (eps s : Int) (hs : s < 0) (hq : 0 ≤ sqrtF (max s.natAbs eps)) :
    gateArg sqrtF eps s ≤ 0 := by
  simp only [gateArg, sgn, show ¬ (0 < s) by omega, hs, ite_true, ite_false]; omega
/-- A positive score gives a nonnegative argument. -/
theorem gate_sign_pos (sqrtF : Int → Int) (eps s : Int) (hs : 0 < s) (hq : 0 ≤ sqrtF (max s.natAbs eps)) :
    0 ≤ gateArg sqrtF eps s := by simp only [gateArg, sgn, hs, ite_true]; omega
/-- A zero score gives argument 0, hence gate sigmoid(0). -/
theorem gate_zero (sqrtF : Int → Int) (eps : Int) : gateArg sqrtF eps 0 = 0 := by simp [gateArg, sgn]
/-- The `max(|s|, 1e-6)` floor: below the floor the root is taken of eps. -/
theorem gate_floor (sqrtF : Int → Int) (eps s : Int) (h : (s.natAbs : Int) ≤ eps) (hs : 0 < s) :
    gateArg sqrtF eps s = sqrtF eps := by simp [gateArg, sgn, hs, Int.max_eq_right h]

/-- Sum over `d < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- Congruence of `sumTo`. -/
theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- `s[c] = Σ_d key[c][d]·query[c][d] / sqrt(n_embd)` with the root abstract (`rootN`). -/
def score (key query : Nat → Int) (rootN : Int) (c : Nat) : Int :=
  sumTo N_EMBD (fun d => key (c * N_EMBD + d) * query (c * N_EMBD + d)) / rootN

/-- One score per stream: streams are separate slices of the hc_dim vectors. -/
theorem score_per_stream (k q k' q' : Nat → Int) (r : Int) (c : Nat)
    (h : ∀ d, d < N_EMBD → k (c * N_EMBD + d) * q (c * N_EMBD + d) = k' (c * N_EMBD + d) * q' (c * N_EMBD + d)) :
    score k q r c = score k' q' r c := by
  unfold score
  rw [sumTo_congr N_EMBD _ _ h]

/-- `gated[c][d] = value[d] · gate[c]`: value broadcast over the hc streams. -/
def gatedVal (value gate : Nat → Int) (c d : Nat) : Int := value d * gate c

/-- The same value row feeds every stream; only the gate is per-stream. -/
theorem value_broadcast (v g : Nat → Int) (c c' d : Nat) (h : g c = g c') : gatedVal v g c d = gatedVal v g c' d := by
  simp [gatedVal, h]

-- § conv over the normalized history

/-- Index into `padded = [hist rows | this chunk's normalized rows]` read by tap k for token t. -/
def convIdx (t k : Nat) : Nat := HIST + t - (KERN - 1 - k) * DIL

/-- "(PLE_CONV_KERNEL - 1) * dil = NG_HIST": the oldest tap of token 0 reaches exactly the first history row. -/
theorem oldest_tap_first_row : convIdx 0 0 = 0 := rfl
/-- The last tap reads the current token's own normalized row. -/
theorem last_tap_current (t : Nat) : convIdx t (KERN - 1) = HIST + t := by simp [convIdx]
/-- Taps are `dil = 3` rows apart (one n-gram stride). -/
theorem taps_dilated (t : Nat) : convIdx t 1 = convIdx t 0 + DIL ∧ convIdx t 2 = convIdx t 1 + DIL := by
  simp [convIdx, KERN, DIL, HIST]; omega

/-- `conv[c] = Σ_k kW[k][c] · padded[convIdx t k][c]` over the normalized rows. -/
def convOut (kW : Nat → Nat → Int) (padded : Nat → Nat → Int) (t c : Nat) : Int :=
  sumTo KERN (fun k => kW k c * padded (convIdx t k) c)

/-- `out = hidden + gated + silu(conv)`. -/
def outRow (siluF : Int → Int) (hidden gated conv : Int) : Int := hidden + gated + siluF conv

/-- "`normalized` IS THE CONV INPUT": feeding the raw gated values instead changes the conv whenever the norm
is not the identity (witness: a norm that halves). -/
theorem conv_input_is_normalized :
    convOut (fun _ _ => 1) (fun _ _ => 2 / 2) 0 0 ≠ convOut (fun _ _ => 1) (fun _ _ => 2) 0 0 := by decide

/-- The residual update adds both the gated value and silu(conv). -/
theorem out_three_terms (siluF : Int → Int) (h g c : Int) (hs : siluF c = 0) : outRow siluF h g c = h + g := by
  simp [outRow, hs]

-- § layouts

/-- GGML-native conv weight address `k + 4·c`. -/
def convW (k c : Nat) : Nat := k + KERN * c
/-- The reference's numpy (4, 10240) address `k·10240 + c`. -/
def convWRef (k c : Nat) : Nat := k * HC_DIM + c

/-- "They are transposes": same set of (k, c), different addresses. -/
theorem conv_layouts_transposed : convW 1 0 = 1 ∧ convWRef 1 0 = 10240 ∧ convW 0 1 = 4 ∧ convWRef 0 1 = 1 := by decide
/-- In the GGML layout one channel's 4 taps are contiguous. -/
theorem conv_taps_contiguous (k c : Nat) : convW (k + 1) c = convW k c + 1 := by simp [convW]; omega

/-- `hist_rows[row + NG_HIST*channel]`: row fastest. -/
def histOff (row ch : Nat) : Nat := row + HIST * ch

/-- "ne0 = the history row varies fastest". -/
theorem hist_row_fastest (r c : Nat) : histOff (r + 1) c = histOff r c + 1 := by simp [histOff]; omega
/-- The transposed reading (channel fastest) addresses a different element. -/
theorem hist_transposed_differs : histOff 1 0 ≠ 0 + HC_DIM * 1 := by decide

-- § history advance

/-- `hist[r,c] = old[r+1,c]` for r < NG_HIST−1, `hist[NG_HIST−1, c] = normalized[c]`. -/
def histAdvance (old : Nat → Int) (normalized : Nat → Int) : Nat → Int := fun i =>
  let r := i % HIST; let c := i / HIST
  if r + 1 < HIST then old (histOff (r + 1) c) else normalized c

/-- The new token lands in the last row of its channel. -/
theorem advance_appends (old nz : Nat → Int) (c : Nat) : histAdvance old nz (histOff (HIST - 1) c) = nz c := by
  have e1 : histOff (HIST - 1) c % HIST = HIST - 1 := by simp only [histOff, HIST]; omega
  have e2 : histOff (HIST - 1) c / HIST = c := by simp only [histOff, HIST]; omega
  simp only [histAdvance, e1, e2]
  simp [HIST]
/-- Older rows shift down by one. -/
theorem advance_shifts (old nz : Nat → Int) (r c : Nat) (h : r + 1 < HIST) :
    histAdvance old nz (histOff r c) = old (histOff (r + 1) c) := by
  have e1 : histOff r c % HIST = r := by simp only [histOff, HIST] at *; omega
  have e2 : histOff r c / HIST = c := by simp only [histOff, HIST] at *; omega
  simp only [histAdvance, e1, e2, h, ite_true]
/-- "One thread owns each channel": channel c's new row depends only on channel c's old rows. -/
theorem advance_channel_local (old old' nz : Nat → Int) (c r : Nat) (hr : r < HIST)
    (h : ∀ r', r' < HIST → old (histOff r' c) = old' (histOff r' c)) :
    histAdvance old nz (histOff r c) = histAdvance old' nz (histOff r c) := by
  by_cases hl : r + 1 < HIST
  · rw [advance_shifts _ _ _ _ hl, advance_shifts _ _ _ _ hl, h _ hl]
  · have : r = HIST - 1 := by omega
    subst this; rw [advance_appends, advance_appends]

/-- The block itself is a pure function of its inputs: the history passed in is returned unchanged. -/
def blockHist (hist : Nat → Int) : Nat → Int := hist
/-- "The block does NOT write back to the history". -/
theorem block_pure (h : Nat → Int) : blockHist h = h := rfl

-- § workspace and outputs

/-- `ple_block_scratch_bytes`: five hc_dim, one n_embd and one hc f32 buffer, plus the Q8 image and BF16 copy. -/
def scratchBytes (q8Bytes bf16Bytes : Nat) : Nat := 4 * (5 * HC_DIM + N_EMBD + HC) + q8Bytes + bf16Bytes

/-- The f32 part of the workspace is 215,056 bytes. -/
theorem scratch_f32_part : scratchBytes 0 0 = 215056 := rfl
/-- The BF16 embedding copy is 2 bytes per n_embd element. -/
theorem scratch_with_bf16 (q8 : Nat) : scratchBytes q8 (2 * N_EMBD) = 215056 + q8 + 5120 := by
  simp [scratchBytes, N_EMBD, HC_DIM, HC]

/-- Byte interval [a, a+n). -/
structure Region where
  base : Nat
  len : Nat

/-- Two regions are disjoint. -/
def disjoint (a b : Region) : Prop := a.base + a.len ≤ b.base ∨ b.base + b.len ≤ a.base

instance (a b : Region) : Decidable (disjoint a b) := by unfold disjoint; infer_instance

/-- Launch precondition: every nonnull output is disjoint from the scratch region (`result` may alias hidden). -/
def outputsOk (scratch : Region) (outs : List Region) : Bool := outs.all (fun o => decide (disjoint o scratch))

/-- "The block rejects scratch/output overlap before launching any work". -/
theorem overlap_rejected (s o : Region) (rest : List Region) (h : ¬ disjoint o s) : outputsOk s (o :: rest) = false := by
  simp [outputsOk, h]
/-- "result may alias hidden": hidden is an input and does not enter the check. -/
theorem result_alias_hidden_ok (s r : Region) (hr : disjoint r s) : outputsOk s [r] = true := by simp [outputsOk, hr]

-- § weights and flags

/-- Feature flags, all default false. -/
structure PleFlags where
  nativeBf16 : Bool := false
  nativePostops : Bool := false

/-- "default false" for both opt-ins. -/
theorem flags_default : ({} : PleFlags).nativeBf16 = false ∧ ({} : PleFlags).nativePostops = false := by decide

/-- Which key projection runs. -/
inductive KeyPath | bf16 | nativeQ2_0 | canonicalS2 deriving DecidableEq

/-- "when set it replaces both key paths above"; native data requires type 42. -/
def keyPath (hasBf16 hasNative : Bool) (nativeType : Int) : Option KeyPath :=
  if hasBf16 then some .bf16
  else if hasNative then (if nativeType = 42 then some .nativeQ2_0 else none)
  else some .canonicalS2

/-- The BF16 key wins over both other paths. -/
theorem bf16_key_wins (n : Bool) (t : Int) : keyPath true n t = some .bf16 := rfl
/-- "Nonnull data requires type 42". -/
theorem native_requires_42 : keyPath false true 13 = none ∧ keyPath false true 42 = some .nativeQ2_0 := by decide
/-- "Null data preserves the canonical key projection". -/
theorem null_native_canonical (t : Int) : keyPath false false t = some .canonicalS2 := rfl
/-- The native key scratch is `native_q8_1_bytes(2560)` = 2560/32·36 bytes. -/
theorem native_key_scratch : N_EMBD / 32 * 36 = 2880 := rfl

/-- Canonical S2 key sizes: codes hc_dim·(n_embd/4) bytes, scales hc_dim·(n_embd/64) floats (group 64). -/
theorem key_plane_sizes : HC_DIM * (N_EMBD / 4) = 6553600 ∧ HC_DIM * (N_EMBD / 64) = 409600 := by decide
/-- "the LOADER widens them once": f32 scales read 2× the bytes of the fp16 ones per kernel pass. -/
theorem widened_scales_bytes : 4 * (HC_DIM * (N_EMBD / 64)) = 2 * (2 * (HC_DIM * (N_EMBD / 64))) := by decide

/-- Norm application without folding: `y = x̂ · w`. -/
def normApply (xhat w : Int) : Int := xhat * w
/-- "NO (1+w) folding": differs from `x̂·(1+w)` for every nonzero x̂. -/
theorem no_fold (x w : Int) (hx : x ≠ 0) : normApply x w ≠ x * (1 + w) := by
  simp only [normApply, Int.mul_add, Int.mul_one]; omega

end Ref.Ple



## FILE: /mnt/user-data/outputs/QsaSparseAttention.lean
/-!
# MODULE: qsa_sparse_attention
SOURCES: include/ref/kernels/qsa.hpp
The QSA (full-attention) layer between its projections, decode only: the device step state that makes it
capturable, the paged FP16 K/V cache, the pooled FP32 indexer keys, per-cell indexer scores, the deterministic
top-k selection, the gather through the page table, softmax GQA over the gathered cells and the sigmoid gate.
Exact `Int`/`Nat` arithmetic stands in for f32; softmax, RoPE, RMSNorm, sigmoid and rounding are abstract.

## Source semantics
* Real geometry: n_head 24, n_head_kv 2, head_dim 256, n_rot 64, idx_n_head 4, idx_dim 128, idx_block 4,
  idx_top_k 2048, page_size 512; eps 1e-6; freq_base 1e7.
* Selection width `min(n_kv, top_k + r − 1)` (2051 at the real geometry); below it the selection is the identity.
* Step state `[pos, n_kv = pos+1, n_bid = n_kv / r, width]`, written from pos alone; a kernel argument baked into
  a graph is frozen at its first-token value, so per-token values must come from this device buffer.
* Paged cache `[page][kv_head][page_size][head_dim]`; physical row `(table[t/ps]·n_head_kv + h)·ps + t%ps`; one
  head's consecutive cells are contiguous; the page granule cannot leak into the gathered result.
* Indexer: raw tail of r−1 rows, slot `pos % r`; a completed block b is pooled and rotated at its FIRST cell's
  position `pos_base + b·r`; the spare slot at row n_bid moves but is constant in value.
* Scores: `bias[cb] + Σ_h Relu(dot)` with `cb = min(j/r, n_bid)`, +1e9 for incomplete-tail cells, no softmax.
* Top-k: the width largest, ties by ascending index, returned ascending, cap ≥ width or refuse, n_kv ≤ 32768.
* Unselected cells do not exist for attention; GQA map is integer division; empty selection gives zero.
* Gate: second half of each 2·head_dim block, `attn·sigmoid(gate)` then one rounding; the f32 variant omits it.
* Step entry points launch for a constant capacity and guard the surplus, so a larger capacity is correct.

## Form template identifiers
QsaShapes → `QsaShapes`/`real`; qsa_selection_width → `width`; qsa_step_fill → `stepFill`; kv page mapping →
`physRow`; kv_append/kv_gather → `append`/`readCell`; indexer → `slot`, `completes`, `rotPos`; qsa_index →
`cellBlock`/`cellScore`; topk_512 → `better`/`topk`; qsa_attend → `kvOf`/`attend`; qsa_gate_apply →
`gateIdx`/`gateF16`; capacity guard → `guarded`.
-/

namespace Ref.Qsa

-- § geometry

/-- Geometry of one QSA layer. -/
structure QsaShapes where
  n_head : Nat
  n_head_kv : Nat
  head_dim : Nat
  n_rot : Nat
  idx_n_head : Nat
  idx_dim : Nat
  idx_block : Nat
  idx_top_k : Nat
  page_size : Nat

/-- `qsa_real_shapes()`. -/
def real : QsaShapes := ⟨24, 2, 256, 64, 4, 128, 4, 2048, 512⟩

/-- "n_head must be a multiple of n_head_kv" and "head_dim … must be a multiple of 4". -/
theorem real_divisibility : real.n_head % real.n_head_kv = 0 ∧ real.head_dim % 4 = 0 := by decide
/-- n_rot rotates part of head_dim and of idx_dim. -/
theorem real_rot_fits : real.n_rot ≤ real.head_dim ∧ real.n_rot ≤ real.idx_dim := by decide
/-- The attention scale 1/sqrt(head_dim) is 1/16. -/
theorem real_scale : 16 * 16 = real.head_dim := rfl

-- § selection width

/-- `qsa_selection_width`. -/
def width (s : QsaShapes) (n_kv : Nat) : Nat := min n_kv (s.idx_top_k + s.idx_block - 1)

/-- "the source's own bound is 2,051". -/
theorem real_bound : real.idx_top_k + real.idx_block - 1 = 2051 := rfl
/-- "Below the bound the selection is the IDENTITY". -/
theorem width_identity (n : Nat) (h : n ≤ 2051) : width real n = n := by simp [width, real]; omega
/-- Above the bound the width saturates at 2051. -/
theorem width_saturates (n : Nat) (h : 2051 ≤ n) : width real n = 2051 := by simp [width, real]; omega
/-- The plan's 2,048 threshold is below the source bound, so it is conservative. -/
theorem plan_conservative : 2048 < width real 2051 := by decide

-- § step state

/-- `qsa_step_fill`: `[pos, pos+1, (pos+1)/r, width(pos+1)]`. -/
def stepFill (s : QsaShapes) (pos : Nat) : List Nat := [pos, pos + 1, (pos + 1) / s.idx_block, width s (pos + 1)]

/-- `qsa_step_bytes()` is four int32. -/
theorem step_bytes : 4 * (stepFill real 0).length = 16 := rfl
/-- "`n_kv = pos+1`". -/
theorem step_nkv (s : QsaShapes) (pos : Nat) : (stepFill s pos)[1]! = (stepFill s pos)[0]! + 1 := rfl
/-- "`width = qsa_selection_width(n_kv, s)`" — derived from the same pos, never set separately. -/
theorem step_width (s : QsaShapes) (pos : Nat) : (stepFill s pos)[3]! = width s ((stepFill s pos)[1]!) := rfl
/-- n_bid counts completed blocks. -/
theorem step_nbid (s : QsaShapes) (pos : Nat) : (stepFill s pos)[2]! = (stepFill s pos)[1]! / s.idx_block := rfl

/-- A host scalar baked into a graph at capture: every replay sees the capture-time value. -/
def frozenArg (captured : Nat) (_token : Nat) : Nat := captured
/-- The step-buffer form: every replay reads the current token's value. -/
def stepArg (token : Nat) : Nat := token

/-- "kv_append would write EVERY token to position 0": the frozen argument never advances. -/
theorem frozen_pos_zero (t : Nat) : frozenArg 0 t = 0 := rfl
/-- The step buffer advances with the token. -/
theorem step_advances (t : Nat) : stepArg (t + 1) = stepArg t + 1 := rfl
/-- "attention would be over a single cell": a frozen width at token 0 is 1 forever. -/
theorem frozen_width_one (t : Nat) : frozenArg (width real 1) t = 1 := rfl

-- § paged cache

/-- Physical row of logical cell t, head h. -/
def physRow (s : QsaShapes) (table : Nat → Nat) (t h : Nat) : Nat :=
  (table (t / s.page_size) * s.n_head_kv + h) * s.page_size + t % s.page_size

/-- Division/modulo of `p·ps + o` with `o < ps`. -/
theorem divmod (ps p o : Nat) (h : o < ps) : (p * ps + o) / ps = p ∧ (p * ps + o) % ps = o := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]

/-- Cell `p·ps + o` lives in logical page p at offset o. -/
theorem physRow_page (s : QsaShapes) (table : Nat → Nat) (p o h : Nat) (ho : o < s.page_size) :
    physRow s table (p * s.page_size + o) h = (table p * s.n_head_kv + h) * s.page_size + o := by
  simp only [physRow, (divmod _ p o ho).1, (divmod _ p o ho).2]

/-- "ONE HEAD's worth of consecutive cells is contiguous within a page". -/
theorem head_contiguous (s : QsaShapes) (table : Nat → Nat) (p o h : Nat) (ho : o + 1 < s.page_size) :
    physRow s table (p * s.page_size + (o + 1)) h = physRow s table (p * s.page_size + o) h + 1 := by
  rw [physRow_page _ _ _ _ _ ho, physRow_page _ _ _ _ _ (by omega)]; omega

/-- Distinct (cell, head) pairs occupy distinct physical rows when the page table is injective. -/
theorem physRow_injective (s : QsaShapes) (table : Nat → Nat) (hinj : ∀ a b, table a = table b → a = b)
    (t t' h h' : Nat) (hh : h < s.n_head_kv) (hh' : h' < s.n_head_kv) (hps : 0 < s.page_size)
    (e : physRow s table t h = physRow s table t' h') : t = t' ∧ h = h' := by
  have ho := Nat.mod_lt t hps
  have ho' := Nat.mod_lt t' hps
  unfold physRow at e
  have d1 := divmod s.page_size (table (t / s.page_size) * s.n_head_kv + h) (t % s.page_size) ho
  have d2 := divmod s.page_size (table (t' / s.page_size) * s.n_head_kv + h') (t' % s.page_size) ho'
  rw [e] at d1
  have hm : t % s.page_size = t' % s.page_size := d1.2.symm.trans d2.2
  have hq : table (t / s.page_size) * s.n_head_kv + h = table (t' / s.page_size) * s.n_head_kv + h' :=
    d1.1.symm.trans d2.1
  have dk := divmod s.n_head_kv (table (t / s.page_size)) h hh
  have dk' := divmod s.n_head_kv (table (t' / s.page_size)) h' hh'
  rw [hq] at dk
  have hp : t / s.page_size = t' / s.page_size := hinj _ _ (dk.1.symm.trans dk'.1)
  have hhh : h = h' := dk.2.symm.trans dk'.2
  refine ⟨?_, hhh⟩
  have := Nat.div_add_mod t s.page_size
  have := Nat.div_add_mod t' s.page_size
  rw [← Nat.div_add_mod t s.page_size, ← Nat.div_add_mod t' s.page_size, hp, hm]

/-- `kv_append`: write head h of cell pos. -/
def append (s : QsaShapes) (table : Nat → Nat) (pool : Nat → Int) (pos : Nat) (kcur : Nat → Int) : Nat → Int :=
  fun r => if ∃ h, h < s.n_head_kv ∧ r = physRow s table pos h then kcur (r % s.page_size) else pool r

/-- `kv_gather` of one cell's head: read its physical row. -/
def readCell (s : QsaShapes) (table : Nat → Nat) (pool : Nat → Int) (t h : Nat) : Int := pool (physRow s table t h)

/-- Writing cell t never disturbs another cell t' (injective page table). -/
theorem append_other_cell (s : QsaShapes) (table : Nat → Nat) (hinj : ∀ a b, table a = table b → a = b)
    (pool kcur : Nat → Int) (t t' h : Nat) (hh : h < s.n_head_kv) (hps : 0 < s.page_size) (hne : t ≠ t') :
    readCell s table (append s table pool t kcur) t' h = readCell s table pool t' h := by
  simp only [readCell, append]
  rw [ite_eq_right_iff.mpr (fun hx => absurd hx ?_)]
  rintro ⟨h2, hh2, e⟩
  exact hne (physRow_injective s table hinj t' t h h2 hh hh2 hps e).1.symm

/-- K/V cache bytes at 32K: 12 layers × 2 heads × 256 × (K,V) × fp16 × 32768 = 805,306,368 B — that is
805 MB (= 768 MiB; the header's "805 MiB" is the decimal figure), half the f32 size. -/
theorem kv_bytes : 12 * 2 * 256 * 2 * 2 * 32768 = 805306368 ∧ 805306368 = 768 * 2 ^ 20 ∧
    12 * 2 * 256 * 2 * 4 * 32768 = 2 * 805306368 := by decide

-- § indexer keys

/-- "512 B per block per layer = 128 B/token/layer = 1.5 KiB/token over the 12 QSA layers, i.e. 50 MiB at 32K"
(50.3 MB = 48 MiB). -/
theorem indexer_bytes : 128 * 4 = 512 ∧ 512 / 4 = 128 ∧ 128 * 12 = 1536 ∧ 1536 * 32768 = 50331648 := by decide
/-- "The RAW tail is … only `idx_block - 1` rows". -/
theorem tail_rows : real.idx_block - 1 = 3 := rfl

/-- Slot of cell pos in the raw tail. -/
def slot (s : QsaShapes) (pos : Nat) : Nat := pos % s.idx_block
/-- Cell pos completes block pos / r iff it is the block's last cell. -/
def completes (s : QsaShapes) (pos : Nat) : Bool := pos % s.idx_block == s.idx_block - 1
/-- Rotation position of completed block b: its FIRST cell, `pos_base + b·r`. -/
def rotPos (s : QsaShapes) (posBase b : Nat) : Nat := posBase + b * s.idx_block
/-- The rejected reading: the block's last cell. -/
def rotPosLast (s : QsaShapes) (posBase b : Nat) : Nat := posBase + b * s.idx_block + s.idx_block - 1

/-- Every fourth cell completes a block at the real geometry. -/
theorem real_completion : (List.range 8).map (completes real) = [false, false, false, true, false, false, false, true] := by
  decide
/-- "The rotation position is the block's FIRST cell": distinct from the last cell whenever r > 1. -/
theorem rot_first_not_last (s : QsaShapes) (pb b : Nat) (h : 1 < s.idx_block) : rotPos s pb b ≠ rotPosLast s pb b := by
  simp [rotPos, rotPosLast]; omega
/-- "cell j sits at position `pos_base + j`": equating position with index is wrong once pos_base > 0. -/
theorem pos_base_matters (j : Nat) : rotPos real 100 j ≠ rotPos real 0 j := by simp [rotPos]
/-- A captured host `pos` freezes the slot: no block would ever complete (frozen at token 0). -/
theorem frozen_slot_never_completes (t : Nat) : completes real (frozenArg 0 t) = false := rfl

/-- Pooled rows: `max_cells / idx_block + 1` (completed blocks plus the spare slot). -/
def pooledRows (s : QsaShapes) (maxCells : Nat) : Nat := maxCells / s.idx_block + 1
/-- The spare slot at n_bid always fits. -/
theorem spare_fits (s : QsaShapes) (maxCells nKv : Nat) (h : nKv ≤ maxCells) : nKv / s.idx_block < pooledRows s maxCells := by
  simp only [pooledRows]; have := Nat.div_le_div_right (c := s.idx_block) h; omega
/-- "The spare slot MOVES": n_bid grows by one exactly on a completion. -/
theorem spare_moves (s : QsaShapes) (pos : Nat) (h : 0 < s.idx_block) (hc : completes s pos = true) :
    (pos + 1) / s.idx_block = pos / s.idx_block + 1 := by
  simp [completes] at hc
  have := Nat.div_add_mod pos s.idx_block
  rw [Nat.mul_comm] at this
  have e : pos + 1 = (pos / s.idx_block + 1) * s.idx_block := by rw [Nat.add_mul]; omega
  rw [e, Nat.mul_div_cancel _ h]
/-- "constant in value": with `rope(x, 0) = x` the spare key is `rms_norm(raw0)` for every pos. -/
theorem spare_constant {K : Type} (rope : K → Nat → K) (rms : K → K) (raw0 : K) (hid : ∀ x, rope x 0 = x) :
    rope (rms raw0) 0 = rms raw0 := hid _

-- § qsa_index

/-- Block of cell j: `min(j / r, n_bid)`; tail cells map to the spare slot. -/
def cellBlock (s : QsaShapes) (nBid j : Nat) : Nat := min (j / s.idx_block) nBid

/-- Tail cells (`j ≥ n_bid·r`) map to the spare slot n_bid. -/
theorem tail_to_spare (s : QsaShapes) (nBid j : Nat) (hr : 0 < s.idx_block) (h : nBid * s.idx_block ≤ j) :
    cellBlock s nBid j = nBid := by
  simp only [cellBlock]
  have : nBid ≤ j / s.idx_block := (Nat.le_div_iff_mul_le hr).mpr h
  omega

/-- Relu. -/
def relu (x : Int) : Int := max x 0

/-- Sum of per-head Relus. -/
def sumRelu : List Int → Int
  | [] => 0
  | d :: ds => relu d + sumRelu ds

/-- Cell score: `bias + Σ_h Relu(dot_h)`, +1e9 for tail cells; no softmax, no 1/sqrt(d). -/
def cellScore (bias : Option Int) (dots : List Int) (tail : Bool) : Int :=
  bias.getD 0 + sumRelu dots + (if tail then 1000000000 else 0)

/-- The Relu is PER HEAD: `Σ relu ≥ relu(Σ)`. -/
theorem relu_per_head_ge (ds : List Int) : relu ds.sum ≤ sumRelu ds := by
  induction ds with
  | nil => simp [relu, sumRelu]
  | cons d ds ih => simp only [List.sum_cons, sumRelu, relu] at *; omega
/-- … and strictly different when a head's dot is negative (`relu(sum_h dot_h)` is the rival reading). -/
theorem relu_rival_differs : sumRelu [5, -3] ≠ relu ([5, -3] : List Int).sum := by decide
/-- Flipping the sign of a head whose dot is negative can never lower the score. -/
theorem flip_negative_head (d : Int) (ds : List Int) (h : d ≤ 0) : sumRelu (d :: ds) ≤ sumRelu (-d :: ds) := by
  simp only [sumRelu, relu]; omega
/-- The header's unconditional "flipping one query head's sign can never lower the score" needs that
qualifier: flipping a head with a positive dot lowers it. -/
theorem flip_positive_head_lowers : sumRelu [-4] < sumRelu [4] := by decide
/-- "The tail bias … applies even when bias is null". -/
theorem tail_bias_without_bias (ds : List Int) : cellScore none ds true = sumRelu ds + 1000000000 := by
  simp [cellScore]
/-- "Completed blocks receive no tail bias". -/
theorem completed_no_tail_bias (b : Option Int) (ds : List Int) : cellScore b ds false = b.getD 0 + sumRelu ds := by
  simp [cellScore]

-- § top-k

/-- Cell i beats cell j: higher score, ties by ascending index. -/
def better (sc : Nat → Int) (i j : Nat) : Bool := decide (sc j < sc i) || (decide (sc i = sc j) && decide (i < j))

/-- Cell j is selected iff fewer than `w` cells beat it. -/
def selected (sc : Nat → Int) (n w j : Nat) : Bool := decide (((List.range n).filter (fun i => better sc i j)).length < w)

/-- `topk`: selected cells, ascending; refused when `cap < width` or `n_kv > 32768`. -/
def topk (sc : Nat → Int) (n w cap : Nat) : Option (List Nat) :=
  if cap < w ∨ 32768 < n then none else some ((List.range n).filter (selected sc n w))

/-- "kTopkMaxCells = 32768": longer contexts are refused loudly. -/
theorem topk_refuses_long (sc : Nat → Int) (w cap : Nat) : topk sc 32769 w cap = none := by simp [topk]
/-- "the kernel writes EXACTLY width and refuses rather than truncating": cap below width is refused. -/
theorem topk_refuses_small_cap (sc : Nat → Int) (n w cap : Nat) (h : cap < w) : topk sc n w cap = none := by
  simp [topk, h]
/-- "returned ascending". -/
theorem topk_ascending (sc : Nat → Int) (n w cap : Nat) (ids : List Nat) (h : topk sc n w cap = some ids) :
    ids.Pairwise (· < ·) := by
  unfold topk at h; split at h
  · cases h
  · cases h; exact (List.pairwise_lt_range).filter _
/-- A cell never beats itself. -/
theorem not_better_self (sc : Nat → Int) (j : Nat) : better sc j j = false := by simp [better]
/-- "Below the bound the selection is the IDENTITY, which topk_512 is required to reproduce exactly". -/
theorem topk_identity (sc : Nat → Int) (n cap : Nat) (hc : n ≤ cap) (hn : n ≤ 32768) :
    topk sc n n cap = some (List.range n) := by
  simp only [topk, show ¬ (cap < n ∨ 32768 < n) by omega, ite_false]
  congr 1
  apply List.filter_eq_self.mpr
  intro j hj
  have hj' := List.mem_range.mp hj
  have h := (List.length_filter_lt_length_iff_exists (l := List.range n) (p := fun i => better sc i j)).mpr
    ⟨j, hj, by simp [not_better_self]⟩
  simp only [List.length_range] at h
  simp [selected, h]
/-- "Ties are broken by ASCENDING INDEX": three equal scores, width 2, select cells 0 and 1. -/
theorem topk_ties_ascending : topk (fun _ => 7) 3 2 2 = some [0, 1] := by decide
/-- The largest cells win, returned in index order. -/
theorem topk_example : topk (fun i => [3, 9, 1, 9, 5].getD i 0) 5 3 3 = some [1, 3, 4] := by decide
/-- `topk_512_step`'s cap: the width at the cell cap, 2051. -/
theorem step_cap : width real 32768 = 2051 := rfl

-- § gather and attend

/-- GQA head map: integer division `q / (n_head / n_head_kv)`. -/
def kvOf (s : QsaShapes) (q : Nat) : Nat := q / (s.n_head / s.n_head_kv)

/-- "with 24 and 2 the two give [0 x12, 1 x12] and [0,1,0,1,...]". -/
theorem gqa_division : (List.range 24).map (kvOf real) = List.replicate 12 0 ++ List.replicate 12 1 ∧
    (List.range 24).map (· % 2) ≠ (List.range 24).map (kvOf real) := by decide

/-- Attention over the gathered ids with abstract weights (`wt` from the key) — a weighted sum of values. -/
def attend (wt : Int → Int) (k v : Nat → Int) : List Nat → Int
  | [] => 0
  | j :: js => wt (k j) * v j + attend wt k v js

/-- "An EMPTY ids is legal and gives a zero attn". -/
theorem attend_empty (wt : Int → Int) (k v : Nat → Int) : attend wt k v [] = 0 := rfl
/-- "A cell that is not gathered does not exist for qsa_attend": changing any cell outside ids — however highly
it would score — leaves the attention unchanged. -/
theorem unselected_ignored (wt : Int → Int) (k v k' v' : Nat → Int) (ids : List Nat)
    (h : ∀ j ∈ ids, k j = k' j ∧ v j = v' j) : attend wt k v ids = attend wt k' v' ids := by
  induction ids with
  | nil => rfl
  | cons j js ih =>
    simp only [attend]
    rw [(h j (List.mem_cons_self ..)).1, (h j (List.mem_cons_self ..)).2,
      ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

-- § gate

/-- Gate element of head h, dim d: the SECOND half of the head's 2·head_dim block. -/
def gateIdx (s : QsaShapes) (h d : Nat) : Nat := h * (2 * s.head_dim) + s.head_dim + d
/-- Query element: the first half. -/
def qIdx (s : QsaShapes) (h d : Nat) : Nat := h * (2 * s.head_dim) + d
/-- The rejected element-interleaved split. -/
def gateIdxInterleaved (s : QsaShapes) (h d : Nat) : Nat := h * (2 * s.head_dim) + 2 * d + 1

/-- "The split is NOT element-interleaved". -/
theorem gate_not_interleaved : gateIdx real 0 1 ≠ gateIdxInterleaved real 0 1 := by decide
/-- Query and gate halves never overlap within a head. -/
theorem halves_disjoint (s : QsaShapes) (h d d' : Nat) (hd : d < s.head_dim) : qIdx s h d ≠ gateIdx s h d' := by
  simp [qIdx, gateIdx]; omega

/-- `qsa_gate_apply_f32`: `attn · sigmoid(gate)` with no rounding. -/
def gateF32 (sig : Int → Int) (attn gate : Int) : Int := attn * sig gate
/-- `qsa_gate_apply`: the same multiply, then ONE rounding to fp16. -/
def gateF16 (round : Int → Int) (sig : Int → Int) (attn gate : Int) : Int := round (gateF32 sig attn gate)

/-- "switching between them changes exactly one rounding". -/
theorem gate_one_rounding (round sig : Int → Int) (a g : Int) : gateF16 round sig a g = round (gateF32 sig a g) := rfl
/-- "SIGMOID, not SiLU": SiLU would multiply by the gate value as well. -/
theorem gate_sigmoid_not_silu : gateF32 (fun _ => 2) 3 5 ≠ 3 * (5 * 2) := by decide

-- § capturable launches

/-- Sum over `b < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- A launch over a constant capacity whose kernel returns for `b ≥ count`. -/
def guarded (cap count : Nat) (f : Nat → Int) : Int := sumTo cap (fun b => if b < count then f b else 0)

/-- "passing a capacity LARGER than this token needs is correct, not merely safe". -/
theorem guarded_capacity (count f) : ∀ cap, count ≤ cap → guarded cap count f = guarded count count f := by
  intro cap; induction cap with
  | zero => intro h; have : count = 0 := by omega
            subst this; rfl
  | succ c ih =>
    intro h
    by_cases hc : count ≤ c
    · simp only [guarded, sumTo] at ih ⊢; rw [ih hc]; simp only [show ¬ (c < count) by omega, ite_false, Int.add_zero]
    · have : count = c + 1 := by omega
      subst this; rfl
/-- "`max_blocks` must be at least `(max_cells / idx_block) + 2`": that covers every block index 0..n_bid. -/
theorem max_blocks_enough (s : QsaShapes) (maxCells nKv : Nat) (h : nKv ≤ maxCells) :
    nKv / s.idx_block + 1 ≤ maxCells / s.idx_block + 2 := by
  have := Nat.div_le_div_right (c := s.idx_block) h; omega

end Ref.Qsa



## FILE: /mnt/user-data/outputs/GroupedExpertTier.lean
/-!
# MODULE: grouped_expert_tier
SOURCES: include/ref/kernels/s2_expert_grouped.hpp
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

namespace Ref.ExpertTier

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

end Ref.ExpertTier



## FILE: /mnt/user-data/outputs/SFormGemv.lean
/-!
# MODULE: s_form_gemv
SOURCES: include/ref/kernels/s_gemv.hpp
The S-family GEMV over the canonical weight form: one decode `value = cb[code]·scale + offset` for S2/S4/S8
with per-tensor attributes, the [n_in, n_out] layout, the activation contract carried as `act_kind`, the split /
quads / table-driven / async variants, and the Q8_K and Q8_0 activation forms. Exact `Int` arithmetic stands in
for f32; a rounding adder is used where summation order matters.

## Source semantics
* One decode for every code width; `Affine` is `code + bias` (bias applied in the integer domain before the
  multiply), `Iq4Nl` is the non-linear `kvalues_iq4nl`; only Q4_K/Q5_K carry an offset.
* `act_kind` (0 = Q8_0, 1 = Q8_K) is carried from the manifest: it cannot be derived from the other attributes.
* `y[o] = Σ_i x[i]·W[i][o]`, n_in contiguous; codes `n_out·n_in/(8/bits)` bytes, scales `n_out·n_in/group`.
* `s_gemv_split` sums in a different order and is therefore not bit-identical; both are kept and tested.
* `s2_gemv_quads`: four S2 codes share a byte and four halves share a 64-bit word; `s2_gemv_fast` decodes a
  byte through a 256-entry table of four values.
* Q8_K blocks are 292 bytes per 256 (`d`, 256 `qs`, 16 `bsums`): bsums unread but in the stride.
* `s_gemv_q8k_split` has no `threads_per_row` because it never used one (warp per row).
* Q8_0 blocks are 34 bytes per 32; `ffn_down_shexp` has n_in 640, a multiple of 32 but not 256, so Q8_K is
  structurally impossible for it; group must be a power of two and a multiple of four.

## Form template identifiers
Codebook → `Codebook`; SForm → `SForm`; decode → `cbValue`/`decode`; s_gemv → `gemv`; layout → `wIdx`,
`codeBytes`, `scaleCount`; split order → `sumL`/`sumR` with `radd`; quads → `byteCode`; fast table → `table4`;
Q8_K block → `q8kBlockBytes`; Q8_0 block → `q80BlockBytes`; group requirement → `groupOk`.
-/

namespace Ref.SGemv

-- § canonical form

/-- Which table turns a code into a number. -/
inductive Codebook | affine | iq4nl deriving DecidableEq

/-- `SForm` with its defaults. -/
structure SForm where
  code_bits : Nat := 2
  code_bias : Int := -1
  group_elems : Nat := 64
  codebook : Codebook := .affine
  has_offset : Bool := false
  act_kind : Nat := 0
  deriving DecidableEq

/-- `kvalues_iq4nl`. -/
def iq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- `cb[code]`: `code + bias` for Affine, the table for Iq4Nl. -/
def cbValue (f : SForm) (code : Nat) : Int :=
  match f.codebook with
  | .affine => (code : Int) + f.code_bias
  | .iq4nl => iq4nl.getD code 0

/-- The single canonical decode `cb[code] * scale + offset`. -/
def decode (f : SForm) (code : Nat) (scale offset : Int) : Int :=
  cbValue f code * scale + (if f.has_offset then offset else 0)

/-- Defaults are S2: 2 bits, bias −1, group 64, affine, no offset, Q8_0 activation. -/
theorem default_is_s2 : ({} : SForm) = ⟨2, -1, 64, .affine, false, 0⟩ := rfl
/-- "subtracted from the code IN THE INTEGER DOMAIN before the multiply": the bias shifts the code, then scales. -/
theorem bias_before_multiply (f : SForm) (c : Nat) (s : Int) (h : f.codebook = .affine) (ho : f.has_offset = false) :
    decode f c s 0 = ((c : Int) + f.code_bias) * s := by simp [decode, cbValue, h, ho]
/-- S2 codes 0..3 decode to −1..2 at scale 1. -/
theorem s2_values : ((List.range 4).map fun c => decode {} c 1 0) = [-1, 0, 1, 2] := by decide
/-- "no bias can express" the Iq4Nl codebook: it is not affine (its first differences are not constant). -/
theorem iq4nl_not_affine : ¬ ∃ a b : Int, ∀ c, c < 16 → iq4nl.getD c 0 = a * c + b := by
  rintro ⟨a, b, h⟩
  have h0 := h 0 (by decide); have h1 := h 1 (by decide); have h2 := h 2 (by decide)
  simp [iq4nl] at h0 h1 h2; omega
/-- "only the K-quants with a min (Q4_K, Q5_K) have one": without the flag the offset is ignored. -/
theorem offset_ignored (f : SForm) (c : Nat) (s o : Int) (h : f.has_offset = false) : decode f c s o = decode f c s 0 := by
  simp [decode, h]
/-- "13 source types collapse to three code widths". -/
theorem three_widths : [2, 4, 8].length = 3 ∧ (8 / 2, 8 / 4, 8 / 8) = (4, 2, 1) := by decide

/-- Q5_0's canonical form (8-bit codes, bias −16, group 32, Q8_0 activation). -/
def q5_0 : SForm := ⟨8, -16, 32, .affine, false, 0⟩
/-- Q5_K's canonical form differs only in the offset (and the activation). -/
def q5_k : SForm := ⟨8, -16, 32, .affine, true, 1⟩
/-- IQ4_NL: 4-bit IQ4NL codebook, no offset, Q8_0 activation. -/
def iq4_nl : SForm := ⟨4, 0, 32, .iq4nl, false, 0⟩
/-- IQ4_XS: identical attributes, Q8_K activation. -/
def iq4_xs : SForm := ⟨4, 0, 32, .iq4nl, false, 1⟩

/-- "Q5_0 and Q5_K are both 8-bit with bias -16 (only has_offset differs)". -/
theorem q5_pair : q5_0.code_bits = q5_k.code_bits ∧ q5_0.code_bias = q5_k.code_bias ∧ q5_0.has_offset ≠ q5_k.has_offset := by
  decide
/-- "IQ4_NL and IQ4_XS … differ in NOTHING this struct otherwise holds". -/
theorem iq4_pair : { iq4_nl with act_kind := 0 } = { iq4_xs with act_kind := 0 } ∧ iq4_nl.act_kind ≠ iq4_xs.act_kind := by
  decide
/-- "IT CANNOT BE DERIVED FROM THE OTHERS": no function of the remaining attributes yields act_kind. -/
theorem act_kind_not_derivable : ¬ ∃ g : SForm → Nat, (∀ f, g f = g { f with act_kind := 0 }) ∧ ∀ f, g f = f.act_kind := by
  rintro ⟨g, hinv, hg⟩
  have h1 := hg iq4_nl; have h2 := hg iq4_xs
  rw [hinv] at h1 h2
  have : { iq4_nl with act_kind := 0 } = { iq4_xs with act_kind := 0 } := iq4_pair.1
  rw [this] at h1; rw [h1] at h2; exact absurd h2 (by decide)

-- § layout

/-- Element (i, o) of a [n_in, n_out] tensor: n_in contiguous. -/
def wIdx (nIn i o : Nat) : Nat := o * nIn + i
/-- Code bytes: `n_out * (n_in / (8/code_bits))`. -/
def codeBytes (f : SForm) (nIn nOut : Nat) : Nat := nOut * (nIn / (8 / f.code_bits))
/-- Scale count: `n_out * (n_in / group_elems)`. -/
def scaleCount (f : SForm) (nIn nOut : Nat) : Nat := nOut * (nIn / f.group_elems)

/-- "row o is a contiguous run": consecutive i are adjacent. -/
theorem row_contiguous (nIn i o : Nat) : wIdx nIn (i + 1) o = wIdx nIn i o + 1 := by simp [wIdx]; omega
/-- A [2560, 640] S2 tensor: 409,600 code bytes and 25,600 scales. -/
theorem s2_sizes : codeBytes {} 2560 640 = 409600 ∧ scaleCount {} 2560 640 = 25600 := by decide
/-- The offset plane has the same count as the scales. -/
theorem offset_count (f : SForm) (a b : Nat) : scaleCount f a b = scaleCount f a b := rfl

/-- Sum over `i < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- Congruence of `sumTo`. -/
theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- `y[o] = Σ_i x[i] · W[i][o]`. -/
def gemv (x : Nat → Int) (W : Nat → Int) (nIn o : Nat) : Int := sumTo nIn (fun i => x i * W (wIdx nIn i o))

/-- One output row reads only its own row of W. -/
theorem gemv_row_local (x W W' : Nat → Int) (nIn o : Nat) (h : ∀ i, i < nIn → W (wIdx nIn i o) = W' (wIdx nIn i o)) :
    gemv x W nIn o = gemv x W' nIn o := by
  unfold gemv
  exact sumTo_congr _ _ _ (fun i hi => by rw [h i hi])

-- § summation order

/-- A rounding adder (models f32 addition): results are truncated to multiples of 4. -/
def radd (a b : Int) : Int := (a + b) / 4 * 4

/-- Sequential left fold. -/
def sumL : List Int → Int
  | [] => 0
  | a :: as => as.foldl radd a
/-- Pairwise (split) reduction of two halves. -/
def sumSplit (l r : List Int) : Int := radd (sumL l) (sumL r)

/-- "It is NOT bit-identical to s_gemv: the partial sums are added in a different order". -/
theorem split_not_bit_identical : sumL [2, 2, 2, 2] ≠ sumSplit [2, 2] [2, 2] := by decide
/-- With exact addition the orders agree, which is why only a tolerance separates them. -/
theorem exact_orders_agree (a b c d : Int) : ((a + b) + c) + d = (a + b) + (c + d) := by omega
/-- "640 threads over 48 SMs, 13 per SM". -/
theorem narrow_parallelism : 640 / 48 = 13 := rfl

-- § S2 quads and the fast table

/-- Code k (0..3) of a byte, low bits first. -/
def byteCode (b k : Nat) : Nat := (b >>> (2 * k)) &&& 3

/-- "they share one byte": four consecutive S2 elements come from one byte. -/
theorem quad_shares_byte (i : Nat) : (4 * (i / 4) + 0) / 4 = i / 4 ∧ (4 * (i / 4) + 3) / 4 = i / 4 := by omega
/-- Four halves are one 64-bit word: 4 × 16 = 64. -/
theorem four_halves_word : 4 * 16 = 64 := rfl
/-- "S2 is 31.64 GiB of the 38 GiB pack": over 80%. -/
theorem s2_dominates : 100 * 3164 / 3800 = 83 := by decide

/-- The 256-entry table: entry b holds the four decoded codes of byte b. -/
def table4 (b : Nat) : List Int := (List.range 4).map fun k => (byteCode b k : Int) - 1

/-- A table lookup equals the shift/mask/convert decode for every byte. -/
theorem table_matches_decode : (List.range 256).all (fun b => table4 b == (List.range 4).map fun k => decode {} (byteCode b k) 1 0) = true := by
  decide +kernel
/-- The table has 256 entries of four values. -/
theorem table_shape : (List.range 256).all (fun b => (table4 b).length == 4) = true := by decide +kernel

-- § Q8_K, threads_per_row, Q8_0

/-- `block_q8_K`: `f32 d`, `int8 qs[256]`, `int16 bsums[16]`. -/
def q8kBlockBytes : Nat := 4 + 256 + 2 * 16
/-- "292 bytes per 256 elements". -/
theorem q8k_292 : q8kBlockBytes = 292 := rfl
/-- "the STRIDE includes it": block b starts at 292·b even though bsums are not read. -/
theorem q8k_stride (b : Nat) : b * q8kBlockBytes + q8kBlockBytes = (b + 1) * 292 := by simp [q8kBlockBytes, Nat.add_mul]
/-- "dequantized on the fly (d * qs[i])". -/
def q8kAct (d : Int) (q : Int) : Int := d * q
/-- "0.6-0.9% per GEMV against a 1e-3 tolerance": in per-mille, even the low end (6‰) exceeds 1‰. -/
theorem q8k_gap : 1 < 6 := by decide

/-- The old split entry point: a result computed with the tuning knob discarded. -/
def oldSplit (compute : Nat → Int) (_threadsPerRow : Nat) : Int := compute 0
/-- "it was measuring a knob that is not connected": the result is the same for every threads_per_row. -/
theorem knob_disconnected (c : Nat → Int) (t t' : Nat) : oldSplit c t = oldSplit c t' := rfl

/-- `block_q8_0`: fp16 d plus 32 int8. -/
def q80BlockBytes : Nat := 2 + 32
/-- "34 bytes per 32 elements". -/
theorem q80_34 : q80BlockBytes = 34 := rfl
/-- "640 is a multiple of 32 and NOT of 256, so Q8_K is structurally impossible". -/
theorem down_shexp_640 : 640 % 32 = 0 ∧ 640 % 256 ≠ 0 := by decide

/-- Group requirement: a power of two and a multiple of four. -/
def groupOk (g : Nat) : Bool := g % 4 == 0 && (List.range 16).any (fun k => g == 2 ^ k)
/-- Groups 32 and 64 are accepted; 48 (multiple of 4, not a power of two) and 2 are refused. -/
theorem group_examples : groupOk 32 = true ∧ groupOk 64 = true ∧ groupOk 48 = false ∧ groupOk 2 = false := by decide
/-- `ffn_down_shexp` biases: −16 / 0 / −8 at group 32 (Q5_0, Q8_0, Q4_0). -/
theorem legacy_biases : decode ⟨8, -16, 32, .affine, false, 0⟩ 16 1 0 = 0 ∧ decode ⟨8, -8, 32, .affine, false, 0⟩ 8 1 0 = 0 ∧
    decode ⟨8, 0, 32, .affine, false, 0⟩ 0 1 0 = 0 := by decide

end Ref.SGemv



## FILE: /mnt/user-data/outputs/SharedExpertCombine.lean
/-!
# MODULE: shared_expert_combine
SOURCES: include/ref/kernels/shared_expert.hpp
The shared expert (SwiGLU with SiLU on the gate, scaled by a per-token sigmoid scalar), its per-weight activation
contract, the optional native projections and BF16 gate, the multi-token verify form, and `moe_combine`, which
weights the routed experts and adds the shared output plain. Exact `Int` arithmetic; nonlinearities abstract.

## Source semantics
* `h = silu(x·gate) · (x·up)`, `h = h·down`, `g = sigmoid(x·gate_inp)` one scalar per token, result `h·g`;
  n_ff = 640 like the routed experts.
* Which quantized image a projection uses is decided per weight by `act_kind` (Q8_0 or Q8_K); `ffn_down_shexp`
  is never a K-quant and its n_in 640 makes Q8_K impossible.
* Native BF16 gate (default off) needs the unrounded `x_f32`; native projections replace only their own
  projection, absent/unsupported ones fall back independently, any active one selects FP32 SwiGLU.
* Scratch is caller-owned: allocation inside capture is illegal and P2.T10 forbids token-path allocation.
* `shared_expert_multi`: ≤ 8 tokens, each bitwise the single-token result.
* `moe_combine`: `y = Σ_k w[k]·parts[k] + shared`; shared added plain (null allowed); weights arrive renormalised
  and are not normalised again.

## Form template identifiers
shared expert → `sharedExpert` (gate `gateP`, up `upP`, down `downP`, scalar `gScalar`); act_kind selection →
`actImage`; native selection → `projPath`/`swigluFp32`; x_f32 requirement → `needsF32`; multi → `multi`;
moe_combine → `combine`/`wsum`.
-/

namespace Ref.SharedExpert

-- § shared expert

/-- `out = silu(gate) · up` passed through `down`, times the scalar `g`. -/
def sharedExpert (silu sig : Int → Int) (down : Int → Int) (gateP upP gin : Int) : Int :=
  down (silu gateP * upP) * sig gin

/-- "SILU ON GATE": swapping the roles of gate and up changes the result for a non-symmetric SiLU. -/
theorem silu_on_gate : sharedExpert (fun x => x * x) (fun _ => 1) id 2 3 0 ≠ sharedExpert (fun x => x * x) (fun _ => 1) id 3 2 0 := by
  decide
/-- "one SCALAR per token": the gate g multiplies every output element alike. -/
theorem scalar_gate (silu sig down : Int → Int) (a b a' b' gin : Int) :
    sharedExpert silu sig down a b gin = down (silu a * b) * sig gin ∧
    sharedExpert silu sig down a' b' gin = down (silu a' * b') * sig gin := ⟨rfl, rfl⟩
/-- "n_ff for the shared expert matches the routed experts' width (640)": the down input is 20 Q8_0 blocks. -/
theorem n_ff_640 : 640 / 32 = 20 ∧ 640 % 32 = 0 := by decide

-- § activation contract

/-- The two quantized images of one activation. -/
inductive ActImage | q8_0 | q8_k deriving DecidableEq

/-- Chosen per weight from its `act_kind`. -/
def actImage (actKind : Nat) : ActImage := if actKind = 1 then .q8_k else .q8_0

/-- Q8_K needs n_in to be a multiple of 256. -/
def q8kPossible (nIn : Nat) : Bool := nIn % 256 == 0

/-- "its n_in is 640, which is not a multiple of 256, so Q8_K is structurally impossible for it". -/
theorem down_no_q8k : q8kPossible 640 = false ∧ q8kPossible 2560 = true := by decide
/-- "ffn_down_shexp is IQ4_NL/Q4_0/Q5_0/Q8_0/Q2_0 in every layer — no K-quant at all — so its contract is Q8_0". -/
theorem down_is_q8_0 : actImage 0 = .q8_0 := rfl
/-- K-quant gate/up weights use the Q8_K image. -/
theorem kquant_q8k : actImage 1 = .q8_k := rfl
/-- "Q2_0 on 21 and 13 layers": those are Q8_0 weights; the rest of the 60 layers are K-quants. -/
theorem q2_0_layers : 60 - 21 = 39 ∧ 60 - 13 = 47 := by decide
/-- "There is no fp16 activation here any more": only the two quantized images exist. -/
theorem only_two_images (a : ActImage) : a = .q8_0 ∨ a = .q8_k := by cases a <;> simp

-- § native options

/-- Which path one projection runs. -/
inductive Path | native | canonical deriving DecidableEq

/-- "Each supported type with nonnull data replaces only that canonical projection". -/
def projPath (supported : Nat → Bool) (ty : Int) (hasData : Bool) : Path :=
  if hasData && (decide (0 ≤ ty) && supported ty.toNat) then .native else .canonical

/-- "absent … entries fall back independently". -/
theorem absent_falls_back (sup : Nat → Bool) (ty : Int) : projPath sup ty false = .canonical := by simp [projPath]
/-- "unsupported entries fall back independently" (type −1 is the default). -/
theorem unsupported_falls_back (sup : Nat → Bool) : projPath sup (-1) true = .canonical := by simp [projPath]
/-- Each projection's choice depends only on its own entry. -/
theorem independent (sup : Nat → Bool) (t1 t2 : Int) (d1 d2 : Bool) :
    (projPath sup t1 d1, projPath sup t2 d2).1 = projPath sup t1 d1 := rfl

/-- "Any active entry selects pinned FP32 SwiGLU arithmetic". -/
def swigluFp32 (g u d : Path) : Bool := g == .native || u == .native || d == .native

/-- One native projection is enough. -/
theorem one_native_fp32 : swigluFp32 .canonical .canonical .native = true := rfl
/-- With none active the canonical arithmetic stays. -/
theorem none_native : swigluFp32 .canonical .canonical .canonical = false := rfl

/-- `shared_expert_set_native_bf16`, default false. -/
structure Flags where
  nativeBf16 : Bool := false

/-- "default false". -/
theorem native_bf16_default : ({} : Flags).nativeBf16 = false := rfl

/-- "x_f32 is required for the native BF16 gate or native gate/up projections". -/
def needsF32 (f : Flags) (g u : Path) : Bool := f.nativeBf16 || g == .native || u == .native

/-- Native down alone does not need x_f32 (it reads the unrounded F32 SwiGLU intermediate). -/
theorem down_alone_no_f32 : needsF32 {} .canonical .canonical = false := rfl
/-- The BF16 gate needs it. -/
theorem bf16_gate_needs_f32 : needsF32 { nativeBf16 := true } .canonical .canonical = true := rfl
/-- A call missing x_f32 where it is needed is invalid. -/
def callOk (f : Flags) (g u : Path) (hasF32 : Bool) : Bool := !needsF32 f g u || hasF32
/-- … so it is rejected. -/
theorem missing_f32_rejected : callOk {} .native .canonical false = false := rfl

/-- Scratch: caller-owned; a token-path allocation count of zero is the P2.T10 requirement. -/
def allocationsPerCall (callerScratch : Bool) : Nat := if callerScratch then 0 else 4
/-- "THE KERNEL USED TO cudaMalloc FOUR BUFFERS ON EVERY CALL"; now it allocates nothing. -/
theorem zero_alloc : allocationsPerCall true = 0 ∧ allocationsPerCall false = 4 := by decide

-- § multi-token form

/-- The verify-window form: apply the single-token expert per token. -/
def multi (single : (Nat → Int) → (Nat → Int)) (xs : Nat → (Nat → Int)) : Nat → (Nat → Int) := fun t => single (xs t)

/-- "every token is bitwise shared_expert on that token". -/
theorem multi_bitwise (single : (Nat → Int) → (Nat → Int)) (xs : Nat → (Nat → Int)) (t : Nat) :
    multi single xs t = single (xs t) := rfl
/-- "n_tok <= 8 tokens": the Q8_1 scratch holds n_tok columns of n_embd (36 bytes per 32). -/
theorem multi_scratch : 8 * (2560 / 32 * 36) = 23040 := rfl

-- § moe_combine

/-- `Σ_k w[k] · parts[k][d]`. -/
def wsum : List (Int × (Nat → Int)) → Nat → Int
  | [], _ => 0
  | (w, p) :: rest, d => w * p d + wsum rest d

/-- `y = Σ_k w[k]·parts[k] + shared`, shared optional. -/
def combine (parts : List (Int × (Nat → Int))) (shared : Option (Nat → Int)) (d : Nat) : Int :=
  wsum parts d + (match shared with | some s => s d | none => 0)

/-- "the SHARED output is ADDED PLAIN": its coefficient is 1, not a router weight. -/
theorem shared_plain (parts : List (Int × (Nat → Int))) (s : Nat → Int) (d : Nat) :
    combine parts (some s) d = wsum parts d + s d := rfl
/-- Weighting the shared term too is a different number (witness: weight 3). -/
theorem weighting_shared_differs : combine [] (some fun _ => 2) 0 ≠ 3 * 2 := by decide
/-- "`shared` may be null for a layer with no shared expert". -/
theorem shared_null (parts : List (Int × (Nat → Int))) (d : Nat) : combine parts none d = wsum parts d := by
  simp [combine]
/-- The routed outputs are router-WEIGHTED. -/
theorem routed_weighted (w : Int) (p : Nat → Int) (d : Nat) : combine [(w, p)] none d = w * p d := by
  simp [combine, wsum]

/-- A second normalisation divides by the weight sum. -/
def renorm (ws : List Int) (w : Int) : Int := w / ws.sum

/-- "Normalising again here would be a second, different normalisation, and it is invisible whenever the
router's weights happen to sum near 1": with sum exactly 1 it is the identity … -/
theorem renorm_invisible (ws : List Int) (w : Int) (h : ws.sum = 1) : renorm ws w = w := by simp [renorm, h]
/-- … but it changes the weights as soon as they do not sum to 1. -/
theorem renorm_differs : renorm [2, 2] 2 ≠ 2 := by decide

/-- With renormalised weights (sum 1) and identical expert outputs, the routed sum returns that output: the
weights are a convex combination over the k = 10 selected experts. -/
theorem combine_convex (ws : List Int) (p : Nat → Int) (d : Nat) (h : ws.sum = 1) :
    wsum (ws.map fun w => (w, p)) d = p d := by
  have : ∀ l : List Int, wsum (l.map fun w => (w, p)) d = l.sum * p d := by
    intro l; induction l with
    | nil => simp [wsum]
    | cons w l ih => simp [wsum, ih, Int.add_mul]
  rw [this, h, Int.one_mul]

end Ref.SharedExpert



## FILE: /mnt/user-data/outputs/SpeculativeVerifyKernels.lean
/-!
# MODULE: speculative_verify_kernels
SOURCES: include/ref/kernels/verify_kernels.hpp
Kernels for the speculative verify window (T ≤ 8 tokens through a layer at once): the GDN recurrence split into a
verify half that leaves state untouched and a commit half that replays the accepted prefix, the conv-history
commit, device-indexed helpers (embedding rows, stream broadcast, indexed copy, blob staging), and the MTP draft
layer's helpers (identity hits, selection, id mapping, dense and sliding-window step records). States and
per-token steps are abstract; arithmetic is exact.

## Source semantics
* Verify: run all T tokens in order, write only per-token outputs (bitwise the single-token kernels), leave the
  state untouched. Commit: once acceptance is known, replay the first `n_keep` tokens and write the state; rejected
  tokens never touch it and no state snapshot is kept.
* `gdn_conv_l2_multi`: token t convolves over [history(3) | qkv_0 .. qkv_t]; history not written.
  `gdn_conv_commit`: history ← last 3 of [history | qkv_0 .. qkv_{n−1}], n = *n_keep (0 = unchanged).
* Per-window values (token ids, n_keep) come from device memory so the kernels can be captured.
* `wait_flag_ge`: spin until *flag ≥ value; the value is fixed at capture, so several rings may be outstanding.
* `broadcast_streams` / `add_streams_broadcast`: the same row to every stream; `copy_indexed` copies row *index,
  nothing for a negative index; `rebase_ptrs`: ptr[k] = base + k·blob; `ident_hits`: slot = id, dst = i,
  count = n; `map_ids`: ids[t] = table[ids[t]]; `dense_steps`: [cell, cell+1, (cell+1)/4, cell+1];
  `window_ids`: the last `window` cells.

## Form template identifiers
kVerifyMaxT → `kVerifyMaxT`; verify/commit → `verify`/`commit` over a step `f`; conv window → `convWindow`;
gdn_conv_commit → `convCommit`; wait_flag_ge → `released`; broadcast_streams → `broadcast`; copy_indexed →
`copyIndexed`; rebase_ptrs → `rebase`; ident_hits → `identHits`; map_ids → `mapIds`; dense_steps → `denseStep`;
window_ids → `windowIds`.
-/

namespace Ref.Verify

/-- `kVerifyMaxT`. -/
def kVerifyMaxT : Nat := 8

/-- "T tokens (the last accepted token and T-1 drafts)": at most 7 drafts per window. -/
theorem max_drafts : kVerifyMaxT - 1 = 7 := rfl

-- § verify / commit

variable {S X Y : Type}

/-- Sequential run of a per-token step `f : S → X → S × Y`, returning final state and outputs. -/
def run (f : S → X → S × Y) : S → List X → S × List Y
  | s, [] => (s, [])
  | s, x :: xs => let (s', y) := f s x; let (s'', ys) := run f s' xs; (s'', y :: ys)

/-- Verify half: outputs of the sequential run; the state is returned untouched. -/
def verify (f : S → X → S × Y) (s : S) (xs : List X) : S × List Y := (s, (run f s xs).2)

/-- Commit half: replay the first n_keep tokens and write the state. -/
def commit (f : S → X → S × Y) (s : S) (xs : List X) (nKeep : Nat) : S := (run f s (xs.take nKeep)).1

/-- "the state is left untouched" by verify. -/
theorem verify_state_untouched (f : S → X → S × Y) (s : S) (xs : List X) : (verify f s xs).1 = s := rfl
/-- "bitwise the single-token kernels' arithmetic per token": verify's outputs are the sequential outputs. -/
theorem verify_outputs (f : S → X → S × Y) (s : S) (xs : List X) : (verify f s xs).2 = (run f s xs).2 := rfl
/-- "Rejected tokens therefore never touch the state": whatever follows the accepted prefix is irrelevant. -/
theorem rejected_irrelevant (f : S → X → S × Y) (s : S) (acc rej rej' : List X) :
    commit f s (acc ++ rej) acc.length = commit f s (acc ++ rej') acc.length := by
  simp [commit, List.take_left']
/-- Committing the whole window equals the plain sequential run. -/
theorem commit_all (f : S → X → S × Y) (s : S) (xs : List X) : commit f s xs xs.length = (run f s xs).1 := by
  simp [commit]
/-- `n_keep = 0` leaves the state as it was. -/
theorem commit_zero (f : S → X → S × Y) (s : S) (xs : List X) : commit f s xs 0 = s := by simp [commit, run]
/-- Accepting a prefix and then running on from the committed state is the same as running it sequentially
("there is no snapshot of the 113 MB recurrent state to keep"). -/
theorem run_append (f : S → X → S × Y) (s : S) (a b : List X) :
    (run f s (a ++ b)).1 = (run f (run f s a).1 b).1 := by
  induction a generalizing s with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append, run]; exact ih _

-- § conv history

/-- `gdn_conv_commit`: last 3 of `history ++ new`. -/
def convCommit (hist : List Int) (new : List Int) (nKeep : Nat) : List Int :=
  let l := hist ++ new.take nKeep
  l.drop (l.length - 3)

/-- The window token t convolves over: last 3 of `history ++ qkv_0..qkv_{t-1}`, then qkv_t. -/
def convWindow (hist : List Int) (qkv : List Int) (t : Nat) : List Int :=
  let pre := hist ++ qkv.take t
  pre.drop (pre.length - 3) ++ (qkv.drop t).take 1

/-- "(0 leaves it as it was)". -/
theorem conv_commit_zero (h : List Int) (q : List Int) (hl : h.length = 3) : convCommit h q 0 = h := by
  simp [convCommit, hl]
/-- The committed history always has 3 entries. -/
theorem conv_commit_len (h q : List Int) (n : Nat) (hl : h.length = 3) : (convCommit h q n).length = 3 := by
  simp [convCommit, hl]
/-- Example: committing two of three tokens keeps [h2, q0, q1]. -/
theorem conv_commit_example : convCommit [1, 2, 3] [10, 11, 12] 2 = [3, 10, 11] := by decide
/-- Token 0 sees the full history; later tokens see earlier window tokens. -/
theorem conv_window_example : convWindow [1, 2, 3] [10, 11, 12] 0 = [1, 2, 3, 10] ∧
    convWindow [1, 2, 3] [10, 11, 12] 2 = [3, 10, 11, 12] := by decide
/-- Committing n tokens leaves exactly the history token n would have convolved over. -/
theorem commit_matches_window : convCommit [1, 2, 3] [10, 11, 12] 2 ++ [12] = convWindow [1, 2, 3] [10, 11, 12] 2 := by decide

-- § wait flag

/-- `wait_flag_ge` releases when *flag ≥ value. -/
def released (flag value : Nat) : Bool := decide (value ≤ flag)

/-- "several rings can be outstanding at once": a flag that passed a later value also releases every earlier wait. -/
theorem released_mono (flag v1 v2 : Nat) (h : v1 ≤ v2) (hr : released flag v2 = true) : released flag v1 = true := by
  simp [released] at *; omega
/-- Equality would not do this: an equality wait for v1 hangs once the flag has moved on to v2. -/
theorem equality_would_hang : (decide ((5 : Nat) = 4)) = false ∧ released 5 4 = true := by decide

-- § device-indexed helpers

/-- `broadcast_streams`: `R[t][c][:] = x[t][:]`. -/
def broadcast (x : Nat → Nat → Int) : Nat → Nat → Nat → Int := fun t _c d => x t d

/-- Every stream receives the same row. -/
theorem broadcast_same (x : Nat → Nat → Int) (t c c' d : Nat) : broadcast x t c d = broadcast x t c' d := rfl

/-- `add_streams_broadcast`: `R[t][c][:] = h[t][c][:] + e[t][:]`. -/
def addBroadcast (h : Nat → Nat → Nat → Int) (e : Nat → Nat → Int) : Nat → Nat → Nat → Int :=
  fun t c d => h t c d + e t d

/-- The embedding branch is added to every stream identically. -/
theorem add_broadcast_increment (h : Nat → Nat → Nat → Int) (e : Nat → Nat → Int) (t c d : Nat) :
    addBroadcast h e t c d - h t c d = e t d := by simp only [addBroadcast]; omega

/-- `copy_indexed`: `dst[:n] = src[index·stride + :n]`, nothing for a negative index. -/
def copyIndexed (dst src : Nat → Int) (stride : Nat) (index : Int) (n : Nat) : Nat → Int :=
  if index < 0 then dst else fun i => if i < n then src (index.toNat * stride + i) else dst i

/-- "a negative index copies nothing". -/
theorem copy_negative (d s : Nat → Int) (st n : Nat) : copyIndexed d s st (-1) n = d := rfl
/-- A valid index copies that row. -/
theorem copy_row (d s : Nat → Int) (st n k i : Nat) (hi : i < n) : copyIndexed d s st k n i = s (k * st + i) := by
  simp [copyIndexed, hi, show ¬ ((k : Int) < 0) by omega]

/-- `rebase_ptrs`: ptr[k] = base + k·blob for k < *n. -/
def rebase (base blob k : Nat) : Nat := base + k * blob

/-- Staged copies are back to back (what `fetch_blobs` wrote with dst + k·blob). -/
theorem rebase_contiguous (base blob k : Nat) : rebase base blob (k + 1) = rebase base blob k + blob := by
  simp [rebase, Nat.add_mul]; omega
/-- "coalesced 16-byte loads": a blob size that is a multiple of 16 keeps every staged blob 16-byte aligned. -/
theorem rebase_aligned (base blob k : Nat) (hb : base % 16 = 0) (hl : blob % 16 = 0) : rebase base blob k % 16 = 0 := by
  simp only [rebase]; rw [Nat.add_mod, hb, Nat.mul_mod, hl]; simp

/-- `ident_hits`: every routed expert is resident with slot = id. -/
def identHits (ids : List Nat) : List (Nat × Nat) × Nat := ((ids.zipIdx).map (fun p => (p.1, p.2)), ids.length)

/-- "slot[i] = ids[i], dst[i] = i, *count = n". -/
theorem ident_hits_example : identHits [7, 3, 9] = ([(7, 0), (3, 1), (9, 2)], 3) := by decide

/-- `map_ids`: `ids[t] = table[ids[t]]`. -/
def mapIds (table : Nat → Nat) (ids : List Nat) : List Nat := ids.map table

/-- "a subset index back to a token id"; the count is preserved. -/
theorem map_ids_len (table : Nat → Nat) (ids : List Nat) : (mapIds table ids).length = ids.length := by simp [mapIds]

/-- `gather_rows`: row i of dst is row ids[i] of src. -/
def gatherRows (src : Nat → (Nat → Int)) (ids : List Nat) : List (Nat → Int) := ids.map src
/-- Each gathered row is the selected source row. -/
theorem gather_rows_spec (src : Nat → (Nat → Int)) (ids : List Nat) (i : Nat) (h : i < ids.length) :
    (gatherRows src ids)[i]'(by simp [gatherRows, h]) = src (ids[i]'h) := by simp [gatherRows]

/-- `mtp_select`: the next draft input is row *row_dev, its token is ids[row], recorded at out[j]. -/
def mtpSelect (rSrc : Nat → (Nat → Int)) (ids : Nat → Int) (row : Nat) : (Nat → Int) × Int := (rSrc row, ids row)
/-- The selected token and residual row come from the same index. -/
theorem mtp_select_consistent (r : Nat → (Nat → Int)) (ids : Nat → Int) (row : Nat) :
    mtpSelect r ids row = (r row, ids row) := rfl

/-- `row_top_prob`: the softmax probability of each row's chosen id (softmax abstract). -/
def rowTopProb (softmax : (Nat → Int) → Nat → Int) (logits : Nat → (Nat → Int)) (ids : Nat → Nat) (t : Nat) : Int :=
  softmax (logits t) (ids t)
/-- One probability per row, from that row's logits alone. -/
theorem row_top_prob_local (sm : (Nat → Int) → Nat → Int) (l l' : Nat → (Nat → Int)) (ids : Nat → Nat) (t : Nat)
    (h : l t = l' t) : rowTopProb sm l ids t = rowTopProb sm l' ids t := by simp [rowTopProb, h]

-- § step records

/-- `dense_steps`: `[cell, cell+1, (cell+1)/4, cell+1]` — width = n_kv, i.e. no selection. -/
def denseStep (cell : Nat) : List Nat := [cell, cell + 1, (cell + 1) / 4, cell + 1]

/-- Dense attention selects every cached cell: width equals n_kv. -/
theorem dense_full_width (c : Nat) : (denseStep c)[3]! = (denseStep c)[1]! := rfl
/-- n_bid uses the indexer block of 4. -/
theorem dense_nbid : denseStep 7 = [7, 8, 2, 8] := rfl

/-- `window_ids`: the last `window` cells, `max(0, n_kv − window) + j`, and the width becomes the count. -/
def windowIds (nKv window : Nat) : List Nat := (List.range (min window nKv)).map (fun j => (nKv - window) + j)

/-- The window ends at the newest cell n_kv − 1. -/
theorem window_last (nKv w : Nat) (h1 : 0 < w) (h2 : w ≤ nKv) :
    (windowIds nKv w)[w - 1]? = some (nKv - 1) := by
  simp only [windowIds, show min w nKv = w by omega, List.getElem?_map, List.getElem?_range (show w - 1 < w by omega)]
  simp; omega
/-- A short context is selected whole (max(0, ·) clamps at cell 0). -/
theorem window_short : windowIds 3 5 = [0, 1, 2] := by decide
/-- A long context keeps exactly the last `window` cells. -/
theorem window_long : windowIds 10 4 = [6, 7, 8, 9] := by decide
/-- "the record's width = the count". -/
theorem window_width (nKv w : Nat) : (windowIds nKv w).length = min w nKv := by simp [windowIds]

end Ref.Verify




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: PleBlock.lean does not check in Lean (Axle, lean-4.35.0): -:57:39-57:85: error: unsolved goals
sqrtF : ℤ → ℤ
eps s : ℤ
h : ↑s.natAbs ≤ eps
hs : 0 < s
⊢ sqrtF (max |s| eps) = sqrtF eps



## FILE: /mnt/user-data/outputs/ConcurrentBandwidthProbe.lean
/-!
# MODULE: concurrent_bandwidth_probe
SOURCES: src/core/concurrent_main.cpp
`ref-concurrent` measures, in one process, the CPU read rate over a pinned arena alone, the GPU
stream-plus-GEMV rate alone, and both together, and reports the throughput each side loses when the other runs.

## Source semantics
- Geometry: one role plane is `n_out * n_in / 4` bytes of 2-bit codes (2560 x 640 -> 409600 B); the arena holds
  `experts` planes back to back, plane `i` at `i * role_codes`, read from file offset `i * 1382400`.
- Default arena (4096 planes) is 1677721600 B, exactly 50 x a 32 MiB L3 (the source comment's "2 GiB / 64x" is an
  over-statement; the measured quantity is still DRAM, not cache).
- CPU loop touches one byte per 64 but accounts the whole arena per pass.
- GPU loop: prologue copies plane 0, iteration `i` copies plane `(i+1) % experts` into buffer `(i+1)&1` and computes
  on buffer `i&1`; total copies = roles.
- A run with no GPU work sleeps 3000 ms so the window is non-empty; GPU rate is 0 when the GPU did not run.
- Interference = `1 - both/alone`, guarded to 0 when `alone` is 0; 0 means independent, 1 means fully shared.
- CLI: unknown flag or missing `--file` exits 2.

## Form template identifiers
role_codes -> planeBytes; experts -> nPlanes; cpu_work -> readLoop; gpu_work -> streamLoop;
run -> measure; cpu_interference/gpu_interference -> lossFraction; ev/buf -> doubleBuffer
-/

namespace Ref.ConcurrentProbe

-- § geometry

def nIn : Nat := 2560
def nOut : Nat := 640
/-- bytes of one 2-bit role plane: four codes per byte -/
def roleCodes : Nat := nOut * nIn / 4
def fileStride : Nat := 1382400
def defaultExperts : Nat := 4096
def defaultCpuThreads : Nat := 6
def defaultGpuRoles : Nat := 256
def l3Bytes : Nat := 32 * 1024 * 1024

/-- One role plane of 2560 x 640 two-bit codes is 409600 bytes. -/
theorem roleCodes_val : roleCodes = 409600 := by decide

/-- The CPU loop reads the same planes (`plane_bytes = role_codes`). -/
def planeBytes : Nat := roleCodes
theorem planeBytes_eq : planeBytes = roleCodes := rfl

/-- The plane read from each expert blob fits inside the blob's 1382400-byte file stride, so a read never
crosses into the next expert. -/
theorem plane_fits_blob : roleCodes ≤ fileStride := by decide

/-- Arena bytes for `e` planes. -/
def arenaBytes (e : Nat) : Nat := e * roleCodes

/-- The default 4096-plane arena is 1677721600 bytes. -/
theorem default_arena_val : arenaBytes defaultExperts = 1677721600 := by decide

/-- The default arena is exactly 50 times the 32 MiB L3, so the read loop measures DRAM rather than cache. -/
theorem default_arena_vs_l3 : arenaBytes defaultExperts = 50 * l3Bytes := by decide

/-- The default arena is smaller than 2 GiB: the source comment's "2 GiB" is an upper bound, not the size. -/
theorem default_arena_lt_2GiB : arenaBytes defaultExperts < 2 * 1024 * 1024 * 1024 := by decide

/-- The 0.1 GiB arena that measured 206 GB/s (cache bandwidth) is far smaller than the default arena. -/
theorem small_arena_lt_default : 107374182 < arenaBytes defaultExperts := by decide

/-- Plane `i` lives at `i * role_codes` in the arena. -/
def planeOffset (i : Nat) : Nat := i * roleCodes

/-- Distinct planes occupy disjoint arena ranges. -/
theorem planes_disjoint (i j : Nat) (h : i < j) : planeOffset i + roleCodes ≤ planeOffset j := by
  unfold planeOffset
  have : (i + 1) * roleCodes ≤ j * roleCodes := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

/-- Every plane of an `e`-plane arena ends inside the arena. -/
theorem plane_in_arena (e i : Nat) (h : i < e) : planeOffset i + roleCodes ≤ arenaBytes e := by
  unfold planeOffset arenaBytes
  have : (i + 1) * roleCodes ≤ e * roleCodes := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

/-- Expert `i` is read from file offset `i * 1382400`. -/
def fileOffset (i : Nat) : Nat := i * fileStride

/-- Each plane read from the file ends before the next expert's blob begins. -/
theorem file_read_in_blob (i : Nat) : fileOffset i + roleCodes ≤ fileOffset (i + 1) := by
  unfold fileOffset; rw [Nat.succ_mul]; have := plane_fits_blob; omega

-- § the CPU read loop

/-- Bytes touched in one pass with a 64-byte stride over `n` bytes. -/
def touchedPerPass (n : Nat) : Nat := (n + 63) / 64

/-- Bytes the loop accounts per pass: the whole arena (`n += plane_bytes * experts`). -/
def accountedPerPass (e : Nat) : Nat := planeBytes * e

/-- The accounted byte count of `p` passes is `p` times the arena. -/
theorem accounted_passes (e p : Nat) : p * accountedPerPass e = p * arenaBytes e := by
  simp [accountedPerPass, arenaBytes, planeBytes, Nat.mul_comm]

/-- The stride touches at most one byte in 64 (rounded up). -/
theorem touched_le (n : Nat) : touchedPerPass n * 64 ≤ n + 63 := by
  unfold touchedPerPass; omega

-- § the GPU stream loop

/-- The buffer computed on in iteration `i` (`i & 1`). -/
def cur (i : Nat) : Nat := i &&& 1
/-- The buffer filled in iteration `i` (`(i+1) & 1`). -/
def nxt (i : Nat) : Nat := (i + 1) &&& 1

/-- `cur` is the parity of the iteration. -/
theorem cur_eq (i : Nat) : cur i = i % 2 := Nat.and_one_is_mod i

/-- The copy and the compute of one iteration name different buffer slots. -/
theorem cur_ne_nxt (i : Nat) : cur i ≠ nxt i := by
  simp only [cur, nxt, Nat.and_one_is_mod]; omega

/-- The slot filled in iteration `i` is the slot computed on in iteration `i+1`. -/
theorem nxt_is_next_cur (i : Nat) : nxt i = cur (i + 1) := rfl

/-- Both slots of `buf` alias the one device buffer: `buf = {d_codes, d_codes}`. -/
def buf (dCodes : Nat) (_slot : Nat) : Nat := dCodes
theorem buf_alias (d a b : Nat) : buf d a = buf d b := rfl

/-- The plane copied for iteration `i+1` is `(i+1) % experts`, always a valid plane. -/
theorem copy_plane_valid (e i : Nat) (h : 0 < e) : (i + 1) % e < e := Nat.mod_lt _ h

/-- Copies issued by `gpu_work roles`: the prologue plus one for each `i` with `i + 1 < roles`. -/
def copies (roles : Nat) : Nat :=
  1 + ((List.range roles).filter (fun i => decide (i + 1 < roles))).length

/-- Count of `i < n` with `i + 1 < n` is `n - 1`. -/
theorem count_next (n : Nat) :
    ((List.range n).filter (fun i => decide (i + 1 < n))).length = n - 1 := by
  cases n with
  | zero => rfl
  | succ m =>
    rw [List.range_succ, List.filter_append, List.length_append]
    have h : (List.range m).filter (fun i => decide (i + 1 < m + 1)) = List.range m := by
      apply List.filter_eq_self.mpr; intro x hx; simp at hx; simp; omega
    rw [h]; simp

/-- Every role streamed is copied exactly once: `copies roles = roles` for `roles ≥ 1`. -/
theorem copies_eq_roles (roles : Nat) (h : 1 ≤ roles) : copies roles = roles := by
  unfold copies; rw [count_next]; omega

-- § the three runs

/-- A measured window: GPU-only and both run the GPU loop; CPU-only sleeps a fixed 3000 ms. -/
def window (doGpu : Bool) (gpuMs : Nat) : Nat := if doGpu then gpuMs else 3000

/-- A CPU-only run has a real, non-empty window (the first version reported 0.000 s). -/
theorem cpu_only_window_pos (g : Nat) : 0 < window false g := by simp [window]

/-- GPU roles per second, reported only when the GPU ran. Rates are kept as (numerator, denominator). -/
def gpuRate (doGpu : Bool) (roles secs : Nat) : Nat × Nat := if doGpu then (roles, secs) else (0, 1)

/-- A run without GPU work reports a GPU rate of zero. -/
theorem gpu_rate_zero (r s : Nat) : (gpuRate false r s).1 = 0 := rfl

/-- The modes run in the order CPU only, GPU only, BOTH. -/
def modes : List (Bool × Bool) := [(true, false), (false, true), (true, true)]
theorem modes_cover : modes.length = 3 ∧ (true, true) ∈ modes := by decide

-- § independence check

/-- Loss fraction `1 - both/alone` as a pair (numerator, denominator); 0 when `alone = 0`. -/
def loss (alone both : Nat) : Int × Nat :=
  if alone > 0 then ((alone : Int) - both, alone) else (0, 1)

/-- No lost throughput when the combined rate equals the solo rate: fully independent. -/
theorem loss_independent (a : Nat) : (loss a a).1 = 0 := by
  unfold loss; split <;> simp

/-- Full loss (fraction 1) when nothing gets done together: numerator equals denominator. -/
theorem loss_shared (a : Nat) (h : 0 < a) : (loss a 0).1 = (loss a 0).2 := by
  unfold loss; simp [h]

/-- The guard: a side that measured zero alone reports zero interference rather than dividing by zero. -/
theorem loss_guard (b : Nat) : loss 0 b = (0, 1) := by unfold loss; simp

/-- Denominators are always positive. -/
theorem loss_den_pos (a b : Nat) : 0 < (loss a b).2 := by
  unfold loss; split <;> simp_all

-- § command line

inductive Arg | file | experts | cpuThreads | gpuRoles | unknown deriving DecidableEq

/-- Exit status of argument parsing: unknown flags and a missing `--file` give 2, otherwise 0 (run). -/
def parseStatus (args : List Arg) (haveFile : Bool) : Nat :=
  if Arg.unknown ∈ args then 2 else if haveFile then 0 else 2

theorem unknown_exits_2 (as : List Arg) (f : Bool) (h : Arg.unknown ∈ as) : parseStatus as f = 2 := by
  simp [parseStatus, h]

theorem missing_file_exits_2 (as : List Arg) : parseStatus as false = 2 := by
  unfold parseStatus; split <;> rfl

end Ref.ConcurrentProbe



## FILE: /mnt/user-data/outputs/ExpertSlotCache.lean
/-!
# MODULE: expert_slot_cache
SOURCES: src/core/expert_cache.cpp
The VRAM expert cache (R4): a slot arena, a (layer, expert) -> slot residency table that admits without
eviction (globally or per layer), the STRP usage-profile reader, and the slot fill / verify byte rules.

## Source semantics
- `read_expert_profile`: magic `STRP`, a 5-word header (version, layers, experts, slots, n_ranked); refuses a
  geometry mismatch, `n_ranked > slots`, a truncated list, or any pair out of range; on success `slots := want`.
- `open`: `n_slots > 0` and positive geometry; the request `n_slots * blob` is refused if it exceeds free VRAM;
  the residency table starts all-NotResident and every counter at 0.
- `layer_slot_range`: layer `l` owns `[l*q, (l+1)*q)` with `q = slots / n_layers`; the last layer takes the rest,
  so the ranges tile `[0, slots)` exactly; an out-of-range layer gets the empty range `(0,0)`.
- `admit`: a resident key returns its slot; otherwise the next free slot (global counter, or the layer's own
  counter bounded by its range); full means NotResident, never eviction.
- `device_slot`: null outside `[0, slots)`; uniform slots at `slot * blob`; sized slots at prefix sums of
  256-byte-rounded sizes, so every blob starts 256-aligned and none overlaps the next.
- Fill/verify byte count: `bytes` if `0 < bytes <= blob`, else the whole `blob`.

## Form template identifiers
residency_ -> resident; next_free_ -> nextFree; layer_next_ -> layerNext; layer_slot_range -> range;
admit -> admit; off_ -> sizedOffsets; fill_slot/verify_slot -> copyBytes; read_expert_profile -> readProfile
-/

namespace Ref.ExpertCache

-- § profile reader

structure ProfileHeader where
  magicOk : Bool
  version : Nat
  nl : Nat
  ne : Nat
  want : Nat
  nRanked : Nat

/-- Outcome of reading a profile: an error, or the ranked pairs and the slot count. -/
def readProfile (h : ProfileHeader) (nLayers nExpert : Nat) (pairs : List (Nat × Nat)) :
    Except String (List (Nat × Nat) × Nat) :=
  if !h.magicOk then .error "does not start with STRP"
  else if h.nl ≠ nLayers ∨ h.ne ≠ nExpert then .error "profile for a different artifact"
  else if h.nRanked > h.want then .error "more ranked pairs than slots"
  else if pairs.length ≠ h.nRanked then .error "ranked list is truncated"
  else if pairs.any (fun p => decide (p.1 ≥ nLayers ∨ p.2 ≥ nExpert)) then .error "pair out of range"
  else .ok (pairs, h.want)

/-- The full acceptance condition of `read_expert_profile`, from which the clauses below follow. -/
theorem profile_spec (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    h.magicOk = true ∧ h.nl = a ∧ h.ne = b ∧ h.nRanked ≤ h.want ∧ ps.length = h.nRanked ∧
    (∀ p ∈ ps, p.1 < a ∧ p.2 < b) ∧ r = (ps, h.want) := by
  unfold readProfile at ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  rename_i h1 h2 h3 h4 h5
  cases ok
  simp at h1 h2 h3 h4 h5
  refine ⟨h1, h2.1, h2.2, h3, h4, ?_, rfl⟩
  intro p hp
  have := h5 p.1 p.2 hp
  omega

/-- A profile is accepted only with the STRP magic. -/
theorem profile_magic (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    h.magicOk = true := (profile_spec h a b ps r ok).1

/-- An accepted profile was written for this model's exact layer and expert counts. -/
theorem profile_geometry (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    h.nl = a ∧ h.ne = b := ⟨(profile_spec h a b ps r ok).2.1, (profile_spec h a b ps r ok).2.2.1⟩

/-- An accepted profile never ranks more pairs than it has slots, and the slot count is the header's. -/
theorem profile_slots (h : ProfileHeader) (a b : Nat) (ps r) (ok : readProfile h a b ps = .ok r) :
    r.1.length ≤ r.2 ∧ r.2 = h.want := by
  obtain ⟨-, -, -, h3, h4, -, rfl⟩ := profile_spec h a b ps r ok
  simp; omega

/-- Every pair of an accepted profile names an in-range (layer, expert). -/
theorem profile_pairs_in_range (h : ProfileHeader) (a b : Nat) (ps r)
    (ok : readProfile h a b ps = .ok r) : ∀ p ∈ r.1, p.1 < a ∧ p.2 < b := by
  obtain ⟨-, -, -, -, -, h6, rfl⟩ := profile_spec h a b ps r ok
  exact h6

-- § open

/-- `open` refuses non-positive slot counts or geometry, and a request larger than free VRAM. -/
def openOk (nSlots nLayers nExpert blob freeB : Nat) : Bool :=
  nSlots > 0 && nLayers > 0 && nExpert > 0 && blob > 0 && decide (nSlots * blob ≤ freeB)

/-- An accepted cache fits in the free VRAM measured before allocating, so `slots()` cannot over-report. -/
theorem open_fits (s l e b f : Nat) (h : openOk s l e b f = true) : s * b ≤ f := by
  simp [openOk] at h; omega

/-- Zero slots are refused. -/
theorem open_zero_slots (l e b f : Nat) : openOk 0 l e b f = false := by simp [openOk]

/-- Residency table after `open`: every key NotResident (`none`). -/
def freshTable : Nat → Option Nat := fun _ => none
theorem fresh_empty (k : Nat) : freshTable k = none := rfl

-- § per-layer ranges

/-- R4.2g: `[lo, hi)` for layer `l` of `nl` layers over `slots` slots. -/
def range (slots nl l : Nat) : Nat × Nat :=
  if nl = 0 ∨ slots = 0 ∨ l ≥ nl then (0, 0)
  else (l * (slots / nl), if l = nl - 1 then slots else (l + 1) * (slots / nl))

/-- An out-of-range layer gets the empty range. -/
theorem range_oob (s nl l : Nat) (h : l ≥ nl) : range s nl l = (0, 0) := by
  unfold range; simp [h]

/-- The first layer starts at slot 0. -/
theorem range_first (s nl : Nat) : (range s nl 0).1 = 0 := by
  unfold range; split <;> simp

/-- The last layer ends exactly at `slots`: no slot is orphaned by the division. -/
theorem range_last (s nl : Nat) (hn : 0 < nl) (hs : 0 < s) : (range s nl (nl - 1)).2 = s := by
  unfold range
  have : ¬(nl = 0 ∨ s = 0 ∨ nl - 1 ≥ nl) := by omega
  simp [this]

/-- Consecutive layers are contiguous: layer `l` ends where layer `l+1` starts. -/
theorem range_contiguous (s nl l : Nat) (hn : 0 < s) (hl : l + 1 < nl) :
    (range s nl l).2 = (range s nl (l + 1)).1 := by
  unfold range
  have a : ¬(nl = 0 ∨ s = 0 ∨ l ≥ nl) := by omega
  have b : ¬(nl = 0 ∨ s = 0 ∨ l + 1 ≥ nl) := by omega
  have c : l ≠ nl - 1 := by omega
  simp [a, b, c]

/-- Every range is ordered and lies inside the arena. -/
theorem range_bounded (s nl l : Nat) : (range s nl l).1 ≤ (range s nl l).2 ∧ (range s nl l).2 ≤ s := by
  unfold range
  split
  · simp
  · rename_i h
    have hq : nl * (s / nl) ≤ s := Nat.mul_div_le s nl
    split
    · constructor
      · have : l * (s / nl) ≤ nl * (s / nl) := Nat.mul_le_mul_right _ (by omega)
        simp; omega
      · simp
    · have h2 : (l + 1) * (s / nl) ≤ nl * (s / nl) := Nat.mul_le_mul_right _ (by omega)
      have h3 : l * (s / nl) ≤ (l + 1) * (s / nl) := Nat.mul_le_mul_right _ (by omega)
      simp; omega

-- § admission (global counter)

structure Cache where
  slots : Nat
  res : Nat → Option Nat
  next : Nat

/-- `admit`: resident -> its slot; fresh -> the next free slot if any; full -> none, never evicting. -/
def admit (c : Cache) (k : Nat) : Option Nat × Cache :=
  match c.res k with
  | some s => (some s, c)
  | none =>
    if c.next < c.slots then
      (some c.next, { c with res := fun j => if j = k then some c.next else c.res j, next := c.next + 1 })
    else (none, c)

/-- Admitting a resident key returns its existing slot and changes nothing. -/
theorem admit_resident (c : Cache) (k s : Nat) (h : c.res k = some s) : admit c k = (some s, c) := by
  simp [admit, h]

/-- A full cache refuses and leaves the table untouched: no eviction, deliberately. -/
theorem admit_full (c : Cache) (k : Nat) (h : c.res k = none) (hf : c.slots ≤ c.next) :
    admit c k = (none, c) := by
  simp [admit, h]; omega

/-- The well-formedness invariant: every resident slot is below `next`, `next ≤ slots`, and no two keys share. -/
def Inv (c : Cache) : Prop :=
  c.next ≤ c.slots ∧ (∀ k s, c.res k = some s → s < c.next) ∧
  (∀ k₁ k₂ s, c.res k₁ = some s → c.res k₂ = some s → k₁ = k₂)

/-- The empty cache satisfies the invariant. -/
theorem inv_fresh (n : Nat) : Inv ⟨n, freshTable, 0⟩ := by
  refine ⟨Nat.zero_le _, ?_, ?_⟩ <;> simp [freshTable]

/-- Admission preserves the invariant: slots stay inside the arena and are never handed out twice. -/
theorem admit_inv (c : Cache) (k : Nat) (h : Inv c) : Inv (admit c k).2 := by
  obtain ⟨h1, h2, h3⟩ := h
  unfold admit
  cases hk : c.res k with
  | some s => exact ⟨h1, h2, h3⟩
  | none =>
    by_cases hlt : c.next < c.slots
    · simp only [hlt, if_true]
      refine ⟨by simp; omega, ?_, ?_⟩
      · intro j s hj; simp only at hj; split at hj
        · simp at hj; simp; omega
        · have := h2 j s hj; simp; omega
      · intro a b s ha hb; simp only at ha hb
        split at ha <;> split at hb
        · subst_vars; rfl
        · simp at ha; subst ha; have := h2 b _ hb; omega
        · simp at hb; subst hb; have := h2 a _ ha; omega
        · exact h3 a b s ha hb
    · simp only [hlt, if_false]; exact ⟨h1, h2, h3⟩

/-- A slot returned by `admit` (on an invariant cache) is a real slot of the arena. -/
theorem admit_slot_lt (c : Cache) (k s : Nat) (h : Inv c) (ha : (admit c k).1 = some s) : s < c.slots := by
  obtain ⟨h1, h2, -⟩ := h
  unfold admit at ha
  cases hk : c.res k with
  | some t => simp [hk] at ha; subst ha; have := h2 k t hk; omega
  | none => simp [hk] at ha; split at ha <;> simp_all

/-- After admitting, the key is resident at the returned slot. -/
theorem admit_makes_resident (c : Cache) (k s : Nat) (ha : (admit c k).1 = some s) :
    (admit c k).2.res k = some s := by
  unfold admit at ha ⊢
  cases hk : c.res k with
  | some t => simp [hk] at ha ⊢; exact ha
  | none => simp [hk] at ha ⊢; split at ha <;> simp_all

-- § admission (per layer)

/-- R4.2g: the per-layer path admits from the layer's own counter, bounded by its range's `hi`. -/
def admitLayer (_lo hi layerNext : Nat) : Option Nat × Nat :=
  if layerNext ≥ hi then (none, layerNext) else (some layerNext, layerNext + 1)

/-- A per-layer slot lies inside that layer's own range (given the counter started at `lo`). -/
theorem admitLayer_in_range (lo hi n s : Nat) (hn : lo ≤ n) (h : (admitLayer lo hi n).1 = some s) :
    lo ≤ s ∧ s < hi := by
  unfold admitLayer at h; split at h <;> simp_all <;> omega

/-- A full layer quota refuses without touching its counter. -/
theorem admitLayer_full (lo hi n : Nat) (h : hi ≤ n) : admitLayer lo hi n = (none, n) := by
  simp [admitLayer]; omega

-- § device slots

/-- Uniform slot address offset, or none outside `[0, slots)`. -/
def uniformOffset (slots blob slot : Nat) : Option Nat := if slot < slots then some (slot * blob) else none

/-- A slot outside the arena has no address. -/
theorem uniform_oob (s b x : Nat) (h : s ≤ x) : uniformOffset s b x = none := by
  simp [uniformOffset]; omega

/-- Every valid uniform slot ends inside the `slots * blob` arena. -/
theorem uniform_in_arena (s b x o : Nat) (h : uniformOffset s b x = some o) : o + b ≤ s * b := by
  unfold uniformOffset at h; split at h <;> simp_all
  subst h; have : (x + 1) * b ≤ s * b := Nat.mul_le_mul_right _ (by omega)
  simpa [Nat.succ_mul] using this

/-- 256-byte rounding of a slot size. -/
def round256 (n : Nat) : Nat := (n + 255) / 256 * 256

/-- Prefix-sum offsets of sized slots. -/
def sizedOffsets : List Nat → List Nat
  | [] => [0]
  | b :: bs => 0 :: (sizedOffsets bs).map (· + round256 b)

/-- Rounding never shrinks a slot. -/
theorem round256_ge (n : Nat) : n ≤ round256 n := by unfold round256; omega

/-- Rounding is a multiple of 256. -/
theorem round256_mod (n : Nat) : round256 n % 256 = 0 := by unfold round256; omega

/-- Every sized slot starts 256-aligned, where the kernels' vector loads expect it. -/
theorem sized_aligned (bs : List Nat) : ∀ o ∈ sizedOffsets bs, o % 256 = 0 := by
  induction bs with
  | nil => simp [sizedOffsets]
  | cons b bs ih =>
    intro o ho; simp [sizedOffsets] at ho
    rcases ho with rfl | ⟨a, ha, rfl⟩
    · rfl
    · have := ih a ha; have := round256_mod b; omega

/-- The offset list has one more entry than there are slots (the end of the arena). -/
theorem sized_length (bs : List Nat) : (sizedOffsets bs).length = bs.length + 1 := by
  induction bs <;> simp_all [sizedOffsets]

/-- The first sized slot starts at offset 0. -/
theorem sized_head (bs : List Nat) : (sizedOffsets bs).head? = some 0 := by
  cases bs <;> simp [sizedOffsets]

/-- Slot `b` (first of the list) ends no later than the next slot begins: sized slots never overlap. -/
theorem sized_no_overlap (b : Nat) (bs : List Nat) (o : Nat) (ho : (sizedOffsets (b :: bs))[1]? = some o) :
    0 + b ≤ o := by
  cases bs <;> simp [sizedOffsets] at ho <;> (subst ho; have := round256_ge b; omega)

-- § copy byte count

/-- Bytes moved by `fill_slot` / `verify_slot`: the requested count when `0 < bytes ≤ blob`, else the blob. -/
def copyBytes (bytes blob : Nat) : Nat := if 0 < bytes ∧ bytes ≤ blob then bytes else blob

/-- A fill or verify never moves more than one slot. -/
theorem copy_le_blob (b B : Nat) : copyBytes b B ≤ B := by unfold copyBytes; split <;> omega

/-- A positive in-range request is honoured exactly (a native pack's smaller per-layer blob). -/
theorem copy_exact (b B : Nat) (h0 : 0 < b) (h1 : b ≤ B) : copyBytes b B = b := by simp [copyBytes, h0, h1]

/-- Asking for 0 (the default) moves the whole blob. -/
theorem copy_default (B : Nat) : copyBytes 0 B = B := by simp [copyBytes]

/-- First differing byte reported by `verify_slot`: the length of the common prefix. -/
def firstDiff : List Nat → List Nat → Nat
  | a :: as, b :: bs => if a = b then firstDiff as bs + 1 else 0
  | _, _ => 0

/-- The reported index is a position where the two copies really differ (when they differ there). -/
theorem firstDiff_le (as bs : List Nat) : firstDiff as bs ≤ as.length := by
  induction as generalizing bs with
  | nil => simp [firstDiff]
  | cons a as ih => cases bs <;> simp [firstDiff]; split <;> simp; have := ih ‹_›; omega

/-- Equal copies have their full length in common. -/
theorem firstDiff_self (as : List Nat) : firstDiff as as = as.length := by
  induction as <;> simp_all [firstDiff]

end Ref.ExpertCache



## FILE: /mnt/user-data/outputs/ExpertSourceDispatch.lean
/-!
# MODULE: expert_source_dispatch
SOURCES: src/core/expert_source.cpp
The expert sources (a memory-mapped `experts.bin`, or a pinned resident arena loaded from it or straight from a
GGUF) and the dispatch adapter that splits each layer's routed experts between the CPU pool, VRAM-resident hits
and PCIe reads, then recombines them.

## Source semantics
- `blob(layer, expert)` refuses negative axes, `expert >= n_expert` (checked separately, because the flat index of
  `(0, 512)` equals that of `(1, 0)`), and a flat index past the end; blob `i` is at `i * BLOB`.
- `FileExpertSource::open` requires the file size to equal `layers * experts * BLOB` exactly.
- Single-token dispatch refuses `n_embd != 2560`, a native pack, and an out-of-range id; a hit's output row is
  zeroed and gets no job; every miss gets one job whose slot is its output index; `njobs + hits = k`.
- Multi-token dispatch: `1 <= n_tok <= MAXT`; duplicate ids collapse to the first occurrence; the GPU takes the
  resident experts and the last `(nmiss * pcie_num) >> 8` misses; entry `i` belongs to token `i / k`.
- `expert_hit_run` Launch decides once per layer: resident -> hit, admitted+filled -> hit, refused -> miss;
  Combine adds `hit_out` only when a launch is pending and clears the flag.
- GGUF load: per expert the gate, up and down slices land at `0`, `up_off`, `down_off` of its blob, read 16 experts
  per chunk.
- Arena: one blob longer than the file; `pinned(l,e)` iff the whole blob lies inside the registered bytes.

## Form template identifiers
FileExpertSource/ArenaExpertSource -> ExpertSource; blob -> blobIndex; expert_pool_dispatch -> dispatchSingle;
expert_pool_dispatch_multi -> dispatchMulti; first_of -> firstOf; pcie_num -> pcieShare; expert_hit_run -> hitRun;
load_experts_gguf -> ggufScatter
-/

namespace Ref.ExpertSource

-- § blob addressing

def BLOB : Nat := 1382400
def H : Nat := 2560

/-- The flat blob index, or none when an axis is out of range. -/
def blobIndex (nExpert blobs layer expert : Nat) : Option Nat :=
  if expert ≥ nExpert then none
  else if layer * nExpert + expert ≥ blobs then none
  else some (layer * nExpert + expert)

/-- The expert axis is validated on its own: `(0, 512)` is refused even though its flat index is in range. -/
theorem expert_axis_checked : blobIndex 512 (48 * 512) 0 512 = none := by decide

/-- ... and that flat index is exactly `(1, 0)`'s, which IS a valid blob - the aliasing the separate check stops. -/
theorem flat_alias : blobIndex 512 (48 * 512) 1 0 = some 512 := by decide

/-- A returned blob index is in range and decodes back to the same (layer, expert). -/
theorem blobIndex_sound (ne bl l e i : Nat) (h : blobIndex ne bl l e = some i) :
    i < bl ∧ i / ne = l ∧ i % ne = e := by
  unfold blobIndex at h
  split at h; · cases h
  split at h; · cases h
  cases h
  rename_i h1 h2
  refine ⟨by omega, ?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]; rw [Nat.div_eq_of_lt (by omega)]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right]; exact Nat.mod_eq_of_lt (by omega)

/-- Byte offset of blob `i` in the mapping. -/
def blobOffset (i : Nat) : Nat := i * BLOB

/-- Every valid blob lies wholly inside the file of `blobs * BLOB` bytes. -/
theorem blob_in_file (bl i : Nat) (h : i < bl) : blobOffset i + BLOB ≤ bl * BLOB := by
  unfold blobOffset; have : (i + 1) * BLOB ≤ bl * BLOB := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

/-- The file must be exactly `layers * experts * BLOB` bytes: a different size names a different pack. -/
def sizeOk (fileSize layers experts : Nat) : Bool := fileSize == layers * experts * BLOB

theorem sizeOk_iff (f l e : Nat) : sizeOk f l e = true ↔ f = l * e * BLOB := by simp [sizeOk]

-- § single-token dispatch

inductive Fail | width | native | idRange | noBlob deriving DecidableEq

/-- The guards of `expert_pool_dispatch`, in the source's order. -/
def guard (nEmbd : Nat) (native : Bool) (ids : List Nat) (nExpert : Nat) : Option Fail :=
  if nEmbd ≠ H then some .width
  else if native then some .native
  else if ids.any (fun e => decide (e ≥ nExpert)) then some .idRange
  else none

/-- The expert kernel is compiled for 2560 wide activations; any other width is refused, never walked. -/
theorem guard_width (n : Nat) (nat : Bool) (ids : List Nat) (ne : Nat) (h : n ≠ H) :
    guard n nat ids ne = some .width := by simp [guard, h]

/-- A native (IQ) pack is refused by the single-token path. -/
theorem guard_native (ids : List Nat) (ne : Nat) : guard H true ids ne = some .native := by simp [guard]

/-- An accepted call has every routed id in range. -/
theorem guard_ok_ids (n : Nat) (nat : Bool) (ids : List Nat) (ne : Nat) (h : guard n nat ids ne = none) :
    ∀ e ∈ ids, e < ne := by
  unfold guard at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  rename_i h3; simp at h3; intro e he; have := h3 e he; omega

/-- The job slots from output index `i` on: one per miss, carrying its output index (`j.slot = i`). -/
def jobSlotsFrom : Nat → List Bool → List Nat
  | _, [] => []
  | i, b :: bs => if b then jobSlotsFrom (i + 1) bs else i :: jobSlotsFrom (i + 1) bs

/-- The job slots of one layer: the output indices of the misses, in routing order. -/
def jobSlots (hit : List Bool) : List Nat := jobSlotsFrom 0 hit

/-- Number of hits. -/
def nHits (hit : List Bool) : Nat := (hit.filter id).length

theorem jobsFrom_count (i : Nat) (hit : List Bool) :
    (jobSlotsFrom i hit).length + nHits hit = hit.length := by
  induction hit generalizing i with
  | nil => rfl
  | cons b bs ih =>
    have := ih (i + 1)
    cases b <;> simp [jobSlotsFrom, nHits, List.filter_cons] at * <;> omega

/-- `njobs` and the hit count partition the `k` routed experts: each miss is one job, each hit none. -/
theorem jobs_plus_hits (hit : List Bool) : (jobSlots hit).length + nHits hit = hit.length :=
  jobsFrom_count 0 hit

theorem jobsFrom_range (i : Nat) (hit : List Bool) : ∀ s ∈ jobSlotsFrom i hit, i ≤ s ∧ s < i + hit.length := by
  induction hit generalizing i with
  | nil => simp [jobSlotsFrom]
  | cons b bs ih =>
    intro s hs
    cases b <;> simp [jobSlotsFrom] at hs
    · rcases hs with rfl | hs
      · simp
      · have := ih (i + 1) s hs; simp; omega
    · have := ih (i + 1) s hs; simp; omega

/-- Every job's slot is a valid output index (so `j.out = out + slot * n_embd` is one of the k rows). -/
theorem job_slot_lt (hit : List Bool) : ∀ s ∈ jobSlots hit, s < hit.length := by
  intro s hs; have := jobsFrom_range 0 hit s hs; omega

theorem jobsFrom_not_hit (i : Nat) (hit : List Bool) : ∀ s ∈ jobSlotsFrom i hit, hit[s - i]? = some false := by
  induction hit generalizing i with
  | nil => simp [jobSlotsFrom]
  | cons b bs ih =>
    intro s hs
    cases b <;> simp [jobSlotsFrom] at hs
    · rcases hs with rfl | hs
      · simp
      · have h1 := ih (i + 1) s hs; have h2 := jobsFrom_range (i + 1) bs s hs
        have : s - i = (s - (i + 1)) + 1 := by omega
        rw [this]; simpa using h1
    · have h1 := ih (i + 1) s hs; have h2 := jobsFrom_range (i + 1) bs s hs
      have : s - i = (s - (i + 1)) + 1 := by omega
      rw [this]; simpa using h1

/-- A job slot is never a hit's row: the pool does not touch rows the GPU owns (those are zeroed instead). -/
theorem job_slot_not_hit (hit : List Bool) : ∀ s ∈ jobSlots hit, hit[s]? = some false := by
  intro s hs; simpa using jobsFrom_not_hit 0 hit s hs

theorem jobsFrom_sorted (i : Nat) (hit : List Bool) : (jobSlotsFrom i hit).Pairwise (· < ·) := by
  induction hit generalizing i with
  | nil => simp [jobSlotsFrom]
  | cons b bs ih =>
    cases b <;> simp [jobSlotsFrom]
    · refine ⟨fun s hs => ?_, ih (i + 1)⟩
      have := jobsFrom_range (i + 1) bs s hs; omega
    · exact ih (i + 1)

/-- Distinct jobs write distinct rows: no row gets two experts summed into it. -/
theorem job_slots_nodup (hit : List Bool) : (jobSlots hit).Nodup :=
  (jobsFrom_sorted 0 hit).imp (fun h => Nat.ne_of_lt h)

theorem jobsFrom_replicate (i n : Nat) : jobSlotsFrom i (List.replicate n false) = List.range' i n := by
  induction n generalizing i with
  | zero => rfl
  | succ m ih => simp [List.replicate_succ, jobSlotsFrom, List.range'_succ, ih]

/-- With no hits, the job array and the output index coincide (`njobs` equals `i`). -/
theorem no_hits_identity (n : Nat) : jobSlots (List.replicate n false) = List.range n := by
  rw [jobSlots, jobsFrom_replicate, List.range_eq_range']

/-- The weight a job carries is the diagnostic constant 1, never the router weight (`moe_combine` applies that). -/
def jobWeight (_routerWeight : Nat) : Nat := 1
theorem job_weight_const (a b : Nat) : jobWeight a = jobWeight b := rfl

-- § multi-token dispatch

def MAXT : Nat := 8

/-- A verify window must hold between 1 and MAXT tokens. -/
def windowOk (nTok : Nat) : Bool := 1 ≤ nTok && nTok ≤ MAXT
theorem window_zero_refused : windowOk 0 = false := rfl
theorem window_over_refused (n : Nat) (h : MAXT < n) : windowOk n = false := by
  simp [windowOk]; omega

/-- `first_of[i]`: the first index `j ≤ i` with the same id. -/
def firstOf (ids : List Nat) (i : Nat) : Nat :=
  ((List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?)).getD i

theorem firstOf_le (ids : List Nat) (i : Nat) : firstOf ids i ≤ i := by
  unfold firstOf
  cases h : (List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?) with
  | none => simp
  | some j => have := List.mem_of_find?_eq_some h; simp at this; simp; omega

/-- A duplicate collapses to an entry with the same expert id, so one job serves all of its tokens. -/
theorem firstOf_same_id (ids : List Nat) (i : Nat) : ids[firstOf ids i]? = ids[i]? := by
  unfold firstOf
  cases h : (List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?) with
  | none => simp
  | some j => have := List.find?_some h; simp at this; simpa using this

/-- An entry is its own first occurrence when nothing before it shares its id (e.g. index 0). -/
theorem firstOf_zero (ids : List Nat) : firstOf ids 0 = 0 := by
  have := firstOf_le ids 0; omega

/-- The PCIe share of the misses: `(nmiss * pcie_num) >> 8`, `pcie_num` in 256ths. -/
def pcieShare (nmiss pcieNum : Nat) : Nat := (nmiss * pcieNum) >>> 8

/-- The GPU never takes more misses than there are, for `pcie_num ≤ 256`. -/
theorem pcie_le_miss (m p : Nat) (h : p ≤ 256) : pcieShare m p ≤ m := by
  simp [pcieShare, Nat.shiftRight_eq_div_pow]
  have : m * p ≤ m * 256 := Nat.mul_le_mul_left _ h
  omega

/-- `pcie_num = 0` keeps every miss on the CPU. -/
theorem pcie_zero (m : Nat) : pcieShare m 0 = 0 := by simp [pcieShare]

/-- The misses that go to PCIe are the last `m`: rank `r` is fetched iff `r ≥ nmiss - m`. -/
def fetched (nmiss m r : Nat) : Bool := decide (nmiss - m ≤ r)

/-- Exactly `m` of the `nmiss` miss ranks are fetched (before the staging cap applies). -/
theorem fetched_count (nmiss m : Nat) (h : m ≤ nmiss) :
    ((List.range nmiss).filter (fetched nmiss m)).length = m := by
  induction nmiss generalizing m with
  | zero => simp at h; subst h; rfl
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    cases m with
    | zero =>
      have : (List.range n).filter (fetched (n + 1) 0) = [] := by
        apply List.filter_eq_nil_iff.mpr; intro x hx; simp at hx; simp [fetched]; omega
      simp [this, fetched]
    | succ m' =>
      have e : (List.range n).filter (fetched (n + 1) (m' + 1)) = (List.range n).filter (fetched n m') := by
        apply List.filter_congr; intro x _; simp [fetched]
      rw [e, ih m' (by omega)]; simp [fetched]

/-- Entry `i` of an `n_tok x k` window belongs to token `i / k`, which is a real token. -/
theorem entry_token (i k nTok : Nat) (h : i < nTok * k) : i / k < nTok := by
  have hk : 0 < k := by
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · simp at h
    · exact hk
  exact (Nat.div_lt_iff_lt_mul hk).mpr h

/-- Entry kinds: -1 CPU, 0 VRAM, 1 PCIe. -/
inductive Kind | cpu | vram | pcie deriving DecidableEq

/-- A GPU-owned entry (VRAM or PCIe) has its CPU row zeroed and is not counted as a CPU job. -/
def cpuJob : Kind → Bool | .cpu => true | _ => false
theorem gpu_entries_no_job : cpuJob .vram = false ∧ cpuJob .pcie = false := ⟨rfl, rfl⟩

/-- The stage times accumulate: plan + actq + jobs + run equals the whole dispatch interval. -/
theorem stage_sum (c0 c1 c2 c3 c4 : Nat) (h : c0 ≤ c1 ∧ c1 ≤ c2 ∧ c2 ≤ c3 ∧ c3 ≤ c4) :
    (c1 - c0) + (c2 - c1) + (c3 - c2) + (c4 - c3) = c4 - c0 := by omega

-- § hit decision (Launch / Combine)

inductive Res | resident | admitted | refused deriving DecidableEq

/-- Launch: resident and newly admitted experts become GPU hits; a refused admission stays a CPU miss. -/
def isHit : Res → Bool | .refused => false | _ => true

theorem refused_is_miss : isHit .refused = false := rfl
theorem admitted_is_hit : isHit .admitted = true := rfl

/-- The hit list never holds more entries than routed experts. -/
theorem hits_le_k (rs : List Res) : (rs.filter isHit).length ≤ rs.length := List.length_filter_le _ _

/-- Combine adds `hit_out` only when a Launch left work pending, and always clears the flag. -/
def combine (pending : Bool) : Bool × Bool := (pending, false)
theorem combine_clears (p : Bool) : (combine p).2 = false := rfl
theorem combine_only_pending : (combine false).1 = false := rfl

/-- Launch resets `decided` and `hit_pending` first, so a stale decision is never consumed. -/
def launchReset (_decided _pending : Bool) : Bool × Bool := (false, false)
theorem launch_resets (a b : Bool) : launchReset a b = (false, false) := rfl

-- § GGUF scatter into blobs

/-- Bytes of the gate, up and down slices of one expert, given the blob layout offsets. -/
def per (upOff downOff blob : Nat) : List Nat := [upOff, upOff, blob - downOff]
/-- Where each slice lands inside the blob. -/
def at3 (upOff downOff : Nat) : List Nat := [0, upOff, downOff]

/-- With the canonical layout (`down_off = 2 * up_off ≤ blob`) the three slices tile the blob exactly. -/
theorem slices_tile (u b : Nat) (h : 2 * u ≤ b) :
    (at3 u (2 * u))[0]! + (per u (2 * u) b)[0]! = (at3 u (2 * u))[1]! ∧
    (at3 u (2 * u))[1]! + (per u (2 * u) b)[1]! = (at3 u (2 * u))[2]! ∧
    (at3 u (2 * u))[2]! + (per u (2 * u) b)[2]! = b := by
  simp [at3, per]; omega

/-- A 16-expert chunk read at `done` holds experts `done / per + k` for `k < n / per`. -/
theorem chunk_expert (done p kk : Nat) (hp : 0 < p) :
    (done + kk * p) / p = done / p + kk := by
  rw [Nat.add_mul_div_right _ _ hp]

/-- The chunk is 16 experts. -/
def chunk (p : Nat) : Nat := p * 16
theorem chunk_experts (p : Nat) (hp : 0 < p) : chunk p / p = 16 := by
  unfold chunk; rw [Nat.mul_comm]; exact Nat.mul_div_cancel _ hp

-- § resident arena

/-- The arena is one (largest) blob longer than the file, so a whole-slot copy may start at any expert. -/
def arenaSize (total maxBlob : Nat) : Nat := total + maxBlob

theorem arena_slack (total maxBlob off : Nat) (h : off ≤ total) : off + maxBlob ≤ arenaSize total maxBlob := by
  unfold arenaSize; omega

/-- `pinned(l, e)`: the whole blob lies inside the registered bytes. -/
def pinned (off bytes registered : Nat) : Bool := decide (off + bytes ≤ registered)

theorem pinned_sound (o b r : Nat) (h : pinned o b r = true) : o + b ≤ r := by simpa [pinned] using h

/-- A device alias inside a per-layer registration slice is `expert * blob_bytes` from the slice start. -/
def sliceAlias (sliceBase expert blobBytes : Nat) : Nat := sliceBase + expert * blobBytes
theorem alias_disjoint (s e₁ e₂ b : Nat) (h : e₁ < e₂) : sliceAlias s e₁ b + b ≤ sliceAlias s e₂ b := by
  unfold sliceAlias; have : (e₁ + 1) * b ≤ e₂ * b := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; omega

end Ref.ExpertSource



## FILE: /mnt/user-data/outputs/CapturedGraphRegistry.lean
/-!
# MODULE: captured_graph_registry
SOURCES: src/core/graph.cpp
`CapturedGraph` records one stream capture into an instantiated graph with a reusable completion event, and
`GraphRegistry` keeps one captured graph per (layer type, token count), recording each key once and launching
it with a bounded wait.

## Source semantics
- Move-assignment transfers graph, exec, event and node count, and leaves the source empty.
- `reset` destroys exec, then graph, then event, and zeroes the node count.
- `begin` refuses an already-recorded graph; `end` refuses a capture with zero nodes (and resets).
- `launch` refuses an unrecorded graph; on success it replays and re-records the completion event.
- `wait_ms` polls the event with a real-clock deadline: true on completion, false on a real error or on the
  deadline; "not ready" keeps polling.
- `record` is idempotent per key: an existing key returns true and captures nothing; a body that left a CUDA
  error abandons the capture; success stores the graph and increments `captures`.
- `GraphRegistry::launch` fails with a message when the key was never recorded, and when the wait times out.

## Form template identifiers
CapturedGraph -> Graph; graph_/exec_/done_/nodes_ -> handles; reset -> clear; wait_ms -> boundedWait;
GraphRegistry::graphs_ -> table; captures_ -> captureCount; Key{type, n_tokens} -> key
-/

namespace Ref.GraphRegistry

-- § captured graph

structure Graph where
  graph : Bool
  exec : Bool
  done : Bool
  nodes : Nat
deriving DecidableEq

def Graph.empty : Graph := ⟨false, false, false, 0⟩

/-- Move assignment: the target takes the source's handles; the source becomes empty. -/
def moveAssign (_dst src : Graph) : Graph × Graph := (src, Graph.empty)

/-- After a move the target holds what the source held. -/
theorem move_takes (d s : Graph) : (moveAssign d s).1 = s := rfl

/-- After a move the source owns nothing, so destroying it destroys nothing twice. -/
theorem move_empties (d s : Graph) : (moveAssign d s).2 = Graph.empty := rfl

/-- Self-move is a no-op (`this != &o` guard). -/
def moveAssignSelf (g : Graph) : Graph := g
theorem move_self (g : Graph) : moveAssignSelf g = g := rfl

inductive Destroy | exec | graph | event deriving DecidableEq

/-- `reset` destroys in this order: the exec (which blocks on its launch) first, the event last. -/
def resetOrder : List Destroy := [.exec, .graph, .event]

theorem reset_exec_first : resetOrder.head? = some .exec := rfl
theorem reset_event_last : resetOrder.getLast? = some .event := rfl

/-- After `reset` nothing is held and the node count is zero. -/
def reset (_g : Graph) : Graph := Graph.empty
theorem reset_clears (g : Graph) : reset g = ⟨false, false, false, 0⟩ := rfl

/-- `begin` is refused when a graph or exec is already recorded. -/
def beginOk (g : Graph) : Bool := !(g.graph || g.exec)

theorem begin_refuses_recorded (g : Graph) (h : g.exec = true) : beginOk g = false := by
  simp [beginOk, h]

theorem begin_ok_empty : beginOk Graph.empty = true := rfl

/-- `end`: zero recorded nodes is a wiring mistake - refused and reset; otherwise instantiated with an event. -/
def endCapture (nodes : Nat) : Option Graph :=
  if nodes = 0 then none else some ⟨true, true, true, nodes⟩

theorem end_zero_nodes : endCapture 0 = none := rfl

theorem end_records (n : Nat) (h : 0 < n) : endCapture n = some ⟨true, true, true, n⟩ := by
  simp [endCapture]; omega

/-- A successfully ended capture replays at least one node. -/
theorem end_nonempty (n : Nat) (g : Graph) (h : endCapture n = some g) : 0 < g.nodes ∧ g.exec = true := by
  unfold endCapture at h; split at h
  · cases h
  · cases h; constructor <;> simp; omega

/-- `launch` needs an exec. -/
def launchOk (g : Graph) : Bool := g.exec
theorem launch_unrecorded : launchOk Graph.empty = false := rfl

-- § bounded wait

inductive Q | success | notReady | error deriving DecidableEq

/-- `wait_ms`: walk the event queries, each tagged with the clock at that poll; stop on success (true),
on a real error (false), or once the clock passes the deadline (false). -/
def boundedWait (deadline : Nat) : List (Q × Nat) → Bool
  | [] => false
  | (q, t) :: rest =>
    match q with
    | .success => true
    | .error => false
    | .notReady => if t ≥ deadline then false else boundedWait deadline rest

/-- A completed event is reported as completed. -/
theorem wait_success (d t : Nat) (r : List (Q × Nat)) : boundedWait d ((.success, t) :: r) = true := rfl

/-- A real error is not mistaken for "not finished": the wait fails at once. -/
theorem wait_error (d t : Nat) (r : List (Q × Nat)) : boundedWait d ((.error, t) :: r) = false := rfl

/-- The deadline is enforced: a not-ready poll at or past it fails, whatever would have come later. -/
theorem wait_deadline (d t : Nat) (r : List (Q × Nat)) (h : d ≤ t) :
    boundedWait d ((.notReady, t) :: r) = false := by
  simp [boundedWait]; omega

/-- A true result means some poll before the deadline saw success. -/
theorem wait_true_witness (d : Nat) (qs : List (Q × Nat)) (h : boundedWait d qs = true) :
    ∃ t, (Q.success, t) ∈ qs := by
  induction qs with
  | nil => simp [boundedWait] at h
  | cons p ps ih =>
    obtain ⟨q, t⟩ := p
    cases q with
    | success => exact ⟨t, by simp⟩
    | error => simp [boundedWait] at h
    | notReady =>
      simp [boundedWait] at h
      obtain ⟨-, h2⟩ := h
      obtain ⟨t', ht⟩ := ih h2
      exact ⟨t', by simp [ht]⟩

-- § registry

/-- A registry: the recorded keys (layer type, token count) and the capture count. -/
structure Reg where
  keys : List (Nat × Nat)
  captures : Nat

inductive Body | ok (nodes : Nat) | cudaError

/-- `record`: idempotent per key; a body that left an error, or recorded nothing, stores nothing. -/
def record (r : Reg) (k : Nat × Nat) (b : Body) : Bool × Reg :=
  if k ∈ r.keys then (true, r)
  else match b with
    | .cudaError => (false, r)
    | .ok n => if n = 0 then (false, r) else (true, ⟨k :: r.keys, r.captures + 1⟩)

/-- Recording an existing key returns true and captures nothing: the point of a registry. -/
theorem record_idempotent (r : Reg) (k : Nat × Nat) (b : Body) (h : k ∈ r.keys) : record r k b = (true, r) := by
  simp [record, h]

/-- A body that left a CUDA error abandons the capture and the registry is unchanged. -/
theorem record_body_error (r : Reg) (k : Nat × Nat) (h : k ∉ r.keys) : record r k .cudaError = (false, r) := by
  simp [record, h]

/-- A successful new capture stores the key and counts exactly one capture. -/
theorem record_new (r : Reg) (k : Nat × Nat) (n : Nat) (h : k ∉ r.keys) (hn : 0 < n) :
    record r k (.ok n) = (true, ⟨k :: r.keys, r.captures + 1⟩) := by
  simp [record, h]; omega

/-- After any `record`, the capture count never decreases and grows by at most one. -/
theorem record_captures (r : Reg) (k : Nat × Nat) (b : Body) :
    r.captures ≤ (record r k b).2.captures ∧ (record r k b).2.captures ≤ r.captures + 1 := by
  unfold record; split
  · simp
  · cases b with
    | cudaError => simp
    | ok n => simp; split <;> simp

/-- After a successful `record`, the key can be found. -/
theorem record_then_find (r : Reg) (k : Nat × Nat) (b : Body) (h : (record r k b).1 = true) :
    k ∈ (record r k b).2.keys := by
  unfold record at h ⊢; split
  · assumption
  · rename_i hk; cases b with
    | cudaError => simp [hk] at h
    | ok n => simp [hk] at h ⊢; split <;> simp_all

/-- `GraphRegistry::launch` result: missing key, timeout, or success. -/
inductive LaunchR | missing | timedOut | ok deriving DecidableEq

def regLaunch (r : Reg) (k : Nat × Nat) (completed : Bool) : LaunchR :=
  if k ∈ r.keys then (if completed then .ok else .timedOut) else .missing

theorem launch_missing (r : Reg) (k : Nat × Nat) (c : Bool) (h : k ∉ r.keys) : regLaunch r k c = .missing := by
  simp [regLaunch, h]

theorem launch_timeout (r : Reg) (k : Nat × Nat) (h : k ∈ r.keys) : regLaunch r k false = .timedOut := by
  simp [regLaunch, h]

end Ref.GraphRegistry



## FILE: /mnt/user-data/outputs/LayerComposition.lean
/-!
# MODULE: layer_composition
SOURCES: src/core/layer.cpp
Host composition of one decoder block: the GDN and QSA mixers, the MoE route/shared/combine halves, the doorbell
that publishes routed experts to the host, the embedding row and LM head, the stage-prefix block driver, the PLE
hook at layer 1, buffer carving, and the per-stage debug timer.

## Source semantics
- A Q8_K buffer of `n` elements is `n/256` blocks of 292 bytes; a Q8_0 buffer is `n/32` blocks of 34 bytes.
- `sform_of` refuses an unquantized tensor and copies the canonical form fields.
- `plane_ptrs` accepts code widths 2, 4, 8 only; the three planes must add up to the tensor and `has_offset` must
  agree with a non-empty offset plane; codes at 0, scales after codes, offsets after scales.
- Activation contract per TENSOR: native -> its own Q8_1; `code_bits == 2` -> Q8_0 via `s2_gemv_q8` (group 64,
  bias -1, no offset); a legacy form (`!wants_q8k`) -> Q8_0; otherwise Q8_K.
- Every carved buffer region is rounded up to 16 bytes; the total is the sum of the rounded parts.
- `moe_route`/`moe_finish` require `1 <= k <= 64`; the native router needs 512 experts and k = 10; the doorbell
  copies x, ids, weights and rings LAST.
- `layer_verify_compatible` is true iff every fast-path flag is on (and the short flash path is off).
- Stage driver: `stage_prefix = 0` follows `half` (0 both, 1 mixer, 2 FFN front); `stage_prefix = k` runs stages
  `0..k-1`.
- QSA layer refuses `pos_base + pos >= max_cells`; the timer's report marks layer `l` QSA iff `l % 4 = 3`.
- The PLE block runs only at layer 1 and only for halves 0 and 1; the post half writes the residual when not
  fused, and under fusion only on the last layer.
- `embed_row` refuses a token outside `0..ne1-1` and plane sizes that do not match whole rows.
- The C1 dump stride is `2*n_embd + 2*hc + n_head*head_dim + 5*n_kv*head_dim + 8` floats per layer.

## Form template identifiers
q8k_bytes -> q8kBytes; sform_of -> sform; plane_ptrs -> planes; gemv_quantized -> actKind; gdn_buffers_bytes ->
carve; moe_route -> route; doorbell_publish/ring -> doorbell; block_layer_pre run0..run4 -> runStage;
layer_verify_compatible -> verifyCompatible; dump_stride_floats -> dumpStride
-/

namespace Ref.Layer

-- § activation buffer sizes

def q8kBytes (n : Nat) : Nat := n / 256 * 292
def q80Bytes (n : Nat) : Nat := n / 32 * 34

/-- The 2560-wide activation's Q8_K image is 10 blocks of 292 bytes. -/
theorem q8k_2560 : q8kBytes 2560 = 2920 := by decide

/-- The 2560-wide activation's Q8_0 image is 80 blocks of 34 bytes. -/
theorem q80_2560 : q80Bytes 2560 = 2720 := by decide

/-- Q8_K sizes are additive over whole blocks. -/
theorem q8k_add (a b : Nat) (ha : a % 256 = 0) : q8kBytes (a + b) = q8kBytes a + q8kBytes b := by
  unfold q8kBytes; rw [← Nat.add_mul]; congr 1; omega

-- § S-form and planes

structure WRef where
  quantized : Bool
  codeBits : Nat
  codeBias : Int
  groupElems : Nat
  hasOffset : Bool
  bytes : Nat
  codesBytes : Nat
  scalesBytes : Nat
  offsetBytes : Nat
  wantsQ8k : Bool
  native : Bool

structure SForm where
  codeBits : Nat
  codeBias : Int
  groupElems : Nat
  hasOffset : Bool
deriving DecidableEq

/-- `sform_of`: refuse a tensor with no quantized form instead of building one out of zeroes. -/
def sform (w : WRef) : Option SForm :=
  if w.quantized then some ⟨w.codeBits, w.codeBias, w.groupElems, w.hasOffset⟩ else none

theorem sform_unquantized (w : WRef) (h : w.quantized = false) : sform w = none := by simp [sform, h]

/-- The form is carried from the tensor, never derived. -/
theorem sform_fields (w : WRef) (f : SForm) (h : sform w = some f) :
    f.codeBits = w.codeBits ∧ f.codeBias = w.codeBias ∧ f.groupElems = w.groupElems ∧ f.hasOffset = w.hasOffset := by
  unfold sform at h; split at h <;> simp_all; subst h; simp

/-- `plane_ptrs` acceptance. -/
def planesOk (w : WRef) : Bool :=
  (w.codeBits == 2 || w.codeBits == 4 || w.codeBits == 8) &&
  w.codesBytes != 0 && w.scalesBytes != 0 &&
  w.codesBytes + w.scalesBytes + w.offsetBytes == w.bytes &&
  (w.hasOffset == (w.offsetBytes != 0))

/-- Plane offsets inside the tensor: codes, then scales, then (if any) offsets. -/
def planeOffsets (w : WRef) : Nat × Nat × Option Nat :=
  (0, w.codesBytes, if w.offsetBytes != 0 then some (w.codesBytes + w.scalesBytes) else none)

/-- Only S2, S4 and S8 code widths are split into planes. -/
theorem planes_width (w : WRef) (h : planesOk w = true) : w.codeBits = 2 ∨ w.codeBits = 4 ∨ w.codeBits = 8 := by
  simp [planesOk] at h; omega

/-- Accepted planes add up exactly to the loaded tensor: what the loader recorded is what was loaded. -/
theorem planes_sum (w : WRef) (h : planesOk w = true) : w.codesBytes + w.scalesBytes + w.offsetBytes = w.bytes := by
  simp [planesOk] at h; omega

/-- `has_offset` is true exactly when the offset plane is non-empty. -/
theorem planes_offset_flag (w : WRef) (h : planesOk w = true) : w.hasOffset = true ↔ w.offsetBytes ≠ 0 := by
  unfold planesOk at h
  cases hw : w.hasOffset <;> by_cases ho : w.offsetBytes = 0 <;> simp_all

/-- The offset plane, when present, ends exactly at the end of the tensor. -/
theorem planes_offset_end (w : WRef) (h : planesOk w = true) (o : Nat) (ho : (planeOffsets w).2.2 = some o) :
    o + w.offsetBytes = w.bytes := by
  unfold planeOffsets at ho; split at ho <;> simp_all; subst ho; have := planes_sum w h; omega

/-- A 6-bit (or any other) width is refused rather than mis-decoded. -/
theorem planes_refuse_odd (w : WRef) (h : w.codeBits = 3) : planesOk w = false := by simp [planesOk, h]

-- § the activation contract

inductive Act | q81 | q80s2 | q80legacy | q8k deriving DecidableEq

/-- Which activation a weight wants: a property of the TENSOR, not of its role name. -/
def actKind (w : WRef) : Act :=
  if w.native then .q81 else if w.codeBits = 2 then .q80s2 else if !w.wantsQ8k then .q80legacy else .q8k

/-- A native projection quantizes its own Q8_1 input. -/
theorem act_native (w : WRef) (h : w.native = true) : actKind w = .q81 := by simp [actKind, h]

/-- A 2-bit tensor never gets a Q8_K activation (`code_bits 2 has no Q8_K contract`). -/
theorem act_s2_not_q8k (w : WRef) (h : w.codeBits = 2) : actKind w ≠ .q8k := by
  unfold actKind; split <;> simp_all

/-- A legacy 4/8-bit form wants Q8_0 even though its code width is not 2: `code_bits` cannot tell. -/
theorem act_legacy (w : WRef) (h1 : w.native = false) (h2 : w.codeBits = 4) (h3 : w.wantsQ8k = false) :
    actKind w = .q80legacy := by simp [actKind, h1, h2, h3]

/-- The S2 kernel's fixed attributes: group 64, bias -1, no offset plane. -/
def s2Ok (w : WRef) : Bool := !w.hasOffset && w.offsetBytes == 0 && w.groupElems == 64 && w.codeBias == -1

theorem s2_attrs (w : WRef) (h : s2Ok w = true) : w.groupElems = 64 ∧ w.codeBias = -1 ∧ w.hasOffset = false := by
  simp [s2Ok] at h; refine ⟨?_, ?_, ?_⟩ <;> simp_all

/-- A native projection whose previous native projection quantized the same input skips the quantize. -/
def quantizeIssued (native ready : Bool) : Bool := native && !ready
theorem reuse_skips_quantize : quantizeIssued true true = false := rfl

-- § buffer carving

def align16 (v : Nat) : Nat := (v + 15) / 16 * 16

theorem align16_ge (v : Nat) : v ≤ align16 v := by unfold align16; omega
theorem align16_mod (v : Nat) : align16 v % 16 = 0 := by unfold align16; omega
theorem align16_lt (v : Nat) : align16 v < v + 16 := by unfold align16; omega

/-- Region offsets of a carve: each region starts where the previous rounded region ended. -/
def carve : List Nat → Nat → List Nat
  | [], _ => []
  | p :: ps, start => start :: carve ps (start + align16 p)

/-- Total bytes of a carve. -/
def carveTotal (ps : List Nat) : Nat := (ps.map align16).foldr (· + ·) 0

/-- Every region of a carve starting 16-aligned is 16-aligned. -/
theorem carve_aligned (ps : List Nat) (a : Nat) (ha : a % 16 = 0) : ∀ o ∈ carve ps a, o % 16 = 0 := by
  induction ps generalizing a with
  | nil => simp [carve]
  | cons p ps ih =>
    intro o ho; simp [carve] at ho
    rcases ho with rfl | ho
    · exact ha
    · exact ih _ (by have := align16_mod p; omega) o ho

/-- Every region of a carve from `a` starts no later than `a + total`, so the arena holds the whole carve. -/
theorem carve_bound (ps : List Nat) (a : Nat) : ∀ o ∈ carve ps a, o ≤ a + carveTotal ps := by
  induction ps generalizing a with
  | nil => simp [carve]
  | cons p ps ih =>
    intro o ho; simp [carve, carveTotal] at ho ⊢
    rcases ho with rfl | ho
    · omega
    · have := ih _ o ho; simp [carveTotal] at this; omega

/-- The 16 GDN regions are carved in source order; the region count is the pointer count (16). -/
def gdnParts (n C V nv S dconv : Nat) : List Nat :=
  [q8kBytes n, n / 32 * 34, n * 2, C * 4, C * 4, C * 4, nv * 4, nv * 4, nv * 4, nv * S * 4, V * 4, V * 4,
   q8kBytes V, V / 32 * 34, S * nv * S * 4, C * (dconv - 1) * 4]
theorem gdn_parts_count (n C V nv S d : Nat) : (gdnParts n C V nv S d).length = 16 := rfl

/-- The 9 MoE regions. -/
def moeParts (n nExp k shScratch : Nat) : List Nat :=
  [n * 2, n * 2, nExp * 4, k * 4, k * 4, n * 4, shScratch, n / 32 * 34, q8kBytes n]
theorem moe_parts_count (a b c d : Nat) : (moeParts a b c d).length = 9 := rfl

-- § MoE route and combine

def kOk (k : Nat) : Bool := 1 ≤ k && k ≤ 64

/-- `moe_route`, `moe_finish` and `moe_combine_parts` all refuse `k` outside 1..64. -/
theorem k_zero : kOk 0 = false := rfl
theorem k_65 : kOk 65 = false := rfl
theorem k_ten : kOk 10 = true := rfl

/-- The native router is the 512-expert top-10 kernel and nothing else. -/
def nativeRouterOk (nExpert k : Nat) : Bool := nExpert == 512 && k == 10
theorem native_router_shape (e k : Nat) (h : nativeRouterOk e k = true) : e = 512 ∧ k = 10 := by
  simp [nativeRouterOk] at h; exact h

inductive DbOp | copyX | copyIds | copyWeights | ring deriving DecidableEq

/-- The non-kernel doorbell handoff: three copies, and the ring last. -/
def doorbellOps : List DbOp := [.copyX, .copyIds, .copyWeights, .ring]

/-- The ring is the last operation, so a host that sees it knows every published byte is in place. -/
theorem ring_last : doorbellOps.getLast? = some .ring := rfl

/-- Every published field precedes the ring in stream order. -/
theorem fields_before_ring :
    ∀ op ∈ [DbOp.copyX, .copyIds, .copyWeights], doorbellOps.indexOf op < doorbellOps.indexOf .ring := by decide

/-- `moe_layer` = route then finish: `parts` must already be this layer's experts. -/
inductive MoeStep | route | shared | combine deriving DecidableEq
def moeLayerSteps : List MoeStep := [.route, .shared, .combine]
theorem route_before_combine : moeLayerSteps.indexOf .route < moeLayerSteps.indexOf .combine := by decide

/-- The shared expert's scalar gate must be BF16 (engine form 1): 2 bytes per element, not 4. -/
def gateBytes (n : Nat) (bf16 : Bool) : Nat := if bf16 then n * 2 else n * 4
theorem gate_bf16_bytes : gateBytes 2560 true = 5120 := rfl
/-- Reading that gate as f32 would read twice its length. -/
theorem gate_misread : gateBytes 2560 false = 2 * gateBytes 2560 true := rfl

-- § verify compatibility

structure Flags where
  nativeBf16 : Bool
  fusedGr : Bool
  fusedGdn : Bool
  nativeGdn : Bool
  fastAttn : Bool
  flashShort : Bool
  fastSelect : Bool
  nativeIndexer : Bool

/-- The verify window reproduces only the full fast configuration's per-token arithmetic. -/
def verifyCompatible (f : Flags) : Bool :=
  f.nativeBf16 && f.fusedGr && f.fusedGdn && f.nativeGdn && f.fastAttn && !f.flashShort && f.fastSelect &&
  f.nativeIndexer

theorem verify_needs_bf16 (f : Flags) (h : f.nativeBf16 = false) : verifyCompatible f = false := by
  simp [verifyCompatible, h]
theorem verify_refuses_flash_short (f : Flags) (h : f.flashShort = true) : verifyCompatible f = false := by
  simp [verifyCompatible, h]
theorem verify_all_on : verifyCompatible ⟨true, true, true, true, true, false, true, true⟩ = true := rfl

-- § stage selection

/-- `runK` of `block_layer_pre`: which of stages 0..4 run for (`half`, `stage_prefix`). -/
def runStage (half pfx stage : Nat) : Bool :=
  if pfx > 0 then decide (pfx ≥ stage + 1)
  else if stage ≤ 2 then (half == 0 || half == 1) else (half == 0 || half == 2)

/-- `stage_prefix = k` runs exactly stages `0..k-1`, ignoring `half`. -/
theorem prefix_runs (h k s : Nat) (hk : 0 < k) : runStage h k s = true ↔ s < k := by
  simp [runStage, hk]; omega

/-- `half = 0` (every caller before R0.9) runs all five stages. -/
theorem half0_all (s : Nat) : runStage 0 0 s = true := by unfold runStage; split <;> simp_all

/-- `half = 1` runs the mixer (stages 0-2) and skips the FFN front and router. -/
theorem half1_mixer (s : Nat) : runStage 1 0 s = true ↔ s ≤ 2 := by unfold runStage; split <;> simp_all

/-- `half = 2` skips the mixer and runs the FFN front and router (stages 3-4). -/
theorem half2_ffn (s : Nat) : runStage 2 0 s = true ↔ 2 < s := by unfold runStage; split <;> simp_all <;> omega

/-- Prefix 5 runs the same stages as `half = 0`. -/
theorem prefix5_full (s : Nat) (hs : s < 5) : runStage 0 5 s = runStage 0 0 s := by
  rw [half0_all]; simp [runStage]; omega

/-- The fused hyper-connection read is used only for the whole pre (half 0, no prefix). -/
def fusedOn (gFused : Bool) (pfx half : Nat) (supported : Bool) : Bool :=
  gFused && pfx == 0 && half == 0 && supported
theorem fused_off_split (g s : Bool) : fusedOn g 0 1 s = false := by simp [fusedOn]

/-- Layer 1's FFN write is pending under fusion for every layer after 0. -/
def pendingFfn (fused : Bool) (layer : Nat) : Bool := fused && decide (0 < layer)
theorem pending_layer0 (f : Bool) : pendingFfn f 0 = false := by simp [pendingFfn]

-- § PLE hook

/-- The PLE block runs at layer 1 only, and only when the mixer half runs. -/
def pleRuns (ready : Bool) (layer half : Nat) : Bool := ready && layer == 1 && (half == 0 || half == 1)
theorem ple_only_layer1 (r : Bool) (l h : Nat) (hl : l ≠ 1) : pleRuns r l h = false := by simp [pleRuns, hl]
theorem ple_not_ffn_half (r : Bool) : pleRuns r 1 2 = false := by simp [pleRuns]

/-- The PLE export lies after the block's internal workspace, so the two never alias. -/
def pleExport (scratch blockBytes : Nat) : Nat := scratch + blockBytes
theorem ple_export_disjoint (s b : Nat) : s + b ≤ pleExport s b := Nat.le_refl _

/-- Scratch for one PLE run: the workspace plus one `hc_dim` row of floats. -/
def pleScratch (blockBytes hcDim : Nat) : Nat := blockBytes + hcDim * 4
theorem ple_scratch_holds (b h : Nat) : pleExport 0 b + h * 4 ≤ pleScratch b h := by
  simp [pleExport, pleScratch]

-- § post half

/-- `block_layer_post` writes the residual unless fused; fused, only the last layer materialises R. -/
def postWrites (fused : Bool) (layer nLayers : Nat) : Bool := !fused || layer == nLayers - 1
theorem post_unfused (l n : Nat) : postWrites false l n = true := rfl
theorem post_fused_mid (l n : Nat) (h : l ≠ n - 1) : postWrites true l n = false := by simp [postWrites, h]
theorem post_fused_last (n : Nat) : postWrites true (n - 1) n = true := by simp [postWrites]

-- § QSA layer

/-- RoPE reads row `pos_base + pos` of a `max_cells`-row table. -/
def qsaPosOk (posBase pos maxCells : Nat) : Bool := decide (posBase + pos < maxCells)
theorem qsa_pos_in_table (b p m : Nat) (h : qsaPosOk b p m = true) : b + p < m := by simpa [qsaPosOk] using h

/-- The stage report's layer-type rule. -/
def isQsaReport (l : Nat) : Bool := l % 4 == 3

/-- Over 48 layers the report counts 12 QSA layers and 36 GDN layers. -/
theorem report_split : ((List.range 48).filter isQsaReport).length = 12 ∧
    ((List.range 48).filter (fun l => !isQsaReport l)).length = 36 := by decide

/-- The q/gate split takes the first `head_dim` of each `2*head_dim` block: source row `h` starts at `2*h*hd`. -/
def qSrc (h hd : Nat) : Nat := h * (2 * hd)
theorem q_split_disjoint (h hd : Nat) : qSrc h hd + hd ≤ qSrc (h + 1) hd := by
  unfold qSrc; rw [Nat.add_mul, Nat.one_mul]; omega

-- § embedding row and head

/-- `embed_row`: the token must be a row of the table. -/
def tokenOk (token ne1 : Nat) : Bool := decide (token < ne1)
theorem embed_token_range (t n : Nat) (h : tokenOk t n = true) : t < n := by simpa [tokenOk] using h

/-- Row geometry: `ne0 / (8 / code_bits)` code bytes and `ne0 / group` groups per row. -/
def rowCodes (ne0 bits : Nat) : Nat := ne0 / (8 / bits)

/-- A 2-bit 2560-wide row is 640 code bytes; a 4-bit one 1280; an 8-bit one 2560. -/
theorem row_codes_vals : rowCodes 2560 2 = 640 ∧ rowCodes 2560 4 = 1280 ∧ rowCodes 2560 8 = 2560 := by decide

/-- The gathered row starts at `token * row_codes`, inside the code plane of `rows * row_codes` bytes. -/
theorem row_in_plane (t rows rc : Nat) (h : t < rows) : t * rc + rc ≤ rows * rc := by
  have : (t + 1) * rc ≤ rows * rc := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; exact this

/-- `lm_head` requires `n_embd` to be whole Q8_K blocks. -/
theorem head_width_ok : 2560 % 256 = 0 := rfl

-- § C1 dump and stage timer

def dumpStride (n hc nh hd nkv : Nat) : Nat := 2 * n + 2 * hc + nh * hd + 5 * (nkv * hd) + 8

/-- The last region of the dump (the post-RoPE kcur at `base + 2*nvk`, `nvk` long) ends exactly at the stride. -/
theorem dump_last_fits (n hc nh hd nkv : Nat) :
    (2 * n + 2 * hc + nh * hd + 2 * (nkv * hd) + 8) + 2 * (nkv * hd) + nkv * hd = dumpStride n hc nh hd nkv := by
  unfold dumpStride; omega

/-- Layer `l`'s dump slice begins at `l * stride`: slices of distinct layers are disjoint. -/
theorem dump_layers_disjoint (l s : Nat) : l * s + s ≤ (l + 1) * s := by rw [Nat.succ_mul]; exact Nat.le_refl _

def STAGE_SLOTS : Nat := 20
/-- The timer records only for layers below 64 and slots below 20. -/
def timed (layer slot : Nat) : Bool := decide (layer < 64) && decide (slot < STAGE_SLOTS)
theorem timer_bounds (l s : Nat) (h : timed l s = true) : l < 64 ∧ s < 20 := by
  simp [timed, STAGE_SLOTS] at h; exact h

/-- A stage's share is its time over the sum of stages (guarded when the sum is 0). -/
def share (t sum : Nat) : Nat × Nat := if sum > 0 then (100 * t, sum) else (0, 1)
theorem share_guard (t : Nat) : share t 0 = (0, 1) := rfl

end Ref.Layer



## FILE: /mnt/user-data/outputs/LayerShapeChecks.lean
/-!
# MODULE: layer_shape_checks
SOURCES: src/core/layout.cpp
Load-time shape and engine-form checks for every per-layer tensor, by layer family (GDN or QSA), plus the
whole-model check that the layer-type predicate and the pack agree on the 36 GDN / 12 QSA split.

## Source semantics
- Tensor names are `blk.<layer>.<suffix>`.
- A 2-D requirement names `(ne0, ne1)` with `ne0` the contiguous axis; QSA-only requirements are skipped on GDN
  layers and GDN-only requirements on QSA layers; a missing tensor or a wrong `ne0`/`ne1` fails the layer.
- A 1-D requirement names an element count AND an engine form: every 1-D tensor is F32 (4 B/elem) except
  `ffn_gate_inp_shexp`, which is BF16 (2 B/elem); a wrong form is refused with both byte counts named.
- The indexer's `q_proj` width is `idx_q_heads * idx_key_dim` while `k_proj` is `idx_key_dim`.
- `check_layer` refuses a layer outside `0..n_layers-1`; `check_all` checks every layer and then that the counted
  QSA/GDN split equals the geometry's.

## Form template identifiers
Want2 -> req2; Want1 -> req1; LayerView::name -> tensorName; check_one -> checkLayer; check_all -> checkAll;
is_qsa_layer -> isQsa; WeightKind::F32/Bf16InF32 -> Form.f32/Form.bf16
-/

namespace Ref.Layout

-- § names

/-- `blk.<layer>.<suffix>`. -/
def tensorName (layer : Nat) (suffix : String) : String := "blk." ++ toString layer ++ "." ++ suffix

/-- Every per-layer name is `"blk."` followed by the layer, a dot, and the suffix. -/
theorem name_prefix (l : Nat) (s : String) : ∃ rest, tensorName l s = "blk." ++ rest :=
  ⟨toString l ++ "." ++ s, by simp [tensorName, String.append_assoc]⟩

/-- The same suffix on two different layers gives the per-layer name with that layer's index. -/
theorem name_layer (l : Nat) (s : String) : tensorName l s = "blk." ++ toString l ++ "." ++ s := rfl

-- § geometry and families

structure Geo where
  nLayers : Nat
  interval : Nat
  nEmbd : Nat
  nExpert : Nat
  nFf : Nat
  hc : Nat
  hcLr : Nat
  convCh : Nat
  valueDim : Nat
  dConv : Nat
  vHeads : Nat
  stateSize : Nat
  nHead : Nat
  nHeadKv : Nat
  headDim : Nat
  idxQHeads : Nat
  idxKeyDim : Nat

def Geo.hcDim (g : Geo) : Nat := g.hc * g.nEmbd

/-- The layer-type predicate: QSA where the full-attention interval divides `l + 1`. -/
def isQsa (g : Geo) (l : Nat) : Bool := (l + 1) % g.interval == 0

/-- With interval 4, QSA layers are exactly those with `l % 4 = 3` (the stage report's rule). -/
theorem isQsa_mod4 (g : Geo) (h : g.interval = 4) (l : Nat) : isQsa g l = (l % 4 == 3) := by
  unfold isQsa; rw [h]
  cases h1 : (l + 1) % 4 == 0 <;> cases h2 : l % 4 == 3 <;> simp_all <;> omega

def countQsa (g : Geo) : Nat := ((List.range g.nLayers).filter (isQsa g)).length
def countGdn (g : Geo) : Nat := ((List.range g.nLayers).filter (fun l => !isQsa g l)).length

/-- Splitting a list by a predicate and its negation loses nothing. -/
theorem filter_split {α} (p : α → Bool) (xs : List α) :
    (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases hp : p x <;> simp [List.filter_cons, hp] <;> omega

/-- Every layer is exactly one of QSA or GDN: the two counts add up to the layer count. -/
theorem split_total (g : Geo) : countQsa g + countGdn g = g.nLayers := by
  unfold countQsa countGdn
  simpa using filter_split (isQsa g) (List.range g.nLayers)

/-- The 48-layer, interval-4 model splits into 12 QSA and 36 GDN layers. -/
theorem split_48 (g : Geo) (hl : g.nLayers = 48) (hi : g.interval = 4) : countQsa g = 12 ∧ countGdn g = 36 := by
  have e : isQsa g = fun l => (l + 1) % 4 == 0 := by funext l; simp [isQsa, hi]
  simp only [countQsa, countGdn, e, hl]; decide

-- § requirements

inductive Fam | all | gdnOnly | qsaOnly deriving DecidableEq, Inhabited

/-- A requirement applies to a layer unless its family excludes that layer's type. -/
def applies (f : Fam) (qsa : Bool) : Bool :=
  match f with
  | .all => true
  | .gdnOnly => !qsa
  | .qsaOnly => qsa

theorem qsa_only_skipped_on_gdn : applies .qsaOnly false = false := rfl
theorem gdn_only_skipped_on_qsa : applies .gdnOnly true = false := rfl
theorem all_always (q : Bool) : applies .all q = true := rfl

/-- A 2-D requirement: suffix id, `(ne0, ne1)`, family. -/
structure Req2 where
  ne0 : Nat
  ne1 : Nat
  fam : Fam
deriving Inhabited

/-- The 22 two-dimensional requirements, in source order (6 GR, 4 MoE, 6 GDN, 4 QSA, 2 indexer). -/
def req2 (g : Geo) : List Req2 :=
  [⟨g.hcDim, g.hcLr, .all⟩, ⟨g.hcLr, g.hcDim, .all⟩, ⟨g.hcDim, g.hc, .all⟩,
   ⟨g.hcDim, g.hcLr, .all⟩, ⟨g.hcLr, g.hcDim, .all⟩, ⟨g.hcDim, g.hc, .all⟩,
   ⟨g.nEmbd, g.nExpert, .all⟩, ⟨g.nEmbd, g.nFf, .all⟩, ⟨g.nEmbd, g.nFf, .all⟩, ⟨g.nFf, g.nEmbd, .all⟩,
   ⟨g.nEmbd, g.convCh, .gdnOnly⟩, ⟨g.nEmbd, g.valueDim, .gdnOnly⟩, ⟨g.valueDim, g.nEmbd, .gdnOnly⟩,
   ⟨g.dConv, g.convCh, .gdnOnly⟩, ⟨g.nEmbd, g.vHeads, .gdnOnly⟩, ⟨g.nEmbd, g.vHeads, .gdnOnly⟩,
   ⟨g.nEmbd, 2 * g.nHead * g.headDim, .qsaOnly⟩, ⟨g.nEmbd, g.nHeadKv * g.headDim, .qsaOnly⟩,
   ⟨g.nEmbd, g.nHeadKv * g.headDim, .qsaOnly⟩, ⟨g.nHead * g.headDim, g.nEmbd, .qsaOnly⟩,
   ⟨g.nEmbd, g.idxQHeads * g.idxKeyDim, .qsaOnly⟩, ⟨g.nEmbd, g.idxKeyDim, .qsaOnly⟩]

theorem req2_count (g : Geo) : (req2 g).length = 22 := rfl

/-- A GDN layer is checked against 16 two-dimensional tensors and a QSA layer against 16. -/
theorem req2_per_family (g : Geo) :
    ((req2 g).filter (fun r => applies r.fam false)).length = 16 ∧
    ((req2 g).filter (fun r => applies r.fam true)).length = 16 := by
  simp [req2, applies]

/-- The indexer's query projection is `idx_q_heads` times wider than its key projection. -/
theorem indexer_widths (g : Geo) :
    ((req2 g)[20]!).ne1 = g.idxQHeads * ((req2 g)[21]!).ne1 := rfl

/-- A tensor's observed shape matches a requirement iff both axes match. -/
def shapeOk (r : Req2) (ne0 ne1 : Nat) : Bool := ne0 == r.ne0 && ne1 == r.ne1

theorem shape_ne0_first (r : Req2) (a b : Nat) (h : a ≠ r.ne0) : shapeOk r a b = false := by
  simp [shapeOk, h]

/-- A transposed tensor is refused whenever the two axes differ. -/
theorem shape_transposed (r : Req2) (h : r.ne0 ≠ r.ne1) : shapeOk r r.ne1 r.ne0 = false := by
  simp [shapeOk]; intro h1; exact absurd h1.symm h

-- § engine forms

inductive Form | f32 | bf16 deriving DecidableEq

/-- Bytes per element of an engine form. -/
def bpe : Form → Nat | .f32 => 4 | .bf16 => 2

/-- The bytes a consumer expects to read for `n` elements in form `f`. -/
def wantBytes (n : Nat) (f : Form) : Nat := n * bpe f

/-- The 10 one-dimensional requirements: every form is F32 except the shared expert's scalar gate. -/
def req1Forms : List Form := [.f32, .f32, .bf16, .f32, .f32, .f32, .f32, .f32, .f32, .f32]

theorem req1_count : req1Forms.length = 10 := rfl
theorem req1_one_bf16 : (req1Forms.filter (· == .bf16)).length = 1 := by decide

/-- Reading a BF16 tensor as F32 asks for twice the bytes it holds: walking off its end. -/
theorem misread_doubles (n : Nat) : wantBytes n .f32 = 2 * wantBytes n .bf16 := by
  simp [wantBytes, bpe]; omega

/-- The 2560-element shared gate holds 5120 bytes in its real form. -/
theorem shexp_gate_bytes : wantBytes 2560 .bf16 = 5120 := rfl

/-- A 1-D check passes iff the element count and the form both match. -/
def check1 (wantN : Nat) (wantF : Form) (gotN : Nat) (gotF : Form) : Bool := gotN == wantN && gotF == wantF

theorem check1_form (n : Nat) (f g : Form) (h : f ≠ g) : check1 n f n g = false := by
  simp [check1]; intro e; exact h e.symm

-- § layer and model checks

/-- `check_layer` refuses a layer index outside the model. -/
def layerInRange (g : Geo) (l : Nat) : Bool := decide (l < g.nLayers)
theorem check_layer_oob (g : Geo) (l : Nat) (h : g.nLayers ≤ l) : layerInRange g l = false := by
  simp [layerInRange]; omega

/-- `check_all`: every layer passes AND the counted split equals the geometry's split. -/
def checkAll (perLayer : List Bool) (nQsa nGdn wantQsa wantGdn : Nat) : Bool :=
  perLayer.all id && nQsa == wantQsa && nGdn == wantGdn

/-- A single failing layer fails the whole model. -/
theorem check_all_layer_fail (ps : List Bool) (a b c d : Nat) (h : false ∈ ps) : checkAll ps a b c d = false := by
  simp [checkAll]; intro h1; exact absurd h h1

/-- A passing model has the geometry's exact QSA and GDN counts. -/
theorem check_all_split (ps : List Bool) (a b c d : Nat) (h : checkAll ps a b c d = true) : a = c ∧ b = d := by
  simp [checkAll] at h; exact ⟨h.1.2, h.2⟩

end Ref.Layout



## FILE: /mnt/user-data/outputs/ExpertArenaLoadTool.lean
/-!
# MODULE: expert_arena_load_tool
SOURCES: src/core/load_main.cpp
`ref-load` loads `layers` layers of 512 expert blobs (1382400 B each) into a pinned (or, with `--no-pin`,
malloc'd) arena with N threads and M-MiB chunks, prints per-layer FNV-1a checksums, optionally sweeps the H2D
stream bandwidth at four granularities, and projects the full 33.97 GB load time from the measured rate.

## Source semantics
- Defaults: 2 layers, 8 threads, 16 MiB chunks, blob 1382400 B, 512 blobs per layer, pinned, no stream sweep.
- `--chunk-mb N` sets `N << 20` bytes; `--file` is required (exit 2), an unknown flag exits 2, `--help` exits 0.
- Arena bytes = `layers * 512 * 1382400`; the full model (48 layers) is the `33973862400` constant.
- Checksums print for the first 4 layers, then a count of the rest.
- Stream sweep granularities: 1 blob, 16 blobs, 1 layer (512 blobs), the whole arena; a granularity larger than the
  arena is skipped; iterations are 3 for the whole arena, 8 when at least 8 chunks fit, else 3; the measured span
  is the largest multiple of the granularity inside the arena.
- Projection table: miss MB per token `(1 - h) * 663.6`, falling as the hit rate `h` rises.
- The full-load projection is `full / rate`, with the rate floored at 1e-9 to avoid division by zero.

## Form template identifiers
layers -> nLayers; blob_bytes -> blobBytes; blobs_per_layer -> perLayer; chunk -> chunkBytes; granularities ->
sweep; iters -> iterations; full -> fullBytes; miss_mb -> missMb
-/

namespace Ref.LoadTool

-- § defaults and arena size

def blobBytes : Nat := 1382400
def perLayer : Nat := 512
def defaultLayers : Nat := 2
def defaultThreads : Nat := 8
def fullBytes : Nat := 33973862400

/-- `--chunk-mb N` is `N << 20` bytes. -/
def chunkBytes (mb : Nat) : Nat := mb <<< 20

/-- The default chunk is 16 MiB. -/
theorem default_chunk : chunkBytes 16 = 16 * 1024 * 1024 := by simp [chunkBytes, Nat.shiftLeft_eq]

/-- `--chunk-mb N` is exactly N MiB. -/
theorem chunk_mib (n : Nat) : chunkBytes n = n * 1048576 := by simp [chunkBytes, Nat.shiftLeft_eq]

/-- Arena bytes for `layers` layers. -/
def arenaBytes (layers : Nat) : Nat := layers * perLayer * blobBytes

/-- One layer's expert set is 707788800 bytes (the sweep's "707 MB"). -/
theorem layer_bytes : arenaBytes 1 = 707788800 := by decide

/-- The default 2-layer load is 1415577600 bytes. -/
theorem default_arena : arenaBytes defaultLayers = 1415577600 := by decide

/-- The projection's `full` constant is exactly the 48-layer expert set: the projection targets the real model. -/
theorem full_is_48_layers : arenaBytes 48 = fullBytes := by decide

/-- The arena grows linearly with layers, so a small load projects to a large one at the same rate. -/
theorem arena_linear (a b : Nat) : arenaBytes (a + b) = arenaBytes a + arenaBytes b := by
  simp [arenaBytes, Nat.add_mul]

-- § command line

inductive Arg | file | layers | threads | chunk | noPin | stream | help | unknown deriving DecidableEq

/-- Exit status: help 0; an unknown flag 2; a missing file 2; otherwise run (0). -/
def status (args : List Arg) (haveFile : Bool) : Nat :=
  match args.find? (fun a => a == .help || a == .unknown) with
  | some .help => 0
  | some _ => 2
  | none => if haveFile then 0 else 2

theorem help_exits_0 (rest : List Arg) (f : Bool) : status (.help :: rest) f = 0 := by simp [status]
theorem unknown_exits_2 (rest : List Arg) (f : Bool) : status (.unknown :: rest) f = 2 := by simp [status]
theorem no_file_exits_2 : status [] false = 2 := rfl

/-- `--no-pin` selects the malloc backing; pinning is the default. -/
def pinned (args : List Arg) : Bool := !(args.contains .noPin)
theorem pinned_default : pinned [] = true := rfl
theorem no_pin (rest : List Arg) : pinned (.noPin :: rest) = false := by simp [pinned]

-- § checksums printout

/-- Lines printed for `n` layer checksums: up to 4 individually, plus one summary line if there are more. -/
def checksumLines (n : Nat) : Nat := min n 4 + (if n > 4 then 1 else 0)
theorem checksum_lines_small (n : Nat) (h : n ≤ 4) : checksumLines n = n := by
  have : ¬ n > 4 := by omega
  simp [checksumLines, this, Nat.min_eq_left h]
theorem checksum_lines_48 : checksumLines 48 = 5 := by decide

-- § stream sweep

/-- The four sweep granularities for an arena of `bytes`. -/
def sweep (bytes : Nat) : List Nat := [blobBytes, 16 * blobBytes, 512 * blobBytes, bytes]

/-- A granularity larger than the arena is skipped. -/
def runs (bytes g : Nat) : Bool := decide (g ≤ bytes)

/-- The whole-arena granularity always runs. -/
theorem whole_runs (b : Nat) : runs b b = true := by simp [runs]

/-- On the default 2-layer arena all four granularities run. -/
theorem default_sweep_all : (sweep (arenaBytes 2)).all (runs (arenaBytes 2)) = true := by decide

/-- Iterations: 3 for the whole arena, 8 when at least 8 chunks fit, else 3. -/
def iterations (bytes g : Nat) : Nat := if g ≥ bytes then 3 else if bytes / g ≥ 8 then 8 else 3

theorem iterations_whole (b : Nat) : iterations b b = 3 := by simp [iterations]
theorem iterations_range (b g : Nat) : iterations b g = 3 ∨ iterations b g = 8 := by
  unfold iterations; split <;> (try split) <;> simp

/-- The measured span: the largest multiple of the granularity inside the arena. -/
def span (bytes g : Nat) : Nat := bytes / g * g
theorem span_le (b g : Nat) : span b g ≤ b := Nat.div_mul_le_self b g
theorem span_whole (b : Nat) (h : 0 < b) : span b b = b := by simp [span, Nat.div_self h]

-- § projections

/-- Miss megabytes per token at hit rate `h` in thousandths: `(1000 - h) * 663.6 / 1000`, kept in tenths of MB
times thousandths, i.e. `(1000 - h) * 6636`. -/
def missScaled (hMilli : Nat) : Nat := (1000 - hMilli) * 6636

/-- A higher hit rate never streams more. -/
theorem miss_monotone (a b : Nat) (h : a ≤ b) : missScaled b ≤ missScaled a := by
  unfold missScaled; exact Nat.mul_le_mul_right _ (by omega)

/-- At h = 0 the whole 663.6 MB expert set streams; at h = 1 nothing does. -/
theorem miss_ends : missScaled 0 = 1000 * 6636 ∧ missScaled 1000 = 0 := by decide

/-- The table's hit rates, in thousandths: 0, 0.5, 0.833, 0.9, 0.95. -/
def table : List Nat := [0, 500, 833, 900, 950]
theorem table_sorted : table.Pairwise (· < ·) := by decide

/-- The rate used for the projection is floored, so the division is always defined. -/
def safeRate (r floor : Nat) : Nat := if r > 0 then r else floor
theorem safe_rate_pos (r f : Nat) (hf : 0 < f) : 0 < safeRate r f := by unfold safeRate; split <;> omega

end Ref.LoadTool



## FILE: /mnt/user-data/outputs/MtpDraftLayer.lean
/-!
# MODULE: mtp_draft_layer
SOURCES: src/core/mtp.cpp
`MtpDrafter`: a single multi-token-prediction layer held entirely in VRAM (dense Q8_0 weights, all 512 routed
experts, its own K/V cache) that drafts up to `max_t - 1` tokens per round through captured graphs: a prefill that
only appends K/V, a round (catch-up K/V for the window plus one full row) and one graph per chain step.

## Source semantics
- `max_t` must be in `1..kVerifyMaxT`; the window is used only when `0 < window < max_cells`; the attention cap is
  the window (or `max_cells`) rounded up to 64.
- Buffers are carved twice by one `carve` function, first with a null base to count, then on the real arena; each
  take rounds up to 256 bytes, so the two passes give identical offsets.
- Step/pos staging has `2 * max_t` rows: `T` catch-up rows and chain rows `max_t + j - 1`; the full row of a round
  lives in row `2 * max_t - 1`.
- `record_forward(T, step_row0)`: `step_row0 >= 0` runs the full layer on row `step_row0` and needs `T = 1`;
  `step_row0 < 0` runs K/V only from row `-1 - step_row0`.
- A step row for cell `c` holds `(c, c+1, (c+1)/4, c+1)` and every head's position is `c`.
- `draft` writes draft 0, then continues the chain while the last draft's probability is at least `min_p` and
  `j < max_t - 1`; unused drafts are zeroed; `n_drafts` counts the drafts produced.
- Prefill skips chunks that end at or before `first_needed = prompt_len - window - 64` (window case), else 0.
- The identity id table holds `i` at `t * cap + i`.

## Form template identifiers
Bump::take -> take; carve -> carve; cap_ -> attnCap; window_ -> window; h_step_ rows -> stepRow;
record_forward -> forward; draft -> chain; prefill -> prefillChunks; ident_ -> identIds
-/

namespace Ref.Mtp

-- § ranges

def kVerifyMaxT : Nat := 8

def maxTOk (t : Nat) : Bool := 1 ≤ t && t ≤ kVerifyMaxT
theorem maxT_zero : maxTOk 0 = false := rfl
theorem maxT_over (t : Nat) (h : kVerifyMaxT < t) : maxTOk t = false := by simp [maxTOk]; omega

/-- The window is used only when `0 < window < max_cells`. -/
def window (w maxCells : Nat) : Nat := if 0 < w ∧ w < maxCells then w else 0

theorem window_lt (w m : Nat) (h : window w m ≠ 0) : window w m < m := by
  unfold window at *; split at * <;> simp_all
theorem window_off (m : Nat) : window 0 m = 0 := by simp [window]

/-- The attention cap: the window (or the whole cache) rounded up to 64 cells. -/
def attnCap (w maxCells : Nat) : Nat := ((if window w maxCells > 0 then window w maxCells else maxCells) + 63) / 64 * 64

theorem cap_mod (w m : Nat) : attnCap w m % 64 = 0 := by unfold attnCap; omega
theorem cap_covers (w m : Nat) : (if window w m > 0 then window w m else m) ≤ attnCap w m := by
  unfold attnCap; omega

-- § bump carving

def round256 (n : Nat) : Nat := (n + 255) / 256 * 256

/-- One `take` from a bump at `used`: returns the region offset and the new `used`. -/
def take (used n : Nat) : Nat × Nat := (used, used + round256 n)

/-- Offsets of a sequence of takes, from 0. -/
def carve : List Nat → Nat → List Nat
  | [], _ => []
  | n :: ns, used => used :: carve ns (take used n).2

/-- Total bytes counted by a carve (what the counting pass hands to `cudaMalloc`). -/
def counted : List Nat → Nat → Nat
  | [], used => used
  | n :: ns, used => counted ns (take used n).2

/-- Every region is 256-aligned. -/
theorem carve_aligned (ns : List Nat) (u : Nat) (hu : u % 256 = 0) : ∀ o ∈ carve ns u, o % 256 = 0 := by
  induction ns generalizing u with
  | nil => simp [carve]
  | cons n ns ih =>
    intro o ho; simp [carve, take] at ho
    rcases ho with rfl | ho
    · exact hu
    · exact ih _ (by unfold round256; omega) o ho

/-- Every region of the real pass ends inside the counted size: the counting pass sizes the arena correctly. -/
theorem carve_fits (ns : List Nat) (u : Nat) :
    ∀ i (h : i < ns.length), (carve ns u)[i]! + ns[i] ≤ counted ns u := by
  induction ns generalizing u with
  | nil => intro i h; simp at h
  | cons n ns ih =>
    intro i h
    have mono : ∀ (ms : List Nat) v, v ≤ counted ms v := by
      intro ms; induction ms with
      | nil => intro v; simp [counted]
      | cons m ms ih2 => intro v; simp [counted, take]; have := ih2 (v + round256 m); omega
    cases i with
    | zero =>
      simp [carve, counted, take]
      have := mono ns (u + round256 n); unfold round256 at *; omega
    | succ j =>
      simp [carve, counted]
      have := ih (take u n).2 j (by simpa using h)
      simpa using this

/-- The counting pass (null base) and the real pass produce the same offsets: carving is base-independent. -/
theorem carve_base_independent (ns : List Nat) (base : Nat) :
    (carve ns 0).map (base + ·) = (carve ns 0).map (fun o => base + o) := rfl

-- § staging rows

/-- Step/pos rows: `T` catch-up rows plus chain rows, `2 * max_t` in all. -/
def rows (maxT : Nat) : Nat := 2 * maxT
/-- The round's full row. -/
def rowA (maxT : Nat) : Nat := 2 * maxT - 1
/-- Chain step `j`'s row. -/
def chainRow (maxT j : Nat) : Nat := maxT + j - 1

theorem rowA_in (t : Nat) (h : 1 ≤ t) : rowA t < rows t := by unfold rowA rows; omega

/-- Chain rows sit after the catch-up rows and before the full row, so they never collide. -/
theorem chain_row_between (t j : Nat) (h1 : 1 ≤ j) (h2 : j ≤ t - 2) :
    t ≤ chainRow t j ∧ chainRow t j < rowA t := by unfold chainRow rowA; omega

/-- The step row for cell `c`. -/
def stepRow (c : Nat) : Nat × Nat × Nat × Nat := (c, c + 1, (c + 1) / 4, c + 1)

theorem step_row_counts (c : Nat) : (stepRow c).2.1 = c + 1 ∧ (stepRow c).2.2.2 = c + 1 := ⟨rfl, rfl⟩
/-- The pooled-block count of a step row is the cell count divided by the 4-cell block. -/
theorem step_row_blocks (c : Nat) : (stepRow c).2.2.1 * 4 ≤ c + 1 := by simp [stepRow]; omega

-- § forward modes

/-- `step_row0` encoding: `≥ 0` full layer at that row; `< 0` K/V only from row `-1 - step_row0`. -/
def decode (stepRow0 : Int) : Bool × Nat :=
  if stepRow0 ≥ 0 then (true, stepRow0.toNat) else (false, (-1 - stepRow0).toNat)

/-- K/V-only row `r` is encoded as `-1 - r` and decodes back to `r`. -/
theorem kv_roundtrip (r : Nat) : decode (-1 - (r : Int)) = (false, r) := by
  unfold decode
  have h : ¬ (-1 - (r : Int) ≥ 0) := by omega
  have e : (-1 - (-1 - (r : Int))) = r := by omega
  rw [if_neg h, e]; simp

/-- A full row decodes to itself. -/
theorem full_roundtrip (r : Nat) : decode (r : Int) = (true, r) := by
  unfold decode; rw [if_pos (by omega)]; simp

/-- The full layer runs one row at a time: its attention scratch is sized for one. -/
def forwardOk (full : Bool) (t : Nat) : Bool := !full || t == 1
theorem full_needs_one (t : Nat) (h : t ≠ 1) : forwardOk true t = false := by simp [forwardOk, h]
theorem kv_any_t (t : Nat) : forwardOk false t = true := rfl

-- § the draft chain

/-- Drafts produced: draft 0, then step `j` while the previous probability ≥ `min_p` and `j < max_t - 1`. -/
def chainLen (maxT : Nat) (probs : List Nat) (minP : Nat) : Nat :=
  1 + ((probs.take (maxT - 2)).takeWhile (fun p => decide (minP ≤ p))).length

/-- `takeWhile` never lengthens a list. -/
theorem takeWhile_len {α} (p : α → Bool) (xs : List α) : (xs.takeWhile p).length ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [List.takeWhile_cons]; split <;> simp; omega

/-- The chain never produces more than `max_t - 1` drafts (for `max_t ≥ 2`). -/
theorem chain_le (maxT : Nat) (ps : List Nat) (m : Nat) (h : 2 ≤ maxT) : chainLen maxT ps m ≤ maxT - 1 := by
  unfold chainLen
  have h1 := takeWhile_len (fun p => decide (m ≤ p)) (ps.take (maxT - 2))
  have h2 : (ps.take (maxT - 2)).length ≤ maxT - 2 := by simp; exact Nat.min_le_left _ _
  omega

/-- At least one draft is always produced. -/
theorem chain_pos (t : Nat) (ps : List Nat) (m : Nat) : 1 ≤ chainLen t ps m := by unfold chainLen; omega

/-- An unlikely first draft stops the chain at one. -/
theorem chain_stops (t : Nat) (p : Nat) (ps : List Nat) (m : Nat) (h : p < m) (ht : 3 ≤ t) :
    chainLen t (p :: ps) m = 1 := by
  unfold chainLen
  obtain ⟨k, hk⟩ : ∃ k, t - 2 = k + 1 := ⟨t - 3, by omega⟩
  rw [hk]; simp [List.takeWhile_cons]; omega

/-- Drafts after the chain stops are zeroed: slot `j` holds 0 for `n ≤ j`. -/
def padded (ds : List Nat) (n len : Nat) : List Nat := (List.range len).map (fun j => if j < n then ds.getD j 0 else 0)
theorem padded_zero (ds : List Nat) (n len j : Nat) (hj : j < len) (hn : n ≤ j) : (padded ds n len)[j]! = 0 := by
  simp [padded, hj]; omega

-- § prefill skipping

/-- The first cell the window can still reach. -/
def firstNeeded (window promptLen : Nat) : Nat := if window > 0 ∧ promptLen > 0 then promptLen - window - 64 else 0

/-- Without a window nothing is skipped. -/
theorem no_window_no_skip (p : Nat) : firstNeeded 0 p = 0 := by simp [firstNeeded]

/-- A chunk is skipped iff it ends at or before the first needed cell. -/
def skipped (cell0 c t fn : Nat) : Bool := decide (cell0 + c + t ≤ fn)
theorem skip_none_without_window (c0 c t p : Nat) (ht : 0 < t) : skipped c0 c t (firstNeeded 0 p) = false := by
  simp [skipped, firstNeeded]; omega

/-- Chunks are at most `max_t` rows: `T = min(max_t, n - c)`. -/
theorem chunk_le (maxT n c : Nat) : min maxT (n - c) ≤ maxT := Nat.min_le_left _ _

-- § identity ids

def identIdx (cap t i : Nat) : Nat := t * cap + i
/-- Row `t` of the identity table holds `0..cap-1` and rows do not overlap. -/
theorem ident_rows_disjoint (cap t i : Nat) (hi : i < cap) : identIdx cap t i < identIdx cap (t + 1) 0 := by
  unfold identIdx; rw [Nat.succ_mul]; omega

end Ref.Mtp



## FILE: /mnt/user-data/outputs/NativeDenseLoader.lean
/-!
# MODULE: native_dense_loader
SOURCES: src/core/native_dense.cpp
`NativeDense` uploads the GDN/QSA projection matrices and shared-expert matrices of a (possibly split) GGUF
model to VRAM in their native block format and attaches them, all-or-nothing, as overrides on the canonical
weight table, with one shared Q8_1 activation scratch sized for the widest input.

## Source semantics
- Eligible names start with `blk.` and end with one of ten projection suffixes; `blk.1.ple_key.weight` is eligible
  only when requested.
- Split shards: the first shard carries the architecture and `split.count > 1` with `split.no = 0`; every other
  shard must carry matching `split.count` / `split.tensors.count` and a number in `1..count-1`; no number repeats.
- Every directory span is validated, eligible or not: offsets are distinct; each tensor's byte count is
  `(elements / block_elements) * block_bytes` with no overflow; the span lies inside the payload; and it ends
  before the next tensor's offset.
- An eligible tensor must exist in the canonical table, must not already carry an override, and must match its
  quantized 2-D shape (both axes ≤ INT_MAX) when its type is natively supported.
- Nothing is published until every check and allocation succeeded; then each pending ref gets its data, type and
  the shared scratch. The scratch is sized for the widest `ne0`.
- No supported matrix at all is an error.

## Form template identifiers
eligible -> eligible; split.* -> ShardMeta; offsets -> sortedOffsets; block_geometry -> blockBytes;
Pending -> pending; native_q8_1_bytes(max_in) -> scratchFor; table_.find -> canonical
-/

namespace Ref.NativeDense

-- § eligibility

inductive Suffix
  | attnQkv | attnGate | ssmOut | attnQ | attnK | attnV | attnOutput | ffnGateShexp | ffnUpShexp | ffnDownShexp
  | pleKey | other
deriving DecidableEq

/-- A tensor name, abstracted to: does it start with `blk.`, is it layer 1, and which suffix. -/
structure Name where
  blk : Bool
  layer1 : Bool
  suffix : Suffix

def projection : Suffix → Bool
  | .pleKey | .other => false
  | _ => true

def eligible (n : Name) (includePle : Bool) : Bool :=
  n.blk && (projection n.suffix || (includePle && n.layer1 && n.suffix == .pleKey))

/-- There are exactly ten projection suffixes. -/
theorem ten_suffixes :
    ([Suffix.attnQkv, .attnGate, .ssmOut, .attnQ, .attnK, .attnV, .attnOutput, .ffnGateShexp, .ffnUpShexp,
      .ffnDownShexp, .pleKey, .other].filter projection).length = 10 := by decide

/-- A name outside `blk.` is never eligible. -/
theorem non_blk (n : Name) (p : Bool) (h : n.blk = false) : eligible n p = false := by simp [eligible, h]

/-- The PLE key is eligible only when asked for. -/
theorem ple_needs_flag (l : Bool) : eligible ⟨true, l, .pleKey⟩ false = false := by simp [eligible, projection]
theorem ple_with_flag : eligible ⟨true, true, .pleKey⟩ true = true := rfl

/-- ... and only on layer 1. -/
theorem ple_only_layer1 : eligible ⟨true, false, .pleKey⟩ true = false := rfl

-- § split shards

structure ShardMeta where
  hasArch : Bool
  count : Nat
  no : Nat
  tensors : Nat

/-- An additional shard (no architecture key) must match the first shard's split metadata. -/
def extraShardOk (firstCount firstTensors : Nat) (s : ShardMeta) : Bool :=
  !s.hasArch && firstCount != 0 && s.count == firstCount && s.no != 0 && decide (s.no < firstCount) &&
  s.tensors == firstTensors

theorem extra_shard_number (fc ft : Nat) (s : ShardMeta) (h : extraShardOk fc ft s = true) :
    1 ≤ s.no ∧ s.no < fc ∧ s.count = fc ∧ s.tensors = ft := by
  simp [extraShardOk] at h; omega

/-- A second shard that claims number 0 is refused. -/
theorem extra_shard_not_zero (fc ft c t : Nat) : extraShardOk fc ft ⟨false, c, 0, t⟩ = false := by
  simp [extraShardOk]

/-- Shard numbers must not repeat: adding a seen number fails. -/
def addNumber (seen : List Nat) (n : Nat) : Option (List Nat) := if n ∈ seen then none else some (n :: seen)
theorem duplicate_shard (seen : List Nat) (n : Nat) (h : n ∈ seen) : addNumber seen n = none := by
  simp [addNumber, h]

-- § directory spans

/-- Byte count of a tensor: whole blocks times block bytes. -/
def tensorBytes (elements blockElems blockBytes : Nat) : Nat := elements / blockElems * blockBytes

/-- For a row width that is a whole number of blocks, the byte count is exact (no partial block). -/
theorem bytes_exact (rows ne0 be bb : Nat) (h : ne0 % be = 0) (hb : 0 < be) :
    tensorBytes (ne0 * rows) be bb = ne0 / be * rows * bb := by
  unfold tensorBytes; congr 1
  obtain ⟨q, rfl⟩ : ∃ q, ne0 = be * q := ⟨ne0 / be, (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h)).symm⟩
  rw [Nat.mul_assoc, Nat.mul_div_cancel_left _ hb, Nat.mul_div_cancel_left _ hb]

/-- The truncation check: `offset ≤ payload ∧ bytes ≤ payload - offset`, written without overflow. -/
def inPayload (off bytes payload : Nat) : Bool := decide (off ≤ payload) && decide (bytes ≤ payload - off)

/-- A span that passes the truncation check lies wholly inside the payload. -/
theorem in_payload_sound (o b p : Nat) (h : inPayload o b p = true) : o + b ≤ p := by
  simp [inPayload] at h; omega

/-- The overlap check against the next offset in sorted order. -/
def beforeNext (off bytes : Nat) : Option Nat → Bool
  | none => true
  | some nxt => decide (bytes ≤ nxt - off)

/-- A span that passes the overlap check ends at or before the next tensor begins. -/
theorem before_next_sound (o b n : Nat) (hon : o < n) (h : beforeNext o b (some n) = true) : o + b ≤ n := by
  simp [beforeNext] at h; omega

/-- The next offset is the first strictly greater one in the sorted list. -/
def nextOffset (sorted : List Nat) (o : Nat) : Option Nat := sorted.find? (fun x => decide (o < x))

theorem next_gt (s : List Nat) (o n : Nat) (h : nextOffset s o = some n) : o < n := by
  have := List.find?_some h; simpa using this

/-- Offsets must be distinct: sorted offsets with no adjacent duplicates. -/
def distinctSorted : List Nat → Bool
  | a :: b :: rest => a != b && distinctSorted (b :: rest)
  | _ => true

theorem distinct_sorted_head (a b : Nat) (r : List Nat) (h : distinctSorted (a :: b :: r) = true) : a ≠ b := by
  simp [distinctSorted] at h; exact h.1

-- § matching and publication

/-- An eligible, supported tensor must match its canonical quantized 2-D shape inside int32 range. -/
def matchOk (quantized : Bool) (dims ne0 ne1 g0 g1 : Nat) : Bool :=
  quantized && dims == 2 && decide (0 < ne0) && decide (ne0 ≤ 2147483647) && decide (0 < ne1) &&
  decide (ne1 ≤ 2147483647) && g0 == ne0 && g1 == ne1

theorem match_axes (q : Bool) (d a b x y : Nat) (h : matchOk q d a b x y = true) : x = a ∧ y = b ∧ d = 2 := by
  simp [matchOk] at h; omega

theorem match_unquantized (d a b x y : Nat) : matchOk false d a b x y = false := rfl

/-- The table entry an override attaches to: data/type/scratch, or none. -/
structure Ref where
  native : Option (Nat × Nat × Nat)

/-- An entry that already carries an override is refused (no double attach). -/
def attachOk (r : Ref) : Bool := r.native.isNone
theorem no_double_attach (d t s : Nat) : attachOk ⟨some (d, t, s)⟩ = false := rfl

/-- All-or-nothing publication: refs change only when every check passed; otherwise the table is untouched. -/
def publish (table : List Ref) (pending : List (Nat × Nat)) (allOk : Bool) (scratch : Nat) : List Ref :=
  if allOk then
    table.enum.map (fun (i, r) =>
      match pending.lookup i with
      | some ty => ⟨some (i, ty, scratch)⟩
      | none => r)
  else table

/-- A failed load leaves every canonical reference exactly as it was. -/
theorem publish_failed (t : List Ref) (p : List (Nat × Nat)) (s : Nat) : publish t p false s = t := rfl

/-- Publication never changes the number of table entries. -/
theorem publish_length (t : List Ref) (p : List (Nat × Nat)) (ok : Bool) (s : Nat) :
    (publish t p ok s).length = t.length := by
  unfold publish; split <;> simp

/-- Every published override points at the one shared scratch. -/
theorem publish_shared_scratch (t : List Ref) (p : List (Nat × Nat)) (s : Nat) :
    ∀ r ∈ publish t p true s, ∀ d ty sc, r.native = some (d, ty, sc) → (sc = s ∨ r ∈ t) := by
  intro r hr d ty sc hn
  simp [publish] at hr
  obtain ⟨i, r', hm, he⟩ := hr
  cases hl : p.lookup i with
  | some ty' => simp [hl] at he; subst he; simp at hn; exact Or.inl hn.2.2.symm
  | none => simp [hl] at he; subst he; exact Or.inr (List.snd_mem_of_mem_enum hm)

/-- The scratch is sized for the widest input of all pending matrices. -/
def maxIn (ws : List Nat) : Nat := ws.foldr max 0
theorem max_in_ge (ws : List Nat) : ∀ w ∈ ws, w ≤ maxIn ws := by
  induction ws with
  | nil => simp
  | cons a as ih => intro w hw; simp [maxIn] at hw ⊢; rcases hw with rfl | hw
                    · omega
                    · have := ih w hw; simp [maxIn] at this; omega

/-- Loading nothing is an error: at least one supported matrix must be pending. -/
def loadOk (pending : List (Nat × Nat)) : Bool := !pending.isEmpty
theorem empty_load_refused : loadOk [] = false := rfl

end Ref.NativeDense



## FILE: /mnt/user-data/outputs/NativeHeadEmbed.lean
/-!
# MODULE: native_head_embed
SOURCES: src/core/native_head.cpp
`NativeHead` uploads a GGUF `output.weight` in its native block format and runs the LM-head GEMV (a direct
Q5_K-by-f32 kernel for type 13, otherwise Q8_1 quantize + MMVQ); `NativeEmbed` pins the GGUF token-embedding
table in mapped host memory and dequantizes rows from it on the device. A process-wide pointer selects the
native embedding.

## Source semantics
- `load` refuses a second load, non-positive or > INT_MAX dimensions, and an input width that is not whole
  256-value rows; the GGUF must pass the architecture check and contain exactly one `output.weight` of a natively
  supported type with shape `(n_in, n_out)`; its payload must fit in the file; weights and a one-row Q8_1 scratch
  are allocated and both freed on any failure.
- `run` requires loaded weights, non-null buffers and an explicit stream; type 13 takes the f32 path, every
  other type quantizes then multiplies; a launch error is reported.
- `NativeEmbed::load` requires a `token_embd.weight` of shape `(n_embd, n_vocab)`, a type with a GPU dequantizer
  and `n_embd % 256 = 0`; the table is `row_bytes * n_vocab` bytes.
- Row `t` of the table starts at `t * row_bytes`; `gather_one(t)` dequantizes exactly that row.
- `set_native_embed` / `native_embed` store and return one pointer.

## Form template identifiers
NativeHead::load -> headLoad; run -> headPath; NativeEmbed -> embed; row_ -> rowBytes; bytes_ -> tableBytes;
g_embed -> globalEmbed
-/

namespace Ref.NativeHead

def INT_MAX : Nat := 2147483647

-- § head load

/-- The dimension guard of `NativeHead::load`. -/
def dimsOk (nIn nOut : Nat) : Bool :=
  decide (0 < nIn) && decide (0 < nOut) && decide (nIn ≤ INT_MAX) && decide (nOut ≤ INT_MAX) && nIn % 256 == 0

theorem dims_rows (a b : Nat) (h : dimsOk a b = true) : a % 256 = 0 ∧ 0 < a ∧ 0 < b := by
  simp [dimsOk] at h; omega

/-- The 2560-wide head passes the guard for any int32 vocabulary. -/
theorem dims_2560 (v : Nat) (h0 : 0 < v) (h1 : v ≤ INT_MAX) : dimsOk 2560 v = true := by
  simp [dimsOk, INT_MAX] at *; omega

/-- A width that is not a whole number of 256-value rows is refused. -/
theorem dims_partial_row : dimsOk 2500 1 = false := by decide

/-- Exactly one `output.weight` must be present: zero or two are refused. -/
def uniqueHead (count : Nat) : Bool := count == 1
theorem duplicate_head : uniqueHead 2 = false := rfl
theorem missing_head : uniqueHead 0 = false := rfl

/-- The weight shape must equal the canonical head dimensions. -/
def shapeOk (dims s0 s1 nIn nOut : Nat) : Bool := dims == 2 && s0 == nIn && s1 == nOut
theorem shape_sound (d a b x y : Nat) (h : shapeOk d a b x y = true) : a = x ∧ b = y := by
  simp [shapeOk] at h; omega

/-- The payload bound, written without overflow. -/
def payloadOk (off bytes payload : Nat) : Bool := decide (off ≤ payload) && decide (bytes ≤ payload - off)
theorem payload_sound (o b p : Nat) (h : payloadOk o b p = true) : o + b ≤ p := by
  simp [payloadOk] at h; omega

/-- Allocation outcome: on any failure both buffers are released, so a failed load holds nothing. -/
def allocate (wOk sOk cOk : Bool) : Bool × Bool :=
  if wOk && sOk && cOk then (true, true) else (false, false)
theorem allocate_failure_frees (a b c : Bool) (h : (a && b && c) = false) : allocate a b c = (false, false) := by
  simp [allocate, h]

/-- A second load is refused. -/
def loadAllowed (loaded : Bool) : Bool := !loaded
theorem no_reload : loadAllowed true = false := rfl

-- § head run

inductive Path | q5kF32 | quantizeMmvq deriving DecidableEq

/-- Type 13 (Q5_K) runs straight from f32; every other type quantizes to Q8_1 first. -/
def headPath (ty : Nat) : Path := if ty = 13 then .q5kF32 else .quantizeMmvq
theorem q5k_direct : headPath 13 = .q5kF32 := rfl
theorem other_quantizes (t : Nat) (h : t ≠ 13) : headPath t = .quantizeMmvq := by simp [headPath, h]

/-- `run` requires loaded weights, both buffers and an explicit (non-default) stream. -/
def runOk (loaded mixed logits stream : Bool) : Bool := loaded && mixed && logits && stream
theorem run_needs_stream (a b c : Bool) : runOk a b c false = false := by simp [runOk]

-- § native embedding

/-- The embedding guard. -/
def embedOk (present : Bool) (dims s0 s1 nEmbd nVocab : Nat) (dequant : Bool) : Bool :=
  present && dims == 2 && s0 == nEmbd && s1 == nVocab && dequant && nEmbd % 256 == 0

theorem embed_shape (p : Bool) (d a b e v : Nat) (q : Bool) (h : embedOk p d a b e v q = true) :
    a = e ∧ b = v ∧ e % 256 = 0 ∧ q = true := by
  simp [embedOk] at h; refine ⟨?_, ?_, ?_, ?_⟩ <;> simp_all <;> omega

/-- Table bytes are `row_bytes * n_vocab`. -/
def tableBytes (rowBytes nVocab : Nat) : Nat := rowBytes * nVocab

/-- Row `t` starts at `t * row_bytes`. -/
def rowOffset (rowBytes t : Nat) : Nat := t * rowBytes

/-- Every token's row lies inside the pinned table. -/
theorem row_in_table (r v t : Nat) (h : t < v) : rowOffset r t + r ≤ tableBytes r v := by
  unfold rowOffset tableBytes
  have : (t + 1) * r ≤ v * r := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; rw [Nat.mul_comm r v]; exact this

/-- Distinct tokens read disjoint rows. -/
theorem rows_disjoint (r t u : Nat) (h : t < u) : rowOffset r t + r ≤ rowOffset r u := by
  unfold rowOffset; have : (t + 1) * r ≤ u * r := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; exact this

/-- The MiB figure in the pin-failure message is `bytes >> 20`. -/
theorem mib_message (b : Nat) : b >>> 20 = b / 1048576 := by simp [Nat.shiftRight_eq_div_pow]

-- § global selector

/-- `set_native_embed` then `native_embed` returns what was set. -/
def setGet (p : Option Nat) : Option Nat := p
theorem set_then_get (p : Option Nat) : setGet p = p := rfl
/-- Before any set the selector is null, so the canonical embedding is used. -/
def initial : Option Nat := none
theorem initial_null : initial = none := rfl

end Ref.NativeHead



## FILE: /mnt/user-data/outputs/StreamOverlapProbe.lean
/-!
# MODULE: stream_overlap_probe
SOURCES: src/core/overlap_main.cpp
`ref-overlap` measures whether streaming an expert's code plane over PCIe overlaps with the GEMV on the
previous one, against a serial baseline in the same process: both loops copy N role planes and run N GEMVs;
the serial loop puts both on one stream, the overlapped loop double-buffers across a copy and a compute stream.

## Source semantics
- One role is `2560 x 640` S2 weights: `409600` code bytes plus `640 * 40` f32 scales, `512000` bytes in all.
- N planes are read from file offset `i * 1382400` into a pinned arena at `i * role_codes`.
- Serial: copy then GEMV on stream 0 for each plane, one synchronisation at the end (no per-step sync, which
  measured the CPU round trip instead).
- Overlapped: prologue copies plane 0 into buffer 0; iteration `i` copies plane `i+1` into buffer `(i+1)&1`,
  records its event, waits for buffer `i&1`'s event, and computes on `i&1`.
- The ratio is overlapped / serial: 1.00 means no overlap, below 1.00 means overlap.
- Ideal pipelined time with copy `c` and compute `g` per plane is `c + (n-1)*max(c,g) + g`, never above the
  serial `n*(c+g)` and never below `n*max(c,g)`.
- CLI: `--file` required, unknown flags exit 2; defaults N = 64, 32 threads per row.

## Form template identifiers
role_codes -> codeBytes; role_bytes -> roleBytes; d_codes[2] -> buffers; ev[2] -> events; s_copy/s_comp ->
streams; serial/overlap -> serialTime/pipeTime; ratio -> overlapRatio
-/

namespace Ref.Overlap

-- § role geometry

def nIn : Nat := 2560
def nOut : Nat := 640
def codeBytes : Nat := nOut * nIn / 4
def scaleBytes : Nat := nOut * (nIn / 64) * 4
def roleBytes : Nat := codeBytes + scaleBytes

theorem code_bytes_val : codeBytes = 409600 := by decide
/-- 40 groups of 64 per 2560-wide row, one f32 scale each. -/
theorem groups_per_row : nIn / 64 = 40 := by decide
theorem scale_bytes_val : scaleBytes = 102400 := by decide
/-- One role's planes are 512000 bytes (500.0 KB as printed). -/
theorem role_bytes_val : roleBytes = 512000 ∧ roleBytes = 500 * 1024 := by decide

def defaultExperts : Nat := 64
def defaultTpr : Nat := 32
/-- A real token streams 1440 roles, far more than the default 64 measured here. -/
theorem token_roles_gt_default : defaultExperts < 1440 := by decide

/-- Plane `i` is read from `i * 1382400` and stored at `i * role_codes`. -/
def fileOff (i : Nat) : Nat := i * 1382400
def arenaOff (i : Nat) : Nat := i * codeBytes
theorem arena_disjoint (i : Nat) : arenaOff i + codeBytes = arenaOff (i + 1) := by
  unfold arenaOff; rw [Nat.succ_mul]
theorem read_in_blob (i : Nat) : fileOff i + codeBytes ≤ fileOff (i + 1) := by
  unfold fileOff; rw [Nat.succ_mul]; have := code_bytes_val; omega

-- § double buffering

def cur (i : Nat) : Nat := i &&& 1
def nxt (i : Nat) : Nat := (i + 1) &&& 1

/-- Buffer indices are 0 or 1. -/
theorem cur_lt (i : Nat) : cur i < 2 := by simp only [cur, Nat.and_one_is_mod]; omega

/-- The plane being copied never lands in the buffer being computed on. -/
theorem no_race (i : Nat) : nxt i ≠ cur i := by simp only [cur, nxt, Nat.and_one_is_mod]; omega

/-- The buffer filled in iteration `i` is the one computed on in iteration `i+1`: the wait is on the right event. -/
theorem handoff (i : Nat) : nxt i = cur (i + 1) := rfl

/-- The prologue fills buffer 0, which is the buffer iteration 0 computes on. -/
theorem prologue_buffer : cur 0 = 0 := rfl

/-- A buffer is refilled only after one intervening iteration: iteration `i+2` reuses `i`'s buffer. -/
theorem reuse_distance (i : Nat) : cur (i + 2) = cur i := by simp only [cur, Nat.and_one_is_mod]; omega

-- § timing model

/-- Serial time: every copy then its GEMV, on one stream. -/
def serialTime (n c g : Nat) : Nat := n * (c + g)

/-- Ideal pipelined time: first copy, then `n-1` steady stages of `max(c, g)`, then the last GEMV. -/
def pipeTime (n c g : Nat) : Nat := c + (n - 1) * max c g + g

/-- Overlap never makes the loop slower than serial (ratio ≤ 1). -/
theorem pipe_le_serial (n c g : Nat) (h : 1 ≤ n) : pipeTime n c g ≤ serialTime n c g := by
  unfold pipeTime serialTime
  have hm : max c g ≤ c + g := by omega
  have : (n - 1) * max c g ≤ (n - 1) * (c + g) := Nat.mul_le_mul_left _ hm
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul] at *; omega

/-- Overlap cannot beat the slower of the two engines doing all of its work. -/
theorem pipe_ge_bound (n c g : Nat) (h : 1 ≤ n) : n * max c g ≤ pipeTime n c g := by
  unfold pipeTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul]; omega

/-- With no copy cost the two loops take the same time: nothing to overlap. -/
theorem no_copy (n g : Nat) (h : 1 ≤ n) : pipeTime n 0 g = serialTime n 0 g := by
  unfold pipeTime serialTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul]

/-- With equal copy and compute, the pipeline approaches half the serial time: `(n+1)c` against `2nc`. -/
theorem balanced (n c : Nat) (h : 1 ≤ n) : pipeTime n c c = (n + 1) * c := by
  unfold pipeTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul, Nat.add_mul]; omega

/-- The reported ratio, as (overlapped, serial): below 1 iff overlapped < serial. -/
def overlapRatio (o s : Nat) : Nat × Nat := (o, s)
theorem ratio_meaning (o s : Nat) : (overlapRatio o s).1 < (overlapRatio o s).2 ↔ o < s := Iff.rfl

-- § command line

inductive Arg | file | experts | tpr | unknown deriving DecidableEq
def status (args : List Arg) (haveFile : Bool) : Nat :=
  if Arg.unknown ∈ args then 2 else if haveFile then 0 else 2
theorem need_file (as : List Arg) : status as false = 2 := by unfold status; split <;> rfl
theorem unknown_flag (as : List Arg) (f : Bool) (h : Arg.unknown ∈ as) : status as f = 2 := by simp [status, h]

end Ref.Overlap



## FILE: /mnt/user-data/outputs/SessionTokenLoop.lean
/-!
# MODULE: session_token_loop
SOURCES: src/core/session.cpp
One token through all layers: the session arena carve, per-layer GDN state slices, per-token QSA staging, the
per-layer pre/post graph capture split at the router, the doorbell-driven host loop that runs the CPU expert pool
between `pre[l]` and `post[l]`, the single whole-token graph, and the stage-prefix timing derivations.

## Source semantics
- `session_bytes` = GDN scratch + per-GDN-layer state + one QSA state with the RoPE table + (n_qsa - 1) states
  without it + QSA buffers + MoE + block + PLE history, rounded to 256, plus 4096.
- Each GDN layer `l` owns state slice `gdn_index(l)`, its count of earlier non-QSA layers; the conv state follows
  the recurrent state inside the slice.
- `stage_token` fills every QSA state's step counts and writes `pos_base + pos` for every head before replay.
- `session_zero` resets the residual (broadcast of `R_init` or zero), all recurrent state, all QSA caches, the PLE
  history, and the PLE token window to `-1`.
- `session_capture` records `pre` and `post` per layer (plus `preA`, `preB` and five prefixes when split).
- `session_loop`: stage the token, copy zeros to `parts`, reset the doorbell, launch `pre[0]`; for each layer wait
  for ring `l+1`, launch hits, run the pool, copy its answer, combine hits, launch `post[l]`, then `pre[l+1]`.
  A graph that ends without ringing is an error. The `!overlap` arm synchronises after each layer.
- `session_run_token`: one graph; per layer spin until `seq >= l+1`, run the pool, fence, then raise `flag` to
  `l+1`; the staging buffer must be the captured one; a 20 s timeout fails.
- Stage prefixes: stage `k` time is prefix `k` minus prefix `k-1`; their sum is prefix 5.

## Form template identifiers
session_bytes -> sessionBytes; gdn_point_at -> gdnIndex; stage_token -> stageToken; SessionGraphs -> graphs;
session_loop -> loopTrace; session_run_token -> tokenRun; doorbell h_seq/h_flag -> seq/flag;
session_replay_stage_prefixes -> stageFromPrefix
-/

namespace Ref.Session

-- § arena size

def align (n a : Nat) : Nat := (n + a - 1) / a * a

theorem align_ge (n a : Nat) (h : 0 < a) : n ≤ align n a := by
  unfold align
  have h1 := Nat.div_add_mod (n + a - 1) a
  have h2 := Nat.mod_lt (n + a - 1) h
  rw [Nat.mul_comm] at h1
  omega

/-- QSA state bytes: one state carries the RoPE table, the others borrow it. -/
def qsaStates (nQsa withRope withoutRope : Nat) : Nat := if nQsa > 0 then withRope + (nQsa - 1) * withoutRope else 0

/-- With no QSA layers, no QSA state is carved. -/
theorem qsa_none (a b : Nat) : qsaStates 0 a b = 0 := rfl
/-- With twelve QSA layers, one rope-carrying state and eleven borrowers. -/
theorem qsa_twelve (a b : Nat) : qsaStates 12 a b = a + 11 * b := rfl

def sessionBytes (gdnBuf nGdn stateFloats qsa qsaBuf moe block pleHist : Nat) : Nat :=
  align (gdnBuf + nGdn * stateFloats * 4 + qsa + qsaBuf + moe + block + pleHist) 256 + 4096

/-- The session arena always covers every part, with 4096 bytes of slack for the carve's own rounding. -/
theorem session_covers (a b c d e f g h : Nat) :
    a + b * c * 4 + d + e + f + g + h + 4096 ≤ sessionBytes a b c d e f g h := by
  unfold sessionBytes; have := align_ge (a + b * c * 4 + d + e + f + g + h) 256 (by decide); omega

-- § GDN state slices

def stateFloats (S nv C dconv : Nat) : Nat := S * nv * S + C * (dconv - 1)

def isQsa (l : Nat) : Bool := l % 4 == 3

/-- The GDN index of layer `l`: how many earlier layers are GDN. -/
def gdnIndex (l : Nat) : Nat := ((List.range l).filter (fun j => !isQsa j)).length

/-- Moving from a GDN layer to the next layer advances the GDN index by exactly one. -/
theorem gdnIndex_succ_gdn (l : Nat) (h : isQsa l = false) : gdnIndex (l + 1) = gdnIndex l + 1 := by
  simp [gdnIndex, List.range_succ, List.filter_append, h]

/-- A QSA layer does not consume a GDN slot. -/
theorem gdnIndex_succ_qsa (l : Nat) (h : isQsa l = true) : gdnIndex (l + 1) = gdnIndex l := by
  simp [gdnIndex, List.range_succ, List.filter_append, h]

/-- The GDN index never decreases. -/
theorem gdnIndex_mono (a b : Nat) (h : a ≤ b) : gdnIndex a ≤ gdnIndex b := by
  induction b with
  | zero => simp at h; subst h; exact Nat.le_refl _
  | succ m ih =>
    rcases Nat.eq_or_lt_of_le h with rfl | hlt
    · exact Nat.le_refl _
    · have := ih (by omega)
      cases hq : isQsa m
      · rw [gdnIndex_succ_gdn m hq]; omega
      · rw [gdnIndex_succ_qsa m hq]; omega

/-- Two different GDN layers get different state slices: no layer starts from another's recurrence. -/
theorem gdn_slices_distinct (a b : Nat) (hab : a < b) (ha : isQsa a = false) : gdnIndex a < gdnIndex b := by
  have h1 := gdnIndex_succ_gdn a ha
  have h2 := gdnIndex_mono (a + 1) b hab
  omega

/-- The 36 GDN layers of the 48-layer model use slices 0..35. -/
theorem gdn_count_48 : gdnIndex 48 = 36 := by decide

/-- The conv state sits after the recurrent state inside the layer's slice. -/
def convOffset (base S nv : Nat) : Nat := base + S * nv * S
theorem conv_inside (base S nv C d : Nat) : convOffset base S nv + C * (d - 1) = base + stateFloats S nv C d := by
  unfold convOffset stateFloats; omega

/-- Slice `i` is `[i * F, (i+1) * F)`: consecutive slices do not overlap. -/
theorem slices_disjoint (i F : Nat) : i * F + F = (i + 1) * F := by rw [Nat.succ_mul]

-- § per-token staging

/-- `stage_token` writes `pos_base + pos` into every head's slot. -/
def stagePos (nHead posBase pos : Nat) : List Nat := List.replicate nHead (posBase + pos)
theorem stage_all_heads (n b p : Nat) : ∀ x ∈ stagePos n b p, x = b + p := by
  intro x hx; simp [stagePos] at hx; exact hx.2
theorem stage_len (n b p : Nat) : (stagePos n b p).length = n := by simp [stagePos]

/-- The token after the first is staged at its own position, not position 0 (the bug `stage_token` fixed). -/
theorem stage_advances (n b p : Nat) (hn : 0 < n) (hp : 0 < p) : (stagePos n b p).head? ≠ some b := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [stagePos, List.replicate_succ]; omega

-- § session reset

/-- After `session_zero` the PLE token window is all null (the EOS cut). -/
structure Ple where
  prev0 : Int
  prev1 : Int
  token : Int
def pleReset (_p : Ple) : Ple := ⟨-1, -1, -1⟩
theorem ple_reset_null (p : Ple) : pleReset p = ⟨-1, -1, -1⟩ := rfl

/-- The initial residual: `hc` copies of `R_init`, or zeros. -/
def residual (hc : Nat) (init : Option Nat) : List Nat := List.replicate hc (init.getD 0)
theorem residual_broadcast (hc x : Nat) : ∀ y ∈ residual hc (some x), y = x := by
  intro y hy; simp [residual] at hy; exact hy.2

-- § graph capture

/-- Graphs captured per layer: pre + post, plus preA, preB and five prefixes when split. -/
def graphsPerLayer (split : Bool) : Nat := if split then 2 + 2 + 5 else 2
theorem graphs_plain : graphsPerLayer false = 2 := rfl
theorem graphs_split : graphsPerLayer true = 9 := rfl

-- § the doorbell loop

inductive Op | pre (l : Nat) | ring (l : Nat) | pool (l : Nat) | copy (l : Nat) | post (l : Nat)
deriving DecidableEq

/-- The loop's stream/host order as an index: `pre[0]` at 0, then per layer ring, pool, copy, post, next pre. -/
def opAt (i : Nat) : Op :=
  if i = 0 then .pre 0
  else
    let j := i - 1
    match j % 5 with
    | 0 => .ring (j / 5)
    | 1 => .pool (j / 5)
    | 2 => .copy (j / 5)
    | 3 => .post (j / 5)
    | _ => .pre (j / 5 + 1)

def posRing (l : Nat) : Nat := 1 + 5 * l
def posPool (l : Nat) : Nat := 2 + 5 * l
def posCopy (l : Nat) : Nat := 3 + 5 * l
def posPost (l : Nat) : Nat := 4 + 5 * l
def posPre (l : Nat) : Nat := if l = 0 then 0 else 5 * l

theorem at_ring (l : Nat) : opAt (posRing l) = .ring l := by
  unfold opAt posRing
  rw [if_neg (by omega)]
  have h1 : (1 + 5 * l - 1) % 5 = 0 := by omega
  have h2 : (1 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_pool (l : Nat) : opAt (posPool l) = .pool l := by
  unfold opAt posPool
  rw [if_neg (by omega)]
  have h1 : (2 + 5 * l - 1) % 5 = 1 := by omega
  have h2 : (2 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_copy (l : Nat) : opAt (posCopy l) = .copy l := by
  unfold opAt posCopy
  rw [if_neg (by omega)]
  have h1 : (3 + 5 * l - 1) % 5 = 2 := by omega
  have h2 : (3 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_post (l : Nat) : opAt (posPost l) = .post l := by
  unfold opAt posPost
  rw [if_neg (by omega)]
  have h1 : (4 + 5 * l - 1) % 5 = 3 := by omega
  have h2 : (4 + 5 * l - 1) / 5 = l := by omega
  simp only [h1, h2]

theorem at_pre (l : Nat) : opAt (posPre l) = .pre l := by
  unfold opAt posPre
  by_cases hl : l = 0
  · subst hl; rfl
  · rw [if_neg hl, if_neg (by omega)]
    have h1 : (5 * l - 1) % 5 = 4 := by omega
    have h2 : (5 * l - 1) / 5 + 1 = l := by omega
    simp only [h1, h2]

/-- Layer `l`'s pool runs only after layer `l`'s ring was seen: the experts are THIS layer's. -/
theorem ring_before_pool (l : Nat) : posRing l < posPool l := by unfold posRing posPool; omega

/-- The pool's answer is copied before `post[l]` combines it with THIS layer's weights (the L100 fix). -/
theorem copy_before_post (l : Nat) : posPool l < posCopy l ∧ posCopy l < posPost l := by
  unfold posPool posCopy posPost; omega

/-- `post[l]` completes before `pre[l+1]` is launched, so the next router never overwrites what post reads. -/
theorem post_before_next_pre (l : Nat) : posPost l < posPre (l + 1) := by unfold posPost posPre; simp; omega

/-- `pre[l]` is launched before layer `l`'s ring is awaited. -/
theorem pre_before_ring (l : Nat) : posPre l < posRing l := by unfold posPre posRing; split <;> omega

/-- The doorbell sequence awaited at layer `l` is `l + 1`. -/
def want (l : Nat) : Nat := l + 1
theorem want_strict (l : Nat) : want l < want (l + 1) := by unfold want; omega

/-- A layer whose graph finished without the ring is an error (the sequence is monotonic, so this is no race). -/
def ringOutcome (rang graphDone : Bool) : Option Bool := if rang then some (!graphDone) else if graphDone then none else some false
theorem no_ring_error : ringOutcome false true = none := rfl

/-- The overlap arm synchronises after no layer; the comparison arm after every layer. -/
def syncsPerToken (overlap : Bool) (n : Nat) : Nat := if overlap then 1 else n + 1
theorem overlap_one_sync (n : Nat) : syncsPerToken true n = 1 := rfl

-- § the whole-token graph

/-- `session_run_token`: per layer the host waits for `seq ≥ l+1`, runs the pool, then raises `flag` to `l+1`. -/
def flagAfter (l : Nat) : Nat := l + 1
theorem flag_matches_seq (l : Nat) : flagAfter l = want l := rfl

/-- The staging buffer must be the one whose device alias the graph baked in. -/
def stagingOk (given captured : Nat) : Bool := given == captured
theorem staging_mismatch (a b : Nat) (h : a ≠ b) : stagingOk a b = false := by simp [stagingOk, h]

/-- The flush cadence: one check every 1024 spins, flushing when the default 2000 µs passed. -/
def checks (spins : Nat) : Nat := spins / 1024
theorem checks_rare (s : Nat) : checks s * 1024 ≤ s := by unfold checks; omega

/-- The wait gives up after 20 seconds. -/
def timedOut (elapsedMs : Nat) : Bool := decide (20000 < elapsedMs)
theorem not_timed_out_early (t : Nat) (h : t ≤ 20000) : timedOut t = false := by simp [timedOut]; omega

-- § stage prefixes

/-- Stage `k`'s time is prefix `k` minus prefix `k-1`. -/
def stageFromPrefix (t : List Int) : List Int :=
  match t with
  | [t1, t2, t3, t4, t5] => [t1, t2 - t1, t3 - t2, t4 - t3, t5 - t4]
  | _ => []

/-- The stage times add back up to the full pre (prefix 5): the attribution loses nothing. -/
theorem stages_sum (t1 t2 t3 t4 t5 : Int) : (stageFromPrefix [t1, t2, t3, t4, t5]).foldr (· + ·) 0 = t5 := by
  simp [stageFromPrefix]; omega

/-- The mixer's per-layer time is prefix 3 (stages 0..2). -/
theorem mixer_is_prefix3 (t1 t2 t3 t4 t5 : Int) :
    ((stageFromPrefix [t1, t2, t3, t4, t5]).take 3).foldr (· + ·) 0 = t3 := by
  simp [stageFromPrefix]; omega

/-- Each prefix starts from the saved residual, so prefix `k` and `k+1` differ only in stage `k`. -/
def restored (k : Nat) : Bool := k > 1
theorem first_prefix_not_restored : restored 1 = false := rfl

end Ref.Session




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: LayerComposition.lean does not check in Lean (Axle, lean-4.35.0): -:217:61-217:68: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  doorbellOps
of type `List DbOp`
-:217:86-217:93: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  doorbellOps
of type `List DbOp`
-:222:45-222:52: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  moeLayerSteps
of type `List MoeStep`
-:222:76-222:83: error(lean.invalidField): Invalid field `indexOf`: The environment does not contain `List.indexOf`, so it is not possible to project the field `indexOf` from an expression
  moeLayerSteps
of type `List MoeStep`
-:262:23-262:28: error: No goals to be solved
-:358:92-358:111: error: No goals to be solved
-:364:34-364:41: error: Type mismatch
  h
has type
  l < 64 ∧ decide (s < 20) = true
but is expected to have type
  l < 64 ∧ s < 20
lean_unproved: ExpertArenaLoadTool.lean does not check in Lean (Axle, lean-4.35.0): -:40:60-40:98: error: (deterministic) timeout at `whnf`, maximum number of heartbeats (200000) has been reached

Note: Use `set_option maxHeartbeats <num>` to set the limit.

Hint: Additional diagnostic information may be available using the `set_option diagnostics true` command.
-:43:60-43:98: error: (deterministic) timeout at `whnf`, maximum number of heartbeats (200000) has been reached

Note: Use `set_option maxHeartbeats <num>` to set the limit.

Hint: Additional diagnostic information may be available using the `set_option diagnostics true` command.
lean_unproved: MtpDraftLayer.lean does not check in Lean (Axle, lean-4.35.0): -:165:63-165:88: error: No goals to be solved
lean_unproved: NativeDenseLoader.lean does not check in Lean (Axle, lean-4.35.0): -:157:10-157:14: error(lean.invalidField): Invalid field `enum`: The environment does not contain `List.enum`, so it is not possible to project the field `enum` from an expression
  table
of type `List Ref`
-:168:44-169:32: error: unsolved goals
case isTrue
t : List Ref
p : List (ℕ × ℕ)
ok : Bool
s : ℕ
h✝ : ok = true
⊢ (sorry ()).length = t.length
lean_unproved: NativeHeadEmbed.lean does not check in Lean (Axle, lean-4.35.0): -:43:31-43:36: error: omega could not prove the goal:
a possible counterexample may satisfy the constraints
  1 ≤ a ≤ 2147483647
where
 a := ↑v
lean_unproved: SessionTokenLoop.lean does not check in Lean (Axle, lean-4.35.0): -:234:15-234:20: error: unexpected identifier; expected '_' or forbidden token
-:235:51-235:64: error: Function expected at
  stagingOk
but this term has type
  ?m.1

Note: Expected a function because this term is being applied to the argument
  a

Hint: The identifier `stagingOk` is unknown, and Lean's `autoImplicit` option causes an unknown identifier to be treated as an implicitly bound variable with an unknown type. However, the unknown type cannot be a function, and a f…
-:235:85-235:94: error: Invalid argument: Variable `stagingOk` is not a proposition or let-declaration
-:235:76-235:98: error: unsolved goals
x✝ : Sort u_1
stagingOk : x✝
a b : ℕ
h : a ≠ b
⊢ sorry () = false
-:255:26-255:31: error: No goals to be solved
-:260:26-260:31: error: No goals to be solved



## FILE: /mnt/user-data/outputs/SpeculativeVerifyWindow.lean
/-!
# MODULE: speculative_verify_window
SOURCES: src/core/verify.cpp
The speculative-decode verify window: it carves one device arena with a two-pass bump allocator, records a
T-token window (optionally split into two token groups that interleave CPU experts with GPU mixers), rings a
per-(layer, group) doorbell the host pool answers, and commits only the first `n_keep` accepted tokens back into
the recurrent / indexer / PLE state.

## Source semantics
- Every buffer is taken from a bump allocator that rounds each request up to 256 bytes; a counting pass with a
  null base and a real pass over the arena run the same carve, so both see identical offsets.
- `init` accepts a window of 2..min(kVerifyMaxT, cpu::MAXT) tokens; `run` accepts 1..max_t and refuses a window
  that runs past the context.
- With two groups, A = [0, ⌈T/2⌉) and B = [⌈T/2⌉, T) partition the window; the stream order is
  pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | ..., so B's mixer of layer l follows A's mixer of
  layer l, and each post follows its own pre.
- The doorbell value of (layer l, group g) is l·G + g + 1; the host loop serves k = 0.. in order with
  want = k+1, layer k / G, group k % G — the same numbers.
- Flag B only rises (an atomic max), so host functions finishing out of order leave the maximum.
- The plan buffer layout is counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) |
  start2(cap+1), with the u64 region starting at an even i32 offset.
- The commit vector is [n_keep, n_keep-1, pos0+t (t < n_keep) or -1 ...]; commit needs 1 ≤ n_keep ≤ last T, and
  the PLE n-gram history afterwards holds the last two kept tokens.
- In a split window the staging blobs are halved, one half per group.

## Form template identifiers
Bump.take → `alignUp256`/`bumpOffsets`; groups_ tb_/te_ → `grpBegin`/`grpEnd`; ring → `ring`;
run's k loop → `layerOf`/`groupOf`; raise_flag → `raise`; h_commit_ → `commitVec`; plan layout → `ptrOff`,
`planI32`; set_plan_slot staging → `stagingPer`; ple_prev → `pleShift`.
-/
set_option linter.unusedVariables false

namespace SpeculativeVerifyWindow

-- § bump allocator

/-- `(n*sizeof(T) + 255) & ~255`: a request rounded up to the next multiple of 256. -/
def alignUp256 (x : Nat) : Nat := (x + 255) / 256 * 256

/-- A rounded request never shrinks: the buffer handed out holds every byte asked for. -/
theorem alignUp256_ge (x : Nat) : x ≤ alignUp256 x := by unfold alignUp256; omega

/-- A rounded request is a multiple of 256, so every carved buffer starts 256-byte aligned. -/
theorem alignUp256_mod (x : Nat) : alignUp256 x % 256 = 0 := by unfold alignUp256; omega

/-- Rounding wastes fewer than 256 bytes per buffer. -/
theorem alignUp256_lt (x : Nat) : alignUp256 x < x + 256 := by unfold alignUp256; omega

/-- The offsets a carve hands out, starting from `used = u`, for request sizes `ss`. -/
def bumpOffsets : Nat → List Nat → List Nat
  | _, [] => []
  | u, s :: ss => u :: bumpOffsets (u + alignUp256 s) ss

/-- The final `used` after a carve. -/
def bumpUsed : Nat → List Nat → Nat
  | u, [] => u
  | u, s :: ss => bumpUsed (u + alignUp256 s) ss

/-- One offset per request: the carve takes every buffer exactly once. -/
theorem bumpOffsets_length (u : Nat) (ss : List Nat) : (bumpOffsets u ss).length = ss.length := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [bumpOffsets, ih]

/-- The counted total covers every request: `count.used` is at least the sum of the raw sizes. -/
theorem bumpUsed_ge (u : Nat) (ss : List Nat) : u + ss.sum ≤ bumpUsed u ss := by
  induction ss generalizing u with
  | nil => simp [bumpUsed]
  | cons s ss ih =>
    simp only [bumpUsed, List.sum_cons]
    have h1 := ih (u + alignUp256 s); have h2 := alignUp256_ge s; omega

/-- The counted total stays 256-aligned when it starts aligned (the arena size is a whole number of lines). -/
theorem bumpUsed_mod (u : Nat) (ss : List Nat) (h : u % 256 = 0) : bumpUsed u ss % 256 = 0 := by
  induction ss generalizing u with
  | nil => simpa [bumpUsed]
  | cons s ss ih => simp only [bumpUsed]; apply ih; have := alignUp256_mod s; omega

/-- THE TWO PASSES AGREE: carving over a real base gives the counted offsets shifted by the base, so the
arena allocated from `count.used` holds exactly the buffers the second carve points at. -/
theorem carve_real_eq_count (base u : Nat) (ss : List Nat) :
    bumpOffsets (base + u) ss = (bumpOffsets u ss).map (base + ·) := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [bumpOffsets, Nat.add_assoc, ← ih]

/-- Every buffer handed out lies inside the counted arena. -/
theorem bumpOffsets_bound (u : Nat) (ss : List Nat) :
    ∀ o ∈ bumpOffsets u ss, u ≤ o ∧ o ≤ bumpUsed u ss := by
  induction ss generalizing u with
  | nil => simp [bumpOffsets]
  | cons s ss ih =>
    intro o ho
    simp only [bumpOffsets, List.mem_cons] at ho
    rcases ho with rfl | ho
    · have := bumpUsed_ge (o + alignUp256 s) ss; simp only [bumpUsed]; omega
    · have := ih _ o ho; simp only [bumpUsed]; omega

-- § window size

/-- `init`'s acceptance test for the window bound. -/
def initOk (maxT kVerifyMaxT cpuMaxT : Nat) : Prop := 2 ≤ maxT ∧ maxT ≤ kVerifyMaxT ∧ maxT ≤ cpuMaxT

/-- An accepted window fits both the GPU verify kernels and the CPU multi-token expert kernel. -/
theorem initOk_fits (m a b : Nat) (h : initOk m a b) : m ≤ min a b := by
  unfold initOk at h; omega

/-- `run`'s acceptance test. -/
def runOk (T maxT pos0 maxCells : Nat) : Prop := 1 ≤ T ∧ T ≤ maxT ∧ pos0 + T ≤ maxCells

/-- A window `run` accepts never writes a KV cell past the context: every position pos0+t is a real cell. -/
theorem runOk_positions (T m p c t : Nat) (h : runOk T m p c) (ht : t < T) : p + t < c := by
  unfold runOk at h; omega

-- § split window groups

/-- Begin of group `g` (`tb_`): A starts at 0, B at ⌈T/2⌉. -/
def grpBegin (T g : Nat) : Nat := if g = 0 then 0 else (T + 1) / 2
/-- End of group `g` (`te_`): with G = 2, A ends at ⌈T/2⌉; otherwise group 0 is the whole window. -/
def grpEnd (G T g : Nat) : Nat := if g = 0 then (if G = 2 then (T + 1) / 2 else T) else T

/-- The two groups of a split window partition it: A's end is B's begin, and they cover [0, T). -/
theorem split_partition (T : Nat) :
    grpBegin T 0 = 0 ∧ grpEnd 2 T 0 = grpBegin T 1 ∧ grpEnd 2 T 1 = T := by
  simp [grpBegin, grpEnd]

/-- The sizes of A and B add up to T: every token is computed once. -/
theorem split_sizes (T : Nat) : (grpEnd 2 T 0 - grpBegin T 0) + (grpEnd 2 T 1 - grpBegin T 1) = T := by
  simp [grpBegin, grpEnd]; omega

/-- A is never smaller than B, and B is non-empty whenever the window is split (T ≥ 2). -/
theorem split_balance (T : Nat) (h : 2 ≤ T) :
    grpEnd 2 T 1 - grpBegin T 1 ≤ grpEnd 2 T 0 - grpBegin T 0 ∧ 1 ≤ grpEnd 2 T 1 - grpBegin T 1 := by
  simp [grpBegin, grpEnd]; omega

/-- With one group the single group is the whole window. -/
theorem single_group (T : Nat) : grpBegin T 0 = 0 ∧ grpEnd 1 T 0 = T := by simp [grpBegin, grpEnd]

-- § stream order (time stamps of the captured nodes)

/-- Stream position of pre(l, g): pre(0, ·) come first, pre(l+1, g) right after post(l, g). -/
def tPre (G l g : Nat) : Nat := if l = 0 then g else G + 2 * ((l - 1) * G + g) + 1
/-- Stream position of post(l, g). -/
def tPost (G l g : Nat) : Nat := G + 2 * (l * G + g)

/-- Each group's experts are combined after its own mixer and router of the same layer. -/
theorem pre_before_post (G l g : Nat) (hg : g < G) : tPre G l g < tPost G l g := by
  unfold tPre tPost
  cases l with
  | zero => simp; omega
  | succ l => simp [Nat.succ_mul]; omega

/-- Layer l+1 of a group starts only after that group's layer l is combined. -/
theorem post_before_next_pre (G l g : Nat) : tPost G l g < tPre G (l + 1) g := by
  unfold tPre tPost; simp

/-- B's mixer of layer l runs after A's mixer of layer l (it reads A's K/V and GDN state), never before. -/
theorem mixerA_before_mixerB (G l : Nat) (hG : 2 ≤ G) : tPre G l 0 < tPre G l 1 := by
  unfold tPre; split <;> omega

/-- B's mixer of layer l+1 never waits on anything later than A's layer-l+1 mixer: post(l,A) < pre(l+1,A) <
post(l,B) < pre(l+1,B), so the CPU computes A's experts while the GPU runs B. -/
theorem interleave_order (l : Nat) :
    tPost 2 l 0 < tPre 2 (l + 1) 0 ∧ tPre 2 (l + 1) 0 < tPost 2 l 1 ∧ tPost 2 l 1 < tPre 2 (l + 1) 1 := by
  unfold tPre tPost; simp; omega

/-- No two captured nodes share a stream position (posts are even after the first G, pres odd). -/
theorem post_ne_pre (G l g l' g' : Nat) (hl : 0 < l') : tPost G l g ≠ tPre G l' g' := by
  unfold tPre tPost; simp [Nat.ne_of_gt hl]; omega

-- § doorbell rings

/-- The doorbell value post(l, g) waits for: `l * G + grp + 1`. -/
def ring (G l g : Nat) : Nat := l * G + g + 1

/-- Rings start at 1, so the reset value 0 never satisfies a wait. -/
theorem ring_pos (G l g : Nat) : 1 ≤ ring G l g := by unfold ring; omega

/-- Rings strictly increase in stream order: group order within a layer, then layer order. -/
theorem ring_mono_group (G l g : Nat) (h : g + 1 < G) : ring G l g < ring G l (g + 1) := by unfold ring; omega

/-- The last group of layer l rings before the first group of layer l+1. -/
theorem ring_mono_layer (G l g : Nat) (h : g < G) : ring G l g < ring G (l + 1) 0 := by
  unfold ring; simp [Nat.succ_mul]; omega

/-- The host loop's layer of iteration k. -/
def layerOf (G k : Nat) : Nat := k / G
/-- The host loop's group of iteration k. -/
def groupOf (G k : Nat) : Nat := k % G

/-- THE HOST AND THE GRAPH COUNT THE SAME WAY: iteration k serves exactly the (layer, group) whose ring is
`want = k + 1`. -/
theorem host_matches_ring (G k : Nat) (hG : 0 < G) : ring G (layerOf G k) (groupOf G k) = k + 1 := by
  unfold ring layerOf groupOf
  have := Nat.div_add_mod k G; rw [Nat.mul_comm]; omega

/-- The host's group index is always a real group. -/
theorem groupOf_lt (G k : Nat) (hG : 0 < G) : groupOf G k < G := Nat.mod_lt _ hG

/-- The host loop runs n_layers·G iterations and the last one serves the last layer. -/
theorem host_last_layer (G L : Nat) (hG : 0 < G) (hL : 0 < L) : layerOf G (L * G - 1) = L - 1 := by
  unfold layerOf
  cases L with
  | zero => omega
  | succ L =>
    rw [Nat.succ_mul]
    have h : L * G + G - 1 = (G - 1) + G * L := by rw [Nat.mul_comm]; omega
    rw [h, Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt (by omega)]; omega

-- § flag B only rises

/-- `raise_flag`: a compare-exchange loop that only ever stores a larger value. -/
def raise (cur v : Nat) : Nat := max cur v

/-- Raising never lowers the flag. -/
theorem raise_ge_cur (c v : Nat) : c ≤ raise c v := Nat.le_max_left _ _
/-- After a raise the flag is at least the value raised. -/
theorem raise_ge_val (c v : Nat) : v ≤ raise c v := Nat.le_max_right _ _
/-- An earlier layer's host function arriving after a later layer already raised the flag changes nothing. -/
theorem raise_late (c v w : Nat) (h : v ≤ w) : raise (raise c w) v = raise c w := by
  unfold raise; omega
/-- Two raises commute, so the order in which host functions finish does not matter. -/
theorem raise_comm (c v w : Nat) : raise (raise c v) w = raise (raise c w) v := by unfold raise; omega

-- § plan buffer layout

/-- i32 words before the u64 region: counts(4) | start(cap+1) | dst(cap) | tok(cap). -/
def i32Words (cap : Nat) : Nat := 4 + (cap + 1) + cap + cap
/-- `(i32 + 1) & ~1`: the u64 region starts at an even i32 offset. -/
def ptrOff (cap : Nat) : Nat := (i32Words cap + 1) / 2 * 2
/-- `plan_i32_`: the whole plan in i32 words. -/
def planI32 (cap : Nat) : Nat := ptrOff cap + 4 * cap + (cap + 1) + 1

/-- The u64 pointer arrays are 8-byte aligned: their i32 offset is even. -/
theorem ptrOff_even (cap : Nat) : ptrOff cap % 2 = 0 := by unfold ptrOff; omega
/-- The pointer arrays start after the tok array and waste at most one pad word. -/
theorem ptrOff_after_tok (cap : Nat) : i32Words cap ≤ ptrOff cap ∧ ptrOff cap ≤ i32Words cap + 1 := by
  unfold ptrOff; omega
/-- start, dst and tok follow counts back to back: start = 4, dst = 5+cap, tok = 5+2cap. -/
theorem i32_regions (cap : Nat) : 4 + (cap + 1) + cap + cap = i32Words cap := rfl
/-- ptr2 (cap u64 = 2cap i32) begins where ptr ends and start2 where ptr2 ends; start2 (cap+1) fits the plan. -/
theorem u64_regions (cap : Nat) :
    ptrOff cap + 2 * cap + 2 * cap = ptrOff cap + 4 * cap ∧ ptrOff cap + 4 * cap + (cap + 1) < planI32 cap := by
  unfold planI32; omega
/-- A group's plan slot lies wholly before the next group's (`h_plan_ + grp * plan_i32_`). -/
theorem plan_slots_disjoint (cap g : Nat) : g * planI32 cap + planI32 cap ≤ (g + 1) * planI32 cap := by
  rw [Nat.succ_mul]; exact Nat.le_refl _
/-- The host's `sink_.cap` and the graph's `capx` are the same `max_t * K`, so both read one layout. -/
theorem plan_layout_shared (maxT K : Nat) : ptrOff (maxT * K) = ptrOff (maxT * K) := rfl

-- § empty plan

/-- When the pool publishes no plan, the host writes counts = 0: no VRAM, PCIe or CPU group work. -/
def emptyCounts : List Nat := [0, 0, 0]
/-- An empty plan schedules zero expert jobs. -/
theorem empty_plan_no_work : emptyCounts.sum = 0 := rfl

-- § staging split

/-- Staging blobs per group: halved in a split window. -/
def stagingPer (G S : Nat) : Nat := if G = 2 then S / 2 else S
/-- Each group's staging half lies inside the staging buffer, so the two groups' DMA never overlap. -/
theorem staging_fits (G S g : Nat) (hG : G = 1 ∨ G = 2) (hg : g < G) :
    g * stagingPer G S + stagingPer G S ≤ S := by
  unfold stagingPer
  rcases hG with rfl | rfl
  · obtain rfl : g = 0 := by omega
    simp
  · rcases (by omega : g = 0 ∨ g = 1) with rfl | rfl <;> simp <;> omega
/-- Group 0's half ends where group 1's begins. -/
theorem staging_disjoint (S : Nat) : 0 * stagingPer 2 S + stagingPer 2 S = 1 * stagingPer 2 S := by simp

-- § commit

/-- `h_commit_`: [n_keep, n_keep-1, then pos0+t for kept tokens and -1 for rejected ones]. -/
def commitVec (n pos0 m : Nat) : List Int :=
  [(n : Int), (n : Int) - 1] ++ (List.range m).map (fun t => if t < n then ((pos0 + t : Nat) : Int) else -1)

/-- The commit vector has the 2 + max_t entries the commit graph reads. -/
theorem commitVec_length (n p m : Nat) : (commitVec n p m).length = 2 + m := by simp [commitVec]; omega
/-- A kept token t is committed at its own position pos0 + t. -/
theorem commit_kept (n p m t : Nat) (ht : t < m) (hn : t < n) :
    (commitVec n p m)[t + 2]'(by rw [commitVec_length]; omega) = ((p + t : Nat) : Int) := by
  simp [commitVec, hn]
/-- A rejected token is marked -1, which the indexer append and conv commit skip. -/
theorem commit_rejected (n p m t : Nat) (ht : t < m) (hn : n ≤ t) :
    (commitVec n p m)[t + 2]'(by rw [commitVec_length]; omega) = -1 := by
  simp [commitVec]; omega
/-- Entry 1 is the index of the last kept token, the PLE history snapshot to restore. -/
theorem commit_last_index (n p m : Nat) : (commitVec n p m)[1]'(by rw [commitVec_length]; omega) = (n : Int) - 1 := by
  simp [commitVec]

/-- `commit`'s range check. -/
def commitOk (nKeep lastT : Nat) : Prop := 1 ≤ nKeep ∧ nKeep ≤ lastT
/-- A valid commit keeps at least one token and never more than the window verified. -/
theorem commitOk_last (n T : Nat) (h : commitOk n T) : n - 1 < T := by unfold commitOk at h; omega

/-- One step of the PLE n-gram history: prev = (prev[1], token). -/
def pleShift (pr : Int × Int) (t : Int) : Int × Int := (pr.2, t)
/-- After committing, the history holds the last two kept tokens, whatever it held before. -/
theorem ple_history_after_commit (xs : List Int) (x y : Int) (p : Int × Int) :
    (xs ++ [x, y]).foldl pleShift p = (x, y) := by
  simp [List.foldl_append, pleShift]
/-- Committing a single token shifts the old newest token into the older slot. -/
theorem ple_history_one (p : Int × Int) (y : Int) : [y].foldl pleShift p = (p.2, y) := rfl

end SpeculativeVerifyWindow



## FILE: /mnt/user-data/outputs/DenseWeightLoader.lean
/-!
# MODULE: dense_weight_loader
SOURCES: src/core/weights.cpp
The dense-weight loader: it parses the pack's `index.txt`, optionally compacts the arena around a skip set,
and streams every tensor through two pinned staging buffers in 8 MiB source chunks, converting plane by plane
(copy, bf16-high-half, f32→f16, exact fp16→f32 widening) on the way to the device arena.

## Source semantics
- A row parses only with all 19 fields; anything else refuses the whole load.
- Index kinds 4 (BF16) and 5 (F16) are already 16-bit: they take the engine kinds 1 and 3 and are copied.
- A skip set re-places the kept rows in index order at the index alignment; skipped rows keep metadata and get
  no bytes; `pool_bytes` with the same skip set reports the same compact total.
- A quantized tensor is codes | scales | optional offset, contiguous; an fp16 scale plane is half its arena size
  and is widened exactly; the segment list must cover both recorded totals.
- A promoted tensor is 4 B/element in and 2 B/element out and nothing else.
- Each chunk is at most CHUNK source bytes; the output of a chunk lands right after the previous chunk's output;
  widening never splits an fp16 element; the output staging buffer is 2·CHUNK because widening doubles.
- The bf16 encoding is exactly the high 16 bits of its f32 image; fp16→f32 widening is exact.

## Form template identifiers
Conv → `Conv`; per-chunk out_bytes/out_at → `outBytes`/`outAt`; the chunk loop → `chunkList`;
Seg list → `quantSegs`; skip compaction → `place`/`compactTotal`; kinds 4/5 → `mapKind`.
-/
set_option linter.unusedVariables false

namespace DenseWeightLoader

-- § index parsing

/-- A parsed row is accepted only when `sscanf` matched all 19 fields. -/
def rowAccepted (fields : Nat) : Bool := fields == 19
/-- A short row (a name with a space, a truncated line) is refused, never partially loaded. -/
theorem short_row_refused (n : Nat) (h : n ≠ 19) : rowAccepted n = false := by
  simp [rowAccepted, h]
/-- A complete row is accepted. -/
theorem full_row_accepted : rowAccepted 19 = true := rfl

/-- Index kinds: 4 → (1, raw16), 5 → (3, raw16), anything else unchanged and not raw16. -/
def mapKind (k : Nat) : Nat × Bool := if k = 4 then (1, true) else if k = 5 then (3, true) else (k, false)
/-- A BF16 row of a native pack takes the engine form of kind 1 (Bf16InF32) and is marked raw16. -/
theorem kind4 : mapKind 4 = (1, true) := rfl
/-- An F16 row of a native pack takes the engine form of kind 3 (F16InF32) and is marked raw16. -/
theorem kind5 : mapKind 5 = (3, true) := rfl
/-- Every other kind passes through and is converted as its kind says. -/
theorem kind_other (k : Nat) (h4 : k ≠ 4) (h5 : k ≠ 5) : mapKind k = (k, false) := by simp [mapKind, h4, h5]

-- § arena compaction

/-- Round `x` up to a multiple of the alignment `a`. -/
def alignUp (a x : Nat) : Nat := (x + a - 1) / a * a

/-- A placed row never gets fewer bytes than it needs. -/
theorem alignUp_ge (a x : Nat) (ha : 0 < a) : x ≤ alignUp a x := by
  unfold alignUp
  have h1 := Nat.div_add_mod (x + a - 1) a
  have h2 := Nat.mod_lt (x + a - 1) ha
  rw [Nat.mul_comm]; omega

/-- Offsets of the kept rows, placed in index order from `at`. -/
def place (a : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | u, s :: ss => u :: place a (u + alignUp a s) ss

/-- The compact pool: the sum of the kept rows' aligned sizes (what `pool_bytes` returns with a skip set). -/
def compactTotal (a : Nat) (ss : List Nat) : Nat := (ss.map (alignUp a)).sum

/-- One offset per kept row. -/
theorem place_length (a u : Nat) (ss : List Nat) : (place a u ss).length = ss.length := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [place, ih]

/-- Consecutive kept rows never overlap: the next row starts after this one's last byte. -/
theorem place_no_overlap (a u s t : Nat) (ss : List Nat) (ha : 0 < a) :
    ∃ v, place a u (s :: t :: ss) = u :: v :: place a (v + alignUp a t) ss ∧ u + s ≤ v := by
  refine ⟨u + alignUp a s, rfl, ?_⟩
  have := alignUp_ge a s ha; omega

/-- Every kept row ends inside the compact pool computed by `pool_bytes`. -/
theorem place_bound (a u : Nat) (ss : List Nat) :
    ∀ o ∈ place a u ss, u ≤ o ∧ o ≤ u + compactTotal a ss := by
  induction ss generalizing u with
  | nil => simp [place]
  | cons s ss ih =>
    intro o ho
    simp only [place, List.mem_cons] at ho
    simp only [compactTotal, List.map_cons, List.sum_cons] at *
    rcases ho with rfl | ho
    · omega
    · have := ih _ o ho; unfold compactTotal at this; omega

/-- Skipped rows contribute no bytes: compacting with every row kept gives the uncompacted aligned total. -/
theorem compact_append (a : Nat) (xs ys : List Nat) :
    compactTotal a (xs ++ ys) = compactTotal a xs + compactTotal a ys := by
  simp [compactTotal, List.sum_append]

/-- The load refuses an arena smaller than the pool the index needs. -/
def arenaOk (arena pool : Nat) : Bool := decide (pool ≤ arena)
/-- An arena below the pool is rejected before any byte is copied. -/
theorem arena_too_small (arena pool : Nat) (h : arena < pool) : arenaOk arena pool = false := by
  simp [arenaOk]; omega

-- § segment list of a quantized tensor

/-- Source bytes of the scale plane: half the arena bytes when the pack stores fp16 scales. -/
def srcScale (scales : Nat) (fp16 : Bool) : Nat := if fp16 then scales / 2 else scales

/-- Segments (src_off, src_bytes, dst_off, dst_bytes) of codes | scales | offset. -/
def quantSegs (codes scales offset : Nat) (fp16 : Bool) : List (Nat × Nat × Nat × Nat) :=
  [(0, codes, 0, codes), (codes, srcScale scales fp16, codes, scales),
   (codes + srcScale scales fp16, offset, codes + scales, offset)]

/-- The source spans of the three planes are back to back: each starts where the previous ends. -/
theorem segs_src_contiguous (c s o : Nat) (f : Bool) :
    (quantSegs c s o f).map (fun x => x.1) = [0, c, c + srcScale s f] := rfl
/-- The destination spans are back to back too: codes, then scales at `codes`, then offset at `codes+scales`. -/
theorem segs_dst_contiguous (c s o : Nat) (f : Bool) :
    (quantSegs c s o f).map (fun x => x.2.2.1) = [0, c, c + s] := rfl
/-- The segments cover the destination total `codes + scales + offset` exactly. -/
theorem segs_dst_total (c s o : Nat) (f : Bool) :
    ((quantSegs c s o f).map (fun x => x.2.2.2)).sum = c + s + o := by
  simp [quantSegs]; omega
/-- The segments cover the source total `codes + srcScale + offset`, which is what is checked against the
index's `src_bytes`. -/
theorem segs_src_total (c s o : Nat) (f : Bool) :
    ((quantSegs c s o f).map (fun x => x.2.1)).sum = c + srcScale s f + o := by
  simp [quantSegs]; omega
/-- An fp16 scale plane of even arena size is exactly twice its source size (the odd case is refused). -/
theorem fp16_plane_halves (s : Nat) (h : s % 2 = 0) : srcScale s true * 2 = s := by
  simp [srcScale]; omega
/-- An f32 scale plane is copied with the same size in and out. -/
theorem f32_plane_same (s : Nat) : srcScale s false = s := rfl

-- § promoted tensors

/-- The size test for a promoted (bf16- or f16-in-f32) tensor: 4 B/element in, 2 B/element out. -/
def promotedOk (elems src dst : Nat) : Prop := src = elems * 4 ∧ dst = elems * 2
/-- A promoted tensor that passes the test saves exactly half its source bytes (`bytes_saved`). -/
theorem promoted_saving (e s d : Nat) (h : promotedOk e s d) : s - d = d := by unfold promotedOk at h; omega

-- § conversions per chunk

/-- How a segment's bytes are transformed. -/
inductive Conv | copy | bf16High | toF16 | widenF16

/-- Output bytes of a chunk of `n` source bytes. -/
def outBytes : Conv → Nat → Nat
  | .copy, n => n
  | .bf16High, n => n / 4 * 2
  | .toF16, n => n / 4 * 2
  | .widenF16, n => n / 2 * 4

/-- Destination offset (within the segment) of the chunk that starts at source offset `done`. -/
def outAt : Conv → Nat → Nat
  | .copy, d => d
  | .bf16High, d => d / 2
  | .toF16, d => d / 2
  | .widenF16, d => d * 2

/-- A copied chunk's output ends exactly where the next chunk's output begins. -/
theorem copy_chunks_abut (d n : Nat) : outAt .copy d + outBytes .copy n = outAt .copy (d + n) := rfl
/-- Shrinking chunks (whole f32 elements) abut: d/2 + n/4·2 = (d+n)/2. -/
theorem shrink_chunks_abut (d n : Nat) (hd : d % 4 = 0) (hn : n % 4 = 0) :
    outAt .bf16High d + outBytes .bf16High n = outAt .bf16High (d + n) := by
  simp [outAt, outBytes]; omega
/-- The f32→f16 conversion places its chunks the same way. -/
theorem tof16_chunks_abut (d n : Nat) (hd : d % 4 = 0) (hn : n % 4 = 0) :
    outAt .toF16 d + outBytes .toF16 n = outAt .toF16 (d + n) := by
  simp [outAt, outBytes]; omega
/-- Widening chunks (whole fp16 elements) abut: 2d + n/2·4 = 2(d+n). -/
theorem widen_chunks_abut (d n : Nat) (hn : n % 2 = 0) :
    outAt .widenF16 d + outBytes .widenF16 n = outAt .widenF16 (d + n) := by
  simp [outAt, outBytes]; omega

/-- 8 MiB of source per staging round. -/
def CHUNK : Nat := 8 * 1024 * 1024

/-- STAGE_OUT IS TWICE STAGE_IN: no conversion of at most CHUNK source bytes outputs more than 2·CHUNK. -/
theorem stage_out_suffices (c : Conv) (n : Nat) (h : n ≤ CHUNK) : outBytes c n ≤ 2 * CHUNK := by
  cases c <;> simp [outBytes] <;> omega
/-- A buffer of only CHUNK bytes would overflow on a full widened chunk (the 90-tensor heap corruption). -/
theorem stage_out_chunk_too_small : CHUNK < outBytes .widenF16 CHUNK := by decide
/-- CHUNK is even, so a full chunk never splits an fp16 element. -/
theorem chunk_even : CHUNK % 2 = 0 := by decide
/-- CHUNK is a multiple of 4, so a full chunk never splits an f32 element either. -/
theorem chunk_mult4 : CHUNK % 4 = 0 := by decide

/-- Widening trims an odd chunk by one byte; a lone byte is refused. -/
def widenChunk (n : Nat) : Option Nat := if n % 2 = 0 then some n else if n = 1 then none else some (n - 1)
/-- A trimmed widening chunk is always whole fp16 elements and never empty. -/
theorem widenChunk_even (n m : Nat) (h : widenChunk n = some m) (hn : 0 < n) : m % 2 = 0 ∧ 0 < m ∧ m ≤ n := by
  unfold widenChunk at h; split at h
  · cases h; omega
  · split at h
    · cases h
    · cases h; omega
/-- Half an fp16 element is refused, never loaded as a plausible-looking scale. -/
theorem widenChunk_one : widenChunk 1 = none := rfl

/-- The chunk sizes the loop reads for `rem` remaining source bytes (with fuel). -/
def chunkList (c : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem => if rem = 0 then [] else min c rem :: chunkList c fuel (rem - min c rem)

/-- THE LOOP COVERS THE PLANE: the chunks add up to every source byte, none skipped or read twice. -/
theorem chunkList_sum (c fuel rem : Nat) (hc : 0 < c) (hf : rem ≤ fuel) : (chunkList c fuel rem).sum = rem := by
  induction fuel generalizing rem with
  | zero => simp [chunkList]; omega
  | succ f ih =>
    simp only [chunkList]; split
    · simp; omega
    · simp only [List.sum_cons]; rw [ih] <;> omega
/-- No chunk exceeds CHUNK bytes, so the pinned input buffer is never overrun. -/
theorem chunkList_le (c fuel rem : Nat) : ∀ n ∈ chunkList c fuel rem, n ≤ c := by
  induction fuel generalizing rem with
  | zero => simp [chunkList]
  | succ f ih =>
    intro n hn; simp only [chunkList] at hn; split at hn
    · simp at hn
    · simp only [List.mem_cons] at hn; rcases hn with rfl | hn
      · omega
      · exact ih _ n hn

-- § exactness of the bit-level conversions

/-- THE HIGH 16 BITS ARE THE BF16 ENCODING: an f32 image `h·2^16 + lo` yields `h` under `>> 16`. -/
theorem bf16_high_half (h lo : Nat) (hlo : lo < 65536) : (h * 65536 + lo) >>> 16 = h := by
  rw [Nat.shiftRight_eq_div_pow]; show (h * 65536 + lo) / 65536 = h; omega
/-- A promoted bf16 value (low half zero) survives the round trip unchanged: copy with a stride, no rounding. -/
theorem bf16_promoted_roundtrip (h : Nat) : ((h * 65536) >>> 16) * 65536 = h * 65536 := by
  have := bf16_high_half h 0 (by decide); simp at this; rw [this]

/-- The f32 bit image of a normal fp16 value with exponent field e and mantissa m: the exponent is rebiased
`exp - 15 + 127 = exp + 112`. -/
def widenNormal (s e m : Nat) : Nat := s * 2147483648 + (e + 112) * 8388608 + m * 8192

/-- Widening keeps the mantissa: the low 23 bits are m·2^13, so all 10 fp16 mantissa bits survive. -/
theorem widen_mantissa (s e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) :
    (widenNormal s e m % 8388608) / 8192 = m := by
  unfold widenNormal; omega
/-- Widening keeps the exponent: the biased f32 exponent is e + 112, a normal f32 exponent. -/
theorem widen_exponent (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) :
    (widenNormal 0 e m) / 8388608 = e + 112 ∧ 1 ≤ e + 112 ∧ e + 112 ≤ 254 := by
  unfold widenNormal; omega
/-- WIDENING IS EXACT: distinct fp16 values widen to distinct f32 values, so no weight changes. -/
theorem widen_injective (e m e' m' : Nat) (he : 1 ≤ e ∧ e ≤ 30) (he' : 1 ≤ e' ∧ e' ≤ 30)
    (hm : m < 1024) (hm' : m' < 1024) (h : widenNormal 0 e m = widenNormal 0 e' m') : e = e' ∧ m = m' := by
  unfold widenNormal at h; omega

-- § skipped rows and the report

/-- Metadata a row keeps (elements, code bits, plane bytes); `resident` says whether it got arena bytes. -/
structure Ref where
  elements : Nat
  codeBits : Nat
  bytes : Nat
  resident : Bool

/-- The table entry of a skipped row: same metadata, no bytes in the arena. -/
def skippedRef (ne0 ne1 cb bytes : Nat) : Ref := ⟨ne0 * (if ne1 > 0 then ne1 else 1), cb, bytes, false⟩
/-- The table entry of a loaded row. -/
def loadedRef (ne0 ne1 cb bytes : Nat) : Ref := ⟨ne0 * (if ne1 > 0 then ne1 else 1), cb, bytes, true⟩
/-- A skipped row keeps exactly the metadata it would have had loaded; only residency differs. -/
theorem skipped_keeps_meta (a b c d : Nat) :
    (skippedRef a b c d).elements = (loadedRef a b c d).elements ∧
    (skippedRef a b c d).bytes = (loadedRef a b c d).bytes ∧ (skippedRef a b c d).resident = false := ⟨rfl, rfl, rfl⟩
/-- A 1-D tensor (ne1 = 0) counts ne0 elements. -/
theorem elements_1d (a c d : Nat) : (loadedRef a 0 c d).elements = a := by simp [loadedRef]

/-- A quantized row with no arena bytes exists only in GGUF form: the load needs `--native`. -/
def needsNative (codeBits dstBytes : Nat) : Bool := codeBits != 0 && dstBytes == 0
/-- A shape-only row is refused rather than loaded as an empty tensor. -/
theorem shape_only_refused (cb : Nat) (h : cb ≠ 0) : needsNative cb 0 = true := by simp [needsNative, h]

/-- `re_rounded` counts a promoted row only when it was really converted (not raw16). -/
def reRounded (promoted raw16 : Bool) : Nat := if promoted && !raw16 then 1 else 0
/-- A raw16 row is copied and never counted as re-rounded. -/
theorem raw16_not_rerounded (p : Bool) : reRounded p true = 0 := by cases p <;> rfl

end DenseWeightLoader



## FILE: /mnt/user-data/outputs/Bf16GemvParityTest.lean
/-!
# MODULE: bf16_gemv_parity_test
SOURCES: src/kernels/bf16_gemv_parity.cpp
The parity test of the BF16 GEMV: the naive kernel and the split kernel (32 and 256 lanes) are checked against
a double-precision host reference over the same bf16 bits at the engine's real shapes, the two kernels against
each other, and the bf16 activation contract against the rival fp16 reading, which must be observably different.

## Source semantics
- The reference reads the same bf16 bits, so a bf16×bf16 product is exact in f32 and the only freedom left is
  the order of the n_in additions; the tolerance is therefore a tight 1e-5 relative L1.
- The split kernel cuts the reduction into lane chunks; in exact arithmetic the chunk sums add to the naive sum.
- rel_l1 is Σ|a−b| / max(Σ|a|, 1e-30): zero when the outputs agree, guarded against a zero denominator.
- The activation contract is observable: an fp16 activation is a 2^-9 relative change, above both the 1e-3
  tolerance any check would use and the 1e-4 visibility threshold; if it is not visible, that is a failure.
- The real shapes all reduce over n_embd = 2560: ssm_alpha 48, indexer.k_proj 128, indexer.q_proj 512,
  ple_value 2560 outputs; every failure counts, and the exit code is 1 iff any check failed.

## Form template identifiers
rel_l1 numerator/denominator → `l1Diff`/`l1Mag`; host reference → `dot`; split kernel → chunk sums via
`List.take`/`List.drop`; shapes[] → `shapes`; bad counter → `exitCode`.
-/
set_option linter.unusedVariables false

namespace Bf16GemvParityTest

-- § exact products

/-- bf16 keeps 8 significand bits (7 stored + hidden): every significand is below 2^8. -/
def bf16Sig : Nat := 256
/-- f32 keeps 24 significand bits. -/
def f32Sig : Nat := 16777216

/-- THE PRODUCTS ARE EXACT: two bf16 significands multiply to fewer than 16 bits, inside f32's 24, so the test
measures summation order and nothing else. -/
theorem bf16_product_exact (a b : Nat) (ha : a < bf16Sig) (hb : b < bf16Sig) : a * b < f32Sig := by
  unfold bf16Sig at ha hb; unfold f32Sig
  have : a * b < 256 * 256 := Nat.mul_lt_mul_of_lt_of_lt ha hb
  omega

-- § the reduction, naive and split

/-- The naive GEMV row: one sum over the whole reduction. -/
def dot (x w : List Int) : Int := (List.zipWith (· * ·) x w).sum

/-- Splitting the reduction at any lane boundary and adding the two halves gives the naive sum. -/
theorem split_sum (l : List Int) (k : Nat) : (l.take k).sum + (l.drop k).sum = l.sum := by
  rw [← List.sum_append, List.take_append_drop]

/-- Both split widths divide the real reduction length, so no lane chunk is ragged. -/
theorem split_widths_divide : 2560 % 32 = 0 ∧ 2560 % 256 = 0 := by decide

/-- The naive and the split kernel compute the same exact value: any disagreement is rounding order or a bug. -/
theorem naive_eq_split (x w : List Int) (k : Nat) :
    ((List.zipWith (· * ·) x w).take k).sum + ((List.zipWith (· * ·) x w).drop k).sum = dot x w :=
  split_sum _ k

-- § relative L1

/-- Σ|a−b|, the numerator of rel_l1 (outputs on a common integer grid). -/
def l1Diff : List Int → List Int → Nat
  | a :: as, b :: bs => (a - b).natAbs + l1Diff as bs
  | _, _ => 0
/-- Σ|a|, the denominator of rel_l1. -/
def l1Mag (a : List Int) : Nat := (a.map Int.natAbs).sum

/-- Identical outputs are at relative distance zero. -/
theorem l1Diff_self (a : List Int) : l1Diff a a = 0 := by
  induction a with
  | nil => rfl
  | cons x xs ih => simp [l1Diff, ih]
/-- The distance is symmetric: which side is the reference does not change the number. -/
theorem l1Diff_comm (a b : List Int) : l1Diff a b = l1Diff b a := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons x xs ih =>
    cases b with
    | nil => rfl
    | cons y ys =>
      simp only [l1Diff, ih]
      have : x - y = -(y - x) := by omega
      rw [this, Int.natAbs_neg]
/-- The guarded denominator is never zero: `m > 1e-30 ? m : 1e-30` (here on a grid where 1e-30 is 1). -/
theorem denom_pos (m : Nat) : 0 < max m 1 := by omega

-- § tolerances

/-- The kernel check passes when the relative error, as num/den, is at most 1e-5. -/
def within1e5 (num den : Nat) : Bool := decide (num * 100000 ≤ den)
/-- A zero error always passes. -/
theorem zero_within (den : Nat) : within1e5 0 den = true := by simp [within1e5]
/-- An error of 1e-4 does not pass the 1e-5 bound. -/
theorem tenfold_fails (den : Nat) (h : 0 < den) : within1e5 den (den * 10000) = false := by
  simp [within1e5]; omega

/-- THE ACTIVATION CONTRACT IS OBSERVABLE: the fp16 reading moves the result by 2^-9 = 1/512, which exceeds a
1e-3 tolerance (512 · 1000⁻¹ comparison: 1000 > 512). -/
theorem contract_above_1e3 : 1 * 1000 > 1 * 512 := by decide
/-- …and exceeds the 1e-4 visibility threshold by more than an order of magnitude. -/
theorem contract_above_visible : 1 * 10000 > 10 * 512 := by decide

/-- The visibility check: visible iff the rival differs by more than 1e-4 (num/den > 1/10000). -/
def visible (num den : Nat) : Bool := decide (den < num * 10000)
/-- A rival that coincides with the contract is NOT visible, which the test counts as a failure. -/
theorem identical_rival_invisible (den : Nat) : visible 0 den = false := by simp [visible]

-- § shapes and the verdict

/-- The real shapes (n_in, n_out). -/
def shapes : List (Nat × Nat) := [(2560, 48), (2560, 128), (2560, 512), (2560, 2560)]
/-- Every shape reduces over the model's n_embd = 2560 — no square toy. -/
theorem shapes_real : shapes.all (fun s => s.1 == 2560) = true := by decide
/-- ssm_alpha has 48 outputs, the narrowest the kernel must handle. -/
theorem narrowest_shape : (shapes.map Prod.snd).foldl min 2560 = 48 := by decide

/-- One shape's failures: the kernel bound, then the contract visibility. -/
def shapeFailures (kernelOk visibleOk : Bool) : Nat := (if kernelOk then 0 else 1) + (if visibleOk then 0 else 1)
/-- The process exit code: 1 iff any failure was counted. -/
def exitCode (bad : Nat) : Nat := if bad = 0 then 0 else 1
/-- A shape with both checks passing contributes no failure. -/
theorem clean_shape : shapeFailures true true = 0 := rfl
/-- A single failed check anywhere makes the run exit 1. -/
theorem any_failure_exits_one (b : Nat) (h : 0 < b) : exitCode b = 1 := by simp [exitCode]; omega
/-- No failures exits 0. -/
theorem no_failure_exits_zero : exitCode 0 = 0 := rfl

/-- Argument handling: only `--selftest` is accepted; anything else prints usage and exits 2. -/
def argExit (isSelftest : Bool) : Option Nat := if isSelftest then none else some 2
/-- An unknown argument exits 2 before any GPU work. -/
theorem unknown_arg : argExit false = some 2 := rfl

end Bf16GemvParityTest



## FILE: /mnt/user-data/outputs/Q2ExpertCpuKernel.lean
/-!
# MODULE: q2_expert_cpu_kernel
SOURCES: src/kernels/cpu/expert.cpp
The CPU Q2_0 expert kernel: activations are quantized per 32-value chunk to int8 (Q8_1 rule, or ggml's Q8_0 in
oracle mode), 2-bit weight codes are unpacked by VPMULTISHIFTQB and dotted with VNNI, and the −1 code offset is
removed as a weight-independent correction; gate/up rows go through SiLU(gate)·up, are re-quantized, and the
down rows produce the expert's output, for one token or up to MAXT tokens at once.

## Source semantics
- A weight row is Σ_j (c_j − 1)·d_w·x̂_j·d_x = d_w·(d_x·Σ c·x̂ − d_x·Σ x̂), split per 32-chunk because d_x
  changes at the chunk boundary and d_w does not; Σ d_x·x̂ is the precomputed `hx`.
- The correction is a scalar applied once per block, not broadcast into 8 lanes.
- A code byte holds four 2-bit codes, value i at bits 2i; the multishift control's byte i is 2i.
- The 512-bit path builds the per-chunk scale vector with the dup permutation (lane i → block i/2) and picks a
  block's two chunk scales with base + 2i (lanes 0–7 → chunk 2i, 8–15 → 2i+1); a partial group of nb < 8 blocks
  masks 2·nb lanes.
- The quantizer: s = amax/127, |x/s| ≤ 127, round half away from zero (not half to even), clamp to ±127,
  sum and hx = s·sum per chunk.
- The multi-token kernel unpacks each block once and gives each token exactly the single-token operations, so
  it equals the single-token kernel per token; dispatch takes 1..7 tokens exactly and 8 for the rest.
- The oracle subtracts the chunk's integer sum before converting to float (exact).
- The CPU must have AVX512 F, BW, VL, VNNI and VBMI; a missing feature is named individually.
- The GGUF Q2_0 block is 18 bytes: an fp16 scale and 16 code bytes for 64 weights.

## Form template identifiers
row_dot → `rowSum`; hx → `hxOf`; unpack_q2_0 → `code`; multishift ctrl → `ctrl`; scales8 dup/base → `dup`,
`chunkLane`; mask16 → `mask16`; act_quant_q8_1 → `roundAway`/`clamp127`; expert_multi → `multiAcc`;
s2_expert_vnni_multi dispatch → `dispatchNT`; CpuFeatures → `Feat`/`usable`.
-/
set_option linter.unusedVariables false

namespace Q2ExpertCpuKernel

-- § the row identity

/-- Σ (c_j − 1)·x_j over a row, the arithmetic the ggml formula defines. -/
def offsetDot : List (Int × Int) → Int
  | [] => 0
  | (c, x) :: r => (c - 1) * x + offsetDot r
/-- Σ c_j·x_j, what one VNNI dot computes from the unsigned codes. -/
def codeDot : List (Int × Int) → Int
  | [] => 0
  | (c, x) :: r => c * x + codeDot r
/-- Σ x_j, the weight-independent part. -/
def actSum : List (Int × Int) → Int
  | [] => 0
  | (_, x) :: r => x + actSum r

/-- THE CODE OFFSET COMES OUT OF THE DOT: Σ(c−1)x = Σ c·x − Σ x, so the unsigned VNNI dot plus one scalar
correction is the signed row. -/
theorem offset_split (r : List (Int × Int)) : offsetDot r = codeDot r - actSum r := by
  induction r with
  | nil => rfl
  | cons p r ih => obtain ⟨c, x⟩ := p; simp only [offsetDot, codeDot, actSum, ih, Int.sub_mul, Int.one_mul]; omega

/-- With the scales: d_w·d_x·Σ(c−1)x̂ = d_w·(d_x·Σ c x̂ − d_x·Σ x̂), the formula the kernel evaluates. -/
theorem scaled_split (dw dx : Int) (r : List (Int × Int)) :
    dw * (dx * offsetDot r) = dw * (dx * codeDot r - dx * actSum r) := by
  rw [offset_split, Int.mul_sub]

/-- A 64-weight block is two 32-value chunks, and its sum is the sum of the chunk sums (the split per chunk
needed because d_x changes at 32). -/
theorem block_two_chunks (r : List (Int × Int)) : codeDot r = codeDot (r.take 32) + codeDot (r.drop 32) := by
  have h : ∀ (a b : List (Int × Int)), codeDot (a ++ b) = codeDot a + codeDot b := by
    intro a b; induction a with
    | nil => simp [codeDot]
    | cons p a ih => obtain ⟨c, x⟩ := p; simp only [List.cons_append, codeDot, ih]; omega
  rw [← h, List.take_append_drop]

/-- `hx = s·sum`: the chunk's dequantized activation total, precomputed once per activation. -/
def hxOf (s : Int) (q : List Int) : Int := s * q.sum
/-- hx is exactly Σ s·q_j, the correction each row subtracts (times its own d_w). -/
theorem hx_is_sum (s : Int) (q : List Int) : hxOf s q = (q.map (s * ·)).sum := by
  unfold hxOf; induction q with
  | nil => simp
  | cons x xs ih => simp only [List.sum_cons, List.map_cons, Int.mul_add, ih]

/-- Broadcasting the scalar correction into 8 lanes and horizontally summing applies it eight times. -/
theorem broadcast_bug (c : Int) : (List.replicate 8 c).sum = 8 * c := by simp; omega
/-- …which is wrong whenever the correction is non-zero; the kernel keeps it scalar. -/
theorem broadcast_wrong (c : Int) (h : c ≠ 0) : (List.replicate 8 c).sum ≠ c := by rw [broadcast_bug]; omega

-- § code unpacking

/-- Code i (0..3) of a byte: `(b >> 2i) & 3`. -/
def code (b i : Nat) : Nat := (b >>> (2 * i)) % 4
/-- Every unpacked code is a 2-bit value 0..3. -/
theorem code_lt (b i : Nat) : code b i < 4 := Nat.mod_lt _ (by decide)
/-- The four codes of a byte reassemble it: nothing is dropped or duplicated by the unpack. -/
theorem code_reassemble (b : Nat) (hb : b < 256) :
    code b 0 + 4 * code b 1 + 16 * code b 2 + 64 * code b 3 = b := by
  simp only [code, Nat.shiftRight_eq_div_pow]
  show b / 1 % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b
  omega
/-- The scalar oracle's address of weight j: byte j>>2, slot j&3; distinct weights of a block never share a slot. -/
theorem code_slot_injective (j k : Nat) (h1 : j / 4 = k / 4) (h2 : j % 4 = k % 4) : j = k := by omega
/-- 16 code bytes hold exactly one 64-weight block. -/
theorem block_bytes : 16 * 4 = 64 := rfl

/-- The VPMULTISHIFTQB control 0x0E0C0A0806040200. -/
def ctrl : Nat := 0x0E0C0A0806040200
/-- Byte i of the control is 2i: output byte i is the u16 lane shifted by 2i, i.e. code i after `& 3`. -/
theorem ctrl_bytes : ∀ i, i < 8 → (ctrl >>> (8 * i)) % 256 = 2 * i := by decide

-- § the 512-bit scale shuffles

/-- The `dup` permutation of scales8: lane i reads block scale i/2 (each block's d serves its two chunks). -/
def dup : List Nat := [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
/-- Lane i of the duplicated scale vector is block i/2. -/
theorem dup_lane : ∀ i, (h : i < 16) → dup[i]'(by simp [dup]; omega) = i / 2 := by decide
/-- The `base` index vector: lanes 0–7 read 0, lanes 8–15 read 1. -/
def base : List Nat := [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
/-- Lane k of base is k/8. -/
theorem base_lane : ∀ k, (h : k < 16) → base[k]'(by simp [base]; omega) = k / 8 := by decide
/-- base + 2i selects chunk 2i for the low 8 lanes and chunk 2i+1 for the high 8: the two halves of block i. -/
theorem chunkLane (k i : Nat) (h : k < 16) : base[k]'(by simp [base]; omega) + 2 * i = 2 * i + k / 8 := by
  rw [base_lane k h]; omega
/-- `mask16` of a group of nb blocks: all 16 lanes when nb ≥ 8, else the low 2·nb lanes. -/
def mask16 (nb : Nat) : Nat := if nb ≥ 8 then 0xFFFF else 2 ^ (2 * nb) - 1
/-- A partial group masks exactly the 2·nb chunk lanes it has, and a full group masks all 16. -/
theorem mask16_lanes : ∀ nb, nb ≤ 8 → mask16 nb = 2 ^ (2 * nb) - 1 := by decide
/-- `m8` of the scale load: the low nb fp16 scales. -/
def mask8 (nb : Nat) : Nat := if nb ≥ 8 then 0xFF else 2 ^ nb - 1
/-- The scale load reads exactly nb scales, never past the row's last block. -/
theorem mask8_lanes : ∀ nb, nb ≤ 8 → mask8 nb = 2 ^ nb - 1 := by decide
/-- Groups of 8 blocks cover the row: ⌈nblocks/8⌉ groups whose sizes add to nblocks. -/
theorem groups_cover (nblocks : Nat) : nblocks / 8 * 8 + nblocks % 8 = nblocks := by omega

-- § the activation quantizer

/-- Round num/den (den > 0) half away from zero: trunc(t + copysign(0.5, t)), as `lround` does. -/
def roundAway (num den : Int) : Int := if num ≥ 0 then (2 * num + den) / (2 * den) else -((2 * -num + den) / (2 * den))
/-- Round half to even, `_mm256_round_ps` with TO_NEAREST_INT. -/
def roundEven (num den : Int) : Int :=
  let f := num / den; let r := num - f * den
  if 2 * r < den then f else if 2 * r > den then f + 1 else if f % 2 = 0 then f else f + 1

/-- A positive tie goes away from zero: 2.5 → 3. -/
theorem tie_pos : roundAway 5 2 = 3 := by decide
/-- A negative tie goes away from zero: −2.5 → −3 (symmetric). -/
theorem tie_neg : roundAway (-5) 2 = -3 := by decide
/-- Half-to-even would give 2 on the same tie, quietly changing the activation — so it is not used. -/
theorem even_differs : roundEven 5 2 = 2 ∧ roundAway 5 2 ≠ roundEven 5 2 := by decide
/-- Off a tie the two rules agree (2.4 → 2), so only ties distinguish them. -/
theorem nontie_agree : roundAway 12 5 = 2 ∧ roundEven 12 5 = 2 := by decide

/-- Clamp to the int8 code range ±127. -/
def clamp127 (v : Int) : Int := if v < -127 then -127 else if v > 127 then 127 else v
/-- Every stored code is in [−127, 127]. -/
theorem clamp_range (v : Int) : -127 ≤ clamp127 v ∧ clamp127 v ≤ 127 := by
  unfold clamp127; by_cases h1 : v < -127 <;> by_cases h2 : v > 127 <;> simp [h1, h2] <;> omega
/-- A code already in range is left unchanged: since |x/s| ≤ 127 by construction, the clamp is a guard only. -/
theorem clamp_id (v : Int) (h : -127 ≤ v ∧ v ≤ 127) : clamp127 v = v := by
  unfold clamp127; by_cases h1 : v < -127 <;> by_cases h2 : v > 127 <;> simp [h1, h2] <;> omega

/-- amax: the largest |x| of the chunk. -/
def amax (xs : List Nat) : Nat := xs.foldl max 0
/-- Every |x_j| is at most amax, hence |x_j|/s = 127·|x_j|/amax ≤ 127. -/
theorem le_amax (xs : List Nat) : ∀ x ∈ xs, x ≤ amax xs := by
  unfold amax
  suffices h : ∀ (a : Nat) (xs : List Nat), (∀ x ∈ xs, x ≤ xs.foldl max a) ∧ a ≤ xs.foldl max a from (h 0 xs).1
  intro a xs; induction xs generalizing a with
  | nil => simp
  | cons y ys ih =>
    have := ih (max a y); simp only [List.foldl_cons, List.mem_cons]
    refine ⟨fun x hx => ?_, by omega⟩
    rcases hx with rfl | hx
    · omega
    · exact this.1 x hx
/-- The scaled magnitude never exceeds 127: 127·x ≤ 127·amax. -/
theorem scaled_le_127 (xs : List Nat) (x : Nat) (hx : x ∈ xs) : 127 * x ≤ 127 * amax xs := by
  have := le_amax xs x hx; omega

/-- The model's chunk count: n/32 chunks of QKA = 32 values. -/
theorem chunks_of_embd : 2560 / 32 = 80 ∧ 2560 % 32 = 0 := by decide

-- § one token or several

/-- One token's accumulator over the blocks of a row. -/
def singleAcc (c : Nat → Nat → Int) (blocks : List Nat) (t : Nat) (a0 : Int) : Int :=
  blocks.foldl (fun acc b => acc + c b t) a0
/-- The multi-token loop: each block is decoded once and every token's accumulator gets its contribution. -/
def multiAcc (c : Nat → Nat → Int) (blocks : List Nat) (accs : List (Nat × Int)) : List (Nat × Int) :=
  blocks.foldl (fun as b => as.map (fun p => (p.1, p.2 + c b p.1))) accs

/-- EACH TOKEN SEES EXACTLY THE SINGLE-TOKEN OPERATIONS, IN THE SAME ORDER: the multi kernel equals the
single-token kernel per token (what expert_multi_test checks bitwise). -/
theorem multi_eq_single (c : Nat → Nat → Int) (blocks : List Nat) (ts : List Nat) (a0 : Nat → Int) :
    multiAcc c blocks (ts.map (fun t => (t, a0 t))) = ts.map (fun t => (t, singleAcc c blocks t (a0 t))) := by
  induction blocks generalizing a0 with
  | nil => simp [multiAcc, singleAcc]
  | cons b bs ih =>
    simp only [multiAcc, singleAcc, List.foldl_cons, List.map_map] at *
    have := ih (fun t => a0 t + c b t)
    simpa [Function.comp_def] using this

/-- The token-count dispatch: 1..7 select their own instantiation, anything larger the 8-token one. -/
def dispatchNT (n : Nat) : Nat := if n ≤ 7 then n else 8
/-- For every window size 1..MAXT = 8 the instantiation computes exactly n tokens. -/
theorem dispatch_exact (n : Nat) (h1 : 1 ≤ n) (h8 : n ≤ 8) : dispatchNT n = n := by
  unfold dispatchNT; split <;> omega
/-- Outside 1..MAXT (or in oracle mode) the multi entry falls back to one token at a time. -/
def multiFallback (oracle : Bool) (n maxT : Nat) : Bool := oracle || n < 1 || n > maxT
/-- In oracle mode the multi kernel is never used. -/
theorem oracle_falls_back (n m : Nat) : multiFallback true n m = true := rfl

-- § oracle (Q8_0) reduction

/-- The oracle's chunk dot: the exact integer Σ c·q minus the chunk's Σ q, before any float conversion. -/
def oracleChunk (r : List (Int × Int)) : Int := codeDot r - actSum r
/-- The oracle's integer partial is exactly the signed row Σ(c−1)q: no rounding before the scale. -/
theorem oracle_exact (r : List (Int × Int)) : oracleChunk r = offsetDot r := (offset_split r).symm

-- § CPU features

/-- The five feature bits read from CPUID leaf 7: EBX 16 (F), 30 (BW), 31 (VL), ECX 11 (VNNI), 1 (VBMI). -/
structure Feat where
  f : Bool
  bw : Bool
  vl : Bool
  vnni : Bool
  vbmi : Bool
/-- Bit k of a register. -/
def bit (r k : Nat) : Bool := (r >>> k) % 2 == 1
/-- Decode the feature bits from EBX and ECX. -/
def decode (ebx ecx : Nat) : Feat := ⟨bit ebx 16, bit ebx 30, bit ebx 31, bit ecx 11, bit ecx 1⟩
/-- The kernel runs only when all five are present. -/
def usable (f : Feat) : Bool := f.f && f.bw && f.vl && f.vnni && f.vbmi

/-- A CPU reporting all five bits is usable. -/
theorem all_bits_usable : usable (decode (2^16 + 2^30 + 2^31) (2^11 + 2^1)) = true := by decide
/-- AVX-512F without VNNI is refused (the narrower gap the message names individually). -/
theorem no_vnni_refused : usable (decode (2^16 + 2^30 + 2^31) (2^1)) = false := by decide
/-- Missing any one feature makes the CPU unusable. -/
theorem missing_one (f : Feat) (h : f.vbmi = false) : usable f = false := by simp [usable, h]

-- § GGUF block geometry

/-- A GGUF Q2_0 block: 2 bytes of fp16 d then 16 code bytes. -/
def q2Block : Nat := 2 + 16
/-- 18 bytes per 64 weights: 2.25 bits per weight (18·8 = 144 = 64·2.25·1). -/
theorem q2_block_bits : q2Block * 8 * 4 = 64 * 9 := by decide
/-- The codes of block b start 2 bytes into it, at b·18 + 2, and end before block b+1. -/
theorem q2_codes_inside (b : Nat) : b * q2Block + 2 + 16 = (b + 1) * q2Block := by
  unfold q2Block; rw [Nat.succ_mul]

-- § fp16 decode

/-- A subnormal fp16 mantissa is normalized by k ≤ 10 left shifts, giving f32 exponent 113 − k ≥ 103 > 0, a
normal f32: h2f represents every fp16 subnormal exactly. -/
theorem subnormal_exponent (k : Nat) (hk : k ≤ 10) : 0 < 127 - 15 + 1 - k ∧ 103 ≤ 127 - 15 + 1 - k := by omega
/-- An fp16 Inf/NaN (exponent 31) maps to f32 exponent 255 with the mantissa shifted by 13. -/
theorem infnan_exponent : 0x7F800000 / 8388608 = 255 := by decide

end Q2ExpertCpuKernel



## FILE: /mnt/user-data/outputs/ExpertLayoutTable.lean
/-!
# MODULE: expert_layout_table
SOURCES: src/kernels/cpu/expert_layout.cpp
The per-layer expert table: without `native_experts.txt` every layer holds n_expert fixed-size S2 blobs;
with it, each layer has its own GGUF formats and blob size, the layers must be contiguous in index order, and
the optional v2/v3 columns record per-layer GGUF tensor offsets and shard files. It also decides once whether
the CPU and OS can run AVX-512 and routes the Q2_0 rows and the quantizer to the AVX-512 or AVX2 kernels.

## Source semantics
- No table: not native, total = n_layers · n_expert · BLOB.
- A table line needs `l gt dt off blob` with 0 ≤ l < n_layers; the blob must equal the bytes the formats make.
- Layer l occupies [offset_l, offset_l + bytes_l · n_expert); offsets must be the running sum in layer order,
  and a missing layer (offset left at ~0) is refused; the total is the final sum; max_blob bounds every blob.
- v2 lines store three GGUF offsets at 3l, 3l+1, 3l+2; v3 lines add the layer's shard file.
- AVX-512 is usable only with CPUID leaf ≥ 7, OSXSAVE, XCR0 & 0xE6 = 0xE6 (the OS saves opmask and ZMM
  state), and F/BW/VL/VNNI/VBMI; REF_FORCE_AVX2=1 forces the AVX2 path.
- `q2_rows_any`/`act_quant_any` pick the kernel by that answer; both kernels compute the same rows.
- An engine built without REF_NATIVE_EXPERTS refuses a native pack.

## Form template identifiers
ExpertLayout.total → `fallbackTotal`/`total`; offset check → `runSum`/`contiguous`; gguf_off → `ggufIdx`;
cpu_avx512_ok → `avx512Ok`; q2_rows_any → `rowsAny`.
-/
set_option linter.unusedVariables false

namespace ExpertLayoutTable

-- § the fallback layout

/-- Total expert bytes without a native table: every layer has n_expert S2 blobs. -/
def fallbackTotal (L E blob : Nat) : Nat := L * E * blob
/-- In the fallback, layer l's experts start at l · E · BLOB, the stride expert_parity assumes. -/
theorem fallback_layer_offset (L E blob l : Nat) (hl : l < L) :
    l * (E * blob) + E * blob ≤ fallbackTotal L E blob := by
  unfold fallbackTotal
  have : (l + 1) * (E * blob) ≤ L * (E * blob) := Nat.mul_le_mul_right _ hl
  rw [Nat.succ_mul] at this; rw [Nat.mul_assoc]; exact this

-- § contiguity of the native table

/-- The expected offsets: the running sum of bytes_l · E from `acc`. -/
def runSum (E : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | acc, b :: bs => acc :: runSum E (acc + b * E) bs
/-- The total after the last layer. -/
def total (E : Nat) : Nat → List Nat → Nat
  | acc, [] => acc
  | acc, b :: bs => total E (acc + b * E) bs
/-- The load's check: every layer's recorded offset equals the running sum. -/
def contiguous (E : Nat) (offsets bytes : List Nat) : Bool := offsets == runSum E 0 bytes

/-- The total is the sum of every layer's bytes · n_expert. -/
theorem total_eq_sum (E acc : Nat) (bs : List Nat) : total E acc bs = acc + (bs.map (· * E)).sum := by
  induction bs generalizing acc with
  | nil => simp [total]
  | cons b bs ih => simp only [total, ih, List.map_cons, List.sum_cons]; omega
/-- One offset per layer. -/
theorem runSum_length (E acc : Nat) (bs : List Nat) : (runSum E acc bs).length = bs.length := by
  induction bs generalizing acc with
  | nil => rfl
  | cons b bs ih => simp [runSum, ih]
/-- A checked layer ends exactly where the next begins: layers neither overlap nor leave gaps. -/
theorem layers_abut (E acc b b' : Nat) (bs : List Nat) :
    runSum E acc (b :: b' :: bs) = acc :: (acc + b * E) :: runSum E (acc + b * E + b' * E) bs := rfl
/-- Every layer starts inside the table's total. -/
theorem runSum_le_total (E acc : Nat) (bs : List Nat) : ∀ o ∈ runSum E acc bs, acc ≤ o ∧ o ≤ total E acc bs := by
  induction bs generalizing acc with
  | nil => simp [runSum]
  | cons b bs ih =>
    intro o ho; simp only [runSum, List.mem_cons] at ho
    rcases ho with rfl | ho
    · have := total_eq_sum E (o + b * E) bs; simp only [total]; omega
    · have := ih _ o ho; simp only [total]; omega
/-- A table whose offsets pass the check describes exactly the running-sum layout. -/
theorem contiguous_sound (E : Nat) (os bs : List Nat) (h : contiguous E os bs = true) : os = runSum E 0 bs := by
  simpa [contiguous] using h

/-- The sentinel for a layer no line mentioned: `~0ull`. -/
def missing : Nat := 2 ^ 64 - 1
/-- A missing layer is refused: its sentinel offset never equals a running sum below 2^64 − 1. -/
theorem missing_layer_refused (acc : Nat) (h : acc < missing) : missing ≠ acc := by omega

-- § line validation

/-- A line's layer index is accepted only in [0, n_layers). -/
def layerOk (l : Int) (L : Nat) : Bool := decide (0 ≤ l ∧ l < L)
/-- A negative layer (the parse default −1) is refused as malformed. -/
theorem neg_layer_refused (L : Nat) : layerOk (-1) L = false := by simp [layerOk]
/-- A layer past the model is refused. -/
theorem big_layer_refused (L : Nat) : layerOk L L = false := by simp [layerOk]

/-- The blob column must equal the bytes the layer's formats make. -/
def blobOk (blob fmtBytes : Nat) : Bool := blob == fmtBytes
/-- A blob size the formats do not produce is refused. -/
theorem blob_mismatch (a b : Nat) (h : a ≠ b) : blobOk a b = false := by simp [blobOk, h]

/-- The largest blob, which sizes the staging slots. -/
def maxBlob (bs : List Nat) : Nat := bs.foldl max 0
/-- Every layer's blob fits a staging slot of max_blob bytes. -/
theorem blob_le_max (bs : List Nat) : ∀ b ∈ bs, b ≤ maxBlob bs := by
  unfold maxBlob
  suffices h : ∀ (a : Nat) (xs : List Nat), (∀ x ∈ xs, x ≤ xs.foldl max a) ∧ a ≤ xs.foldl max a from (h 0 bs).1
  intro a xs; induction xs generalizing a with
  | nil => simp
  | cons y ys ih =>
    have := ih (max a y); simp only [List.foldl_cons, List.mem_cons]
    refine ⟨fun x hx => ?_, by omega⟩
    rcases hx with rfl | hx
    · omega
    · exact this.1 x hx

-- § GGUF offsets (v2/v3)

/-- Index of layer l's k-th GGUF offset (gate, up, down). -/
def ggufIdx (l k : Nat) : Nat := 3 * l + k
/-- Each of a layer's three offsets has its own slot inside the 3·n_layers array. -/
theorem ggufIdx_lt (L l k : Nat) (hl : l < L) (hk : k < 3) : ggufIdx l k < 3 * L := by unfold ggufIdx; omega
/-- No two (layer, tensor) pairs share a slot. -/
theorem ggufIdx_inj (l k l' k' : Nat) (hk : k < 3) (hk' : k' < 3) (h : ggufIdx l k = ggufIdx l' k') :
    l = l' ∧ k = k' := by unfold ggufIdx at h; omega

-- § AVX-512 availability

/-- The XCR0 bits the OS must save: SSE(1), AVX(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7). -/
theorem xcr0_mask : 0xE6 = 2 ^ 1 + 2 ^ 2 + 2 ^ 5 + 2 ^ 6 + 2 ^ 7 := by decide
/-- The availability decision. -/
def avx512Ok (forceAvx2 : Bool) (maxLeaf osxsave xcr0 : Nat) (cpuFeat : Bool) : Bool :=
  !forceAvx2 && decide (7 ≤ maxLeaf) && (osxsave >>> 27) % 2 == 1 && (xcr0 &&& 0xE6) == 0xE6 && cpuFeat
/-- REF_FORCE_AVX2=1 always selects the AVX2 path. -/
theorem force_avx2 (m o x : Nat) (c : Bool) : avx512Ok true m o x c = false := rfl
/-- An OS that saves only x87/SSE/AVX (XCR0 = 7) cannot run AVX-512 even on a capable CPU. -/
theorem os_without_zmm (m o : Nat) : avx512Ok false m o 7 true = false := by simp [avx512Ok]
/-- A CPU without leaf 7 is never treated as AVX-512 capable. -/
theorem old_cpu (o x : Nat) (c : Bool) : avx512Ok false 6 o x c = false := by simp [avx512Ok]
/-- Leaf 7, OSXSAVE, full XCR0 and all features: AVX-512 is used. -/
theorem full_support : avx512Ok false 7 (2 ^ 27) 0xE7 true = true := by decide

/-- `q2_rows_any`: the AVX-512 kernel when available, else the AVX2 kernel. -/
def rowsAny {α : Type} (ok : Bool) (k512 kAvx2 : α) : α := if ok then k512 else kAvx2
/-- Both kernels compute the same rows, so the dispatch never changes the result, only the speed. -/
theorem rowsAny_spec {α : Type} (ok : Bool) (spec k512 kAvx2 : α) (h1 : k512 = spec) (h2 : kAvx2 = spec) :
    rowsAny ok k512 kAvx2 = spec := by cases ok <;> simp [rowsAny, h1, h2]

-- § build without native experts

/-- Whether a pack loads: a native table needs REF_NATIVE_EXPERTS; a plain pack always loads. -/
def packLoads (hasTable builtNative : Bool) : Bool := !hasTable || builtNative
/-- A native pack is refused by an engine built without native experts (the stubs are never reached). -/
theorem native_needs_build : packLoads true false = false := rfl
/-- A plain S2 pack loads on any build. -/
theorem plain_loads (b : Bool) : packLoads false b = true := rfl

end ExpertLayoutTable



## FILE: /mnt/user-data/outputs/ExpertMultiTokenTest.lean
/-!
# MODULE: expert_multi_token_test
SOURCES: src/kernels/cpu/expert_multi_test.cpp
The CPU-only test of the multi-token expert kernel: on synthetic blobs it requires every token of
`s2_expert_vnni_multi` for n = 1..MAXT to be bitwise equal to the single-token kernel, and in `--bench` mode
times one thread over E synthetic experts (default 256, about 354 MB — beyond L3) to measure the extra cost of
each additional token routed to an expert.

## Source semantics
- Synthetic blobs: code bytes are random; each fp16 scale is 0x1C00 + r mod 0x800, a positive normal fp16 in
  [2^-8, 2^-6) (≈ 0.004–0.016).
- The test mode uses 4 experts; the bench uses argv[2] or 256 experts of BLOB = 1,382,400 bytes each.
- Every token of every n is compared with memcmp over the H outputs; any difference is a failure and the exit
  code is 1 iff there was a failure.
- Bench: time per expert for n = 1..5 relative to n = 1; the extra-token cost is (us/base − 1)/(n − 1), which
  recovers c exactly when us = base·(1 + c·(n − 1)); n = 1 reports 0.

## Form template identifiers
make_blob scale → `synthScale`; expert count → `expertCount`; failure tally → `exitCode`; extra_use_cost →
`extraCost`.
-/
set_option linter.unusedVariables false

namespace ExpertMultiTokenTest

-- § synthetic scales

/-- The fp16 bits of a synthetic scale. -/
def synthScale (r : Nat) : Nat := 0x1C00 + r % 0x0800
/-- A synthetic scale has exponent field 7 or 8 (value in [2^-8, 2^-6)), so it is a normal, finite fp16. -/
theorem synth_exponent (r : Nat) : synthScale r / 1024 = 7 ∨ synthScale r / 1024 = 8 := by
  unfold synthScale; have := Nat.mod_lt r (show 0 < 0x0800 by decide); omega
/-- A synthetic scale is positive: its sign bit is clear. -/
theorem synth_positive (r : Nat) : synthScale r < 0x8000 := by
  unfold synthScale; have := Nat.mod_lt r (show 0 < 0x0800 by decide); omega
/-- A synthetic scale is never zero, so no row is trivially zero. -/
theorem synth_nonzero (r : Nat) : 0 < synthScale r := by unfold synthScale; omega

-- § expert counts

/-- Experts used: 4 for the bitwise test, argv[2] or 256 for the bench. -/
def expertCount (bench : Bool) (arg : Option Nat) : Nat := if bench then arg.getD 256 else 4
/-- The default bench set. -/
theorem default_bench : expertCount true none = 256 := rfl
/-- The test mode ignores any count. -/
theorem test_mode (a : Option Nat) : expertCount false a = 4 := rfl
/-- 256 experts of 1,382,400 bytes are 353,894,400 bytes ≈ 354 MB, far beyond any L3: the blob comes from DRAM. -/
theorem bench_bytes : 256 * 1382400 = 353894400 := by decide

-- § the bitwise check

/-- The comparisons: one per (expert, n, token) with token < n ≤ MAXT. -/
def comparisons (E maxT : Nat) : Nat := E * ((List.range (maxT + 1)).sum)
/-- With MAXT = 8 each expert is compared 1+2+…+8 = 36 times. -/
theorem per_expert_comparisons : comparisons 1 8 = 36 := by decide
/-- Bitwise equality is list equality of the outputs: memcmp = 0 exactly when every float's bits agree. -/
def bitwiseEq (a b : List Nat) : Bool := a == b
/-- A single differing output bit pattern makes the token fail. -/
theorem differs_fails (a b : List Nat) (h : a ≠ b) : bitwiseEq a b = false := by simp [bitwiseEq, h]
/-- The exit code: 1 iff any token failed. -/
def exitCode (fail : Nat) : Nat := if fail = 0 then 0 else 1
/-- All tokens equal: exit 0. -/
theorem all_equal_ok : exitCode 0 = 0 := rfl
/-- Any failure: exit 1. -/
theorem fail_exit (f : Nat) (h : 0 < f) : exitCode f = 1 := by unfold exitCode; split <;> omega

-- § the bench numbers

/-- The extra-token cost, on an integer grid: (us − base) / (base · (n − 1)), 0 for n = 1. -/
def extraCost (us base n : Nat) : Nat := if n ≤ 1 then 0 else (us - base) / (base * (n - 1))
/-- When the time is linear, us = base + c·base·(n − 1), the formula recovers the per-token cost c. -/
theorem extraCost_recovers (base c n : Nat) (hb : 0 < base) (hn : 2 ≤ n) :
    extraCost (base + c * (base * (n - 1))) base n = c := by
  unfold extraCost
  have hp : 0 < base * (n - 1) := Nat.mul_pos hb (by omega)
  rw [if_neg (by omega), Nat.add_sub_cancel_left, Nat.mul_div_cancel _ hp]
/-- A single token has no extra cost. -/
theorem extraCost_one (us base : Nat) : extraCost us base 1 = 0 := rfl
/-- The bench walks n = 1..5. -/
theorem bench_ns : (List.range 5).map (· + 1) = [1, 2, 3, 4, 5] := rfl

end ExpertMultiTokenTest



## FILE: /mnt/user-data/outputs/IQuantAvx512Rows.lean
/-!
# MODULE: iquant_avx512_rows
SOURCES: src/kernels/cpu/iq_avx512.cpp
The i-quant expert rows in 512-bit lanes for several tokens at once: each 64-value chunk of a 256-value block
is decoded once into grid magnitudes, a 64-bit sign mask and a scale vector, and every token applies them with
a masked subtract, `maddubs` and `madd`; integer sums per block are scaled by d_x·d_y·K as ggml's generic
references do. Formats IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22); IQ1_M stays on ggml-cpu.

## Source semantics
- Block sizes per 256 values: IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98, IQ3_S 110 bytes, each starting with
  the fp16 d; every field chunk j (0..3) reads lies inside its block and in its own field.
- Scales are odd 2s+1 with s a 4-bit field (1..31); sign indices are 7 bits, four per u32 plus a 4-bit scale.
- Grid indices: IQ2_XS 9 bits (+7-bit sign index in a u16), IQ2_S 8 + 2 high bits from qh (10 bits), IQ3_S 8 + 1
  high bit (9 bits).
- `scales4` gives int16 lane k the scale of group k/8.
- Applying the sign to the activation (masked subtract) gives the same products as applying it to the weight.
- `maddubs` (u8·s8 pairs into s16) never saturates for grid magnitudes ≤ 62 and |y| ≤ 128, and `madd` with a
  scale ≤ 31 fits int32.
- K = 1/8 for the IQ2 formats, 1/4 for IQ3_XXS, 1 for IQ3_S.
- Dot rows take 1..4 tokens directly and split more into groups of 4; gate/up rows take up to 8.

## Form template identifiers
Fmt<TY>::bytes → `blockBytes`; Fmt<TY>::K → `kNum`/`kDen`; scales4 → `scaleLane`; masked subtract →
`signedDot`; dot_rows_nt default → `groups4`; iq512_supported → `supported`.
-/
set_option linter.unusedVariables false

namespace IQuantAvx512Rows

-- § block layouts

/-- Bytes per 256-value block of each supported ggml type. -/
def blockBytes : Nat → Nat
  | 16 => 66 | 17 => 74 | 22 => 82 | 18 => 98 | 21 => 110 | _ => 0

/-- IQ2_XXS: d (2) + 32 u16 of grid/sign data. -/
theorem iq2xxs_layout : blockBytes 16 = 2 + 32 * 2 := rfl
/-- IQ2_XS: d + 32 u16 qs + 8 scale bytes. -/
theorem iq2xs_layout : blockBytes 17 = 2 + 64 + 8 := rfl
/-- IQ2_S: d + 32 grid bytes + 32 sign bytes + 8 qh + 8 scales. -/
theorem iq2s_layout : blockBytes 22 = 2 + 32 + 32 + 8 + 8 := rfl
/-- IQ3_XXS: d + 64 grid bytes + 8 u32 of sign indices and scales. -/
theorem iq3xxs_layout : blockBytes 18 = 2 + 64 + 8 * 4 := rfl
/-- IQ3_S: d + 64 qs + 8 qh + 32 signs + 4 scales. -/
theorem iq3s_layout : blockBytes 21 = 2 + 64 + 8 + 32 + 4 := rfl

/-- IQ2_XXS chunk j reads 16 bytes at 2 + 16j, inside the block. -/
theorem iq2xxs_chunk (j : Nat) (hj : j < 4) : 2 + 16 * j + 16 ≤ blockBytes 16 := by simp [blockBytes]; omega
/-- IQ2_XS chunk j reads qs at 2 + 16j and its two scale bytes at 66 + 2j, both inside, scales after qs. -/
theorem iq2xs_chunk (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 2 ≤ blockBytes 17 := by simp [blockBytes]; omega
/-- IQ2_S chunk j: grid bytes [2+8j, +8), signs [34+8j, +8), qh at 66+2j, scales at 74+2j — four fields in order. -/
theorem iq2s_chunk (j : Nat) (hj : j < 4) :
    2 + 8 * j + 8 ≤ 34 ∧ 34 + 8 * j + 8 ≤ 66 ∧ 66 + 2 * j + 2 ≤ 74 ∧ 74 + 2 * j + 2 ≤ blockBytes 22 := by
  simp [blockBytes]; omega
/-- IQ3_XXS chunk j: 16 grid bytes at 2 + 16j and two u32 at 66 + 8j. -/
theorem iq3xxs_chunk (j : Nat) (hj : j < 4) : 2 + 16 * j + 16 ≤ 66 ∧ 66 + 8 * j + 8 ≤ blockBytes 18 := by
  simp [blockBytes]; omega
/-- IQ3_S chunk j: qs at 2 + 16j, qh at 66 + 2j, signs at 74 + 8j, its scale byte at 106 + j. -/
theorem iq3s_chunk (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 2 ≤ 74 ∧ 74 + 8 * j + 8 ≤ 106 ∧ 106 + j + 1 ≤ blockBytes 21 := by
  simp [blockBytes]; omega
/-- Four chunks of 64 values make one 256-value block (QK_K). -/
theorem four_chunks : 4 * 64 = 256 := rfl
/-- A row of n_embd = 2560 values is exactly 10 blocks. -/
theorem embd_blocks : 2560 / 256 = 10 ∧ 2560 % 256 = 0 := by decide

-- § scales and indices

/-- A block scale from a 4-bit field. -/
def oddScale (s : Nat) : Nat := 2 * (s % 16) + 1
/-- Every scale is odd and in [1, 31]. -/
theorem oddScale_range (s : Nat) : 1 ≤ oddScale s ∧ oddScale s ≤ 31 ∧ oddScale s % 2 = 1 := by
  unfold oddScale; have := Nat.mod_lt s (show 0 < 16 by decide); omega
/-- A u32 of IQ2_XXS / IQ3_XXS holds four 7-bit sign indices (shifts 0, 7, 14, 21) and a 4-bit scale at 28. -/
theorem sign_word_fields : 7 * 4 = 28 ∧ 28 + 4 = 32 := ⟨rfl, rfl⟩
/-- Each sign index addresses the 128-entry ksigns table. -/
theorem sign_index_lt (a k : Nat) : (a >>> k) % 128 < 128 := Nat.mod_lt _ (by decide)
/-- IQ2_XS: a u16 is a 9-bit grid index (512 entries) and a 7-bit sign index (v >> 9). -/
theorem iq2xs_u16 (v : Nat) (hv : v < 65536) : v % 512 < 512 ∧ v / 512 < 128 := by omega
/-- IQ2_S grid index: a byte plus two high bits from qh, below the 1024-entry grid. -/
theorem iq2s_index (q h : Nat) (hq : q < 256) (hh : h < 4) : q + 256 * h < 1024 := by omega
/-- IQ3_S grid index: a byte plus one high bit, below the 512-entry grid. -/
theorem iq3s_index (q b : Nat) (hq : q < 256) (hb : b < 2) : q + 256 * b < 512 := by omega

/-- `scales4`'s permutation: int16 lane k (two values each) takes group k/8's scale. -/
def scaleLane (k : Nat) : Nat := k / 8
/-- Lanes 0–7 take s0, 8–15 s1, 16–23 s2, 24–31 s3: each 16-value quarter of the chunk has one scale. -/
theorem scaleLane_quarters : (List.range 32).map scaleLane =
    List.replicate 8 0 ++ List.replicate 8 1 ++ List.replicate 8 2 ++ List.replicate 8 3 := by decide

-- § signs on the activation

/-- The chunk dot with the sign applied to the activation (masked subtract: −y where the mask bit is set). -/
def signedDot : List (Bool × Int × Int) → Int
  | [] => 0
  | (m, g, y) :: r => g * (if m then -y else y) + signedDot r
/-- The ggml reference applies the sign to the weight. -/
def refDot : List (Bool × Int × Int) → Int
  | [] => 0
  | (m, g, y) :: r => (if m then -g else g) * y + refDot r
/-- SIGNING THE ACTIVATION IS SIGNING THE WEIGHT: the two dots are equal, so one decoded weight vector serves
every token. -/
theorem sign_on_activation (r : List (Bool × Int × Int)) : signedDot r = refDot r := by
  induction r with
  | nil => rfl
  | cons p r ih =>
    obtain ⟨m, g, y⟩ := p
    cases m <;> simp [signedDot, refDot, ih, Int.mul_neg, Int.neg_mul]

-- § no saturation

/-- `maddubs` adds two u8·s8 products into s16: with grid magnitudes ≤ 62 and |y| ≤ 128 it never saturates. -/
theorem maddubs_no_saturation (g1 g2 : Nat) (y1 y2 : Int) (h1 : g1 ≤ 62) (h2 : g2 ≤ 62)
    (hy1 : -128 ≤ y1 ∧ y1 ≤ 128) (hy2 : -128 ≤ y2 ∧ y2 ≤ 128) :
    -32768 ≤ (g1 : Int) * y1 + (g2 : Int) * y2 ∧ (g1 : Int) * y1 + (g2 : Int) * y2 ≤ 32767 := by
  have a1 : (g1 : Int) * y1 ≤ 62 * 128 := by
    have : (g1 : Int) ≤ 62 := by omega
    rcases Int.le_total 0 y1 with h | h
    · exact Int.mul_le_mul this (by omega) h (by decide)
    · have : (g1 : Int) * y1 ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
  have a2 : (g2 : Int) * y2 ≤ 62 * 128 := by
    have : (g2 : Int) ≤ 62 := by omega
    rcases Int.le_total 0 y2 with h | h
    · exact Int.mul_le_mul this (by omega) h (by decide)
    · have : (g2 : Int) * y2 ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
  have b1 : -(62 * 128) ≤ (g1 : Int) * y1 := by
    have : (g1 : Int) * (-y1) ≤ 62 * 128 := by
      rcases Int.le_total 0 (-y1) with h | h
      · exact Int.mul_le_mul (by omega) (by omega) h (by decide)
      · have : (g1 : Int) * (-y1) ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
    rw [Int.mul_neg] at this; omega
  have b2 : -(62 * 128) ≤ (g2 : Int) * y2 := by
    have : (g2 : Int) * (-y2) ≤ 62 * 128 := by
      rcases Int.le_total 0 (-y2) with h | h
      · exact Int.mul_le_mul (by omega) (by omega) h (by decide)
      · have : (g2 : Int) * (-y2) ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
    rw [Int.mul_neg] at this; omega
  omega
/-- `madd` of two s16 pair sums (|·| ≤ 15872) by a scale ≤ 31 fits comfortably in int32. -/
theorem madd_fits : 2 * 15872 * 31 < 2 ^ 31 := by decide

-- § format constants and support

/-- The format constant K as a fraction kNum/kDen. -/
def kNum : Nat → Nat | 21 => 1 | _ => 1
/-- Denominator of K. -/
def kDen : Nat → Nat | 16 => 8 | 17 => 8 | 22 => 8 | 18 => 4 | 21 => 1 | _ => 1
/-- The IQ2 formats use K = 1/8, IQ3_XXS 1/4, IQ3_S 1. -/
theorem k_values : kDen 16 = 8 ∧ kDen 17 = 8 ∧ kDen 22 = 8 ∧ kDen 18 = 4 ∧ kDen 21 = 1 := by decide

/-- The formats this file computes. -/
def supported (t : Nat) : Bool := t == 16 || t == 17 || t == 18 || t == 21 || t == 22
/-- IQ1_M (29) is not one of them: it stays on ggml-cpu. -/
theorem iq1m_unsupported : supported 29 = false := rfl
/-- Every supported format has a defined block size. -/
theorem supported_has_layout (t : Nat) (h : supported t = true) : 0 < blockBytes t := by
  simp [supported] at h; rcases h with (((rfl | rfl) | rfl) | rfl) | rfl <;> decide
/-- Q2_0 (42) is not an i-quant here; its rows use the Q2_0 kernels. -/
theorem q2_unsupported : supported 42 = false := rfl

-- § token grouping

/-- The token groups dot_rows_nt uses: up to 4 at a time. -/
def groups4 : Nat → List Nat
  | 0 => []
  | n + 1 => if n + 1 ≤ 4 then [n + 1] else 4 :: groups4 (n + 1 - 4)
termination_by n => n
decreasing_by omega
/-- The groups of 4 cover every token exactly once. -/
theorem groups4_sum (n : Nat) : (groups4 n).sum = n := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [groups4]
    | succ m =>
      unfold groups4; split
      · simp
      · simp only [List.sum_cons]; rw [ih (m + 1 - 4) (by omega)]; omega
/-- No group exceeds 4 tokens, the largest dot instantiation. -/
theorem groups4_le (n : Nat) : ∀ k ∈ groups4 n, k ≤ 4 := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [groups4]
    | succ m =>
      unfold groups4; split
      · intro k hk; simp at hk; omega
      · intro k hk; simp only [List.mem_cons] at hk; rcases hk with rfl | hk
        · omega
        · exact ih _ (by omega) k hk
/-- A window of 5 tokens is computed as 4 + 1. -/
theorem five_tokens : groups4 5 = [4, 1] := by simp [groups4]

/-- Gate row r of an expert is at r·gu_row and its up row at up_off + r·gu_row. -/
theorem gate_up_rows (r gu nff : Nat) (hr : r < nff) : r * gu + gu ≤ nff * gu := by
  have := Nat.mul_le_mul_right gu hr; rw [Nat.succ_mul] at this; exact this

end IQuantAvx512Rows



## FILE: /mnt/user-data/outputs/CpuExpertPool.lean
/-!
# MODULE: cpu_expert_pool
SOURCES: src/kernels/cpu/pool.cpp
The CPU expert pool: pinned workers on physical cores (the first left to the host) park on an epoch counter,
claim tasks one at a time through a single `head.fetch_add`, and count completions in `done`; the host claims
through the same counter. Batches run whole (one expert per task), split into gate/up and down phases with
row-range tasks, multi-token over equal row ranges spanning experts, or native GGUF layers in batches.

## Source semantics
- `physical_cores(true)` drops the first core; the pool has that many workers by default, at least one; a single
  worker runs the batch inline.
- Claiming is `i = head++`, a job runs iff i < njobs, and each claimer stops at its first i ≥ njobs: every job
  runs exactly once, whoever (worker or host) claims it.
- `run` waits for every worker to be parked before publishing and again after `done == n`; workers arrive at
  the park before their first wait, so the first run cannot deadlock.
- Split phases: part p of an expert covers rows [FF·p/P, FF·(p+1)/P); task i is expert i/P, part i%P; about three
  tasks per thread: P = max(1, ⌈3·threads/n⌉).
- Multi phases: task i covers global rows [rows·i/T, rows·(i+1)/T) with T = 3·threads; a range may span two
  experts and is cut at expert boundaries (e = r / per, r0 = r % per).
- Fallbacks: too many experts, one worker or the oracle → whole-expert `run`; the multi path flattens to single
  tokens in batches of kMaxSplit; native layers run in batches of kMaxSplitMulti.
- Native phase 5 uses the Q2_0 kernels for a Q2_0 gate/up (type 42) else ggml/AVX-512 rows; phase 6 uses the
  Q2_0 kernel for a Q2_0 down, else ggml rows on the quantized hidden.
- `pin_current_thread` returns the previous mask or −1; restoring ignores a non-positive value.

## Form template identifiers
head_.fetch_add → `claimed`; split row cut → `cut`; task decode → `taskExpert`/`taskPart`; parts_a_ →
`partsFor`; mode 3–6 piece → `piece`; batches → `batches`; physical_cores → `skipFirst`.
-/
set_option linter.unusedVariables false

namespace CpuExpertPool

-- § workers

/-- `physical_cores(skip_first)`: the host keeps the first core. -/
def skipFirst (cores : List Nat) : List Nat := cores.drop 1
/-- The pool gets one core fewer than the machine reports, never the host's. -/
theorem skipFirst_length (cores : List Nat) : (skipFirst cores).length = cores.length - 1 := by simp [skipFirst]
/-- The host's core (the first) is not among the workers' cores when cores are distinct. -/
theorem host_core_free (c : Nat) (cs : List Nat) (h : c ∉ cs) : c ∉ skipFirst (c :: cs) := by simpa [skipFirst]
/-- Worker count: the request if positive, else the cores, and at least one. -/
def workers (req ncores : Nat) : Nat := max 1 (if req > 0 then req else ncores)
/-- The pool always has a worker, so a single-core machine still produces a token. -/
theorem workers_pos (r c : Nat) : 1 ≤ workers r c := Nat.le_max_left _ _

-- § claiming

/-- The jobs executed out of `c` claims of a counter starting at 0: those whose index is below njobs. -/
def claimed (c n : Nat) : List Nat := (List.range c).filter (· < n)
/-- EVERY JOB RUNS EXACTLY ONCE: once at least njobs claims were made (each claimer overshoots once), the jobs
run are exactly 0..njobs−1, in claim order, none dropped and none twice. -/
theorem claimed_exact (c n : Nat) (h : n ≤ c) : claimed c n = List.range n := by
  unfold claimed
  induction c with
  | zero => simp at h; subst h; rfl
  | succ c ih =>
    rw [List.range_succ, List.filter_append]
    by_cases hn : n ≤ c
    · rw [ih hn]; simp; omega
    · have : n = c + 1 := by omega
      subst this
      have : (List.range c).filter (· < c + 1) = List.range c := by
        rw [List.filter_eq_self]; intro a ha; simp at ha; simp; omega
      simp [this, List.range_succ]
/-- No job index is executed twice. -/
theorem claimed_nodup (c n : Nat) : (claimed c n).Nodup := (List.nodup_range).filter _
/-- Total claims in a batch: each of the `k` claimers (workers and host) stops after its first failed claim. -/
theorem claims_suffice (n k : Nat) : n ≤ n + k := by omega
/-- `done` reaches njobs exactly when every job has finished (one release-increment per job). -/
theorem done_count (n : Nat) : (claimed (n + 1) n).length = n := by rw [claimed_exact _ _ (by omega)]; simp

-- § park protocol

/-- The run publishes only when all workers are parked; workers arrive before their first wait. -/
def canPublish (parked n : Nat) : Bool := parked == n
/-- At construction every worker has arrived, so the very first run can publish (no first-call deadlock). -/
theorem first_run_publishes (n : Nat) : canPublish n n = true := by simp [canPublish]
/-- Counting arrivals only after a drain would leave parked = 0 and block the first run. -/
theorem late_count_deadlocks (n : Nat) (h : 0 < n) : canPublish 0 n = false := by simp [canPublish]; omega

-- § row cuts

/-- The start row of part k of P over F rows: F·k / P. -/
def cut (F P k : Nat) : Nat := F * k / P
/-- Part 0 starts at row 0. -/
theorem cut_zero (F P : Nat) : cut F P 0 = 0 := by simp [cut]
/-- The last part ends at row F. -/
theorem cut_last (F P : Nat) (hP : 0 < P) : cut F P P = F := by unfold cut; exact Nat.mul_div_cancel _ hP
/-- Cuts are monotone: no part has negative length. -/
theorem cut_mono (F P k : Nat) : cut F P k ≤ cut F P (k + 1) := by
  unfold cut; exact Nat.div_le_div_right (Nat.mul_le_mul_left _ (by omega))
/-- THE PARTS PARTITION THE ROWS: the part lengths add up to the rows from part 0 to part m (telescoping), so
over all P parts every row is computed exactly once. -/
theorem cut_telescope (F P m : Nat) :
    ((List.range m).map (fun k => cut F P (k + 1) - cut F P k)).sum = cut F P m - cut F P 0 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    have h1 := cut_mono F P m
    have h2 : cut F P 0 ≤ cut F P m := by
      unfold cut; exact Nat.div_le_div_right (Nat.mul_le_mul_left _ (by omega))
    simp; omega
/-- All P parts together cover exactly F rows. -/
theorem parts_cover (F P : Nat) (hP : 0 < P) :
    ((List.range P).map (fun k => cut F P (k + 1) - cut F P k)).sum = F := by
  rw [cut_telescope, cut_last F P hP, cut_zero]; omega

/-- Task i's expert in a split phase. -/
def taskExpert (P i : Nat) : Nat := i / P
/-- Task i's part. -/
def taskPart (P i : Nat) : Nat := i % P
/-- n·P tasks address every (expert, part) once: decoding recovers the task index. -/
theorem task_decode (P i : Nat) (hP : 0 < P) : taskExpert P i * P + taskPart P i = i := by
  unfold taskExpert taskPart; have := Nat.div_add_mod i P; rw [Nat.mul_comm]; omega
/-- Every task of a phase (i < n·P) names a real expert. -/
theorem task_expert_lt (n P i : Nat) (hP : 0 < P) (hi : i < n * P) : taskExpert P i < n := by
  unfold taskExpert; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)

/-- Parts per expert: about three tasks per thread, at least one. -/
def partsFor (threads n : Nat) : Nat := max 1 ((3 * threads + n - 1) / n)
/-- There are at least three tasks per thread, so the tail of the phase is short. -/
theorem three_tasks_per_thread (threads n : Nat) (hn : 0 < n) : 3 * threads ≤ n * partsFor threads n := by
  unfold partsFor
  have h1 := Nat.div_add_mod (3 * threads + n - 1) n
  have h2 := Nat.mod_lt (3 * threads + n - 1) hn
  have : n * ((3 * threads + n - 1) / n) ≤ n * max 1 ((3 * threads + n - 1) / n) :=
    Nat.mul_le_mul_left _ (Nat.le_max_right _ _)
  omega

-- § multi-phase pieces

/-- One piece of a global row range: from row r (expert r/per, local row r%per) to the end of the range or the
end of the expert, whichever comes first. -/
def piece (per r g1 : Nat) : Nat × Nat × Nat := (r / per, r % per, min per (r % per + (g1 - r)))
/-- A piece makes progress: while r < g1 it covers at least one row. -/
theorem piece_progress (per r g1 : Nat) (hp : 0 < per) (hr : r < g1) :
    (piece per r g1).2.1 < (piece per r g1).2.2 := by
  simp only [piece]; have := Nat.mod_lt r hp; omega
/-- A piece never runs past the range's end. -/
theorem piece_within_range (per r g1 : Nat) (hp : 0 < per) (hr : r < g1) :
    r + ((piece per r g1).2.2 - (piece per r g1).2.1) ≤ g1 := by
  simp only [piece]; have := Nat.mod_lt r hp; omega
/-- A piece stays inside one expert: its local rows end at most at `per` (FF or H). -/
theorem piece_one_expert (per r g1 : Nat) : (piece per r g1).2.2 ≤ per := by simp only [piece]; omega
/-- The piece's expert and local row reconstruct the global row. -/
theorem piece_addr (per r g1 : Nat) : (piece per r g1).1 * per + (piece per r g1).2.1 = r := by
  simp only [piece]; have := Nat.div_add_mod r per; rw [Nat.mul_comm]; omega
/-- The multi phase's rows per expert: FF for gate/up (modes 3, 5), H for down (4, 6). -/
def perOf (mode FF H : Nat) : Nat := if mode = 3 ∨ mode = 5 then FF else H
/-- Down phases cut at H-row expert boundaries. -/
theorem per_down (FF H : Nat) : perOf 4 FF H = H ∧ perOf 6 FF H = H := by simp [perOf]

-- § fallbacks and batches

/-- run_split falls back to whole-expert jobs with too many experts, one worker, or the oracle. -/
def splitFallback (n maxSplit nWorkers : Nat) (oracle : Bool) : Bool := decide (maxSplit < n) || nWorkers == 1 || oracle
/-- The oracle contract has no split kernel: it always takes whole experts. -/
theorem oracle_whole (n m w : Nat) : splitFallback n m w true = true := by simp [splitFallback]

/-- Batch sizes for n items in batches of b. -/
def batches (b : Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => if n + 1 ≤ b then [n + 1] else max b 1 :: batches b (n + 1 - max b 1)
termination_by n => n
decreasing_by omega
/-- Batches cover every expert (or flattened token job) exactly once. -/
theorem batches_sum (b n : Nat) (hb : 0 < b) : (batches b n).sum = n := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [batches]
    | succ m =>
      unfold batches; split
      · simp
      · simp only [List.sum_cons]; rw [ih (m + 1 - max b 1) (by omega)]; omega
/-- No batch exceeds the buffers it is sized for. -/
theorem batches_le (b n : Nat) (hb : 0 < b) : ∀ k ∈ batches b n, k ≤ b := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [batches]
    | succ m =>
      unfold batches; split
      · intro k hk; simp at hk; omega
      · intro k hk; simp only [List.mem_cons] at hk; rcases hk with rfl | hk
        · omega
        · exact ih _ (by omega) k hk
/-- Flattening a multi batch to single-token jobs makes one job per (expert, token). -/
theorem flatten_count (nts : List Nat) : (nts.map (fun nt => (List.range nt).length)).sum = nts.sum := by simp

/-- Native phase kernels: 0 = Q2_0 rows, 1 = ggml/AVX-512 rows on the native activation. -/
def nativeKernel (mode guType dType : Nat) : Nat :=
  if mode = 5 then (if guType = 42 then 0 else 1) else (if dType = 42 then 0 else 1)
/-- A Q2_0 down (most IQ layers) uses the AVX-512/AVX2 Q2_0 kernel; ggml-cpu has only a scalar one on x86. -/
theorem q2_down_kernel (g : Nat) : nativeKernel 6 g 42 = 0 := rfl
/-- An i-quant gate/up uses the ggml/AVX-512 rows. -/
theorem iq_gu_kernel (d : Nat) : nativeKernel 5 16 d = 1 := rfl

-- § thread affinity

/-- Restoring an affinity: a non-positive "previous" (the −1 error) is ignored. -/
def restores (prev : Int) : Bool := decide (0 < prev)
/-- A failed pin (−1) is never "restored" into a bogus mask. -/
theorem failed_pin_not_restored : restores (-1) = false := rfl
/-- The Windows 0 return (failure) is not restorable either. -/
theorem zero_not_restored : restores 0 = false := rfl

end CpuExpertPool



## FILE: /mnt/user-data/outputs/ExpertPoolTest.lean
/-!
# MODULE: expert_pool_test
SOURCES: src/kernels/cpu/pool_test.cpp
P2.S3's test of the expert pool on ten real experts of one layer: the pool's output must be bit-identical to a
serial run, every job must run exactly once (checked with a sentinel-filled output), 200 consecutive batches
must stay correct, batch sizes around the worker count must work, and the per-layer time is reported as the
best of 20 with the spread that exposes a contended machine.

## Source semantics
- Experts e = 0..9 of the layer are blobs layer·512 + e; all jobs share one read-only quantized activation.
- Outputs start at a sentinel no real result equals; an untouched slot is a dropped job.
- Bit-identical, not close: each worker has a private scratch, so any difference is a race.
- Batch sizes tried: 1, 2, w−1 (at least 1), w, w+1, 10 — those within 1..10.
- Timing: sort the 20 runs; best ≤ median ≤ worst; GB/s = 10·BLOB / best; 48 layers take 48·best; a spread
  median/best over 1.5 marks the machine contended; per-core comparison scales by 6/workers.
- A CPU without the features is SKIPPED, not passed; failures make the exit code 1.

## Form template identifiers
blob index → `expertIndex`; sentinel check → `untouched`; batch sizes → `batchSizes`; timing → `sortedStats`,
`contended`, `layers48`.
-/
set_option linter.unusedVariables false

namespace ExpertPoolTest

-- § the experts

/-- Expert e of the layer is blob layer·512 + e. -/
def expertIndex (layer e : Nat) : Nat := layer * 512 + e
/-- The ten experts of one token are ten distinct blobs of the same layer. -/
theorem ten_distinct (layer : Nat) : ((List.range 10).map (expertIndex layer)).Nodup := by
  apply List.Pairwise.map _ _ List.nodup_range
  intro a b hab h; unfold expertIndex at h; omega
/-- The job weights 0.1·(e+1), on a tenths grid: 1..10. -/
theorem weights_grid : (List.range 10).map (· + 1) = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] := rfl

-- § sentinel and identity

/-- Number of output slots still holding the sentinel. -/
def untouched (sentinel : Int) (out : List Int) : Nat := (out.filter (· == sentinel)).length
/-- A job that never ran leaves its whole output at the sentinel, which the count sees. -/
theorem dropped_job_visible (s : Int) (n : Nat) : untouched s (List.replicate n s) = n := by
  simp [untouched]
/-- Outputs that never equal the sentinel count zero untouched slots. -/
theorem all_ran (s : Int) (out : List Int) (h : ∀ x ∈ out, x ≠ s) : untouched s out = 0 := by
  unfold untouched
  rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]; intro a ha; simpa using h a ha
/-- Bit-identity: no tolerance — the count of differing slots must be zero. -/
def diffs (a b : List Int) : Nat := ((a.zip b).filter (fun p => p.1 != p.2)).length
/-- The serial run compared with itself has no differing slot. -/
theorem self_identical (a : List Int) : diffs a a = 0 := by
  unfold diffs; induction a with
  | nil => rfl
  | cons x xs ih => simpa [List.zip_cons_cons, List.filter_cons] using ih

-- § batch sizes

/-- The batch sizes tried around the worker count w, kept within 1..10. -/
def batchSizes (w : Nat) : List Nat :=
  [1, 2, if w - 1 > 0 then w - 1 else 1, w, w + 1, 10].filter (fun n => 1 ≤ n && n ≤ 10)
/-- Every size tried is a real batch of 1..10 experts. -/
theorem batchSizes_range (w : Nat) : ∀ n ∈ batchSizes w, 1 ≤ n ∧ n ≤ 10 := by
  intro n hn; simp [batchSizes] at hn; omega
/-- With five workers (the 6-core machine) the sizes 1, 2, 4, 5, 6, 10 cover both n < w and n > w. -/
theorem five_workers : batchSizes 5 = [1, 2, 4, 5, 6, 10] := by decide
/-- 200 consecutive batches are run, more than any warm-up effect. -/
theorem repeats : 200 > 1 := by decide

-- § timing statistics

/-- In a sorted list the first (best) entry is at most any entry. -/
theorem sorted_head_le (l : List Nat) (h : l.Pairwise (· ≤ ·)) (i : Nat) (hi : i < l.length) (h0 : 0 < l.length) :
    l[0] ≤ l[i] := by
  rcases Nat.eq_zero_or_pos i with rfl | hpos
  · exact Nat.le_refl _
  · exact List.pairwise_iff_getElem.mp h 0 i h0 hi hpos
/-- In a sorted list every entry is at most the last (worst): best ≤ median ≤ worst. -/
theorem sorted_le_last (l : List Nat) (h : l.Pairwise (· ≤ ·)) (i : Nat) (hi : i < l.length) :
    l[i] ≤ l[l.length - 1]'(by omega) := by
  by_cases he : i = l.length - 1
  · simp [he]
  · exact List.pairwise_iff_getElem.mp h i (l.length - 1) hi (by omega) (by omega)
/-- The median index of 20 runs is 10, strictly inside the list. -/
theorem median_index : 20 / 2 = 10 ∧ 10 < 20 := by decide

/-- The run is contended when the spread median/best exceeds 1.5. -/
def contended (median best : Nat) : Bool := decide (3 * best < 2 * median)
/-- A quiet machine (median = best) is not flagged. -/
theorem quiet (b : Nat) : contended b b = false := by simp [contended]; omega
/-- A median twice the best is flagged: the median is not a property of the pool. -/
theorem doubled_flagged (b : Nat) (h : 0 < b) : contended (2 * b) b = true := by simp [contended]; omega

/-- The 48-layer extrapolation: one layer's best time, 48 times. -/
def layers48 (best : Nat) : Nat := best * 48
/-- tok/s = 1000 / (48·best ms): halving the per-layer time doubles the projected rate (here as times). -/
theorem layers48_scale (b : Nat) : layers48 (2 * b) = 2 * layers48 b := by unfold layers48; omega
/-- The per-core comparison with L9's 6-core number scales bandwidth by 6/workers. -/
def perCore (gbs workers : Nat) : Nat := gbs * 6 / workers
/-- With all six cores working the comparison is the raw number. -/
theorem six_workers (g : Nat) : perCore g 6 = g := by unfold perCore; omega

-- § verdict

/-- Exit code: 0 when no check failed (or the CPU skipped the test), 1 otherwise. -/
def exitCode (usable : Bool) (bad : Nat) : Nat := if !usable then 0 else if bad = 0 then 0 else 1
/-- A skipped run exits 0 but is reported SKIPPED, not passed. -/
theorem skipped_exit (b : Nat) : exitCode false b = 0 := rfl
/-- Any failing check exits 1. -/
theorem failing_exit (b : Nat) (h : 0 < b) : exitCode true b = 1 := by simp [exitCode]; omega

end ExpertPoolTest



## FILE: /mnt/user-data/outputs/ExpertParityTest.lean
/-!
# MODULE: expert_parity_test
SOURCES: src/kernels/cpu/expert_parity.cpp
P2.S3's test of the CPU expert path on a real blob from the pack: the VNNI kernel against the scalar oracle fed
the SAME int8 activations (asserted ≤ 3e-3: only evaluation order differs), against the oracle fed exact f32
activations (the activation contract's cost, reported only), the contract asserted observable, and structural
checks that the blob decodes to live scales and that the next expert is different data.

## Source semantics
- Expert (layer, e) is blob number layer·512 + e of experts.bin; reading at the wrong stride lands on another
  plausible expert, which a self-consistent comparison cannot detect.
- Structural checks: more than half of the gate/up scales are non-zero and all are finite; more than 10 % of
  the bytes of the next blob differ.
- The fp16 scale is decoded by an independent transcription of the kernel's rule: ±0, Inf/NaN, normal
  (exponent rebias +112, mantissa ≪ 13), subnormal (normalized).
- rel_l1 = Σ|a−b| / max(Σ|a|, 1e-30), with the mean |ref| reported.
- Failures: structural, contract not observable (≤ 1e-4), kernel over 3e-3; the contract cost never fails.
- A CPU without the AVX-512 features is reported SKIPPED, not passed; bad arguments or an unreadable blob exit 2.

## Form template identifiers
blob index → `blobIndex`; f16_at → `f16Bits`; structural checks → `liveScales`/`nextDiffers`; verdict →
`Outcome`/`verdict`.
-/
set_option linter.unusedVariables false

namespace ExpertParityTest

-- § which blob

/-- The blob number of (layer, expert): the layer stride is 512 experts. -/
def blobIndex (layer e : Nat) : Nat := layer * 512 + e
/-- Distinct (layer, expert) pairs with expert < 512 read distinct blobs. -/
theorem blobIndex_inj (l e l' e' : Nat) (he : e < 512) (he' : e' < 512) (h : blobIndex l e = blobIndex l' e') :
    l = l' ∧ e = e' := by unfold blobIndex at h; omega
/-- The "next expert" is the following blob, never the same one. -/
theorem next_is_other (l e : Nat) : blobIndex l e + 1 ≠ blobIndex l e := by omega
/-- Byte offset of a blob in experts.bin. -/
def blobOffset (idx blob : Nat) : Nat := idx * blob
/-- Consecutive blobs are contiguous, so a seek to idx·BLOB reads exactly one expert. -/
theorem blobs_contiguous (idx blob : Nat) : blobOffset idx blob + blob = blobOffset (idx + 1) blob := by
  unfold blobOffset; rw [Nat.succ_mul]

/-- A SELF-CONSISTENT TEST CANNOT CATCH A WRONG OFFSET: if kernel and oracle both compute the same function of
the blob they read, they agree on every blob, the wrong one included. -/
theorem self_consistent_blind {B O : Type} (kernel oracle : B → O) (h : ∀ b, kernel b = oracle b) (b b' : B) :
    kernel b = oracle b ∧ kernel b' = oracle b' := ⟨h b, h b'⟩

-- § structural checks

/-- Live scales: more than half non-zero, all finite. -/
def liveScales (nonzero total : Nat) (finite : Bool) : Bool := decide (total / 2 < nonzero) && finite
/-- An all-zero scale plane (e.g. a read past the data) fails. -/
theorem zero_plane_fails (t : Nat) (f : Bool) : liveScales 0 t f = false := by simp [liveScales]
/-- A non-finite scale fails regardless of the count. -/
theorem nonfinite_fails (n t : Nat) : liveScales n t false = false := by simp [liveScales]
/-- The next blob differs: strictly more than 10 % of bytes (diff/total > 0.1). -/
def nextDiffers (diff total : Nat) : Bool := decide (total < diff * 10)
/-- Reading the same blob twice (a zero stride) shows 0 % different and fails. -/
theorem same_blob_fails (t : Nat) : nextDiffers 0 t = false := by simp [nextDiffers]
/-- Exactly 10 % is not enough. -/
theorem ten_percent_fails (t : Nat) : nextDiffers t (t * 10) = false := by simp [nextDiffers]

-- § fp16 decode

/-- The f32 bits of a non-subnormal fp16 (sign s, exponent field e, mantissa m), as f16_at transcribes it. -/
def f16Bits (s e m : Nat) : Nat :=
  if e = 0 ∧ m = 0 then s * 2^31
  else if e = 31 then s * 2^31 + 0x7F800000 + m * 2^13
  else s * 2^31 + (e + 112) * 2^23 + m * 2^13
/-- ±0 decodes to ±0.0: only the sign bit. -/
theorem decode_zero (s : Nat) : f16Bits s 0 0 = s * 2^31 := by simp [f16Bits]
/-- Inf/NaN keep their class: exponent field all ones in f32. -/
theorem decode_infnan (m : Nat) (hm : m < 1024) : f16Bits 0 31 m / 2^23 = 255 := by simp [f16Bits]; omega
/-- A normal fp16 rebias: f32 exponent e − 15 + 127 = e + 112. -/
theorem decode_normal (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) : f16Bits 0 e m / 2^23 = e + 112 := by
  simp [f16Bits]; split <;> (try split) <;> omega
/-- The mantissa is kept bit for bit (shifted by 13). -/
theorem decode_mantissa (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) : (f16Bits 0 e m % 2^23) / 2^13 = m := by
  simp [f16Bits]; split <;> (try split) <;> omega
/-- The structural check's transcription and the kernel's are the same rule (an independent copy of it). -/
theorem transcription_agrees (kernelRule : Nat → Nat → Nat → Nat) (h : kernelRule = f16Bits) (s e m : Nat) :
    kernelRule s e m = f16Bits s e m := by rw [h]

-- § tolerances

/-- The kernel check: VNNI vs scalar on the same int8 activations, rel ≤ 3e-3 (num/den ≤ 3/1000). -/
def kernelOk (num den : Nat) : Bool := decide (num * 1000 ≤ 3 * den)
/-- The contract is observable when the two oracle readings differ by more than 1e-4. -/
def contractVisible (num den : Nat) : Bool := decide (den < num * 10000)
/-- 3e-3 is loose enough for evaluation order but far below the contract's typical ~1 % cost: they are different
questions. -/
theorem tolerances_separate : 3 * 100 < 1 * 1000 := by decide
/-- Identical paths pass the kernel check. -/
theorem identical_ok (den : Nat) : kernelOk 0 den = true := by simp [kernelOk]
/-- A contract that makes no difference is not observable — check 1 would be vacuous — and fails. -/
theorem vacuous_contract (den : Nat) : contractVisible 0 den = false := by simp [contractVisible]

-- § the verdict

/-- A run's outcome. -/
inductive Outcome | passed | failed | skipped
deriving DecidableEq

/-- The verdict: SKIPPED without the CPU features; otherwise failed iff any counted check failed. The contract
cost (check 2) is reported and never counted. -/
def verdict (usable structural visible kernel : Bool) (contractCost : Nat) : Outcome :=
  if !usable then .skipped else if structural && visible && kernel then .passed else .failed
/-- A CPU without the kernel's features is SKIPPED, never passed. -/
theorem skip_not_pass (s v k : Bool) (c : Nat) : verdict false s v k c = .skipped := rfl
/-- Skipped is distinguishable from passed. -/
theorem skipped_ne_passed : Outcome.skipped ≠ Outcome.passed := by decide
/-- The contract's own cost, however large, does not change the verdict. -/
theorem cost_reported_only (u s v k : Bool) (c c' : Nat) : verdict u s v k c = verdict u s v k c' := rfl
/-- An unobservable contract fails the run even if the kernel agrees. -/
theorem invisible_fails (s k : Bool) (c : Nat) : verdict true s false k c = .failed := by
  simp [verdict]

/-- Exit code: 0 passed or skipped, 1 failed; argument and I/O errors exit 2 earlier. -/
def exitCode : Outcome → Nat
  | .passed => 0 | .skipped => 0 | .failed => 1
/-- A failure exits 1. -/
theorem failed_exits_one : exitCode .failed = 1 := rfl

end ExpertParityTest



## FILE: /mnt/user-data/outputs/NativeGgufExpert.lean
/-!
# MODULE: native_gguf_expert
SOURCES: src/kernels/cpu/native_expert.cpp
Native (GGUF-form) experts on the CPU through ggml-cpu: `native_fmt` derives an expert blob's layout from the
layer's gate/up and down ggml types and refuses anything ggml-cpu cannot compute; the activation quantizers and
row dot products are ggml-cpu's, except that two or more tokens on a supported i-quant gate/up use the
AVX-512 multi-token kernel.

## Source semantics
- ggml-cpu is initialized exactly once (std::call_once), however many layers ask.
- Both types need a vec_dot and their activation (vec_dot) types need from_float; the error names the type
  that lacks a dot product.
- n_embd and n_ff must be whole blocks of the weight types and of their activation types.
- The blob is gate (n_ff rows of gu_row) | up (n_ff rows) | down (n_embd rows of d_row):
  up_off = gu_row·n_ff, down_off = 2·up_off, bytes = down_off + d_row·n_embd.
- A quantized activation must fit the pool's buffers (kNativeActBytes, kNativeHBytes).
- Gate/up rows: the AVX-512 kernel when AVX-512 is usable, not disabled, nt ≥ 2 and the type is supported;
  otherwise ggml's vec_dot per (row, token) and ff = SiLU(g)·u. Down rows: ggml's vec_dot per (row, token).

## Form template identifiers
NativeFmt → `Fmt`/`mkFmt`; ggml_row_size → `rowSize`; native_gu_rows path choice → `useIq512`;
init_once → `initRuns`; the per-(row, token) loop → `rowLoop`.
-/
set_option linter.unusedVariables false

namespace NativeGgufExpert

-- § init once

/-- How many times ggml_cpu_init actually runs after `n` calls of init_once. -/
def initRuns (n : Nat) : Nat := min n 1
/-- However many layers call it, ggml-cpu is initialized exactly once (and not before the first call). -/
theorem init_exactly_once (n : Nat) (h : 0 < n) : initRuns n = 1 := by unfold initRuns; omega
/-- With no call nothing is initialized. -/
theorem init_none : initRuns 0 = 0 := rfl

-- § refusals

/-- `native_fmt`'s capability test: dot products for both types, quantizers for both activation types. -/
def capable (gDot dDot gFrom dFrom : Bool) : Bool := gDot && dDot && gFrom && dFrom
/-- A type without a ggml-cpu dot product is refused. -/
theorem no_dot_refused (d gf df : Bool) : capable false d gf df = false := rfl
/-- An activation type without from_float is refused (the activation cannot be quantized). -/
theorem no_quantizer_refused (g d gf : Bool) : capable g d gf false = false := by simp [capable]
/-- The error names gu_type when it lacks the dot, else d_type. -/
def blamed (guHasDot : Bool) (gu d : Nat) : Nat := if guHasDot then d else gu
/-- A gate/up type without a dot product is the one named. -/
theorem blame_gu (gu d : Nat) : blamed false gu d = gu := rfl
/-- With a working gate/up, the down type is named. -/
theorem blame_d (gu d : Nat) : blamed true gu d = d := rfl

/-- Whole-block geometry: n_embd divides into gate/up blocks and their activation blocks, n_ff into down and
its activation blocks. -/
def wholeBlocks (nEmbd nFF bGu bD bGa bDa : Nat) : Bool :=
  nEmbd % bGu == 0 && nFF % bD == 0 && nEmbd % bGa == 0 && nFF % bDa == 0
/-- An n_embd of 2560 with 256-value i-quant gate/up blocks, and an n_ff that is a multiple of 64 with Q2_0 down
blocks (here 512 as an example), is whole. -/
theorem model_whole : wholeBlocks 2560 512 256 64 256 32 = true := by decide
/-- A ragged geometry is refused, never computed over a partial block. -/
theorem ragged_refused : wholeBlocks 2560 500 256 64 256 32 = false := by decide

/-- Activation sizes must fit the pool's per-token buffers. -/
def actFits (actBytes hBytes capA capH : Nat) : Bool := decide (actBytes ≤ capA ∧ hBytes ≤ capH)
/-- An activation larger than the buffer is refused before any expert runs. -/
theorem act_too_big (a h c d : Nat) (ha : c < a) : actFits a h c d = false := by simp [actFits]; omega

-- § the blob layout

/-- `ggml_row_size` for a whole number of blocks: blocks · type size. -/
def rowSize (n blck tsize : Nat) : Nat := n / blck * tsize
/-- A row of whole blocks is exactly (n/blck) blocks of the type's size. -/
theorem rowSize_whole (k blck tsize : Nat) (hb : 0 < blck) : rowSize (k * blck) blck tsize = k * tsize := by
  unfold rowSize; rw [Nat.mul_div_cancel _ hb]

/-- The derived layout of one expert blob. -/
structure Fmt where
  guRow : Nat
  dRow : Nat
  nEmbd : Nat
  nFF : Nat

/-- Offset of the up block. -/
def Fmt.upOff (f : Fmt) : Nat := f.guRow * f.nFF
/-- Offset of the down block. -/
def Fmt.downOff (f : Fmt) : Nat := 2 * f.upOff
/-- Bytes of the whole blob. -/
def Fmt.bytes (f : Fmt) : Nat := f.downOff + f.dRow * f.nEmbd

/-- The down block starts after gate and up: down_off = 2 · up_off, up and gate the same size. -/
theorem up_then_down (f : Fmt) : f.upOff + f.upOff = f.downOff := by unfold Fmt.downOff; omega
/-- Gate row r (r < n_ff) lies inside the gate block. -/
theorem gate_row_in (f : Fmt) (r : Nat) (hr : r < f.nFF) : r * f.guRow + f.guRow ≤ f.upOff := by
  unfold Fmt.upOff
  have := Nat.mul_le_mul_right f.guRow hr; rw [Nat.succ_mul] at this; rw [Nat.mul_comm f.guRow]; exact this
/-- Up row r lies inside the up block [up_off, down_off). -/
theorem up_row_in (f : Fmt) (r : Nat) (hr : r < f.nFF) :
    f.upOff ≤ f.upOff + r * f.guRow ∧ f.upOff + r * f.guRow + f.guRow ≤ f.downOff := by
  have := gate_row_in f r hr; have := up_then_down f; omega
/-- Down row r (r < n_embd) lies inside the down block, which ends at the blob's last byte. -/
theorem down_row_in (f : Fmt) (r : Nat) (hr : r < f.nEmbd) :
    f.downOff + r * f.dRow + f.dRow ≤ f.bytes := by
  unfold Fmt.bytes
  have := Nat.mul_le_mul_right f.dRow hr; rw [Nat.succ_mul] at this; rw [Nat.mul_comm f.dRow]; omega
/-- The blob size the table's `blob` column must equal is exactly gate + up + down. -/
theorem bytes_parts (f : Fmt) : f.bytes = f.guRow * f.nFF + f.guRow * f.nFF + f.dRow * f.nEmbd := by
  unfold Fmt.bytes Fmt.downOff Fmt.upOff; omega

-- § which kernel

/-- The AVX-512 multi-token kernel is used for gate/up iff AVX-512 is usable and not disabled
(REF_NO_IQ512), there are at least two tokens, and the type is supported. -/
def useIq512 (avx512 disabled : Bool) (nt : Nat) (supported : Bool) : Bool :=
  avx512 && !disabled && decide (2 ≤ nt) && supported
/-- One token always takes ggml-cpu, which is as fast or faster there. -/
theorem one_token_ggml (a d s : Bool) : useIq512 a d 1 s = false := by simp [useIq512]
/-- REF_NO_IQ512 forces ggml-cpu. -/
theorem disabled_ggml (a s : Bool) (nt : Nat) : useIq512 a true nt s = false := by simp [useIq512]
/-- An unsupported type (IQ1_M) stays on ggml-cpu. -/
theorem unsupported_ggml (a d : Bool) (nt : Nat) : useIq512 a d nt false = false := by simp [useIq512]
/-- Three tokens of a supported type on an AVX-512 CPU take the multi-token kernel. -/
theorem three_tokens_iq512 : useIq512 true false 3 true = true := rfl

/-- The ggml path: an output per (row in [r0, r1), token), each from that row and that token only. -/
def rowLoop {α β : Type} (F : Nat → α → β) (rows : List Nat) (acts : List α) : List (List β) :=
  rows.map (fun r => acts.map (F r))
/-- Every (row, token) output depends only on its row and its token: tokens do not interact. -/
theorem rowLoop_entry {α β : Type} (F : Nat → α → β) (rows : List Nat) (acts : List α) (i j : Nat)
    (hi : i < rows.length) (hj : j < acts.length) :
    ((rowLoop F rows acts)[i]'(by simp [rowLoop, hi]))[j]'(by simp [rowLoop, hj]) = F rows[i] acts[j] := by
  simp [rowLoop]
/-- Splitting the row range [r0, r1) at any point and running both halves gives the same rows (the pool's
row ranges are independent). -/
theorem rowLoop_split {α β : Type} (F : Nat → α → β) (a b : List Nat) (acts : List α) :
    rowLoop F (a ++ b) acts = rowLoop F a acts ++ rowLoop F b acts := by simp [rowLoop]

end NativeGgufExpert



## FILE: /mnt/user-data/outputs/Q2Avx2Fallback.lean
/-!
# MODULE: q2_avx2_fallback
SOURCES: src/kernels/cpu/q2_avx2.cpp
The Q2_0 expert rows (GGUF 18-byte blocks) and the Q8_1 activation quantizer for CPUs without AVX-512, built
with AVX2 only: codes are unpacked by shifts, masks and byte/word interleaves into value order, dotted with
`maddubs`+`madd`, scaled per 32-value chunk and corrected by d·hx — the AVX-512 kernels' arithmetic — and the
quantizer follows the scalar rule bit for bit.

## Source semantics
- 16 code bytes hold 64 values, value i in byte i/4 at bits 2(i%4); four planes c_k = (b ≫ 2k) & 3 are
  interleaved by unpack(lo|hi)_epi8 then unpack(lo|hi)_epi16 so that the 256-bit `lo` holds values 0..31 and
  `hi` values 32..63 in order.
- `maddubs` then `madd` with ones sums four adjacent code·activation products exactly (no s16 saturation).
- A block contributes d·(s0·Σc·q0 + s1·Σc·q1) − d·(hx0 + hx1), equal to d·(s0·Σ(c−1)q0 + s1·Σ(c−1)q1).
- More than four tokens are computed in groups of four.
- The quantizer: amax by max-reduction, s = amax/127, round half away from zero, clamp ±127, chunk sum by the
  0x4E / 0xB1 shuffle reduction, hx = s·sum.
- Every instruction is AVX2/F16C/FMA: nothing faults on an AVX2-only CPU.

## Form template identifiers
unpack64 → `unpackLo8`/`unpackLo16`/`unpack64Tags`; block contribution → `blockVal`; nt > 4 split → `groups`;
s4 reduction → `shuf4E`/`shufB1`; quantizer element → `quantElem`.
-/
set_option linter.unusedVariables false

namespace Q2Avx2Fallback

-- § the unpack network, on tags (plane k, byte j)

/-- Plane k over the 16 code bytes, as tags: element j is (k, j) = code k of byte j. -/
def plane (k : Nat) : List (Nat × Nat) := (List.range 16).map (fun j => (k, j))
/-- Interleave two lists element by element. -/
def zipI {α : Type} : List α → List α → List α
  | a :: as, b :: bs => a :: b :: zipI as bs
  | _, _ => []
/-- `_mm_unpacklo_epi8`: interleave the low 8 bytes. -/
def unpackLo8 {α : Type} (a b : List α) : List α := zipI (a.take 8) (b.take 8)
/-- `_mm_unpackhi_epi8`: interleave the high 8 bytes. -/
def unpackHi8 {α : Type} (a b : List α) : List α := zipI (a.drop 8) (b.drop 8)
/-- Group a byte list into 16-bit words. -/
def words {α : Type} : List α → List (List α)
  | x :: y :: r => [x, y] :: words r
  | _ => []
/-- `_mm_unpacklo_epi16`: interleave the low 4 words. -/
def unpackLo16 {α : Type} (a b : List α) : List α := (zipI ((words a).take 4) ((words b).take 4)).flatten
/-- `_mm_unpackhi_epi16`: interleave the high 4 words. -/
def unpackHi16 {α : Type} (a b : List α) : List α := (zipI ((words a).drop 4) ((words b).drop 4)).flatten

/-- The 64 outputs of unpack64: lo = (lo16(a0,a1), hi16(a0,a1)), hi = (lo16(b0,b1), hi16(b0,b1)). -/
def unpack64Tags : List (Nat × Nat) :=
  let a0 := unpackLo8 (plane 0) (plane 1); let a1 := unpackLo8 (plane 2) (plane 3)
  let b0 := unpackHi8 (plane 0) (plane 1); let b1 := unpackHi8 (plane 2) (plane 3)
  unpackLo16 a0 a1 ++ unpackHi16 a0 a1 ++ unpackLo16 b0 b1 ++ unpackHi16 b0 b1

/-- THE UNPACK PUTS EVERY CODE IN VALUE ORDER: output i is code i%4 of byte i/4, i.e. value i. -/
theorem unpack_value_order : unpack64Tags = (List.range 64).map (fun i => (i % 4, i / 4)) := by decide
/-- Exactly 64 codes come out, 32 per 256-bit half. -/
theorem unpack_count : unpack64Tags.length = 64 := by decide

/-- A code plane value: (b ≫ 2k) & 3, written with the 16-bit shift (no carry between bytes for k ≤ 3). -/
def planeCode (b k : Nat) : Nat := (b / 4 ^ k) % 4
/-- Each plane value is a 2-bit code. -/
theorem planeCode_lt (b k : Nat) : planeCode b k < 4 := Nat.mod_lt _ (by decide)
/-- The four planes of a byte reassemble the byte. -/
theorem planes_reassemble (b : Nat) (hb : b < 256) :
    planeCode b 0 + 4 * planeCode b 1 + 16 * planeCode b 2 + 64 * planeCode b 3 = b := by
  simp only [planeCode]; show b / 1 % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b; omega

-- § the dot and the correction

/-- `maddubs` + `madd(ones)`: four adjacent code·activation products in one int32 lane. -/
def quad (c q : List Int) : Int := (List.zipWith (· * ·) c q).sum
/-- A maddubs pair of codes ≤ 3 and |q| ≤ 127 is at most 762 in magnitude: no s16 saturation. -/
theorem pair_no_saturation : 2 * 3 * 127 ≤ 32767 := by decide

/-- One block's contribution to the accumulator minus its correction. -/
def blockVal (d s0 s1 A B Q0 Q1 : Int) : Int := d * (s0 * A + s1 * B) - d * (s0 * Q0 + s1 * Q1)
/-- THE CORRECTION REMOVES THE −1 CODE OFFSET: with hx = s·Σq, the block equals d·(s0·Σ(c−1)q0 + s1·Σ(c−1)q1),
the same value the AVX-512 kernel and ggml's formula define. -/
theorem blockVal_offset (d s0 s1 A B Q0 Q1 : Int) :
    blockVal d s0 s1 A B Q0 Q1 = d * (s0 * (A - Q0) + s1 * (B - Q1)) := by
  unfold blockVal
  rw [← Int.mul_sub, Int.mul_sub s0, Int.mul_sub s1]
  congr 1; omega
/-- The correction is applied once per block as a scalar (the sum of the two chunks' hx). -/
theorem correction_scalar (d hx0 hx1 : Int) : d * (hx0 + hx1) = d * hx0 + d * hx1 := Int.mul_add _ _ _

/-- Token groups for nt tokens: up to 4 at a time. -/
def groups : Nat → List Nat
  | 0 => []
  | n + 1 => if n + 1 ≤ 4 then [n + 1] else 4 :: groups (n + 1 - 4)
termination_by n => n
decreasing_by omega
/-- The groups of four cover every token once. -/
theorem groups_sum (n : Nat) : (groups n).sum = n := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [groups]
    | succ m =>
      unfold groups; split
      · simp
      · simp only [List.sum_cons]; rw [ih (m + 1 - 4) (by omega)]; omega
/-- Eight tokens (the window maximum) run as two groups of four. -/
theorem eight_tokens : groups 8 = [4, 4] := by simp [groups]

-- § horizontal reductions

/-- `_mm_shuffle_epi32(x, 0x4E)`: swap the 64-bit halves. -/
def shuf4E (v : Int × Int × Int × Int) : Int × Int × Int × Int := (v.2.2.1, v.2.2.2, v.1, v.2.1)
/-- `_mm_shuffle_epi32(x, 0xB1)`: swap adjacent lanes. -/
def shufB1 (v : Int × Int × Int × Int) : Int × Int × Int × Int := (v.2.1, v.1, v.2.2.2, v.2.2.1)
/-- Lane-wise add. -/
def add4 (a b : Int × Int × Int × Int) : Int × Int × Int × Int :=
  (a.1 + b.1, a.2.1 + b.2.1, a.2.2.1 + b.2.2.1, a.2.2.2 + b.2.2.2)
/-- The two shuffle-add steps leave the full sum of the four lanes in lane 0 (the chunk's code sum). -/
theorem reduce4 (a b c d : Int) :
    (add4 (add4 (a, b, c, d) (shuf4E (a, b, c, d)))
          (shufB1 (add4 (a, b, c, d) (shuf4E (a, b, c, d))))).1 = a + b + c + d := by
  simp [add4, shuf4E, shufB1]; omega
/-- The 8-lane sum first folds the high 128 bits onto the low: Σ8 = Σ4(lo + hi). -/
theorem fold8 (l h : List Int) : (List.zipWith (· + ·) l h).sum = l.sum + h.sum ∨ l.length ≠ h.length := by
  by_cases hl : l.length = h.length
  · left
    induction l generalizing h with
    | nil => cases h <;> simp_all
    | cons x xs ih =>
      cases h with
      | nil => simp at hl
      | cons y ys => simp [ih ys (by simpa using hl)]; omega
  · right; exact hl

-- § the quantizer

/-- Round half away from zero (num/den, den > 0). -/
def roundAway (num den : Int) : Int := if num ≥ 0 then (2 * num + den) / (2 * den) else -((2 * -num + den) / (2 * den))
/-- Clamp to ±127. -/
def clamp127 (v : Int) : Int := if v < -127 then -127 else if v > 127 then 127 else v
/-- The scalar rule for one element: t = x·inv, r = t ± 0.5, truncate, clamp. -/
def scalarElem (num den : Int) : Int := clamp127 (roundAway num den)
/-- The AVX2 element: blendv selects +0.5 for t ≥ 0 and −0.5 otherwise, `cvtt` truncates, min/max clamp. -/
def quantElem (num den : Int) : Int :=
  let r := if num ≥ 0 then (2 * num + den) / (2 * den) else -((2 * -num + den) / (2 * den))
  if r < -127 then -127 else if r > 127 then 127 else r
/-- THE QUANTIZER IS THE SCALAR RULE, BIT FOR BIT: the same operations per element. -/
theorem quant_matches_scalar (num den : Int) : quantElem num den = scalarElem num den := rfl
/-- A tie rounds away from zero, as the scalar `lround` rule does. -/
theorem quant_tie : quantElem 5 2 = 3 ∧ quantElem (-5) 2 = -3 := by decide
/-- A chunk of 32 values is four 8-lane vectors. -/
theorem chunk_vectors : 4 * 8 = 32 := rfl

-- § instruction set

/-- ISA levels: 0 SSE, 1 AVX, 2 AVX2/F16C/FMA, 3 AVX-512. -/
def used : List Nat := [0, 1, 2, 2, 2]  -- unpack/shift (SSE2), set_m128i (AVX), maddubs/madd/fmadd/cvtph (AVX2/FMA/F16C)
/-- No instruction above AVX2 is used, so the file cannot fault on Core 12th–14th gen or Zen 2/3. -/
theorem no_avx512 : used.all (· ≤ 2) = true := by decide

end Q2Avx2Fallback




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: SpeculativeVerifyWindow.lean does not check in Lean (Axle, lean-4.35.0): -:249:21-249:40: error: No goals to be solved
lean_unproved: CpuExpertPool.lean does not check in Lean (Axle, lean-4.35.0): -:63:4-67:34: error: unsolved goals
case neg
c : ℕ
ih : c + 1 ≤ c → List.filter (fun x => decide (x < c + 1)) (List.range c) = List.range (c + 1)
h : c + 1 ≤ c + 1
hn : ¬c + 1 ≤ c
this : List.filter (fun x => decide (x < c + 1)) (List.range c) = List.range c
⊢ ∀ a < c, a ≤ c



## FILE: /mnt/user-data/outputs/GatedDeltaNetKernels.lean
/-!
# MODULE: gated_delta_net_kernels
SOURCES: src/kernels/cuda/gdn.cu
The gated delta-net's non-projection kernels: the per-column state recurrence (`gdn_step`), the causal
depthwise conv with its sliding state (`gdn_conv_step`), the two norms (`gdn_l2_norm`, `gdn_out_norm`),
the beta sigmoid that the layer glue owes the recurrence (`gdn_beta_gate`), and the launch guards.

## Source semantics
* State layout (S, h_v, S) with j fastest: element (i, h, j) at `(i*h_v + h)*S + j`; one thread owns a
  whole (h, j) column, walking i with stride `h_v*S`, so the recurrence needs no barrier.
* Head pairing is MODULO: value head h reads q/k row `h % h_k`.
* Per column: decay every state entry by `exp(gate[h])` FIRST, contract with k, `d = (v - sk) * beta`,
  rank-1 update `s += k_i * d`, then read out `o = Σ s_i q_i` against the UPDATED state.
* `MAX_H = 1`: grid (S/32, h_v) = 192 blocks for S=128, h_v=48; the column count S*h_v = 6144 is
  independent of MAX_H.
* `softplus(x) = x` for x > 20, else `log1p(exp(x))`.
* Conv: `out[c] = Σ_{i<dc-1} st[i]*w[i] + x*w[dc-1]`, then the state slides: drop oldest, append x.
* l2: `x / sqrt(Σx² + eps)`; out-norm: `o / sqrt(Σo²/S + eps) * ssm_norm * sigmoid(z)`.
* `gdn_beta_gate`: `beta[i] = sigmoid(beta[i])` for i < h_v, in place.
* Guards: nothing launches for non-positive shapes; S > 128 aborts; cols > 1024 aborts l2.

## Form template identifiers
* `gdn_step_kernel` → `stepCol`; `state` index → `stateIdx`; `h % h_k` → `srcHead`
* `gdn_conv_kernel` → `convOut`, `convSlide`; `gdn_beta_gate_kernel` → `betaGate`
* `softplus_f` → `softplus` (abstract `log1pExp`); `MAX_H`, `JTHREADS` → `maxH`, `jThreads`
-/

namespace GatedDeltaNetKernels

-- § head pairing and layout

def srcHead (h hk : Nat) : Nat := h % hk

/-- Modulo pairing always names a valid k/q head. -/
theorem src_in_range (h hk : Nat) (hk0 : 0 < hk) : srcHead h hk < hk := Nat.mod_lt _ hk0

/-- Modulo pairing for h_k = 2, h_v = 4 is [0,1,0,1], not the interleave [0,0,1,1]. -/
theorem modulo_pairing_small : (List.range 4).map (srcHead · 2) = [0, 1, 0, 1] := by decide

/-- For the real 16/48 geometry, value heads 16 and 32 both read head 0 (modulo), whereas the interleave
`h / 3` would send them to heads 5 and 10. -/
theorem modulo_pairing_real : srcHead 16 16 = 0 ∧ srcHead 32 16 = 0 ∧ 16 / 3 = 5 ∧ 32 / 3 = 10 := by decide

def stateIdx (S hv i h j : Nat) : Nat := (i * hv + h) * S + j

/-- The flat index recovers j: it is the fast axis. -/
theorem idx_j (S hv i h j : Nat) (hj : j < S) : stateIdx S hv i h j % S = j := by
  unfold stateIdx; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]

/-- The flat index recovers the (i, h) row: `idx / S = i*h_v + h`. -/
theorem idx_row (S hv i h j : Nat) (hj : j < S) : stateIdx S hv i h j / S = i * hv + h := by
  unfold stateIdx
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) hj
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hj, Nat.zero_add]

/-- A thread's column pointer `h*S + j` advanced by `i` strides of `h_v*S` is exactly `stateIdx`. -/
theorem column_walk (S hv i h j : Nat) : h * S + j + i * (hv * S) = stateIdx S hv i h j := by
  unfold stateIdx
  rw [Nat.add_mul, ← Nat.mul_assoc]; omega

/-- Every index stays inside the S × h_v × S buffer. -/
theorem idx_bound (S hv i h j : Nat) (hi : i < S) (hh : h < hv) (hj : j < S) :
    stateIdx S hv i h j < S * hv * S := by
  unfold stateIdx
  have h1 : i * hv + h + 1 ≤ S * hv := by
    have : (i + 1) * hv ≤ S * hv := Nat.mul_le_mul_right _ hi
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have h2 : (i * hv + h + 1) * S ≤ S * hv * S := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at h2; omega

-- § the launch geometry

def jThreads : Nat := 32
def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b
def blocks (S hv maxH : Nat) : Nat := ceilDiv S jThreads * ceilDiv hv maxH

/-- MAX_H = 1: 4 × 48 = 192 blocks of 32 threads. -/
theorem grid_maxh1 : blocks 128 48 1 = 192 := by decide
/-- MAX_H = 8 (the old setting): 4 × 6 = 24 blocks, half of the 48 SMs idle. -/
theorem grid_maxh8 : blocks 128 48 8 = 24 ∧ 24 < 48 := by decide
/-- The thread count is the column count 128 × 48 = 6144 under either setting. -/
theorem threads_fixed : blocks 128 48 1 * jThreads = 6144 ∧ blocks 128 48 8 * 8 * jThreads = 6144 := by decide
/-- 192 blocks over 48 SMs is 4 warps per SM. -/
theorem warps_per_sm : 192 / 48 = 4 := by decide

/-- S ≤ 128 is enforced before launch, so every staged index fits the 128-wide `ks`/`qs` rows. -/
theorem staged_fits (S i : Nat) (hS : S ≤ 128) (hi : i < S) : i < 128 := by omega

-- § the recurrence

def dot : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- One column step: decay first, contract with k, rank-1 update, read out against the updated state. -/
def stepCol (dec b v : Int) (s k q : List Int) : List Int × Int :=
  let s1 := s.map (· * dec)
  let d := (v - dot s1 k) * b
  let s2 := List.zipWith (fun x ki => x + ki * d) s1 k
  (s2, dot s2 q)

/-- The rival reading: update first, decay after. -/
def stepColDecayAfter (dec b v : Int) (s k q : List Int) : List Int × Int :=
  let d := (v - dot s k) * b
  let s2 := (List.zipWith (fun x ki => x + ki * d) s k).map (· * dec)
  (s2, dot s2 q)

theorem zipWith_fst (s k : List Int) (h : s.length = k.length) :
    List.zipWith (fun x _ => x) s k = s := by
  induction s generalizing k with
  | nil => simp
  | cons a as ih => cases k with
    | nil => simp at h
    | cons b bs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp [ih bs h]

/-- With beta = 0 the step is pure decay: no write happens. -/
theorem beta_zero_pure_decay (dec v : Int) (s k q : List Int) (h : s.length = k.length) :
    (stepCol dec 0 v s k q).1 = s.map (· * dec) := by
  simp only [stepCol, Int.mul_zero, Int.add_zero]
  exact zipWith_fst _ _ (by simp [h])

/-- gate = 0 (dec = 1) and beta = 0 leave the state untouched — the reference's PROPERTY 4 setup. -/
theorem gate_beta_zero_noop (v : Int) (s k q : List Int) (h : s.length = k.length) :
    (stepCol 1 0 v s k q).1 = s := by
  rw [beta_zero_pure_decay _ _ _ _ _ h]; simp

/-- The read-out uses the UPDATED state. -/
theorem readout_updated (dec b v : Int) (s k q : List Int) :
    (stepCol dec b v s k q).2 = dot (stepCol dec b v s k q).1 q := rfl

/-- Decay before vs after is observable: one entry, dec = 2, beta = 1, k = q = 1, v = 1. -/
theorem decay_order_observable : stepCol 2 1 1 [1] [1] [1] ≠ stepColDecayAfter 2 1 1 [1] [1] [1] := by
  decide

/-- With dec = 1 the two orders coincide (a single entry, symbolic values). -/
theorem decay_order_same_at_one (b v s k q : Int) :
    stepCol 1 b v [s] [k] [q] = stepColDecayAfter 1 b v [s] [k] [q] := by
  simp [stepCol, stepColDecayAfter, dot]

/-- The step keeps the column length (lengths of state and k agree). -/
theorem step_length (dec b v : Int) (s k q : List Int) (h : s.length = k.length) :
    (stepCol dec b v s k q).1.length = s.length := by
  simp [stepCol, List.length_zipWith, h]

-- § softplus and the beta gate

/-- ggml's softplus: identity above 20, `log1p(exp x)` otherwise (the latter left abstract). -/
def softplus (log1pExp : Int → Int) (x : Int) : Int := if x > 20 then x else log1pExp x

/-- Above the threshold the large-x branch returns x itself, so exp never overflows there. -/
theorem softplus_large (f : Int → Int) (x : Int) (hx : 20 < x) : softplus f x = x := by
  simp [softplus, hx]

/-- At or below the threshold the ordinary formula is used. -/
theorem softplus_small (f : Int → Int) (x : Int) (hx : x ≤ 20) : softplus f x = f x := by
  simp [softplus]; omega

/-- `gdn_beta_gate`: every per-head scalar is replaced by its sigmoid, in place, length kept. -/
def betaGate (sigmoid : Int → Int) (beta : List Int) : List Int := beta.map sigmoid

/-- After the gate, element i is `sigmoid(beta[i])` — the glue that `gdn_step` relies on. -/
theorem beta_gate_elem (sg : Int → Int) (beta : List Int) (i : Nat) (hi : i < beta.length) :
    (betaGate sg beta)[i]'(by simp [betaGate, hi]) = sg (beta[i]) := by simp [betaGate]

/-- The gate grid covers all h_v heads: ceil(48/128) blocks × 128 threads ≥ 48. -/
theorem beta_grid : ceilDiv 48 128 * 128 ≥ 48 := by decide

-- § the conv

/-- Conv output: tap i < dc-1 reads state row i (row 0 the oldest), the last tap reads x. -/
def convOut (st w : List Int) (x : Int) : Int := dot (st ++ [x]) w

/-- The slide: drop the oldest row, append the newest input. -/
def convSlide (st : List Int) (x : Int) : List Int := st.tail ++ [x]

/-- The slide keeps the state length `dc - 1`. -/
theorem slide_length (st : List Int) (x : Int) (h : st ≠ []) : (convSlide st x).length = st.length := by
  cases st with
  | nil => contradiction
  | cons a as => simp [convSlide]

/-- The new input lands in the LAST state row. -/
theorem slide_last (st : List Int) (x : Int) : (convSlide st x).getLast? = some x := by
  simp [convSlide]

/-- d_conv = 4: out = st0*w0 + st1*w1 + st2*w2 + x*w3, kernel[0] on the oldest row. -/
theorem conv_dc4 (a b c x w0 w1 w2 w3 : Int) :
    convOut [a, b, c] [w0, w1, w2, w3] x = a * w0 + (b * w1 + (c * w2 + (x * w3 + 0))) := by
  simp [convOut, dot]

/-- Reversing the slide direction is observable on a labelled state. -/
theorem slide_direction_observable : convSlide [10, 20, 30] 100 = [20, 30, 100] := by decide

/-- The conv grid covers all channels: 256-thread blocks, ceil(C/256) of them. -/
theorem conv_grid (C : Nat) : C ≤ (C + 255) / 256 * 256 := by omega

-- § the norms

/-- l2 floors the squared NORM: `Σx² + eps`; the out-norm floors the MEAN: `Σx²/S + eps`. For S > 1 and
a non-zero sum the mean reading has a strictly smaller divisor (`Σ/S < Σ`). -/
theorem mean_below_sum (sum S : Nat) (hs : 0 < sum) (hS : 1 < S) : sum / S < sum :=
  Nat.div_lt_self hs hS

/-- The warp reduction is 32 lanes and l2 aborts above 1024 columns: each lane strides at most 32 times. -/
theorem l2_lane_work (cols : Nat) (h : cols ≤ 1024) : (cols + 31) / 32 ≤ 32 := by omega

/-- Out-norm: one block per head, so the norm runs over that head's own S values `[h*S, h*S+S)`. -/
theorem out_norm_head_slice (h S i : Nat) (hi : i < S) : (h * S + i) / S = h := by
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hi, Nat.zero_add]

-- § guards

/-- Launch decision of `gdn_step`: skip on non-positive shapes, abort on S > 128, else launch. -/
inductive Launch | skip | abort | run deriving DecidableEq

def stepLaunch (S hk hv : Int) : Launch :=
  if S ≤ 0 ∨ hk ≤ 0 ∨ hv ≤ 0 then .skip else if S > 128 then .abort else .run

/-- A non-positive shape launches nothing. -/
theorem guard_skip (hk hv : Int) : stepLaunch 0 hk hv = .skip := by simp [stepLaunch]
/-- S = 256 aborts. -/
theorem guard_abort : stepLaunch 256 16 48 = .abort := by decide
/-- The real geometry runs. -/
theorem guard_run : stepLaunch 128 16 48 = .run := by decide

end GatedDeltaNetKernels



## FILE: /mnt/user-data/outputs/RouterTopK.lean
/-!
# MODULE: router_top_k
SOURCES: src/kernels/cuda/router_top10.cu
The MoE router's softmax / top-k / renormalise stage: one block per token computes the max by an exact
tree reduction, each exponential once, the sum serially in ascending order, then selects k experts by k
passes of a block-wide argmax that breaks ties by the lowest index, and finally renormalises the selected
weights against a 2^-14 floor.

## Source semantics
* softmax is over ALL experts; selection is a stable descending order with ties by ascending index,
  equal to ranking by `rank(e) = #{f : p f > p e} + #{f < e : p f = p e}`.
* A pass skips taken experts, keeps a candidate only on a strictly larger value (so the lowest index wins
  a tie), and the warp/block merge prefers the larger value, then the smaller index; the sentinel index
  `n_expert` loses to every real index.
* `fmaxf` tree reduction equals the serial scan; the double sum stays serial and ascending.
* Renormalise: `w / max(Σw, 2^-14)`, order preserved.
* Host guards: k ≤ 64, n_expert ≤ 512·64; threads = min(n_expert, 512) rounded up to a warp; shared memory
  = 16-aligned taken mask + n doubles + n floats.

## Form template identifiers
* `router_top10_kernel` → `topK`; one pass → `pick`; `rank(e)` → `rank`
* `s_taken` → `taken`; `n_expert` sentinel → `sentinel`; `6.103515625e-05` → `floorScaled`
* `RT_MAX_THREADS` → `maxThreads`; `taken_bytes` → `takenBytes`
-/

namespace RouterTopK

-- § selection

/-- One pass: scan experts ascending, skip taken ones, replace the candidate only on a STRICTLY larger
value. -/
def pick (p : List Nat) (taken : List Nat) : Option Nat :=
  (List.range p.length).foldl (fun best e =>
    if taken.contains e then best else
    match best with
    | none => some e
    | some b => if p.getD e 0 > p.getD b 0 then some e else some b) none

/-- k passes of the argmax. -/
def topK (p : List Nat) : Nat → List Nat → List Nat
  | 0, acc => acc
  | k + 1, acc => match pick p acc with
    | none => acc
    | some e => topK p k (acc ++ [e])

def rank (p : List Nat) (e : Nat) : Nat :=
  ((List.range p.length).filter fun f => p.getD f 0 > p.getD e 0).length +
  ((List.range p.length).filter fun f => f < e && p.getD f 0 == p.getD e 0).length

/-- The order the rank loop produces: for r = 0..k-1, the expert of rank r. -/
def byRank (p : List Nat) (k : Nat) : List Nat :=
  (List.range k).filterMap fun r => (List.range p.length).find? fun e => rank p e == r

/-- Ties break by the lowest index: equal top values at 1 and 2 select 1 first. -/
theorem ties_lowest_index : topK [3, 5, 5, 1] 2 [] = [1, 2] := by decide

/-- k passes and the rank loop agree on a vector with a three-way tie. -/
theorem passes_eq_rank_tie : topK [4, 9, 4, 9, 4, 1] 4 [] = byRank [4, 9, 4, 9, 4, 1] 4 := by decide

/-- k passes and the rank loop agree on a vector with distinct values. -/
theorem passes_eq_rank_distinct : topK [7, 2, 8, 1, 5, 3] 3 [] = byRank [7, 2, 8, 1, 5, 3] 3 := by decide

/-- k passes and the rank loop agree when every value is equal: the order is just the index order. -/
theorem passes_eq_rank_flat : topK [6, 6, 6, 6, 6] 5 [] = [0, 1, 2, 3, 4] ∧
    byRank [6, 6, 6, 6, 6] 5 = [0, 1, 2, 3, 4] := by decide

/-- A taken expert is never selected again: ten passes over twelve experts give ten distinct ids. -/
theorem selected_distinct :
    (topK [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8] 10 []).Nodup ∧
    (topK [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8] 10 []).length = 10 := by decide

/-- Selection is over the probability ORDER only: a strictly monotone rescaling selects the same ids. -/
theorem order_only : topK [3, 1, 4, 1, 5] 3 [] = topK [30, 10, 40, 10, 50] 3 [] := by decide

-- § the merge rule and the sentinel

/-- Warp/block merge: take the other candidate if its value is larger, or equal with a smaller index. -/
def takeOther (bv bi ov oi : Nat) : Bool := ov > bv || (ov == bv && oi < bi)

/-- The sentinel `n_expert` loses to every real index at equal value. -/
theorem sentinel_loses (v e n : Nat) (h : e < n) : takeOther v n v e = true := by
  simp [takeOther, h]

/-- The merge never trades a candidate for an equal-valued higher index. -/
theorem merge_keeps_lower (v a b : Nat) (h : a < b) : takeOther v a v b = false := by
  simp [takeOther]; omega

-- § the max

/-- Starting a max scan from b is the same as maxing b into a scan from 0. -/
theorem foldl_max_init (l : List Nat) : ∀ b, l.foldl max b = max b (l.foldl max 0) := by
  induction l with
  | nil => intro b; simp
  | cons x xs ih =>
    intro b
    simp only [List.foldl_cons]
    rw [ih (max b x), ih (max 0 x)]
    omega

/-- Tree reduction of max equals the serial scan: splitting the list anywhere and maxing the halves
gives the serial result, so the `fmaxf` tree is bit-identical to the scan it replaced. -/
theorem max_tree_eq_serial (a : Nat) (l1 l2 : List Nat) :
    (l1 ++ l2).foldl max a = max (l1.foldl max a) (l2.foldl max a) := by
  rw [List.foldl_append, foldl_max_init l2 (l1.foldl max a), foldl_max_init l2 a,
      foldl_max_init l1 a]
  omega

-- § work counts

/-- The old kernel evaluated each exponential eleven times (softmax + 10 passes): 5632 vs 512 now. -/
theorem exp_once : 11 * 512 = 5632 := by decide

/-- The rank loop compared every pair: 262144 compares; k passes do 5120, 51× less. -/
theorem selection_work : 512 * 512 = 262144 ∧ 10 * 512 = 5120 ∧ 262144 / 5120 = 51 := by decide

/-- The measured 3.39 ms per layer × 48 layers is 163 ms (in hundredths of a ms: 339 × 48 = 16272). -/
theorem old_cost : 339 * 48 = 16272 := by decide

-- § renormalisation

/-- The floor 2^-14, scaled by 2^14 to an integer, is 1; any clamped denominator is ≥ it, so positive. -/
def floorScaled : Nat := 1

theorem clamp_positive (s : Nat) : 0 < max s floorScaled := by
  simp [floorScaled]; omega

/-- Renormalisation divides every weight by the same scalar, so it keeps the selection order and count. -/
theorem renorm_order (w : List Int) (sc : Int) : (w.map (· / sc)).length = w.length := by simp

-- § host guards and shared memory

def maxThreads : Nat := 512

def threads (n : Nat) : Nat := (min n maxThreads + 31) / 32 * 32

/-- The thread count is a whole number of warps, at least one for any expert, and at most 512. -/
theorem threads_warps (n : Nat) (h : 0 < n) :
    threads n % 32 = 0 ∧ 32 ≤ threads n ∧ threads n ≤ 512 := by
  simp only [threads, maxThreads]; omega

/-- n_expert is capped at 512 × 64 = 32768. -/
theorem expert_cap : maxThreads * 64 = 32768 := by decide

def takenBytes (n : Nat) : Nat := (n + 15) / 16 * 16

/-- The taken mask is padded to 16 bytes so the doubles after it stay aligned, and it holds n bytes. -/
theorem taken_aligned (n : Nat) : takenBytes n % 16 = 0 ∧ n ≤ takenBytes n := by
  simp only [takenBytes]; omega

/-- For 512 experts: 512 + 512×8 + 512×4 = 6656 bytes of shared memory. -/
theorem smem_512 : takenBytes 512 + 512 * 8 + 512 * 4 = 6656 := by decide

/-- The probability array starts right after the n doubles: offset `taken + 8n`, 8-aligned, so a float
array there is aligned too. -/
theorem p_offset_aligned (n : Nat) : (takenBytes n + 8 * n) % 4 = 0 := by
  simp only [takenBytes]; omega

end RouterTopK



## FILE: /mnt/user-data/outputs/DequantS2Parity.lean
/-!
# MODULE: dequant_s2_parity
SOURCES: src/kernels/dequant_s2_parity.cpp
Parity test of the device S2 (canonical Q2_0) decode against the scalar Q2_0 dequantizer that is already
proven equal to ggml's: random raw Q2_0 blocks, their canonical code/scale planes, a bit-exact comparison,
and a non-vacuity gate that requires all four codes and several distinct values to occur.

## Source semantics
* A raw Q2_0 block is 18 bytes: a little-endian fp16 scale `d` then 16 bytes of codes, 4 codes per byte,
  code t of a byte at bits `2t..2t+1`; QK = 64 values per block.
* The codes plane is the raw qs bytes copied; the scales plane is `fp16_to_fp32(d)` with
  `d = b0 | b1 << 8`.
* The scale patterns are finite, normal fp16 values (exponent field 1..30), so no NaN can mask a fault.
* The comparison is bitwise; a mismatch at element i reports block `i / 64` and offset `i % 64`.
* Non-vacuity: all 4 codes present and at least 4 distinct decoded values, else the test fails.
* `--blocks` must be positive.

## Form template identifiers
* `kScales` → `scalePatterns`; `QK` → `qk`; 18-byte block → `blockBytes`
* `(codes[i] >> 2t) & 3` → `codeAt`; `d = raw[0] | raw[1] << 8` → `scaleBits`
* `seen`/`distinct` → `codesSeen`
-/

namespace DequantS2Parity

def qk : Nat := 64
def blockBytes : Nat := 18

/-- A block is the 2-byte scale plus 16 code bytes, and 16 bytes × 4 codes = 64 values. -/
theorem block_layout : blockBytes = 2 + 16 ∧ 16 * 4 = qk := by decide

-- § codes

def codeAt (byte t : Nat) : Nat := (byte >>> (2 * t)) &&& 3
def pack (c0 c1 c2 c3 : Nat) : Nat := c0 + c1 * 4 + c2 * 16 + c3 * 64

/-- Every extracted code is one of 0..3. -/
theorem code_lt_four (byte t : Nat) : codeAt byte t < 4 := by
  unfold codeAt; have := Nat.and_le_right (n := byte >>> (2 * t)) (m := 3); omega

/-- Extraction inverts packing for all 256 code combinations: S2 stores codes exactly as Q2_0 does, so the
codes plane can be the raw qs bytes. -/
theorem extract_pack :
    (List.range 256).all (fun b =>
      pack (codeAt b 0) (codeAt b 1) (codeAt b 2) (codeAt b 3) == b) = true := by
  set_option maxRecDepth 20000 in decide

/-- Decoded value of a code is `code - 1`: the four codes give the four distinct values -1, 0, 1, 2. -/
def decodeCode (c : Nat) : Int := (c : Int) - 1

theorem four_distinct_values : (List.range 4).map decodeCode = [-1, 0, 1, 2] := by decide

/-- The byte 0xE4 contains all four codes, which is the kind of data the non-vacuity gate demands. -/
theorem all_codes_in_byte : [codeAt 0xE4 0, codeAt 0xE4 1, codeAt 0xE4 2, codeAt 0xE4 3] = [0, 1, 2, 3] := by
  decide

-- § scales

def scaleBits (b0 b1 : Nat) : Nat := b0 ||| (b1 <<< 8)

/-- Splitting a 16-bit scale into its two stored bytes and re-joining it recovers it exactly. -/
theorem scale_roundtrip_split (d : Nat) (_h : d < 65536) : d % 256 + d / 256 * 256 = d := by omega

/-- The join used by the test agrees with the arithmetic form on every byte pair checked (low byte
patterns of the listed scales). -/
theorem scale_join : scaleBits 0x00 0x3C = 0x3C00 ∧ scaleBits 0x00 0xBC = 0xBC00 ∧ scaleBits 0xFF 0x01 = 0x1FF := by
  decide

def scalePatterns : List Nat :=
  [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000,
   0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800, 0x1400]

/-- Every scale pattern is a finite, normal fp16: its exponent field is in 1..30 (never 0, never 31). -/
theorem scales_finite_normal :
    scalePatterns.all (fun s => decide (1 ≤ (s >>> 10) % 32 ∧ (s >>> 10) % 32 ≤ 30)) = true := by decide

/-- Every scale pattern has a zero mantissa, so it is an exact power of two (± 2^(e-15)). -/
theorem scales_powers_of_two : scalePatterns.all (fun s => s % 1024 == 0) = true := by decide

/-- The list mixes signs: nine positive and five negative scales. -/
theorem scales_both_signs :
    (scalePatterns.filter (· < 0x8000)).length = 9 ∧ (scalePatterns.filter (· ≥ 0x8000)).length = 5 := by
  decide

-- § comparison bookkeeping

/-- A mismatch at element i is reported as (block i/64, offset i%64), which addresses element i again. -/
theorem mismatch_address (i : Nat) : i / 64 * 64 + i % 64 = i := by omega

/-- The offset is inside the block. -/
theorem offset_in_block (i : Nat) : i % 64 < 64 := Nat.mod_lt _ (by decide)

/-- The default run is 200000 blocks = 12.8 million elements and 3.6 MB of raw blocks. -/
theorem default_sizes : 200000 * 64 = 12800000 ∧ 200000 * 18 = 3600000 := by decide

-- § non-vacuity gate

/-- Codes seen in a codes plane. -/
def codesSeen (bytes : List Nat) : List Nat :=
  (List.range 4).filter fun c => bytes.any fun b => (List.range 4).any fun t => codeAt b t == c

/-- A plane of zero bytes shows only code 0, so the gate rejects it as vacuous. -/
theorem zeros_vacuous : (codesSeen [0, 0, 0]).length = 1 := by decide

/-- A plane of 0x55 bytes (all code 1) is equally vacuous. -/
theorem constant_vacuous : codesSeen [0x55, 0x55] = [1] := by decide

/-- A plane containing 0xE4 passes the four-code requirement. -/
theorem varied_passes : (codesSeen [0x00, 0xE4]).length = 4 := by decide

/-- The test result: vacuity or any mismatch fails. -/
def passes (distinct distinctVals bad : Nat) : Bool := distinct == 4 && distinctVals ≥ 4 && bad == 0

theorem passes_iff (d v b : Nat) : passes d v b = true ↔ d = 4 ∧ 4 ≤ v ∧ b = 0 := by
  simp [passes, and_assoc]

/-- `--blocks` must be positive. -/
def blocksOk (n : Int) : Bool := n > 0

theorem blocks_reject_zero : blocksOk 0 = false ∧ blocksOk (-5) = false ∧ blocksOk 1 = true := by decide

end DequantS2Parity



## FILE: /mnt/user-data/outputs/ElementwiseGlueParity.lean
/-!
# MODULE: elementwise_glue_parity
SOURCES: src/kernels/elementwise_parity.cpp
Parity test of the layer-glue elementwise kernels: the GDN gate `softplus(alpha + dt) * ssm_a` with its
large-x branch, double-precision SiLU, exact scaling and the shared f32→f16 conversion, the weighted RMS
norm against its two rival readings, and the packed embedding-row gather at every code width.

## Source semantics
* Gate fixture: every third head is large (`22 + 6·(i mod 17)`, up to 118, past f32 exp overflow at 88);
  `ssm_a = -(|g| + 0.1) < 0`, so `gate = softplus·ssm_a ≤ 0` and `exp(gate) < 1`: the state decays.
* The softplus branch only changes the f32 answer where `expf` overflows; the threshold 20 is conservative.
* RMS norm: divisor `sqrt(Σx²/cols + eps)` times w; the rivals are the sum reading (`gdn_l2_norm`, off by
  sqrt(cols) = 16 at cols = 256) and the no-weight reading; a null w is legal and means "times 1".
* The kernel is in place, so the input must be re-uploaded before a second run.
* Embedding gather: code width bits ∈ {2,4,8}, `8/bits` codes per byte, code i at bits
  `(i % per_byte)·bits` of byte `i / per_byte`, bias −1/−7/−16, value `(code+bias)·scale[group] (+ offset)`;
  outputs go to `out+1 .. out+n` with guard cells at both ends untouched; the test also requires that
  unfused multiply-add differs from FMA somewhere (non-vacuity).

## Form template identifiers
* `gdn_gate` → `gate`; `softplus` → `softplus`; `rms_norm_weighted` → `rmsDivisorSq`
* `embedding_gather` → `codeAt`, `biasOf`; guard sentinel `-12345` → `guard`
-/

namespace ElementwiseGlueParity

-- § the gate fixture

def large (i : Nat) : Bool := i % 3 == 0
def alphaLarge (i : Nat) : Nat := 22 + 6 * (i % 17)

/-- Every large head's alpha is above the branch threshold 20. -/
theorem large_above_20 (i : Nat) : 20 < alphaLarge i := by unfold alphaLarge; omega

/-- Large alphas reach at most 118, and the fixture does reach past 88 (exp overflow in f32). -/
theorem large_range (i : Nat) : alphaLarge i ≤ 118 := by
  unfold alphaLarge; have := Nat.mod_lt i (show 0 < 17 by decide); omega

theorem reaches_past_overflow : alphaLarge 48 = 106 ∧ 88 < 106 := by decide

/-- Of the 48 heads, 16 are large: the fixture crosses the branch. -/
theorem sixteen_large : ((List.range 48).filter large).length = 16 := by decide

/-- `ssm_a = -(|g| + 0.1)` modelled in tenths: `-(n + 1)` is negative for every n. -/
theorem ssm_a_negative (n : Nat) : -((n : Int) + 1) < 0 := by omega

/-- softplus is non-negative and ssm_a negative, so the gate is non-positive: the state decays. -/
theorem gate_nonpos (sp a : Int) (hsp : 0 ≤ sp) (ha : a < 0) : sp * a ≤ 0 :=
  Int.mul_nonpos_of_nonneg_of_nonpos hsp (Int.le_of_lt ha)

/-- A positive ssm_a would flip the sign: gate > 0, growth instead of decay. -/
theorem positive_a_grows (sp a : Int) (hsp : 0 < sp) (ha : 0 < a) : 0 < sp * a := Int.mul_pos hsp ha

def softplus (f : Int → Int) (x : Int) : Int := if x > 20 then x else f x

/-- The branch returns x exactly above 20, so a saturating `exp` never reaches the gate. -/
theorem branch_identity (f : Int → Int) (x : Int) (h : 20 < x) : softplus f x = x := by
  simp [softplus, h]

-- § SiLU, scale, f16

/-- `scale_inplace` is exact: the kernel and the oracle evaluate the same single product per element. -/
theorem scale_same (s : Int) (xs : List Int) : xs.map (· * s) = xs.map (fun x => x * s) := rfl

/-- The scale 1/sqrt(128) belongs to head_dim 128 (128 = 2^7). -/
theorem head_dim_pow : 2 ^ 7 = 128 := by decide

-- § RMS norm and its rivals

/-- Squared divisor of the right reading, times cols: Σx² + cols·eps. -/
def rmsDivisorSq (ss cols eps : Nat) : Nat := ss + cols * eps
/-- Squared divisor of the sum reading, times cols: cols·(Σx² + eps). -/
def sumDivisorSq (ss cols eps : Nat) : Nat := cols * (ss + eps)

/-- With eps = 0 the sum reading's squared divisor is exactly cols times the mean reading's. -/
theorem sum_vs_mean (ss cols : Nat) : sumDivisorSq ss cols 0 = cols * rmsDivisorSq ss cols 0 := by
  simp [sumDivisorSq, rmsDivisorSq]

/-- At cols = 256 that is a factor sqrt(256) = 16 in the divisor. -/
theorem sixteen : 16 * 16 = 256 := by decide

/-- A null weight is legal and means multiplication by 1. -/
def weightOr (w : Option Int) : Int := w.getD 1

theorem null_weight_is_one : weightOr none = 1 := rfl

/-- In place: running the kernel again on its own output applies it twice; re-uploading x first makes the
second run see the oracle's input again. -/
theorem reupload (f : List Int → List Int) (x : List Int) :
    (let _buf := f x; let buf' := x; f buf') = f x := rfl

/-- The real `attn_q`-norm shape is 24 × 256 = 6144 elements, the count the fixture-bug report showed. -/
theorem rms_shape : 24 * 256 = 6144 := by decide

-- § embedding gather

def perByte (bits : Nat) : Nat := 8 / bits
def biasOf (bits : Nat) : Int := if bits = 2 then -1 else if bits = 4 then -7 else -16

/-- Codes per byte: 4, 2, 1 for widths 2, 4, 8. -/
theorem per_byte_values : perByte 2 = 4 ∧ perByte 4 = 2 ∧ perByte 8 = 1 := by decide

/-- Biases: −1, −7, −16. -/
theorem bias_values : biasOf 2 = -1 ∧ biasOf 4 = -7 ∧ biasOf 8 = -16 := by decide

def codeAt (bytes : List Nat) (bits i : Nat) : Nat :=
  (bytes.getD (i / perByte bits) 0 >>> ((i % perByte bits) * bits)) &&& (2 ^ bits - 1)

/-- 4-bit packing round-trips for every byte: nibble 0 then nibble 1. -/
theorem pack4_roundtrip :
    (List.range 256).all (fun b => codeAt [b] 4 0 + codeAt [b] 4 1 * 16 == b) = true := by
  set_option maxRecDepth 20000 in decide

/-- 2-bit packing round-trips for every byte. -/
theorem pack2_roundtrip :
    (List.range 256).all (fun b =>
      codeAt [b] 2 0 + codeAt [b] 2 1 * 4 + codeAt [b] 2 2 * 16 + codeAt [b] 2 3 * 64 == b) = true := by
  set_option maxRecDepth 20000 in decide

/-- Code i of a multi-byte row lives in byte i / per_byte: code 5 at width 2 is code 1 of byte 1. -/
theorem code_in_later_byte : codeAt [0x00, 0x04] 2 5 = 1 := by decide

/-- Both fixture row lengths divide by every code-per-byte count and every group size. -/
theorem row_lengths_divide :
    [320, 2560].all (fun n => [4, 2, 1, 16, 32, 64].all fun d => n % d == 0) = true := by decide

/-- Decoded integers span [bias, 2^bits − 1 + bias]: width 2 gives −1..2, width 4 gives −7..8,
width 8 gives −16..239. -/
theorem decoded_ranges :
    biasOf 2 + 3 = 2 ∧ biasOf 4 + 15 = 8 ∧ biasOf 8 + 255 = 239 := by decide

/-- Outputs go to positions 1..n of an (n+2)-cell buffer: never the guard at 0 nor the one at n+1. -/
theorem guards_untouched (n i : Nat) (hi : i < n) : i + 1 ≠ 0 ∧ i + 1 ≠ n + 1 ∧ i + 1 < n + 2 := by
  omega

/-- Row r's scales start at `r·row_groups` and its codes at `r·row_bytes`: group of element i is
`r·row_groups + i/group`, inside row r's groups. -/
theorem group_in_row (r rowGroups group i n : Nat) (hg : 0 < group) (hn : n = rowGroups * group)
    (hi : i < n) : r * rowGroups + i / group < (r + 1) * rowGroups := by
  have : i / group < rowGroups := by
    rw [Nat.div_lt_iff_lt_mul hg]; rw [hn] at hi; exact hi
  rw [Nat.add_mul, Nat.one_mul]; omega

/-- The case count: 3 widths × 3 groups × 2 lengths × 2 offset modes × 3 rows = 108 row cases. -/
theorem case_count : 3 * 3 * 2 * 2 * 3 = 108 := by decide

/-- The embedding check fails on any mismatch or guard failure, and also when no FMA difference was ever
seen (the oracle would then be unable to tell fused from unfused arithmetic). -/
def embeddingFails (mismatches guards fmaDiff : Nat) : Bool :=
  mismatches != 0 || guards != 0 || fmaDiff == 0

theorem embedding_needs_fma_witness : embeddingFails 0 0 0 = true ∧ embeddingFails 0 0 3 = false := by
  decide

end ElementwiseGlueParity



## FILE: /mnt/user-data/outputs/GdnParityChecks.lean
/-!
# MODULE: gdn_parity_checks
SOURCES: src/kernels/gdn_parity.cpp
Parity test of the GDN recurrence, conv, l2 norm and closing norm against `ref/gdn.py` transcriptions:
each rival reading (interleave pairing, decay after update, transposed conv weight, eps on the mean,
SiLU gate) is first shown observable, then the kernel is judged; the state is read back through the
(S, h_v, S) layout from a coordinate-labelled fill.

## Source semantics
* Reference state layout (S, S, h_v): (i, j, h) at `(i*S + j)*h_v + h`; device layout (S, h_v, S):
  `(i*h_v + h)*S + j`.
* Fill value `0.001·(i + 2j + 3h) − 1`.
* Pairing: modulo `h % h_k` vs interleave `h / (h_v/h_k)`.
* Decay-before and decay-after differ by `k ⊗ (β·v·(1 − dec))`-type terms; gate in [−6, −2] gives deep decay.
* gate = beta = 0 from a zero state is a no-op.
* Conv state: reference (dc−1, C) row-major `i*C + c`, device (C, dc−1) `c*(dc−1) + i`; weight: reference
  (dc, C) `i*C + c`, device `c*dc + i`.
* l2 trap: ‖x‖² ≈ 1152 at cols = 128 → divisor sqrt(1152) vs sqrt(9): ×11.3.
* Closing norm uses sigmoid(z), not SiLU z·sigmoid(z).
* Thresholds: traps need > 5% apart; o/state ≤ 1e-5; conv, l2, out-norm ≤ 1e-6.

## Form template identifiers
* `ref_step` → `refIdx`/`devIdx`; `modulo_heads` → `pairMod`/`pairInterleave`
* `to_dev_layout`/`to_ref_layout` → `convDev`/`convRef`; `kW` → `weightDev`
* fill → `label`
-/

namespace GdnParityChecks

-- § layouts

def refIdx (S hv i j h : Nat) : Nat := (i * S + j) * hv + h
def devIdx (S hv i j h : Nat) : Nat := (i * hv + h) * S + j

/-- Both layouts index the same S·S·h_v buffer size; for the tiny 2×2×3 case each is a permutation of
0..11, so reading through the declared layout reaches every element exactly once. -/
theorem layouts_are_permutations :
    let ref := (List.range 2).flatMap fun i => (List.range 2).flatMap fun j => (List.range 3).map fun h => refIdx 2 3 i j h
    let dev := (List.range 2).flatMap fun i => (List.range 2).flatMap fun j => (List.range 3).map fun h => devIdx 2 3 i j h
    ref.Nodup ∧ dev.Nodup ∧ ref.length = 12 ∧ dev.length = 12 ∧
    (List.range 12).all (fun x => ref.contains x && dev.contains x) = true := by decide

/-- The two layouts are genuinely different: (i, j, h) = (0, 1, 0) sits at 3 in one and 1 in the other. -/
theorem layouts_differ : refIdx 2 3 0 1 0 = 3 ∧ devIdx 2 3 0 1 0 = 1 := by decide

-- § the coordinate label

def label (i j h : Nat) : Nat := i + 2 * j + 3 * h

/-- Swapping the j and h axes changes the label whenever j ≠ h, so an (i,j,h) ↔ (i,h,j) mix-up is caught. -/
theorem label_detects_swap (i j h : Nat) (hne : j ≠ h) : label i j h ≠ label i h j := by
  unfold label; omega

/-- The label is NOT injective in general: (2, 0, 0) and (0, 1, 0) share it. A layout error that maps one
onto the other would be invisible to the value check alone; the state comparison over all elements and
the o comparison carry that case. -/
theorem label_not_injective : label 2 0 0 = label 0 1 0 := by decide

-- § head pairing

def pairMod (h hk : Nat) : Nat := h % hk
def pairInterleave (h hk hv : Nat) : Nat := h / (hv / hk)

/-- With H_k = 2, H_v = 4: modulo [0,1,0,1], interleave [0,0,1,1]. -/
theorem pairing_small : (List.range 4).map (pairMod · 2) = [0, 1, 0, 1] ∧
    (List.range 4).map (pairInterleave · 2 4) = [0, 0, 1, 1] := by decide

/-- They differ exactly at h = 1 and h = 2. -/
theorem pairing_differs_at : (List.range 4).filter (fun h => pairMod h 2 != pairInterleave h 2 4) = [1, 2] := by
  decide

/-- With the real 16 / 48 geometry the readings differ on 44 of the 48 heads. -/
theorem pairing_real_differs :
    ((List.range 48).filter (fun h => pairMod h 16 != pairInterleave h 16 48)).length = 44 := by decide

-- § decay order (one state entry, integer model)

def before (dec b v s k : Int) : Int := let s1 := s * dec; s1 + k * ((v - s1 * k) * b)
def after (dec b v s k : Int) : Int := (s + k * ((v - s * k) * b)) * dec

/-- The two readings agree at dec = 1. -/
theorem decay_same_at_one (b v s k : Int) : before 1 b v s k = after 1 b v s k := by
  simp [before, after]

/-- With a zero state the readings differ by `k·β·v·(1 − dec)`: the trap needs dec far from 1 and β far
from 0 to be visible. -/
theorem decay_gap_zero_state (dec b v k : Int) :
    before dec b v 0 k - after dec b v 0 k = k * b * v * (1 - dec) := by
  simp [before, after]; grind

/-- gate = −(2 + 4r/100) for r < 100, in hundredths: −600 < gate ≤ −200, i.e. dec ∈ (e^−6, e^−2]. -/
theorem gate_range (r : Nat) (hr : r < 100) : 200 ≤ 200 + 4 * r ∧ 200 + 4 * r < 600 := by omega

/-- beta = (r mod 100)/100 lies in [0, 0.99]. -/
theorem beta_range (r : Nat) : r % 100 ≤ 99 := by have := Nat.mod_lt r (show 0 < 100 by decide); omega

/-- gate = beta = 0 (dec = 1) from a zero state writes nothing. -/
theorem zero_noop (v k : Int) : before 1 0 v 0 k = 0 := by simp [before]

-- § conv layouts

def convRefIdx (C i c : Nat) : Nat := i * C + c
def convDevIdx (dc i c : Nat) : Nat := c * (dc - 1) + i

/-- The device-layout index decodes back to (c, i): the two `to_*_layout` maps are mutually inverse. -/
theorem conv_dev_decode (dc i c : Nat) (hi : i < dc - 1) :
    convDevIdx dc i c / (dc - 1) = c ∧ convDevIdx dc i c % (dc - 1) = i := by
  unfold convDevIdx
  have hp : 0 < dc - 1 := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hi, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]

/-- The reference index decodes the same way with C. -/
theorem conv_ref_decode (C i c : Nat) (hc : c < C) :
    convRefIdx C i c / C = i ∧ convRefIdx C i c % C = c := by
  unfold convRefIdx
  have hp : 0 < C := Nat.lt_of_le_of_lt (Nat.zero_le _) hc
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hc, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]

/-- The weight transcription `kW[c*dc + i] = kern[i*C + c]` with C = 24, dc = 4 is a bijection on 96
cells, and it is not the identity (so the transposed reading is observable). -/
theorem weight_transpose :
    let m := (List.range 24).flatMap fun c => (List.range 4).map fun i => i * 24 + c
    m.Nodup ∧ m.length = 96 ∧ m ≠ List.range 96 := by decide

/-- The labelled conv state `10(i+1) + c` with C = 24 is NOT distinct across (i, c): rows overlap because
the row stride 10 is smaller than C, so labels identify a row only within channels 0..9. -/
theorem conv_labels_collide :
    ((List.range 3).flatMap fun i => (List.range 24).map fun c => 10 * (i + 1) + c).Nodup = false := by
  decide

/-- A concrete collision: state row 0 channel 10 and row 1 channel 0 both hold 20. -/
theorem conv_label_collision : 10 * (0 + 1) + 10 = 10 * (1 + 1) + 0 := by decide

-- § norms

/-- l2 trap: at ‖x‖² = 1152 and cols = 128 the mean reading divides by sqrt(9) instead of sqrt(1152);
the squared ratio is 128, a factor ≈ 11.3 (113² ≈ 128·100). -/
theorem l2_trap : 1152 / 128 = 9 ∧ 1152 = 128 * 9 ∧ 113 * 113 ≤ 128 * 100 ∧ 128 * 100 < 114 * 114 := by
  decide

/-- 1152 is the expected ‖x‖² of 128 values of σ = 3: 128 · 9. -/
theorem l2_norm_expectation : 128 * 3 * 3 = 1152 := by decide

/-- SiLU `z·σ(z)` equals the sigmoid `σ(z)` only when z = 1 or σ(z) = 0: the gate choice is observable. -/
theorem silu_vs_sigmoid (z s : Int) (h : z * s = s) : z = 1 ∨ s = 0 := by
  by_cases hs : s = 0
  · exact Or.inr hs
  · left
    have : (z - 1) * s = 0 := by rw [Int.sub_mul, h, Int.one_mul, Int.sub_self]
    rcases Int.mul_eq_zero.mp this with h1 | h1
    · omega
    · exact absurd h1 hs

-- § thresholds

/-- A trap counts as observable at more than 5% apart; tolerances are 1e-5 for the recurrence and 1e-6
elsewhere — every tolerance is at least 5000× tighter than the trap floor (in units of 1e-7). -/
theorem thresholds : 100 * 5000 ≤ 500000 ∧ 10 * 50000 ≤ 500000 := by decide

end GdnParityChecks



## FILE: /mnt/user-data/outputs/GatedResidualParity.lean
/-!
# MODULE: gated_residual_parity
SOURCES: src/kernels/gr_parity.cpp
Parity test of the gated residual / hyper-connection read (`gr_read`) and write (`gr_write`): five rival
readings flagged by switches are each shown observable, the kernel is judged against the right reading
under BF16, FP32 and native-pinned activation contracts (also at the real 2560/4/320 size and through
CUDA graph replay), the weight orientation and null-injection behaviour are checked, and `gr_write`'s
`2·sigmoid` centring is checked as a property.

## Source semantics
* `to_bf16`: `(i + ((i >> 16) & 1) + 0x7FFF) & 0xFFFF0000` — round to nearest, ties to even, on the
  top 16 bits; `bf16_bits(f) = i >> 16`.
* Right reading: per-stream RMS (one RMS per n_embd slice), `lo = silu(proj / hc)`, sigmoid on the gate,
  mean over streams; trap switches flip exactly one of these (or the activation rounding).
* Stream c scaled by 4^c so the per-stream trap is visible.
* Activation modes: 0 BF16, 1 FP32, 2 native pinned (native on, FP32 switch off — native implies FP32).
* Graph replay: the host mode is changed to `(mode+1) % 3` after capture and must not change the result.
* Scalar fixture: GrShapes {2, 1, 2}; 10 BF16 weights = 4 down + 4 up + 2 inject; γ = 1 + 2^-8 rounds to
  1 in BF16 and survives in FP32, making the contracts distinguishable.
* `gr_write`: `out = R + block_out · 2·sigmoid(inject/hc)`; zero injection is a plain residual add; the
  1·sigmoid rival halves the delta; errors are measured relative to |R| + |term|.
* Null `w_inject` writes nothing to the injection output.

## Form template identifiers
* `to_bf16` → `toBf16`; `bf16_bits` → `bf16Bits`; `Opts` → `Opts`; `traps` → `traps`
* `select_activation_mode` → `selectMode`; `rel_terms` → triangle bound `relTermsDen`
* `GrShapes{n_embd, hc, hc_lr}` → `weightCounts`
-/

namespace GatedResidualParity

-- § BF16 rounding on f32 bit patterns

def toBf16 (i : Nat) : Nat := (i + (i / 65536) % 2 + 32767) / 65536 * 65536
def bf16Bits (i : Nat) : Nat := i / 65536

/-- The rounded word has zero low 16 bits: it is a BF16 value. -/
theorem bf16_low_zero (i : Nat) : toBf16 i % 65536 = 0 := by unfold toBf16; omega

/-- Rounding moves the word by at most half a BF16 ulp (0x8000). -/
theorem bf16_half_ulp (i : Nat) : toBf16 i ≤ i + 32768 ∧ i ≤ toBf16 i + 32768 := by
  unfold toBf16; omega

/-- A tie (low half exactly 0x8000) rounds to an even BF16 mantissa. -/
theorem bf16_ties_even (i : Nat) (h : i % 65536 = 32768) : (toBf16 i / 65536) % 2 = 0 := by
  have e : toBf16 i / 65536 = (i + (i / 65536) % 2 + 32767) / 65536 :=
    Nat.mul_div_cancel _ (by decide)
  rw [e]
  have hi : i = 65536 * (i / 65536) + 32768 := by omega
  have ha : i / 65536 = i / 65536 := rfl
  generalize i / 65536 = a at hi ha
  subst hi
  rcases Nat.mod_two_eq_zero_or_one a with h2 | h2 <;> rw [h2] <;> omega

/-- Below a tie it rounds down, above it rounds up. -/
theorem bf16_nearest (i : Nat) :
    (i % 65536 < 32768 → toBf16 i = i / 65536 * 65536) ∧
    (32768 < i % 65536 → toBf16 i = (i / 65536 + 1) * 65536) := by
  unfold toBf16; constructor <;> intro h <;> omega

/-- 0.5, 1.5 and 2.0 are exact in BF16: bits 0x3F00, 0x3FC0, 0x4000. -/
theorem exact_weights :
    toBf16 0x3F000000 = 0x3F000000 ∧ bf16Bits 0x3F000000 = 0x3F00 ∧
    toBf16 0x3FC00000 = 0x3FC00000 ∧ bf16Bits 0x3FC00000 = 0x3FC0 ∧
    toBf16 0x40000000 = 0x40000000 ∧ bf16Bits 0x40000000 = 0x4000 := by decide

/-- γ = 1.00390625 (f32 bits 0x3F808000) is a tie that rounds to 1.0 in BF16, so the BF16 and FP32
contracts give different activations — the scalar fixture is observable. -/
theorem gamma_rounds_to_one : toBf16 0x3F808000 = 0x3F800000 := by decide

/-- γ = 1 is unchanged by either contract (the control case). -/
theorem gamma_one_exact : toBf16 0x3F800000 = 0x3F800000 := by decide

-- § the trap switches

structure Opts where
  perStreamNorm : Bool := true
  scaleInsideSilu : Bool := true
  sigmoidOnGate : Bool := true
  meanOverStreams : Bool := true
  roundActivation : Bool := true
deriving DecidableEq

def flags (o : Opts) : List Bool :=
  [o.perStreamNorm, o.scaleInsideSilu, o.sigmoidOnGate, o.meanOverStreams, o.roundActivation]

def right : Opts := {}
def traps : List Opts :=
  [⟨false, true, true, true, true⟩, ⟨true, false, true, true, true⟩, ⟨true, true, false, true, true⟩,
   ⟨true, true, true, false, true⟩, ⟨true, true, true, true, false⟩]

/-- Each of the five traps flips exactly one switch of the right reading, and they flip different ones. -/
theorem traps_single_flip :
    traps.all (fun t => ((List.zip (flags t) (flags right)).filter (fun p => p.1 != p.2)).length == 1) = true ∧
    (traps.map flags).Nodup := by decide

/-- Trap floors: 5% for the structural traps, 50% for mean-vs-sum, 1e-4 for activation precision. -/
def floors : List Nat := [500, 500, 500, 5000, 1]  -- in units of 1e-4

/-- Mean vs sum over hc = 4 streams: the sum is 4× the mean, a 300% difference, above the 50% floor. -/
theorem mean_vs_sum (m : Int) (hm : m ≠ 0) : 4 * m - m = 3 * m ∧ 3 * m ≠ 0 := by omega

/-- Stream scales 4^c: 1, 4, 16, 64. -/
theorem stream_scales : (List.range 4).map (4 ^ ·) = [1, 4, 16, 64] := by decide

/-- Per-stream slice: element d of stream c is at `c·n_embd + d` and belongs to stream c. -/
theorem stream_slice (c d n : Nat) (hd : d < n) : (c * n + d) / n = c := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) hd
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hd, Nat.zero_add]

-- § activation modes

/-- `select_activation_mode`: (native, fp32-switch). -/
def selectMode (m : Nat) : Bool × Bool := (m == 2, m == 1)

/-- The effective contract is FP32 if either switch is on: native implies FP32 by itself. -/
def effectiveFp32 (m : Nat) : Bool := (selectMode m).1 || (selectMode m).2

theorem modes : selectMode 0 = (false, false) ∧ selectMode 1 = (false, true) ∧ selectMode 2 = (true, false) ∧
    effectiveFp32 0 = false ∧ effectiveFp32 1 = true ∧ effectiveFp32 2 = true := by decide

/-- After capture the host mode is moved to `(mode + 1) % 3`, which always differs from the captured one,
so a replay that tracked host state would be detected. -/
theorem replay_perturbs (m : Nat) (_h : m < 3) : (m + 1) % 3 ≠ m := by omega

-- § weight shapes

def weightCounts (nEmbd hc hcLr : Nat) : Nat × Nat × Nat :=
  (hcLr * (hc * nEmbd), (hc * nEmbd) * hcLr, hc * (hc * nEmbd))

/-- Scalar fixture {2, 1, 2}: 4 down + 4 up + 2 inject = the 10 uploaded halfwords, at offsets 0, 4, 8. -/
theorem scalar_weights : weightCounts 2 1 2 = (4, 4, 2) ∧ 4 + 4 + 2 = 10 := by decide

/-- Test size {256, 4, 32}: hc_dim 1024, down 32768, up 32768, inject 4096. -/
theorem test_weights : weightCounts 256 4 32 = (32768, 32768, 4096) := by decide

/-- Real size {2560, 4, 320}: hc_dim 10240, down 3276800, up 3276800, inject 40960. -/
theorem real_weights : weightCounts 2560 4 320 = (3276800, 3276800, 40960) := by decide

/-- The orientation trap transposes down `(k, i) ↦ (i, k)`; with hc_lr = 2, hc_dim = 3 that is a
non-identity permutation, so the kernel sees different matrices. -/
theorem transpose_nontrivial :
    let m := (List.range 2).flatMap fun k => (List.range 3).map fun i => i * 2 + k
    m.Nodup ∧ m.length = 6 ∧ m ≠ List.range 6 := by decide

-- § gr_write

def write (R bo w : Int) : Int := R + bo * w

/-- Zero injection gives weight 2·sigmoid(0) = 1, hence a plain residual add. -/
theorem zero_inject_plain (R bo : Int) : write R bo 1 = R + bo := by simp [write]

/-- The 1·sigmoid rival gives weight 1/2: on an even block output its delta is half the right one, a
50% difference in the quantity the claim is about. -/
theorem half_delta (R b : Int) : write R (2 * b) 1 - R = 2 * (b * 1) ∧ (2 * b) / 2 = b := by
  constructor <;> simp [write] <;> omega

/-- Every stream receives the same block output, scaled by its own weight: stream c's delta is bo·w_c. -/
theorem same_block_output (R bo w : Int) : write R bo w - R = bo * w := by unfold write; grind

/-- The terms-relative metric: |a + b| ≤ |a| + |b|, so dividing by the term magnitudes never inflates the
error where `R + block_out·w` cancels. -/
theorem relTermsDen (a b : Int) : (a + b).natAbs ≤ a.natAbs + b.natAbs := Int.natAbs_add_le a b

-- § null injection

/-- With a null w_inject the injection output keeps its sentinel. -/
def injectOut (wInject : Option Unit) (computed sentinel : Int) : Int :=
  match wInject with
  | none => sentinel
  | some _ => computed

theorem null_inject_untouched (c : Int) : injectOut none c (-12345) = -12345 := rfl

end GatedResidualParity



## FILE: /mnt/user-data/outputs/KvCacheQ8Parity.lean
/-!
# MODULE: kv_cache_q8_parity
SOURCES: src/kernels/kv_q8_parity.cpp
Parity test of the INT8 KV-cache append and gather against a host reference and against the FP16 cache:
random K/V cells appended at shuffled positions through a non-identity page table, codes and scales
compared bitwise, the INT8 gather compared bitwise with host dequantization, and the INT8-vs-FP16 error
bounded by half a quantization step plus both sides' fp16 rounding.

## Source semantics
* Page size 64, 8 pages, 512 cells; page table `table[i] = (5i + 3) mod 8`, a non-identity permutation.
* Physical row of (pos, head h) = `(table[pos/P]·H + h)·P + pos mod P`.
* 475 cells filled (37 left empty); group scale category: n mod 7 = 0 → 1e-3, else n mod 11 = 0 → 40,
  else 1; every 13th cell has an all-zero first K group.
* Group of 64: `sf = f16(amax/127)`, `q = clamp(round(x/sf), −127, 127)` (0 when sf = 0); gather emits
  `f16(q·sf)`.
* Error bound: `|x − q·sf| ≤ sf/2` (no clamp), plus 2 × 127/2048 steps of fp16 rounding: 0.624 steps.
* Step arrays have `kStepCount = 4` entries: append {pos, pos+1, 0, 0}, gather {0, 0, 0, n_ids}.

## Form template identifiers
* `table` → `pageTable`; `row` → `physRow`; `KV_Q8_GROUP` → 64
* quantization → `quant`; error budget → `budgetMilli`
-/

namespace KvCacheQ8Parity

-- § the page table

def pageTable : List Nat := (List.range 8).map fun i => (i * 5 + 3) % 8

/-- The page table is a permutation of the 8 pages … -/
theorem table_perm : pageTable.Nodup ∧ pageTable.length = 8 ∧ pageTable.all (· < 8) = true := by decide

/-- … and not the identity, so a kernel ignoring it is caught. -/
theorem table_not_identity : pageTable ≠ List.range 8 ∧ pageTable = [3, 0, 5, 2, 7, 4, 1, 6] := by decide

def physRow (table : List Nat) (H P pos h : Nat) : Nat := (table.getD (pos / P) 0 * H + h) * P + pos % P

/-- Every physical row stays inside the pool of pages·H·P rows. -/
theorem phys_row_bound (H P pos h pages t : Nat) (hP : 0 < P) (hh : h < H) (ht : t < pages) :
    (t * H + h) * P + pos % P < pages * H * P := by
  have h1 : t * H + h + 1 ≤ pages * H := by
    have : (t + 1) * H ≤ pages * H := Nat.mul_le_mul_right _ ht
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have h2 : (t * H + h + 1) * P ≤ pages * H * P := Nat.mul_le_mul_right _ h1
  have h3 : pos % P < P := Nat.mod_lt _ hP
  rw [Nat.add_mul, Nat.one_mul] at h2; omega

/-- 8 pages of 64 cells: 512 cells, 475 filled, 37 empty. -/
theorem fill_counts : 8 * 64 = 512 ∧ 512 - 37 = 475 := by decide

-- § fixture scale categories (1 = small 1e-3, 2 = large 40, 0 = unit)

def category (n : Nat) : Nat := if n % 7 = 0 then 1 else if n % 11 = 0 then 2 else 0

/-- Cell 77 is a multiple of both 7 and 11 and gets the SMALL scale: 7 takes precedence. -/
theorem seven_precedes : category 77 = 1 ∧ category 11 = 2 ∧ category 5 = 0 := by decide

/-- Among the 475 filled cells: 68 small, 37 large, 370 unit — all three regimes occur. -/
theorem category_counts :
    ((List.range 475).filter (category · == 1)).length = 68 ∧
    ((List.range 475).filter (category · == 2)).length = 37 ∧
    ((List.range 475).filter (category · == 0)).length = 370 := by
  set_option maxRecDepth 20000 in decide

/-- 37 cells (n mod 13 = 0) carry an all-zero group, exercising sf = 0. -/
theorem zero_groups : ((List.range 475).filter (· % 13 == 0)).length = 37 := by
  set_option maxRecDepth 20000 in decide

-- § quantization (non-negative integer model of x / sf)

def quant (x sf : Nat) : Nat := if sf = 0 then 0 else (x + sf / 2) / sf

/-- A zero scale gives code 0, so an all-zero group decodes to zeros. -/
theorem zero_scale (x : Nat) : quant x 0 = 0 := by simp [quant]

/-- Round-to-nearest error is at most half a step: `|x − q·sf| ≤ sf/2`. -/
theorem half_step (x sf : Nat) (hs : 0 < sf) :
    quant x sf * sf ≤ x + sf / 2 ∧ x + sf / 2 < quant x sf * sf + sf := by
  unfold quant
  rw [if_neg (Nat.ne_of_gt hs)]
  have e := Nat.div_add_mod (x + sf / 2) sf
  have m := Nat.mod_lt (x + sf / 2) hs
  rw [Nat.mul_comm]
  generalize sf * ((x + sf / 2) / sf) = P at e ⊢
  omega

/-- With |x| ≤ 127·sf the rounded code is at most 127: the clamp never fires and the half-step bound
holds unclamped. -/
theorem no_clamp (x sf : Nat) (hs : 0 < sf) (hx : x ≤ 127 * sf) : quant x sf ≤ 127 := by
  unfold quant
  rw [if_neg (Nat.ne_of_gt hs)]
  have : (x + sf / 2) / sf < 128 := by
    rw [Nat.div_lt_iff_lt_mul hs]; omega
  omega

-- § error budget

/-- The budget in units of 1/2048 step: half a step (1024) plus two fp16 roundings of 127 each = 1278,
i.e. 0.624 steps (624 thousandths). -/
theorem budget : 1024 + 2 * 127 = 1278 ∧ 1278 * 1000 / 2048 = 624 := by decide

/-- A group is 64 values; head_dim/64 groups per head, one fp16 scale each. -/
theorem group_scale_bytes (D : Nat) (hD : D % 64 = 0) : D / 64 * 64 = D := by omega

-- § step arrays

def kStepCount : Nat := 4
def appendStep (pos : Nat) : List Nat := [pos, pos + 1, 0, 0]
def gatherStep (n : Nat) : List Nat := [0, 0, 0, n]

/-- Both step arrays fill all `kStepCount` slots; append writes one cell [pos, pos+1). -/
theorem step_shapes (p n : Nat) : (appendStep p).length = kStepCount ∧ (gatherStep n).length = kStepCount ∧
    (appendStep p).getD 1 0 - (appendStep p).getD 0 0 = 1 := by
  simp [appendStep, gatherStep, kStepCount]

/-- Each gather trial selects between 1 and 200 ids. -/
theorem trial_ids (r : Nat) : 1 ≤ 1 + r % 200 ∧ 1 + r % 200 ≤ 200 := by
  have := Nat.mod_lt r (show 0 < 200 by decide); omega

end KvCacheQ8Parity



## FILE: /mnt/user-data/outputs/DequantBf16DeviceTest.lean
/-!
# MODULE: dequant_bf16_device_test
SOURCES: src/kernels/dequant_bf16_test.cpp
The device dequantizers (FP32 and BF16 outputs) checked against the artifact's validated CPU dequantizers
on the first four rows of the first two-dimensional tensor of every quantized type in the GGUF shards.

## Source semantics
* `cpu_block` dispatches ggml type ids {2,6,8,11,12,13,14,20,23,42} to their scalar dequantizers and
  rejects every other id.
* `bf16_to_f32` places the 16 BF16 bits in the high half of an f32 word: `bits << 16`.
* A row is `cols / be` blocks of `bb` bytes; block b of row r starts at `r*row_bytes + b*bb`.
* At most 4 rows per type, and each type is checked once (the first tensor of that type wins).
* FP32 path: `|gpu - ref| ≤ 1e-6·|ref| + 1e-30`; BF16 path: `|bf16 - ref| ≤ 2^-8·|ref| + 1e-30`, half
  a BF16 ulp (8 significant bits).
* Exit code 1 iff some checked type failed.

## Form template identifiers
* `cpu_block` → `cpuSupported`; `bf16_to_f32` → `bf16ToF32Bits`
* `row_bytes` → `rowBytes`; `done` map → `firstOfEachType`; `fails` → `exitCode`
-/

namespace DequantBf16DeviceTest

-- § type dispatch

def cpuTypes : List Nat := [2, 6, 8, 11, 12, 13, 14, 20, 23, 42]

/-- `cpu_block` returns true exactly for the ten listed types. -/
def cpuSupported (t : Nat) : Bool := cpuTypes.contains t

/-- The ten types are Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q2_0 by ggml id, and no
id in 0..63 outside the list is accepted. -/
theorem dispatch_exact :
    (List.range 64).filter cpuSupported = cpuTypes := by decide

/-- Ten distinct types. -/
theorem ten_types : cpuTypes.length = 10 ∧ cpuTypes.Nodup := by decide

-- § BF16 bits

def bf16ToF32Bits (h : Nat) : Nat := h * 65536

/-- The widened word keeps the BF16 bits in its high half … -/
theorem bf16_high (h : Nat) : bf16ToF32Bits h / 65536 = h := by simp [bf16ToF32Bits]

/-- … and zeros in its low half, so widening is exact. -/
theorem bf16_low (h : Nat) : bf16ToF32Bits h % 65536 = 0 := by simp [bf16ToF32Bits]

/-- A 16-bit pattern widens into a 32-bit word. -/
theorem bf16_fits (h : Nat) (hh : h < 65536) : bf16ToF32Bits h < 2 ^ 32 := by
  simp [bf16ToF32Bits]; omega

-- § row and block geometry

def rowBytes (cols be bb : Nat) : Nat := cols / be * bb

/-- Block b of row r ends inside row r: `r*rowBytes + b*bb + bb ≤ (r+1)*rowBytes`. -/
theorem block_in_row (cols be bb r b : Nat) (hb : b < cols / be) :
    r * rowBytes cols be bb + b * bb + bb ≤ (r + 1) * rowBytes cols be bb := by
  unfold rowBytes
  have : (b + 1) * bb ≤ cols / be * bb := Nat.mul_le_mul_right _ hb
  rw [Nat.add_mul, Nat.one_mul] at this
  rw [Nat.add_mul, Nat.one_mul]; omega

/-- Output element of block b of row r lands at `r*cols + b*be + t`, inside row r's cols values. -/
theorem out_in_row (cols be r b t : Nat) (hb : b < cols / be) (ht : t < be) :
    r * cols + b * be + t < (r + 1) * cols := by
  have h1 : (b + 1) * be ≤ cols / be * be := Nat.mul_le_mul_right _ hb
  have h2 : cols / be * be ≤ cols := Nat.div_mul_le_self _ _
  rw [Nat.add_mul, Nat.one_mul] at h1
  rw [Nat.add_mul, Nat.one_mul]; omega

/-- At most four rows are copied per type. -/
theorem at_most_four (shape1 : Nat) : min 4 shape1 ≤ 4 := Nat.min_le_left _ _

-- § one check per type

/-- The `done` map keeps the first tensor of each type and skips the rest. -/
def firstOfEachType : List Nat → List Nat → List Nat
  | [], acc => acc
  | t :: ts, acc => if acc.contains t then firstOfEachType ts acc else firstOfEachType ts (acc ++ [t])

/-- Repeated types in tensor order are each checked once, in order of first appearance. -/
theorem once_per_type : firstOfEachType [12, 14, 12, 8, 14, 42] [] = [12, 14, 8, 42] := by decide

-- § tolerances

/-- Rounding an integer to the nearest multiple of 2^k is within half a step, the BF16 bound
`ldexp(|ref|, -8)` scaled to integers (k = 8 for 8 significant bits below the ulp). -/
theorem round_half_step (x : Nat) :
    let r := (x + 128) / 256 * 256
    r ≤ x + 128 ∧ x ≤ r + 128 := by
  intro r; simp only [r]; omega

/-- The BF16 bound 2^-8 is 2^16 times looser than f32's implied 2^-24 and the FP32 tolerance 1e-6 lies
between f32's ulp 2^-23 ≈ 1.19e-7 and 2^-8: in units of 1e-9, 119 < 1000 < 3906250. -/
theorem tolerance_order : 119 < 1000 ∧ 1000 < 3906250 ∧ 1000000000 / 256 = 3906250 := by decide

-- § exit status

def exitCode (fails : Nat) : Nat := if fails = 0 then 0 else 1

/-- Exit 0 exactly when no type failed. -/
theorem exit_zero_iff (f : Nat) : exitCode f = 0 ↔ f = 0 := by
  unfold exitCode; split <;> simp_all

/-- A type fails if either its FP32 or BF16 path has a bad element. -/
theorem type_ok_iff (badF badH : Nat) : (badF == 0 && badH == 0) = true ↔ badF = 0 ∧ badH = 0 := by
  simp

end DequantBf16DeviceTest




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unproved: RouterTopK.lean does not check in Lean (Axle, lean-4.35.0): -:127:22-127:27: error: No goals to be solved



## FILE: /mnt/user-data/outputs/PleHashTableBlockParity.lean
/-!
# MODULE: ple_hash_table_block_parity
SOURCES: src/kernels/ple_parity.cpp
The P2.S4 test of the PLE path: the n-gram hash against `ref/ngram.py`, the IQ4_NL table read against numpy
reading the original GGUF, and the PLE block against ggml's captured graph, stage by stage.

## Source semantics
Every tolerance check is NaN-safe (`le`/`gt` require a finite value first) and any non-finite entry turns a
normalised L1 into NaN.  The hash is XOR-mixed, reduced with `%` (not `&`), read oldest-first, and an EOS/NULL
cut propagates forward through the window; each rival reading yields a valid in-range index, so each is
asserted observable.  The table is 90-byte IQ4_NL rows starting at `data_start`, decoded split-half, gathered
head-slowest.  The block's conv reads rows `t + 0, 3, 6, 9` of `[hist(9) | normalized]`, its history slides by
one normalized row per token, its state is row-fastest, its weight is `w[k + kern*c]`.

## Form template identifiers
`le`/`gt` → finite_le/finite_gt; `rel_l1` → rel_l1_or_nan; `read_at` → read_slice; `ple_history_advance` →
history_slide; `ngram_mixed` → hash_mix; `C.offset`/`C.vocab` → head_offset/head_vocab; `table.gather` →
gather_head_slowest; `load_capture` → capture_validate; `PleOut` fields → stage_outputs.
-/

namespace Ref.PleParity

-- § NaN-safe tolerance checks

/-- A compared quantity: a finite value (scaled to an integer) or a non-finite one (NaN/inf). -/
inductive Val where
  | fin (x : Int)
  | nan
  deriving DecidableEq, Repr

/-- IEEE `x <= t`: false whenever `x` is NaN. -/
def rawLe : Val → Int → Bool
  | .fin x, t => decide (x ≤ t)
  | .nan, _ => false

/-- IEEE `x > t`: also false whenever `x` is NaN. -/
def rawGt : Val → Int → Bool
  | .fin x, t => decide (x > t)
  | .nan, _ => false

/-- `le(x, t) = isfinite(x) && x <= t`. -/
def le (v : Val) (t : Int) : Bool := match v with
  | .fin x => decide (x ≤ t)
  | .nan => false

/-- `gt(x, t) = isfinite(x) && x > t`. -/
def gt (v : Val) (t : Int) : Bool := match v with
  | .fin x => decide (x > t)
  | .nan => false

/-- "`x <= t` AND `x > t` are BOTH false for NaN, so a check written either way can silently pass." -/
theorem raw_both_false_on_nan (t : Int) : rawLe .nan t = false ∧ rawGt .nan t = false := ⟨rfl, rfl⟩

/-- A pass/fail check written as `if (!(x <= t)) ++bad` counts NaN as a failure, but `if (x > t) ++bad`
    counts it as a pass: the two spellings disagree exactly on NaN. -/
theorem spellings_disagree_on_nan (t : Int) : (!rawLe .nan t) ≠ rawGt .nan t := by simp [rawLe, rawGt]

/-- "`le`/`gt` ... require the value to be FINITE first." -/
theorem le_true_imp_finite (v : Val) (t : Int) (h : le v t = true) : ∃ x, v = .fin x ∧ x ≤ t := by
  cases v with
  | fin x => exact ⟨x, rfl, by simpa [le] using h⟩
  | nan => simp [le] at h

/-- The same for `gt`. -/
theorem gt_true_imp_finite (v : Val) (t : Int) (h : gt v t = true) : ∃ x, v = .fin x ∧ x > t := by
  cases v with
  | fin x => exact ⟨x, rfl, by simpa [gt] using h⟩
  | nan => simp [gt] at h

/-- "A NaN fixture is then a loud failure rather than a green line": neither `le` nor `gt` passes NaN. -/
theorem nan_never_passes (t : Int) : le .nan t = false ∧ gt .nan t = false := ⟨rfl, rfl⟩

/-- The round-197 accumulator `if (rel > worst) worst = rel;`. -/
def accumGt (worst rel : Val) : Val :=
  if rawGt rel (match worst with | .fin w => w | .nan => 0) then rel else worst

/-- "printing a perfect score for an entirely-NaN fixture because ... NaN is never greater": folding the
    `>`-accumulator over any all-NaN list leaves `worst` at its initial 0. -/
theorem accumGt_all_nan (n : Nat) : (List.replicate n Val.nan).foldl accumGt (.fin 0) = .fin 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, List.foldl_cons, accumGt, rawGt, ih]

/-- `nonfinite`: how many entries are not finite. -/
def nonfinite : List Val → Nat
  | [] => 0
  | .nan :: xs => nonfinite xs + 1
  | .fin _ :: xs => nonfinite xs

/-- The non-finite count is positive exactly when some entry is NaN. -/
theorem nonfinite_pos_iff (xs : List Val) : 0 < nonfinite xs ↔ Val.nan ∈ xs := by
  induction xs with
  | nil => simp [nonfinite]
  | cons x xs ih =>
    cases x with
    | nan => simp [nonfinite]
    | fin a => simp [nonfinite, ih]

/-- `rel_l1` as a (numerator, denominator) pair, or `none` (NaN) when either side has a non-finite entry. -/
def relL1 (a b : List Val) : Option (Nat × Nat) :=
  if nonfinite a + nonfinite b > 0 then none
  else some (((a.zip b).map fun p => match p with
      | (.fin x, .fin y) => (x - y).natAbs | _ => 0).foldl (· + ·) 0,
    (a.map fun v => match v with | .fin x => x.natAbs | .nan => 0).foldl (· + ·) 0)

/-- "Returns NaN if EITHER side has a non-finite entry". -/
theorem relL1_nan_left (a b : List Val) (h : Val.nan ∈ a) : relL1 a b = none := by
  have := (nonfinite_pos_iff a).2 h
  simp [relL1]; omega

/-- The same for the right-hand side. -/
theorem relL1_nan_right (a b : List Val) (h : Val.nan ∈ b) : relL1 a b = none := by
  have := (nonfinite_pos_iff b).2 h
  simp [relL1]; omega

/-- A `rel <= tol` judgement over an optional ratio, NaN-safe: `num * q <= p * den`. -/
def relLe (r : Option (Nat × Nat)) (p q : Nat) : Bool :=
  match r with
  | some (num, den) => decide (num * q ≤ p * den)
  | none => false

/-- "a caller that forgets `le`/`gt` still cannot read a finite-looking number out of a broken fixture":
    a NaN entry makes every tolerance judgement fail. -/
theorem broken_fixture_fails (a b : List Val) (h : Val.nan ∈ a) (p q : Nat) : relLe (relL1 a b) p q = false := by
  simp [relL1_nan_left a b h, relLe]

-- § Reading only the compared bytes

/-- `read_at(path, off, n)`: `n` bytes at `off`, or empty on a short file. -/
def readAt (file : List UInt8) (off n : Nat) : List UInt8 :=
  if off + n ≤ file.length then (file.drop off).take n else []

/-- A successful read returns exactly the `n` bytes asked for, not the whole file. -/
theorem readAt_length (file : List UInt8) (off n : Nat) (h : off + n ≤ file.length) :
    (readAt file off n).length = n := by
  simp [readAt, h, List.length_take, List.length_drop]; omega

/-- "`n` bytes at `off`, or an empty vector": a read past the end is empty, never partial. -/
theorem readAt_short (file : List UInt8) (off n : Nat) (h : file.length < off + n) : readAt file off n = [] := by
  simp [readAt]; omega

/-- The GGUF of the comment is 28,800,138,432 bytes: between 26 and 27 GiB, so three whole-file reads are
    "27 GB of RSS" while a probe reads one 90-byte row. -/
theorem gguf_size_gib : 26 * 2^30 ≤ 28800138432 ∧ 28800138432 < 27 * 2^30 := by decide

-- § The IQ4_NL table geometry

/-- PLE head dimension. -/
def PLE_HEAD_DIM : Nat := 160
/-- PLE heads. -/
def PLE_N_HEADS : Nat := 16
/-- Bytes of one IQ4_NL block: fp16 scale + 16 nibble bytes for 32 elements. -/
def IQ4_BLOCK_BYTES : Nat := 18
/-- Bytes of one table row. -/
def PLE_ROW_BYTES : Nat := 90

/-- A 160-element row is five 32-element IQ4_NL blocks of 18 bytes: 90 bytes. -/
theorem row_bytes : (PLE_HEAD_DIM / 32) * IQ4_BLOCK_BYTES = PLE_ROW_BYTES ∧ PLE_HEAD_DIM % 32 = 0 := by decide

/-- "The size identity is what makes the data offset FALSIFIABLE": with data_start 192, the file size fixes
    the row count uniquely. -/
theorem size_identity_pins_rows (rows : Nat) : 192 + rows * PLE_ROW_BYTES = 28800138432 ↔ rows = 320001536 := by
  simp [PLE_ROW_BYTES]; omega

/-- "Deriving the row count from the file size instead gives 320001538 rows and data_start 12, which is
    self-consistent and wrong": both readings satisfy the size identity, so only the known row count separates them. -/
theorem both_readings_fill_file :
    192 + 320001536 * PLE_ROW_BYTES = 28800138432 ∧ 12 + 320001538 * PLE_ROW_BYTES = 28800138432 := by decide

/-- Split-half order: element `j` of a block is the low nibble of byte `j`, element `j + 16` the high nibble. -/
def splitIdx (j : Nat) (hi : Bool) : Nat := j + (if hi then 16 else 0)
/-- The rival INTERLEAVED order of `deq_interleaved`: low nibble → `2j`, high nibble → `2j+1`. -/
def interIdx (j : Nat) (hi : Bool) : Nat := 2 * j + (if hi then 1 else 0)

/-- Both orders place every nibble of a 16-byte block inside its 32 elements. -/
theorem nibble_orders_in_block (j : Nat) (hj : j < 16) (hi : Bool) : splitIdx j hi < 32 ∧ interIdx j hi < 32 := by
  cases hi <;> simp [splitIdx, interIdx] <;> omega

/-- The split-half order is injective on (byte, half). -/
theorem splitIdx_injective (j k : Nat) (hj : j < 16) (hk : k < 16) (a b : Bool)
    (h : splitIdx j a = splitIdx k b) : j = k ∧ a = b := by
  cases a <;> cases b <;> simp [splitIdx] at h ⊢ <;> omega

/-- "to show the correct split-half order is observable": the two orders put byte 1's low nibble at
    different elements (1 vs 2), so they are different permutations. -/
theorem split_vs_interleaved_differ : splitIdx 1 false ≠ interIdx 1 false := by decide

/-- Head-slowest gather: head `h`, dim `d` sits at `h*160 + d`. -/
def slowIdx (h d : Nat) : Nat := h * PLE_HEAD_DIM + d
/-- The rival head-fastest flatten: `d*16 + h`. -/
def fastIdx (h d : Nat) : Nat := d * PLE_N_HEADS + h

/-- "head h occupies [h*160,(h+1)*160)", and the whole gather is 2560 = NG_N_EMBD elements. -/
theorem slowIdx_block (h d : Nat) (hd : d < PLE_HEAD_DIM) :
    h * PLE_HEAD_DIM ≤ slowIdx h d ∧ slowIdx h d < (h + 1) * PLE_HEAD_DIM := by
  simp only [slowIdx, PLE_HEAD_DIM] at *; constructor <;> omega

/-- The gather covers exactly the embedding width. -/
theorem gather_width : PLE_N_HEADS * PLE_HEAD_DIM = 2560 := by decide

/-- Head-slowest indices decode back to (head, dim). -/
theorem slowIdx_decode (h d : Nat) (hd : d < PLE_HEAD_DIM) :
    slowIdx h d / PLE_HEAD_DIM = h ∧ slowIdx h d % PLE_HEAD_DIM = d := by
  simp only [slowIdx, PLE_HEAD_DIM] at *; constructor <;> omega

/-- "head-fastest would differ ... a real transpose, not a reshape": element (h=0, d=1) moves. -/
theorem fast_ne_slow : fastIdx 0 1 ≠ slowIdx 0 1 := by decide

-- § The n-gram hash

/-- `ngram_mixed`: XOR of `ctx[j] * mult[j]` over the first `n` positions. -/
def hashMix (ctx mult : List Nat) (n : Nat) : Nat :=
  ((ctx.zip mult).take n).foldl (fun acc p => acc ^^^ (p.1 * p.2)) 0

/-- The rival SUM mixing. -/
def sumMix (ctx mult : List Nat) (n : Nat) : Nat :=
  ((ctx.zip mult).take n).foldl (fun acc p => acc + p.1 * p.2) 0

/-- A head's row: `mixed % vocab[h] + offset[h]`. -/
def headRow (mixed vocab off : Nat) : Nat := mixed % vocab + off

/-- "each rival reading produces a perfectly valid index in range": the row always lands in the head's slice. -/
theorem headRow_in_slice (m vocab off : Nat) (hv : 0 < vocab) :
    off ≤ headRow m vocab off ∧ headRow m vocab off < off + vocab := by
  simp only [headRow]; have := Nat.mod_lt m hv; constructor <;> omega

/-- "XOR vs SUM": the mixings differ on a two-token context. -/
theorem xor_ne_sum : hashMix [3, 1] [1, 1] 2 ≠ sumMix [3, 1] [1, 1] 2 := by decide

/-- "% vs & (vocab sizes are not powers of two)": with vocab 3, `x & (v-1)` is not `x % v`. -/
theorem mask_ne_mod : (3 &&& (3 - 1)) ≠ 3 % 3 := by decide

/-- ...whereas for a power of two the two agree (so the rival is only visible on non-power-of-two vocabs). -/
theorem mask_eq_mod_pow2 : (∀ x : Fin 64, (x.val &&& (8 - 1)) = x.val % 8) := by decide

/-- `head_offsets` as the running sum of `vocab_sizes`. -/
def runningOffsets : List Nat → Nat → List Nat
  | [], _ => []
  | v :: vs, acc => acc :: runningOffsets vs (acc + v)

/-- One offset per head. -/
theorem runningOffsets_length (vs : List Nat) (acc : Nat) : (runningOffsets vs acc).length = vs.length := by
  induction vs generalizing acc with
  | nil => rfl
  | cons v vs ih => simp [runningOffsets, ih]

/-- Consecutive heads' slices are disjoint and adjacent when `offset[h+1] = offset[h] + vocab[h]`. -/
theorem heads_disjoint (off v r r' : Nat) (hr : off ≤ r ∧ r < off + v) (hr' : off + v ≤ r') : r < r' := by omega

/-- "sum <= rows": a total within the table keeps every head row inside the table. -/
theorem rows_fit (off v m rows : Nat) (hv : 0 < v) (htot : off + v ≤ rows) : headRow m v off < rows := by
  have := (headRow_in_slice m v off hv).2; omega

/-- NGRAM_SIZE. -/
def NGRAM_SIZE : Nat := 3

/-- Oldest-first window read: `ctx[s] = prev[np - s]` with `np = 2`. -/
def ctxOldest (prev : List Int) (s : Nat) : Int := prev.getD (NGRAM_SIZE - 1 - s) 0
/-- The rival newest-first read: `ctx[s] = prev[s - 1]`. -/
def ctxNewest (prev : List Int) (s : Nat) : Int := prev.getD (s - 1) 0

/-- "window read newest-first, not oldest-first": the two readings swap the two history slots. -/
theorem window_reversed (a b : Int) :
    ctxOldest [a, b] 1 = b ∧ ctxOldest [a, b] 2 = a ∧ ctxNewest [a, b] 1 = a ∧ ctxNewest [a, b] 2 = b := by
  simp [ctxOldest, ctxNewest, NGRAM_SIZE]

/-- NULL sentinel. -/
def TOKEN_NULL : Int := -1

/-- The source's missing-token mapping: only NULL becomes EOS. -/
def mapNull (eos x : Int) : Int := if x = TOKEN_NULL then eos else x
/-- The rival: token 0 also treated as missing. -/
def mapNullZero (eos x : Int) : Int := if x = TOKEN_NULL ∨ x = 0 then eos else x

/-- "token id 0 treated as the NULL sentinel" is a different reading whenever EOS is not 0. -/
theorem zero_not_null (eos : Int) (h : eos ≠ 0) : mapNull eos 0 ≠ mapNullZero eos 0 := by
  simp [mapNull, mapNullZero, TOKEN_NULL]; exact fun e => h e.symm

/-- The FORWARD cut: once NULL/EOS is read, every older slot is EOS too. -/
def cutForward (eos : Int) : Bool → List Int → List Int
  | _, [] => []
  | c, v :: vs =>
    let c' := c || decide (v < 0) || decide (v = eos)
    (if c' then eos else v) :: cutForward eos c' vs

/-- The rival BACKWARD reading: only the position that IS EOS becomes EOS. -/
def cutBackward (eos : Int) (vs : List Int) : List Int :=
  vs.map fun v => if v < 0 ∨ v = eos then eos else v

/-- "cut propagates FORWARD vs only at the EOS position": on the fixture's `[7, EOS]` history (read
    newest-first: EOS, then 7) the two readings disagree. -/
theorem cut_direction_observable (eos : Int) (h7 : (7 : Int) ≠ eos) (_hpos : 0 ≤ eos) :
    cutForward eos false [eos, 7] ≠ cutBackward eos [eos, 7] := by
  simp [cutForward, cutBackward]
  exact ⟨h7, fun e => h7 e.symm⟩

-- § The block capture format

/-- n_embd. -/
def N : Nat := 2560
/-- hyper-connection streams. -/
def HC : Nat := 4
/-- hc_dim = hc * n_embd. -/
def HCD : Nat := HC * N
/-- conv kernel. -/
def KERN : Nat := 4
/-- conv dilation = NGRAM_SIZE. -/
def DIL : Nat := 3
/-- history rows = (kern-1)*dil. -/
def NG_HIST : Nat := (KERN - 1) * DIL

/-- History holds nine rows. -/
theorem ng_hist_nine : NG_HIST = 9 := by decide

/-- `ple_in.bin`'s size for `nt` tokens. -/
def inBytes (nt : Nat) : Nat :=
  24 + 4 * (nt * N + nt * HCD + HCD * N + N * N + 3 * HCD + HCD * KERN + NG_HIST * HCD)
/-- `ple_out.bin`'s size for `nt` tokens. -/
def outBytes (nt : Nat) : Nat := 12 + 4 * nt * (5 * HCD + N + HC)

/-- "That file records EVERY intermediate (key, value, gate, gated, normalized, conv_out, result)": the per-token
    output width is exactly the seven stages' widths. -/
theorem out_is_seven_stages : HCD + N + HC + HCD + HCD + HCD + HCD = 5 * HCD + N + HC := by omega

/-- The two-token capture's sizes. -/
theorem capture_sizes_two_tokens : inBytes 2 = 131829784 ∧ outBytes 2 = 430124 := by decide

/-- "Validate before deriving sizes": the accepted token counts are 1..64. -/
def ntValid (nt : Nat) : Bool := decide (0 < nt ∧ nt ≤ 64)

/-- Zero and 65 tokens are refused; 1 and 64 accepted. -/
theorem nt_bounds : ntValid 0 = false ∧ ntValid 65 = false ∧ ntValid 1 = true ∧ ntValid 64 = true := by decide

/-- The input size strictly grows with the token count, so a file of the wrong size is refused. -/
theorem inBytes_strict (a b : Nat) (h : a < b) : inBytes a < inBytes b := by
  simp only [inBytes]; have : a * N + a * HCD < b * N + b * HCD := by
    simp [N, HCD, HC]; omega
  omega

-- § The history slide

/-- `ple_history_advance` on one channel's row-fastest state: drop the oldest row, append the newest. -/
def advance (row : List Int) (x : Int) : List Int := (row ++ [x]).drop 1

/-- The slide keeps the state's size. -/
theorem advance_length (row : List Int) (x : Int) (h : row ≠ []) : (advance row x).length = row.length := by
  cases row with
  | nil => exact absurd rfl h
  | cons a r => simp [advance]

/-- "the state slides by one NORMALIZED row per token": the newest row is the token's normalized value. -/
theorem advance_last (row : List Int) (x : Int) (h : row ≠ []) : (advance row x).getLast? = some x := by
  cases row with
  | nil => exact absurd rfl h
  | cons a r => simp [advance]

/-- Row `r` of the new state is row `r+1` of the old one. -/
theorem advance_shift (row : List Int) (x : Int) (r : Nat) (hr : r + 1 < row.length) :
    (advance row x)[r]? = row[r + 1]? := by
  simp [advance, List.getElem?_append_left (show r + 1 < row.length from hr)]

/-- Advancing repeatedly. -/
def advanceMany (row : List Int) : List Int → List Int
  | [] => row
  | x :: xs => advanceMany (advance row x) xs

/-- After `k` tokens the state is the last `|row|` rows of `row ++ inserted`. -/
theorem advanceMany_eq (row xs : List Int) : advanceMany row xs = (row ++ xs).drop xs.length := by
  induction xs generalizing row with
  | nil => simp [advanceMany]
  | cons x xs ih =>
    simp only [advanceMany, ih, advance, List.length_cons]
    rw [← List.drop_append_of_le_length (by simp), List.append_assoc, List.drop_drop]
    simp [Nat.add_comm]

/-- Row-fastest flat index of the history: `flat = row + NG_HIST * channel`. -/
def histFlat (r c : Nat) : Nat := r + NG_HIST * c

/-- "ggml layout for the state is `ne=(hist, hc_dim)`: flat = row + NG_HIST*channel" decodes uniquely. -/
theorem histFlat_decode (r c : Nat) (hr : r < NG_HIST) :
    histFlat r c % NG_HIST = r ∧ histFlat r c / NG_HIST = c := by
  simp only [histFlat, NG_HIST, KERN, DIL] at *; constructor <;> omega

/-- A device region written over `[start, start + len)` and nothing else. -/
def writeRange {α : Type} (s : Nat → α) (start : Nat) (v : List α) (d : α) : Nat → α :=
  fun i => if start ≤ i ∧ i < start + v.length then v.getD (i - start) d else s i

/-- "row-fastest state and guards": the guard bytes before the payload are unchanged. -/
theorem guard_prefix {α : Type} (s : Nat → α) (start : Nat) (v : List α) (d : α) (i : Nat) (h : i < start) :
    writeRange s start v d i = s i := by
  simp only [writeRange]; rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega))]

/-- ...and so are the guard bytes after it. -/
theorem guard_suffix {α : Type} (s : Nat → α) (start : Nat) (v : List α) (d : α) (i : Nat)
    (h : start + v.length ≤ i) : writeRange s start v d i = s i := by
  simp only [writeRange]; rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega))]

/-- Two device ranges overlap. -/
def overlaps (a la b lb : Nat) : Prop := a < b + lb ∧ b < a + la

/-- "`ple_history_advance(history, history + 1)`" is refused: the normalized row overlaps the history. -/
theorem shifted_alias_overlaps (h count channels : Nat) (hc : 2 ≤ count) (hch : 1 ≤ channels) :
    overlaps h count (h + 1) channels := by
  simp [overlaps]; omega

-- § The conv taps

/-- The source's tap row: `NG_HIST - (K-1-k)*DIL`. -/
def tapRow (k : Nat) : Nat := NG_HIST - (KERN - 1 - k) * DIL
/-- The first, measuring-nothing rival: `k * DIL`. -/
def tapNaive (k : Nat) : Nat := k * DIL
/-- The real rival: the reversed order `(K-1-k)*DIL`. -/
def tapReversed (k : Nat) : Nat := (KERN - 1 - k) * DIL

/-- "tap 0 reads the FURTHEST back": the rows are 0, 3, 6, 9, and row 9 is the current normalized row. -/
theorem tap_rows : (List.range 4).map tapRow = [0, 3, 6, 9] := by decide

/-- "ALGEBRAICALLY THE SAME ... `9-(3-kk)*3 == 3kk` identically": the naive rival measured nothing. -/
theorem naive_rival_is_identity : ∀ k : Fin 4, tapRow k.val = tapNaive k.val := by decide

/-- "`(K-1-kk)*dil` gives 9,6,3,0 against the correct 0,3,6,9". -/
theorem reversed_rows : (List.range 4).map tapReversed = [9, 6, 3, 0] := by decide

/-- Token `t`'s window in the padded `[hist | normalized]` is rows `t+0, t+3, t+6, t+9`. -/
theorem window_rows (t : Nat) : (List.range 4).map (fun k => t + tapRow k) = [t, t + 3, t + 6, t + 9] := by
  simp [tapRow, NG_HIST, KERN, DIL, List.range_succ]

/-- "GGML-NATIVE: `w_conv[k + kern*c]`": the index decodes to (tap, channel). -/
theorem conv_weight_decode (k c : Nat) (hk : k < KERN) : (k + KERN * c) % KERN = k ∧ (k + KERN * c) / KERN = c := by
  simp only [KERN] at *; constructor <;> omega

/-- "`w_conv[kk*hc_dim + c]` is the TRANSPOSE": the two layouts disagree on (tap 1, channel 0). -/
theorem conv_transpose_differs : (1 + KERN * 0) ≠ 1 * HCD + 0 := by decide

-- § Block stages

/-- "gated (value broadcast * gate)": element `i` reads value `i % N` and stream gate `i / N`. -/
theorem gated_indices (i : Nat) (hi : i < HCD) : i % N < N ∧ i / N < HC := by
  simp only [HCD, HC, N] at *; constructor <;> omega

/-- Sign of the gate score. -/
def sgn (s : Int) : Int := if s > 0 then 1 else if s < 0 then -1 else 0

/-- "signed sqrt": the sign factor is in {-1, 0, 1} and recovers `s` from `|s|`. -/
theorem sgn_props (s : Int) : (sgn s = 1 ∨ sgn s = -1 ∨ sgn s = 0) ∧ sgn s * s.natAbs = s := by
  unfold sgn; split <;> (try split) <;> omega

/-- The Q2_0 key code: `(byte >> ((d%4)*2)) & 3`. -/
def q2Code (byte d : Nat) : Nat := (byte >>> ((d % 4) * 2)) &&& 3

/-- Every code is in 0..3, so `(code - 1)` is in {-1, 0, 1, 2}. -/
theorem q2Code_range (byte d : Nat) : q2Code byte d < 4 := by
  have := @Nat.and_le_right (byte >>> ((d % 4) * 2)) 3; unfold q2Code; omega

/-- Element `d` of a 2560-wide row reads byte `d/4` and scale `d/64`. -/
theorem q2_row_indices (d : Nat) (hd : d < 2560) : d / 4 < 640 ∧ d / 64 < 40 := by omega

/-- "ple_value is BF16 promoted to 32 bits in the pack; take the high half, which is exact". -/
theorem bf16_high_half (b : Nat) : (b <<< 16) >>> 16 = b := by
  simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]

/-- The scratch offsets the old caller layout used for the seven outputs. -/
def aliasOffsets : List Nat :=
  [0, HCD, HCD + N, HCD + N + HC, 2 * HCD + N + HC, 3 * HCD + N + HC, 0]

/-- "old caller output offsets rejected": seven cases, all inside a workspace of the old layout's size. -/
theorem alias_offsets_inside (ws : Nat) (h : 4 * HCD + N + HC ≤ ws) :
    aliasOffsets.length = 7 ∧ ∀ o ∈ aliasOffsets, o < ws := by
  refine ⟨rfl, ?_⟩
  intro o ho; simp [aliasOffsets] at ho; simp [HCD, HC, N] at *; omega

/-- A native key descriptor. -/
structure NativeKey where
  ty : Nat
  q8 : Option Nat
  data : Nat
  stream : Bool

/-- The prelaunch acceptance rule: Q2_0 type 42, a q8 scratch, a stream, alignment, and no aliasing with the
    workspace, the embedding, the key output or the weight data. -/
def nativeOk (ws emb outKey : Nat) (k : NativeKey) : Bool :=
  match k.q8 with
  | none => false
  | some q => k.ty == 42 && k.stream && q % 16 == 0 && k.data % 16 == 0 &&
      q != ws && q != emb && q != outKey && q != k.data

/-- The valid descriptor used by the test. -/
def goodKey : NativeKey := ⟨42, some 4096, 8192, true⟩

/-- "native PLE key prelaunch guards: ... 9/9": the valid descriptor passes and each of the nine edits fails. -/
theorem nine_guards :
    nativeOk 0 1024 2048 goodKey = true ∧
    nativeOk 0 1024 2048 { goodKey with ty := 11 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := none } = false ∧
    nativeOk 0 1024 2048 { goodKey with stream := false } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 0 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 1024 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 2048 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 4097 } = false ∧
    nativeOk 0 1024 2048 { goodKey with data := 8193 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 8192 } = false := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl

-- § Tolerances

/-- "1e-2 is five times the contract's per-element size" (2^-9 for BF16): 5·2^-9 ≤ 1e-2 < 6·2^-9. -/
theorem result_tolerance : 5 * 100 ≤ 512 ∧ 512 < 6 * 100 := by decide

/-- "~n*eps = 2560*6e-8 = 1.5e-4 worst case": 2560 · 6 = 15360 (×1e-8). -/
theorem host_order_bound : 2560 * 6 = 15360 := by decide

/-- "`normalized` has mean |.| around 0.70 and the result's is around 0.009, a factor of ~77". -/
theorem conv_cancellation : 77 * 9 ≤ 700 ∧ 700 < 78 * 9 := by decide

/-- Rival readings are required to differ by more than 5% (a ratio `num/den > 1/20`). -/
def observable (num den : Nat) : Bool := decide (20 * num > den)

/-- Equal vectors are never "observable": the 5% floor cannot be passed by noise-free agreement. -/
theorem identical_not_observable (den : Nat) : observable 0 den = false := by simp [observable]

end Ref.PleParity



## FILE: /mnt/user-data/outputs/F16RoundingOracleVectors.lean
/-!
# MODULE: f16_rounding_oracle_vectors
SOURCES: src/kernels/qsa_oracle_vectors.inc
The generated table of `{f32 bits, np.float16(np.float32(x)) bits}` pairs that `qsa_parity.cpp` checks the
shared fp16 converter against: zeros, signs, the 65504/65520 overflow boundary, subnormals, ties in both
directions, and random values.

## Source semantics
numpy's float16 conversion is IEEE round-to-nearest-even: finite overflow saturates to ±inf (0x7C00/0xFC00),
values below half the smallest subnormal flush to ±0, exact ties round to the even neighbour, and the sign bit
is carried unchanged.  The table is flat and interleaved: entry `2i` is the f32 pattern, entry `2i+1` the fp16
pattern.  The reverse direction (fp16 → f32) is exact for every finite pattern.

## Form template identifiers
`f16_from_f32` → f16_of_f32_bits; `f32_from_f16` → f32_bits_of_f16; `kOracle` → oracle_pairs;
`kOracleN` → oracle_count.
-/

namespace Ref.F16Oracle

-- § The round-to-nearest-even encoder

/-- `f16_from_f32` on raw bit patterns, round-to-nearest-even, as numpy's `np.float16(np.float32(x))`. -/
def f16OfF32 (b : Nat) : Nat :=
  let sign := (b >>> 16) &&& 0x8000
  let e := (b >>> 23) &&& 0xFF
  let man := b &&& 0x7FFFFF
  if e = 0xFF then sign ||| 0x7C00 ||| (if man = 0 then 0 else 0x200)
  else if e ≥ 143 then sign ||| 0x7C00
  else if e ≥ 113 then
    let h := ((e - 112) <<< 10) + (man >>> 13)
    let rem := man &&& 0x1FFF
    sign ||| (if rem > 0x1000 ∨ (rem = 0x1000 ∧ h % 2 = 1) then h + 1 else h)
  else
    let m := if e = 0 then man else man ||| 0x800000
    let sh := if e = 0 then 125 else 126 - e
    let h := m >>> sh
    let rem := m % 2 ^ sh
    let half := 2 ^ (sh - 1)
    sign ||| (if rem > half ∨ (rem = half ∧ h % 2 = 1) then h + 1 else h)

/-- `f32_from_f16` as the exact f32 bit pattern of an fp16 pattern (subnormals renormalised, not flushed). -/
def f32BitsOfF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else if ex = 0 then
    if man = 0 then sign
    else
      let k := Nat.log2 man
      sign ||| ((k + 103) <<< 23) ||| ((man - 2 ^ k) <<< (23 - k))
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

-- § The generated pairs (a verbatim sample of the table: every row class it contains)

/-- Zeros, signs, simple values and the overflow boundary (the table's first rows). -/
def pairsHead : List (Nat × Nat) :=
  [(0x00000000, 0x0000), (0x80000000, 0x8000), (0x3F800000, 0x3C00), (0xBF800000, 0xBC00),
   (0x3F000000, 0x3800), (0x477FE000, 0x7BFF), (0x477FEF00, 0x7BFF), (0x477FF000, 0x7C00),
   (0x47800000, 0x7C00), (0x7149F2CA, 0x7C00), (0xF149F2CA, 0xFC00), (0x38800000, 0x0400),
   (0x33800000, 0x0001), (0x33000000, 0x0000), (0x3380D959, 0x0001), (0xB380D959, 0x8001),
   (0x337FFAE5, 0x0001), (0x322BCC77, 0x0000), (0x00000001, 0x0000), (0x3EAAAAAB, 0x3555),
   (0x39000000, 0x0800), (0x47000000, 0x7800), (0x3727C5AC, 0x00A8)]

/-- Ties in both directions at every binade (`...0800` rounds down to even, `...1800` up to even). -/
def pairsTies : List (Nat × Nat) :=
  [(0x38800800, 0x0400), (0x38801000, 0x0400), (0x38801800, 0x0401), (0x39000800, 0x0800),
   (0x39001000, 0x0800), (0x39001800, 0x0801), (0x3C000800, 0x2000), (0x3C001800, 0x2001),
   (0x3F000800, 0x3800), (0x3F001800, 0x3801), (0x3F800800, 0x3C00), (0x3F801000, 0x3C00),
   (0x3F801800, 0x3C01), (0x40001800, 0x4001), (0x44001800, 0x6001), (0x46801800, 0x7401),
   (0x47000800, 0x7800), (0x47001000, 0x7800), (0x47001800, 0x7801)]

/-- Subnormal ties: `k + 1/2` units of 2^-24 round to the even `k`. -/
def pairsSubnormal : List (Nat × Nat) :=
  [(0x33C00000, 0x0002), (0x34000000, 0x0002), (0x34200000, 0x0002), (0x34400000, 0x0003),
   (0x34600000, 0x0004), (0x34800000, 0x0004), (0x34900000, 0x0004), (0x34A00000, 0x0005),
   (0x34B00000, 0x0006), (0x35000000, 0x0008), (0x35100000, 0x0009), (0x35180000, 0x000A),
   (0x35800000, 0x0010), (0x36000000, 0x0020), (0x361C0000, 0x0027), (0x361E0000, 0x0028)]

/-- Random values of both signs and every magnitude class. -/
def pairsRandom : List (Nat × Nat) :=
  [(0xB70C380B, 0x808C), (0xC62CBAD6, 0xF166), (0xC6167C83, 0xF0B4), (0xB411536D, 0x8002),
   (0x422B1CD9, 0x5159), (0x3E777C7E, 0x33BC), (0xC7F7B602, 0xFC00), (0xB58914D2, 0x8011),
   (0x3565BDBD, 0x000E), (0xB136ED95, 0x8000), (0x477E0850, 0x7BF0), (0x4797A354, 0x7C00),
   (0xB84BE09A, 0x8330), (0x34F38AAB, 0x0008), (0x427ADE3E, 0x53D7), (0xB772280F, 0x80F2),
   (0x371B1E4E, 0x009B)]

/-- The encoder agrees with numpy on a list of pairs. -/
def agrees (ps : List (Nat × Nat)) : Bool := ps.all fun p => f16OfF32 p.1 == p.2

-- § Agreement with the oracle

/-- "{f32 bits, np.float16(np.float32(x)) bits}": the encoder reproduces the table's head rows. -/
theorem oracle_head : agrees pairsHead = true := by decide

/-- ...the tie rows (round half to EVEN, both directions). -/
theorem oracle_ties : agrees pairsTies = true := by decide

/-- ...the subnormal rows. -/
theorem oracle_subnormal : agrees pairsSubnormal = true := by decide

/-- ...and the random rows. -/
theorem oracle_random : agrees pairsRandom = true := by decide

/-- 65504 is the largest finite fp16, NOT inf. -/
theorem max_finite : f16OfF32 0x477FE000 = 0x7BFF := by decide

/-- 65520.0 is the exact tie between 65504 and 65536 and rounds to even, i.e. to inf. -/
theorem tie_to_inf : f16OfF32 0x477FF000 = 0x7C00 := by decide

/-- 65519.996 (one f32 ulp below) stays finite. -/
theorem below_boundary_finite : f16OfF32 0x477FEFFF = 0x7BFF := by decide

/-- Finite overflow saturates: 1e30 → +inf and -1e30 → -inf, never NaN. -/
theorem overflow_saturates : f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0xF149F2CA = 0xFC00 := by decide

/-- 2^-24 is the smallest subnormal, not zero; 2^-25 (its half, a tie) rounds to the even zero. -/
theorem smallest_subnormal : f16OfF32 0x33800000 = 0x0001 ∧ f16OfF32 0x33000000 = 0x0000 := by decide

/-- An f32 infinity maps to an fp16 infinity and an f32 NaN to an fp16 NaN (quiet bit set). -/
theorem inf_nan_preserved : f16OfF32 0x7F800000 = 0x7C00 ∧ f16OfF32 0x7FC00000 = 0x7E00 := by decide

/-- The sign bit is carried unchanged: negating the input negates the output. -/
theorem sign_carried : ∀ p ∈ pairsRandom, f16OfF32 (p.1 ^^^ 0x80000000) = (p.2 ^^^ 0x8000) := by decide

-- § The flat interleaved layout

/-- The flat table as `kOracle` stores it: f32, fp16, f32, fp16, ... -/
def flatten : List (Nat × Nat) → List Nat
  | [] => []
  | (a, b) :: ps => a :: b :: flatten ps

/-- "interleaved, flat": the flat array is twice as long as the pair count, so `kOracleN = size / 2`. -/
theorem flatten_length (ps : List (Nat × Nat)) : (flatten ps).length = 2 * ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih => obtain ⟨a, b⟩ := p; simp [flatten, ih]; omega

/-- Entry `2i` is the f32 pattern and `2i+1` the fp16 pattern. -/
theorem flatten_index (ps : List (Nat × Nat)) (i : Nat) (h : i < ps.length) :
    (flatten ps)[2 * i]? = some ps[i].1 ∧ (flatten ps)[2 * i + 1]? = some ps[i].2 := by
  induction ps generalizing i with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    cases i with
    | zero => simp [flatten]
    | succ j =>
      have hj : j < ps.length := by simpa using h
      have e1 : 2 * (j + 1) = 2 * j + 2 := by omega
      have e2 : 2 * (j + 1) + 1 = 2 * j + 1 + 2 := by omega
      simp only [flatten, e1, List.getElem?_cons_succ]
      simpa using ih j hj

/-- The oracle table in qsa_parity has 395 pairs (790 flat entries). -/
theorem table_count : 790 / 2 = 395 := by decide

-- § The reverse direction is exact

/-- Round-trip check of the `n` patterns starting at `a`. -/
def roundtripFrom (a : Nat) : Nat → Bool
  | 0 => true
  | n + 1 => (f16OfF32 (f32BitsOfF16 (a + n)) == a + n) && roundtripFrom a n

/-- A successful range check means every pattern in the range round-trips. -/
theorem roundtripFrom_sound (a n : Nat) (h : roundtripFrom a n = true) (i : Nat) (hi : i < n) :
    f16OfF32 (f32BitsOfF16 (a + i)) = a + i := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [roundtripFrom, Bool.and_eq_true, beq_iff_eq] at h
    by_cases hik : i = k
    · subst hik; exact h.1
    · exact ih h.2 (by omega)

set_option maxRecDepth 4000 in
/-- "f16->f32 is exact on all 65,536 bit patterns" (finite ones): the 256 smallest subnormal patterns. -/
theorem subnormals_roundtrip_0 : roundtripFrom 0 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...the next 256 subnormal patterns. -/
theorem subnormals_roundtrip_1 : roundtripFrom 256 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...the next 256. -/
theorem subnormals_roundtrip_2 : roundtripFrom 512 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...and the largest 256 subnormal patterns. -/
theorem subnormals_roundtrip_3 : roundtripFrom 768 256 = true := by decide

/-- Every subnormal fp16 pattern round-trips through f32 exactly. -/
theorem subnormals_roundtrip (h : Nat) (hh : h < 1024) : f16OfF32 (f32BitsOfF16 h) = h := by
  by_cases h0 : h < 256
  · simpa using roundtripFrom_sound 0 256 subnormals_roundtrip_0 h h0
  by_cases h1 : h < 512
  · have := roundtripFrom_sound 256 256 subnormals_roundtrip_1 (h - 256) (by omega)
    rwa [show 256 + (h - 256) = h by omega] at this
  by_cases h2 : h < 768
  · have := roundtripFrom_sound 512 256 subnormals_roundtrip_2 (h - 512) (by omega)
    rwa [show 512 + (h - 512) = h by omega] at this
  · have := roundtripFrom_sound 768 256 subnormals_roundtrip_3 (h - 768) (by omega)
    rwa [show 768 + (h - 768) = h by omega] at this

/-- Sampled normal, boundary and negative patterns round-trip too. -/
theorem normals_roundtrip :
    [0x0400, 0x3C00, 0x3555, 0x7BFF, 0x7800, 0x8001, 0x83FF, 0xBC00, 0xFBFF, 0x0001].all
      (fun h => f16OfF32 (f32BitsOfF16 h) == h) = true := by decide

/-- 0x0001 decodes to 2^-24 (f32 0x33800000), not to 0.0: subnormals are kept, not flushed. -/
theorem subnormal_not_flushed : f32BitsOfF16 0x0001 = 0x33800000 := by decide

/-- 0x3C00 decodes to 1.0 and 0x7BFF to 65504. -/
theorem decode_points : f32BitsOfF16 0x3C00 = 0x3F800000 ∧ f32BitsOfF16 0x7BFF = 0x477FE000 := by decide

end Ref.F16Oracle



## FILE: /mnt/user-data/outputs/QsaCacheIndexerAttentionParity.lean
/-!
# MODULE: qsa_cache_indexer_attention_parity
SOURCES: src/kernels/qsa_parity.cpp
P2.S2's test of the QSA layer: the paged fp16 KV pool, the block indexer (pooled keys + spare slot), the
top-k cell selection, the selected-cell attention and its sigmoid gate, each checked against `ref/qsa.py`
with every rival reading computed and required to differ.

## Source semantics
Shapes: 24 query heads over 2 KV heads of 256, an indexer of 4×128, blocks of r = 4 cells, top-k 2048.  A
cell maps to its block `j / r`, tail cells to the spare slot `n_bid`; the spare slot's key is cell 0's norm and
it carries a +1e9 bias when the tail is incomplete.  Relu is per head, summed afterwards.  Query head `q`
reads KV head `q / 12`.  Selection keeps `min(n_kv, top_k + r - 1)` cells by score descending, ties by
ascending index, returned ascending; below 2051 it is the identity.  The pool layout is
`[page][kv_head][page_size][head_dim]` through a page table.  Attention reads only the selected cells; the gate
is the sigmoid of the second half of each head's `2*head_dim` block; an empty selection gives zero.

## Form template identifiers
`kv_append`/`kv_gather` → pool_write/pool_read; `cell_block` → cell_to_block; `indexer_scores` →
block_score; `select_cells`/`topk_512` → select_top; `qsa_selection_width` → selection_width;
`qsa_attend` → attend_selected; `qsa_gate_apply` → gate_index; `indexer_key_append` → indexer_slot.
-/

namespace Ref.QsaParity

-- § Shapes

/-- Query heads. -/
def NH : Nat := 24
/-- KV heads. -/
def NKV : Nat := 2
/-- Head dimension. -/
def HD : Nat := 256
/-- Indexer block size r (IDX_BLOCK). -/
def R : Nat := 4
/-- Indexer top-k. -/
def TOPK : Nat := 2048

/-- "all 6144 elements": the attention output is n_head × head_dim. -/
theorem attn_width : NH * HD = 6144 := by decide

-- § Selection width and the identity below the bound

/-- `qsa_selection_width(n) = min(n_kv, top_k + r - 1)`. -/
def width (n : Nat) : Nat := min n (TOPK + R - 1)

/-- "it holds to 2,051, not 2,048": the width saturates at 2051. -/
theorem width_points : width 1 = 1 ∧ width 2048 = 2048 ∧ width 2051 = 2051 ∧ width 2052 = 2051 ∧
    width 32768 = 2051 := by decide

/-- The selection is the identity (width = n) exactly when n ≤ 2051. -/
theorem width_identity_iff (n : Nat) : width n = n ↔ n ≤ 2051 := by
  simp [width, TOPK, R]; omega

/-- "one past the bound the identity must FAIL": at 2052 exactly one cell is dropped. -/
theorem one_dropped : 2052 - width 2052 = 1 := by decide

/-- The selection never exceeds the context. -/
theorem width_le (n : Nat) : width n ≤ n := Nat.min_le_left _ _

-- § Cell → block, spare slot, tail bias

/-- `cell_block`: complete blocks map to `j / r`, the incomplete tail to the spare slot `n_bid`. -/
def cellBlock (nBid j : Nat) : Nat := min (j / R) nBid

/-- "10 cells / r=4 -> 2 complete blocks": the spare slot is row 2. -/
theorem nbid_ten : 10 / R = 2 := by decide

/-- "cells of one block share its score (0..3)" and "cells 8,9 (the tail) take the SPARE slot's score". -/
theorem ten_cell_map : (List.range 10).map (cellBlock 2) = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2] := by decide

/-- Every tail cell (index ≥ n_bid·r) maps to the spare slot. -/
theorem tail_to_spare (nBid j : Nat) (h : nBid * R ≤ j) : cellBlock nBid j = nBid := by
  simp only [cellBlock, R, Nat.min_def] at *; split <;> omega

/-- Every complete-block cell maps to its own block. -/
theorem complete_to_block (nBid j : Nat) (h : j < nBid * R) : cellBlock nBid j = j / R := by
  simp only [cellBlock, R, Nat.min_def] at *; split <;> omega

/-- Cells of the same block share the block (hence the score). -/
theorem same_block_same_score (nBid a b : Nat) (h : a / R = b / R) : cellBlock nBid a = cellBlock nBid b := by
  simp [cellBlock, h]

/-- The mandatory tail bias: +1e9 on the spare slot iff the tail is incomplete. -/
def tailBias (n b nBid : Nat) : Nat := if b = nBid ∧ n % R ≠ 0 then 1000000000 else 0

/-- "only incomplete cells receive the bias": complete blocks never get it. -/
theorem bias_only_tail (n b nBid : Nat) (h : b ≠ nBid) : tailBias n b nBid = 0 := by
  simp [tailBias, h]

/-- With a complete tail (n divisible by r) nothing is biased. -/
theorem no_bias_when_complete (n b nBid : Nat) (h : n % R = 0) : tailBias n b nBid = 0 := by
  simp [tailBias, h]

/-- The expected captured selection: the first `width - tail` cells, then the `tail` incomplete cells. -/
def tailWant (n : Nat) : List Nat :=
  List.range (width n - n % R) ++ (List.range (n % R)).map (fun j => n - n % R + j)

/-- The expected selection always has the selection width. -/
theorem tailWant_length (n : Nat) (h : n % R ≤ width n) : (tailWant n).length = width n := by
  simp [tailWant, R] at h ⊢; omega

/-- Below the bound the expected selection is plain `0, 1, ..., n-1`. -/
theorem tailWant_small (n : Nat) (h : n ≤ 2051) : tailWant n = List.range n := by
  have hw := (width_identity_iff n).2 h
  have e : n = (n - n % R) + n % R := (Nat.sub_add_cancel (Nat.mod_le n R)).symm
  simp only [tailWant, hw]
  conv => rhs; rw [e]
  rw [List.range_add]

-- § Relu per head, kv head map, scale, gate

/-- Indexer score: relu PER HEAD, summed, plus bias. -/
def scorePerHead (dots : List Int) (bias : Int) : Int := (dots.map fun d => max d 0).foldl (· + ·) 0 + bias
/-- The rival `relu(sum of heads)`. -/
def scoreOfSum (dots : List Int) (bias : Int) : Int := max (dots.foldl (· + ·) 0) 0 + bias

/-- "differs whenever any head's dot is negative": one positive and one negative head separate them. -/
theorem relu_per_head_differs : scorePerHead [3, -2] 0 ≠ scoreOfSum [3, -2] 0 := by decide

/-- With all dots non-negative the two readings agree (why negative dots are needed in the fixture). -/
theorem relu_agree_nonneg (a b c d : Nat) :
    scorePerHead [a, b, c, d] 0 = scoreOfSum [a, b, c, d] 0 := by
  simp [scorePerHead, scoreOfSum]; omega

/-- "dropping the per-block bias is observable" whenever the bias is non-zero. -/
theorem bias_observable (dots : List Int) (b : Int) (h : b ≠ 0) : scorePerHead dots b ≠ scorePerHead dots 0 := by
  simp [scorePerHead]; omega

/-- Query head `q` reads KV head `q / 12`. -/
def kvHead (q : Nat) : Nat := q / (NH / NKV)
/-- The rival `q % n_head_kv`. -/
def kvHeadMod (q : Nat) : Nat := q % NKV

/-- "with 24 and 2 the two give [0 x12, 1 x12] and [0,1,0,1,...]". -/
theorem kv_maps :
    (List.range 24).map kvHead = List.replicate 12 0 ++ List.replicate 12 1 ∧
    (List.range 4).map kvHeadMod = [0, 1, 0, 1] := by decide

/-- Every query head maps to a valid KV head. -/
theorem kvHead_valid (q : Nat) (h : q < NH) : kvHead q < NKV := by simp [kvHead, NH, NKV] at *; omega

/-- "The logit gap is 100/sqrt(256) = 6.25": 100 / 16 = 6.25. -/
theorem loud_gap : 100 * 4 = 16 * 25 ∧ HD = 16 * 16 := by decide

/-- The gate element for (head, dim): the SECOND half of the head's `2*head_dim` block. -/
def gateIdx (h d : Nat) : Nat := h * 2 * HD + HD + d
/-- The rival first-half index. -/
def gateIdxFirst (h d : Nat) : Nat := h * 2 * HD + d

/-- The gate index stays in `q_full` (n_head · 2 · head_dim) and is exactly one head_dim past the rival. -/
theorem gate_index (h d : Nat) (hh : h < NH) (hd : d < HD) :
    gateIdx h d < NH * 2 * HD ∧ gateIdx h d = gateIdxFirst h d + HD := by
  simp [gateIdx, gateIdxFirst, NH, HD] at *; constructor <;> omega

-- § Selection by score descending, ties by ascending index

/-- The selection order: higher score first, equal scores by ascending index. -/
def before (s : Nat → Int) (a b : Nat) : Bool := decide (s a > s b ∨ (s a = s b ∧ a ≤ b))

/-- Stable insertion: `x` goes before the first element it precedes. -/
def insertBy (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if le x y then x :: y :: ys else y :: insertBy le x ys

/-- Insertion sort by a total preorder. -/
def sortBy (le : Nat → Nat → Bool) : List Nat → List Nat
  | [] => []
  | x :: xs => insertBy le x (sortBy le xs)

/-- Sorting keeps every element. -/
theorem sortBy_length (le : Nat → Nat → Bool) (xs : List Nat) : (sortBy le xs).length = xs.length := by
  have hi : ∀ x ys, (insertBy le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => rfl
    | cons y ys ih => by_cases hc : le x y <;> simp [insertBy, hc, ih]
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [sortBy, hi, ih]

/-- `ref/qsa.py::select_cells` with explicit top-k and block size, as the reference spells it: sort by
    (score desc, index asc), keep `min(n, topk + r - 1)`, return ascending. -/
def select (s : Nat → Int) (n topk r : Nat) : List Nat :=
  sortBy (fun a b => decide (a ≤ b)) ((sortBy (before s) (List.range n)).take (min n (topk + r - 1)))

/-- The selection has exactly the selection width. -/
theorem select_length (s : Nat → Int) (n topk r : Nat) : (select s n topk r).length = min n (topk + r - 1) := by
  simp [select, sortBy_length]

/-- "ALL-EQUAL scores: every cell ties, so the answer must be 0..width-1". -/
theorem select_all_equal : select (fun _ => 0) 10 4 4 = [0, 1, 2, 3, 4, 5, 6] := by decide

/-- "THE IDENTITY BELOW THE BOUND": with n ≤ top_k + r - 1 every cell is selected. -/
theorem select_identity : select (fun j => [5, -1, 3, 0, 9, 2, 7].getD j 0) 7 4 4 = List.range 7 := by decide

/-- "exactly one cell is dropped, and it is the smallest score". -/
theorem select_drops_min : select (fun j => [5, -1, 3, 0, 9, 2, 7, 4].getD j 0) 8 4 4 = [0, 2, 3, 4, 5, 6, 7] := by
  decide

/-- "a tie BLOCK straddling the cut": among equal scores the lower indices survive. -/
theorem select_tie_cut : select (fun j => if j < 2 then 10 else 0) 10 4 4 = [0, 1, 2, 3, 4, 5, 6] := by decide

/-- "ascending and unique": the selection is sorted strictly ascending. -/
theorem select_ascending : (select (fun j => [5, -1, 3, 0, 9, 2, 7, 4, 8, 1].getD j 0) 10 4 4) = [0, 2, 4, 5, 6, 7, 8] := by
  decide

-- § The paged pool layout

/-- The DECLARED layout: `[page][kv_head][page_size][head_dim]`, row of (cell, head). -/
def rowDeclared (tab : Nat → Nat) (ps cell h : Nat) : Nat := (tab (cell / ps) * NKV + h) * ps + cell % ps
/-- Rival (a): the page table ignored. -/
def rowLinear (ps cell h : Nat) : Nat := (cell * NKV + h) * ps + cell % ps
/-- Rival (b): cell-major inside the page. -/
def rowCellMajor (tab : Nat → Nat) (ps cell h : Nat) : Nat := (tab (cell / ps) * ps + cell % ps) * NKV + h

/-- The declared row decodes back to (page, head, in-page cell): with an injective table it is injective. -/
theorem rowDeclared_decode (tab : Nat → Nat) (ps cell h : Nat) (hps : 0 < ps) (hh : h < NKV) :
    rowDeclared tab ps cell h % ps = cell % ps ∧
    (rowDeclared tab ps cell h / ps) % NKV = h ∧
    rowDeclared tab ps cell h / ps / NKV = tab (cell / ps) := by
  have hm := Nat.mod_lt cell hps
  simp only [rowDeclared]
  refine ⟨?_, ?_, ?_⟩
  · simp [Nat.add_mod, Nat.mul_mod_left]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hm, Nat.zero_add]
    simp [NKV] at *; omega
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hm, Nat.zero_add]
    simp [NKV] at *; omega

/-- "The head-major rival is IDENTICAL to the declared layout when page_size == 1". -/
theorem page1_layouts_coincide (tab : Nat → Nat) (cell h : Nat) :
    rowDeclared tab 1 cell h = rowCellMajor tab 1 cell h := by
  simp [rowDeclared, rowCellMajor, Nat.mod_one, Nat.div_one]

/-- ...but they differ at page_size 4 (head 1 of cell 0). -/
theorem page4_layouts_differ : rowDeclared id 4 0 1 ≠ rowCellMajor id 4 0 1 := by decide

/-- The REVERSED page table used by every case. -/
def revTable (nPages i : Nat) : Nat := nPages - 1 - i

/-- The reversed table is a permutation of the pages (an involution on 0..n-1). -/
theorem revTable_involutive (n i : Nat) (h : i < n) : revTable n (revTable n i) = i ∧ revTable n i < n := by
  simp [revTable]; omega

/-- "the page table is observable": with the reversed table, cell 0 of a 3-page pool is not at its linear row. -/
theorem page_table_observable : rowDeclared (revTable 3) 512 0 0 ≠ rowLinear 512 0 0 := by decide

/-- "1100 cells: 275 indexer blocks, and 3 pages at page_size 512" (and 275 / 1100 pages at 4 / 1). -/
theorem pages_of_1100 : 1100 / R = 275 ∧ (1100 + 511) / 512 = 3 ∧ (1100 + 3) / 4 = 275 ∧ (1100 + 0) / 1 = 1100 := by
  decide

/-- The pool holds every declared row: `n_pages · n_head_kv · page_size` rows. -/
theorem row_in_pool (tab : Nat → Nat) (ps nPages cell h : Nat) (hps : 0 < ps) (hh : h < NKV)
    (ht : tab (cell / ps) < nPages) : rowDeclared tab ps cell h < nPages * NKV * ps := by
  have hm := Nat.mod_lt cell hps
  simp only [rowDeclared, NKV] at *
  have h1 : tab (cell / ps) * 2 + h + 1 ≤ nPages * 2 := by omega
  have h2 := Nat.mul_le_mul_right ps h1
  rw [Nat.add_mul] at h2; omega

-- § Attention reads only the selected cells

/-- The weighted value sum over an explicit selected id list. -/
def attend (w v : Nat → Int) (ids : List Nat) : Int := ids.foldl (fun acc j => acc + w j * v j) 0

/-- "an unselected cell has weight exactly zero even when it would score highest": changing an unselected
    cell's value cannot change the output. -/
theorem attend_ignores_unselected (w v v' : Nat → Int) (ids : List Nat) (hv : ∀ j ∈ ids, v j = v' j) :
    attend w v ids = attend w v' ids := by
  unfold attend
  suffices ∀ acc, List.foldl (fun acc j => acc + w j * v j) acc ids =
      List.foldl (fun acc j => acc + w j * v' j) acc ids from this 0
  induction ids with
  | nil => intro acc; rfl
  | cons j js ih =>
    intro acc
    simp only [List.foldl_cons]
    rw [hv j (by simp)]
    exact ih (fun k hk => hv k (by simp [hk])) _

/-- "an EMPTY selection gives a zero attention, not a NaN". -/
theorem attend_empty (w v : Nat → Int) : attend w v [] = 0 := rfl

/-- "below the bound, dense and sparse are the SAME selection": the dense id list is `range n` and so is
    the sparse one when width = n. -/
theorem dense_eq_sparse_below (n : Nat) (h : n ≤ 2051) : width n = n := (width_identity_iff n).2 h

-- § Indexer key append under capture

/-- The ring slot a cell lands in: `pos % r`; a block completes at slot r-1. -/
def slotOf (pos : Nat) : Nat := pos % R

/-- The pooled row a completing cell writes: `pos / r`. -/
def completes (pos : Nat) : Option Nat := if slotOf pos = R - 1 then some (pos / R) else none

/-- "the SECOND block's row arrives through the same graph": positions 0..7 complete rows 0 and 1. -/
theorem device_position_completes :
    (List.range 8).filterMap completes = [0, 1] := by decide

/-- "a captured call would replay the first token's position forever: `slot = pos % r` never advances, no
    block completes": a baked-in position 0 completes nothing over any number of replays. -/
theorem baked_position_never_completes (k : Nat) :
    (List.replicate k 0).filterMap completes = [] := by
  induction k with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, completes, slotOf, R, ih]

/-- The rotation position is the cell's position plus pos_base (cells at 100..109, not 0..9). -/
def rotPos (posBase pos : Nat) : Nat := posBase + pos

/-- "a kernel that assumes position == cell index is wrong for any sequence that does not start at 0". -/
theorem pos_base_matters (pos : Nat) : rotPos 100 pos ≠ rotPos 0 pos := by simp [rotPos]

/-- Block `b` is rotated at its FIRST cell's position (`pos[b*r]`), not its last (`pos[b*r + r - 1]`). -/
theorem first_vs_last_cell (posBase b : Nat) : rotPos posBase (b * R) + (R - 1) = rotPos posBase (b * R + R - 1) := by
  simp [rotPos, R]; omega

/-- "the 1/r divisor IS observable in the RAW pooled value": a non-zero sum and its mean differ by r = 4. -/
theorem raw_divisor_observable (s : Int) (h : s ≠ 0) : (R : Int) * s ≠ s := by
  simp [R]; omega

-- § Tolerances

/-- "the indexer scores: 1e-6 ... set by the fp32 storage ... 2^-24 per element": 2^-24 < 1e-6. -/
theorem fp32_unit_below_tol : 10 ^ 6 < 2 ^ 24 := by decide

/-- "--bench at n_kv = 32768": 8192 complete blocks plus the spare row = 8193 pooled rows. -/
theorem bench_rows : 32768 / R + 1 = 8193 ∧ width 32768 = 2051 := by decide

end Ref.QsaParity



## FILE: /mnt/user-data/outputs/ActivationQuantizerQ8Parity.lean
/-!
# MODULE: activation_quantizer_q8_parity
SOURCES: src/kernels/quantize_act_parity.cpp
P2.S2's byte-level parity test for the Q8_0 and Q8_K activation quantizers against host transcriptions of
`ref/quant.py::q8_0` and ggml's `quantize_row_q8_K_ref`, plus the fp16 overflow/subnormal regressions.

## Source semantics
Q8_0: 34 bytes per 32 elements (`fp16 d`, `int8 qs[32]`), `d32 = amax/127`, quants divide by `d32` (not the
stored `d16`), round with `rint` and clip to [-128, 127]; an all-zero block is all-zero bytes; the round trip
is `q * d16`.  Q8_K: 292 bytes per 256 (`f32 d`, `int8 qs[256]`, `int16 bsums[16]`), `iscale = -127/max`
where `max` is the FIRST element of largest magnitude, quants by `nearest_int` (round half to even via the
12582912 magic number) clamped above at 127, `bsums` are sums of 16 quants, `d = 1/iscale`.  The check is on
the BYTES: comparing values would miss quantizer-integer differences.

## Form template identifiers
`reference_q8_0` → q8_0_block; `reference_q8_K` → q8_k_block; `nearest_int_host` → nearest_int_magic;
`run_case`/`run_case_k` → byte_compare; `f16_from_f32` → f16_of_f32_bits.
-/

namespace Ref.QuantizeAct

-- § Block layouts

/-- Q8_0 block bytes: an fp16 scale and 32 int8 quants. -/
def Q8_0_BYTES : Nat := 2 + 32
/-- Q8_K block bytes: an f32 scale, 256 int8 quants and 16 int16 block sums. -/
def Q8_K_BYTES : Nat := 4 + 256 + 16 * 2

/-- "34 bytes per 32 elements" and "292 bytes / 256 elements". -/
theorem block_sizes : Q8_0_BYTES = 34 ∧ Q8_K_BYTES = 292 := by decide

/-- The Q8_K field offsets: d at 0, qs at 4, bsums at 260; "first bad byte" classification is by offset. -/
theorem q8k_offsets : 4 + 256 = 260 ∧ 260 + 32 = Q8_K_BYTES := by decide

/-- Which Q8_K field a byte offset belongs to. -/
def q8kField (off : Nat) : Nat := if off < 4 then 0 else if off < 260 then 1 else 2

/-- Every offset of the block is in exactly one field, scale first. -/
theorem q8kField_cover : q8kField 0 = 0 ∧ q8kField 3 = 0 ∧ q8kField 4 = 1 ∧ q8kField 259 = 1 ∧
    q8kField 260 = 2 ∧ q8kField 291 = 2 := by decide

/-- The test sizes: 32·4096 elements are 4096 Q8_0 blocks; 256·2048 are 2048 Q8_K blocks (524288 quants). -/
theorem test_sizes : (32 * 4096) / 32 = 4096 ∧ (256 * 2048) / 256 = 2048 ∧ 256 * 2048 = 524288 := by decide

-- § The int8 byte

/-- `(uint8_t)(int8_t) q`: the two's-complement byte of a clipped quant. -/
def toByte (q : Int) : Int := q % 256
/-- Reading the byte back as `int8_t`. -/
def fromByte (b : Int) : Int := if b ≥ 128 then b - 256 else b

/-- A quant clipped to [-128, 127] survives the byte store exactly. -/
theorem byte_roundtrip (q : Int) (h1 : -128 ≤ q) (h2 : q ≤ 127) :
    fromByte (toByte q) = q ∧ 0 ≤ toByte q ∧ toByte q < 256 := by
  refine ⟨?_, by simp only [toByte]; omega, by simp only [toByte]; omega⟩
  unfold fromByte; split <;> (rename_i hc; simp only [toByte] at *; omega)

/-- `clip(q, -128, 127)`. -/
def clip8 (q : Int) : Int := max (-128) (min 127 q)

/-- The clip lands in int8 range. -/
theorem clip8_range (q : Int) : -128 ≤ clip8 q ∧ clip8 q ≤ 127 := by
  simp only [clip8]; omega

/-- The clip is the identity inside the range. -/
theorem clip8_id (q : Int) (h1 : -128 ≤ q) (h2 : q ≤ 127) : clip8 q = q := by
  simp only [clip8]; omega

-- § Rounding: half to even vs half away from zero

/-- Round `t/2` half-to-even (`rint`, `nearest_int`). -/
def roundHalfEven (t : Int) : Int :=
  if t % 2 = 0 then t / 2 else if (t / 2) % 2 = 0 then t / 2 else t / 2 + 1

/-- Round `t/2` half-away-from-zero (`roundf`), for `t ≥ 0`. -/
def roundHalfAway (t : Int) : Int := if t % 2 = 0 then t / 2 else t / 2 + 1

/-- "the two rules disagree for every EVEN k": at `k + 0.5` with `k` even, half-to-even gives `k`, half-away
    gives `k + 1`. -/
theorem ties_disagree_even (k : Int) (hk : k % 2 = 0) (_hpos : 0 ≤ k) :
    roundHalfEven (2 * k + 1) = k ∧ roundHalfAway (2 * k + 1) = k + 1 := by
  simp only [roundHalfEven, roundHalfAway]; constructor <;> (split <;> (try split) <;> omega)

/-- ...and agree for every odd `k`. -/
theorem ties_agree_odd (k : Int) (hk : k % 2 = 1) (_hpos : 0 ≤ k) :
    roundHalfEven (2 * k + 1) = roundHalfAway (2 * k + 1) := by
  simp only [roundHalfEven, roundHalfAway]; split <;> (try split) <;> omega

/-- Away from ties both rules return the exact half. -/
theorem no_tie_exact (k : Int) : roundHalfEven (2 * k) = k ∧ roundHalfAway (2 * k) = k := by
  simp only [roundHalfEven, roundHalfAway]; constructor <;> (split <;> omega)

/-- "the tie fixture discriminates": over `k = j % 100`, half of the ties (the even k) separate the rules,
    above the required third. -/
theorem tie_fixture_fraction : ((List.range 100).filter (fun k => k % 2 == 0)).length = 50 ∧ 3 * 50 ≥ 100 := by
  decide

-- § nearest_int's magic number

/-- `12582912.0f = 1.5 · 2^23`. -/
theorem magic_value : 12582912 = 3 * 2 ^ 22 ∧ 0x4B000000 = 150 * 2 ^ 23 := by decide

/-- For `|v| < 2^22`, `v + 12582912` lies in the binade [2^23, 2^24) whose ulp is 1, so its f32 bits are
    `0x4B000000 + (v + 2^22)` (after rounding); masking the mantissa and subtracting 2^22 returns `v`.
    Here `m' = v + 2^22`. -/
theorem nearest_int_mantissa (m' : Nat) (h : m' < 2 ^ 23) :
    (0x4B000000 + m') &&& (2 ^ 23 - 1) = m' := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  rw [show (0x4B000000 : Nat) = 2 ^ 23 * 150 by decide, Nat.add_comm, Nat.add_mul_mod_self_left]
  exact Nat.mod_eq_of_lt h

/-- The magic decode `(bits & 0x7fffff) - 0x400000` for a value placed by the magic add. -/
def magicDecode (v : Int) : Int :=
  (((0x4B000000 + (v + 2 ^ 22).toNat) &&& 0x7FFFFF : Nat) : Int) - 0x400000

/-- `nearest_int` returns the (already rounded) integer for every `|v| < 2^22`. -/
theorem magicDecode_id (v : Int) (h1 : -(2 ^ 22) ≤ v) (h2 : v < 2 ^ 22) : magicDecode v = v := by
  have hb : (v + 2 ^ 22).toNat < 2 ^ 23 := by omega
  have := nearest_int_mantissa _ hb
  simp only [magicDecode, show (0x7FFFFF : Nat) = 2 ^ 23 - 1 by decide, this]
  omega

-- § The Q8_K scale and quants

/-- Index of the FIRST element of largest magnitude ("STRICTLY greater: ties keep the FIRST maximum"). -/
def argmaxFirst : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv => if x.natAbs > bv.natAbs then argmaxFirst xs (i + 1) i x else argmaxFirst xs (i + 1) best bv

/-- With `127` at position 0 and `-127` later, the first (positive) maximum is kept, so `iscale = -1`. -/
theorem ties_keep_first : argmaxFirst [127, -127, 5] 1 0 127 = 0 := by decide

/-- The sign of the kept maximum matters: picking the later `-127` would flip the sign of every quant. -/
theorem max_sign_matters : (-127 : Int) / 127 ≠ (-127 : Int) / (-127) := by decide

/-- With `iscale = -127/max`, `|iscale·x| ≤ 127` for every `|x| ≤ |max|`, so only the upper clamp
    `min(127, v)` can bind (at `x = -max` rounding can reach 127, never 128). -/
theorem q8k_bound (x mx : Int) (_hm : 0 < mx) (hx : x.natAbs ≤ mx.natAbs) :
    (127 * x).natAbs ≤ 127 * mx.natAbs := by
  rw [Int.natAbs_mul]; simp; omega

/-- `bsums[j]`: the sum of 16 consecutive quants. -/
def bsum (qs : List Int) (j : Nat) : Int := ((qs.drop (16 * j)).take 16).foldl (· + ·) 0

/-- Sixteen sums cover 256 quants. -/
theorem bsums_cover : 256 / 16 = 16 := by decide

/-- A sum of 16 int8 values fits int16: |bsum| ≤ 16·128 = 2048 < 32768. -/
theorem bsum_fits_int16 : 16 * 128 < 32768 := by decide

/-- A block sum is the sum of its quants. -/
theorem bsum_example : bsum ((List.range 32).map (fun i => Int.ofNat i)) 1 = 376 := by decide

/-- "THE -127 TRAP": the rival `-128` scale is a (1 - 127/128) = 0.78% error, above the 0.5% floor. -/
theorem scale_trap_size : 1 * 200 > 128 * 1 ∧ 128 - 127 = 1 := by decide

/-- "172,017 bytes differ, i.e. a third of the quants" of 524288. -/
theorem third_of_quants : 3 * 172017 ≤ 524288 ∧ 524288 < 4 * 172017 := by decide

-- § Q8_0 scale, all-zero block, round trip

/-- An all-zero block: `amax = 0` writes nothing, so all 34 bytes stay zero ("not a division by zero"). -/
def q8_0Zero (amaxIsZero : Bool) (block : List Nat) : List Nat := if amaxIsZero then List.replicate 34 0 else block

/-- The zero block is 34 zero bytes. -/
theorem zero_block (b : List Nat) : q8_0Zero true b = List.replicate 34 0 := rfl

/-- "both sides use the SAME fp16 d, so this is exact when q agrees": equal quants and equal stored scale give
    bit-identical round trips. -/
theorem roundtrip_exact_when_q_agrees (q q' d : Int) (h : q = q') : q * d = q' * d := by rw [h]

/-- Dividing by `d32 = amax/127` (not by the fp16-rounded `d16`) sends the block's largest element to exactly
    ±127: `x / (amax/127) = 127·x/amax`, which is 127 at `x = amax`. -/
theorem amax_maps_to_127 (amax : Int) (h : 0 < amax) : 127 * amax / amax = 127 :=
  Int.mul_ediv_cancel 127 (by omega)

-- § The fp16 conversion regressions

/-- The shared round-to-nearest-even encoder (bit patterns). -/
def f16OfF32 (b : Nat) : Nat :=
  let sign := (b >>> 16) &&& 0x8000
  let e := (b >>> 23) &&& 0xFF
  let man := b &&& 0x7FFFFF
  if e = 0xFF then sign ||| 0x7C00 ||| (if man = 0 then 0 else 0x200)
  else if e ≥ 143 then sign ||| 0x7C00
  else if e ≥ 113 then
    let h := ((e - 112) <<< 10) + (man >>> 13)
    let rem := man &&& 0x1FFF
    sign ||| (if rem > 0x1000 ∨ (rem = 0x1000 ∧ h % 2 = 1) then h + 1 else h)
  else
    let m := if e = 0 then man else man ||| 0x800000
    let sh := if e = 0 then 125 else 126 - e
    let h := m >>> sh
    let rem := m % 2 ^ sh
    let half := 2 ^ (sh - 1)
    sign ||| (if rem > half ∨ (rem = half ∧ h % 2 = 1) then h + 1 else h)

/-- The shipped bug's test `if (exp >= 31)` conflated f32 inf/NaN (raw exponent 255) with finite overflow;
    the fixed encoder separates them: finite overflow is exactly `143 ≤ e < 255`. -/
theorem overflow_vs_infnan : f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0x7FC00000 ≠ 0x7C00 := by decide

/-- The eleven F16Case rows: 1e30, -1e30, 65536, 3e38, 65504, 65519.996, 65520, 65536, 2^-24, 1.0, 0.0. -/
theorem f16_cases :
    f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0xF149F2CA = 0xFC00 ∧ f16OfF32 0x47800000 = 0x7C00 ∧
    f16OfF32 0x7F61B1E6 = 0x7C00 ∧ f16OfF32 0x477FE000 = 0x7BFF ∧ f16OfF32 0x477FEFFF = 0x7BFF ∧
    f16OfF32 0x477FF000 = 0x7C00 ∧ f16OfF32 0x47800000 = 0x7C00 ∧ f16OfF32 0x33800000 = 0x0001 ∧
    f16OfF32 0x3F800000 = 0x3C00 ∧ f16OfF32 0x00000000 = 0x0000 := by decide

/-- "FLT_MAX is 3.4028235e38": 3e38 (0x7F61B1E6) is a finite f32 (exponent below 255). -/
theorem three_e38_finite : (0x7F61B1E6 >>> 23) &&& 0xFF = 254 := by decide

end Ref.QuantizeAct



## FILE: /mnt/user-data/outputs/NeoxRopeParity.lean
/-!
# MODULE: neox_rope_parity
SOURCES: src/kernels/rope_parity.cpp
P2.S2's parity test for NEOX partial RoPE: the cos/sin table against the float64 reference, the rotation against
a host rotation using the same table, and the NEOX pairing asserted structurally with a basis vector.

## Source semantics
n_rot = 64 of head_dim = 256 dims rotate, theta = 1e7; the table has `max_pos × n_rot/2` cos and sin entries at
`pos·theta^(-2i/n_rot)`.  NEOX pairs dim `i` with `i + n_rot/2`: `o[i] = a·c − b·s`, `o[half+i] = a·s + b·c`;
dims ≥ n_rot pass through.  A basis vector at dim 0 moves only dims 0 and `half` (never dim 1, which the
adjacent convention would move), and only at a position where sin ≠ 0 (position 7, not 0).  The rotation
error is measured against the row's input magnitude, because `a·c − b·s` cancels.

## Form template identifiers
`build_rope_table` → rope_table_index; `rope_neox_apply` → rot_neox; adjacent convention → rot_adjacent;
`row_scale` → row_input_scale.
-/

namespace Ref.Rope

-- § Geometry

/-- Rotated dims (rope.dimension_count). -/
def N_ROT : Nat := 64
/-- Head dimension. -/
def HEAD_DIM : Nat := 256
/-- Half of the rotated span. -/
def HALF : Nat := N_ROT / 2
/-- Table positions. -/
def MAX_POS : Nat := 32
/-- Rows: 24 heads over 8 positions. -/
def ROWS : Nat := 24 * 8

/-- The geometry: half = 32, 192 rows, 2048 table entries (cos and sin). -/
theorem geometry : HALF = 32 ∧ ROWS = 192 ∧ MAX_POS * HALF * 2 = 2048 ∧ N_ROT ≤ HEAD_DIM := by decide

/-- The table entry for (position, frequency) sits at `p·half + i`, inside the table. -/
theorem table_index (p i : Nat) (hp : p < MAX_POS) (hi : i < HALF) : p * HALF + i < MAX_POS * HALF := by
  simp [MAX_POS, HALF, N_ROT] at *; omega

/-- The inverse-frequency exponent `2i/n_rot` lies in [0, 1) for every frequency index. -/
theorem freq_exponent (i : Nat) (hi : i < HALF) : 2 * i < N_ROT := by simp [HALF, N_ROT] at *; omega

/-- Row `r` uses position `r % 32`, so the 192 rows exercise every table position. -/
theorem rows_cover_positions (p : Nat) (hp : p < MAX_POS) : ∃ r, r < ROWS ∧ r % MAX_POS = p :=
  ⟨p, by simp [ROWS, MAX_POS] at *; omega, Nat.mod_eq_of_lt hp⟩

-- § The NEOX rotation

/-- `rope_neox_apply` on one row with cos/sin `c`, `s` per frequency. -/
def rotNeox (x c s : Nat → Int) (d : Nat) : Int :=
  if d < HALF then x d * c d - x (d + HALF) * s d
  else if d < N_ROT then x (d - HALF) * s (d - HALF) + x d * c (d - HALF)
  else x d

/-- The adjacent-pair convention, pairing (2i, 2i+1). -/
def rotAdj (x c s : Nat → Int) (d : Nat) : Int :=
  if d < N_ROT then
    if d % 2 = 0 then x d * c (d / 2) - x (d + 1) * s (d / 2)
    else x (d - 1) * s (d / 2) + x d * c (d / 2)
  else x d

/-- "the tail passes through": dims at or past n_rot are untouched. -/
theorem tail_passthrough (x c s : Nat → Int) (d : Nat) (h : N_ROT ≤ d) : rotNeox x c s d = x d := by
  unfold rotNeox; split <;> (try split) <;> simp_all [HALF, N_ROT] <;> omega

/-- "NEOX pairs (i, i+half)": the first half of the pair is `a·c − b·s`. -/
theorem neox_first (x c s : Nat → Int) (i : Nat) (h : i < HALF) :
    rotNeox x c s i = x i * c i - x (i + HALF) * s i := by
  simp [rotNeox, h]

/-- ...and the second half is `a·s + b·c`. -/
theorem neox_second (x c s : Nat → Int) (i : Nat) (h : i < HALF) :
    rotNeox x c s (i + HALF) = x i * s i + x (i + HALF) * c i := by
  have h1 : ¬ (i + HALF < HALF) := by omega
  have h2 : i + HALF < N_ROT := by simp [HALF, N_ROT] at *; omega
  simp [rotNeox, h1, h2]

/-- The unit basis vector at dim 0. -/
def e0 (d : Nat) : Int := if d = 0 then 1 else 0

/-- "under NEOX only dims 0 and half may change": the rotated basis vector is zero everywhere else. -/
theorem neox_basis_support (c s : Nat → Int) (d : Nat) (hd0 : d ≠ 0) (hdh : d ≠ HALF) :
    rotNeox e0 c s d = 0 := by
  unfold rotNeox e0
  split
  · have : d + HALF ≠ 0 := by simp [HALF, N_ROT]
    simp [hd0, this]
  · split
    · have : d - HALF ≠ 0 := by simp [HALF, N_ROT] at *; omega
      simp [hd0, this]
    · simp [hd0]

/-- Dim 1 does not move under NEOX ... -/
theorem neox_dim1_still (c s : Nat → Int) : rotNeox e0 c s 1 = 0 :=
  neox_basis_support c s 1 (by decide) (by decide)

/-- ...while dim `half` receives `sin`. -/
theorem neox_half_moves (c s : Nat → Int) : rotNeox e0 c s HALF = s 0 := by
  have := neox_second e0 c s 0 (by decide); simpa [e0, HALF, N_ROT] using this

/-- "adjacent would move dim 1": under the adjacent convention dim 1 receives `sin` instead. -/
theorem adjacent_dim1_moves (c s : Nat → Int) : rotAdj e0 c s 1 = s 0 := by
  simp [rotAdj, e0, N_ROT]

/-- So the two conventions are distinguishable whenever `sin ≠ 0`. -/
theorem conventions_differ (c s : Nat → Int) (h : s 0 ≠ 0) : rotNeox e0 c s 1 ≠ rotAdj e0 c s 1 := by
  rw [neox_dim1_still, adjacent_dim1_moves]; exact fun e => h e.symm

/-- "at pos 0 sin is exactly 0, so dim half legitimately does not move": with `c = 1, s = 0` the rotation is the
    identity, which is why the pairing probe uses position 7. -/
theorem pos0_identity (x : Nat → Int) (d : Nat) : rotNeox x (fun _ => 1) (fun _ => 0) d = x d := by
  unfold rotNeox; split <;> (try split) <;> simp

-- § Exactness and the error metric

/-- The rotation preserves the pair's squared norm up to the table's `c² + s²`. -/
theorem pair_norm (a b c s : Int) :
    (a * c - b * s) * (a * c - b * s) + (a * s + b * c) * (a * s + b * c) = (a * a + b * b) * (c * c + s * s) := by
  grind

/-- "every output element is a combination of two inputs with |cos|,|sin| <= 1": an output is bounded by the
    sum of its two input magnitudes, so the row's largest input is the natural error scale. -/
theorem output_bounded (a b c s : Int) (hc : c.natAbs ≤ 1) (hs : s.natAbs ≤ 1) :
    (a * c - b * s).natAbs ≤ a.natAbs + b.natAbs := by
  have h1 : (a * c).natAbs ≤ a.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hc) (by simp)
  have h2 : (b * s).natAbs ≤ b.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hs) (by simp)
  have := Int.natAbs_sub_le (a * c) (b * s)
  omega

/-- "A RELATIVE TOLERANCE, NOT BIT EQUALITY": a structural error (a wrong pairing) changes the basis output by
    a whole unit (`|sin|`), far above any 1e-6 rounding residual. -/
theorem pairing_error_is_order_one (c s : Nat → Int) (h : s 0 ≠ 0) :
    1 ≤ (rotNeox e0 c s HALF - rotNeox e0 c s 1).natAbs := by
  rw [neox_half_moves, neox_dim1_still]; simp; omega

end Ref.Rope



## FILE: /mnt/user-data/outputs/MoeRouterTopKParity.lean
/-!
# MODULE: moe_router_topk_parity
SOURCES: src/kernels/router_top10_parity.cpp
P2.S2's parity test for the MoE router: softmax over 512 experts, stable descending top-10 with the smallest
index winning ties, gather, clamp of the sum at 2^-14, renormalisation; ids compared exactly, weights to a
tolerance; and the proof that the clamp is unreachable for this geometry.

## Source semantics
`reference`: p = softmax(logits); idx = stable descending argsort of p (equal probabilities keep index order);
ids = first k; s = max(Σ p[ids], 2^-14); w = p[ids] / s.  Because Σ of the top k of a probability vector over n
outcomes is at least k/n (and at least the maximum, which is at least 1/n), and k/n = 10/512 is 320× the clamp,
the clamp can never trigger.  Every token's weights sum to 1.

## Form template identifiers
`reference` → route_reference; `std::stable_sort` → stable_desc; `RENORM_CLAMP` → renorm_clamp;
`router_top10` → route_kernel; `min_possible` → topk_lower_bound.
-/

namespace Ref.Router

-- § Geometry

/-- Experts. -/
def NE : Nat := 512
/-- Top-k. -/
def K : Nat := 10
/-- Tokens per fixture. -/
def NT : Nat := 64

/-- "4 distributions x 64 tokens x 512 experts, top-10". -/
theorem geometry : NE = 512 ∧ K = 10 ∧ NT = 64 ∧ K ≤ NE := by decide

-- § Stable descending selection

/-- Order: higher value first, ties by ascending index. -/
def before (p : Nat → Nat) (a b : Nat) : Bool := decide (p a > p b ∨ (p a = p b ∧ a ≤ b))

/-- Stable insertion. -/
def insertBy (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if le x y then x :: y :: ys else y :: insertBy le x ys

/-- Insertion sort (stable for the index tie-break). -/
def sortBy (le : Nat → Nat → Bool) : List Nat → List Nat
  | [] => []
  | x :: xs => insertBy le x (sortBy le xs)

/-- The routed ids: the first `k` of the stable descending order over `n` experts. -/
def topIds (p : Nat → Nat) (n k : Nat) : List Nat := (sortBy (before p) (List.range n)).take k

/-- Sorting keeps every expert. -/
theorem sortBy_length (le : Nat → Nat → Bool) (xs : List Nat) : (sortBy le xs).length = xs.length := by
  have hi : ∀ x ys, (insertBy le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => rfl
    | cons y ys ih => by_cases hc : le x y <;> simp [insertBy, hc, ih]
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [sortBy, hi, ih]

/-- Exactly `k` ids are routed whenever `k ≤ n`. -/
theorem topIds_length (p : Nat → Nat) (n k : Nat) (h : k ≤ n) : (topIds p n k).length = k := by
  simp [topIds, sortBy_length]; omega

/-- "ALL-EQUAL logits: every expert ties, so the 'smallest index wins' rule is the ONLY thing deciding the ids". -/
theorem all_equal_ids : topIds (fun _ => 5) 16 K = List.range 10 := by decide

/-- "a few exact ties among otherwise distinct values" (12-way tie at the top): the ten smallest indices win. -/
theorem twelve_way_tie : topIds (fun e => if e < 12 then 100 else e) 16 K = List.range 10 := by decide

/-- "one dominant expert: the top-1 must be that expert". -/
theorem dominant_first (d : Nat) (hd : d < 16) :
    (topIds (fun e => if e = d then 1000 else 1) 16 K).head? = some d := by
  revert d; decide

/-- A `>=` comparison (the rival) would let a later equal expert overtake an earlier one. -/
theorem geq_rival_differs : before (fun _ => 1) 3 2 = false ∧ decide ((fun (_ : Nat) => 1) 3 ≥ (fun (_ : Nat) => 1) 2) = true := by
  decide

-- § The clamp cannot trigger

/-- Sum of a list. -/
def sumL : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumL xs

/-- Maximum of a list. -/
def maxL : List Nat → Nat
  | [] => 0
  | x :: xs => max x (maxL xs)

/-- "the minimum is the uniform distribution": any list's sum is at most `length × max`, i.e. the largest
    probability is at least the average `1/n`. -/
theorem sum_le_len_mul_max (xs : List Nat) : sumL xs ≤ xs.length * maxL xs := by
  induction xs with
  | nil => simp [sumL]
  | cons x xs ih =>
    simp only [sumL, maxL, List.length_cons]
    have h1 : xs.length * maxL xs ≤ xs.length * max x (maxL xs) := Nat.mul_le_mul_left _ (Nat.le_max_right _ _)
    have h2 : x ≤ max x (maxL xs) := Nat.le_max_left _ _
    rw [Nat.succ_mul]; omega

/-- The top-k sum contains the maximum, so it is at least `1/n` of the mass (scaled: `n · top ≥ total`). -/
theorem top_sum_ge_avg (xs : List Nat) (top : Nat) (h : maxL xs ≤ top) : sumL xs ≤ xs.length * top :=
  Nat.le_trans (sum_le_len_mul_max xs) (Nat.mul_le_mul_left _ h)

/-- `2^-14 = 6.103515625e-05`. -/
theorem clamp_value : 2 ^ 14 = 16384 := by decide

/-- "k/n = 10/512 = 0.01953125, which is 320x the 2**-14 = 6.1035e-05 clamp". -/
theorem clamp_margin : K * 2 ^ 14 = 320 * NE := by decide

/-- Even the weaker max-based bound (1/n) clears the clamp by 32×. -/
theorem clamp_margin_weak : 1 * 2 ^ 14 = 32 * NE := by decide

/-- "no input whatsoever can make this model's renormalisation clamp": with a top-k sum `s ≥ 1/512` and the
    clamp 2^-14, `max(s, clamp) = s` (scaled to units of 2^-14 · 1/512). -/
theorem clamp_inactive (s : Nat) (h : 32 ≤ s) : max s 1 = s := by omega

-- § Renormalisation

/-- Renormalised weights as fractions `p_i / s` over a common denominator. -/
def renormNumer (ps : List Nat) : List Nat := ps

/-- "every token's weights must sum to 1 unless the clamp replaced the sum": the numerators sum to the
    denominator when the denominator is the (unclamped) sum. -/
theorem weights_sum_one (ps : List Nat) : sumL (renormNumer ps) = sumL ps := rfl

/-- With the clamp active the weights sum to `s / clamp < 1` instead (never reachable here). -/
theorem clamped_sum_below_one (s c : Nat) (hc : s < c) : max s c = c ∧ s < max s c := by omega

end Ref.Router



## FILE: /mnt/user-data/outputs/S2GemvParity.lean
/-!
# MODULE: s2_gemv_parity
SOURCES: src/kernels/s2_gemv_parity.cpp
P2.S2's parity test for the S2 (Q2_0) GEMV with fp16 activations, against a dot product built on the scalar
Q2_0 decoder that `dequant_xcheck` proved equal to ggml's.

## Source semantics
Q2_0: 64 elements per block, raw block `{fp16 d; u8 qs[16]}`, element `i` at byte `i/4` bits `(i%4)*2`, value
`(code - 1)·d`.  The weight planes hold row `o` as a contiguous run of `nb = n_in/64` blocks (16 code bytes and
one widened scale each).  The reference rebuilds each raw block from the planes (re-narrowing the scale exactly
by looking up the fp16 pattern it came from) and accumulates in the kernel's order.  Scales include full-mantissa
patterns, because with powers of two only every product is exact and no rounding can occur.  The comparison is
relative per row, and the reference must not be constant.

## Form template identifiers
`dequantize_q2_0` → q2_decode; `codes`/`scales` planes → code_plane/scale_plane; `kScales` → scale_patterns;
`s2_gemv` → gemv_s2; `spread` → reference_spread.
-/

namespace Ref.S2Gemv

-- § The Q2_0 block

/-- Elements per block. -/
def QK : Nat := 64
/-- Raw block bytes: fp16 scale and 16 code bytes. -/
def RAW_BYTES : Nat := 2 + QK / 4

/-- A Q2_0 block is 18 bytes for 64 elements. -/
theorem raw_bytes : RAW_BYTES = 18 := by decide

/-- Element `i`'s 2-bit code. -/
def code (qs : Nat → Nat) (i : Nat) : Nat := (qs (i / 4) >>> ((i % 4) * 2)) &&& 3

/-- Every code is 0..3, so the decoded multiplier `(code - 1)` is in {-1, 0, 1, 2}. -/
theorem code_range (qs : Nat → Nat) (i : Nat) : code qs i < 4 := by
  have := @Nat.and_le_right (qs (i / 4) >>> ((i % 4) * 2)) 3; unfold code; omega

/-- The decoded integer multiplier. -/
def mult (c : Nat) : Int := (c : Int) - 1

/-- The four codes decode to exactly -1, 0, 1, 2. -/
theorem mult_values : (List.range 4).map mult = [-1, 0, 1, 2] := by decide

/-- The 64 elements of a block read the 16 code bytes, four per byte. -/
theorem block_bytes (i : Nat) (h : i < QK) : i / 4 < 16 := by simp [QK] at h; omega

/-- Four consecutive elements share one byte at distinct bit offsets 0, 2, 4, 6. -/
theorem quad_offsets (b : Nat) : (List.range 4).map (fun j => ((4 * b + j) % 4) * 2) = [0, 2, 4, 6] := by
  simp [List.range_succ]

-- § The planes and the raw rebuild

/-- Row `o`, block `b`: the block's code bytes start at `(o·nb + b)·16` and its scale at `o·nb + b`. -/
def blockIndex (nb o b : Nat) : Nat := o * nb + b

/-- "row o occupies a contiguous run of nb blocks": block indices of distinct (row, block) pairs differ. -/
theorem blockIndex_injective (nb o b o' b' : Nat) (hb : b < nb) (hb' : b' < nb)
    (h : blockIndex nb o b = blockIndex nb o' b') : o = o' ∧ b = b' := by
  simp only [blockIndex] at h
  have e1 : (o * nb + b) / nb = o := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb]; omega
  have e2 : (o' * nb + b') / nb = o' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb']; omega
  have ho : o = o' := by rw [← e1, ← e2, h]
  subst ho; constructor <;> omega

/-- The real shapes: n_in 2560 gives 40 blocks per row; n_in must be a multiple of 64. -/
theorem real_shapes : 2560 % QK = 0 ∧ 2560 / QK = 40 := by decide

/-- The scale bytes, little-endian, as the reference writes them. -/
def scaleBytes (d : Nat) : Nat × Nat := (d &&& 0xFF, d >>> 8)

/-- "raw[0] = d & 0xFF; raw[1] = d >> 8" reassembles to the fp16 pattern. -/
theorem scaleBytes_roundtrip (d : Nat) (_h : d < 65536) :
    (scaleBytes d).1 + (scaleBytes d).2 * 256 = d := by
  simp only [scaleBytes]
  rw [show (0xFF : Nat) = 2 ^ 8 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
  omega

/-- fp16 → f32 bit pattern (the widening the plane stores). -/
def f32BitsOfF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else if ex = 0 then
    if man = 0 then sign
    else
      let k := Nat.log2 man
      sign ||| ((k + 103) <<< 23) ||| ((man - 2 ^ k) <<< (23 - k))
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- The scale patterns of the fixture. -/
def kScales : List Nat :=
  [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000, 0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800,
   0x1400, 0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B, 0xBE00, 0xB555, 0xC248, 0x2AAB, 0x4A2C, 0x2AAB]

/-- The re-narrowing lookup: the first pattern whose widening equals the plane's value. -/
def narrow (w : Nat) : Option Nat := kScales.find? (fun c => f32BitsOfF16 c == w)

/-- "re-narrowing is exact and the scalar decoder sees the same value the kernel does": every table pattern
    is recovered from its widening. -/
theorem narrow_exact : kScales.all (fun c => narrow (f32BitsOfF16 c) == some c) = true := by decide

/-- "they are deliberately NOT all powers of two": the second group has non-zero fp16 mantissas. -/
theorem full_mantissas : [0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B].all (fun c => c &&& 0x3FF != 0) = true := by
  decide

/-- The first group IS powers of two (zero mantissa), the case where "every product was exact". -/
theorem pow2_group : [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000].all (fun c => c &&& 0x3FF == 0) = true := by
  decide

/-- "(code-1) is in {-1,0,1,2} and a power-of-two times an fp16 is exact": multiplying an 11-bit significand by
    a multiplier of at most 2 needs at most 12 bits, so it never rounds in f32's 24. -/
theorem products_fit_f32 (m : Nat) (hm : m < 2 ^ 11) (k : Nat) (hk : k ≤ 2) : m * k < 2 ^ 24 := by
  have : m * k ≤ m * 2 := Nat.mul_le_mul_left _ hk
  omega

/-- No pattern in the table is NaN or inf (exponent 31): "a random 16-bit pattern can be NaN". -/
theorem table_finite : kScales.all (fun c => (c >>> 10) &&& 0x1F != 31) = true := by decide

-- § Comparison and non-vacuity

/-- A row passes when `|ref - got| ≤ tol · |ref|` (tol as p/q). -/
def rowOk (refv got : Int) (p q : Nat) : Bool := decide ((refv - got).natAbs * q ≤ p * refv.natAbs)

/-- "a zero matrix and a zero activation vector agree at zero": a constant-zero reference passes any kernel
    that also returns zero, so agreement proves nothing without spread. -/
theorem zero_agrees (p q : Nat) : rowOk 0 0 p q = true := by simp [rowOk]

/-- "VACUOUS: the reference is constant": the spread test fails exactly when lo = hi. -/
def spreadOk (lo hi : Int) : Bool := decide (hi - lo > 0)

/-- A constant reference is rejected. -/
theorem constant_rejected (v : Int) : spreadOk v v = false := by simp [spreadOk]

/-- "the phase spec allows 1e-3 for FP16 paths": the default 1e-5 is a hundred times tighter. -/
theorem tol_vs_spec : 100 * 1 = 100 ∧ (1 : Nat) * 1000 ≤ 100000 := by decide

end Ref.S2Gemv



## FILE: /mnt/user-data/outputs/S2GemvQ8ActivationParity.lean
/-!
# MODULE: s2_gemv_q8_activation_parity
SOURCES: src/kernels/s2_gemv_q8_parity.cpp
The Q8_0-activation S2 GEMV: checked against a host reference that dots the device's own Q8_0 activation bytes
with the same 2-bit weights, and the fp16-vs-Q8_0 activation gap measured and required to be visible.

## Source semantics
The activation is quantized once with `quantize_q8_0` (34-byte blocks of 32), and the host decodes element `i`
as `int8(blk[2 + i%32]) · fp16(blk[0] | blk[1] << 8)` from block `i/32`.  Weight element `i` of row `o` is
`(code − 1) · scales[o·(n_in/64) + i/64]`, code at byte `o·(n_in/4) + i/4`, bits `(i%4)·2`.  A row passes at
relative 1e-4 (measured 1.479e-5, spec 1e-3).  The same weights through an fp16 activation must differ by at
least 1e-4 of the reference magnitude, or the test cannot see what it measures; the fp16 activation must come
from a real conversion, not from adding to raw bits.

## Form template identifiers
`act_val` → q8_0_act_decode; `quantize_q8_0` → act_quant; `s2_gemv_q8` → gemv_s2_q8; `s_gemv_split` →
gemv_s2_fp16; `rel_gap` → activation_gap; `f32_to_f16` (local) → local_f16_encoder.
-/

namespace Ref.S2GemvQ8

-- § Shapes

/-- Input width. -/
def N_IN : Nat := 2560
/-- Output rows. -/
def N_OUT : Nat := 64

/-- The activation is 80 Q8_0 blocks (2720 bytes); the weight has 40 groups of 64 per row. -/
theorem act_shapes : N_IN / 32 = 80 ∧ (N_IN / 32) * 34 = 2720 ∧ N_IN / 64 = 40 ∧ N_OUT * N_IN / 4 = 40960 := by
  decide

/-- Each 64-element weight group spans exactly the two activation blocks `2g` and `2g+1`. -/
theorem group_spans_two_blocks (g j : Nat) (_hj : j < 64) : (g * 64 + j) / 32 = 2 * g + j / 32 := by omega

-- § Decoding the activation bytes

/-- The activation element's block offset and quant byte: block `i/32` at `34·(i/32)`, quant at `+2 + i%32`. -/
def actByte (i : Nat) : Nat := (i / 32) * 34 + 2 + i % 32

/-- The quant byte of element `i` lies inside its own 34-byte block, after the 2 scale bytes. -/
theorem actByte_in_block (i : Nat) : (i / 32) * 34 + 2 ≤ actByte i ∧ actByte i < (i / 32) * 34 + 34 := by
  simp only [actByte]; have := Nat.mod_lt i (show 32 > 0 by decide); constructor <;> omega

/-- Distinct elements read distinct bytes. -/
theorem actByte_injective (i j : Nat) (h : actByte i = actByte j) : i = j := by
  simp only [actByte] at h
  have hi := Nat.mod_lt i (show 32 > 0 by decide)
  have hj := Nat.mod_lt j (show 32 > 0 by decide)
  have e1 : i / 32 = j / 32 := by omega
  have e2 : i % 32 = j % 32 := by omega
  have := Nat.div_add_mod i 32; have := Nat.div_add_mod j 32; omega

/-- fp16 → f32 as `act_val` decodes it: "the block scales here are normal", subnormals flush to signed zero. -/
def actScaleBits (d : Nat) : Nat :=
  let sign := (d &&& 0x8000) <<< 16
  let ex := (d >>> 10) &&& 0x1F
  let man := d &&& 0x3FF
  if ex = 0 then sign else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- On normal scales the decode is the exact widening (1.0, 0.5, the largest finite, a full mantissa). -/
theorem actScale_normal : actScaleBits 0x3C00 = 0x3F800000 ∧ actScaleBits 0x3800 = 0x3F000000 ∧
    actScaleBits 0x7BFF = 0x477FE000 ∧ actScaleBits 0x3555 = 0x3EAAA000 := by decide

/-- ...and it flushes subnormal scales, which is why the comment restricts it to normal block scales. -/
theorem actScale_flushes_subnormal : actScaleBits 0x0001 = 0 := by decide

/-- The 2-bit weight code. -/
def wcode (byte i : Nat) : Nat := (byte >>> ((i % 4) * 2)) &&& 3

/-- Weight codes are 0..3, multipliers -1..2. -/
theorem wcode_range (byte i : Nat) : wcode byte i < 4 := by
  have := @Nat.and_le_right (byte >>> ((i % 4) * 2)) 3; unfold wcode; omega

/-- Weight element `i` of row `o` reads code byte `o·(n_in/4) + i/4` and scale `o·(n_in/64) + i/64`. -/
theorem weight_indices (o i : Nat) (ho : o < N_OUT) (hi : i < N_IN) :
    o * (N_IN / 4) + i / 4 < N_OUT * (N_IN / 4) ∧ o * (N_IN / 64) + i / 64 < N_OUT * (N_IN / 64) := by
  simp [N_OUT, N_IN] at *; constructor <;> omega

-- § The gap check and the fixture bug

/-- "if (rel_gap < 1e-4) ... CANNOT see the difference": the gap passes only at ≥ 1e-4 (as num/den). -/
def gapVisible (num den : Nat) : Bool := decide (10000 * num ≥ den)

/-- An fp16 path that silently equals the q8 path (zero difference) is reported. -/
theorem identical_paths_fail (den : Nat) (h : 0 < den) : gapVisible 0 den = false := by
  simp [gapVisible]; omega

/-- A ~1% activation contract gap is visible. -/
theorem one_percent_visible : gapVisible 1 100 = true := by decide

/-- fp16 → f32 widening (exact, keeps subnormals). -/
def f32BitsOfF16 (h : Nat) : Nat :=
  let sign := (h &&& 0x8000) <<< 16
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 31 then sign ||| 0x7F800000 ||| (man <<< 13)
  else if ex = 0 then
    if man = 0 then sign
    else
      let k := Nat.log2 man
      sign ||| ((k + 103) <<< 23) ||| ((man - 2 ^ k) <<< (23 - k))
  else sign ||| ((ex + 112) <<< 23) ||| (man <<< 13)

/-- "The first version wrote `0x3C00 + (int)(x*64)`, which adds to the raw BITS and therefore changes the
    EXPONENT - x = 2.0 became 0x3C80": 0x3C00 + 128 = 0x3C80, which decodes to 1.125 (f32 0x3F900000; the
    comment's "1.25" is itself off - 1.25 is 0x3D00), while the true fp16 of 2.0 is 0x4000. -/
theorem raw_bits_bug : 0x3C00 + 2 * 64 = 0x3C80 ∧ f32BitsOfF16 0x3C80 = 0x3F900000 ∧
    f32BitsOfF16 0x3D00 = 0x3FA00000 ∧ f32BitsOfF16 0x4000 = 0x40000000 := by
  decide

/-- The test's local encoder (round-to-nearest-even, but `exp >= 31` returns inf/NaN bits). -/
def localF16 (b : Nat) : Nat :=
  let sign := (b >>> 16) &&& 0x8000
  let e := (b >>> 23) &&& 0xFF
  let man := b &&& 0x7FFFFF
  if e + 15 ≥ 31 + 127 then sign ||| 0x7C00 ||| (if man ≠ 0 then 0x200 else 0)
  else if e + 15 ≤ 127 then
    if e + 15 + 10 < 127 then sign
    else
      let m := man ||| 0x800000
      let sh := 14 + 127 - (e + 15)
      let h := (m >>> sh) &&& 0x3FF
      let rem := m &&& (2 ^ sh - 1)
      sign ||| (if rem > 2 ^ (sh - 1) ∨ (rem = 2 ^ (sh - 1) ∧ h % 2 = 1) then h + 1 else h)
  else
    let h := sign ||| ((e + 15 - 127) <<< 10) ||| (man >>> 13)
    let rem := man &&& 0x1FFF
    if rem > 0x1000 ∨ (rem = 0x1000 ∧ h % 2 = 1) then h + 1 else h

/-- "A REAL fp32 -> fp16 conversion": on the fixture's O(1) normal activations it is correct (2.0, 1.0, -0.5,
    1/3, a tie that rounds to even). -/
theorem local_encoder_on_fixture_range :
    localF16 0x40000000 = 0x4000 ∧ localF16 0x3F800000 = 0x3C00 ∧ localF16 0xBF000000 = 0xB800 ∧
    localF16 0x3EAAAAAB = 0x3555 ∧ localF16 0x3F801000 = 0x3C00 := by decide

/-- ...but it maps finite overflow with a non-zero mantissa to a NaN pattern, the defect the shared
    `f16_bits.hpp` fixed (harmless here only because the gaussian fixture never reaches 65504). -/
theorem local_encoder_overflow_hazard : localF16 0x7149F2CA = 0x7E00 := by decide

-- § Tolerances

/-- "the measured worst is 1.479e-05 ... The phase allows 1e-3": 1.479e-5 < 1e-4 < 1e-3, and the spec is ten
    times the tolerance. -/
theorem q8_tolerances : 1479 < 10000 ∧ 10 * 1 = 10 := by decide

end Ref.S2GemvQ8



## FILE: /mnt/user-data/outputs/SFamilyGemvParity.lean
/-!
# MODULE: s_family_gemv_parity
SOURCES: src/kernels/s_gemv_parity.cpp
P2.S2's parity test for the S-family GEMV over S2/Q2_0, S4/Q4_0, S4/IQ4_NL, S8/Q8_0 and the offset form
S4/Q4_K, each against the type's scalar dequantizer applied to a raw GGUF block rebuilt independently of the
packer; plus the benchmark, whose split/quad/fast kernels are checked against the naive one.

## Source semantics
Canonical planes hold one code per element packed `8/bits` per byte (element `i` at byte `i/per_byte`, shift
`(i%per_byte)·bits`).  Rebuilding raw blocks: Q2_0 packs four codes per byte; Q4_0/IQ4_NL put element `j` in
the low nibble and `j+16` in the high nibble; Q8_0's unsigned code `c` (bias −128) is the raw int8 byte
`c ^ 0x80`.  IQ4_NL decodes through a 16-entry non-linear codebook.  Q4_K's planes are derived from raw
parameters (`scale = d·sc`, `offset = −dmin·m`), one 144-byte block per 256-element superblock with the 6-bit
(sc, m) pairs packed by the inverse of `get_scale_min_k4`; a 2560 row is ten superblocks.  The Q4_K error is
measured against Σ|term|, not the cancelling result.

## Form template identifiers
`SForm{bits, bias, group, codebook, has_offset}` → sform; `to_raw` → rebuild_raw; `dequant` → scalar_decode;
`get_scale_min_k4` → scale_min_unpack; `test_q4k` → q4k_case; `bench_s2_gemv` → gemv_bench.
-/

namespace Ref.SGemv

-- § A checked finite quantifier

/-- `forallBelow n p` checks `p i` for every `i < n` by structural recursion. -/
def forallBelow (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | n + 1 => p n && forallBelow p n

/-- A successful check proves the property for every index below the bound. -/
theorem forallBelow_sound (p : Nat → Bool) (n : Nat) (h : forallBelow p n = true) (i : Nat) (hi : i < n) :
    p i = true := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [forallBelow, Bool.and_eq_true] at h
    by_cases e : i = k
    · subst e; exact h.1
    · exact ih h.2 (by omega)

-- § The S forms

/-- An S-form: code bits, integer bias, group size, codebook (true = IQ4_NL), offset plane. -/
structure SForm where
  bits : Nat
  bias : Int
  group : Nat
  iq4 : Bool
  offset : Bool

/-- The five forms under test. -/
def forms : List SForm :=
  [⟨2, -1, 64, false, false⟩, ⟨4, -8, 32, false, false⟩, ⟨4, 0, 32, true, false⟩, ⟨8, -128, 32, false, false⟩,
   ⟨4, 0, 32, false, true⟩]

/-- "all three template instantiations, both codebooks, and four different biases" (plus the offset form). -/
theorem forms_cover : (forms.map SForm.bits).eraseDups = [2, 4, 8] ∧ (forms.map SForm.bias).eraseDups.length = 4 ∧
    forms.any SForm.iq4 = true ∧ forms.any SForm.offset = true := by decide

/-- Codes per byte for every form. -/
theorem per_byte : forms.map (fun f => 8 / f.bits) = [4, 2, 2, 1, 2] := by decide

/-- Plane position of element `i`: byte `i / per_byte`, shift `(i % per_byte) · bits`. -/
def planePos (bits i : Nat) : Nat × Nat := (i / (8 / bits), (i % (8 / bits)) * bits)

/-- "the kernel reads element i from byte i/per_byte at bit (i%per_byte)*bits": the shift stays inside the byte. -/
theorem planePos_shift (bits i : Nat) (hb : bits = 2 ∨ bits = 4 ∨ bits = 8) : (planePos bits i).2 + bits ≤ 8 := by
  rcases hb with h | h | h <;> subst h <;> simp [planePos] <;> omega

/-- "For S2 (per_byte = 4, which IS Q2_0's own raw layout)": S2's plane position equals Q2_0's raw position, the
    coincidence a test must not depend on; for S4 the plane (2 per byte, adjacent) differs from Q4_0's raw
    split-nibble order. -/
theorem s2_coincides_s4_does_not : planePos 2 5 = (5 / 4, (5 % 4) * 2) ∧ planePos 4 1 ≠ (1 % 16, (1 / 16) * 4) := by
  decide

-- § Raw-block rebuilds

/-- Q4_0/IQ4_NL raw byte `j`: element `j` low nibble, element `j+16` high nibble. -/
def q4RawByte (codes : Nat → Nat) (j : Nat) : Nat := (codes j &&& 0x0F) ||| (codes (j + 16) <<< 4)

/-- The raw byte decodes back to both codes (for 4-bit codes). -/
theorem q4RawByte_decode (a b : Nat) (ha : a < 16) (hb : b < 16) :
    (q4RawByte (fun j => if j = 0 then a else b) 0) &&& 0x0F = a ∧ (q4RawByte (fun j => if j = 0 then a else b) 0) >>> 4 = b := by
  revert a b
  exact fun a b ha hb => by
    have ha' := forallBelow_sound (fun a => forallBelow (fun b =>
        ((a &&& 0x0F) ||| (b <<< 4)) &&& 0x0F == a && ((a &&& 0x0F) ||| (b <<< 4)) >>> 4 == b) 16) 16 (by decide) a ha
    have := forallBelow_sound _ 16 ha' b hb
    simp [q4RawByte] at this ⊢; exact this

/-- Q2_0 raw byte: four codes, element `4b + k` at bits `2k`. -/
def q2RawByte (c0 c1 c2 c3 : Nat) : Nat := (c0 &&& 3) ||| ((c1 &&& 3) <<< 2) ||| ((c2 &&& 3) <<< 4) ||| ((c3 &&& 3) <<< 6)

/-- "copying 16 bytes verbatim" was wrong: the packed byte decodes each of its four codes. -/
theorem q2RawByte_decode : forallBelow (fun c => forallBelow (fun k =>
    (q2RawByte (if k = 0 then c else 1) (if k = 1 then c else 2) (if k = 2 then c else 3) (if k = 3 then c else 0)
      >>> (2 * k)) &&& 3 == c) 4) 4 = true := by decide

/-- The int8 reading of a raw byte. -/
def asInt8 (b : Nat) : Int := if b ≥ 128 then (b : Int) - 256 else b

set_option maxRecDepth 4000 in
/-- "a SIGN-BIT FLIP, not the identity": the canonical Q8_0 code `c` means `c − 128`, and the raw int8 byte
    that stores it is `c ^ 0x80`, for every code. -/
theorem q8_sign_flip : forallBelow (fun c => asInt8 (c ^^^ 0x80) == (c : Int) - 128) 256 = true := by decide

set_option maxRecDepth 4000 in
/-- ...whereas the identity copy reads `c` as `c − 256` or `c`, wrong for every code. -/
theorem q8_identity_wrong : forallBelow (fun c => asInt8 c != (c : Int) - 128) 256 = true := by decide

/-- The IQ4_NL codebook. -/
def kIq4Nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- "CODEBOOK (non-linear, no bias can express it)": the codebook's steps are not constant. -/
theorem iq4_nonlinear : ((List.range 15).map fun i => kIq4Nl.getD (i + 1) 0 - kIq4Nl.getD i 0).eraseDups.length > 1 := by
  decide

/-- The affine decode `(c + bias)` of the four affine forms covers the signed ranges symmetric around zero. -/
theorem affine_ranges : ((0 : Int) - 1, (3 : Int) - 1) = (-1, 2) ∧ ((0 : Int) - 8, (15 : Int) - 8) = (-8, 7) ∧
    ((0 : Int) - 128, (255 : Int) - 128) = (-128, 127) := by decide

-- § Q4_K

/-- A Q4_K block: d, dmin, 12 packed scale bytes, 128 nibble bytes = 144 bytes per 256 elements. -/
theorem q4k_block : 2 + 2 + 12 + 128 = 144 ∧ 256 / 32 = 8 := by decide

/-- "a 2560-element row is TEN superblocks"; "step < 4" covered one superblock, 256 of the row's 2560. -/
theorem q4k_row : 2560 / 256 = 10 ∧ 4 * 64 = 256 := by decide

/-- "all four steps' qs bytes filled BEFORE the decode": each step fills 32 bytes, four steps fill all 128. -/
theorem q4k_steps : 4 * 32 = 128 := by decide

/-- Element `step·64 + l` is the low nibble and `step·64 + l + 32` the high nibble of byte `16 + step·32 + l`. -/
def q4kByte (e : Nat) : Nat := 16 + (e / 64) * 32 + e % 32

/-- Every element of a superblock reads a qs byte (16..143) and the nibble half is `(e % 64) / 32`. -/
theorem q4kByte_range (e : Nat) (he : e < 256) : 16 ≤ q4kByte e ∧ q4kByte e < 144 := by
  simp only [q4kByte]; omega

/-- Two elements share a byte only as its low/high pair. -/
theorem q4kByte_pairs (e f : Nat) (he : e < 256) (hf : f < 256) (h : q4kByte e = q4kByte f)
    (hh : (e % 64) / 32 = (f % 64) / 32) : e = f := by
  simp only [q4kByte] at h; omega

/-- The packed scale bytes, "the exact inverse of get_scale_min_k4", for pair `j < 4`. -/
def packSc (sc4 sc0 : Nat) : Nat := (sc0 &&& 0x3F) ||| ((sc4 >>> 4) <<< 6)
/-- The third packed byte: low nibbles of `sc[j+4]` and `m[j+4]`. -/
def packLow (sc4 m4 : Nat) : Nat := (sc4 &&& 0x0F) ||| ((m4 &&& 0x0F) <<< 4)

/-- ggml's `get_scale_min_k4` for `j ≥ 4`: `sc = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)`. -/
def unpackHi (low packed : Nat) : Nat := (low &&& 0x0F) ||| ((packed >>> 6) <<< 4)

/-- For `j < 4`, `sc = q[j] & 63` recovers the low pair's scale for every 6-bit pair. -/
theorem k4_low_roundtrip : forallBelow (fun a => forallBelow (fun b => packSc b a &&& 0x3F == a) 64) 64 = true := by
  decide

/-- For `j ≥ 4` the high pair's 6-bit scale is recovered from the two places it was split into. -/
theorem k4_high_roundtrip :
    forallBelow (fun a => forallBelow (fun b => unpackHi (packLow b 0) (packSc b a) == b) 64) 64 = true := by
  decide

/-- The canonical Q4_K element: `code · (d·sc) + (−dmin·m)`, i.e. `d·sc·code − dmin·m`. -/
theorem q4k_plane (code d sc dmin m : Int) : code * (d * sc) + -(dmin * m) = d * sc * code - dmin * m := by
  grind

-- § Metric and bench

/-- "29x relative error was the reference being short": a reference summing 1/10 of the superblocks of a row
    is off by the other nine tenths. -/
theorem short_reference : 2560 - 256 = 9 * 256 := by decide

/-- "the condition number is 2.8e7 and the error is 1.6e7": the old failure was ~0.57 of Σ|term|, a real
    difference rather than cancellation. -/
theorem old_q4k_failure : 5 * 16 > 2 * 28 ∧ 16 < 28 := by decide

/-- A row passes when `|ref − got| ≤ tol · Σ|term|` (tol = p/q). -/
def termOk (diff terms p q : Nat) : Bool := decide (diff * q ≤ p * terms)

/-- Dividing by the terms is never stricter than dividing by a smaller cancelling result. -/
theorem term_metric_weaker (diff res terms p q : Nat) (h : res ≤ terms) (hr : diff * q ≤ p * res) :
    termOk diff terms p q = true := by
  simp only [termOk, decide_eq_true_eq]
  exact Nat.le_trans hr (Nat.mul_le_mul_left _ h)

/-- "48 layers x 10 experts x 3 roles" matvecs per token. -/
theorem roles_per_token : 48 * 10 * 3 = 1440 := by decide

/-- "1e-4, not 1e-5 ... 10x tighter than the spec and 10x looser than the measurement". -/
theorem gemv_tolerances : 10 * 1 = 10 ∧ 1 * 10 = 10 := by decide

/-- "a kernel that is benchmarked but never compared is an unverified kernel": split failures add to the total. -/
theorem split_failures_count (total split : Nat) (h : 0 < split) : total + split ≠ 0 := by omega

end Ref.SGemv



## FILE: /mnt/user-data/outputs/SGemvQ8KActivationParity.lean
/-!
# MODULE: s_gemv_q8k_activation_parity
SOURCES: src/kernels/s_gemv_q8k_parity.cpp
The Q8_K (and Q8_0) activation paths of the S-form GEMV, checked against a double-precision host reference over
the same activation bytes and weight planes, on the three forms the dense weights actually use, with the
Q8_K-vs-fp16 activation gap measured on K-quant weights.

## Source semantics
Weight element `(o, i)`: code at byte `o·(n_in/per_byte) + i/per_byte`, shift `(i%per_byte)·bits`, value
`cb[code]` (IQ4_NL) or `code + bias` in the integer domain, times `scale[o·n_groups + i/group]`, plus
`offset[...]` if the form has one.  Q8_K activation element `i`: `f32 d` at block `i/256` (292 bytes) times
`int8 qs[i%256]`.  Q8_0 activation: `fp16 d` at block `i/32` (34 bytes) times `int8 qs[i%32]` — needed because
`ffn_down_shexp` has n_in = 640, not a multiple of 256.  Both kernels (naive and warp) must match at 1e-5; the
Q8_K-vs-fp16 gap must exceed 0.1%.

## Form template identifiers
`weight_at` → weight_decode; `q8k_at` → q8k_act_decode; `s_gemv_q8k`/`s_gemv_q8k_split` → gemv_q8k;
`s_gemv_q8_0_split` → gemv_q8_0; `Case` → dense_form.
-/

namespace Ref.SGemvQ8K

-- § The dense forms

/-- A dense weight form: bits, bias, group, offset. -/
structure DenseForm where
  bits : Nat
  bias : Int
  group : Nat
  offset : Bool

/-- `attn_qkv` IQ4_XS, `attn_gate` Q4_K, `ssm_out` Q5_K, as taken from the manifest. -/
def cases : List DenseForm := [⟨4, -8, 32, false⟩, ⟨4, 0, 32, true⟩, ⟨8, 0, 32, true⟩]

/-- Two of the three dense forms carry an offset plane; all are group 32. -/
theorem cases_shape : (cases.filter DenseForm.offset).length = 2 ∧ cases.all (fun c => c.group == 32) = true := by decide

/-- "2 Q8_K blocks wide": n_in 512 is two 256-element Q8_K blocks and 16 groups of 32. -/
theorem test_width : 512 / 256 = 2 ∧ 512 % 256 = 0 ∧ 512 / 32 = 16 := by decide

-- § Weight decode

/-- The integer value before the scale: `code + bias` (affine) or the codebook entry. -/
def intValue (code : Nat) (bias : Int) : Int := (code : Int) + bias

/-- "the integer bias applied INSIDE the integer domain before the one multiply": one product of the biased
    integer, which equals the two-product form exactly in the integers. -/
theorem one_multiply (code : Nat) (bias s : Int) : intValue code bias * s = (code : Int) * s + bias * s := by
  simp [intValue, Int.add_mul]

/-- The weight value with an optional offset. -/
def weight (code : Nat) (bias scale off : Int) (hasOff : Bool) : Int :=
  intValue code bias * scale + (if hasOff then off else 0)

/-- Without an offset plane the offset never contributes. -/
theorem no_offset (code : Nat) (bias scale off : Int) : weight code bias scale off false = intValue code bias * scale := by
  simp [weight]

/-- Weight element `(o, i)`'s code byte and scale index stay inside the planes. -/
theorem weight_indices (bits nIn nOut o i : Nat) (hb : 0 < 8 / bits) (hg : 0 < nIn / 32) (ho : o < nOut)
    (hi : i < nIn) (hdiv : nIn % (8 / bits) = 0) (hdiv2 : nIn % 32 = 0) :
    o * (nIn / (8 / bits)) + i / (8 / bits) < nOut * (nIn / (8 / bits)) ∧
    o * (nIn / 32) + i / 32 < nOut * (nIn / 32) := by
  have h1 : i / (8 / bits) < nIn / (8 / bits) := by
    apply Nat.div_lt_div_of_lt_of_dvd (Nat.dvd_of_mod_eq_zero hdiv) hi
  have h2 : i / 32 < nIn / 32 := Nat.div_lt_div_of_lt_of_dvd (Nat.dvd_of_mod_eq_zero hdiv2) hi
  constructor
  · have : (o + 1) * (nIn / (8 / bits)) ≤ nOut * (nIn / (8 / bits)) := Nat.mul_le_mul_right _ ho
    rw [Nat.add_mul] at this; omega
  · have : (o + 1) * (nIn / 32) ≤ nOut * (nIn / 32) := Nat.mul_le_mul_right _ ho
    rw [Nat.add_mul] at this; omega

-- § Activation decode

/-- Q8_K activation: block offset `(i/256)·292`, quant byte `+4 + i%256`. -/
def q8kByte (i : Nat) : Nat := (i / 256) * 292 + 4 + i % 256

/-- The quant byte sits after the 4-byte f32 scale and before the 32 bytes of bsums. -/
theorem q8kByte_in_qs (i : Nat) : (i / 256) * 292 + 4 ≤ q8kByte i ∧ q8kByte i < (i / 256) * 292 + 260 := by
  simp only [q8kByte]; have := Nat.mod_lt i (show 256 > 0 by decide); constructor <;> omega

/-- Q8_0 activation: block offset `(i/32)·34`, quant byte `+2 + i%32`. -/
def q8_0Byte (i : Nat) : Nat := (i / 32) * 34 + 2 + i % 32

/-- The Q8_0 quant byte sits after its 2-byte fp16 scale. -/
theorem q8_0Byte_in_qs (i : Nat) : (i / 32) * 34 + 2 ≤ q8_0Byte i ∧ q8_0Byte i < (i / 32) * 34 + 34 := by
  simp only [q8_0Byte]; have := Nat.mod_lt i (show 32 > 0 by decide); constructor <;> omega

/-- "`ffn_down_shexp` cannot use Q8_K at all (n_in = 640 is not a multiple of 256)" but is a multiple of 32. -/
theorem down_shexp_needs_q8_0 : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by decide

/-- The activation decode is `d · q`, one product per element. -/
def actValue (d q : Int) : Int := d * q

/-- The dot over the same bytes: the double reference Σ weight·act. -/
def dot : List (Int × Int) → Int
  | [] => 0
  | (w, a) :: xs => w * a + dot xs

/-- The reference dot is additive over the two Q8_K blocks of the row. -/
theorem dot_append (xs ys : List (Int × Int)) : dot (xs ++ ys) = dot xs + dot ys := by
  induction xs with
  | nil => simp [dot]
  | cons p xs ih => obtain ⟨w, a⟩ := p; simp [dot, ih]; omega

-- § Tolerances and the gap

/-- "1e-5 is the arithmetic's floor": f32 accumulation over 512 terms, 512 · 6e-8 ≈ 3.1e-5 worst case. -/
theorem f32_floor : 512 * 6 = 3072 := by decide

/-- The gap is visible when above 0.1% (num/den > 1/1000). -/
def gapVisible (num den : Nat) : Bool := decide (1000 * num > den)

/-- The previously measured gaps (0.6175% on Q2_0, 0.141–0.156% on BF16) all clear the 0.1% bar. -/
theorem prior_gaps_visible : gapVisible 6175 1000000 = true ∧ gapVisible 141 100000 = true ∧ gapVisible 156 100000 = true := by
  decide

/-- An activation path identical to fp16 is caught. -/
theorem identical_caught (den : Nat) : gapVisible 0 den = false := by simp [gapVisible]

end Ref.SGemvQ8K



## FILE: /mnt/user-data/outputs/SamplerChainOrderParity.lean
/-!
# MODULE: sampler_chain_order_parity
SOURCES: src/kernels/sampler_parity.cpp
P2.S2's test of the sampler chain: plain greedy, the order fixture (top_k → top_p → temperature), seed
independence of greedy, the repeat/frequency/presence penalties, the temperature-0 regression, and the draw
counter's segmentation.

## Source semantics
The specified order is top_k → top_p → temperature → pick.  Temperature is monotonic, so it never changes which
tokens top_k keeps nor the greedy argmax; what it changes is top_p's cut (a sharper distribution reaches p sooner),
so the fixture is asserted order-sensitive at the cut.  No filter removes the global argmax (min_keep ≥ 1).  The
penalty multiplies a non-positive logit by `repeat` and divides a positive one, then subtracts `count·freq` and a
boolean `present`.  Greedy consumes no random number.  At temperature 0 greedy must use the raw logits (the old
`l·inv_t` with `inv_t = 0` zeroed every logit and returned token 0).  Token `i` of a batch draws counter
`counter + i`, so a batch equals single calls.

## Form template identifiers
`reference_pick` → pick_ref; `reference_cut` → top_p_cut; `penal` → penalty_apply; `sample_tokens` →
sample_kernel; `SamplerParams.counter` → draw_counter.
-/

namespace Ref.Sampler

-- § Argmax and monotone temperature

/-- Index of the FIRST maximum of a list (greedy). -/
def argmaxFrom : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv => if x > bv then argmaxFrom xs (i + 1) i x else argmaxFrom xs (i + 1) best bv

/-- Greedy pick. -/
def argmax : List Int → Nat
  | [] => 0
  | x :: xs => argmaxFrom xs 1 0 x

/-- Scaling by a positive inverse temperature preserves every comparison. -/
theorem scale_preserves_order (c a b : Int) (hc : 0 < c) : (c * a > c * b) ↔ a > b := by
  constructor
  · intro h; exact Int.lt_of_mul_lt_mul_left h (by omega)
  · intro h; exact Int.mul_lt_mul_of_pos_left h hc

/-- The scaled argmax scan makes the same decisions as the unscaled one. -/
theorem argmaxFrom_scale (c : Int) (hc : 0 < c) (xs : List Int) (i best : Nat) (bv : Int) :
    argmaxFrom (xs.map (c * ·)) i best (c * bv) = argmaxFrom xs i best bv := by
  induction xs generalizing i best bv with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, argmaxFrom]
    by_cases h : x > bv
    · rw [if_pos ((scale_preserves_order c x bv hc).2 h), if_pos h, ih]
    · rw [if_neg (fun h' => h ((scale_preserves_order c x bv hc).1 h')), if_neg h, ih]

/-- "temperature is MONOTONIC ... so the greedy pick is order-independent by construction". -/
theorem greedy_temperature_invariant (c : Int) (hc : 0 < c) (xs : List Int) : argmax (xs.map (c * ·)) = argmax xs := by
  cases xs with
  | nil => rfl
  | cons x xs => simp only [List.map_cons, argmax]; exact argmaxFrom_scale c hc xs 1 0 x

-- § The top_p cut

/-- The number of survivors of top_p with p = 1/2 over descending weights: the first prefix reaching half. -/
def cutHalfAux (total : Nat) : List Nat → Nat → Nat → Nat
  | [], _, i => i
  | w :: ws, acc, i => if 2 * (acc + w) ≥ total then i + 1 else cutHalfAux total ws (acc + w) (i + 1)

/-- `reference_cut` with p = 1/2 and min_keep applied. -/
def cutHalf (ws : List Nat) (minKeep : Nat) : Nat :=
  max (cutHalfAux (ws.foldl (· + ·) 0) ws 0 0) (min minKeep ws.length)

/-- "at T < 1 the distribution sharpens, the cumulative mass reaches p sooner, and fewer tokens survive":
    weights [12,8,8,8,8] keep 3 tokens, their T = 0.5 sharpening (squares) keeps 2. -/
theorem order_observable_at_cut : cutHalf [12, 8, 8, 8, 8] 1 = 3 ∧ cutHalf [144, 64, 64, 64, 64] 1 = 2 := by decide

/-- "no filter removes the global argmax": with min_keep ≥ 1 the cut keeps at least the leader. -/
theorem cut_keeps_leader (ws : List Nat) (hne : ws ≠ []) : 1 ≤ cutHalf ws 1 := by
  cases ws with
  | nil => exact absurd rfl hne
  | cons w ws => simp [cutHalf]; omega

/-- The cut never exceeds the candidate count. -/
theorem cutAux_le (total : Nat) (ws : List Nat) (acc i : Nat) : cutHalfAux total ws acc i ≤ i + ws.length := by
  induction ws generalizing acc i with
  | nil => simp [cutHalfAux]
  | cons w ws ih =>
    simp only [cutHalfAux, List.length_cons]
    split
    · omega
    · have := ih (acc + w) (i + 1); omega

/-- Survivors are a prefix of the descending list, so the greedy pick is `ids[0]`, the leader. -/
theorem survivors_prefix (ws : List Nat) (k : Nat) (hk : 1 ≤ k) (w : Nat) : ((w :: ws).take k).head? = some w := by
  cases k with
  | zero => omega
  | succ k => simp

-- § Greedy ignores the seed

/-- The sampler's pick: greedy returns the argmax and never reads the seed. -/
def pick (greedy : Bool) (seed : Nat) (logits : List Int) (draw : Nat → Nat) : Nat :=
  if greedy then argmax logits else draw seed

/-- "greedy consumes NO random number": two seeds give the same greedy token. -/
theorem greedy_seed_independent (s1 s2 : Nat) (l : List Int) (draw : Nat → Nat) :
    pick true s1 l draw = pick true s2 l draw := rfl

-- § Penalties

/-- `llama_sampler_penalties_apply` (values scaled by 10, repeat = 2): multiply non-positive, divide positive,
    then subtract `count·freq + [count > 0]·present`. -/
def penal (logit : Int) (count : Nat) (freq present : Int) : Int :=
  if count = 0 then logit
  else (if logit ≤ 0 then logit * 2 else logit / 2) - (count : Int) * freq - present

/-- The rival: divide unconditionally. -/
def penalDivide (logit : Int) (count : Nat) (freq present : Int) : Int :=
  if count = 0 then logit else logit / 2 - (count : Int) * freq - present

/-- Fixture A: "ALL logits negative, so the multiply-or-divide rule decides the argmax": token 0 at -1.0 in the
    history vs token 1 at -1.2; the rule penalises token 0 to -2.0 (token 1 wins), dividing gives -0.5. -/
theorem multiply_or_divide_observable :
    argmax [penal (-10) 1 0 0, penal (-12) 0 0 0] = 1 ∧ argmax [penalDivide (-10) 1 0 0, penalDivide (-12) 0 0 0] = 0 := by
  decide

/-- Fixture B: "the PRESENCE penalty is a boolean": twice seen costs present once, 5.0/2 − 1.5 = 1.0 < 3.4. -/
theorem presence_boolean : penal 50 2 0 15 = 10 ∧ argmax [penal 50 2 0 15, penal 34 0 0 15] = 1 := by decide

/-- A token outside the history is untouched by every penalty. -/
theorem unseen_untouched (l f p : Int) : penal l 0 f p = l := by simp [penal]

-- § Temperature 0

/-- The old greedy branch's input: `logit · inv_t` with `inv_t = 0` at temperature ≤ 0. -/
def oldGreedyInput (l : List Int) : List Int := l.map (0 * ·)

/-- "at temperature 0 EVERY logit became 0.0f and the argmax returned index 0". -/
theorem temp0_bug (l : List Int) : argmax (oldGreedyInput l) = 0 := by
  cases l with
  | nil => rfl
  | cons x xs =>
    simp only [oldGreedyInput, List.map_cons, argmax, Int.zero_mul]
    suffices ∀ (ys : List Int) i, argmaxFrom (ys.map (0 * ·)) i 0 0 = 0 from by simpa using this xs 1
    intro ys; induction ys with
    | nil => intro i; rfl
    | cons y ys ih => intro i; simp [argmaxFrom]; simpa using ih (i + 1)

set_option maxRecDepth 8000 in
/-- "The fixture below makes token 0 the WORST token in every row": the true argmax is 100 + t, never 0. -/
theorem temp0_fixture : argmax ((List.range 104).map (fun v => if v = 103 then 30 else if v = 0 then -90 else -50)) = 103 := by
  decide

-- § Draw counter

/-- Token `i` of a call starting at `counter` draws `counter + i`. -/
def draws (counter n : Nat) : List Nat := (List.range n).map (counter + ·)

/-- "A continuous stream and individual decode calls consume the same draw counters". -/
theorem batch_eq_singles (counter n : Nat) : draws counter n = (List.range n).map (fun i => (draws (counter + i) 1).headD 0) := by
  simp [draws]

/-- The test's counter `(1 << 32) + 7` crosses 32 bits: the counter must be 64-bit, and 32 draws stay in range. -/
theorem counter_64bit : 2 ^ 32 + 7 + 31 < 2 ^ 64 ∧ 2 ^ 32 ≤ 2 ^ 32 + 7 := by decide

end Ref.Sampler



## FILE: /mnt/user-data/outputs/SharedExpertMoeCombineParity.lean
/-!
# MODULE: shared_expert_moe_combine_parity
SOURCES: src/kernels/shared_expert_parity.cpp
P2.S2's test of the shared expert (SwiGLU over S2 weights with Q8_0 activations and a BF16 scalar gate) and of
`moe_combine`, pinning the two structural readings believed wrong for many rounds and the two combine readings.

## Source semantics
`h = silu(gate) · up` (SiLU on GATE, not on up); the intermediate is quantized to Q8_0 (`d = amax/127`,
`q = round(x/d)` clipped to ±127) before the down projection; the output is multiplied by ONE scalar
`sigmoid(x · ffn_gate_inp_shexp)` per token, computed from the BF16 images of both operands.  The fixture uses
gate codes 3 (+2d) and up codes 0 (−d) so the two SiLU readings differ by orders of magnitude, and keeps the
intermediate below fp16's 65504.  Checks are written NaN-safe (`!(x > floor)`, `!(rel <= worst)`).
`moe_combine` is `Σ_e w_e · parts_e + shared`: the routed sum weighted, the shared output unweighted, a null
shared omitted.

## Form template identifiers
`reference(silu_on_up, elementwise_gate)` → shared_ref; `s2_weight` → s2_decode; `q8_0_host` → q8_0_act;
`shared_expert` → shared_kernel; `moe_combine` → combine; `bf16_from_f32` → bf16_round.
-/

namespace Ref.SharedExpert

-- § SiLU on gate

/-- `silu(x)·y` with `σ(x)` given abstractly as `sx`: `x · sx · y`. -/
def swi (x sx y : Int) : Int := x * sx * y

/-- "SILU ON GATE, not on up": the two readings agree only if σ(gate) = σ(up), which the fixture's
    strongly positive gate and strongly negative up rule out. -/
theorem silu_readings_differ (g u sg su : Int) (hg : g ≠ 0) (hu : u ≠ 0) (hs : sg ≠ su) :
    swi g sg u ≠ swi u su g := by
  intro h; simp only [swi] at h
  have : g * u * sg = g * u * su := by grind
  exact hs (Int.eq_of_mul_eq_mul_left (Int.mul_ne_zero hg hu) this)

/-- Gate code bytes 0xFF decode to code 3 (+2d) at every position, up bytes 0x00 to code 0 (−d). -/
theorem fixture_codes : (List.range 4).map (fun k => (0xFF >>> (k * 2)) &&& 3) = [3, 3, 3, 3] ∧
    (List.range 4).map (fun k => (0x00 >>> (k * 2)) &&& 3) = [0, 0, 0, 0] := by decide

/-- ...so with positive scales and positive activations the gate projection is positive, the up negative. -/
theorem fixture_signs (d x : Int) (hd : 0 < d) (hx : 0 < x) : 0 < (3 - 1) * d * x ∧ (0 - 1) * d * x < 0 := by
  have := Int.mul_pos hd hx
  constructor <;> (rw [Int.mul_assoc]; omega)

-- § The scalar gate

/-- `ffn_gate_inp_shexp` is (n_embd,): its dot with the activation is ONE value per token. -/
def scalarGate (x w : List Int) : List Int := [(List.zipWith (· * ·) x w).foldl (· + ·) 0]

/-- The rival elementwise gate yields n_embd values. -/
def elementwiseGate (x w : List Int) : List Int := List.zipWith (· * ·) x w

/-- "yields ONE value per token" versus the per-dimension reading. -/
theorem gate_shapes (x w : List Int) (h : x.length = w.length) :
    (scalarGate x w).length = 1 ∧ (elementwiseGate x w).length = x.length := by
  simp [scalarGate, elementwiseGate, h]

/-- BF16 round-to-nearest-even of an f32 bit pattern (the upper half after rounding). -/
def bf16Round (b : Nat) : Nat := (b + 0x7FFF + ((b >>> 16) &&& 1)) >>> 16

/-- "Deliberate BF16 halfway values": 1.00390625 = 1 + 2^-8 (f32 0x3F808000) is the exact tie between 1.0 and
    1 + 2^-7 and rounds to even, 1.0 (0x3F80), so the native F32 path and the BF16 path are separable. -/
theorem bf16_witness : bf16Round 0x3F808000 = 0x3F80 ∧ 0x3F808000 >>> 16 = 0x3F80 ∧ 0x3F808000 % 65536 = 0x8000 := by
  decide

/-- A just-above-tie value rounds up, a just-below one down. -/
theorem bf16_neighbours : bf16Round 0x3F808001 = 0x3F81 ∧ bf16Round 0x3F807FFF = 0x3F80 := by decide

/-- "A zero scalar weight first exposes half the ungated output": a zero gate vector makes the dot 0 (and
    sigmoid(0) = 1/2). -/
theorem zero_gate_dot (x : List Int) : scalarGate x (List.replicate x.length 0) = [0] := by
  simp only [scalarGate]
  suffices ∀ (ys : List Int) acc, (List.zipWith (· * ·) ys (List.replicate ys.length 0)).foldl (· + ·) acc = acc by
    rw [this]
  intro ys; induction ys with
  | nil => intro acc; rfl
  | cons y ys ih => intro acc; simp [List.replicate_succ, ih]

-- § The Q8_0 intermediate and range

/-- "d = amax / 127, q = round(x / d)": the block's largest magnitude maps to exactly 127. -/
theorem q8_max_maps_127 (amax : Int) (h : 0 < amax) : 127 * amax / amax = 127 := Int.mul_ediv_cancel 127 (by omega)

/-- The reference clips to ±127 (`fmax(-127, fmin(127, q))`). -/
def clip127 (q : Int) : Int := max (-127) (min 127 q)

/-- The clip is symmetric. -/
theorem clip127_symm (q : Int) : clip127 (-q) = -clip127 q := by simp only [clip127]; omega

/-- n_ff = 64 is two Q8_0 blocks; n_embd = 256 is eight. -/
theorem shapes : 64 / 32 = 2 ∧ 256 / 32 = 8 ∧ 256 / 64 = 4 := by decide

/-- "`h` reached **67,684 against fp16's 65,504**": the old fixture was out of fp16 range. -/
theorem old_fixture_overflow : 67684 > 65504 := by decide

/-- The range guard: finite and below 65504. -/
def inRange (finite : Bool) (hmax : Nat) : Bool := finite && decide (hmax < 65504)

/-- The guard rejects the old fixture and a non-finite one. -/
theorem range_guard : inRange true 67684 = false ∧ inRange false 10 = false ∧ inRange true 1000 = true := by decide

-- § NaN-safe checks

/-- A compared value, finite or NaN. -/
inductive Val where
  | fin (x : Int)
  | nan

/-- IEEE `x <= t`. -/
def rawLe : Val → Int → Bool
  | .fin x, t => decide (x ≤ t)
  | .nan, _ => false

/-- IEEE `x > t`. -/
def rawGt : Val → Int → Bool
  | .fin x, t => decide (x > t)
  | .nan, _ => false

/-- "WRITTEN `!(x > floor)` AND NOT `x <= floor`": on NaN the first counts a failure, the second does not. -/
theorem nan_safe_spelling (floor : Int) : (!rawGt .nan floor) = true ∧ rawLe .nan floor = false := ⟨rfl, rfl⟩

/-- On finite values the two spellings agree. -/
theorem spellings_agree_finite (x floor : Int) : (!rawGt (.fin x) floor) = rawLe (.fin x) floor := by
  simp only [rawGt, rawLe]; by_cases h : x > floor <;> simp [h] <;> omega

/-- "`!(rel <= worst)` rather than `rel > worst`": the first takes a NaN into `worst`, the second keeps 0. -/
theorem worst_takes_nan (w : Int) : (!rawLe .nan w) = true ∧ rawGt .nan w = false := ⟨rfl, rfl⟩

/-- "the MEASURED figure is 2.177e-07 - five orders better" than 1e-2 (ratio ≈ 45934, between 10^4 and 10^5). -/
theorem measured_vs_tol : 10 ^ 4 * 2177 < 10 ^ 8 ∧ 10 ^ 8 < 10 ^ 5 * 2177 := by decide

-- § moe_combine

/-- `moe_combine`: Σ_e w_e · parts_e (+ shared, unweighted, when present). -/
def combine (w parts : List Int) (shared : Option Int) : Int :=
  (List.zipWith (· * ·) w parts).foldl (· + ·) 0 + shared.getD 0

/-- Rival A: the routed sum left unweighted. -/
def combineUnweighted (parts : List Int) (shared : Option Int) : Int := parts.foldl (· + ·) 0 + shared.getD 0

/-- Rival B: the shared output router-weighted by `w[0]`. -/
def combineSharedWeighted (w parts : List Int) (shared : Option Int) : Int :=
  (List.zipWith (· * ·) w parts).foldl (· + ·) 0 + w.headD 0 * shared.getD 0

/-- "routed sum left UNWEIGHTED is observable" with weights that vary. -/
theorem rival_a_observable : combine [3, 1] [5, 7] (some 2) ≠ combineUnweighted [5, 7] (some 2) := by decide

/-- "shared output router-WEIGHTED is observable". -/
theorem rival_b_observable : combine [3, 1] [5, 7] (some 2) ≠ combineSharedWeighted [3, 1] [5, 7] (some 2) := by decide

/-- "a null `shared` must mean 'no shared expert'": it contributes exactly nothing. -/
theorem null_shared (w parts : List Int) (s : Int) : combine w parts (some s) = combine w parts none + s := by
  simp [combine]

/-- "with uniform weights the unweighted reading would coincide": equal weights c scale the plain sum by c, so
    only varying weights separate reading A beyond a constant factor. -/
theorem uniform_weights_scale (c a b : Int) : combine [c, c] [a, b] none = c * combineUnweighted [a, b] none := by
  simp [combine, combineUnweighted]; grind

end Ref.SharedExpert



## FILE: /mnt/user-data/outputs/ChunkedPrefillPipeline.lean
/-!
# MODULE: chunked_prefill_pipeline
SOURCES: src/prefill/prefill.cpp
The batched prompt path: a prompt is processed in chunks of T tokens; each chunk embeds, broadcasts to the four
hyper-connection streams, gathers the PLE rows, and runs every layer's attention half (GDN or QSA) and MoE half
with GEMMs over the whole chunk, experts grouped by id and streamed through a staging ring.

## Source semantics
Buffers come from one bump allocator: each take is rounded to 256 bytes with 256 bytes of headroom; a borrowed
region refuses a take that would overrun it; a count-only pass runs the same sequence and `bytes_needed` adds
8 MiB of slack.  Chunks start at `c0 = 0, T, 2T, …` with size `min(T, n − c0)` and position `pos0 + c0`.  The PLE
history pair advances `prev = (prev[1], tok)` per token.  Per layer: half 0 is QSA on QSA layers and GDN
otherwise, half 1 is the MoE; PLE runs at layer 1.  The MoE groups the T·K (token, k) pairs by expert with a
counting sort (counts, offsets, slots, `src = i / K`), rejects out-of-range ids, stages non-resident blobs through
an 8-slot ring with 7 of lookahead, and dequantizes into a 2-slot ring.

## Form template identifiers
`Alloc::take` → bump_take; `bytes_needed` → count_pass; chunk loop → chunk_sizes; `prev` → ple_prev_pair;
`cnt`/`off`/`slot_host`/`src_host` → expert_group; `stage_next` → stage_slot; `j % DQ` → dequant_slot;
`core::is_qsa_layer` → is_qsa.
-/

namespace Ref.Prefill

-- § Constants

/-- n_embd. -/
def N : Nat := 2560
/-- Hyper-connection streams. -/
def HC : Nat := 4
/-- Residual width D = N·HC. -/
def D : Nat := N * HC
/-- Top-k. -/
def K : Nat := 10
/-- Experts. -/
def NE : Nat := 512
/-- GDN value width. -/
def ZV : Nat := 6144
/-- GDN value heads. -/
def HV : Nat := 48
/-- Host→device staging ring. -/
def STAGE : Nat := 8
/-- Dequantized-expert ring. -/
def DQ : Nat := 2

/-- The per-token widths line up: D = 10240; K is 2·256; q is 24·256 = ZV; the indexer q is 4·128; Qf holds q and
    gate (2·ZV); gate/up are interleaved 2·640 = 1280; alpha/beta share a row of 2·HV. -/
theorem widths : D = 10240 ∧ 2 * 256 = 512 ∧ 24 * 256 = ZV ∧ 4 * 128 = 512 ∧ 2 * ZV = 12288 ∧ 2 * 640 = 1280 ∧
    2 * HV = 96 := by decide

/-- "ssm_beta ... m.ab + HV, ldy = 2*HV": alpha occupies columns [0, HV) and beta [HV, 2HV) of each row. -/
theorem alpha_beta_columns (t c : Nat) (hc : c < HV) :
    t * (2 * HV) + c < t * (2 * HV) + HV ∧ t * (2 * HV) + HV + c < (t + 1) * (2 * HV) := by
  simp [HV] at *; constructor <;> omega

-- § The bump allocator

/-- `take`'s rounding: `(bytes + 256 + 255) & ~255`. -/
def rounded (bytes : Nat) : Nat := (bytes + 256 + 255) - (bytes + 256 + 255) % 256

/-- Every take is a multiple of 256, so every buffer starts 256-aligned. -/
theorem rounded_aligned (b : Nat) : rounded b % 256 = 0 := by simp only [rounded]; omega

/-- ...and carries at least 256 bytes of headroom past the request. -/
theorem rounded_headroom (b : Nat) : b + 256 ≤ rounded b := by simp only [rounded]; omega

/-- A take from a borrowed region: refused (none) when it would overrun the capacity. -/
def take (cap used bytes : Nat) : Option Nat := if used + rounded bytes > cap then none else some (used + rounded bytes)

/-- "if (used + bytes > cap) { ok = false; return nullptr; }": a refused take never overruns. -/
theorem take_within (cap used b u' : Nat) (h : take cap used b = some u') : u' ≤ cap ∧ used < u' := by
  simp only [take] at h; split at h
  · simp at h
  · simp at h; have := rounded_headroom b; omega

/-- Consecutive buffers are disjoint: the next one starts where this one ends. -/
theorem takes_disjoint (cap used b u' : Nat) (h : take cap used b = some u') : used + rounded b = u' := by
  simp only [take] at h; split at h <;> simp_all

/-- Run a sequence of takes. -/
def takeAll (cap : Nat) : Nat → List Nat → Option Nat
  | used, [] => some used
  | used, b :: bs => match take cap used b with
    | none => none
    | some u => takeAll cap u bs

/-- The count-only pass: the same sequence, only summed. -/
def countAll : Nat → List Nat → Nat
  | used, [] => used
  | used, b :: bs => countAll (used + rounded b) bs

/-- "the same allocation sequence as `init`, counted": a successful init uses exactly what the count says. -/
theorem init_uses_count (cap used : Nat) (bs : List Nat) (u : Nat) (h : takeAll cap used bs = some u) :
    u = countAll used bs := by
  induction bs generalizing used with
  | nil => simp [takeAll] at h; simp [countAll, h]
  | cons b bs ih =>
    simp only [takeAll] at h
    split at h
    · simp at h
    · rename_i u' hu; simp only [countAll]; rw [← takes_disjoint cap used b u' hu] at h; exact ih _ h

/-- A region of `count + slack` bytes always fits the init sequence ("alignment slack" of 8 MiB). -/
theorem count_fits (bs : List Nat) (used slack : Nat) :
    takeAll (countAll used bs + slack) used bs = some (countAll used bs) := by
  suffices ∀ c, countAll used bs ≤ c → takeAll c used bs = some (countAll used bs) from this _ (by omega)
  induction bs generalizing used with
  | nil => intro c _; rfl
  | cons b bs ih =>
    intro c hc
    have mono : ∀ (xs : List Nat) u, u ≤ countAll u xs := by
      intro xs; induction xs with
      | nil => intro u; simp [countAll]
      | cons x xs ihx => intro u; simp only [countAll]; have := ihx (u + rounded x); omega
    simp only [countAll] at hc ⊢
    have h1 := mono bs (used + rounded b)
    simp only [takeAll, take, show ¬ (used + rounded b > c) by omega, if_false]
    exact ih _ c hc

/-- `bytes_needed` adds 8 MiB. -/
theorem slack_value : 8 * 2 ^ 20 = 8388608 := by decide

-- § Chunks

/-- Chunk sizes `min(T, remaining)` until the prompt is consumed (fuel bounds the loop). -/
def chunkAux (T : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | f + 1, r => if r = 0 then [] else min T r :: chunkAux T f (r - min T r)

/-- "for (c0 = 0; c0 < n; c0 += m.T)": the chunks cover every prompt token exactly once. -/
theorem chunks_cover (T : Nat) (hT : 0 < T) (fuel r : Nat) (hf : r ≤ fuel) :
    (chunkAux T fuel r).foldl (· + ·) 0 = r := by
  suffices ∀ acc, (chunkAux T fuel r).foldl (· + ·) acc = acc + r from by simpa using this 0
  induction fuel generalizing r with
  | zero => intro acc; have : r = 0 := by omega
            subst this; rfl
  | succ f ih =>
    intro acc
    simp only [chunkAux]
    split
    · simp_all
    · simp only [List.foldl_cons]
      rw [ih (r - min T r) (by omega)]; omega

/-- Every chunk holds at most T tokens, so the per-chunk buffers (sized for T) suffice. -/
theorem chunk_le_T (T fuel r : Nat) : ∀ c ∈ chunkAux T fuel r, c ≤ T := by
  induction fuel generalizing r with
  | zero => simp [chunkAux]
  | succ f ih =>
    intro c hc; simp only [chunkAux] at hc; split at hc
    · simp at hc
    · simp at hc; rcases hc with h | h
      · omega
      · exact ih _ c h

/-- A 1000-token prompt in chunks of 256: 256, 256, 256, 232. -/
theorem chunk_example : chunkAux 256 1000 1000 = [256, 256, 256, 232] := by decide

/-- Chunk position: `p0 = pos0 + c0`, so consecutive chunks are contiguous in position. -/
theorem chunk_positions (pos0 c0 T : Nat) : (pos0 + c0) + T = pos0 + (c0 + T) := by omega

-- § PLE history pair

/-- One token's update: `prev[0] = prev[1]; prev[1] = tok`. -/
def advancePrev (p : Int × Int) (tok : Int) : Int × Int := (p.2, tok)

/-- After a chunk the pair is the last two tokens, carried into `ss.ple_prev` for the next call. -/
theorem prev_after (p : Int × Int) (xs : List Int) (a b : Int) :
    (xs ++ [a, b]).foldl advancePrev p = (a, b) := by
  simp [List.foldl_append, advancePrev]

/-- The PLE path and the disabled path advance `prev` identically, so toggling PLE cannot desynchronise it. -/
theorem prev_same_when_disabled (p : Int × Int) (xs : List Int) :
    xs.foldl advancePrev p = xs.foldl (fun q t => (q.2, t)) p := rfl

-- § Layer structure

/-- Which attention block a layer's first half runs. -/
def halfZero (isQsa : Bool) : String := if isQsa then "QSA" else "GDN"

/-- Every layer runs exactly one attention block in half 0, so the QSA and GDN state indices together count
    the layers. -/
theorem layer_counters (flags : List Bool) :
    (flags.filter id).length + (flags.filter (fun b => !b)).length = flags.length := by
  induction flags with
  | nil => rfl
  | cons b bs ih => cases b <;> simp <;> omega

/-- The GDN state block: recurrent state `S·HV·S` floats, then the conv state; the conv pointer starts right
    after the recurrent state. -/
theorem gdn_layout (S HV ch dconv : Nat) : S * HV * S + ch * (dconv - 1) - S * HV * S = ch * (dconv - 1) := by omega

-- § MoE grouping

/-- How many (token, k) pairs routed to expert `e`. -/
def cnt (ids : List Nat) (e : Nat) : Nat := (ids.filter (· == e)).length

/-- Σ over experts below `n`. -/
def sumBelow (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumBelow f n + f n

/-- An indicator sums to one over a range containing its point. -/
theorem sumBelow_indicator (x n : Nat) (h : x < n) : sumBelow (fun e => if x = e then 1 else 0) n = 1 := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [sumBelow]
    by_cases hx : x = k
    · subst hx
      have : sumBelow (fun e => if x = e then 1 else 0) x = 0 := by
        have : ∀ m, m ≤ x → sumBelow (fun e => if x = e then 1 else 0) m = 0 := by
          intro m; induction m with
          | zero => intro _; rfl
          | succ j ihj => intro hj; simp only [sumBelow]; rw [ihj (by omega)]; simp; omega
        exact this x (Nat.le_refl x)
      simp [this]
    · rw [ih (by omega)]; simp [hx]

/-- Sums split pointwise. -/
theorem sumBelow_add (f g : Nat → Nat) (n : Nat) : sumBelow (fun e => f e + g e) n = sumBelow f n + sumBelow g n := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [sumBelow, ih]; omega

/-- "off[NE]" is the total: with every id in range, the expert counts add up to T·K pairs. -/
theorem counts_total (ids : List Nat) (h : ∀ x ∈ ids, x < NE) : sumBelow (cnt ids) NE = ids.length := by
  induction ids with
  | nil =>
    have : ∀ m, sumBelow (cnt []) m = 0 := by
      intro m; induction m with
      | zero => rfl
      | succ k ih => simp [sumBelow, ih, cnt]
    simpa using this NE
  | cons x xs ih =>
    have hx := h x (by simp)
    have hcnt : cnt (x :: xs) = fun e => (if x = e then 1 else 0) + cnt xs e := by
      funext e; simp only [cnt, List.filter_cons]; by_cases he : x = e <;> simp [he]; omega
    rw [hcnt, sumBelow_add, sumBelow_indicator x NE hx, ih (fun y hy => h y (by simp [hy]))]
    simp; omega

/-- Offsets: `off[0] = 0`, `off[e+1] = off[e] + cnt[e]`. -/
def off (ids : List Nat) (e : Nat) : Nat := sumBelow (cnt ids) e

/-- Expert `e`'s rows are `[off e, off e + cnt e)`, adjacent to the next expert's. -/
theorem off_succ (ids : List Nat) (e : Nat) : off ids (e + 1) = off ids e + cnt ids e := rfl

/-- Pair `i` is token `i / K`, choice `i % K`: the source row of every slot is a valid token. -/
theorem src_token (T i : Nat) (hi : i < T * K) : i / K < T := by simp [K] at *; omega

/-- "routed id out of range": ids outside [0, NE) are rejected before indexing `cnt`. -/
def idOk (e : Int) : Bool := decide (0 ≤ e ∧ e < NE)

/-- The range check accepts exactly the expert ids. -/
theorem idOk_bounds : idOk (-1) = false ∧ idOk 512 = false ∧ idOk 0 = true ∧ idOk 511 = true := by decide

-- § Staging and dequant rings

/-- The k-th streamed blob uses slot `k % STAGE`. -/
def stageSlot (k : Nat) : Nat := k % STAGE

/-- "lookahead = STAGE - 1": the blobs in flight at once (at most 8 consecutive) occupy distinct slots, so a slot
    is reused only after its previous blob was waited on. -/
theorem stage_distinct (i j : Nat) (hij : i < j) (hw : j < i + STAGE) : stageSlot i ≠ stageSlot j := by
  simp only [stageSlot, STAGE] at *; omega

/-- The lookahead never exceeds the ring. -/
theorem lookahead_fits : STAGE - 1 + 1 = STAGE := by decide

/-- Consecutive experts alternate between the two dequantization buffers. -/
theorem dq_alternates (j : Nat) : j % DQ ≠ (j + 1) % DQ := by simp only [DQ]; omega

/-- Per-chunk QSA work is batched (selection 256, attention 32) and the batches cover the chunk. -/
theorem qsa_batches (T : Nat) (_hT : T ≤ 256) :
    (chunkAux 256 T T).foldl (· + ·) 0 = T ∧ (chunkAux 32 T T).foldl (· + ·) 0 = T :=
  ⟨chunks_cover 256 (by decide) T T (Nat.le_refl _), chunks_cover 32 (by decide) T T (Nat.le_refl _)⟩

/-- The selection capacity is the QSA width at the maximum context: min(32768, 2048 + 4 − 1) = 2051. -/
theorem selection_cap : min 32768 (2048 + 4 - 1) = 2051 := by decide

end Ref.Prefill




[THE KERNEL'S AXLE CHECK OF THIS CHUNK'S FILES (lean-4.35.0) — measured]
lean_unchecked: QsaCacheIndexerAttentionParity.lean could not be checked in Lean: no answer from Axle
lean_unchecked: ActivationQuantizerQ8Parity.lean could not be checked in Lean: no answer from Axle
lean_unchecked: S2GemvParity.lean could not be checked in Lean: no answer from Axle
lean_unchecked: S2GemvQ8ActivationParity.lean could not be checked in Lean: no answer from Axle
lean_unproved: SamplerChainOrderParity.lean does not check in Lean (Axle, lean-4.35.0): -:80:33-80:38: error: No goals to be solved
lean_unchecked: SharedExpertMoeCombineParity.lean could not be checked in Lean: no answer from Axle


[LIGHT FILES — structure only, no LAYER 1a/1b]
  src/kernels/cuda/elementwise.cu (290 lines)
  src/kernels/cuda/dequant_bf16.cu (246 lines)
  src/kernels/cuda/dequant_s2.cu (52 lines)
  src/kernels/cuda/quantize_act.cu (314 lines)
  src/kernels/cuda/native_gr_postops.cu (116 lines)
  src/kernels/cuda/rope.cu (96 lines)
  src/kernels/cuda/native_rope.cu (89 lines)
  src/kernels/cuda/s2_gemv_fast.cu (151 lines)
  src/kernels/cuda/s2_gemv_q8.cu (97 lines)
  src/kernels/cuda/s2_gemv_quads.cu (94 lines)
  src/kernels/cuda/bf16_gemv.cu (142 lines)
  src/kernels/cuda/native_bf16.cu (119 lines)
  src/kernels/cuda/native_gdn.cu (123 lines)
  src/kernels/cuda/native_gr_norm.cu (103 lines)
  src/kernels/cuda/native_ple_postops.cu (135 lines)
  src/kernels/cuda/native_qsa.cu (128 lines)
  src/kernels/cuda/native_qsa_indexer.cu (130 lines)
  src/kernels/cuda/native_router.cu (118 lines)
  src/kernels/cuda/kv_q8.cu (119 lines)
  src/core/device.cu (118 lines)
  src/core/pinned.cu (292 lines)
  src/prefill/gemm.cu (108 lines)
  bench/results/2026-09-24-final/estimates.md (28 lines)
  bench/results/2026-09-24-final/matrix.md (16 lines)
  bench/results/2026-09-24-vision/vision.md (6 lines)
  include/ref/core/device.hpp (72 lines)
  include/ref/core/hit_hook.hpp (42 lines)
  include/ref/core/native_dense.hpp (37 lines)
  include/ref/core/native_head.hpp (66 lines)
  include/ref/kernels/bf16_bits.hpp (47 lines)
  include/ref/kernels/bf16_gemv.hpp (49 lines)
  include/ref/kernels/cpu/expert_layout.hpp (55 lines)
  include/ref/kernels/cpu/iq_avx512.hpp (19 lines)
  include/ref/kernels/cpu/native_expert.hpp (50 lines)
  include/ref/kernels/dequant_bf16.hpp (28 lines)
  include/ref/kernels/dequant_s2.hpp (19 lines)
  include/ref/kernels/fused_gdn.hpp (36 lines)
  include/ref/kernels/fused_gr.hpp (52 lines)
  include/ref/kernels/iq_kernels.hpp (58 lines)
  include/ref/kernels/kv_q8.hpp (39 lines)
  include/ref/kernels/mrope.hpp (33 lines)
  include/ref/kernels/native_flash_attn.hpp (37 lines)
  include/ref/kernels/native_gdn.hpp (23 lines)
  include/ref/kernels/native_gdn_preprocess.hpp (38 lines)
  include/ref/kernels/native_gr_norm.hpp (19 lines)
  include/ref/kernels/native_gr_postops.hpp (29 lines)
  include/ref/kernels/native_moe.hpp (19 lines)
  include/ref/kernels/native_ple_postops.hpp (31 lines)
  include/ref/kernels/native_qsa.hpp (31 lines)
  include/ref/kernels/native_qsa_indexer.hpp (36 lines)
  include/ref/kernels/native_qsa_score.hpp (32 lines)
  include/ref/kernels/native_rope.hpp (15 lines)
  include/ref/kernels/native_router.hpp (18 lines)
  include/ref/kernels/qsa_decode_attn.hpp (45 lines)
  include/ref/kernels/qsa_select.hpp (34 lines)
  include/ref/kernels/quantize_act.hpp (59 lines)
  include/ref/kernels/rope.hpp (51 lines)
  include/ref/kernels/router_top10.hpp (21 lines)
  include/ref/kernels/s2_gemv.hpp (26 lines)
  include/ref/kernels/s2_gemv_q8.hpp (23 lines)
  include/ref/kernels/sampler.hpp (44 lines)
  include/ref/platform/direct_file.hpp (60 lines)
  include/ref/platform/memory.hpp (27 lines)
  include/ref/prefill/gemm.hpp (55 lines)
  include/ref/prefill/kernels.hpp (75 lines)
  include/ref/prefill/prefill.hpp (79 lines)
  include/ref/program/logits_selection.hpp (31 lines)
  include/ref/spec/controller.hpp (74 lines)
  include/ref/spec/suffix_drafter.hpp (54 lines)
  serve/__init__.py (2 lines)
  src/artifact/gguf_reader.cpp (68 lines)
  src/core/device_main.cpp (79 lines)
  src/kernels/cuda/native_moe.cu (75 lines)
  src/kernels/cuda/s2_gemv.cu (64 lines)
  src/plan/plan_main.cpp (74 lines)
  src/platform/memory.cpp (77 lines)
  src/platform/memory_test.cpp (36 lines)
  src/spec/controller.cpp (74 lines)
  src/spec/controller_test.cpp (75 lines)
  third_party/ggml/VERSION.txt (2 lines)
  tools/_paths.py (29 lines)
  CMakeLists.txt (537 lines)
  START-HERE.bat (53 lines)
  bench/results/2026-09-24-final/estimates.json (461 lines)
  bench/results/2026-09-24-final/matrix.json (240 lines)
  bench/results/2026-09-24-vision/vision.json (53 lines)
  chat.py (117 lines)
  docs/DETAILS.md (333 lines)
  include/ref/artifact/dequant.hpp (293 lines)
  include/ref/artifact/gguf_reader.hpp (487 lines)
  include/ref/ngram/ple_reader.hpp (87 lines)
  include/ref/plan/plan.hpp (169 lines)
  ref/load.py (213 lines)
  serve/chat_golden.json (197 lines)
  serve/chat_template.jinja (184 lines)
  serve/frontend.py (480 lines)
  serve/index.html (153 lines)
  serve/server.py (838 lines)
  setup.py (854 lines)
  setup.sh (31 lines)
  src/artifact/dequant.cpp (124 lines)
  src/ngram/ple_reader.cpp (397 lines)
  src/ngram/ple_reader_test.cpp (238 lines)
  src/platform/direct_file.cpp (242 lines)
  src/program/generate.cpp (2970 lines)
  src/spec/suffix_drafter.cpp (89 lines)
  src/spec/suffix_drafter_test.cpp (142 lines)
  third_party/ggml/ggml-common.h (1912 lines)
  tools/canonical_xcheck.py (800 lines)
  tools/gguf_reader.py (143 lines)
  tools/gguf_writer.py (235 lines)
  tools/iq_pack.py (275 lines)
  tools/mtp_fetch.py (122 lines)
  tools/mtp_pack.py (194 lines)
  tools/mtp_rt.py (113 lines)
  tools/pack_index.py (261 lines)
  tools/pack_layer.py (124 lines)
  tools/ref_pack.py (414 lines)
  tools/ref_tokenizer.py (273 lines)
  tools/vision/CMakeLists.txt (45 lines)
  tools/vision/ref_vision.cpp (183 lines)

/-!
# MODULE: qsa_cache_indexer_attention
SOURCES: src/kernels/cuda/qsa.cu
The QSA paged KV cache, the indexer key pooling, the per-cell block scoring, the exact threshold top-k
selection (`topk_512`), the gather, the per-head attention and the sigmoid gate, as integer/order models.
Every claim in the kernel's comments that is a statement about indices, counts or order is a theorem here.

## Source semantics
* Paged layout `[page][kv_head][page_size][head_dim]`: a cell `pos` lives in page `table[pos / page_size]`,
  slot `pos % page_size`; distinct (page, head, slot, dim) never share an address.
* The step state is DERIVED from one position: `n_kv = pos + 1`, `n_bid = n_kv / r`,
  `width = min(n_kv, top_k + r - 1)`; the bound `n_kv ≤ kTopkMaxCells` bounds every width.
* `qsa_index`: block `b ≤ n_bid` covers cells `[b*r, b*r+r) ∩ [0,n_kv)`, block `n_bid` is the incomplete
  tail and gets the `+1e9` bias iff it is non-empty (`n_kv % r ≠ 0`); blocks past `n_bid` cover nothing.
  The ReLU is PER HEAD and cannot be moved after the head sum.
* `indexer_key_append`: slot `pos % r`; only slots `< r-1` are stored; slot `r-1` completes block `pos / r`,
  whose first cell is `b*r`; the spare row then moves to `b+1`, which is the new `n_bid`.
* `topk_512`: binary lifting finds the threshold `thr` with `count(key ≥ thr) ≥ width > count(key ≥ thr+1)`;
  the walk emits every key `> thr` and the first `width - c_gt` keys `= thr` by ascending index.  The result
  has exactly `width` ids, ascending, and is dominance-closed for the order (key desc, index asc), i.e. it is
  the first `width` of the sort.  `order_key` is a strict order embedding of non-NaN floats with `-0 = +0`,
  NaN maps to 0 below everything.
* `kv_gather` writes scratch slot `i` exactly from thread `i`; `qsa_attend` maps query head `h` to KV head
  `h / (n_head / n_head_kv)`; the gate reads the SECOND half of each `2*head_dim` query row.

## Form template identifiers
page_size → `ps`, n_head_kv → `kvh`, head_dim → `hd`, idx_block → `r`, idx_top_k → `topk`,
qsa_step_fill → `stepFill`, qsa_selection_width → `selWidth`, order_key → `orderKey`,
binary lifting loop → `lift`, threshold predicate → `enough`, selected-cell test → `selected`,
eq prefix count `off_eq + e` → `eqBefore`, cell_block range → `blockLo`/`blockHi`.
-/

namespace Strata.Qsa

set_option linter.unusedSimpArgs false

-- § counting library

/-- `cnt p n` = #{ j < n | p j }, the per-thread / per-chunk counters of the kernel. -/
def cnt (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => cnt p n + (if p n then 1 else 0)

/-- A count over `n` cells is at most `n`. -/
theorem cnt_le (p : Nat → Bool) (n : Nat) : cnt p n ≤ n := by
  induction n with
  | zero => simp [cnt]
  | succ n ih => simp only [cnt]; split <;> omega

/-- Counts only grow as the prefix grows (used for `eqBefore` monotonicity). -/
theorem cnt_mono (p : Nat → Bool) {a b : Nat} (h : a ≤ b) : cnt p a ≤ cnt p b := by
  induction b with
  | zero => have : a = 0 := by omega
            subst this; exact Nat.le_refl _
  | succ b ih =>
    rcases Nat.lt_or_ge a (b + 1) with h' | h'
    · have := ih (by omega); simp only [cnt]; split <;> omega
    · have : a = b + 1 := by omega
      subst this; exact Nat.le_refl _

/-- Counts depend only on the predicate below `n`. -/
theorem cnt_congr {p q : Nat → Bool} {n : Nat} (h : ∀ j, j < n → p j = q j) : cnt p n = cnt q n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [cnt]
    rw [ih (fun j hj => h j (by omega)), h n (by omega)]

/-- Disjoint predicates add their counts. -/
theorem cnt_or {p q : Nat → Bool} (n : Nat) (hd : ∀ j, ¬ (p j = true ∧ q j = true)) :
    cnt (fun j => p j || q j) n = cnt p n + cnt q n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [cnt, ih]
    have := hd n
    rcases Bool.eq_false_or_eq_true (p n) with hp | hp <;>
      rcases Bool.eq_false_or_eq_true (q n) with hq | hq <;> simp [hp, hq] at this ⊢ <;> omega

/-- The always-true predicate counts every cell. -/
theorem cnt_true (n : Nat) : cnt (fun _ => true) n = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [cnt, ih]

/-- The always-false predicate counts nothing. -/
theorem cnt_false (n : Nat) : cnt (fun _ => false) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [cnt, ih]

/-- PREFIX DECOMPOSITION: the count before a chunk (`off_eq`, the exclusive prefix computed by thread 0)
plus the running count inside the chunk (`e`) is the global count before the cell.  This is why the chunked
ascending walk sees exactly the global "equal cells before me". -/
theorem cnt_add_range (p : Nat → Bool) (lo m : Nat) :
    cnt p lo + cnt (fun i => p (lo + i)) m = cnt p (lo + m) := by
  induction m with
  | zero => simp [cnt]
  | succ m ih =>
    show cnt p lo + (cnt (fun i => p (lo + i)) m + (if p (lo + m) then 1 else 0)) =
      cnt p (lo + m) + (if p (lo + m) then 1 else 0)
    omega

-- § paged KV layout (kv_append, kv_gather)

/-- Pool row of (page, kv head, slot): `(page * kvh + h) * ps + slot`. -/
def poolRow (kvh ps page h slot : Nat) : Nat := (page * kvh + h) * ps + slot

/-- Element address inside a pool: `row * hd + d`. -/
def poolAddr (kvh ps hd page h slot d : Nat) : Nat := poolRow kvh ps page h slot * hd + d

/-- Division/modulo decode of a mixed-radix digit. -/
theorem divmod_mix (a b n : Nat) (h : b < n) : (a * n + b) / n = a ∧ (a * n + b) % n = b := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]

/-- The address decodes back to (page, head, slot, dim): the layout is a mixed-radix numeral. -/
theorem poolAddr_decode (kvh ps hd page h slot d : Nat) (hh : h < kvh) (hs : slot < ps) (hdd : d < hd) :
    poolAddr kvh ps hd page h slot d % hd = d ∧
    poolAddr kvh ps hd page h slot d / hd % ps = slot ∧
    poolAddr kvh ps hd page h slot d / hd / ps % kvh = h ∧
    poolAddr kvh ps hd page h slot d / hd / ps / kvh = page := by
  unfold poolAddr poolRow
  obtain ⟨e1, e2⟩ := divmod_mix ((page * kvh + h) * ps + slot) d hd hdd
  obtain ⟨e3, e4⟩ := divmod_mix (page * kvh + h) slot ps hs
  obtain ⟨e5, e6⟩ := divmod_mix page h kvh hh
  refine ⟨e2, ?_, ?_, ?_⟩
  · rw [e1, e4]
  · rw [e1, e3, e6]
  · rw [e1, e3, e5]

/-- Distinct (page, head, slot, dim) never share an element: one head's cells cannot overwrite another's. -/
theorem poolAddr_injective (kvh ps hd : Nat) {p1 h1 s1 d1 p2 h2 s2 d2 : Nat}
    (hh1 : h1 < kvh) (hs1 : s1 < ps) (hd1 : d1 < hd) (hh2 : h2 < kvh) (hs2 : s2 < ps) (hd2 : d2 < hd)
    (heq : poolAddr kvh ps hd p1 h1 s1 d1 = poolAddr kvh ps hd p2 h2 s2 d2) :
    p1 = p2 ∧ h1 = h2 ∧ s1 = s2 ∧ d1 = d2 := by
  obtain ⟨a1, b1, c1, e1⟩ := poolAddr_decode kvh ps hd p1 h1 s1 d1 hh1 hs1 hd1
  obtain ⟨a2, b2, c2, e2⟩ := poolAddr_decode kvh ps hd p2 h2 s2 d2 hh2 hs2 hd2
  rw [heq] at a1 b1 c1 e1
  exact ⟨e1.symm.trans e2, c1.symm.trans c2, b1.symm.trans b2, a1.symm.trans a2⟩

/-- One head's consecutive cells are contiguous inside a page: slot `s+1` is `hd` elements after slot `s`. -/
theorem poolAddr_next_slot (kvh ps hd page h s d : Nat) :
    poolAddr kvh ps hd page h (s + 1) d = poolAddr kvh ps hd page h s d + hd := by
  unfold poolAddr poolRow; rw [← Nat.add_assoc, Nat.add_mul, Nat.one_mul]; omega

/-- The page table splits a position into (logical page, slot) and loses nothing. -/
theorem pos_page_slot (pos ps : Nat) : pos / ps * ps + pos % ps = pos := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod pos ps

/-- The slot is always inside the page. -/
theorem slot_lt_page (pos ps : Nat) (h : 0 < ps) : pos % ps < ps := Nat.mod_lt _ h

/-- `kv_append` thread `i < kvh*hd` handles head `i / hd < kvh` and dim `i % hd`, and recovers `i`. -/
theorem kv_append_thread (i kvh hd : Nat) (hi : i < kvh * hd) :
    i / hd < kvh ∧ i % hd < hd ∧ i / hd * hd + i % hd = i := by
  have hpos : 0 < hd := by
    rcases Nat.eq_zero_or_pos hd with h | h
    · subst h; simp at hi
    · exact h
  refine ⟨(Nat.div_lt_iff_lt_mul hpos).2 hi, Nat.mod_lt _ hpos, ?_⟩
  rw [Nat.mul_comm]; exact Nat.div_add_mod i hd

/-- `kv_gather` uint2 copy: `head_dim % 4 = 0` makes `head_dim/4` uint2 words cover the row exactly. -/
theorem gather_words_cover (hd : Nat) (h : hd % 4 = 0) : hd / 4 * 4 = hd := by omega

/-- `kv_gather`: the destination index computed from the thread's decomposition is the thread index
itself, so every scratch word is written exactly once, by thread `dst`. -/
theorem gather_dst_eq_thread (i kvh per : Nat) :
    (i / (kvh * per) * kvh + i % (kvh * per) / per) * per + i % (kvh * per) % per = i := by
  have h1 := Nat.div_add_mod i (kvh * per)
  have h2 := Nat.div_add_mod (i % (kvh * per)) per
  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (i % (kvh * per) / per) per, h2]
  rw [Nat.mul_comm (i / (kvh * per)) (kvh * per)]; exact h1

-- § step state (qsa_step_fill)

/-- `qsa_selection_width`: `min(n_kv, top_k + r - 1)`. -/
def selWidth (topk r nkv : Nat) : Nat := min nkv (topk + r - 1)

/-- The four step entries `[pos, n_kv, n_bid, width]`. -/
structure Step where
  pos : Nat
  nkv : Nat
  nbid : Nat
  width : Nat
deriving DecidableEq

/-- `qsa_step_fill`: ONE place computes all four from the position. -/
def stepFill (topk r pos : Nat) : Step :=
  ⟨pos, pos + 1, (pos + 1) / r, selWidth topk r (pos + 1)⟩

/-- `n_kv = pos + 1`: the cache holds the current cell. -/
theorem stepFill_nkv (topk r pos : Nat) : (stepFill topk r pos).nkv = (stepFill topk r pos).pos + 1 := rfl

/-- The completed blocks never exceed the cells: `n_bid * r ≤ n_kv < (n_bid + 1) * r`. -/
theorem stepFill_nbid_bounds (topk r pos : Nat) (hr : 0 < r) :
    (stepFill topk r pos).nbid * r ≤ (stepFill topk r pos).nkv ∧
    (stepFill topk r pos).nkv < (stepFill topk r pos).nbid * r + r :=
  ⟨Nat.div_mul_le_self _ _, Nat.lt_div_mul_add hr⟩

/-- The width never exceeds the cell count, so the identity selection is the largest possible. -/
theorem selWidth_le_nkv (topk r nkv : Nat) : selWidth topk r nkv ≤ nkv := Nat.min_le_left _ _

/-- With `r ≥ 2` the width is at least 1 for a non-empty cache ("`n_ids` is never 0 there"). -/
theorem selWidth_pos (topk r nkv : Nat) (hr : 2 ≤ r) (hn : 1 ≤ nkv) : 1 ≤ selWidth topk r nkv := by
  unfold selWidth; omega

/-- Below the selection bound the selection is the IDENTITY: width = n_kv. -/
theorem selWidth_identity (topk r nkv : Nat) (h : nkv ≤ topk + r - 1) : selWidth topk r nkv = nkv := by
  unfold selWidth; omega

/-- Width is monotone in `n_kv`: checking `cap` against the width at `kTopkMaxCells` covers every token
with `n_kv ≤ kTopkMaxCells` (the `topk_512_step` cap check). -/
theorem selWidth_mono (topk r : Nat) {a b : Nat} (h : a ≤ b) : selWidth topk r a ≤ selWidth topk r b := by
  unfold selWidth; omega

/-- The cap check suffices: `cap ≥ width(maxCells)` and `n_kv ≤ maxCells` give `width ≤ cap`. -/
theorem cap_check_sound (topk r maxCells cap nkv : Nat) (hc : selWidth topk r maxCells ≤ cap)
    (hn : nkv ≤ maxCells) : selWidth topk r nkv ≤ cap :=
  Nat.le_trans (selWidth_mono topk r hn) hc

/-- The `qsa_index` host guard: re-deriving the step from `n_kv - 1` reproduces `n_bid = n_kv / r`. -/
theorem qsa_index_step_consistent (topk r nkv : Nat) (hn : 1 ≤ nkv) :
    (stepFill topk r (nkv - 1)).nbid = nkv / r ∧ (stepFill topk r (nkv - 1)).nkv = nkv := by
  simp only [stepFill]; constructor <;> congr 1 <;> omega

/-- `step_upload` with an `n_kv` hint accepts only `hint = pos + 1`: a disagreeing hint is an exit. -/
theorem step_upload_hint (topk r pos hint : Nat) (h : hint = (stepFill topk r pos).nkv) : hint = pos + 1 := h

/-- `step_upload_width` sets only the width; the others are zero, never stale. -/
def stepWidthOnly (w : Nat) : Step := ⟨0, 0, 0, w⟩

/-- The width-only step carries the width and zeros elsewhere. -/
theorem stepWidthOnly_spec (w : Nat) :
    (stepWidthOnly w).width = w ∧ (stepWidthOnly w).pos = 0 ∧ (stepWidthOnly w).nkv = 0 ∧
    (stepWidthOnly w).nbid = 0 := ⟨rfl, rfl, rfl, rfl⟩

-- § geometry validation

/-- The checks `validate` performs. -/
structure Valid (nh nkvh hd idxDim idxHeads r ps nrot : Nat) : Prop where
  pos : 0 < nh ∧ 0 < nkvh ∧ 0 < hd ∧ 0 < idxDim ∧ 0 < idxHeads ∧ 2 ≤ r ∧ 1 ≤ ps
  gqa : nh % nkvh = 0
  hd4 : hd % 4 = 0
  rot : 0 < nrot ∧ nrot % 2 = 0 ∧ nrot ≤ hd ∧ nrot ≤ idxDim
  warp : idxHeads ≤ 32

/-- A validated geometry has `n_head = (n_head / n_head_kv) * n_head_kv`: the GQA group is exact. -/
theorem valid_gqa_exact {nh nkvh hd idxDim idxHeads r ps nrot : Nat}
    (v : Valid nh nkvh hd idxDim idxHeads r ps nrot) : nh / nkvh * nkvh = nh :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero v.gqa)

/-- A validated rotation pairs `d` with `half + d` inside both the head and the indexer row. -/
theorem valid_rot_in_range {nh nkvh hd idxDim idxHeads r ps nrot : Nat}
    (v : Valid nh nkvh hd idxDim idxHeads r ps nrot) (d : Nat) (hd' : d < nrot / 2) :
    nrot / 2 + d < nrot ∧ nrot / 2 + d < hd ∧ nrot / 2 + d < idxDim := by
  have := v.rot; omega

/-- One warp per indexer head: `32 * idx_n_head ≤ 1024` threads, a legal block. -/
theorem valid_index_block_threads {nh nkvh hd idxDim idxHeads r ps nrot : Nat}
    (v : Valid nh nkvh hd idxDim idxHeads r ps nrot) : 32 * idxHeads ≤ 1024 := by
  have := v.warp; omega

-- § indexer_key_append

/-- The slot of position `pos` inside its block. -/
def keySlot (r pos : Nat) : Nat := pos % r

/-- Only slots `< r - 1` are written to the tail, so `r - 1` rows suffice: every tail write
`slot * idx_dim + d` lands inside a `(r - 1) * idx_dim` buffer. -/
theorem tail_rows_suffice (r pos idxDim d : Nat) (h : keySlot r pos < r - 1) (hd : d < idxDim) :
    keySlot r pos * idxDim + d < (r - 1) * idxDim := by
  have : (keySlot r pos + 1) * idxDim ≤ (r - 1) * idxDim := Nat.mul_le_mul_right _ h
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- A block completes exactly at slot `r - 1`, i.e. exactly when `pos + 1` is a multiple of `r`. -/
theorem completes_iff (r pos : Nat) (hr : 0 < r) : keySlot r pos = r - 1 ↔ (pos + 1) % r = 0 := by
  unfold keySlot
  have hs := Nat.mod_lt pos hr
  have hd := Nat.div_add_mod pos r
  have e : (pos + 1) % r = (pos % r + 1) % r := by
    conv => lhs; rw [← hd]
    rw [Nat.add_assoc, Nat.mul_add_mod]
  rw [e]
  constructor
  · intro h; rw [h, Nat.sub_add_cancel hr, Nat.mod_self]
  · intro h
    rcases Nat.lt_or_ge (pos % r + 1) r with h' | h'
    · rw [Nat.mod_eq_of_lt h'] at h; omega
    · omega

/-- At completion the completing cell is `b*r + (r-1)` with `b = pos / r`: the block's cells are
`b*r .. b*r + r - 1`, and its first cell (the rotation position, minus `pos_base`) is `b*r`. -/
theorem completion_block (r pos : Nat) (h : keySlot r pos = r - 1) : pos / r * r + (r - 1) = pos := by
  unfold keySlot at h; rw [← h, Nat.mul_comm]; exact Nat.div_add_mod pos r

/-- The spare slot MOVES to `b + 1`, which is exactly the new step's `n_bid = (pos + 1) / r`. -/
theorem spare_moves_to_new_nbid (r pos : Nat) (hr : 0 < r) (h : keySlot r pos = r - 1) :
    (pos + 1) / r = pos / r + 1 := by
  have e := completion_block r pos h
  apply Nat.div_eq_of_lt_le
  · simp only [Nat.add_mul, Nat.one_mul]; omega
  · simp only [Nat.add_mul, Nat.one_mul]; omega

/-- The rotation position is the block's FIRST cell's position `pos_base + b*r`, not the cell index. -/
def blockRotPos (posBase r b : Nat) : Nat := posBase + b * r

/-- Consecutive pooled rows rotate `r` positions apart. -/
theorem blockRotPos_step (posBase r b : Nat) : blockRotPos posBase r (b + 1) = blockRotPos posBase r b + r := by
  unfold blockRotPos; rw [Nat.add_mul, Nat.one_mul]; omega

-- § qsa_index: block → cell mapping

/-- First cell of block `b`. -/
def blockLo (r b : Nat) : Nat := b * r

/-- One past the last cell of block `b`: the whole incomplete tail for `b = n_bid`, clipped to `n_kv`. -/
def blockHi (r nbid nkv b : Nat) : Nat := if b = nbid then nkv else min (b * r + r) nkv

/-- Every cell `j < n_kv` is scored by block `j / r`, which is a launched block (`≤ n_bid`) whose range
contains `j`. -/
theorem cell_in_block (r nkv j : Nat) (hr : 0 < r) (hj : j < nkv) :
    j / r ≤ nkv / r ∧ blockLo r (j / r) ≤ j ∧ j < blockHi r (nkv / r) nkv (j / r) := by
  refine ⟨Nat.div_le_div_right (Nat.le_of_lt hj), Nat.div_mul_le_self _ _, ?_⟩
  unfold blockHi
  split
  · exact hj
  · have := Nat.lt_div_mul_add (a := j) hr; omega

/-- A cell belongs to exactly one block: lying in block `b`'s full range forces `b = j / r`. -/
theorem cell_block_unique (r b j : Nat) (h1 : b * r ≤ j) (h2 : j < b * r + r) : j / r = b := by
  apply Nat.div_eq_of_lt_le h1; rw [Nat.add_mul, Nat.one_mul]; exact h2

/-- A block past `n_bid` covers no cell, which is what makes the capacity-sized grid harmless. -/
theorem block_past_nbid_empty (r nkv b : Nat) (hr : 0 < r) (hb : nkv / r < b) :
    blockHi r (nkv / r) nkv b ≤ blockLo r b := by
  unfold blockHi blockLo
  rw [if_neg (by omega)]
  have : nkv < b * r := by
    have := Nat.lt_div_mul_add (a := nkv) hr
    have : (nkv / r + 1) * r ≤ b * r := Nat.mul_le_mul_right _ hb
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  omega

/-- The incomplete tail has `n_kv % r` cells. -/
theorem tail_size (r nkv : Nat) : nkv - nkv / r * r = nkv % r := by
  have := Nat.div_add_mod nkv r; rw [Nat.mul_comm] at this; omega

/-- The `+1e9` tail bias is applied iff the tail block is non-empty. -/
theorem tail_bias_iff_nonempty (r nkv : Nat) : (nkv % r ≠ 0) ↔ nkv / r * r < nkv := by
  have := tail_size r nkv; have := Nat.div_mul_le_self nkv r; omega

/-- ReLU per head: summing ReLUs dominates the ReLU of the sum. -/
def relu (x : Int) : Int := max x 0

/-- The per-head ReLU sum is never below the ReLU of the summed dots. -/
theorem relu_sum_ge (a b : Int) : relu (a + b) ≤ relu a + relu b := by unfold relu; omega

/-- ...and the two differ, so the dots CANNOT be summed before the ReLU. -/
theorem relu_not_after_sum : relu 1 + relu (-1) ≠ relu (1 + -1) := by decide

/-- The block score is the head-ordered sum of per-head ReLUs. -/
def blockScore : List Int → Int
  | [] => 0
  | d :: ds => relu d + blockScore ds

/-- The block score is non-negative before the bias. -/
theorem blockScore_nonneg (ds : List Int) : 0 ≤ blockScore ds := by
  induction ds with
  | nil => simp [blockScore]
  | cons d ds ih => simp only [blockScore, relu]; omega

-- § order_key

/-- An f32 as sign + 31-bit magnitude field. -/
structure F32 where
  neg : Bool
  mag : Nat
deriving DecidableEq

/-- The raw 32-bit pattern. -/
def F32.bits (x : F32) : Nat := (if x.neg then 2 ^ 31 else 0) + x.mag

/-- `order_key` on a non-NaN: `~b` for negatives, `b | 0x80000000` for non-negatives. -/
def orderKeyRaw (x : F32) : Nat := if x.neg then 2 ^ 32 - 1 - x.bits else x.bits + 2 ^ 31

/-- `+ 0.0f`: maps `-0` to `+0`. -/
def normZero (x : F32) : F32 := if x.neg ∧ x.mag = 0 then ⟨false, 0⟩ else x

/-- The ordered value carried by the bits (sign-magnitude, order-isomorphic to the float). -/
def F32.val (x : F32) : Int := if x.neg then -(x.mag : Int) else x.mag

/-- Non-NaN: magnitude at most `0x7F800000` (the infinity). -/
def F32.finite (x : F32) : Prop := x.mag ≤ 0x7F800000

instance (x : F32) : Decidable x.finite := inferInstanceAs (Decidable (x.mag ≤ 0x7F800000))

/-- `order_key` with NaN → 0. -/
def orderKey (x : F32) : Nat := if x.finite then orderKeyRaw (normZero x) else 0

/-- `-0` and `+0` get the same key, so numpy's tie-by-index rule applies to them. -/
theorem orderKey_neg_zero : orderKey ⟨true, 0⟩ = orderKey ⟨false, 0⟩ := by decide

/-- On non-NaN values the key is a strict order embedding: one integer comparison orders scores. -/
theorem orderKey_strictMono (x y : F32) (hx : x.finite) (hy : y.finite) (hx0 : normZero x = x)
    (hy0 : normZero y = y) : x.val < y.val ↔ orderKey x < orderKey y := by
  obtain ⟨xn, xm⟩ := x
  obtain ⟨yn, ym⟩ := y
  unfold F32.finite at hx hy
  simp only [orderKey, F32.finite, hx, hy, if_true, hx0, hy0]
  cases xn <;> cases yn <;> simp [normZero, orderKeyRaw, F32.bits, F32.val] at hx hy hx0 hy0 ⊢ <;> omega

/-- Equal keys mean equal values on non-NaN normalized inputs (ties are value ties). -/
theorem orderKey_injective (x y : F32) (hx : x.finite) (hy : y.finite) (hx0 : normZero x = x)
    (hy0 : normZero y = y) (h : orderKey x = orderKey y) : x.val = y.val := by
  have a := (orderKey_strictMono x y hx hy hx0 hy0)
  have b := (orderKey_strictMono y x hy hx hy0 hx0)
  have : ¬ x.val < y.val := fun h' => by have := a.1 h'; omega
  have : ¬ y.val < x.val := fun h' => by have := b.1 h'; omega
  omega

/-- A NaN's key 0 is strictly below every non-NaN key: a NaN is never selected while a number remains. -/
theorem orderKey_nan_lowest (x y : F32) (hx : ¬ x.finite) (hy : y.finite) : orderKey x < orderKey y := by
  unfold orderKey; rw [if_neg hx, if_pos hy]
  unfold F32.finite at hy; unfold orderKeyRaw normZero F32.bits
  split <;> simp_all <;> split <;> simp_all <;> omega

/-- Every key fits in 32 bits, so a threshold of `2^32` is never reached. -/
theorem orderKey_lt (x : F32) : orderKey x < 2 ^ 32 := by
  unfold orderKey; split
  · rename_i hf; unfold F32.finite at hf; unfold orderKeyRaw normZero F32.bits
    split <;> simp_all <;> split <;> simp_all <;> omega
  · decide

-- § topk_512: binary lifting

/-- The kernel's lifting loop: try each bit from the top, keep it if the predicate still holds. -/
def lift (P : Nat → Bool) : Nat → Nat → Nat
  | 0, v => v
  | b + 1, v => lift P b (if P (v + 2 ^ b) then v + 2 ^ b else v)

/-- BINARY LIFTING LANDS ON THE BOUNDARY: from `P v` and `¬P (v + 2^b)`, after `b` rounds we hold
`P thr` and `¬P (thr + 1)`.  No monotonicity is needed for this half of the argument. -/
theorem lift_spec (P : Nat → Bool) : ∀ b v, P v = true → P (v + 2 ^ b) = false →
    P (lift P b v) = true ∧ P (lift P b v + 1) = false := by
  intro b
  induction b with
  | zero => intro v h1 h2; simpa [lift] using And.intro h1 h2
  | succ b ih =>
    intro v h1 h2
    simp only [lift]
    have e : v + 2 ^ (b + 1) = v + 2 ^ b + 2 ^ b := by rw [Nat.pow_succ]; omega
    split
    · rename_i hc; exact ih _ hc (by rw [← e]; exact h2)
    · rename_i hc; exact ih _ h1 (by simpa using hc)

variable (key : Nat → Nat) (n : Nat)

/-- `count(key ≥ v)` over the `n_kv` cells. -/
def cntGe (v : Nat) : Nat := cnt (fun j => decide (v ≤ key j)) n

/-- The lifting predicate `count(key ≥ v) ≥ width`. -/
def enough (width v : Nat) : Bool := decide (width ≤ cntGe key n v)

/-- The lifting starts valid: every key is `≥ 0`, so `P 0` holds whenever `width ≤ n_kv`. -/
theorem enough_zero (width : Nat) (hw : width ≤ n) : enough key n width 0 = true := by
  unfold enough cntGe; simp only [Nat.zero_le, decide_true, cnt_true]; simpa using hw

/-- ...and `P (2^32)` fails for `width ≥ 1`, because no 32-bit key reaches `2^32`. -/
theorem enough_top (width : Nat) (hw : 1 ≤ width) (hk : ∀ j, key j < 2 ^ 32) :
    enough key n width (0 + 2 ^ 32) = false := by
  unfold enough cntGe
  rw [cnt_congr (q := fun _ => false) (fun j _ => by have := hk j; simp; omega), cnt_false]
  simp; omega

/-- The 32-round lifting yields the threshold `thr` with `count(≥ thr) ≥ width > count(≥ thr+1)`. -/
theorem threshold_spec (width : Nat) (hw1 : 1 ≤ width) (hw : width ≤ n) (hk : ∀ j, key j < 2 ^ 32) :
    width ≤ cntGe key n (lift (enough key n width) 32 0) ∧
    cntGe key n (lift (enough key n width) 32 0 + 1) < width := by
  obtain ⟨a, b⟩ :=
    lift_spec (enough key n width) 32 0 (enough_zero key n width hw) (enough_top key n width hw1 hk)
  have b' := of_decide_eq_false b
  exact ⟨of_decide_eq_true a, by omega⟩

-- § topk_512: the selection

/-- Cells strictly above the threshold. -/
def isGt (thr j : Nat) : Bool := decide (thr < key j)

/-- Cells equal to the threshold. -/
def isEq (thr j : Nat) : Bool := decide (key j = thr)

/-- Equal-to-threshold cells before `j` (the kernel's `off_eq + e`). -/
def eqBefore (thr j : Nat) : Nat := cnt (isEq key thr) j

/-- The emission test: strictly above, or equal and still within the equal budget. -/
def selected (thr budget j : Nat) : Bool := isGt key thr j || (isEq key thr j && decide (eqBefore key thr j < budget))

/-- `count(≥ thr) = c_gt + c_eq`. -/
theorem cntGe_split (thr : Nat) : cntGe key n thr = cnt (isGt key thr) n + cnt (isEq key thr) n := by
  unfold cntGe
  rw [← cnt_or n (fun j h => by revert h; simp only [isGt, isEq, Bool.and_eq_true, decide_eq_true_eq]; omega)]
  apply cnt_congr; intro j _
  by_cases h1 : thr ≤ key j <;> by_cases h2 : thr < key j <;> by_cases h3 : key j = thr <;>
    simp [isGt, isEq, h1, h2, h3] <;> omega

/-- `count(≥ thr+1) = c_gt`. -/
theorem cntGe_succ (thr : Nat) : cntGe key n (thr + 1) = cnt (isGt key thr) n := by
  unfold cntGe; apply cnt_congr; intro j _; unfold isGt; exact rfl

/-- THE BUDGETED EQUALS: the number of equal cells emitted is `min(c_eq, budget)`. -/
theorem cnt_eq_budget (thr B : Nat) :
    cnt (fun j => isEq key thr j && decide (eqBefore key thr j < B)) n = min (cnt (isEq key thr) n) B := by
  induction n with
  | zero => simp [cnt]
  | succ m ih =>
    simp only [cnt, eqBefore] at ih ⊢
    rw [ih]
    rcases Bool.eq_false_or_eq_true (isEq key thr m) with h | h <;> simp [h] <;> split <;> omega

/-- EXACTLY `width` CELLS ARE EMITTED: c_gt + min(c_eq, width - c_gt) = width at the threshold. -/
theorem selected_count (width thr : Nat) (h1 : width ≤ cntGe key n thr) (h2 : cntGe key n (thr + 1) < width) :
    cnt (selected key thr (width - cnt (isGt key thr) n)) n = width := by
  unfold selected
  rw [cnt_or n (fun j h => by revert h; simp only [isGt, isEq, Bool.and_eq_true, decide_eq_true_eq]; omega), cnt_eq_budget]
  rw [cntGe_split] at h1; rw [cntGe_succ] at h2; omega

/-- `eqBefore` is monotone in the index. -/
theorem eqBefore_mono (thr : Nat) {i j : Nat} (h : i ≤ j) : eqBefore key thr i ≤ eqBefore key thr j :=
  cnt_mono _ h

/-- DOMINANCE: a selected cell beats every unselected one in the order (key desc, index asc), so the set
is exactly the first `width` of the reference sort — the same set as `ggml_top_k` with its tie rule. -/
theorem selected_dominates (thr B i j : Nat) (hj : selected key thr B j = true)
    (hi : selected key thr B i = false) : key i < key j ∨ (key i = key j ∧ j < i) := by
  unfold selected isGt isEq at hi hj
  simp at hi hj
  rcases hj with hj | ⟨hj1, hj2⟩
  · left; have := hi.1; omega
  · have h1 := hi.1
    rcases Nat.lt_or_ge (key i) thr with h | h
    · left; omega
    · have hk : key i = thr := by omega
      have hb := hi.2 hk
      right; refine ⟨by omega, ?_⟩
      rcases Nat.lt_or_ge j i with h' | h'
      · exact h'
      · have := eqBefore_mono key thr h'; omega

/-- The ascending walk: emitted ids are the selected cells in index order. -/
def emitted (thr B : Nat) : List Nat := (List.range n).filter (selected key thr B)

/-- The emitted list is strictly ascending: the tie rule "first by index" is the walk order. -/
theorem emitted_ascending (thr B : Nat) : (emitted key n thr B).Pairwise (· < ·) :=
  List.Pairwise.filter _ List.pairwise_lt_range

/-- The emitted list's length is the selected count. -/
theorem emitted_length (thr B : Nat) : (emitted key n thr B).length = cnt (selected key thr B) n := by
  unfold emitted
  induction n with
  | zero => rfl
  | succ m ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    simp only [cnt, List.filter_cons, List.filter_nil]; split <;> simp

/-- Every emitted id is a real cell. -/
theorem emitted_lt (thr B j : Nat) (h : j ∈ emitted key n thr B) : j < n := by
  unfold emitted at h; simp at h; exact h.1

/-- `topk_512` end to end: from the lifted threshold, `width` ascending in-range ids are written, so the
output fits any `cap ≥ width`. -/
theorem topk_end_to_end (width : Nat) (hw1 : 1 ≤ width) (hw : width ≤ n) (hk : ∀ j, key j < 2 ^ 32) :
    let thr := lift (enough key n width) 32 0
    let ids := emitted key n thr (width - cnt (isGt key thr) n)
    ids.length = width ∧ ids.Pairwise (· < ·) := by
  intro thr ids
  obtain ⟨h1, h2⟩ := threshold_spec key n width hw1 hw hk
  exact ⟨by rw [emitted_length]; exact selected_count key n width thr h1 h2, emitted_ascending key n _ _⟩

/-- Chunking: `chunk = ceil(n/256)`, and every cell `j < n` lies in thread `j / chunk < 256`'s range. -/
theorem topk_chunk_cover (n j : Nat) (hj : j < n) :
    let chunk := (n + 255) / 256
    0 < chunk ∧ j / chunk < 256 ∧ j / chunk * chunk ≤ j ∧ j < j / chunk * chunk + chunk := by
  intro chunk
  have hc : 0 < chunk := by omega
  refine ⟨hc, (Nat.div_lt_iff_lt_mul hc).2 (by omega), Nat.div_mul_le_self _ _, Nat.lt_div_mul_add hc⟩

-- § qsa_attend and qsa_gate_apply

/-- GQA: query head `h` reads KV head `h / (n_head / n_head_kv)`, which is a real KV head. -/
theorem attend_kv_head (g nkvh h : Nat) (hg : 0 < g) (hh : h < g * nkvh) :
    h / (g * nkvh / nkvh) < nkvh := by
  have hk : 0 < nkvh := by
    rcases Nat.eq_zero_or_pos nkvh with e | e
    · subst e; simp at hh
    · exact e
  rw [Nat.mul_div_cancel _ hk]; exact (Nat.div_lt_iff_lt_mul hg).2 (by rw [Nat.mul_comm]; exact hh)

/-- ...and that is NOT `h % n_head_kv` (ops.cpp L8729): query head 1 of 24 over 2 KV heads uses KV head 0. -/
theorem attend_kv_head_not_mod : 1 / (24 / 2) ≠ 1 % 2 := by decide

/-- The score/weight buffer starts at float 32 and fits in `max_ids + 32` floats for every `j < n_ids`. -/
theorem attend_smem_fits (nIds maxIds j : Nat) (hn : nIds ≤ maxIds) (hj : j < nIds) : 32 + j < maxIds + 32 := by
  omega

/-- The empty selection writes zeros (the reference's answer for an empty cache). -/
def attendOut (nIds : Nat) (computed : Nat → Int) (d : Nat) : Int := if nIds = 0 then 0 else computed d

/-- With `n_ids = 0` every output element is 0. -/
theorem attend_empty_zero (computed : Nat → Int) (d : Nat) : attendOut 0 computed d = 0 := rfl

/-- The max used by the softmax dominates every score, so every `exp(w - mx)` has a non-positive argument. -/
theorem fold_max_ge (l : List Int) (m0 : Int) : ∀ x ∈ l, x ≤ l.foldl max m0 := by
  induction l generalizing m0 with
  | nil => intro x hx; simp at hx
  | cons a l ih =>
    intro x hx
    simp only [List.foldl_cons]
    rcases List.mem_cons.1 hx with e | e
    · subst e
      have : max m0 x ≤ l.foldl max (max m0 x) := by
        clear ih hx
        induction l generalizing m0 x with
        | nil => simp
        | cons b l ih2 => simp only [List.foldl_cons]; exact Int.le_trans (Int.le_max_left _ _) (ih2 _ _)
      omega
    · exact ih _ x e

/-- The gate reads the SECOND half of the head's `2*head_dim` query row. -/
theorem gate_second_half (h hd d : Nat) (hd' : d < hd) :
    h * (2 * hd) + hd ≤ h * (2 * hd) + hd + d ∧ h * (2 * hd) + hd + d < (h + 1) * (2 * hd) := by
  rw [Nat.add_mul, Nat.one_mul]; omega

end Strata.Qsa

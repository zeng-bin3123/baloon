/-!
# QsaSparseAttention
Port of include/ref/kernels/qsa.hpp — the QSA decode-only attention layer.
Covers geometry, step buffer, paged KV, indexer schedule, block scoring,
threshold top-k, GQA attend and sigmoid gate. Exact Int/Nat arithmetic.
-/
set_option linter.unusedVariables false

namespace QsaSparse

-- Geometry record for one QSA layer.
structure Geom where
  nQ : Nat        -- query heads
  nKV : Nat       -- kv heads
  hDim : Nat      -- head dimension
  rot : Nat       -- rotation width
  iHeads : Nat    -- indexer heads
  iDim : Nat      -- indexer dim
  iBlk : Nat      -- indexer block size r
  topk : Nat      -- top-k count
  pgSz : Nat      -- page size

-- Production values.
def prodGeom : Geom := ⟨24, 2, 256, 64, 4, 128, 4, 2048, 512⟩

-- Geometry invariants that validate() checks.
theorem prod_div_qkv : prodGeom.nQ % prodGeom.nKV = 0 := by native_decide
theorem prod_div_hd4 : prodGeom.hDim % 4 = 0 := by native_decide
theorem prod_rot_le_hd : prodGeom.rot ≤ prodGeom.hDim := by native_decide
theorem prod_rot_le_id : prodGeom.rot ≤ prodGeom.iDim := by native_decide
-- Scale 1/sqrt(256) = 1/16.
theorem prod_scale_sq : 16 * 16 = prodGeom.hDim := by rfl

-- Selection width: min(n_kv, topk + r − 1).
def selWidth (g : Geom) (nkv : Nat) : Nat := min nkv (g.topk + g.iBlk - 1)

-- The cap at real geometry is 2051.
theorem sel_cap_val : prodGeom.topk + prodGeom.iBlk - 1 = 2051 := by rfl
-- Below cap the width equals nkv (identity).
theorem sel_identity (n : Nat) (h : n ≤ 2051) : selWidth prodGeom n = n := by
  simp only [selWidth, prodGeom]; omega
-- Above cap the width is 2051.
theorem sel_saturate (n : Nat) (h : 2051 ≤ n) : selWidth prodGeom n = 2051 := by
  simp only [selWidth, prodGeom]; omega

-- Step buffer: [pos, pos+1, (pos+1)/r, selWidth(pos+1)].
def mkStep (g : Geom) (p : Nat) : List Nat :=
  [p, p + 1, (p + 1) / g.iBlk, selWidth g (p + 1)]

-- Four int32 = 16 bytes.
theorem step_sz : 4 * (mkStep prodGeom 0).length = 16 := by rfl
-- n_kv is always pos + 1.
theorem step_nkv_eq (g : Geom) (p : Nat) : (mkStep g p)[1]! = (mkStep g p)[0]! + 1 := by rfl
-- width is derived from n_kv.
theorem step_w_eq (g : Geom) (p : Nat) : (mkStep g p)[3]! = selWidth g ((mkStep g p)[1]!) := by rfl
-- n_bid counts completed blocks.
theorem step_bid_eq (g : Geom) (p : Nat) : (mkStep g p)[2]! = (mkStep g p)[1]! / g.iBlk := by rfl

-- Frozen argument: a host scalar captured at graph creation time.
def frozenVal (cap : Nat) (_ : Nat) : Nat := cap
-- Step-buffer argument: advances each token.
def liveVal (tok : Nat) : Nat := tok

-- Frozen at token 0 never advances.
theorem frozen_stuck (t : Nat) : frozenVal 0 t = 0 := by rfl
-- Live argument advances.
theorem live_inc (t : Nat) : liveVal (t + 1) = liveVal t + 1 := by rfl
-- Frozen width at token 0 is 1 forever.
theorem frozen_w1 (t : Nat) : frozenVal (selWidth prodGeom 1) t = 1 := by rfl

-- Paged KV cache: physical row for cell t, head h.
def kvRow (g : Geom) (tbl : Nat → Nat) (t h : Nat) : Nat :=
  (tbl (t / g.pgSz) * g.nKV + h) * g.pgSz + t % g.pgSz

-- Div/mod lemma for p*ps + o with o < ps.
theorem dm_lem (ps p o : Nat) (ho : o < ps) :
    (p * ps + o) / ps = p ∧ (p * ps + o) % ps = o := by
  refine ⟨?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt ho]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ho]

-- Cell p*ps+o maps to page p slot o.
theorem kv_page (g : Geom) (tbl : Nat → Nat) (p o h : Nat) (ho : o < g.pgSz) :
    kvRow g tbl (p * g.pgSz + o) h = (tbl p * g.nKV + h) * g.pgSz + o := by
  simp only [kvRow, (dm_lem _ p o ho).1, (dm_lem _ p o ho).2]

-- Consecutive cells within a page are contiguous.
theorem kv_contig (g : Geom) (tbl : Nat → Nat) (p o h : Nat) (ho : o + 1 < g.pgSz) :
    kvRow g tbl (p * g.pgSz + (o + 1)) h = kvRow g tbl (p * g.pgSz + o) h + 1 := by
  rw [kv_page _ _ _ _ _ ho, kv_page _ _ _ _ _ (by omega)]; omega

-- Injective page table ⟹ distinct (cell,head) ⟹ distinct rows.
theorem kv_inj (g : Geom) (tbl : Nat → Nat) (hi : ∀ a b, tbl a = tbl b → a = b)
    (t t' h h' : Nat) (hh : h < g.nKV) (hh' : h' < g.nKV) (hps : 0 < g.pgSz)
    (e : kvRow g tbl t h = kvRow g tbl t' h') : t = t' ∧ h = h' := by
  have mo := Nat.mod_lt t hps; have mo' := Nat.mod_lt t' hps
  unfold kvRow at e
  have d1 := dm_lem g.pgSz (tbl (t / g.pgSz) * g.nKV + h) (t % g.pgSz) mo
  have d2 := dm_lem g.pgSz (tbl (t' / g.pgSz) * g.nKV + h') (t' % g.pgSz) mo'
  rw [e] at d1
  have hmod : t % g.pgSz = t' % g.pgSz := d1.2.symm.trans d2.2
  have hquo : tbl (t / g.pgSz) * g.nKV + h = tbl (t' / g.pgSz) * g.nKV + h' := d1.1.symm.trans d2.1
  have dk := dm_lem g.nKV (tbl (t / g.pgSz)) h hh
  have dk' := dm_lem g.nKV (tbl (t' / g.pgSz)) h' hh'
  rw [hquo] at dk
  have hpg : t / g.pgSz = t' / g.pgSz := hi _ _ (dk.1.symm.trans dk'.1)
  exact ⟨by rw [← Nat.div_add_mod t g.pgSz, ← Nat.div_add_mod t' g.pgSz, hpg, hmod],
         dk.2.symm.trans dk'.2⟩

-- Append: write one cell's heads into the pool.
def kvAppend (g : Geom) (tbl : Nat → Nat) (pool : Nat → Int) (pos : Nat) (cur : Nat → Int) : Nat → Int :=
  fun r => if ∃ hd, hd < g.nKV ∧ r = kvRow g tbl pos hd then cur (r % g.pgSz) else pool r

-- Gather: read one cell's head.
def kvRead (g : Geom) (tbl : Nat → Nat) (pool : Nat → Int) (t h : Nat) : Int :=
  pool (kvRow g tbl t h)

-- Writing cell t does not disturb cell t' (injective table).
theorem append_no_clobber (g : Geom) (tbl : Nat → Nat) (hi : ∀ a b, tbl a = tbl b → a = b)
    (pool cur : Nat → Int) (t t' h : Nat) (hh : h < g.nKV) (hps : 0 < g.pgSz) (ne : t ≠ t') :
    kvRead g tbl (kvAppend g tbl pool t cur) t' h = kvRead g tbl pool t' h := by
  simp only [kvRead, kvAppend]
  rw [ite_eq_right_iff.mpr (fun hx => absurd hx ?_)]
  rintro ⟨h2, hh2, e⟩
  exact ne (kv_inj g tbl hi t' t h h2 hh hh2 hps e).1.symm

-- KV bytes at 32K: 12 layers × 2 heads × 256 × 2(K,V) × 2(fp16) × 32768.
theorem cache_bytes_32k : 12 * 2 * 256 * 2 * 2 * 32768 = 805306368 := by native_decide

-- Indexer: slot of cell pos in the raw tail.
def iSlot (g : Geom) (pos : Nat) : Nat := pos % g.iBlk
-- Cell pos completes a block iff it is the last cell.
def iComplete (g : Geom) (pos : Nat) : Bool := pos % g.iBlk == g.iBlk - 1
-- Rotation position of completed block b: its FIRST cell.
def iRotPos (g : Geom) (base b : Nat) : Nat := base + b * g.iBlk

-- Every 4th cell completes at the real geometry.
theorem prod_completion_pattern :
    (List.range 8).map (iComplete prodGeom) = [false, false, false, true, false, false, false, true] := by
  native_decide

-- First ≠ last whenever r > 1.
def iRotPosLast (g : Geom) (base b : Nat) : Nat := base + b * g.iBlk + g.iBlk - 1
theorem rot_first_ne_last (g : Geom) (pb b : Nat) (hr : 1 < g.iBlk) :
    iRotPos g pb b ≠ iRotPosLast g pb b := by simp [iRotPos, iRotPosLast]; omega

-- Frozen at token 0: slot never completes.
theorem frozen_no_complete (t : Nat) : iComplete prodGeom (frozenVal 0 t) = false := by rfl

-- Pooled rows: max_cells / r + 1.
def nPooled (g : Geom) (mc : Nat) : Nat := mc / g.iBlk + 1
-- Spare slot always fits.
theorem spare_ok (g : Geom) (mc nkv : Nat) (h : nkv ≤ mc) :
    nkv / g.iBlk < nPooled g mc := by
  simp only [nPooled]; have := Nat.div_le_div_right (c := g.iBlk) h; omega

-- Spare moves on completion.
theorem spare_advance (g : Geom) (pos : Nat) (hr : 0 < g.iBlk) (hc : iComplete g pos = true) :
    (pos + 1) / g.iBlk = pos / g.iBlk + 1 := by
  simp [iComplete] at hc
  have em := Nat.div_add_mod pos g.iBlk; rw [Nat.mul_comm] at em
  have eq : pos + 1 = (pos / g.iBlk + 1) * g.iBlk := by rw [Nat.add_mul]; omega
  rw [eq, Nat.mul_div_cancel _ hr]

-- Cell-to-block map: min(j/r, n_bid).
def cellBlk (g : Geom) (nbid j : Nat) : Nat := min (j / g.iBlk) nbid

-- Tail cells map to spare slot.
theorem tail_spare (g : Geom) (nbid j : Nat) (hr : 0 < g.iBlk) (h : nbid * g.iBlk ≤ j) :
    cellBlk g nbid j = nbid := by
  simp only [cellBlk]; have : nbid ≤ j / g.iBlk := (Nat.le_div_iff_mul_le hr).mpr h; omega

-- Relu.
def relu (x : Int) : Int := max x 0

-- Sum of per-head Relus.
def headReluSum : List Int → Int
  | [] => 0
  | d :: ds => relu d + headReluSum ds

-- Cell score: bias + Σ_h Relu(dot_h), +1e9 for tail cells.
def cScore (bias : Option Int) (dots : List Int) (tail : Bool) : Int :=
  bias.getD 0 + headReluSum dots + (if tail then 1000000000 else 0)

-- Relu-per-head ≥ Relu-of-sum.
theorem relu_ph_ge (ds : List Int) : relu ds.sum ≤ headReluSum ds := by
  induction ds with
  | nil => simp [relu, headReluSum]
  | cons d ds ih => simp only [List.sum_cons, headReluSum, relu] at *; omega

-- Strictly differs with a negative head.
theorem relu_ph_ne : headReluSum [5, -3] ≠ relu ([5, -3] : List Int).sum := by native_decide

-- Tail bias applied even without bias field.
theorem tail_no_bias (ds : List Int) : cScore none ds true = headReluSum ds + 1000000000 := by
  simp [cScore]
-- Completed blocks get no tail bias.
theorem complete_no_tail (b : Option Int) (ds : List Int) : cScore b ds false = b.getD 0 + headReluSum ds := by
  simp [cScore]

-- Top-k: cell i beats cell j by higher score or same score with smaller index.
def beats (sc : Nat → Int) (i j : Nat) : Bool :=
  if sc j < sc i then true else if sc i = sc j then i < j else false

-- j is selected iff fewer than w cells beat it.
def isSel (sc : Nat → Int) (n w j : Nat) : Bool :=
  decide (((List.range n).filter (fun i => beats sc i j)).length < w)

-- topk: selected ascending, refuse if cap < w or n > 32768.
def topkSel (sc : Nat → Int) (n w cap : Nat) : Option (List Nat) :=
  if cap < w ∨ 32768 < n then none else some ((List.range n).filter (isSel sc n w))

-- Refuse n > 32768.
theorem topk_refuse_long (sc : Nat → Int) (w cap : Nat) : topkSel sc 32769 w cap = none := by
  simp [topkSel]
-- Refuse cap < w.
theorem topk_refuse_cap (sc : Nat → Int) (n w cap : Nat) (h : cap < w) :
    topkSel sc n w cap = none := by simp [topkSel, h]
-- Result is ascending.
theorem topk_asc (sc : Nat → Int) (n w cap : Nat) (ids : List Nat) (h : topkSel sc n w cap = some ids) :
    ids.Pairwise (· < ·) := by
  unfold topkSel at h; split at h
  · cases h
  · cases h; exact (List.pairwise_lt_range).filter _

-- No cell beats itself.
theorem no_self_beat (sc : Nat → Int) (j : Nat) : beats sc j j = false := by simp [beats]

-- Below cap the selection is the identity.
theorem topk_id (sc : Nat → Int) (n cap : Nat) (hc : n ≤ cap) (hn : n ≤ 32768) :
    topkSel sc n n cap = some (List.range n) := by
  simp only [topkSel, show ¬ (cap < n ∨ 32768 < n) by omega, ite_false]
  congr 1; apply List.filter_eq_self.mpr; intro j hj
  have hj' := List.mem_range.mp hj
  have hlen := (List.length_filter_lt_length_iff_exists (l := List.range n) (p := fun i => beats sc i j)).mpr
    ⟨j, hj, by simp [no_self_beat]⟩
  simp only [List.length_range] at hlen; simp [isSel, hlen]

-- Ties ascending: equal scores, width 2, selects 0 and 1.
theorem topk_tie_asc : topkSel (fun _ => 7) 3 2 2 = some [0, 1] := by native_decide
-- Largest cells win.
theorem topk_ex : topkSel (fun i => [3, 9, 1, 9, 5].getD i 0) 5 3 3 = some [1, 3, 4] := by native_decide
-- Step capacity at max cells.
theorem step_cap_2051 : selWidth prodGeom 32768 = 2051 := by rfl

-- GQA head map: integer division.
def gqaMap (g : Geom) (q : Nat) : Nat := q / (g.nQ / g.nKV)

-- 24/2: 12 zeros then 12 ones.
theorem gqa_div_24_2 :
    (List.range 24).map (gqaMap prodGeom) = List.replicate 12 0 ++ List.replicate 12 1 ∧
    (List.range 24).map (· % 2) ≠ (List.range 24).map (gqaMap prodGeom) := by native_decide

-- Abstract weighted sum of values.
def attnSum (wt : Int → Int) (k v : Nat → Int) : List Nat → Int
  | [] => 0
  | j :: js => wt (k j) * v j + attnSum wt k v js

-- Empty ids ⟹ zero.
theorem attn_empty (wt : Int → Int) (k v : Nat → Int) : attnSum wt k v [] = 0 := by rfl

-- Cells outside ids do not affect the result.
theorem attn_isolation (wt : Int → Int) (k v k' v' : Nat → Int) (ids : List Nat)
    (h : ∀ j ∈ ids, k j = k' j ∧ v j = v' j) : attnSum wt k v ids = attnSum wt k' v' ids := by
  induction ids with
  | nil => rfl
  | cons j js ih =>
    simp only [attnSum]
    rw [(h j (List.mem_cons_self ..)).1, (h j (List.mem_cons_self ..)).2,
      ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]

-- Gate index: second half of each 2*hDim block.
def gIdx (g : Geom) (h d : Nat) : Nat := h * (2 * g.hDim) + g.hDim + d
-- Query index: first half.
def qryIdx (g : Geom) (h d : Nat) : Nat := h * (2 * g.hDim) + d

-- Not element-interleaved.
def gIdxInterleaved (g : Geom) (h d : Nat) : Nat := h * (2 * g.hDim) + 2 * d + 1
theorem gate_not_interleaved : gIdx prodGeom 0 1 ≠ gIdxInterleaved prodGeom 0 1 := by native_decide

-- Halves never overlap.
theorem halves_disjoint (g : Geom) (h d d' : Nat) (hd : d < g.hDim) :
    qryIdx g h d ≠ gIdx g h d' := by simp [qryIdx, gIdx]; omega

-- Gate apply f32: attn * sigmoid(gate).
def applyGateF32 (sig : Int → Int) (a g : Int) : Int := a * sig g
-- Gate apply f16: same, then one rounding.
def applyGateF16 (rnd : Int → Int) (sig : Int → Int) (a g : Int) : Int := rnd (applyGateF32 sig a g)

-- One rounding separates them.
theorem gate_one_round (rnd sig : Int → Int) (a g : Int) :
    applyGateF16 rnd sig a g = rnd (applyGateF32 sig a g) := by rfl
-- Sigmoid, not SiLU.
theorem gate_sig_not_silu : applyGateF32 (fun _ => 2) 3 5 ≠ 3 * (5 * 2) := by native_decide

-- Capturable launches: sum over b < cap, guard b ≥ count.
def capSum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => capSum n f + f n

def guardedLaunch (cap cnt : Nat) (f : Nat → Int) : Int :=
  capSum cap (fun b => if b < cnt then f b else 0)

-- Larger capacity is correct.
theorem guard_cap_ok (cnt f) : ∀ cap, cnt ≤ cap → guardedLaunch cap cnt f = guardedLaunch cnt cnt f := by
  intro cap; induction cap with
  | zero =>
    intro h
    have hz : cnt = 0 := by omega
    subst hz; rfl
  | succ c ih =>
    intro h; by_cases hc : cnt ≤ c
    · simp only [guardedLaunch, capSum] at ih ⊢
      rw [ih hc]; simp only [show ¬ (c < cnt) by omega, ite_false, Int.add_zero]
    · have he : cnt = c + 1 := by omega
      subst he; rfl

-- max_blocks must cover 0..n_bid.
theorem max_blk_enough (g : Geom) (mc nkv : Nat) (h : nkv ≤ mc) :
    nkv / g.iBlk + 1 ≤ mc / g.iBlk + 2 := by
  have := Nat.div_le_div_right (c := g.iBlk) h; omega

end QsaSparse

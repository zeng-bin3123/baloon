/-!
# MODULE: qsa_decode_split_attention
SOURCES: src/kernels/cuda/qsa_decode_attn.cu
The split-K ("flash decode") QSA attention: the selected cells are cut into 64-cell chunks per KV head, each
chunk writes a partial `(m, l, acc)` for its 12 query heads, and a merge kernel rescales and combines them.
This module proves the indexing (chunk cover, slot/scratch layout, head grouping, INT8 scale groups) and the
algebraic exactness of the merge for any per-chunk reference value.

## Source semantics
* Geometry is fixed: `HD = 256`, `G = 12` query heads per KV head, `CHUNK = 64`, `THREADS = 256`, and the host
  refuses any `n_head ≠ 12 * n_head_kv` or `head_dim ≠ 256`.
* `n_chunks = ceil(cap / 64)`; chunk `c` holds selection positions `[64c, 64c + n_here)` with
  `n_here = min(64, n_ids - 64c)`; a chunk with `n_here ≤ 0` writes `m = -FLT_MAX, l = 0` and the merge skips it.
* The scratch per query is `[acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head]`, inside
  `qsa_decode_attn_scratch_floats = n_chunks*n_head*(HD+2) + 64`.
* Merge: `M = max_c m_c`, `L = Σ_c l_c e^{m_c - M}`, `acc = Σ_c acc_c e^{m_c - M}`, output `acc / L`.  Because
  `e^{m_c - M} e^{s - m_c} = e^{s - M}`, this equals the single-pass softmax numerator and denominator.
* INT8: one fp16 scale per 64-value group; a lane's 8 values `[8 lane, 8 lane + 8)` share one group.
* Batched form: query `z` offsets every buffer by its own stride, so queries never alias.

## Form template identifiers
HD → `hd`(256), G → `grp`(12), CHUNK → `chunk`(64), n_chunks → `nChunks`, n_here → `nHere`,
slot → `slotOf`, part_acc/part_m/part_l offsets → `accOff`/`mOff`/`lOff`, scratch size → `scratchFloats`,
exponential → abstract `E` with `E (a + b) = E a * E b`, chunk partial → `partialL`/`partialAcc`,
merge → `mergeL`/`mergeAcc`.
-/

namespace Strata.QsaDecode

set_option linter.unusedSimpArgs false

-- § geometry

/-- The fixed head dimension. -/
def hd : Nat := 256
/-- Query heads per KV head. -/
def grp : Nat := 12
/-- Cells per chunk. -/
def chunk : Nat := 64

/-- The host check: only `n_head = 12 * n_head_kv` with `head_dim = 256` is accepted. -/
def geometryOk (nHead nHeadKv headDim : Nat) : Prop := headDim = hd ∧ nHead = grp * nHeadKv

/-- An accepted geometry for 2 KV heads is the 24-head model. -/
theorem geometryOk_24 : geometryOk 24 2 256 := ⟨rfl, rfl⟩

/-- Merge: global query head `h` is KV head `h / 12`, local head `h % 12`, and the pair recovers `h`. -/
theorem head_split (h : Nat) : h / grp * grp + h % grp = h := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod h grp

/-- A head of an accepted geometry maps to a real KV head. -/
theorem head_kv_lt (h nHeadKv : Nat) (hh : h < grp * nHeadKv) : h / grp < nHeadKv := by
  unfold grp at *; omega

/-- The 12 query heads staged in `sq` for KV head `kvh` are exactly heads `12 kvh .. 12 kvh + 11`:
element `i < 12*256` of the staging copy is query head `12 kvh + i / 256`, dim `i % 256`. -/
theorem sq_staging (kvh i : Nat) (hi : i < grp * hd) :
    (kvh * grp) * hd + i = (kvh * grp + i / hd) * hd + i % hd ∧ i / hd < grp := by
  unfold grp hd at *; constructor <;> omega

-- § chunk partition

/-- `n_chunks = ceil(cap / 64)`. -/
def nChunks (cap : Nat) : Nat := (cap + chunk - 1) / chunk

/-- Cells in chunk `c`: `min(64, n_ids - 64c)` (as an integer, may be ≤ 0). -/
def nHere (nIds c : Nat) : Int := min (chunk : Int) ((nIds : Int) - (c * chunk : Nat))

/-- Every selected position `j < n_ids ≤ cap` lies in a launched chunk `j / 64 < n_chunks`. -/
theorem pos_chunk_launched (cap nIds j : Nat) (hn : nIds ≤ cap) (hj : j < nIds) : j / chunk < nChunks cap := by
  unfold nChunks chunk; omega

/-- ...and inside that chunk's live prefix: its local index `j % 64` is `< n_here`. -/
theorem pos_in_live_prefix (nIds j : Nat) (hj : j < nIds) : ((j % chunk : Nat) : Int) < nHere nIds (j / chunk) := by
  unfold nHere chunk
  have := Nat.div_add_mod j 64
  have : j % 64 < 64 := Nat.mod_lt _ (by decide)
  omega

/-- The local index and chunk recover the position: `64 (j/64) + j%64 = j`. -/
theorem pos_chunk_local (j : Nat) : j / chunk * chunk + j % chunk = j := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod j chunk

/-- A chunk past the selection has `n_here ≤ 0` and takes the empty path. -/
theorem chunk_empty_iff (nIds c : Nat) : nHere nIds c ≤ 0 ↔ nIds ≤ c * chunk := by
  unfold nHere chunk; omega

/-- `n_chunks * 64` covers `cap`, so the grid is never short. -/
theorem chunks_cover_cap (cap : Nat) : cap ≤ nChunks cap * chunk := by
  unfold nChunks chunk; omega

/-- Score phase: warp `w` takes cells `w, w+8, ...`; lane `l` holds dims `[8l, 8l+8)`, which for `l < 32`
tile the 256 dims exactly once. -/
theorem lane_dims_tile (l j : Nat) (hl : l < 32) (hj : j < 8) :
    l * 8 + j < hd ∧ (l * 8 + j) / 8 = l ∧ (l * 8 + j) % 8 = j := by
  unfold hd; omega

/-- Softmax phase: lane `l` of a 32-lane warp owns cells `l` and `l + 32`, covering the 64 cells once. -/
theorem softmax_lanes_cover (c : Nat) (hc : c < chunk) :
    (c < 32 ∧ c % 32 = c) ∨ (32 ≤ c ∧ c - 32 < 32 ∧ c % 32 + 32 = c) := by
  unfold chunk at hc; omega

/-- Head phase: warp `w < 8` handles heads `w` and `w + 8`, covering the 12 heads once. -/
theorem warp_heads_cover (h : Nat) (hh : h < grp) : (h < 8 ∧ h % 8 = h) ∨ (8 ≤ h ∧ h % 8 + 8 = h) := by
  unfold grp at hh; omega

-- § slots and scratch layout

/-- The partial slot of (KV head, chunk). -/
def slotOf (nCh kvh c : Nat) : Nat := kvh * nCh + c

/-- Mixed-radix decode. -/
theorem divmod_mix (a b n : Nat) (h : b < n) : (a * n + b) / n = a ∧ (a * n + b) % n = b := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]

/-- Slots are unique per (KV head, chunk): no two blocks write the same partial. -/
theorem slot_injective (nCh k1 c1 k2 c2 : Nat) (h1 : c1 < nCh) (h2 : c2 < nCh)
    (e : slotOf nCh k1 c1 = slotOf nCh k2 c2) : k1 = k2 ∧ c1 = c2 := by
  unfold slotOf at e
  obtain ⟨a1, b1⟩ := divmod_mix k1 c1 nCh h1
  obtain ⟨a2, b2⟩ := divmod_mix k2 c2 nCh h2
  rw [e] at a1 b1
  exact ⟨a1.symm.trans a2, b1.symm.trans b2⟩

/-- Slots stay below `n_head_kv * n_chunks`. -/
theorem slot_lt (nCh nKv kvh c : Nat) (hk : kvh < nKv) (hc : c < nCh) : slotOf nCh kvh c < nKv * nCh := by
  unfold slotOf
  have : (kvh + 1) * nCh ≤ nKv * nCh := Nat.mul_le_mul_right _ hk
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Start of `part_m`. -/
def mOff (nCh nHead : Nat) : Nat := nCh * nHead * hd
/-- Start of `part_l`. -/
def lOff (nCh nHead : Nat) : Nat := mOff nCh nHead + nCh * nHead
/-- `qsa_decode_attn_scratch_floats`. -/
def scratchFloats (nCh nHead : Nat) : Nat := nCh * nHead * (hd + 2) + 64

/-- The three regions are consecutive and end inside the advertised scratch size. -/
theorem scratch_layout_fits (nCh nHead : Nat) : lOff nCh nHead + nCh * nHead ≤ scratchFloats nCh nHead := by
  unfold lOff mOff scratchFloats hd
  rw [Nat.mul_add]; omega

/-- An accumulator element `((slot*12 + h)*256 + t)` stays inside the `acc` region. -/
theorem acc_index_in_region (nCh nKv slot h t : Nat) (hs : slot < nKv * nCh) (hh : h < grp) (ht : t < hd) :
    (slot * grp + h) * hd + t < mOff nCh (grp * nKv) := by
  unfold mOff
  have e1 : slot * grp + h < nKv * nCh * grp := by
    have : (slot + 1) * grp ≤ nKv * nCh * grp := Nat.mul_le_mul_right _ hs
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have e2 : (slot * grp + h + 1) * hd ≤ nKv * nCh * grp * hd := Nat.mul_le_mul_right _ e1
  rw [Nat.add_mul, Nat.one_mul] at e2
  have : nCh * (grp * nKv) * hd = nKv * nCh * grp * hd := by
    rw [Nat.mul_comm nCh, Nat.mul_assoc grp, Nat.mul_comm grp, Nat.mul_comm nKv nCh]
  omega

/-- An m/l element `slot*12 + h` stays inside its `n_chunks*n_head` region. -/
theorem ml_index_in_region (nCh nKv slot h : Nat) (hs : slot < nKv * nCh) (hh : h < grp) :
    slot * grp + h < nCh * (grp * nKv) := by
  have : (slot + 1) * grp ≤ nKv * nCh * grp := Nat.mul_le_mul_right _ hs
  rw [Nat.add_mul, Nat.one_mul] at this
  have e : nCh * (grp * nKv) = nKv * nCh * grp := by
    rw [Nat.mul_comm grp, ← Nat.mul_assoc, Nat.mul_comm nCh nKv]
  omega

/-- Batched queries: query `z` owns `[z*stride, z*stride + stride)`, so two queries never alias. -/
theorem batch_regions_disjoint (stride z1 o1 z2 o2 : Nat) (h1 : o1 < stride) (h2 : o2 < stride)
    (e : z1 * stride + o1 = z2 * stride + o2) : z1 = z2 ∧ o1 = o2 := by
  obtain ⟨a1, b1⟩ := divmod_mix z1 o1 stride h1
  obtain ⟨a2, b2⟩ := divmod_mix z2 o2 stride h2
  rw [e] at a1 b1
  exact ⟨a1.symm.trans a2, b1.symm.trans b2⟩

-- § INT8 scale groups

/-- The INT8 group size. -/
def q8Group : Nat := 64

/-- A lane's 8 consecutive dims `[d0, d0 + 8)` with `d0 = 8 lane` share ONE scale group. -/
theorem load8_one_group (lane j : Nat) (hj : j < 8) : (lane * 8 + j) / q8Group = lane * 8 / q8Group := by
  unfold q8Group; omega

/-- The value thread `t < 256` reads scale `t / 64 < 4 = HD / 64`. -/
theorem value_scale_index (t : Nat) (ht : t < hd) : t / q8Group < hd / q8Group := by
  unfold hd q8Group at *; omega

/-- A row's scales are `row * 4 + g`, distinct across rows and groups. -/
theorem scale_index_injective (r1 g1 r2 g2 : Nat) (h1 : g1 < hd / q8Group) (h2 : g2 < hd / q8Group)
    (e : r1 * (hd / q8Group) + g1 = r2 * (hd / q8Group) + g2) : r1 = r2 ∧ g1 = g2 :=
  batch_regions_disjoint _ r1 g1 r2 g2 h1 h2 e

-- § merge exactness

/-- Integer list sum. -/
def lsum : List Int → Int
  | [] => 0
  | x :: xs => x + lsum xs

/-- Sum of a concatenation. -/
theorem lsum_append (a b : List Int) : lsum (a ++ b) = lsum a + lsum b := by
  induction a with
  | nil => simp [lsum]
  | cons x xs ih => simp only [List.cons_append, lsum, ih]; omega

/-- Scaling a sum. -/
theorem lsum_mul (c : Int) (l : List Int) : c * lsum l = lsum (l.map (c * ·)) := by
  induction l with
  | nil => simp [lsum]
  | cons x xs ih => simp only [lsum, List.map_cons, Int.mul_add, ih]

variable (E : Int → Int) (hE : ∀ a b, E (a + b) = E a * E b)

/-- A chunk's `l`: `Σ e^{s - m}` over its (score, value) cells. -/
def partialL (m : Int) (cells : List (Int × Int)) : Int := lsum (cells.map (fun c => E (c.1 - m)))

/-- A chunk's `acc`: `Σ e^{s - m} v`. -/
def partialAcc (m : Int) (cells : List (Int × Int)) : Int := lsum (cells.map (fun c => E (c.1 - m) * c.2))

/-- The merge denominator `Σ_c l_c e^{m_c - M}`. -/
def mergeL (M : Int) : List (Int × List (Int × Int)) → Int
  | [] => 0
  | (m, cells) :: rest => E (m - M) * partialL E m cells + mergeL M rest

/-- The merge numerator `Σ_c acc_c e^{m_c - M}`. -/
def mergeAcc (M : Int) : List (Int × List (Int × Int)) → Int
  | [] => 0
  | (m, cells) :: rest => E (m - M) * partialAcc E m cells + mergeAcc M rest

include hE in
/-- The rescale identity `e^{m - M} e^{s - m} = e^{s - M}`. -/
theorem rescale (m M s : Int) : E (m - M) * E (s - m) = E (s - M) := by
  have : s - M = (s - m) + (m - M) := by omega
  rw [this, hE, Int.mul_comm]

include hE in
/-- Rescaling one chunk's `l` to the global reference gives the global partial sum. -/
theorem chunk_l_rescaled (m M : Int) (cells : List (Int × Int)) :
    E (m - M) * partialL E m cells = lsum (cells.map (fun c => E (c.1 - M))) := by
  unfold partialL
  rw [lsum_mul, List.map_map]
  congr 1; apply List.map_congr_left; intro c _
  exact rescale E hE m M c.1

include hE in
/-- Rescaling one chunk's `acc` to the global reference gives the global weighted sum. -/
theorem chunk_acc_rescaled (m M : Int) (cells : List (Int × Int)) :
    E (m - M) * partialAcc E m cells = lsum (cells.map (fun c => E (c.1 - M) * c.2)) := by
  unfold partialAcc
  rw [lsum_mul, List.map_map]
  congr 1; apply List.map_congr_left; intro c _
  simp only [Function.comp, ← Int.mul_assoc]; rw [rescale E hE m M c.1]

include hE in
/-- THE MERGE IS EXACT (denominator): for any per-chunk references `m_c`, the merged `L` is the one-pass
softmax denominator `Σ_j e^{s_j - M}` over all selected cells. -/
theorem merge_L_exact (M : Int) (chunks : List (Int × List (Int × Int))) :
    mergeL E M chunks = lsum ((chunks.flatMap (·.2)).map (fun c => E (c.1 - M))) := by
  induction chunks with
  | nil => simp [mergeL, lsum]
  | cons ch rest ih =>
    obtain ⟨m, cells⟩ := ch
    simp only [mergeL, ih, List.flatMap_cons, List.map_append, lsum_append]
    rw [chunk_l_rescaled E hE]

include hE in
/-- THE MERGE IS EXACT (numerator): the merged accumulator is `Σ_j e^{s_j - M} v_j`. -/
theorem merge_acc_exact (M : Int) (chunks : List (Int × List (Int × Int))) :
    mergeAcc E M chunks = lsum ((chunks.flatMap (·.2)).map (fun c => E (c.1 - M) * c.2)) := by
  induction chunks with
  | nil => simp [mergeAcc, lsum]
  | cons ch rest ih =>
    obtain ⟨m, cells⟩ := ch
    simp only [mergeAcc, ih, List.flatMap_cons, List.map_append, lsum_append]
    rw [chunk_acc_rescaled E hE]

/-- An empty chunk contributes nothing to either sum, so skipping it (`m == -FLT_MAX → continue`) is exact. -/
theorem empty_chunk_contributes_nothing (m M : Int) :
    E (m - M) * partialL E m [] = 0 ∧ E (m - M) * partialAcc E m [] = 0 := by
  simp [partialL, partialAcc, lsum]

/-- The chunk max dominates its scores and the global max dominates the chunk maxima, so every exponent
`s - M` and `m_c - M` the kernels evaluate is `≤ 0`. -/
theorem fold_max_ge (l : List Int) (m0 : Int) : m0 ≤ l.foldl max m0 ∧ ∀ x ∈ l, x ≤ l.foldl max m0 := by
  induction l generalizing m0 with
  | nil => simp
  | cons a l ih =>
    simp only [List.foldl_cons]
    obtain ⟨h1, h2⟩ := ih (max m0 a)
    refine ⟨by omega, ?_⟩
    intro x hx
    rcases List.mem_cons.1 hx with e | e
    · subst e; omega
    · exact h2 x e

/-- The 1/sqrt(256) score scale is exactly 1/16. -/
theorem score_scale : (16 : Nat) * 16 = hd := by decide

end Strata.QsaDecode

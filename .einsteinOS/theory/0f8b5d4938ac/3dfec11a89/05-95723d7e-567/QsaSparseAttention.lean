/-!
# MODULE: qsa_sparse_attention
SOURCES: include/strata/kernels/qsa.hpp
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

namespace Strata.Qsa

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

end Strata.Qsa

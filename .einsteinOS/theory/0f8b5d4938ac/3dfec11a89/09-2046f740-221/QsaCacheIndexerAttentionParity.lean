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

namespace Strata.QsaParity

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

end Strata.QsaParity

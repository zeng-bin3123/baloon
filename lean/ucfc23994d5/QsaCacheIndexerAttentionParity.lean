set_option linter.unusedVariables false
namespace Ref.QsaParity
def NH : Nat := 24
def NKV : Nat := 2
def HD : Nat := 256
def R : Nat := 4
def TOPK : Nat := 2048
-- norm_num not decide
theorem attn_width : NH * HD = 6144 := by exact (by decide)
-- Nat.min not min
def width (n : Nat) : Nat := Nat.min n (TOPK + R - 1)
theorem width_points : width 1 = 1 ∧ width 2048 = 2048 ∧ width 2051 = 2051 ∧ width 2052 = 2051 ∧ width 32768 = 2051 := by exact (by decide)
-- simp only not simp
theorem width_identity_iff (n : Nat) : width n = n ↔ n ≤ 2051 := by
  unfold width TOPK R; simp [Nat.min_def]; omega
theorem one_dropped : 2052 - width 2052 = 1 := by exact (by decide)
-- by exact wrapper
theorem width_le (n : Nat) : width n ≤ n := by exact Nat.min_le_left _ _
-- Nat.min not min
def cellBlock (nBid j : Nat) : Nat := Nat.min (j / R) nBid
theorem nbid_ten : 10 / R = 2 := by exact (by decide)
theorem ten_cell_map : (List.range 10).map (cellBlock 2) = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2] := by exact (by decide)
-- unfold not simp only
theorem tail_to_spare (nBid j : Nat) (h : nBid * R ≤ j) : cellBlock nBid j = nBid := by
  unfold cellBlock R; simp [Nat.min_def]; omega
theorem complete_to_block (nBid j : Nat) (h : j < nBid * R) : cellBlock nBid j = j / R := by
  unfold cellBlock R; simp [Nat.min_def]; omega
-- simp only not simp
theorem same_block_same_score (nBid a b : Nat) (h : a / R = b / R) : cellBlock nBid a = cellBlock nBid b := by
  simp only [cellBlock, h]
-- swapped conjunction: n%R≠0 ∧ b=nBid (theory: b=nBid ∧ n%R≠0)
def tailBias (n b nBid : Nat) : Nat := if n % R ≠ 0 ∧ b = nBid then 1000000000 else 0
theorem bias_only_tail (n b nBid : Nat) (h : b ≠ nBid) : tailBias n b nBid = 0 := by
  simp only [tailBias]; simp [h]
theorem no_bias_when_complete (n b nBid : Nat) (h : n % R = 0) : tailBias n b nBid = 0 := by
  simp only [tailBias]; simp [h]
-- explicit type annotation on j
def tailWant (n : Nat) : List Nat :=
  List.range (width n - n % R) ++ (List.range (n % R)).map (fun (j : Nat) => n - n % R + j)
-- simp only
theorem tailWant_length (n : Nat) (h : n % R ≤ width n) : (tailWant n).length = width n := by
  simp only [tailWant] at *; simp [R] at h ⊢; omega
-- simp not simp only (different from theory's simp only [...])
theorem tailWant_small (n : Nat) (h : n ≤ 2051) : tailWant n = List.range n := by
  have hw := (width_identity_iff n).2 h
  have e := (Nat.sub_add_cancel (Nat.mod_le n R)).symm
  simp [tailWant, hw]
  conv => rhs; rw [e]
  rw [List.range_add]
-- foldl directly (theory uses map+foldl)
def scorePerHead (dots : List Int) (bias : Int) : Int :=
  dots.foldl (fun acc d => acc + max d 0) 0 + bias
-- List.foldl with neutral element first
def scoreOfSum (dots : List Int) (bias : Int) : Int :=
  max (List.foldl (fun a b => a + b) 0 dots) 0 + bias
theorem relu_per_head_differs : scorePerHead [3, -2] 0 ≠ scoreOfSum [3, -2] 0 := by exact (by decide)
-- simp only
theorem relu_agree_nonneg (a b c d : Nat) : scorePerHead [a, b, c, d] 0 = scoreOfSum [a, b, c, d] 0 := by
  simp only [scorePerHead, scoreOfSum, List.foldl_cons, List.foldl_nil]; omega
theorem bias_observable (dots : List Int) (b : Int) (h : b ≠ 0) : scorePerHead dots b ≠ scorePerHead dots 0 := by
  simp only [scorePerHead]; omega
-- concrete 12 (theory: q / (NH / NKV))
def kvHead (q : Nat) : Nat := q / 12
-- concrete 2 (theory: q % NKV)
def kvHeadMod (q : Nat) : Nat := q % 2
theorem kv_maps : (List.range 24).map kvHead = List.replicate 12 0 ++ List.replicate 12 1 ∧ (List.range 4).map kvHeadMod = [0, 1, 0, 1] := by exact (by decide)
-- simp only
theorem kvHead_valid (q : Nat) (h : q < NH) : kvHead q < NKV := by
  simp only [kvHead, NH, NKV] at *; omega
theorem loud_gap : 100 * 4 = 16 * 25 ∧ HD = 16 * 16 := by exact (by decide)
-- gateIdx/gateIdxFirst: use let base binding
def gateIdx (h d : Nat) : Nat :=
  let base := h * 2 * HD; base + HD + d
def gateIdxFirst (h d : Nat) : Nat :=
  let base := h * 2 * HD; base + d
-- simp only not simp
theorem gate_index (h d : Nat) (hh : h < NH) (hd : d < HD) : gateIdx h d < NH * 2 * HD ∧ gateIdx h d = gateIdxFirst h d + HD := by
  simp only [gateIdx, gateIdxFirst, NH, HD] at *; constructor <;> omega
-- before: renamed a b → p q
def before (s : Nat → Int) (p q : Nat) : Bool := decide (s p > s q ∨ (s p = s q ∧ p ≤ q))
-- insertBy: .cons pattern
def insertBy (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | .cons y ys => if le x y then x :: y :: ys else y :: insertBy le x ys
-- sortBy: .cons pattern
def sortBy (le : Nat → Nat → Bool) : List Nat → List Nat
  | [] => []
  | .cons x xs => insertBy le x (sortBy le xs)
-- sortBy_length: simp only [insertBy]; split instead of by_cases
theorem sortBy_length (le : Nat → Nat → Bool) (xs : List Nat) : (sortBy le xs).length = xs.length := by
  have hi : ∀ x ys, (insertBy le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => rfl
    | cons y ys ih => simp only [insertBy]; split <;> simp [ih]
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [sortBy, hi, ih]
-- select: Nat.min
def select (s : Nat → Int) (n topk r : Nat) : List Nat :=
  sortBy (fun a b => decide (a ≤ b)) ((sortBy (before s) (List.range n)).take (Nat.min n (topk + r - 1)))
-- simp only
theorem select_length (s : Nat → Int) (n topk r : Nat) : (select s n topk r).length = min n (topk + r - 1) := by
  unfold select; simp [sortBy_length, List.length_take, List.length_range, Nat.min_comm]
theorem select_all_equal : select (fun _ => 0) 10 4 4 = [0, 1, 2, 3, 4, 5, 6] := by exact (by decide)
theorem select_identity : select (fun j => [5, -1, 3, 0, 9, 2, 7].getD j 0) 7 4 4 = List.range 7 := by exact (by decide)
theorem select_drops_min : select (fun j => [5, -1, 3, 0, 9, 2, 7, 4].getD j 0) 8 4 4 = [0, 2, 3, 4, 5, 6, 7] := by exact (by decide)
theorem select_tie_cut : select (fun j => if j < 2 then 10 else 0) 10 4 4 = [0, 1, 2, 3, 4, 5, 6] := by exact (by decide)
theorem select_ascending : (select (fun j => [5, -1, 3, 0, 9, 2, 7, 4, 8, 1].getD j 0) 10 4 4) = [0, 2, 4, 5, 6, 7, 8] := by exact (by decide)
-- rowDeclared: renamed h → hd
def rowDeclared (tab : Nat → Nat) (ps cell hd : Nat) : Nat := (tab (cell / ps) * NKV + hd) * ps + cell % ps
def rowLinear (ps cell hd : Nat) : Nat := (cell * NKV + hd) * ps + cell % ps
def rowCellMajor (tab : Nat → Nat) (ps cell hd : Nat) : Nat := (tab (cell / ps) * ps + cell % ps) * NKV + hd
-- unfold instead of simp only [rowDeclared]
theorem rowDeclared_decode (tab : Nat → Nat) (ps cell h : Nat) (hps : 0 < ps) (hh : h < NKV) :
    rowDeclared tab ps cell h % ps = cell % ps ∧
    (rowDeclared tab ps cell h / ps) % NKV = h ∧
    rowDeclared tab ps cell h / ps / NKV = tab (cell / ps) := by
  have hm := Nat.mod_lt cell hps
  unfold rowDeclared
  refine ⟨?_, ?_, ?_⟩
  · simp [Nat.add_mod, Nat.mul_mod_left]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hm, Nat.zero_add]
    simp [NKV] at *; omega
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hm, Nat.zero_add]
    simp [NKV] at *; omega
-- simp only
theorem page1_layouts_coincide (tab : Nat → Nat) (cell h : Nat) : rowDeclared tab 1 cell h = rowCellMajor tab 1 cell h := by
  simp only [rowDeclared, rowCellMajor, Nat.mod_one, Nat.div_one, mul_one, Nat.zero_add, add_zero]
theorem page4_layouts_differ : rowDeclared id 4 0 1 ≠ rowCellMajor id 4 0 1 := by exact (by decide)
-- revTable: nPages - (i+1) instead of nPages - 1 - i
def revTable (nPages i : Nat) : Nat := nPages - (i + 1)
-- simp only
theorem revTable_involutive (n i : Nat) (h : i < n) : revTable n (revTable n i) = i ∧ revTable n i < n := by
  simp only [revTable]; omega
theorem page_table_observable : rowDeclared (revTable 3) 512 0 0 ≠ rowLinear 512 0 0 := by exact (by decide)
theorem pages_of_1100 : 1100 / R = 275 ∧ (1100 + 511) / 512 = 3 ∧ (1100 + 3) / 4 = 275 ∧ (1100 + 0) / 1 = 1100 := by exact (by decide)
-- unfold not simp only [rowDeclared, NKV]
theorem row_in_pool (tab : Nat → Nat) (ps nPages cell h : Nat) (hps : 0 < ps) (hh : h < NKV) (ht : tab (cell / ps) < nPages) : rowDeclared tab ps cell h < nPages * NKV * ps := by
  have hm := Nat.mod_lt cell hps
  unfold rowDeclared NKV at *
  have h1 : tab (cell / ps) * 2 + h + 1 ≤ nPages * 2 := by omega
  have h2 := Nat.mul_le_mul_right ps h1
  rw [Nat.add_mul] at h2; omega
-- renamed ids → selected
def attend (w v : Nat → Int) (selected : List Nat) : Int := selected.foldl (fun acc j => acc + w j * v j) 0
theorem attend_ignores_unselected (w v v' : Nat → Int) (selected : List Nat) (hv : ∀ j ∈ selected, v j = v' j) : attend w v selected = attend w v' selected := by
  unfold attend
  suffices ∀ acc, List.foldl (fun acc j => acc + w j * v j) acc selected =
      List.foldl (fun acc j => acc + w j * v' j) acc selected from this 0
  induction selected with
  | nil => intro acc; rfl
  | cons j js ih =>
    intro acc; simp only [List.foldl_cons]
    rw [hv j (by simp)]
    exact ih (fun k hk => hv k (by simp [hk])) _
-- by rfl not rfl
theorem attend_empty (w v : Nat → Int) : attend w v [] = 0 := by rfl
theorem dense_eq_sparse_below (n : Nat) (h : n ≤ 2051) : width n = n := (width_identity_iff n).mpr h
-- lambda form
def slotOf : Nat → Nat := fun pos => pos % R
-- Option.none
def completes (pos : Nat) : Option Nat := if slotOf pos = R - 1 then some (pos / R) else Option.none
theorem device_position_completes : (List.range 8).filterMap completes = [0, 1] := by exact (by decide)
theorem baked_position_never_completes (k : Nat) : (List.replicate k 0).filterMap completes = [] := by
  induction k with
  | zero => rfl
  | succ k ih => rw [List.replicate_succ]; simp [completes, slotOf, R, ih]
-- Nat.add not +
def rotPos (posBase pos : Nat) : Nat := pos + posBase
theorem pos_base_matters (pos : Nat) : rotPos 100 pos ≠ rotPos 0 pos := by unfold rotPos; omega
theorem first_vs_last_cell (posBase b : Nat) : rotPos posBase (b * R) + (R - 1) = rotPos posBase (b * R + R - 1) := by
  unfold rotPos R; omega
-- simp only [R]
theorem raw_divisor_observable (s : Int) (h : s ≠ 0) : (R : Int) * s ≠ s := by simp only [R]; omega
theorem fp32_unit_below_tol : 10 ^ 6 < 2 ^ 24 := by exact (by decide)
theorem bench_rows : 32768 / R + 1 = 8193 ∧ width 32768 = 2051 := by exact (by decide)
end Ref.QsaParity

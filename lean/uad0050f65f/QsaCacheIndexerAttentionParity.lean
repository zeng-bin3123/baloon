set_option linter.unusedVariables false
namespace QsaIdxAttnParity

def nHeads : Nat := 24
def nKvHeads : Nat := 2
def headDim : Nat := 256
def blkSize : Nat := 4
def topK : Nat := 2048

theorem outputElems : nHeads * headDim = 6144 := by decide

def selWidth (n : Nat) : Nat := Nat.min n (topK + blkSize - 1)

theorem widthSamples : selWidth 1 = 1 ∧ selWidth 2048 = 2048 ∧ selWidth 2051 = 2051 ∧
    selWidth 2052 = 2051 ∧ selWidth 32768 = 2051 := by decide

theorem widthIsIdIff (n : Nat) : selWidth n = n ↔ n ≤ 2051 := by
  have hs : selWidth n = Nat.min n 2051 := by simp only [selWidth, topK, blkSize]
  constructor
  · intro h; by_contra hc; push_neg at hc
    rw [hs] at h; have h2 := Nat.min_le_right n 2051; linarith
  · intro h; rw [hs]; exact Nat.min_eq_left h

theorem exactlyOneDropped : 2052 - selWidth 2052 = 1 := by decide

theorem widthBound (n : Nat) : selWidth n ≤ n := Nat.min_le_left _ _

def cellBlk (nBid j : Nat) : Nat := Nat.min (j / blkSize) nBid

theorem tenCellNbid : 10 / blkSize = 2 := by decide

theorem tenCellMapping :
    (List.range 10).map (cellBlk 2) = [0,0,0,0,1,1,1,1,2,2] := by native_decide

theorem tailGoesSpare (nBid j : Nat) (h : nBid * blkSize ≤ j) :
    cellBlk nBid j = nBid := by
  have hb : blkSize = 4 := rfl
  simp only [cellBlk, hb] at *
  have : nBid ≤ j / 4 := Nat.le_div_iff_mul_le (by omega) |>.mpr h
  exact Nat.min_eq_right this

theorem completeGoesBlock (nBid j : Nat) (h : j < nBid * blkSize) :
    cellBlk nBid j = j / blkSize := by
  have hb : blkSize = 4 := rfl
  simp only [cellBlk, hb] at *
  have : j / 4 ≤ nBid := by omega
  exact Nat.min_eq_left this

theorem sameBlockShared (nBid a b : Nat) (h : a / blkSize = b / blkSize) :
    cellBlk nBid a = cellBlk nBid b := by simp [cellBlk, h]

def incompleteBias (n b nBid : Nat) : Nat :=
  if b = nBid ∧ n % blkSize ≠ 0 then 1000000000 else 0

theorem noCompleteBias (n b nBid : Nat) (h : b ≠ nBid) :
    incompleteBias n b nBid = 0 := by simp [incompleteBias, h]

theorem noBiasFullTail (n b nBid : Nat) (h : n % blkSize = 0) :
    incompleteBias n b nBid = 0 := by simp [incompleteBias, h]

def expectedSel (n : Nat) : List Nat :=
  List.range (selWidth n - n % blkSize) ++ (List.range (n % blkSize)).map (fun j => n - n % blkSize + j)

theorem expectedSelLen (n : Nat) (h : n % blkSize ≤ selWidth n) :
    (expectedSel n).length = selWidth n := by
  have hb : blkSize = 4 := rfl; simp only [expectedSel, hb] at *; simp; omega

theorem smallSelIsRange (n : Nat) (h : n ≤ 2051) : expectedSel n = List.range n := by
  have hw := (widthIsIdIff n).2 h
  have e : n = (n - n % blkSize) + n % blkSize := (Nat.sub_add_cancel (Nat.mod_le n blkSize)).symm
  simp only [expectedSel, hw]; conv => rhs; rw [e]; rw [List.range_add]

def perHeadScore (dots : List Int) (bias : Int) : Int :=
  List.foldl (· + ·) bias (List.map (fun d => max 0 d) dots)

def sumThenRelu (dots : List Int) (bias : Int) : Int :=
  let s := List.foldl (· + ·) 0 dots
  (if s < 0 then 0 else s) + bias

theorem reluOrderMatters : perHeadScore [3, -2] 0 ≠ sumThenRelu [3, -2] 0 := by native_decide

theorem reluAgreePositive (a b c d : Nat) :
    perHeadScore [a, b, c, d] 0 = sumThenRelu [a, b, c, d] 0 := by
  simp [perHeadScore, sumThenRelu]; omega

theorem biasDetectable (dots : List Int) (b : Int) (hb : b ≠ 0) :
    perHeadScore dots b ≠ perHeadScore dots 0 := by
  simp only [perHeadScore]
  have key : ∀ (xs : List Int) (a : Int), List.foldl (· + ·) a xs = a + List.foldl (· + ·) 0 xs := by
    intro xs; induction xs with
    | nil => simp
    | cons x xs ih => intro a; simp only [List.foldl_cons]; rw [ih (a + x), ih (0 + x)]; ring
  rw [key]; omega

def assignKv (q : Nat) : Nat := q / (nHeads / nKvHeads)
def assignKvMod (q : Nat) : Nat := q % nKvHeads

theorem kvAssignment :
    (List.range 24).map assignKv = List.replicate 12 0 ++ List.replicate 12 1 ∧
    (List.range 4).map assignKvMod = [0, 1, 0, 1] := by native_decide

theorem kvInRange (q : Nat) (hq : q < nHeads) : assignKv q < nKvHeads := by
  have h1 : nHeads = 24 := rfl; have h2 : nKvHeads = 2 := rfl
  simp only [assignKv, h1, h2]; omega

theorem logitScale : 100 * 4 = 16 * 25 ∧ headDim = 16 * 16 := by decide

def gateOff (h d : Nat) : Nat := h * 2 * headDim + headDim + d
def attnOff (h d : Nat) : Nat := h * 2 * headDim + d

theorem gateOffCorrect (h d : Nat) (hh : h < nHeads) (hd : d < headDim) :
    gateOff h d < nHeads * 2 * headDim ∧ gateOff h d = attnOff h d + headDim := by
  have : nHeads = 24 := rfl; have : headDim = 256 := rfl
  simp only [gateOff, attnOff, *] at *; omega

def selBefore (s : Nat → Int) (a b : Nat) : Bool :=
  !(decide (s a < s b ∨ (s a = s b ∧ b < a)))

def stableInsert (le : Nat → Nat → Bool) (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if le x y then x :: y :: ys else y :: stableInsert le x ys

def isort (le : Nat → Nat → Bool) : List Nat → List Nat
  | [] => []
  | x :: xs => stableInsert le x (isort le xs)

theorem isortPreservesLen (le : Nat → Nat → Bool) (xs : List Nat) :
    (isort le xs).length = xs.length := by
  have hi : ∀ x ys, (stableInsert le x ys).length = ys.length + 1 := by
    intro x ys; induction ys with
    | nil => rfl
    | cons y ys ih => simp only [stableInsert]; split_ifs <;> simp [ih]
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [isort, hi, ih]

def pickTop (s : Nat → Int) (n tk r : Nat) : List Nat :=
  isort (fun a b => decide (a ≤ b))
    ((isort (selBefore s) (List.range n)).take (Nat.min n (tk + r - 1)))

theorem pickTopLen (s : Nat → Int) (n tk r : Nat) :
    (pickTop s n tk r).length = Nat.min n (tk + r - 1) := by
  simp [pickTop, isortPreservesLen]

theorem allEqualPick : pickTop (fun _ => 0) 10 4 4 = [0,1,2,3,4,5,6] := by native_decide
theorem identityPick : pickTop (fun j => [5,-1,3,0,9,2,7].getD j 0) 7 4 4 = List.range 7 := by native_decide
theorem dropMinPick : pickTop (fun j => [5,-1,3,0,9,2,7,4].getD j 0) 8 4 4 = [0,2,3,4,5,6,7] := by native_decide
theorem tieCutPick : pickTop (fun j => if j < 2 then 10 else 0) 10 4 4 = [0,1,2,3,4,5,6] := by native_decide
theorem ascendPick : pickTop (fun j => [5,-1,3,0,9,2,7,4,8,1].getD j 0) 10 4 4 = [0,2,4,5,6,7,8] := by native_decide

def poolRow (tab : Nat → Nat) (ps cell h : Nat) : Nat := (tab (cell/ps) * nKvHeads + h) * ps + cell%ps
def linearRow (ps cell h : Nat) : Nat := (cell * nKvHeads + h) * ps + cell%ps
def cellMajorRow (tab : Nat → Nat) (ps cell h : Nat) : Nat := (tab (cell/ps) * ps + cell%ps) * nKvHeads + h

theorem poolDecode (tab : Nat → Nat) (ps cell h : Nat) (hps : 0 < ps) (hh : h < nKvHeads) :
    poolRow tab ps cell h % ps = cell % ps ∧
    (poolRow tab ps cell h / ps) % nKvHeads = h ∧
    poolRow tab ps cell h / ps / nKvHeads = tab (cell/ps) := by
  have hm := Nat.mod_lt cell hps; have : nKvHeads = 2 := rfl
  simp only [poolRow, this] at *
  refine ⟨?_, ?_, ?_⟩
  · simp [Nat.add_mod, Nat.mul_mod_left]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hm, Nat.zero_add]; omega
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hm, Nat.zero_add]; omega

theorem ps1Same (tab : Nat → Nat) (cell h : Nat) :
    poolRow tab 1 cell h = cellMajorRow tab 1 cell h := by
  have : nKvHeads = 2 := rfl
  simp only [poolRow, cellMajorRow, this, Nat.mod_one, Nat.div_one]; omega

theorem ps4Differ : poolRow id 4 0 1 ≠ cellMajorRow id 4 0 1 := by native_decide

def flipTable (nP i : Nat) : Nat := nP - 1 - i

theorem flipInvolution (n i : Nat) (h : i < n) :
    flipTable n (flipTable n i) = i ∧ flipTable n i < n := by simp only [flipTable]; omega

theorem flipObservable : poolRow (flipTable 3) 512 0 0 ≠ linearRow 512 0 0 := by native_decide

theorem cellCounts :
    1100 / blkSize = 275 ∧ (1100+511)/512 = 3 ∧ (1100+3)/4 = 275 ∧ 1100/1 = 1100 := by decide

theorem poolBound (tab : Nat → Nat) (ps nP cell h : Nat) (hps : 0 < ps) (hh : h < nKvHeads)
    (ht : tab (cell/ps) < nP) : poolRow tab ps cell h < nP * nKvHeads * ps := by
  have hm := Nat.mod_lt cell hps; have : nKvHeads = 2 := rfl
  simp only [poolRow, this] at *
  have h1 : tab (cell/ps)*2 + h + 1 ≤ nP*2 := by omega
  have h2 := Nat.mul_le_mul_right ps h1; rw [Nat.add_mul] at h2; omega

def weightedSum (w v : Nat → Int) (ids : List Nat) : Int :=
  ids.foldl (fun s j => s + (w j) * (v j)) (0 : Int)

theorem ignoresOthers (w v v' : Nat → Int) (ids : List Nat)
    (hv : ∀ j ∈ ids, v j = v' j) : weightedSum w v ids = weightedSum w v' ids := by
  suffices ∀ s, List.foldl (fun s j => s + w j * v j) s ids =
      List.foldl (fun s j => s + w j * v' j) s ids from this 0
  induction ids with
  | nil => intro _; rfl
  | cons j js ih => intro s; simp only [List.foldl_cons]; rw [hv j (by simp)]
                    exact ih (fun k hk => hv k (by simp [hk])) _

theorem emptyIsZero (w v : Nat → Int) : weightedSum w v [] = 0 := rfl

theorem sparseMatchesDense (n : Nat) (h : n ≤ 2051) : selWidth n = n :=
  (widthIsIdIff n).2 h

def ringSlot (pos : Nat) : Nat := pos % blkSize

def blockDone (pos : Nat) : Option Nat :=
  if ringSlot pos = blkSize - 1 then some (pos / blkSize) else none

theorem firstTwoBlocks : (List.range 8).filterMap blockDone = [0, 1] := by native_decide

theorem bakedPosNeverDone (k : Nat) :
    (List.replicate k 0).filterMap blockDone = [] := by
  induction k with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, blockDone, ringSlot, blkSize, ih]

def absPos (base pos : Nat) : Nat := base + pos

theorem baseMatters (pos : Nat) : absPos 100 pos ≠ absPos 0 pos := by
  simp only [absPos]; omega

theorem firstVsLast (base b : Nat) :
    absPos base (b * blkSize) + (blkSize - 1) = absPos base (b * blkSize + blkSize - 1) := by
  have : blkSize = 4 := rfl; simp only [absPos, this]; omega

theorem divisorVisible (s : Int) (hs : s ≠ 0) : (blkSize : Int) * s ≠ s := by
  have : blkSize = 4 := rfl; simp only [this]; omega

theorem fp32UlpBound : 10^6 < 2^24 := by decide
theorem benchSetup : 32768 / blkSize + 1 = 8193 ∧ selWidth 32768 = 2051 := by decide

end QsaIdxAttnParity

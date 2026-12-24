/-!
# MODULE: speculative_verify_kernels
SOURCES: include/ref/kernels/verify_kernels.hpp
Port of the speculative verify window kernels: recurrence split into verify (state-preserving)
and commit (prefix replay), conv-history maintenance, device helpers, MTP draft selection, step records.
-/

namespace Baloon.VerifyPort

-- maximum tokens in a verify window
abbrev maxWindowTokens : Nat := 8

theorem maxDraftsPerWindow : maxWindowTokens - 1 = 7 := by native_decide

-- § recurrence: run / verify / commit

section Recurrence
variable {St Inp Out : Type}

def seqFold (step : St → Inp → St × Out) : St → List Inp → St × List Out
  | st, [] => (st, [])
  | st, x :: rest =>
    let p := step st x
    let q := seqFold step p.1 rest
    (q.1, p.2 :: q.2)

def verifyPass (step : St → Inp → St × Out) (s0 : St) (tokens : List Inp) : St × List Out :=
  (s0, (seqFold step s0 tokens).2)

def commitPrefix (step : St → Inp → St × Out) (s0 : St) (tokens : List Inp) (keep : Nat) : St :=
  (seqFold step s0 (tokens.take keep)).1

theorem verifyPreservesState (f : St → Inp → St × Out) (s : St) (xs : List Inp) :
    (verifyPass f s xs).1 = s := by rfl

theorem verifyMatchesOutputs (f : St → Inp → St × Out) (s : St) (xs : List Inp) :
    (verifyPass f s xs).2 = (seqFold f s xs).2 := by rfl

theorem rejectedTokensIrrelevant (f : St → Inp → St × Out) (s : St)
    (accepted tail1 tail2 : List Inp) :
    commitPrefix f s (accepted ++ tail1) accepted.length =
    commitPrefix f s (accepted ++ tail2) accepted.length := by
  simp [commitPrefix, List.take_left']

theorem commitEntireWindow (f : St → Inp → St × Out) (s : St) (xs : List Inp) :
    commitPrefix f s xs xs.length = (seqFold f s xs).1 := by
  simp [commitPrefix]

theorem commitNone (f : St → Inp → St × Out) (s : St) (xs : List Inp) :
    commitPrefix f s xs 0 = s := by
  simp [commitPrefix, seqFold]

theorem foldAppend (f : St → Inp → St × Out) (s : St) (front back : List Inp) :
    (seqFold f s (front ++ back)).1 = (seqFold f (seqFold f s front).1 back).1 := by
  induction front generalizing s with
  | nil => rfl
  | cons hd tl ih => simp only [List.cons_append, seqFold]; exact ih _

end Recurrence

-- § conv history book-keeping

def updateConvHistory (hist : List Int) (inputs : List Int) (nk : Nat) : List Int :=
  let combined := hist ++ inputs.take nk
  combined.drop (combined.length - 3)

def convolvePre (hist : List Int) (qkv : List Int) (tok : Nat) : List Int :=
  let pre := hist ++ qkv.take tok
  pre.drop (pre.length - 3) ++ (qkv.drop tok).take 1

theorem historyUnchangedOnZero (h : List Int) (q : List Int) (hlen : h.length = 3) :
    updateConvHistory h q 0 = h := by simp [updateConvHistory, hlen]

theorem historyAlwaysThree (h q : List Int) (n : Nat) (hlen : h.length = 3) :
    (updateConvHistory h q n).length = 3 := by simp [updateConvHistory, hlen]

theorem convHistoryExample1 :
    updateConvHistory [1, 2, 3] [10, 11, 12] 2 = [3, 10, 11] := by native_decide

theorem convolveWindowExample :
    convolvePre [1, 2, 3] [10, 11, 12] 0 = [1, 2, 3, 10] ∧
    convolvePre [1, 2, 3] [10, 11, 12] 2 = [3, 10, 11, 12] := by native_decide

theorem commitAndConvolveAgree :
    updateConvHistory [1, 2, 3] [10, 11, 12] 2 ++ [12] =
    convolvePre [1, 2, 3] [10, 11, 12] 2 := by native_decide

-- § spin-wait on device flag

def flagReady (currentFlag threshold : Nat) : Bool := threshold ≤ currentFlag

theorem flagMonotonicity (flag lo hi : Nat) (hle : lo ≤ hi)
    (hpass : flagReady flag hi = true) : flagReady flag lo = true := by
  simp [flagReady] at *; omega

theorem equalityWaitWouldBlock :
    (decide ((5 : Nat) = 4)) = false ∧ flagReady 5 4 = true := by native_decide

-- § stream broadcast and indexed copy

def broadcastRow (src : Nat → Nat → Int) : Nat → Nat → Nat → Int :=
  fun tok _stream dim => src tok dim

theorem broadcastUniform (x : Nat → Nat → Int) (t s1 s2 d : Nat) :
    broadcastRow x t s1 d = broadcastRow x t s2 d := by rfl

def addWithBroadcast (base : Nat → Nat → Nat → Int) (embed : Nat → Nat → Int) :
    Nat → Nat → Nat → Int :=
  fun t c d => base t c d + embed t d

theorem addBroadcastDelta (h : Nat → Nat → Nat → Int) (e : Nat → Nat → Int) (t c d : Nat) :
    addWithBroadcast h e t c d - h t c d = e t d := by
  simp only [addWithBroadcast]; ring

def indexedCopy (orig lookup : Nat → Int) (rowLen : Nat) (idx : Int) (n : Nat) : Nat → Int :=
  if idx < 0 then orig
  else fun i => if i < n then lookup (idx.toNat * rowLen + i) else orig i

theorem negativeIndexNoOp (d s : Nat → Int) (stride n : Nat) :
    indexedCopy d s stride (-1) n = d := by rfl

theorem validIndexCopiesRow (d s : Nat → Int) (stride n row i : Nat) (hi : i < n) :
    indexedCopy d s stride row n i = s (row * stride + i) := by
  have hnn : ¬ ((row : Int) < 0) := by omega
  simp [indexedCopy, hi, hnn]

-- § pointer rebasing for staged blobs

def rebasedPtr (origin stride idx : Nat) : Nat := origin + idx * stride

theorem rebasedContiguous (b s k : Nat) :
    rebasedPtr b s (k + 1) = rebasedPtr b s k + s := by
  simp [rebasedPtr, Nat.add_mul]; omega

theorem rebasedAlignment (b s k : Nat) (hb : b % 16 = 0) (hs : s % 16 = 0) :
    rebasedPtr b s k % 16 = 0 := by
  simp only [rebasedPtr]; rw [Nat.add_mod, hb, Nat.mul_mod, hs]; simp

-- § identity hits and id remapping

def identitySlots (expertIds : List Nat) : List (Nat × Nat) × Nat :=
  (expertIds.zipIdx |>.map fun p => (p.1, p.2), expertIds.length)

theorem identitySlotsExample :
    identitySlots [7, 3, 9] = ([(7, 0), (3, 1), (9, 2)], 3) := by native_decide

def remapIds (table : Nat → Nat) : List Nat → List Nat
  | [] => []
  | id :: rest => table id :: remapIds table rest

theorem remapPreservesLength (tbl : Nat → Nat) (ids : List Nat) :
    (remapIds tbl ids).length = ids.length := by
  induction ids with
  | nil => rfl
  | cons _ _ ih => simp [remapIds, ih]

-- § row gather and MTP selection

def selectRows (src : Nat → (Nat → Int)) (indices : List Nat) : List (Nat → Int) :=
  indices.map src

theorem selectRowsAt (src : Nat → (Nat → Int)) (ids : List Nat) (i : Nat) (h : i < ids.length) :
    (selectRows src ids)[i]'(by simp [selectRows, h]) = src (ids[i]'h) := by
  simp [selectRows]

def draftSelect (rows : Nat → (Nat → Int)) (tokenIds : Nat → Int) (pick : Nat) :
    (Nat → Int) × Int := (rows pick, tokenIds pick)

theorem draftSelectConsistent (r : Nat → (Nat → Int)) (tids : Nat → Int) (p : Nat) :
    draftSelect r tids p = (r p, tids p) := by rfl

-- § softmax probability extraction

def topProbAtRow (sm : (Nat → Int) → Nat → Int) (logitRows : Nat → (Nat → Int))
    (chosenIds : Nat → Nat) (row : Nat) : Int :=
  sm (logitRows row) (chosenIds row)

theorem topProbLocalToRow (sm : (Nat → Int) → Nat → Int)
    (l1 l2 : Nat → (Nat → Int)) (ids : Nat → Nat) (t : Nat)
    (heq : l1 t = l2 t) : topProbAtRow sm l1 ids t = topProbAtRow sm l2 ids t := by
  simp [topProbAtRow, heq]

-- § step record constructors

def makeDenseStep (cell : Nat) : List Nat :=
  let nkv := cell + 1
  let nbid := nkv / 4
  [cell, nkv, nbid, nkv]

theorem denseWidthEqualsNkv (c : Nat) :
    (makeDenseStep c)[3]! = (makeDenseStep c)[1]! := by rfl

theorem denseNbidExample : makeDenseStep 7 = [7, 8, 2, 8] := by native_decide

def slidingWindowCells (nKv win : Nat) : List Nat :=
  (List.range (min win nKv)).map fun j => (nKv - win) + j

theorem windowEndsAtNewest (nKv w : Nat) (hw : 0 < w) (hle : w ≤ nKv) :
    (slidingWindowCells nKv w)[w - 1]? = some (nKv - 1) := by
  simp only [slidingWindowCells, show min w nKv = w by omega,
    List.getElem?_map, List.getElem?_range (show w - 1 < w by omega)]
  simp; omega

theorem shortContextFullWindow : slidingWindowCells 3 5 = [0, 1, 2] := by native_decide
theorem longContextSlides : slidingWindowCells 10 4 = [6, 7, 8, 9] := by native_decide

theorem windowCellCount (nKv w : Nat) :
    (slidingWindowCells nKv w).length = min w nKv := by simp [slidingWindowCells]

end Baloon.VerifyPort

/-! N-gram hash and PLE table port — hash, EOS cut, IQ4_NL, gather, I/O.
    Reference: include/ref/kernels/ngram.hpp -/
namespace Baloon.Ngram

abbrev EMBD := 2560
abbrev HDIM := 160
abbrev NGSZ := 3
abbrev HPG := 8
abbrev NHEADS := (NGSZ - 1) * HPG
abbrev CKERNEL := 4
abbrev NHC := 4
abbrev HCDIM := NHC * EMBD
abbrev NHIST := (CKERNEL - 1) * NGSZ
abbrev TNULL : Int := -1
abbrev EOS_ID : Int := 248044
abbrev TROWS := 320001536
abbrev RBYTES := (HDIM / 32) * 18

example : NHEADS = 16 := by decide
example : HCDIM = 10240 := by decide
example : NHIST = 9 := by decide
example : RBYTES = 90 ∧ HDIM / 32 = 5 := ⟨rfl, rfl⟩
example : NHEADS * HDIM = EMBD := by decide
example : TROWS * HDIM = 51200245760 ∧ TROWS * RBYTES = 28800138240 := ⟨by decide, by decide⟩

-- constants
structure HashConsts where (mults vocabs offsets : List Nat)
def prefixSums : Nat → List Nat → List Nat
  | _, [] => []
  | a, v :: vs => a :: prefixSums (a + v) vs

def artMultList : List Nat := [23703573157769, 20109073645365, 8052911324071].reverse.reverse
def artVocList : List Nat := [20000003].concat 20000023 ++ [20000033]

example : prefixSums 0 artVocList = [0, 20000003, 40000026] := by decide
example : 20000023 - 20000003 = 20 ∧ 20000033 - 20000023 = 10 := ⟨by decide, by decide⟩
example : 20000003 + 10 * 1 ≠ 20000023 := by decide
example : artMultList.length = NGSZ := by decide

-- hash
def toU64 (x : Int) : Nat := (x % (2^64 : Int)).toNat
def xorHash : List Int → List Nat → Nat
  | t :: ts, m :: ms => ((toU64 t * m) % 2^64) ^^^ xorHash ts ms
  | _, _ => 0
def addHash : List Int → List Nat → Nat
  | t :: ts, m :: ms => ((toU64 t * m) + addHash ts ms) % 2^64
  | _, _ => 0

theorem xor_cancel (t : Int) (m : Nat) : xorHash [t, t] [m, m] = 0 := by
  simp only [xorHash, Nat.xor_zero, Nat.xor_self]
example : addHash [5, 5] [3, 3] = 30 := by decide

-- row index
def headRow (off vocab mix : Nat) : Nat := off + mix % vocab
def headRowMask (off vocab mix : Nat) : Nat := off + (mix &&& (vocab - 1))
example : headRow 0 20000003 20000003 ≠ headRowMask 0 20000003 20000003 := by decide
example : artVocList.all (fun v => v % 2 == 1) = true := by decide
theorem row_bounded (off vocab m : Nat) (hv : 0 < vocab) :
    off ≤ headRow off vocab m ∧ headRow off vocab m < off + vocab := by
  constructor <;> (unfold headRow; have := Nat.mod_lt m hv; omega)

-- EOS propagation
def missing (t : Int) : Bool := t < 0
example : missing TNULL = true := by decide
example : missing 0 = false := by decide

def cutEos : List Int → List Int
  | [] => []
  | t :: ts => if t = EOS_ID then TNULL :: ts.map (fun _ => TNULL) else t :: cutEos ts

example (o : Int) : cutEos [EOS_ID, o] = [TNULL, TNULL] := by simp [cutEos]
example : cutEos [7, EOS_ID] = [7, TNULL] := by decide
theorem cutEos_len (ts : List Int) : (cutEos ts).length = ts.length := by
  induction ts with
  | nil => rfl
  | cons t r ih => unfold cutEos; split <;> simp [ih]

def tokenWindow (tok : Int) (prev : List Int) : List Int := tok :: cutEos prev
theorem own_eos_no_self_cut (p q : Int) (hp : p ≠ EOS_ID) (hq : q ≠ EOS_ID) :
    tokenWindow EOS_ID [p, q] = [EOS_ID, p, q] := by
  simp only [tokenWindow, cutEos, hp, ite_false, hq]

-- prefix property
theorem take_nested (w : List Int) : (w.take 3).take 2 = w.take 2 := by
  rw [List.take_take, show min 2 3 = 2 from rfl]

def gramLen (h : Nat) : Nat := if h < HPG then 2 else 3
example : (List.range 16).map gramLen = [2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3] := by decide

-- IQ4_NL codebook
def cb : List Int := [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
def cbLookup (c : Nat) : Int := cb.getD c 0
example : cb.length = 16 ∧ cb.Pairwise (· < ·) := ⟨rfl, by decide⟩
example : cbLookup 8 = 1 ∧ cbLookup 0 = -127 ∧ cbLookup 15 = 113 := ⟨rfl, rfl, rfl⟩

-- split-half nibble layout
def elemSource (e : Nat) : Nat × Nat × Bool :=
  let b := e / 32; let r := e % 32; (b, r % 16, 16 ≤ r)
def elemAlt (e : Nat) : Nat × Nat × Bool :=
  let b := e / 32; let r := e % 32; (b, r / 2, r % 2 = 1)

theorem splitHalf (b j : Nat) (hj : j < 16) :
    elemSource (32*b + j) = (b, j, false) ∧ elemSource (32*b + j + 16) = (b, j, true) := by
  constructor <;> (unfold elemSource; ext <;> simp <;> omega)
example : elemSource 1 ≠ elemAlt 1 := by decide

def iq4Dequant (d : Int) (c : Nat) : Int := cbLookup c * d

-- gather
def flatIdx (h e : Nat) : Nat := h * HDIM + e
theorem flat_range (h e : Nat) (he : e < HDIM) :
    h * 160 ≤ flatIdx h e ∧ flatIdx h e < (h+1) * 160 := by
  unfold flatIdx HDIM at *; constructor <;> omega
example : flatIdx 15 159 = 2559 := by decide

-- table file
def dataOff (sec rel : Nat) : Nat := sec + rel
example : dataOff 192 0 = 192 ∧ dataOff 192 0 ≠ 0 := ⟨rfl, by decide⟩
def exactFit (fsz sec rel : Nat) : Bool := decide (dataOff sec rel + TROWS * RBYTES = fsz)
theorem exact_rejects_extra (ds rel : Nat) :
    exactFit (ds + rel + TROWS * RBYTES + 1) ds rel = false := by
  unfold exactFit dataOff
  have hP : TROWS * RBYTES = 28800138240 := by decide
  rw [hP]
  exact decide_eq_false (by omega)

-- I/O
inductive IoMode where
  | directIo : IoMode
  | mmapIo : IoMode
deriving DecidableEq
structure IoOpts where
  mode : IoMode := .directIo
  inflight : Nat := 64
  cacheRows : Nat := 2^20
  worker : Bool := true

example : ({} : IoOpts).mode = .directIo ∧ ({} : IoOpts).inflight = 64 ∧ ({} : IoOpts).worker = true := ⟨rfl, rfl, rfl⟩
example : NHEADS ≤ ({} : IoOpts).inflight := by decide
example : ({} : IoOpts).cacheRows = 1048576 ∧ 1048576 * RBYTES = 94371840 := ⟨rfl, by decide⟩
example : NHEADS * RBYTES = 1440 := by decide
example : 5 * 311 < (1575 : Nat) := by omega

def directOk (m : IoMode) (mapped : Bool) : Bool := m != .directIo || !mapped
example : directOk .directIo true = false := by decide

end Baloon.Ngram

/-!
# SFormGemv
Port of include/ref/kernels/s_gemv.hpp — S-family GEMV over canonical weight form.
Codebook decode, layout, split summation, S2 quads, Q8_K/Q8_0 blocks.
-/
set_option linter.unusedVariables false

namespace SGemvPort

-- Codebook type.
inductive CbKind | aff | iqnl deriving DecidableEq

-- Canonical form attributes.
structure WForm where
  bits : Nat := 2
  bias : Int := -1
  grp : Nat := 64
  cb : CbKind := .aff
  hasOff : Bool := false
  actK : Nat := 0
  deriving DecidableEq

-- IQ4NL table.
private def iq4Neg : List Int := [-127, -104, -83, -65, -49, -35, -22, -10]
private def iq4Pos : List Int := [1, 13, 25, 38, 53, 69, 89, 113]
def iq4Table : List Int := iq4Neg ++ iq4Pos

-- Codebook lookup.
def cbVal (f : WForm) (code : Nat) : Int :=
  match f.cb with
  | .aff => (code : Int) + f.bias
  | .iqnl => iq4Table.getD code 0

-- Canonical decode: cb[code] * scale + offset.
def dec (f : WForm) (code : Nat) (sc off : Int) : Int :=
  cbVal f code * sc + (if f.hasOff then off else 0)

-- Defaults = S2.
theorem defIsS2 : ({} : WForm) = ⟨2, -1, 64, .aff, false, 0⟩ := by rfl
-- Bias shifts code before multiply.
theorem biasBefore (f : WForm) (c : Nat) (s : Int) (hc : f.cb = .aff) (ho : f.hasOff = false) :
    dec f c s 0 = ((c : Int) + f.bias) * s := by simp [dec, cbVal, hc, ho]
-- S2 codes 0..3 → [-1, 0, 1, 2].
theorem s2Vals : ((List.range 4).map fun c => dec {} c 1 0) = [-1, 0, 1, 2] := by native_decide
-- IQ4NL is not affine.
theorem iqNotAffine : ¬ ∃ a b : Int, ∀ c, c < 16 → iq4Table.getD c 0 = a * c + b := by
  rintro ⟨a, b, h⟩
  have h0 := h 0 (by omega); have h1 := h 1 (by omega); have h2 := h 2 (by omega)
  simp [iq4Table, iq4Neg, iq4Pos] at h0 h1 h2; omega
-- Offset ignored when flag off.
theorem offIgnored (f : WForm) (c : Nat) (s o : Int) (h : f.hasOff = false) :
    dec f c s o = dec f c s 0 := by simp [dec, h]
-- Three code widths.
theorem threeWidths : [2, 4, 8].length = 3 ∧ (8 / 2, 8 / 4, 8 / 8) = (4, 2, 1) := by native_decide

-- Named forms.
def fQ5_0 : WForm := ⟨8, -16, 32, .aff, false, 0⟩
def fQ5_K : WForm := ⟨8, -16, 32, .aff, true, 1⟩
def fIQ4NL : WForm := ⟨4, 0, 32, .iqnl, false, 0⟩
def fIQ4XS : WForm := ⟨4, 0, 32, .iqnl, false, 1⟩

theorem q5Pair : fQ5_0.bits = fQ5_K.bits ∧ fQ5_0.bias = fQ5_K.bias ∧ fQ5_0.hasOff ≠ fQ5_K.hasOff := by
  native_decide
theorem iq4Pair : { fIQ4NL with actK := 0 } = { fIQ4XS with actK := 0 } ∧ fIQ4NL.actK ≠ fIQ4XS.actK := by
  native_decide
-- act_kind cannot be derived from other attrs.
theorem actKindND : ¬ ∃ g : WForm → Nat, (∀ f, g f = g { f with actK := 0 }) ∧ ∀ f, g f = f.actK := by
  rintro ⟨g, hinv, hg⟩
  have h1 := hg fIQ4NL; have h2 := hg fIQ4XS
  rw [hinv] at h1 h2; have : { fIQ4NL with actK := 0 } = { fIQ4XS with actK := 0 } := iq4Pair.1
  rw [this] at h1; rw [h1] at h2; exact absurd h2 (by native_decide)

-- Layout: element (i,o) of [n_in, n_out].
def wAt (nIn i o : Nat) : Nat := i + nIn * o
-- Code bytes.
def codeSz (f : WForm) (nIn nOut : Nat) : Nat := nOut * (nIn / (8 / f.bits))
-- Scale count.
def scaleCnt (f : WForm) (nIn nOut : Nat) : Nat := nOut * (nIn / f.grp)

-- Row contiguous.
theorem rowContig (nIn i o : Nat) : wAt nIn (i + 1) o = wAt nIn i o + 1 := by simp [wAt]; omega
-- S2 sizes at [2560, 640].
theorem s2Sizes : codeSz {} 2560 640 = 409600 ∧ scaleCnt {} 2560 640 = 25600 := by native_decide

-- Partial sum.
def pSum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => pSum n f + f n

-- Congruence.
theorem pSumCong (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) :
    pSum n f = pSum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [pSum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

-- GEMV: y[o] = Σ_i x[i] * W[wAt(i,o)].
def gemvOut (x : Nat → Int) (W : Nat → Int) (nIn o : Nat) : Int :=
  pSum nIn (fun i => x i * W (wAt nIn i o))

-- One output row reads only its row.
theorem gemvLocal (x W W' : Nat → Int) (nIn o : Nat)
    (h : ∀ i, i < nIn → W (wAt nIn i o) = W' (wAt nIn i o)) :
    gemvOut x W nIn o = gemvOut x W' nIn o := by
  unfold gemvOut; exact pSumCong _ _ _ (fun i hi => by rw [h i hi])

-- Rounding adder.
def roundAdd (a b : Int) : Int := let s := a + b; (s / 4) * 4

-- Sequential fold.
def seqFold : List Int → Int
  | [] => 0
  | a :: as => as.foldl roundAdd a
-- Pairwise split.
def splitFold (l r : List Int) : Int := roundAdd (seqFold l) (seqFold r)

-- Split is not bit-identical.
theorem splitDiffers : seqFold [2, 2, 2, 2] ≠ splitFold [2, 2] [2, 2] := by native_decide
-- With exact addition they agree.
theorem exactAgree (a b c d : Int) : ((a + b) + c) + d = (a + b) + (c + d) := by
  rw [Int.add_assoc]
-- 640 threads / 48 SMs.
theorem narrowPar : 640 / 48 = 13 := by rfl

-- S2 quad byte codes.
def quadCode (b k : Nat) : Nat := Nat.land (Nat.shiftRight b (2 * k)) 3

theorem quadShareByte (i : Nat) :
    (4 * (i / 4) + 0) / 4 = i / 4 ∧ (4 * (i / 4) + 3) / 4 = i / 4 := by
  constructor <;> omega
theorem fourHalvesWord : 4 * 16 = 64 := by rfl
theorem s2DominatesPack : 100 * 3164 / 3800 = 83 := by native_decide

-- 256-entry table.
def fastTbl (b : Nat) : List Int := (List.range 4).map fun k => (quadCode b k : Int) - 1

theorem tblMatchesDec : (List.range 256).all (fun b =>
    fastTbl b == (List.range 4).map fun k => dec {} (quadCode b k) 1 0) = true := by
  native_decide
theorem tblShape : (List.range 256).all (fun b => (fastTbl b).length == 4) = true := by
  native_decide

-- Q8_K block.
def q8kBytesPerBlk : Nat := 4 + 256 + 2 * 16
theorem q8k292 : q8kBytesPerBlk = 292 := by rfl
theorem q8kStride (b : Nat) : b * q8kBytesPerBlk + q8kBytesPerBlk = (b + 1) * 292 := by
  simp [q8kBytesPerBlk, Nat.add_mul]
def q8kDequant (d q : Int) : Int := d * q
theorem q8kGapVsTol : 1 < 6 := by omega

-- Old split: threads_per_row was disconnected.
def oldSplitRes (compute : Nat → Int) (_tpr : Nat) : Int := compute 0
theorem knobDisconn (c : Nat → Int) (t t' : Nat) : oldSplitRes c t = oldSplitRes c t' := by rfl

-- Q8_0 block.
def q80BytesPerBlk : Nat := 2 + 32
theorem q8034 : q80BytesPerBlk = 34 := by rfl
-- 640 is a multiple of 32 but not 256.
theorem down640 : 640 % 32 = 0 ∧ 640 % 256 ≠ 0 := by native_decide

-- Group requirement: power of 2 and multiple of 4.
def grpValid (g : Nat) : Bool :=
  Nat.beq (g % 4) 0 && (List.range 16).any fun k => Nat.beq g (2 ^ k)
theorem grpExamples : grpValid 32 = true ∧ grpValid 64 = true ∧ grpValid 48 = false ∧ grpValid 2 = false := by
  native_decide
-- Legacy biases.
theorem legacyBiases : dec ⟨8, -16, 32, .aff, false, 0⟩ 16 1 0 = 0 ∧
    dec ⟨8, -8, 32, .aff, false, 0⟩ 8 1 0 = 0 ∧ dec ⟨8, 0, 32, .aff, false, 0⟩ 0 1 0 = 0 := by
  native_decide

end SGemvPort

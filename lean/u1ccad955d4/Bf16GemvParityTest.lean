/-!
# Bf16GemvParityTest
Parity test of the BF16 GEMV: exact bf16 products, naive vs split reduction, relative L1,
activation contract observability, real shapes and the verdict.
Sources: src/kernels/bf16_gemv_parity.cpp
-/
set_option linter.unusedVariables false

namespace GemvParity

def rowDot : List Int → List Int → Int
  | [],      _       => 0
  | _,       []      => 0
  | a :: as, b :: bs => a * b + rowDot as bs

-- § bf16 encoding  (bf16_gemv_parity.cpp bf16 / from16)

/-- `bf16(f)`: the high 16 bits of the f32 word, `(uint16_t)(u >> 16)`. -/
def bf16Of (u : Nat) : Nat := (u >>> 16) % 65536
/-- `from16(h)`: `(uint32_t)h << 16`. -/
def from16 (h : Nat) : Nat := h <<< 16

theorem bf16_from16 (h : Nat) (hh : h < 65536) : bf16Of (from16 h) = h := by
  unfold bf16Of from16
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq, Nat.mul_div_cancel _ (by decide)]
  exact Nat.mod_eq_of_lt hh
/-- Truncation keeps the word's high half: from16(bf16(u)) ≤ u < from16(bf16(u)) + 2^16. -/
theorem from16_bf16 (u : Nat) (hu : u < 2 ^ 32) : from16 (bf16Of u) ≤ u ∧ u < from16 (bf16Of u) + 65536 := by
  unfold bf16Of from16
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
  simp only [show (2 : Nat) ^ 16 = 65536 from rfl]
  have : u / 65536 < 65536 := by omega
  rw [Nat.mod_eq_of_lt this]; omega

/-- bf16 keeps 8 significand bits (7 stored + hidden); f32 has 24. -/
def bf16SigBits : Nat := 8
def f32SigBits : Nat := 24
/-- The product of two bf16 significands is exact in an f32 significand. -/
theorem product_exact (a b : Nat) (ha : a < 2 ^ bf16SigBits) (hb : b < 2 ^ bf16SigBits) :
    a * b < 2 ^ f32SigBits := by
  have h : a * b < 2 ^ bf16SigBits * 2 ^ bf16SigBits := Nat.mul_lt_mul_of_lt_of_lt ha hb
  simp only [bf16SigBits, f32SigBits] at *; omega

-- § split dot  (dot_split: per-chunk float sums of `lanes` products, added into a double)

theorem rowDot_nil_right (xs : List Int) : rowDot xs [] = 0 := by cases xs <;> rfl

theorem rowDot_take_drop (k : Nat) (xs ws : List Int) :
    rowDot (xs.take k) (ws.take k) + rowDot (xs.drop k) (ws.drop k) = rowDot xs ws := by
  induction k generalizing xs ws with
  | zero => simp [rowDot]
  | succ k ih =>
    cases xs with
    | nil => simp [rowDot]
    | cons x xs =>
      cases ws with
      | nil => simp [rowDot, rowDot_nil_right]
      | cons w ws => simp only [List.take_succ_cons, List.drop_succ_cons, rowDot]; have := ih xs ws; omega

/-- `for (c = 0; c < n; c += lanes) t += Σ_{c ≤ i < min(c+lanes, n)} x[i]*w[i]`, with fuel. -/
def dotSplit (lanes : Nat) : Nat → List Int → List Int → Int
  | 0, _, _ => 0
  | fuel + 1, xs, ws =>
    if xs = [] then 0
    else rowDot (xs.take lanes) (ws.take lanes) + dotSplit lanes fuel (xs.drop lanes) (ws.drop lanes)

/-- In exact arithmetic the split sum is the reference dot (dot_ref): the test measures only rounding. -/
theorem dotSplit_exact (lanes fuel : Nat) (hl : 0 < lanes) :
    ∀ xs ws, xs.length ≤ fuel → dotSplit lanes fuel xs ws = rowDot xs ws := by
  induction fuel with
  | zero => intro xs ws h; have : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
            subst this; simp [dotSplit, rowDot]
  | succ f ih =>
    intro xs ws h
    simp only [dotSplit]
    split
    · next he => subst he; simp [rowDot]
    · next he =>
      have hpos : 0 < xs.length := List.length_pos_iff.2 he
      rw [ih (xs.drop lanes) (ws.drop lanes) (by simp <;> omega), rowDot_take_drop]

example : dotSplit 2 5 [1, 2, 3, 4, 5] [1, 1, 1, 1, 1] = 15 := by decide

-- § relative L1  (rel_l1: n = min(|a|, |b|), num = Σ|a-b|, den = Σ|a|)

def l1Num (a b : List Int) : Nat := (List.zipWith (fun x y => (x - y).natAbs) a b).sum
def l1Den (a b : List Int) : Nat := ((a.take (min a.length b.length)).map Int.natAbs).sum

theorem l1Num_refl (a : List Int) : l1Num a a = 0 := by
  unfold l1Num; induction a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.zipWith_cons_cons, List.sum_cons, Int.sub_self, Int.natAbs_zero]; rw [ih]

theorem l1Num_symm (a b : List Int) : l1Num a b = l1Num b a := by
  unfold l1Num; rw [List.zipWith_comm]; congr 2; funext x y
  have h : y - x = -(x - y) := by omega
  rw [h, Int.natAbs_neg]

theorem l1Den_self (a : List Int) : l1Den a a = (a.map Int.natAbs).sum := by
  simp [l1Den]

def l1Norm (xs : List Int) : Nat := xs.foldr (fun x acc => x.natAbs + acc) 0

theorem guardPos (m : Nat) : 1 ≤ max 1 m := Nat.le_max_left 1 m

def kernelOk (num den : Nat) : Bool := decide (100000 * num ≤ den)

theorem kernelOk_zero (den : Nat) : kernelOk 0 den = true := by
  unfold kernelOk; simp

theorem kernelOk_fails_1e4 (den : Nat) (h : 0 < den) : kernelOk den (10000 * den) = false := by
  simp [kernelOk] <;> omega

theorem fp16_above_1e3_threshold : 512 < 1000 := by decide
theorem fp16_above_visibility_floor : 100 < 512 := by decide

def contractVisible (num den : Nat) : Bool := decide (10000 * num > den)

theorem contractVisible_zero (den : Nat) : contractVisible 0 den = false := by
  unfold contractVisible; simp

def outDims : List Nat := [48, 128, 512, 2560]

def testShapes : List (Nat × Nat) := outDims.map (Prod.mk 2560)

theorem testShapes_nIn : testShapes.all (fun s => s.1 == 2560) = true := by decide
theorem testShapes_narrowest : (testShapes.map Prod.snd).foldl min 2560 = 48 := by decide

def shapeScore (tok vis : Bool) : Nat := bif tok then 0 else 1 + bif vis then 0 else 1

def runExit (bad : Nat) : Nat := bad.min 1

theorem shapeScore_clean : shapeScore true true = 0 := rfl

theorem runExit_fail (b : Nat) (h : 0 < b) : runExit b = 1 := by
  simp [runExit, Nat.min_def] <;> omega

theorem runExit_pass : runExit 0 = 0 := rfl

def argResult (isSelftest : Bool) : Option Nat :=
  match isSelftest with | true => none | false => some 2

theorem argResult_reject : argResult false = some 2 := rfl

end GemvParity

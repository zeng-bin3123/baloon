/-!
# DenseWeightLoader
Index parsing, arena compaction, segment list, conversions per chunk, bf16/fp16 exactness.
Sources: include/baloon/core_weights.hpp, src/core/weights.cpp
-/
set_option linter.unusedVariables false

namespace WeightPort

-- § index parsing

def fieldsOk (n : Nat) : Bool := n == 19

theorem fieldsOk_reject (n : Nat) (h : n ≠ 19) : fieldsOk n = false := by simp [fieldsOk, h]
theorem fieldsOk_accept : fieldsOk 19 = true := rfl

-- § engine kind mapping (Bool component separated from Nat)

def engineKind (k : Nat) : Nat × Bool :=
  (if k = 4 then 1 else if k = 5 then 3 else k, k == 4 || k == 5)

theorem engineKind_bf16 : engineKind 4 = (1, true) := rfl
theorem engineKind_fp16 : engineKind 5 = (3, true) := rfl
theorem engineKind_other (k : Nat) (h4 : k ≠ 4) (h5 : k ≠ 5) : engineKind k = (k, false) := by
  simp only [engineKind, h4, h5, if_false,
             show (k == 4) = false from by simp [h4],
             show (k == 5) = false from by simp [h5]]
  rfl

-- § arena compaction

abbrev alignA (a x : Nat) : Nat := (x + a - 1) / a * a

theorem alignA_ge (a x : Nat) (ha : 0 < a) : x ≤ alignA a x := by
  simp only [alignA]
  have h1 := Nat.div_add_mod (x + a - 1) a
  have h2 := Nat.mod_lt (x + a - 1) ha
  rw [Nat.mul_comm] at h1
  omega

def placeRows (a : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | c, s :: ss => c :: placeRows a (c + alignA a s) ss

def poolTotal (a : Nat) (ss : List Nat) : Nat := (ss.map (alignA a)).sum

theorem placeRows_len (a c : Nat) (ss : List Nat) : (placeRows a c ss).length = ss.length := by
  induction ss generalizing c with
  | nil => rfl
  | cons _ _ ih => simp [placeRows, ih]

theorem placeRows_disjoint (a c s t : Nat) (ss : List Nat) (ha : 0 < a) :
    ∃ v, placeRows a c (s :: t :: ss) = c :: v :: placeRows a (v + alignA a t) ss ∧ c + s ≤ v :=
  ⟨c + alignA a s, rfl, by have := alignA_ge a s ha; omega⟩

theorem placeRows_in_pool (a c : Nat) (ss : List Nat) :
    ∀ o ∈ placeRows a c ss, c ≤ o ∧ o ≤ c + poolTotal a ss := by
  induction ss generalizing c with
  | nil => simp [placeRows]
  | cons s ss ih =>
    intro o ho; simp only [placeRows, List.mem_cons] at ho
    simp only [poolTotal, List.map_cons, List.sum_cons]
    rcases ho with rfl | ho
    · exact ⟨Nat.le_refl _, Nat.le_add_right _ _⟩
    · have := ih (c + alignA a s) o ho
      simp only [poolTotal] at this
      constructor <;> omega

theorem poolTotal_split (a : Nat) (xs ys : List Nat) :
    poolTotal a (xs ++ ys) = poolTotal a xs + poolTotal a ys := by
  simp [poolTotal, List.map_append, List.sum_append]

def arenaFits (a p : Nat) : Bool := decide (a ≥ p)

theorem arenaFits_fail (a p : Nat) (h : a < p) : arenaFits a p = false := by
  simp [arenaFits] <;> omega

-- § segment list

def packScale (scales : Nat) (fp16 : Bool) : Nat := if !fp16 then scales else scales / 2

def quantLayout (codes scales offset : Nat) (fp16 : Bool) : List (Nat × Nat × Nat × Nat) :=
  [(0, codes, 0, codes),
   (codes, packScale scales fp16, codes, scales),
   (codes + packScale scales fp16, offset, codes + scales, offset)]

theorem quantLayout_srcStarts (c s o : Nat) (f : Bool) :
    (quantLayout c s o f).map (·.1) = [0, c, c + packScale s f] := rfl

theorem quantLayout_dstStarts (c s o : Nat) (f : Bool) :
    (quantLayout c s o f).map (·.2.2.1) = [0, c, c + s] := rfl

theorem quantLayout_dstSum (c s o : Nat) (f : Bool) :
    ((quantLayout c s o f).map (·.2.2.2)).sum = c + s + o := by
  simp only [quantLayout, List.map, List.sum_cons, List.sum_nil]; omega

theorem quantLayout_srcSum (c s o : Nat) (f : Bool) :
    ((quantLayout c s o f).map (·.2.1)).sum = c + packScale s f + o := by
  simp only [quantLayout, List.map, List.sum_cons, List.sum_nil]; omega

theorem fp16Scale_halves (s : Nat) (h : s % 2 = 0) : packScale s true * 2 = s := by
  simp [packScale] <;> omega

theorem f32Scale_id (s : Nat) : packScale s false = s := rfl

-- § promoted tensors

def tensorPromo (src dst elems : Nat) : Prop := src = 4 * elems ∧ dst = 2 * elems

theorem tensorPromo_halfSize (s d e : Nat) (h : tensorPromo s d e) : s - d = d := by
  obtain ⟨h1, h2⟩ := h; omega

-- § conversion kinds

inductive Xform | ident | highHalf | narrowF16 | expandF16

def xformOut : Xform → Nat → Nat
  | .ident,     n => n
  | .highHalf,  n => n / 4 * 2
  | .narrowF16, n => n / 4 * 2
  | .expandF16, n => n / 2 * 4

def xformDstAt : Xform → Nat → Nat
  | .ident,     d => d
  | .highHalf,  d => d / 2
  | .narrowF16, d => d / 2
  | .expandF16, d => d * 2

theorem ident_abut (d n : Nat) : xformDstAt .ident d + xformOut .ident n = xformDstAt .ident (d + n) := rfl

theorem highHalf_abut (d n : Nat) (hd : d % 4 = 0) (hn : n % 4 = 0) :
    xformDstAt .highHalf d + xformOut .highHalf n = xformDstAt .highHalf (d + n) := by
  simp [xformDstAt, xformOut] <;> omega

theorem narrowF16_abut (d n : Nat) (hd : d % 4 = 0) (hn : n % 4 = 0) :
    xformDstAt .narrowF16 d + xformOut .narrowF16 n = xformDstAt .narrowF16 (d + n) := by
  simp [xformDstAt, xformOut] <;> omega

theorem expandF16_abut (d n : Nat) (hn : n % 2 = 0) :
    xformDstAt .expandF16 d + xformOut .expandF16 n = xformDstAt .expandF16 (d + n) := by
  simp [xformDstAt, xformOut] <;> omega

abbrev STAGE : Nat := 8 * 1024 * 1024

theorem stageOut_bounded (x : Xform) (n : Nat) (h : n ≤ STAGE) : xformOut x n ≤ 2 * STAGE := by
  cases x <;> simp [xformOut] <;> omega

theorem expandOverflow : STAGE < xformOut .expandF16 STAGE := by decide
theorem stageEven : STAGE % 2 = 0 := by decide
theorem stageMult4 : STAGE % 4 = 0 := by decide

-- § trimming odd widening chunks (match on n%2)

def chunkFit (n : Nat) : Option Nat :=
  match n % 2 with
  | 0 => some n
  | _ => if n = 1 then none else some (n - 1)

theorem chunkFit_valid (n m : Nat) (h : chunkFit n = some m) (hn : 0 < n) :
    m % 2 = 0 ∧ 0 < m ∧ m ≤ n := by
  unfold chunkFit at h
  cases hmod : n % 2 with
  | zero =>
    simp [hmod] at h; subst h; exact ⟨hmod, hn, Nat.le_refl n⟩
  | succ k =>
    simp [hmod] at h
    obtain ⟨h1, rfl⟩ := h
    omega

theorem chunkFit_reject_one : chunkFit 1 = none := rfl

-- § the chunk loop  (weights.cpp load: n = min(CHUNK, rem), trimmed by one byte when widening an odd remainder)

/-- One round of the loop: at most `STAGE` source bytes; a widening round never ends on half an fp16 element. -/
def chunkLen (widening : Bool) (rem : Nat) : Nat :=
  if widening && min STAGE rem % 2 == 1 then min STAGE rem - 1 else min STAGE rem

/-- The chunk sizes the loop reads for a segment of `src` bytes (`fuel` bounds the recursion). -/
def chunkList (widening : Bool) : Nat → Nat → List Nat
  | 0, _ => []
  | _ + 1, 0 => []
  | f + 1, rem => let n := chunkLen widening rem; if n = 0 then [] else n :: chunkList widening f (rem - n)

theorem chunkLen_le_stage (w : Bool) (r : Nat) : chunkLen w r ≤ STAGE := by
  unfold chunkLen; split <;> omega

theorem chunkLen_le_rem (w : Bool) (r : Nat) : chunkLen w r ≤ r := by
  unfold chunkLen; split <;> omega

/-- A widening round over an even remainder reads an even number of bytes. -/
theorem chunkLen_even (r : Nat) (h : r % 2 = 0) : chunkLen true r % 2 = 0 := by
  unfold chunkLen
  have : STAGE % 2 = 0 := by decide
  split <;> simp_all <;> omega

theorem chunkList_le_stage (w : Bool) (f r : Nat) : ∀ n ∈ chunkList w f r, n ≤ STAGE := by
  induction f generalizing r with
  | zero => simp [chunkList]
  | succ f ih =>
    intro n hn
    cases r with
    | zero => simp [chunkList] at hn
    | succ r =>
      simp only [chunkList] at hn
      split at hn
      · simp at hn
      · simp only [List.mem_cons] at hn
        rcases hn with h | h
        · rw [h]; exact chunkLen_le_stage w _
        · exact ih _ n h

/-- With enough rounds the chunks cover the segment exactly (copy / narrowing: any size; widening: an even size). -/
theorem chunkList_sum (w : Bool) (f r : Nat) (hf : r ≤ f) (hw : w = true → r % 2 = 0) :
    (chunkList w f r).sum = r := by
  induction f generalizing r with
  | zero => have : r = 0 := by omega
            subst this; rfl
  | succ f ih =>
    cases r with
    | zero => rfl
    | succ r =>
      simp only [chunkList]
      have hpos : 0 < chunkLen w (r + 1) := by
        have : 2 ≤ STAGE := by decide
        cases w with
        | false =>
          have key : chunkLen false (r + 1) = min STAGE (r + 1) := by unfold chunkLen; simp
          rw [key]
          exact Nat.lt_of_lt_of_le (by decide : 0 < 1)
            (Nat.le_min_of_le_of_le (by decide) (by omega))
        | true =>
          have hev := hw rfl
          have hr1 : 2 ≤ r + 1 := by omega
          have hmin : 2 ≤ min STAGE (r + 1) := Nat.le_min_of_le_of_le (by decide) hr1
          have hmin_even : min STAGE (r + 1) % 2 = 0 := by
            cases Nat.lt_or_ge (r + 1) STAGE with
            | inl hlt => rw [Nat.min_eq_right (Nat.le_of_lt hlt)]; exact hev
            | inr hge => rw [Nat.min_eq_left hge]; decide
          have hcond : ¬ (min STAGE (r + 1) % 2 == 1) = true := by simp [hmin_even]
          unfold chunkLen; simp only [Bool.true_and, hcond]
          exact Nat.lt_of_lt_of_le (by decide : 0 < 2) hmin
      split
      · omega
      · rename_i hn
        simp only [List.sum_cons]
        have hle := chunkLen_le_rem w (r + 1)
        have hev : w = true → (r + 1 - chunkLen w (r + 1)) % 2 = 0 := by
          intro hw'; subst hw'
          have h1 := hw rfl; have h2 := chunkLen_even (r + 1) h1; omega
        rw [ih _ (by omega) hev]
        omega

example : chunkList false 4 (STAGE + 5) = [STAGE, 5] := by decide
example : chunkList true 4 (STAGE + 6) = [STAGE, 6] := by decide

-- § bit-level conversion exactness

theorem bf16_shift (h lo : Nat) (hlo : lo < 65536) : (h * 65536 + lo) >>> 16 = h := by
  rw [Nat.shiftRight_eq_div_pow]; omega

theorem bf16_roundtrip (h : Nat) : ((h * 65536) >>> 16) * 65536 = h * 65536 := by
  rw [Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 16 = 65536 from rfl, Nat.mul_div_cancel _ (by decide)]

-- normalWide: distributed (e+112)*8388608 = e*8388608 + 112*8388608
def normalWide (s e m : Nat) : Nat :=
  s * 2147483648 + e * 8388608 + 112 * 8388608 + m * 8192

theorem normalWide_mantissa (s e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) :
    (normalWide s e m % 8388608) / 8192 = m := by
  simp only [normalWide]; omega

theorem normalWide_exponent (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) :
    normalWide 0 e m / 8388608 = e + 112 ∧ 1 ≤ e + 112 ∧ e + 112 ≤ 254 := by
  simp only [normalWide]; omega

theorem normalWide_injective (e m e' m' : Nat) (he : 1 ≤ e ∧ e ≤ 30) (he' : 1 ≤ e' ∧ e' ≤ 30)
    (hm : m < 1024) (hm' : m' < 1024) (h : normalWide 0 e m = normalWide 0 e' m') :
    e = e' ∧ m = m' := by
  simp only [normalWide] at h; omega

-- § skipped rows and report

structure TensorRef where
  elems : Nat
  codeBits : Nat
  nbytes : Nat
  isResident : Bool

def skipRef (ne0 ne1 cb sz : Nat) : TensorRef :=
  { elems := ne0 * (if ne1 > 0 then ne1 else 1), codeBits := cb, nbytes := sz, isResident := false }

def loadRef (ne0 ne1 cb sz : Nat) : TensorRef :=
  { elems := ne0 * (if ne1 > 0 then ne1 else 1), codeBits := cb, nbytes := sz, isResident := true }

theorem skip_meta_match (a b c d : Nat) :
    (skipRef a b c d).elems = (loadRef a b c d).elems ∧
    (skipRef a b c d).nbytes = (loadRef a b c d).nbytes ∧
    (skipRef a b c d).isResident = false := ⟨rfl, rfl, rfl⟩

theorem elems1d (a c d : Nat) : (loadRef a 0 c d).elems = a := by simp [loadRef]

def needsNativeFmt (codeBits dstBytes : Nat) : Bool := 0 < codeBits && dstBytes == 0

theorem needsNativeFmt_shapeOnly (cb : Nat) (h : cb ≠ 0) : needsNativeFmt cb 0 = true := by
  simp [needsNativeFmt] <;> omega

def convertCount (promoted raw16 : Bool) : Nat :=
  if promoted then (if raw16 then 0 else 1) else 0

theorem convertCount_raw16 (p : Bool) : convertCount p true = 0 := by cases p <;> rfl

end WeightPort

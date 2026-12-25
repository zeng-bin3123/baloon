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

-- § segment conversion chunks  (weights.cpp convert_segment)

inductive WConv where
  | copy | widenF16 | bf16High | toF16
  deriving DecidableEq, Repr

/-- The element group a chunk must not split: Copy 1, WidenF16 2 (f16 in), Bf16High/ToF16 4 (f32 in). -/
def convGroup : WConv → Nat
  | .copy => 1
  | .widenF16 => 2
  | .bf16High => 4
  | .toF16 => 4

/-- Bytes written for `n` source bytes: memcpy n, 4*(n/2), 2*(n/4), 2*(n/4). -/
def convOut : WConv → Nat → Nat
  | .copy, n => n
  | .widenF16, n => 4 * (n / 2)
  | .bf16High, n => 2 * (n / 4)
  | .toF16, n => 2 * (n / 4)

theorem convGroup_pos (c : WConv) : 0 < convGroup c := by cases c <;> decide

/-- `step = chunk - chunk % group; if (step == 0) step = group;` -/
def convStep (c : WConv) (chunk : Nat) : Nat :=
  if chunk - chunk % convGroup c = 0 then convGroup c else chunk - chunk % convGroup c

theorem convStep_pos (c : WConv) (chunk : Nat) : 0 < convStep c chunk := by
  have := convGroup_pos c
  unfold convStep; split <;> omega

theorem convStep_mod (c : WConv) (chunk : Nat) : convStep c chunk % convGroup c = 0 := by
  unfold convStep; split
  · exact Nat.mod_self _
  · exact Nat.sub_mod_eq_zero_of_mod_eq (Nat.mod_mod _ _).symm

theorem convStep_le (c : WConv) (chunk : Nat) (h : convGroup c ≤ chunk) : convStep c chunk ≤ chunk := by
  unfold convStep; split <;> omega

/-- The reads of the while loop: (src offset, n) with n = min(step, src_bytes - done). -/
def segReads (step : Nat) : Nat → Nat → Nat → List (Nat × Nat)
  | 0, _, _ => []
  | fuel + 1, done, src =>
    if done < src then (done, min step (src - done)) :: segReads step fuel (done + min step (src - done)) src
    else []

/-- With enough iterations the reads cover exactly the remaining source bytes. -/
theorem segReads_cover (step fuel done src : Nat) (hs : 0 < step) (hf : src - done ≤ fuel) :
    ((segReads step fuel done src).map Prod.snd).sum = src - done := by
  induction fuel generalizing done with
  | zero => simp [segReads] <;> omega
  | succ f ih =>
    simp only [segReads]
    split
    · simp only [List.map_cons, List.sum_cons]
      have := ih (done + min step (src - done)) (by omega)
      omega
    · simp <;> omega

/-- Reads are contiguous: each starts where the previous one ended. -/
theorem segReads_head (step fuel done src : Nat) (h : done < src) :
    (segReads step (fuel + 1) done src).head? = some (done, min step (src - done)) := by
  simp [segReads, h]

theorem segReads_le_step (step fuel done src : Nat) : ∀ r ∈ segReads step fuel done src, r.2 ≤ step := by
  induction fuel generalizing done with
  | zero => simp [segReads]
  | succ f ih =>
    intro r hr; simp only [segReads] at hr
    split at hr
    · simp only [List.mem_cons] at hr
      rcases hr with rfl | hr
      · exact Nat.min_le_left _ _
      · exact ih _ r hr
    · simp at hr

/-- "Chunks never split an element": with step and src_bytes multiples of the group, every read is. -/
theorem segReads_whole (g step fuel done src : Nat) (hst : step % g = 0) (hsrc : src % g = 0)
    (hd : done % g = 0) : ∀ r ∈ segReads step fuel done src, r.2 % g = 0 := by
  induction fuel generalizing done with
  | zero => simp [segReads]
  | succ f ih =>
    intro r hr; simp only [segReads] at hr
    split at hr
    · simp only [List.mem_cons] at hr
      have hm : min step (src - done) % g = 0 := by
        rcases Nat.le_total step (src - done) with h | h
        · rw [Nat.min_eq_left h]; exact hst
        · rw [Nat.min_eq_right h]; exact Nat.sub_mod_eq_zero_of_mod_eq (by rw [hsrc, hd])
      rcases hr with rfl | hr
      · exact hm
      · exact ih _ (by rw [Nat.add_mod, hd, hm]; simp) r hr
    · simp at hr

/-- Output of a widening segment whose reads are whole f16 elements: twice the source bytes,
    so `out == s.dst_bytes` holds exactly when dst_bytes = 2 * src_bytes. -/
theorem widen_out_total (rs : List (Nat × Nat)) (h : ∀ r ∈ rs, r.2 % 2 = 0) :
    (rs.map fun r => convOut .widenF16 r.2).sum = 2 * (rs.map Prod.snd).sum := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    have := h r (by simp)
    rw [ih (fun x hx => h x (by simp [hx]))]
    simp only [convOut]
    omega

example : segReads (convStep .widenF16 7) 10 0 10 = [(0, 6), (6, 4)] := by decide
example : convStep .bf16High 3 = 4 := by decide
example : convStep .copy 5 = 5 := by decide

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

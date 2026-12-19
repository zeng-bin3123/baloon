/-!
# MODULE: dense_weight_loader
SOURCES: src/core/weights.cpp
Dense-weight loader: byte conversions, segment lists, index kind remap, and compaction.
-/

namespace Ref.DenseWeightLoader

inductive Conv where
  | copy | bf16High | toF16 | widenF16

def outBytes (cv : Conv) (n : Nat) : Nat :=
  match cv with
  | .copy => n
  | .bf16High => n / 4 * 2
  | .toF16 => n / 4 * 2
  | .widenF16 => n / 2 * 4

theorem outBytes_le_double (cv : Conv) (n : Nat) : outBytes cv n ≤ 2 * n := by
  rcases cv with _ | _ | _ | _ <;> simp [outBytes] <;> omega

def CHUNK : Nat := 8 * 1024 * 1024

theorem stage_out_suffices (cv : Conv) {n : Nat} (h : n ≤ CHUNK) : outBytes cv n ≤ 2 * CHUNK :=
  Nat.le_trans (outBytes_le_double cv n) (by omega)

theorem promoted_sizes (e : Nat) : outBytes .bf16High (4 * e) = 2 * e ∧ outBytes .toF16 (4 * e) = 2 * e := by
  constructor <;> simp [outBytes] <;> omega

theorem widen_exact_size (m : Nat) : outBytes .widenF16 (2 * m) = 4 * m := by
  simp [outBytes]; omega

theorem halving_additive (a b : Nat) : outBytes .bf16High (4 * a + 4 * b) =
    outBytes .bf16High (4 * a) + outBytes .bf16High (4 * b) := by
  simp [outBytes]; omega

theorem chunk_even : CHUNK % 2 = 0 := by native_decide

theorem odd_tail_trim {n : Nat} (hodd : n % 2 = 1) (h1 : n ≠ 1) : (n - 1) % 2 = 0 ∧ 0 < n - 1 := by
  constructor <;> omega

theorem bf16_high_one : ((0x3F800000 : UInt32) >>> 16).toUInt16 = 0x3F80 := by native_decide

structure Seg where
  conv : Conv
  srcOff : Nat
  srcBytes : Nat
  dstOff : Nat
  dstBytes : Nat

def srcScale (scales : Nat) (fp16 : Bool) : Nat :=
  match fp16 with
  | true => scales / 2
  | false => scales

def quantSegs (codes scales offset : Nat) (fp16 : Bool) : List Seg :=
  let codeSeg : Seg := ⟨.copy, 0, codes, 0, codes⟩
  let scaleSeg := if scales = 0 then ([] : List Seg) else
    [⟨if fp16 then .widenF16 else .copy, codes, srcScale scales fp16, codes, scales⟩]
  let offSeg := if offset = 0 then ([] : List Seg) else
    [⟨.copy, codes + srcScale scales fp16, offset, codes + scales, offset⟩]
  [codeSeg] ++ scaleSeg ++ offSeg

def srcSum (ss : List Seg) : Nat := ss.foldl (fun acc s => acc + s.srcBytes) 0
def dstSum (ss : List Seg) : Nat := ss.foldl (fun acc s => acc + s.dstBytes) 0


theorem quant_src_sum (c s o : Nat) (f : Bool) :
    srcSum (quantSegs c s o f) = c + srcScale s f + o := by
  unfold quantSegs srcSum srcScale
  by_cases hs : s = 0 <;> by_cases ho : o = 0 <;> simp_all <;> cases f <;> simp_all <;> omega

theorem quant_dst_sum (c s o : Nat) (f : Bool) :
    dstSum (quantSegs c s o f) = c + s + o := by
  unfold quantSegs dstSum
  by_cases hs : s = 0 <;> by_cases ho : o = 0 <;> simp_all <;> omega

theorem segment_check_iff (c s o srcB dstB : Nat) (fp : Bool) :
    (srcSum (quantSegs c s o fp) = srcB ∧ dstSum (quantSegs c s o fp) = dstB) ↔
      (c + srcScale s fp + o = srcB ∧ c + s + o = dstB) := by
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨quant_src_sum c s o fp ▸ h1, quant_dst_sum c s o fp ▸ h2⟩
  · rintro ⟨h1, h2⟩; exact ⟨by rw [quant_src_sum]; exact h1, by rw [quant_dst_sum]; exact h2⟩

def remapKind (k : Nat) : Nat × Bool :=
  match k with
  | 4 => (1, true)
  | 5 => (3, true)
  | other => (other, false)

theorem remap_raw (k : Nat) (h : (remapKind k).2 = true) : k = 4 ∨ k = 5 := by
  revert h; unfold remapKind; split <;> simp_all

def rowParsed (fields : Nat) : Bool :=
  decide (fields = 19)

theorem short_row_refused {n : Nat} (h : n ≠ 19) : rowParsed n = false := by
  unfold rowParsed; exact decide_eq_false h

def align256 (x : Nat) : Nat :=
  ((x + 255) / 256) * 256

theorem align256_ge (x : Nat) : x ≤ align256 x := by
  show x ≤ (x + 255) / 256 * 256; omega

theorem align256_mod (x : Nat) : align256 x % 256 = 0 := by
  show ((x + 255) / 256 * 256) % 256 = 0; omega

def place : List (Bool × Nat) → Nat → List Nat × Nat
  | [], cur => ([], cur)
  | (skip, sz) :: rest, cur =>
    if skip then place rest cur
    else
      let result := place rest (cur + align256 sz)
      (cur :: result.1, result.2)

def keptBytes : List (Bool × Nat) → Nat
  | [] => 0
  | (skip, sz) :: rest => if skip then keptBytes rest else sz + keptBytes rest

theorem place_pool_ge : ∀ (rows : List (Bool × Nat)) (at_ : Nat),
    at_ + keptBytes rows ≤ (place rows at_).2 := by
  intro rows; induction rows with
  | nil => intro at_; simp [place, keptBytes]
  | cons hd tl ih =>
    intro at_; obtain ⟨skip, sz⟩ := hd
    simp only [place, keptBytes]
    split
    · simpa using ih at_
    · have hge := align256_ge sz; have := ih (at_ + align256 sz)
      simp; omega

theorem place_pool_mono : ∀ (rows : List (Bool × Nat)) (at_ : Nat), at_ ≤ (place rows at_).2 := by
  intro rows at_; linarith [place_pool_ge rows at_, keptBytes rows |>.zero_le]

theorem place_aligned : ∀ (rows : List (Bool × Nat)) (at_ : Nat), at_ % 256 = 0 →
    ∀ o ∈ (place rows at_).1, o % 256 = 0 := by
  intro rows; induction rows with
  | nil => intro _ _ o ho; simp [place] at ho
  | cons hd tl ih =>
    intro at_ hal o ho; obtain ⟨skip, sz⟩ := hd
    simp only [place] at ho; split at ho
    · exact ih at_ hal o ho
    · simp only [List.mem_cons] at ho
      rcases ho with rfl | hmem
      · exact hal
      · exact ih _ (by have := align256_mod sz; omega) o hmem

end Ref.DenseWeightLoader

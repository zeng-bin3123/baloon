/-!
# MODULE: gguf_reader_geometry
GGUF v3 header reading: magic number, tensor element counts, expected byte computation
from block geometry, and data-section alignment.
-/

namespace Baloon.GgufLayout

def magicWord : Nat := 0x46554747

theorem magicLE :
    magicWord % 256 = 71 ∧ magicWord / 256 % 256 = 71 ∧
    magicWord / 65536 % 256 = 85 ∧ magicWord / 16777216 = 70 := by decide

theorem headerFieldSizes : 4 + 4 + 8 + 8 = 24 ∧ 4 + 8 = 12 := ⟨rfl, rfl⟩

def elemCount : List Nat → Nat
  | [] => 1
  | d :: ds => d * elemCount ds

theorem elemCountConcat (a b : List Nat) : elemCount (a ++ b) = elemCount a * elemCount b := by
  induction a with
  | nil => simp [elemCount]
  | cons d ds ih => simp [elemCount, ih, Nat.mul_assoc]

def byteEstimate (elems blkElems blkBytes : Nat) : Option Nat :=
  if elems % blkElems = 0 then some (elems / blkElems * blkBytes) else none

theorem byteEstimateBlocks (k be bb : Nat) (h : 0 < be) :
    byteEstimate (k * be) be bb = some (k * bb) := by
  unfold byteEstimate; rw [if_pos (Nat.mul_mod_left k be), Nat.mul_div_cancel k h]

theorem byteEstimatePartial (e be bb : Nat) (h : e % be ≠ 0) : byteEstimate e be bb = none := by
  unfold byteEstimate; rw [if_neg h]

theorem q2SmallExpert : byteEstimate 262144 64 18 = some 73728 := by decide

-- alignment: round up to multiple of a
def roundUp (pos a : Nat) : Nat := ((pos + a - 1) / a) * a

theorem roundUpProps (pos a : Nat) (ha : 0 < a) :
    pos ≤ roundUp pos a ∧ roundUp pos a < pos + a ∧ roundUp pos a % a = 0 := by
  unfold roundUp
  have hd : (pos + a - 1) / a * a + (pos + a - 1) % a = pos + a - 1 := by
    have := Nat.div_add_mod (pos + a - 1) a; rw [Nat.mul_comm] at this; exact this
  have hm : (pos + a - 1) % a < a := Nat.mod_lt _ ha
  exact ⟨by omega, by omega, Nat.mul_mod_left _ _⟩

theorem roundUp32Idem (k : Nat) : roundUp (32 * k) 32 = 32 * k := by
  unfold roundUp; omega

-- type table
def typeLabel : Nat → String
  | 0 => "F32" | 1 => "F16" | 2 => "Q4_0" | 8 => "Q8_0" | 30 => "BF16"
  | 31 | 41 => "Q4_0_8_8" | 42 => "Q2_0" | _ => "unknown"

theorem duplicateNameIds : typeLabel 31 = typeLabel 41 ∧ (31 : Nat) ≠ 41 := ⟨rfl, by decide⟩
theorem q2TypeId : typeLabel 42 = "Q2_0" := rfl
theorem idsNoDup : (List.range 43).Nodup := by decide

end Baloon.GgufLayout

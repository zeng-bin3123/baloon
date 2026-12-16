/-!
# MODULE: mtp_pack_quant
MTP draft block GGUF packing: Q2_0/Q4_0/Q8_0 quantization of fused routed-expert tensors.
Scale search grid, code clamping, nibble packing, and expert byte accounting.
-/

namespace Baloon.MtpQuantizer

def scaleFactor (i : Nat) : Nat := 16 + i

theorem scaleRange (i : Nat) (h : i ≤ 16) : 16 ≤ scaleFactor i ∧ scaleFactor i ≤ 32 := by
  unfold scaleFactor; omega

theorem scaleGridSize : (List.range 17).length = 17 := by rfl

def symToCode (s : Int) : Int := s + 1

theorem symCodeValid (s : Int) (h1 : -1 ≤ s) (h2 : s ≤ 2) :
    0 ≤ symToCode s ∧ symToCode s ≤ 3 := by unfold symToCode; omega

-- Q4_0 nibble packing: simple addition (lo < 16, hi < 16 so no overlap)
def packNibbles (lo hi : Nat) : Nat := lo + hi * 16

theorem nibblePackTrip (lo hi : Nat) (hl : lo ≤ 15) (hh : hi ≤ 15) :
    packNibbles lo hi < 256 ∧ packNibbles lo hi % 16 = lo ∧ packNibbles lo hi / 16 = hi := by
  unfold packNibbles; omega

theorem q4CodeClamped (t : Nat) : min 15 t ≤ 15 := Nat.min_le_left 15 t

theorem q8CodeFitsInt8 (r : Int) (h1 : -127 ≤ r) (h2 : r ≤ 127) :
    -128 ≤ r ∧ r ≤ 127 := ⟨by omega, h2⟩

def tensorBytes (elems blk blkBytes : Nat) : Nat := elems / blk * blkBytes

theorem innerDimsDivisible :
    2560 % 64 = 0 ∧ 640 % 64 = 0 ∧ 2560 % 32 = 0 ∧ 640 % 32 = 0 := ⟨rfl, rfl, rfl, rfl⟩

theorem q2ExpertSizes :
    tensorBytes (512 * 1280 * 2560) 64 18 = 471859200 ∧
    tensorBytes (512 * 2560 * 640) 64 18 = 235929600 ∧
    tensorBytes (512 * 1280 * 2560) 64 18 + tensorBytes (512 * 2560 * 640) 64 18 = 707788800 := by decide

theorem q4ExpertTotal :
    tensorBytes (512 * 1280 * 2560) 32 18 + tensorBytes (512 * 2560 * 640) 32 18 = 1415577600 := by decide

theorem q8ExpertTotal :
    tensorBytes (512 * 1280 * 2560) 32 34 + tensorBytes (512 * 2560 * 640) 32 34 = 2673868800 := by decide

theorem q2HalfOfQ4 :
    2 * (tensorBytes (512 * 1280 * 2560) 64 18 + tensorBytes (512 * 2560 * 640) 64 18) =
    tensorBytes (512 * 1280 * 2560) 32 18 + tensorBytes (512 * 2560 * 640) 32 18 := by decide

end Baloon.MtpQuantizer

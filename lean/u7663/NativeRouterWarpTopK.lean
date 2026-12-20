/-! Native warp-based top-k router for 512 experts (router_native.cu). -/
namespace Baloon.NativeRouter
def lane (e : Nat) : Nat := e % 32
def slot (e : Nat) : Nat := e / 32
def fromLaneSlot (l s : Nat) : Nat := l + s * 32
theorem roundtrip (e : Nat) (he : e < 512) :
    fromLaneSlot (lane e) (slot e) = e ∧ lane e < 32 ∧ slot e < 16 := by
  unfold lane slot fromLaneSlot; omega
theorem distinct_experts (l s : Nat) (hl : l < 32) (hs : s < 16) :
    fromLaneSlot l s < 512 := by unfold fromLaneSlot; omega
/-- The argmax combine predicate: higher value wins, ties go to lower id. -/
def argBetter (va vb : Int) (ia ib : Nat) : Prop := va > vb ∨ (va = vb ∧ ia < ib)
instance (va vb : Int) (ia ib : Nat) : Decidable (argBetter va vb ia ib) := by unfold argBetter; infer_instance
theorem argBetter_irrefl (v : Int) (i : Nat) : ¬ argBetter v v i i := by unfold argBetter; omega
theorem argBetter_total {a b : Int} {i j : Nat} (h : i ≠ j) :
    argBetter a b i j ∨ argBetter b a j i := by unfold argBetter; omega
theorem lane_monotone (l i j : Nat) (h : i < j) :
    fromLaneSlot l i < fromLaneSlot l j := by unfold fromLaneSlot; omega
theorem bufferSizes : 512 * 4 = 2048 ∧ 10 * 4 = 40 := by omega
theorem rounds_within : 10 ≤ 512 := by omega
theorem clamp_ensures_positive (s c : Int) (hc : 0 < c) : 0 < max s c := by omega
theorem owner_lane (e : Nat) (h : e < 512) : e &&& 31 = lane e := by
  unfold lane; exact Nat.and_two_pow_sub_one_eq_mod e 5
end Baloon.NativeRouter

/-! Native MoE combine kernel (moe_native.cu). -/
namespace Baloon.MoeCombine
def kIntMax : Nat := 2^31 - 1
def kUptrMax : Nat := 2^64 - 1
def inputsValid (stream : Bool) (width experts : Nat) : Bool :=
  stream && 0 < width && width ≤ kIntMax && 1 ≤ experts && experts ≤ 15
theorem inputsValid_characterization (s : Bool) (w k : Nat) :
    inputsValid s w k = true ↔ s = true ∧ 0 < w ∧ w ≤ kIntMax ∧ 1 ≤ k ∧ k ≤ 15 := by
  simp [inputsValid, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
def ptrOk (addr sz : Nat) : Prop := addr ≠ 0 ∧ addr % 4 = 0 ∧ sz ≤ kUptrMax - addr
/-- Half-open interval overlap: two spans share an address. -/
def ivlOverlap (a an b bn : Nat) : Bool := decide (a < b + bn) && decide (b < a + an)
theorem ivlOverlap_symmetric (a an b bn : Nat) :
    ivlOverlap a an b bn = ivlOverlap b bn a an := by
  simp only [ivlOverlap, Bool.and_comm]
theorem noOverlap_means_separated (a an b bn : Nat) :
    ivlOverlap a an b bn = false ↔ (b + bn ≤ a ∨ a + an ≤ b) := by
  simp [ivlOverlap, Bool.and_eq_false_iff, decide_eq_false_iff_not]; omega
theorem gridCovers (w col : Nat) (h : col < w) :
    col / 256 < (w + 255) / 256 := by omega
theorem partBound (w k : Nat) (hk : k ≤ 15) : w * 4 * k ≤ 15 * (w * 4) := by
  rw [Nat.mul_comm (w * 4) k]; exact Nat.mul_le_mul_right _ hk
end Baloon.MoeCombine

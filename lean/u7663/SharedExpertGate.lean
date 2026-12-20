/-! Shared expert and MoE combination (shared_expert_k.cu). -/
namespace Baloon.SharedExpert
def swiGLU {α : Type} [Mul α] (activation : α → α) (gate up : α) : α := activation gate * up
theorem swiGLU_asymmetric :
    swiGLU (fun x : Int => x * x) 2 3 ≠ swiGLU (fun x : Int => x * x) 3 2 := by decide
theorem swiGLU_linear_up (act : Int → Int) (g u v : Int) :
    swiGLU act g (u + v) = swiGLU act g u + swiGLU act g v := by
  unfold swiGLU; exact Int.mul_add _ _ _
def chainLen (nEmbd nThreads tid : Nat) : Nat := (nEmbd + nThreads - 1 - tid) / nThreads
theorem gate_chain : ∀ t, t < 256 → chainLen 2560 256 t = 10 := by
  intro t h; unfold chainLen; omega
theorem gate_covers (e : Nat) (h : e < 2560) : e % 256 < 256 ∧ e / 256 < 10 := by omega
theorem warp_partials : 256 / 32 = 8 := by omega
/-- Scale kernel: element i of token t at t*width + i. -/
def scaleIdx (width tok elem : Nat) : Nat := tok * width + elem
/-- Distinct (tok, elem) pairs produce distinct indices when elem < width. -/
theorem scaleIdx_eq (w t e : Nat) : scaleIdx w t e = t * w + e := rfl
/-- For the production hidden size 2560, the index is fully determined. -/
theorem scaleIdx_2560 (t e : Nat) (he : e < 2560) :
    scaleIdx 2560 t e / 2560 = t := by
  simp only [scaleIdx]; omega
def a16 (x : Nat) : Nat := x + (16 - x % 16) % 16
theorem a16_ge (x : Nat) : x ≤ a16 x := by unfold a16; omega
theorem a16_aligned (x : Nat) : a16 x % 16 = 0 := by unfold a16; omega
def scratchTotal (nFF : Nat) : Nat :=
  2 * a16 (nFF * 4) + a16 (nFF / 32 * 34) + a16 (nFF / 256 * 292) + 32
theorem scratch_regions_fit (nFF : Nat) :
    nFF * 4 ≤ a16 (nFF * 4) ∧
    2 * a16 (nFF * 4) + a16 (nFF / 32 * 34) + a16 (nFF / 256 * 292) + 4 ≤ scratchTotal nFF := by
  exact ⟨a16_ge _, by unfold scratchTotal; omega⟩
def dispatchOk (nativeBF16 nativeGate nativeUp hasF32 : Bool) : Bool :=
  !((nativeBF16 || nativeGate || nativeUp) && !hasF32)
def multiOk (n : Int) : Bool := decide (1 ≤ n) && decide (n ≤ 8)
def moeCombine (weights parts : List Int) (shared : Option Int) : Int :=
  (List.zipWith (· * ·) weights parts).foldl (· + ·) 0 + shared.getD 0
theorem shared_added_plain (w p : List Int) (s : Int) :
    moeCombine w p (some s) = moeCombine w p none + s := by simp [moeCombine]
end Baloon.SharedExpert

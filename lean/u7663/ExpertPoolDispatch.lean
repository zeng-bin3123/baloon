/-! Expert pool dispatch (expert_source.hpp / expert_source.cpp). -/
namespace Baloon.PoolDispatch
def kHidden : Nat := 2560
def widthAccepted (w : Nat) : Bool := w == kHidden
theorem wrong_width_rejected {w : Nat} (h : w ≠ kHidden) : widthAccepted w = false := by
  simp [widthAccepted, kHidden, Nat.beq_eq] at *; exact h
structure DispatchCtx where
  failed : Bool
  layersDone : Nat
  expertsDone : Nat
def dispatchLayer (ctx : DispatchCtx) (k : Nat) (ok : Bool) : DispatchCtx :=
  if ctx.failed then ctx
  else if ok then { ctx with layersDone := ctx.layersDone + 1, expertsDone := ctx.expertsDone + k }
  else { ctx with failed := true }
theorem latch_permanent (ctx : DispatchCtx) (h : ctx.failed = true) (k : Nat) (ok : Bool) :
    dispatchLayer ctx k ok = ctx := by simp [dispatchLayer, h]
theorem fail_stays (ctx : DispatchCtx) (k : Nat) (ok : Bool) :
    ctx.failed = true → (dispatchLayer ctx k ok).failed = true := by
  intro h; simp [dispatchLayer, h]
theorem healthy_advances (ctx : DispatchCtx) (h : ctx.failed = false) (k : Nat) :
    (dispatchLayer ctx k true).layersDone = ctx.layersDone + 1 ∧
    (dispatchLayer ctx k true).expertsDone = ctx.expertsDone + k := by
  simp [dispatchLayer, h]
/-- PCIe share: integer division by 256 of the scaled miss count. -/
def gpuShare (nmiss pcieNum : Nat) : Nat := nmiss * pcieNum / 256
theorem gpuShare_bounded {nm pn : Nat} (hp : pn ≤ 256) : gpuShare nm pn ≤ nm := by
  simp only [gpuShare]
  have : nm * pn ≤ nm * 256 := Nat.mul_le_mul_left nm hp
  apply Nat.div_le_of_le_mul; omega
theorem cpu_complement {nm pn : Nat} (hp : pn ≤ 256) :
    (nm - gpuShare nm pn) + gpuShare nm pn = nm := by
  have hle := gpuShare_bounded (nm := nm) hp; omega
theorem entry_to_token {i nTok k : Nat} (hk : 0 < k) (hi : i < nTok * k) :
    i / k < nTok := (Nat.div_lt_iff_lt_mul hk).2 hi
end Baloon.PoolDispatch

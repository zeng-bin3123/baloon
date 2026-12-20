/-! Two-phase GPU hit path (expert_source.hpp / expert_source.cpp).
    Models launch/combine protocol ensuring each row is computed exactly once. -/
namespace Baloon.HitPath

/-- Per-session state for the hit/combine protocol. -/
structure SessionState where
  cpuBuf : Nat → Int       -- CPU-computed output buffer
  gpuBuf : Nat → Int       -- GPU-computed hit buffer
  armed : Bool              -- whether a combine is pending
  onTimeCount : Nat
  lateCount : Nat

/-- Launch: zero the GPU buffer, write hits, arm the combine if any hits exist. -/
def doLaunch (st : SessionState) (isHit : Nat → Bool) (gpuVal : Nat → Int) (nHits : Nat) : SessionState :=
  { st with gpuBuf := fun i => if isHit i then gpuVal i else 0
            armed := decide (0 < nHits) }

/-- Combine: add GPU buffer into CPU buffer exactly once, then disarm. -/
def doCombine (st : SessionState) (onTime : Bool) : SessionState :=
  if st.armed then
    { st with cpuBuf := fun i => st.cpuBuf i + st.gpuBuf i
              armed := false
              onTimeCount := if onTime then st.onTimeCount + 1 else st.onTimeCount
              lateCount := if onTime then st.lateCount else st.lateCount + 1 }
  else st

/-- Disarmed combine is a no-op: cannot add the buffer twice. -/
theorem combine_idempotent (st : SessionState) (b1 b2 : Bool) :
    doCombine (doCombine st b1) b2 = doCombine st b1 := by
  unfold doCombine; split
  · rename_i h; simp [doCombine, show (doCombine st b1).armed = false from by simp [doCombine, h]]
  · rename_i h; simp [doCombine, h]

/-- A miss row reads zero from the GPU buffer after any launch. -/
theorem miss_reads_zero (st : SessionState) (isHit : Nat → Bool) (gv : Nat → Int) (n : Nat)
    {i : Nat} (hm : isHit i = false) : (doLaunch st isHit gv n).gpuBuf i = 0 := by
  simp [doLaunch, hm]

/-- After launch+combine, each row is exactly what its engine computed. -/
theorem row_correct (st : SessionState) (isHit : Nat → Bool) (gpuVal cpuVal : Nat → Int)
    {n : Nat} (hn : 0 < n) (b : Bool) (i : Nat) :
    (doCombine (doLaunch { st with cpuBuf := fun j => if isHit j then 0 else cpuVal j }
      isHit gpuVal n) b).cpuBuf i = if isHit i then gpuVal i else cpuVal i := by
  simp [doCombine, doLaunch, hn]; cases isHit i <;> simp

/-- Zero hits means no combine is armed. -/
theorem no_hits_no_combine (st : SessionState) (isHit : Nat → Bool) (gv : Nat → Int) :
    (doLaunch st isHit gv 0).armed = false := by simp [doLaunch]

end Baloon.HitPath

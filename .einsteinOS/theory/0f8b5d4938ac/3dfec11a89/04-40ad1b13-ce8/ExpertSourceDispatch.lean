/-!
# MODULE: expert_source_dispatch
SOURCES: include/strata/core/expert_source.hpp
The expert pool's adapter to the host loop: where a routed expert's bytes come from (`experts.bin` mapped or
loaded into a resident arena), and how one layer's ten routed experts are split between the CPU pool and the
VRAM hits so that both answers land in `parts` at the router's index and the router weight is applied once.

## Source semantics
* `x_f` is one buffer reused by every layer, so the activation is re-quantized every layer; a cache keyed on its
  address would return layer 0's quantization for every later layer.
* The pool does not apply the router weight; `moe_combine` applies `w[i] * parts[i]` once.
* The kernel geometry is fixed (`H = 2560`, `FF = 640`, `BLOB = 1,382,400`); any other geometry is refused.
* `experts.bin` holds exactly `48 × 512` blobs with index `layer * 512 + expert` and no padding; `open` refuses
  a file whose size is not `n_layers * n_expert * BLOB`.
* Hits are computed on the G&PU and misses on the CPU, split by router index: the CPU zeroes hit rows, the G&PU
  writes only hit rows, and their sum is every expert exactly once.
* The hit path is all-or-nothing (`hits_ready`); `Combine` adds the hit buffer only when a `Launch` left
  `hit_pending`; `failed` latches and clearing the message never re-arms the adapter.
* The PCIe share takes `pcie_num / 256` of a layer's distinct misses; `GpuPlanSink::pcie_mode` is 0, 1 or 2.

## Form template identifiers
ExpertSource / FileExpertSource / ArenaExpertSource → blobIndex / openOk, expert_pool_dispatch → freshDispatch,
pointer-keyed cache → ptrCachedDispatch, moe_combine → combine, ExpertDispatch::is_hit → hit,
CPU rows → cpuRow, G&PU rows → gpuRow, hits_ready → hitsReady, failed/fail → FailState,
hit_pending → combineHit, pcie_num → pcieShare, GpuPlanSink::pcie_mode → PcieMode
-/

namespace Strata.ExpertSourceDispatch

-- § the artifact's geometry

/-- The blob is three Q2_0 matrices of `2560 × 640` at 18 bytes per 64 weights: 1,382,400 B. -/
theorem blob_bytes : 3 * (2560 * 640 * 18 / 64) = 1382400 := by decide

/-- `experts.bin` is exactly `48 × 512` blobs: 33,973,862,400 B. -/
theorem experts_bin_size : 48 * 512 * 1382400 = 33973862400 := by decide

/-- The flat blob index: `layer * 512 + expert`, no padding. -/
def blobIndex (l e : Nat) : Nat := l * 512 + e

/-- Every in-range pair indexes one of the 24,576 blobs. -/
theorem blobIndex_lt (l e : Nat) (hl : l < 48) (he : e < 512) : blobIndex l e < 24576 := by
  unfold blobIndex; omega

/-- Distinct pairs index distinct blobs: the mapping is injective. -/
theorem blobIndex_inj (l e l' e' : Nat) (he : e < 512) (he' : e' < 512)
    (h : blobIndex l e = blobIndex l' e') : l = l' ∧ e = e' := by
  unfold blobIndex at h; omega

/-- The blob pointer is base plus a multiply, and it never runs past the end of the file. -/
theorem blob_inside_file (l e : Nat) (hl : l < 48) (he : e < 512) :
    blobIndex l e * 1382400 + 1382400 ≤ 33973862400 := by
  unfold blobIndex; omega

/-- `open`'s size check: exactly `n_layers * n_expert * BLOB`. -/
def openOk (fileSize nL nE : Nat) : Bool := fileSize == nL * nE * 1382400

/-- A short file is refused (it would otherwise fault at the end of a long sequence). -/
theorem open_refuses_short (fileSize nL nE : Nat) (h : fileSize < nL * nE * 1382400) :
    openOk fileSize nL nE = false := by
  simp only [openOk, beq_eq_false_iff_ne]; omega

/-- An over-long file is refused (it is not the pack the geometry came from). -/
theorem open_refuses_long (fileSize nL nE : Nat) (h : nL * nE * 1382400 < fileSize) :
    openOk fileSize nL nE = false := by
  simp only [openOk, beq_eq_false_iff_ne]; omega

/-- The real file passes. -/
theorem open_accepts_pack : openOk 33973862400 48 512 = true := by decide

/-- Contract 3: the kernel accepts only `n_embd = 2560` and expert width 640. -/
def geometryOk (nEmbd ff : Nat) : Bool := nEmbd == 2560 && ff == 640

/-- A different `n_embd` is refused rather than mis-indexed. -/
theorem geometry_refuses_embd (n ff : Nat) (h : n ≠ 2560) : geometryOk n ff = false := by
  simp [geometryOk, h]

/-- A 640-wide expert read as 2560-wide is refused. -/
theorem geometry_refuses_ff (n ff : Nat) (h : ff ≠ 640) : geometryOk n ff = false := by
  simp [geometryOk, h]

/-- One token reads `48 × 10` blobs: 663,552,000 B, the quoted 663.6 MB. -/
theorem token_expert_bytes : 48 * 10 * 1382400 = 663552000 := by decide

/-- With `h = 0` a token touches `48 * k` blobs: 480 for `k = 10`. -/
theorem reads_per_token : 48 * 10 = 480 := by decide

-- § contract 1: no cache keyed on `x_f`'s address

/-- A layer's published activation: the buffer address (always the same) and its contents. -/
structure Published where
  addr : Nat
  x : List Int

/-- The (rejected) design: a quantization cached by pointer. -/
def ptrCachedDispatch (q : List Int → List Int) : Option (Nat × List Int) → Published → List Int
  | some (a, v), p => if a = p.addr then v else q p.x
  | none, p => q p.x

/-- The actual design: quantize the current contents every layer. -/
def freshDispatch (q : List Int → List Int) (p : Published) : List Int := q p.x

/-- The fresh dispatch always uses the layer's own activation. -/
theorem fresh_uses_current (q : List Int → List Int) (p : Published) : freshDispatch q p = q p.x := rfl

/-- Keyed on the reused address, a cache returns layer 0's quantization for layer 1. -/
theorem pointer_cache_is_stale (q : List Int → List Int) (p0 p1 : Published) (h : p0.addr = p1.addr) :
    ptrCachedDispatch q (some (p0.addr, q p0.x)) p1 = q p0.x := by
  simp [ptrCachedDispatch, h]

/-- …which is a wrong answer whenever the two layers' activations quantize differently. -/
theorem pointer_cache_wrong (q : List Int → List Int) (p0 p1 : Published) (h : p0.addr = p1.addr)
    (hd : q p0.x ≠ q p1.x) :
    ptrCachedDispatch q (some (p0.addr, q p0.x)) p1 ≠ freshDispatch q p1 := by
  rw [pointer_cache_is_stale q p0 p1 h]; exact hd

-- § contract 2: the router weight is applied once, by `moe_combine`

/-- `moe_combine`: `Σ w[i] * parts[i]`. -/
def combine : List Int → List Int → Int
  | w :: ws, p :: ps => w * p + combine ws ps
  | _, _ => 0

/-- The weight applied once: the combine of unweighted pool outputs. -/
theorem combine_single (w p : Int) : combine [w] [p] = w * p := by simp [combine]

/-- Setting `ExpertJob::weight` too would apply it twice: `w² p` instead of `w p`, visibly different at w = 2. -/
theorem double_weight_differs : combine [2] [2 * 1] ≠ combine [2] [1] := by decide

/-- The double application compounds: over 48 layers a factor 2 per layer becomes `2^48`. -/
theorem double_weight_compounds : 2 ^ 48 = 281474976710656 := by decide

-- § the split by router index (R4.2c)

/-- The CPU's row `i`: zero for a hit, the expert's output for a miss. -/
def cpuRow (hit : Nat → Bool) (e : Nat → Int) (i : Nat) : Int := if hit i then 0 else e i

/-- The G&PU's row `i`: written only for a hit. -/
def gpuRow (hit : Nat → Bool) (e : Nat → Int) (i : Nat) : Int := if hit i then e i else 0

/-- Both answers land at the router's index: row `i` of the sum is expert `i`'s output. -/
theorem split_sum (hit : Nat → Bool) (e : Nat → Int) (i : Nat) :
    cpuRow hit e i + gpuRow hit e i = e i := by
  unfold cpuRow gpuRow; cases hit i <;> simp

/-- A hit is not computed by the CPU (its row is zeroed). -/
theorem hit_not_on_cpu (hit : Nat → Bool) (e : Nat → Int) (i : Nat) (h : hit i = true) :
    cpuRow hit e i = 0 := by simp [cpuRow, h]

/-- A miss is not computed by the G&PU. -/
theorem miss_not_on_gpu (hit : Nat → Bool) (e : Nat → Int) (i : Nat) (h : hit i = false) :
    gpuRow hit e i = 0 := by simp [gpuRow, h]

/-- So the weighted combine of the summed rows equals the combine of the true expert outputs. -/
theorem combine_after_split (hit : Nat → Bool) (e : Nat → Int) (w : List Int) (idx : List Nat) :
    combine w (idx.map (fun i => cpuRow hit e i + gpuRow hit e i)) = combine w (idx.map e) := by
  congr 1
  apply List.map_congr_left
  intro i _
  exact split_sum hit e i

/-- Phase 2 (`h = 0`): no expert is a hit, so the G&PU contributes nothing. -/
theorem phase2_all_cpu (e : Nat → Int) (i : Nat) : gpuRow (fun _ => false) e i = 0 := rfl

-- § the hit path is all or nothing

/-- The ten handles `hits_ready` requires. -/
structure HitWiring where
  cache : Bool
  cacheBase : Bool
  partsOut : Bool
  hitOut : Bool
  mixed : Bool
  scratch : Bool
  xq8 : Bool
  xq8Scale : Bool
  dSlot : Bool
  dDst : Bool

/-- `hits_ready`: every handle present. -/
def hitsReady (w : HitWiring) : Bool :=
  w.cache && w.cacheBase && w.partsOut && w.hitOut && w.mixed && w.scratch && w.xq8 && w.xq8Scale &&
    w.dSlot && w.dDst

/-- Without the fp32 activation scales (R4.2h) the hit path does not run. -/
theorem no_scales_not_ready (w : HitWiring) (h : w.xq8Scale = false) : hitsReady w = false := by
  simp [hitsReady, h]

/-- Without the hit output buffer the hit path does not run. -/
theorem no_hit_out_not_ready (w : HitWiring) (h : w.hitOut = false) : hitsReady w = false := by
  simp [hitsReady, h]

/-- Fully wired, it runs. -/
theorem all_wired_ready : hitsReady ⟨true, true, true, true, true, true, true, true, true, true⟩ = true := rfl

/-- The fp16-`d` versus fp32-scale disagreement was 4.761e-04 relative on all 80 chunks. -/
theorem scale_mismatch_chunks : 2560 / 32 = 80 := by decide

-- § Launch / Combine pairing

/-- `Combine` adds the hit buffer only if a `Launch` set `hit_pending`. -/
def combineHit (pending : Bool) (parts hit : Int) : Int := if pending then parts + hit else parts

/-- A `Combine` without a `Launch` in front of it cannot add a stale buffer. -/
theorem combine_without_launch (parts hit : Int) : combineHit false parts hit = parts := rfl

/-- After a `Launch`, the hit rows are added. -/
theorem combine_after_launch (parts hit : Int) : combineHit true parts hit = parts + hit := rfl

-- § failure latches

/-- The adapter's failure state: the latch and the message. -/
structure FailState where
  failed : Bool
  msg : Option String

/-- One layer of dispatch: once failed, it short-circuits; a new failure sets both. -/
def step (s : FailState) (ok : Bool) : FailState :=
  if s.failed then s else if ok then s else ⟨true, some "dispatch failed"⟩

/-- Clearing the message. -/
def clearMsg (s : FailState) : FailState := { s with msg := none }

/-- Clearing the message does not re-arm the adapter. -/
theorem clear_keeps_latch (s : FailState) : (clearMsg s).failed = s.failed := rfl

/-- A failed adapter stays failed after any later layer. -/
theorem step_latches (s : FailState) (ok : Bool) (h : s.failed = true) : (step s ok).failed = true := by
  simp [step, h]

/-- …and after any sequence of later layers and message clears. -/
theorem steps_latch (oks : List Bool) (s : FailState) (h : s.failed = true) :
    (oks.foldl (fun t ok => clearMsg (step t ok)) s).failed = true := by
  induction oks generalizing s with
  | nil => exact h
  | cons ok oks ih =>
    apply ih
    rw [clear_keeps_latch]; exact step_latches s ok h

/-- A failing layer sets the latch. -/
theorem step_fail_sets (s : FailState) : (step s false).failed = true := by
  unfold step; split <;> simp_all

-- § the PCIe share and the plan sink

/-- `pcie_num / 256` of the layer's distinct misses go over PCIe. -/
def pcieShare (misses pcieNum : Nat) : Nat := misses * pcieNum / 256

/-- The PCIe share never exceeds the misses. -/
theorem pcieShare_le (misses pcieNum : Nat) (h : pcieNum ≤ 256) : pcieShare misses pcieNum ≤ misses := by
  unfold pcieShare
  apply Nat.div_le_of_le_mul
  rw [Nat.mul_comm 256]
  exact Nat.mul_le_mul_left misses h

/-- `pcie_num = 0` sends nothing over PCIe. -/
theorem pcieShare_zero (misses : Nat) : pcieShare misses 0 = 0 := by simp [pcieShare]

/-- The three ways a PCIe group reaches the G&PU. -/
inductive PcieMode
  | dma
  | mappedRead
  | copyKernel
  deriving DecidableEq

/-- The mode numbers of `GpuPlanSink::pcie_mode`. -/
def PcieMode.code : PcieMode → Nat
  | .dma => 0
  | .mappedRead => 1
  | .copyKernel => 2

/-- The three modes have distinct codes 0, 1, 2. -/
theorem pcie_codes : PcieMode.dma.code = 0 ∧ PcieMode.mappedRead.code = 1 ∧ PcieMode.copyKernel.code = 2 :=
  ⟨rfl, rfl, rfl⟩

-- § the resident arena (R2.1)

/-- 34 GB of experts plus the 26.8 GB n-gram shard is 60.8 GB of mapped pages on a 63 GB machine. -/
theorem mapped_pressure : 340 + 268 = 608 ∧ 608 < 630 := by decide

/-- 42.8 GB/s in the micro against ~19 GB/s in the engine is the quoted 2.2× (between 2.2 and 2.3). -/
theorem arena_speedup : 22 * 19 ≤ 428 ∧ 428 < 23 * 19 := by decide

/-- 64 GB of DDR5 holds the 34 GB expert file in the page cache. -/
theorem page_cache_fits : 33973862400 < 64000000000 := by decide

end Strata.ExpertSourceDispatch

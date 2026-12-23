/-!
# MODULE: cpu_expert_pool
SOURCES: include/strata/kernels/cpu/pool.hpp
The CPU expert pool: a flat batch drained by lock-free `fetch_add` claims, a completion protocol that waits for
both `done == n` and every worker parked before the next batch, workers pinned one per physical core, the host
thread optionally draining too, cache-line-isolated atomics, and row-split modes for fewer experts than threads.

## Source semantics
* A layer is a barrier: all ten outputs are summed before the next layer, so the queue holds one batch.
* `head` is a single `fetch_add` counter: successive claims are 0, 1, 2, …, so every job is claimed exactly
  once and claims past `n` do nothing.
* `run()` returns only when `done == n` AND every worker has parked; `done == n` alone would let a still-draining
  worker claim from the next batch after `head` is reset.
* Workers sit on one logical processor per physical core (never SMT siblings); `skip_first` leaves core 0 for
  the host loop; `host_works` puts the host into the drain, making six threads on six cores.
* The router weight is applied by the host, not by a job.
* Each hot atomic is `alignas(64)`, so no two share a cache line; the old adjacent layout put four on one line.
* `run_split` takes at most 16 experts and `run_split_multi` at most 96; split row ranges cover every row once.
* Measured: 5 workers at 36.32 GB/s ≈ 5/6 of 44.14; 26.9 GB/s unpinned inside the host loop (≈1.35× slower).

## Form template identifiers
ExpertPool::run → claims / drainBatch, head_/done_/parked_ → claimSeq / handoverOk, physical_cores → physicalCores,
pin_current_thread → pinned worker sets, host_works → threads, ExpertJob::weight → hostApplies,
alignas(64) atomics → cacheLine, kMaxSplit / kMaxSplitMulti → splitOk, run_split row parts → partRange
-/

namespace Strata.CpuExpertPool

-- § claims

/-- The first `m` claims of one `fetch_add` counter starting at 0. -/
def claimSeq (m : Nat) : List Nat := List.range m

/-- No job index is claimed twice. -/
theorem claims_distinct (m : Nat) : (claimSeq m).Nodup := List.nodup_range m

/-- Once the counter passes `n`, every job `j < n` has been claimed. -/
theorem every_job_claimed (m n j : Nat) (hm : n ≤ m) (hj : j < n) : j ∈ claimSeq m := by
  simp [claimSeq]; omega

/-- Claims at or past `n` name no job: the worker stops draining. -/
def drainBatch (n : Nat) (claims : List Nat) : List Nat := claims.filter (· < n)

/-- Draining with `m ≥ n` claims runs exactly the jobs `0..n-1`. -/
theorem drain_exact (n k : Nat) : drainBatch n (claimSeq (n + k)) = List.range n := by
  unfold drainBatch claimSeq
  induction k with
  | zero =>
    simp only [Nat.add_zero]
    apply List.filter_eq_self.mpr
    intro a ha; simp at ha; simp [ha]
  | succ k ih =>
    rw [show n + (k + 1) = (n + k) + 1 by omega, List.range_succ, List.filter_append, ih]
    simp

-- § completion and handover

/-- The host may reset `head` for the next batch only when all jobs are done and every worker is parked. -/
def handoverOk (done n parked workers : Nat) : Bool := done == n && parked == workers

/-- `done == n` with a worker still in the drain loop is not enough. -/
theorem done_alone_insufficient (n workers parked : Nat) (h : parked < workers) :
    handoverOk n n parked workers = false := by
  simp [handoverOk]; omega

/-- When the handover is allowed, no worker is still draining. -/
theorem handover_all_parked (done n parked workers : Nat) (h : handoverOk done n parked workers = true) :
    parked = workers ∧ done = n := by
  simp [handoverOk] at h; exact ⟨h.2, h.1⟩

/-- The normal end of a batch is accepted. -/
theorem handover_normal (n w : Nat) : handoverOk n n w w = true := by simp [handoverOk]

-- § cores

/-- Physical core `i`'s first logical processor, with SMT siblings `2i` and `2i+1`. -/
def logicalOf (i : Nat) : Nat := 2 * i

/-- One logical processor per physical core, optionally skipping core 0 for the host. -/
def physicalCores (nPhys : Nat) (skipFirst : Bool) : List Nat :=
  ((List.range nPhys).map logicalOf).drop (if skipFirst then 1 else 0)

/-- On the 6-core machine with `skip_first`, the workers are logical 2, 4, 6, 8, 10: five workers. -/
theorem six_core_workers : physicalCores 6 true = [2, 4, 6, 8, 10] := rfl

/-- No two workers are SMT siblings (their physical cores are distinct). -/
theorem no_siblings : ((physicalCores 6 true).map (· / 2)).Nodup := by decide

/-- Core 0 is left for the host. -/
theorem host_core_free : 0 ∉ physicalCores 6 true ∧ 1 ∉ physicalCores 6 true := by decide

/-- The naive choice, `hardware_concurrency()/2` workers on logical 0..5, uses only 3 physical cores. -/
theorem naive_uses_three_cores : ((List.range 6).map (· / 2)).eraseDups.length = 3 := by decide

/-- Threads draining: the workers, plus the host when `host_works`. -/
def threads (workers : Nat) (hostWorks : Bool) : Nat := if hostWorks then workers + 1 else workers

/-- With `host_works` the pool is six threads on the six-core machine. -/
theorem host_works_six : threads (physicalCores 6 true).length true = 6 := rfl

-- § the router weight is the host's

/-- A job's output: the expert's raw output; the weight is never applied here. -/
def jobOut (expertOut : Int) (_weight : Int) : Int := expertOut

/-- The host applies the weight once. -/
def hostApplies (w : Int) (out : Int) : Int := w * out

/-- The weighted result is `w · expert`, applied exactly once. -/
theorem weight_once (w e : Int) : hostApplies w (jobOut e w) = w * e := rfl

-- § cache lines

/-- The cache line of a byte offset. -/
def cacheLine (off : Nat) : Nat := off / 64

/-- With `alignas(64)`, `head_`, `done_`, `parked_`, `epoch_`, `stop_` sit on five different lines. -/
theorem aligned_atomics_separate : ([0, 64, 128, 192, 256].map cacheLine).Nodup := by decide

/-- The old adjacent 4-byte atomics put the four contended ones on one line. -/
theorem adjacent_atomics_share : [0, 4, 8, 12].map cacheLine = [0, 0, 0, 0] := rfl

-- § split modes

/-- `run_split`'s and `run_split_multi`'s limits. -/
def splitOk (multi : Bool) (n : Nat) : Bool := if multi then n ≤ 96 else n ≤ 16

/-- A layer's ten experts fit `run_split`. -/
theorem ten_experts_split : splitOk false 10 = true := rfl

/-- A full 8-token verify window's distinct misses (at most 80) fit `run_split_multi`. -/
theorem window_fits_multi : splitOk true (8 * 10) = true := rfl

/-- `run_split` refuses more than 16 experts. -/
theorem split_refuses_17 : splitOk false 17 = false := rfl

/-- Part `t` of `p` equal row ranges over `R` rows: `[t*R/p, (t+1)*R/p)`. -/
def partRange (R p t : Nat) : Nat × Nat := (t * R / p, (t + 1) * R / p)

/-- Consecutive parts meet exactly: part `t` ends where part `t+1` starts. -/
theorem parts_adjacent (R p t : Nat) : (partRange R p t).2 = (partRange R p (t + 1)).1 := rfl

/-- The first part starts at row 0 and the last ends at row `R`: together they cover every row. -/
theorem parts_cover (R p : Nat) (hp : 0 < p) : (partRange R p 0).1 = 0 ∧ (partRange R p (p - 1)).2 = R := by
  unfold partRange
  refine ⟨by simp, ?_⟩
  show (p - 1 + 1) * R / p = R
  rw [show p - 1 + 1 = p by omega, Nat.mul_comm]
  exact Nat.mul_div_cancel R hp

-- § measurements

/-- 5/6 of 44.14 GB/s is 36.78; the measured 36.32 is within 1.3% of it. -/
theorem five_workers_bandwidth : 5 * 4414 / 6 = 3678 ∧ 3632 * 100 ≥ 3678 * 98 := by decide

/-- 36.32 against 26.9 GB/s unpinned is the quoted 1.35×. -/
theorem unpinned_penalty : 135 * 269 ≤ 3632 * 10 ∧ 3632 * 10 < 136 * 269 := by decide

/-- 663.6 MB in 19.71 ms is the quoted 33.7 GB/s. -/
theorem engine_drain : 336 * 1971 ≤ 663600 ∧ 663600 < 337 * 1971 := by decide

end Strata.CpuExpertPool

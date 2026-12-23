/-!
# MODULE: cpu_expert_pool
SOURCES: src/kernels/cpu/pool.cpp
The CPU expert pool: pinned workers on physical cores (the first left to the host) park on an epoch counter,
claim tasks one at a time through a single `head.fetch_add`, and count completions in `done`; the host claims
through the same counter. Batches run whole (one expert per task), split into gate/up and down phases with
row-range tasks, multi-token over equal row ranges spanning experts, or native GGUF layers in batches.

## Source semantics
- `physical_cores(true)` drops the first core; the pool has that many workers by default, at least one; a single
  worker runs the batch inline.
- Claiming is `i = head++`, a job runs iff i < njobs, and each claimer stops at its first i ≥ njobs: every job
  runs exactly once, whoever (worker or host) claims it.
- `run` waits for every worker to be parked before publishing and again after `done == n`; workers arrive at
  the park before their first wait, so the first run cannot deadlock.
- Split phases: part p of an expert covers rows [FF·p/P, FF·(p+1)/P); task i is expert i/P, part i%P; about three
  tasks per thread: P = max(1, ⌈3·threads/n⌉).
- Multi phases: task i covers global rows [rows·i/T, rows·(i+1)/T) with T = 3·threads; a range may span two
  experts and is cut at expert boundaries (e = r / per, r0 = r % per).
- Fallbacks: too many experts, one worker or the oracle → whole-expert `run`; the multi path flattens to single
  tokens in batches of kMaxSplit; native layers run in batches of kMaxSplitMulti.
- Native phase 5 uses the Q2_0 kernels for a Q2_0 gate/up (type 42) else ggml/AVX-512 rows; phase 6 uses the
  Q2_0 kernel for a Q2_0 down, else ggml rows on the quantized hidden.
- `pin_current_thread` returns the previous mask or −1; restoring ignores a non-positive value.

## Form template identifiers
head_.fetch_add → `claimed`; split row cut → `cut`; task decode → `taskExpert`/`taskPart`; parts_a_ →
`partsFor`; mode 3–6 piece → `piece`; batches → `batches`; physical_cores → `skipFirst`.
-/
set_option linter.unusedVariables false

namespace CpuExpertPool

-- § workers

/-- `physical_cores(skip_first)`: the host keeps the first core. -/
def skipFirst (cores : List Nat) : List Nat := cores.drop 1
/-- The pool gets one core fewer than the machine reports, never the host's. -/
theorem skipFirst_length (cores : List Nat) : (skipFirst cores).length = cores.length - 1 := by simp [skipFirst]
/-- The host's core (the first) is not among the workers' cores when cores are distinct. -/
theorem host_core_free (c : Nat) (cs : List Nat) (h : c ∉ cs) : c ∉ skipFirst (c :: cs) := by simpa [skipFirst]
/-- Worker count: the request if positive, else the cores, and at least one. -/
def workers (req ncores : Nat) : Nat := max 1 (if req > 0 then req else ncores)
/-- The pool always has a worker, so a single-core machine still produces a token. -/
theorem workers_pos (r c : Nat) : 1 ≤ workers r c := Nat.le_max_left _ _

-- § claiming

/-- The jobs executed out of `c` claims of a counter starting at 0: those whose index is below njobs. -/
def claimed (c n : Nat) : List Nat := (List.range c).filter (· < n)
/-- EVERY JOB RUNS EXACTLY ONCE: once at least njobs claims were made (each claimer overshoots once), the jobs
run are exactly 0..njobs−1, in claim order, none dropped and none twice. -/
theorem claimed_exact (c n : Nat) (h : n ≤ c) : claimed c n = List.range n := by
  unfold claimed
  induction c with
  | zero => simp at h; subst h; rfl
  | succ c ih =>
    rw [List.range_succ, List.filter_append]
    by_cases hn : n ≤ c
    · rw [ih hn]; simp; omega
    · have : n = c + 1 := by omega
      subst this
      have : (List.range c).filter (· < c + 1) = List.range c := by
        rw [List.filter_eq_self]; intro a ha; simp at ha; simp; omega
      simp [this, List.range_succ]
/-- No job index is executed twice. -/
theorem claimed_nodup (c n : Nat) : (claimed c n).Nodup := (List.nodup_range).filter _
/-- Total claims in a batch: each of the `k` claimers (workers and host) stops after its first failed claim. -/
theorem claims_suffice (n k : Nat) : n ≤ n + k := by omega
/-- `done` reaches njobs exactly when every job has finished (one release-increment per job). -/
theorem done_count (n : Nat) : (claimed (n + 1) n).length = n := by rw [claimed_exact _ _ (by omega)]; simp

-- § park protocol

/-- The run publishes only when all workers are parked; workers arrive before their first wait. -/
def canPublish (parked n : Nat) : Bool := parked == n
/-- At construction every worker has arrived, so the very first run can publish (no first-call deadlock). -/
theorem first_run_publishes (n : Nat) : canPublish n n = true := by simp [canPublish]
/-- Counting arrivals only after a drain would leave parked = 0 and block the first run. -/
theorem late_count_deadlocks (n : Nat) (h : 0 < n) : canPublish 0 n = false := by simp [canPublish]; omega

-- § row cuts

/-- The start row of part k of P over F rows: F·k / P. -/
def cut (F P k : Nat) : Nat := F * k / P
/-- Part 0 starts at row 0. -/
theorem cut_zero (F P : Nat) : cut F P 0 = 0 := by simp [cut]
/-- The last part ends at row F. -/
theorem cut_last (F P : Nat) (hP : 0 < P) : cut F P P = F := by unfold cut; exact Nat.mul_div_cancel _ hP
/-- Cuts are monotone: no part has negative length. -/
theorem cut_mono (F P k : Nat) : cut F P k ≤ cut F P (k + 1) := by
  unfold cut; exact Nat.div_le_div_right (Nat.mul_le_mul_left _ (by omega))
/-- THE PARTS PARTITION THE ROWS: the part lengths add up to the rows from part 0 to part m (telescoping), so
over all P parts every row is computed exactly once. -/
theorem cut_telescope (F P m : Nat) :
    ((List.range m).map (fun k => cut F P (k + 1) - cut F P k)).sum = cut F P m - cut F P 0 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    have h1 := cut_mono F P m
    have h2 : cut F P 0 ≤ cut F P m := by
      unfold cut; exact Nat.div_le_div_right (Nat.mul_le_mul_left _ (by omega))
    simp; omega
/-- All P parts together cover exactly F rows. -/
theorem parts_cover (F P : Nat) (hP : 0 < P) :
    ((List.range P).map (fun k => cut F P (k + 1) - cut F P k)).sum = F := by
  rw [cut_telescope, cut_last F P hP, cut_zero]; omega

/-- Task i's expert in a split phase. -/
def taskExpert (P i : Nat) : Nat := i / P
/-- Task i's part. -/
def taskPart (P i : Nat) : Nat := i % P
/-- n·P tasks address every (expert, part) once: decoding recovers the task index. -/
theorem task_decode (P i : Nat) (hP : 0 < P) : taskExpert P i * P + taskPart P i = i := by
  unfold taskExpert taskPart; have := Nat.div_add_mod i P; rw [Nat.mul_comm]; omega
/-- Every task of a phase (i < n·P) names a real expert. -/
theorem task_expert_lt (n P i : Nat) (hP : 0 < P) (hi : i < n * P) : taskExpert P i < n := by
  unfold taskExpert; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)

/-- Parts per expert: about three tasks per thread, at least one. -/
def partsFor (threads n : Nat) : Nat := max 1 ((3 * threads + n - 1) / n)
/-- There are at least three tasks per thread, so the tail of the phase is short. -/
theorem three_tasks_per_thread (threads n : Nat) (hn : 0 < n) : 3 * threads ≤ n * partsFor threads n := by
  unfold partsFor
  have h1 := Nat.div_add_mod (3 * threads + n - 1) n
  have h2 := Nat.mod_lt (3 * threads + n - 1) hn
  have : n * ((3 * threads + n - 1) / n) ≤ n * max 1 ((3 * threads + n - 1) / n) :=
    Nat.mul_le_mul_left _ (Nat.le_max_right _ _)
  omega

-- § multi-phase pieces

/-- One piece of a global row range: from row r (expert r/per, local row r%per) to the end of the range or the
end of the expert, whichever comes first. -/
def piece (per r g1 : Nat) : Nat × Nat × Nat := (r / per, r % per, min per (r % per + (g1 - r)))
/-- A piece makes progress: while r < g1 it covers at least one row. -/
theorem piece_progress (per r g1 : Nat) (hp : 0 < per) (hr : r < g1) :
    (piece per r g1).2.1 < (piece per r g1).2.2 := by
  simp only [piece]; have := Nat.mod_lt r hp; omega
/-- A piece never runs past the range's end. -/
theorem piece_within_range (per r g1 : Nat) (hp : 0 < per) (hr : r < g1) :
    r + ((piece per r g1).2.2 - (piece per r g1).2.1) ≤ g1 := by
  simp only [piece]; have := Nat.mod_lt r hp; omega
/-- A piece stays inside one expert: its local rows end at most at `per` (FF or H). -/
theorem piece_one_expert (per r g1 : Nat) : (piece per r g1).2.2 ≤ per := by simp only [piece]; omega
/-- The piece's expert and local row reconstruct the global row. -/
theorem piece_addr (per r g1 : Nat) : (piece per r g1).1 * per + (piece per r g1).2.1 = r := by
  simp only [piece]; have := Nat.div_add_mod r per; rw [Nat.mul_comm]; omega
/-- The multi phase's rows per expert: FF for gate/up (modes 3, 5), H for down (4, 6). -/
def perOf (mode FF H : Nat) : Nat := if mode = 3 ∨ mode = 5 then FF else H
/-- Down phases cut at H-row expert boundaries. -/
theorem per_down (FF H : Nat) : perOf 4 FF H = H ∧ perOf 6 FF H = H := by simp [perOf]

-- § fallbacks and batches

/-- run_split falls back to whole-expert jobs with too many experts, one worker, or the oracle. -/
def splitFallback (n maxSplit nWorkers : Nat) (oracle : Bool) : Bool := decide (maxSplit < n) || nWorkers == 1 || oracle
/-- The oracle contract has no split kernel: it always takes whole experts. -/
theorem oracle_whole (n m w : Nat) : splitFallback n m w true = true := by simp [splitFallback]

/-- Batch sizes for n items in batches of b. -/
def batches (b : Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => if n + 1 ≤ b then [n + 1] else max b 1 :: batches b (n + 1 - max b 1)
termination_by n => n
decreasing_by omega
/-- Batches cover every expert (or flattened token job) exactly once. -/
theorem batches_sum (b n : Nat) (hb : 0 < b) : (batches b n).sum = n := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [batches]
    | succ m =>
      unfold batches; split
      · simp
      · simp only [List.sum_cons]; rw [ih (m + 1 - max b 1) (by omega)]; omega
/-- No batch exceeds the buffers it is sized for. -/
theorem batches_le (b n : Nat) (hb : 0 < b) : ∀ k ∈ batches b n, k ≤ b := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [batches]
    | succ m =>
      unfold batches; split
      · intro k hk; simp at hk; omega
      · intro k hk; simp only [List.mem_cons] at hk; rcases hk with rfl | hk
        · omega
        · exact ih _ (by omega) k hk
/-- Flattening a multi batch to single-token jobs makes one job per (expert, token). -/
theorem flatten_count (nts : List Nat) : (nts.map (fun nt => (List.range nt).length)).sum = nts.sum := by simp

/-- Native phase kernels: 0 = Q2_0 rows, 1 = ggml/AVX-512 rows on the native activation. -/
def nativeKernel (mode guType dType : Nat) : Nat :=
  if mode = 5 then (if guType = 42 then 0 else 1) else (if dType = 42 then 0 else 1)
/-- A Q2_0 down (most IQ layers) uses the AVX-512/AVX2 Q2_0 kernel; ggml-cpu has only a scalar one on x86. -/
theorem q2_down_kernel (g : Nat) : nativeKernel 6 g 42 = 0 := rfl
/-- An i-quant gate/up uses the ggml/AVX-512 rows. -/
theorem iq_gu_kernel (d : Nat) : nativeKernel 5 16 d = 1 := rfl

-- § thread affinity

/-- Restoring an affinity: a non-positive "previous" (the −1 error) is ignored. -/
def restores (prev : Int) : Bool := decide (0 < prev)
/-- A failed pin (−1) is never "restored" into a bogus mask. -/
theorem failed_pin_not_restored : restores (-1) = false := rfl
/-- The Windows 0 return (failure) is not restorable either. -/
theorem zero_not_restored : restores 0 = false := rfl

end CpuExpertPool

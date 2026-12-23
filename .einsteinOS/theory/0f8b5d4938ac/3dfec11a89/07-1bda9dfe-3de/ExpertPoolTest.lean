/-!
# MODULE: expert_pool_test
SOURCES: src/kernels/cpu/pool_test.cpp
P2.S3's test of the expert pool on ten real experts of one layer: the pool's output must be bit-identical to a
serial run, every job must run exactly once (checked with a sentinel-filled output), 200 consecutive batches
must stay correct, batch sizes around the worker count must work, and the per-layer time is reported as the
best of 20 with the spread that exposes a contended machine.

## Source semantics
- Experts e = 0..9 of the layer are blobs layer·512 + e; all jobs share one read-only quantized activation.
- Outputs start at a sentinel no real result equals; an untouched slot is a dropped job.
- Bit-identical, not close: each worker has a private scratch, so any difference is a race.
- Batch sizes tried: 1, 2, w−1 (at least 1), w, w+1, 10 — those within 1..10.
- Timing: sort the 20 runs; best ≤ median ≤ worst; GB/s = 10·BLOB / best; 48 layers take 48·best; a spread
  median/best over 1.5 marks the machine contended; per-core comparison scales by 6/workers.
- A CPU without the features is SKIPPED, not passed; failures make the exit code 1.

## Form template identifiers
blob index → `expertIndex`; sentinel check → `untouched`; batch sizes → `batchSizes`; timing → `sortedStats`,
`contended`, `layers48`.
-/
set_option linter.unusedVariables false

namespace ExpertPoolTest

-- § the experts

/-- Expert e of the layer is blob layer·512 + e. -/
def expertIndex (layer e : Nat) : Nat := layer * 512 + e
/-- The ten experts of one token are ten distinct blobs of the same layer. -/
theorem ten_distinct (layer : Nat) : ((List.range 10).map (expertIndex layer)).Nodup := by
  apply List.Pairwise.map _ _ List.nodup_range
  intro a b hab h; unfold expertIndex at h; omega
/-- The job weights 0.1·(e+1), on a tenths grid: 1..10. -/
theorem weights_grid : (List.range 10).map (· + 1) = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] := rfl

-- § sentinel and identity

/-- Number of output slots still holding the sentinel. -/
def untouched (sentinel : Int) (out : List Int) : Nat := (out.filter (· == sentinel)).length
/-- A job that never ran leaves its whole output at the sentinel, which the count sees. -/
theorem dropped_job_visible (s : Int) (n : Nat) : untouched s (List.replicate n s) = n := by
  simp [untouched]
/-- Outputs that never equal the sentinel count zero untouched slots. -/
theorem all_ran (s : Int) (out : List Int) (h : ∀ x ∈ out, x ≠ s) : untouched s out = 0 := by
  unfold untouched
  rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]; intro a ha; simpa using h a ha
/-- Bit-identity: no tolerance — the count of differing slots must be zero. -/
def diffs (a b : List Int) : Nat := ((a.zip b).filter (fun p => p.1 != p.2)).length
/-- The serial run compared with itself has no differing slot. -/
theorem self_identical (a : List Int) : diffs a a = 0 := by
  unfold diffs; induction a with
  | nil => rfl
  | cons x xs ih => simpa [List.zip_cons_cons, List.filter_cons] using ih

-- § batch sizes

/-- The batch sizes tried around the worker count w, kept within 1..10. -/
def batchSizes (w : Nat) : List Nat :=
  [1, 2, if w - 1 > 0 then w - 1 else 1, w, w + 1, 10].filter (fun n => 1 ≤ n && n ≤ 10)
/-- Every size tried is a real batch of 1..10 experts. -/
theorem batchSizes_range (w : Nat) : ∀ n ∈ batchSizes w, 1 ≤ n ∧ n ≤ 10 := by
  intro n hn; simp [batchSizes] at hn; omega
/-- With five workers (the 6-core machine) the sizes 1, 2, 4, 5, 6, 10 cover both n < w and n > w. -/
theorem five_workers : batchSizes 5 = [1, 2, 4, 5, 6, 10] := by decide
/-- 200 consecutive batches are run, more than any warm-up effect. -/
theorem repeats : 200 > 1 := by decide

-- § timing statistics

/-- In a sorted list the first (best) entry is at most any entry. -/
theorem sorted_head_le (l : List Nat) (h : l.Pairwise (· ≤ ·)) (i : Nat) (hi : i < l.length) (h0 : 0 < l.length) :
    l[0] ≤ l[i] := by
  rcases Nat.eq_zero_or_pos i with rfl | hpos
  · exact Nat.le_refl _
  · exact List.pairwise_iff_getElem.mp h 0 i h0 hi hpos
/-- In a sorted list every entry is at most the last (worst): best ≤ median ≤ worst. -/
theorem sorted_le_last (l : List Nat) (h : l.Pairwise (· ≤ ·)) (i : Nat) (hi : i < l.length) :
    l[i] ≤ l[l.length - 1]'(by omega) := by
  by_cases he : i = l.length - 1
  · simp [he]
  · exact List.pairwise_iff_getElem.mp h i (l.length - 1) hi (by omega) (by omega)
/-- The median index of 20 runs is 10, strictly inside the list. -/
theorem median_index : 20 / 2 = 10 ∧ 10 < 20 := by decide

/-- The run is contended when the spread median/best exceeds 1.5. -/
def contended (median best : Nat) : Bool := decide (3 * best < 2 * median)
/-- A quiet machine (median = best) is not flagged. -/
theorem quiet (b : Nat) : contended b b = false := by simp [contended]; omega
/-- A median twice the best is flagged: the median is not a property of the pool. -/
theorem doubled_flagged (b : Nat) (h : 0 < b) : contended (2 * b) b = true := by simp [contended]; omega

/-- The 48-layer extrapolation: one layer's best time, 48 times. -/
def layers48 (best : Nat) : Nat := best * 48
/-- tok/s = 1000 / (48·best ms): halving the per-layer time doubles the projected rate (here as times). -/
theorem layers48_scale (b : Nat) : layers48 (2 * b) = 2 * layers48 b := by unfold layers48; omega
/-- The per-core comparison with L9's 6-core number scales bandwidth by 6/workers. -/
def perCore (gbs workers : Nat) : Nat := gbs * 6 / workers
/-- With all six cores working the comparison is the raw number. -/
theorem six_workers (g : Nat) : perCore g 6 = g := by unfold perCore; omega

-- § verdict

/-- Exit code: 0 when no check failed (or the CPU skipped the test), 1 otherwise. -/
def exitCode (usable : Bool) (bad : Nat) : Nat := if !usable then 0 else if bad = 0 then 0 else 1
/-- A skipped run exits 0 but is reported SKIPPED, not passed. -/
theorem skipped_exit (b : Nat) : exitCode false b = 0 := rfl
/-- Any failing check exits 1. -/
theorem failing_exit (b : Nat) (h : 0 < b) : exitCode true b = 1 := by simp [exitCode]; omega

end ExpertPoolTest

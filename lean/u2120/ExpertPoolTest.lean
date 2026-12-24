/-!
# ExpertPoolTest — tests/u2120530232/pool_test.cpp
The test reads experts 0..9 of the layer from `(layer·512 + e)·BLOB`, fills outputs with the NaN payload 0x7FC0DEAD
(a slot still holding it is a dropped job), compares the pool with the serial run bit for bit, tries the batch sizes
{1, 2, w>1 ? w−1 : 1, w, w+1, 10} ∩ [1, 10], sorts 20 timings and flags `3·best < 2·median`; it returns 0 after
printing SKIPPED on a CPU without the features, else `bad ? 1 : 0`.
-/
namespace U2120.ExpertPoolTest

/-- The ten seek positions of one layer. -/
def readOffsets (layer : Nat) : List Nat := (List.range 10).map (fun e => (layer * 512 + e) * 1382400)
/-- They are BLOB apart: the ten experts are ten consecutive, distinct blobs. -/
theorem offsets_step (layer i : Nat) (h : i + 1 < 10) :
    (readOffsets layer)[i + 1]'(by simp [readOffsets] <;> omega) = (readOffsets layer)[i]'(by simp [readOffsets] <;> omega) + 1382400 := by
  simp [readOffsets, Nat.add_mul] <;> omega

def sentinelBits : Nat := 0x7FC0DEAD
theorem sentinel_is_nan : (sentinelBits >>> 23) % 256 = 255 ∧ sentinelBits % 2 ^ 23 ≠ 0 := by decide
def untouchedSlots (out : List Nat) : Nat := (out.filter (· == sentinelBits)).length
theorem dropped_visible (n : Nat) : untouchedSlots (List.replicate n sentinelBits) = n := by
  induction n with
  | zero => rfl
  | succ k ih => simp [untouchedSlots, List.replicate_succ] at *

def batchSizes (w : Nat) : List Nat := [1, 2, if w > 1 then w - 1 else 1, w, w + 1, 10].filter (fun n => 1 ≤ n && n ≤ 10)
/-- On the 128-thread machine (64 workers) only 1, 2 and 10 are in range. -/
theorem sizes_on_64_workers : batchSizes 64 = [1, 2, 10] := by decide
/-- A single worker tries 1 and 2 twice each (w−1 falls back to 1, w+1 = 2). -/
theorem sizes_single_worker : batchSizes 1 = [1, 2, 1, 1, 2, 10] := by decide
theorem sizes_in_range (w n : Nat) (h : n ∈ batchSizes w) : 1 ≤ n ∧ n ≤ 10 := by
  simp [batchSizes] at h <;> omega

/-- The spread flag on the sorted list of 20 timings: best is entry 0, median entry 10. -/
def spreadFlag (sorted : List Nat) : Bool :=
  match sorted[0]?, sorted[10]? with
  | some best, some median => decide (3 * best < 2 * median)
  | _, _ => false
theorem steady_machine (t : Nat) : spreadFlag (List.replicate 20 t) = false := by
  simp [spreadFlag] <;> omega
theorem measured_here : spreadFlag ([546] ++ List.replicate 9 560 ++ [578] ++ List.replicate 9 600) = false := by decide

/-- The test's return value. -/
def poolExit (usable : Bool) (bad : Nat) : Nat := if usable && bad != 0 then 1 else 0
theorem skipped_returns_zero (b : Nat) : poolExit false b = 0 := rfl
theorem bad_returns_one (b : Nat) (h : b ≠ 0) : poolExit true b = 1 := by simp [poolExit, h]

end U2120.ExpertPoolTest

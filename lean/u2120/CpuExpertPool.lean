/-!
# CpuExpertPool — src/kernels/cpu/pool.cpp after this unit
`drain()` loops `i = head_.fetch_add(1); if (i >= n) break; exec(mode_, i)`; split tasks (`exec` modes 2/3) decode
expert `i / parts_` and rows `[row_start(total, parts_, i % parts_), row_start(total, parts_, i % parts_ + 1))`;
multi tasks walk `poolsched::pieces(per, g0, g1)`; `multi_impl` accepts a homogeneous batch (S2, or one native format)
and the native phases pick their kernel by their own type (42 → Q2_0 rows); `run_multi_any` flattens a refused S2
batch into (expert, token) jobs in batches of kMaxSplit; `restore_thread_affinity(prev)` sets only the bits of a
positive mask.
-/
namespace U2120.CpuExpertPool

def physicalCores (skipFirst : Bool) (cs : List Nat) : List Nat := if skipFirst then cs.drop 1 else cs
theorem skip_one (c : Nat) (cs : List Nat) : physicalCores true (c :: cs) = cs := rfl
def poolWorkers (req cores : Nat) : Nat := max 1 (if req > 0 then req else cores)
theorem workers_pos (r c : Nat) : 1 ≤ poolWorkers r c := Nat.le_max_left _ _

/-- One claimer's `drain()` from counter value `head`: it executes `head`, `head + 1`, … while below n, then stops. -/
def drainClaims (head n : Nat) : List Nat := if head < n then head :: drainClaims (head + 1) n else []
termination_by n - head
/-- From a fresh counter a single claimer executes exactly tasks 0 … n−1, in order. -/
theorem drain_fresh (head n : Nat) : drainClaims head n = (List.range (n - head)).map (head + ·) := by
  induction h : n - head generalizing head with
  | zero => unfold drainClaims <;> simp <;> omega
  | succ k ih =>
    unfold drainClaims
    rw [if_pos (by omega), ih (head + 1) (by omega), List.range_succ_eq_map]
    all_goals simp [List.map_map, Function.comp_def]
    all_goals (intro a _ <;> omega)
/-- A late claimer (counter already past n) executes nothing: the host and the workers never double-run a task. -/
theorem drain_late (head n : Nat) (h : n ≤ head) : drainClaims head n = [] := by unfold drainClaims <;> simp <;> omega

/-- `exec` mode 2/3: (expert, first row, end row) of split task i. -/
def splitTask (total parts i : Nat) : Nat × Nat × Nat :=
  (i / parts, total * (i % parts) / parts, total * (i % parts + 1) / parts)
/-- FF = 640 rows in 3 parts, tasks 0..5 of two experts: every row of each expert once. -/
theorem split_640_by_3 : (List.range 6).map (splitTask 640 3) =
    [(0, 0, 213), (0, 213, 426), (0, 426, 640), (1, 0, 213), (1, 213, 426), (1, 426, 640)] := by decide
/-- The last part of every expert ends at `total`. -/
theorem split_last_part (total parts e : Nat) (h : 0 < parts) : (splitTask total parts (e * parts + (parts - 1))).2.2 = total := by
  simp only [splitTask]
  have : (e * parts + (parts - 1)) % parts = parts - 1 := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right] <;> exact Nat.mod_eq_of_lt (by omega)
  rw [this, Nat.sub_add_cancel h, Nat.mul_div_cancel _ h]
def partsFor (thr n : Nat) : Nat := max 1 ((3 * thr + n - 1) / n)

/-- `poolsched::pieces(per, g0, g1)`: the global rows [g0, g1) cut at expert boundaries, as (expert, r0, r1). -/
def rowPiecesF : Nat → Nat → Nat → Nat → List (Nat × Nat × Nat)
  | 0, _, _, _ => []
  | fuel + 1, per, g0, g1 =>
    if per = 0 ∨ g1 ≤ g0 then [] else
      let r0 := g0 % per
      let r1 := min per (r0 + (g1 - g0))
      (g0 / per, r0, r1) :: rowPiecesF fuel per (g0 + (r1 - r0)) g1
/-- Every step covers at least one row, so g1 − g0 steps of fuel always suffice. -/
def rowPieces (per g0 g1 : Nat) : List (Nat × Nat × Nat) := rowPiecesF (g1 - g0) per g0 g1
/-- A range of 5 rows starting 2 rows before an expert boundary (per = 4) is split into 2 + 3 rows. -/
theorem pieces_example : rowPieces 4 2 7 = [(0, 2, 4), (1, 0, 3)] := by decide
/-- The pieces of a range cover exactly its rows (checked over small shapes). -/
theorem pieces_cover : ((List.range 5).all fun per => (List.range 9).all fun g0 => (List.range 9).all fun g1 =>
    ((rowPieces per g0 g1).map (fun p => p.2.2 - p.2.1)).sum == (if per = 0 then 0 else g1 - g0)) = true := by decide
/-- …and no piece leaves its expert (r1 ≤ per), over the same shapes. -/
theorem pieces_in_expert : ((List.range 5).all fun per => (List.range 9).all fun g0 => (List.range 9).all fun g1 =>
    (rowPieces per g0 g1).all (fun p => decide (p.2.1 < p.2.2 ∧ p.2.2 ≤ per))) = true := by decide

/-- A job's type pair; native = not the S2 pair (42, 42). -/
def jobIsNative (gu d : Nat) : Bool := !(gu == 42 && d == 42)
/-- The batch check of `multi_impl`: one kind, and for native one format. -/
def batchHomogeneous : List (Nat × Nat) → Bool
  | [] => true
  | j :: r => r.all (fun k => jobIsNative k.1 k.2 == jobIsNative j.1 j.2 && (!jobIsNative j.1 j.2 || k == j))
theorem mixed_native_refused : batchHomogeneous [(16, 42), (16, 16)] = false := by decide
theorem iq_gu_q2_down_accepted : batchHomogeneous [(16, 42), (16, 42), (16, 42)] = true := by decide
theorem iq_gu_q2_down_is_native : jobIsNative 16 42 = true := rfl

/-- The phase kernel of a native layer: 0 = Q2_0 rows, 1 = i-quant / ggml rows. -/
def phaseKernel (phase gu d : Nat) : Nat := if phase = 5 then (if gu = 42 then 0 else 1) else (if d = 42 then 0 else 1)
theorem q2_down_uses_q2 (g : Nat) : phaseKernel 6 g 42 = 0 := by simp [phaseKernel]
theorem iq_gate_uses_iq : phaseKernel 5 16 42 = 1 := by decide

/-- `run_multi_any`'s flattening: one job per (expert, token), batches of kMaxSplit. -/
def flatCount (nts : List Nat) : Nat := nts.sum
def batchSizes (b n : Nat) : List Nat := (List.range ((n + b - 1) / b)).map (fun i => min b (n - i * b))
theorem forty_in_16s : batchSizes 16 40 = [16, 16, 8] := by decide
theorem flat_twenty_experts : flatCount (List.replicate 20 2) = 40 := by decide

/-- `restore_thread_affinity(prev)`: the CPUs it sets — the bits 0..62 of a positive mask, none otherwise. -/
def restoredCpus (prev : Int) : List Nat :=
  if prev ≤ 0 then [] else (List.range 63).filter (fun c => (prev.toNat >>> c) % 2 == 1)
theorem refused_pin_restores_nothing : restoredCpus (-1) = [] ∧ restoredCpus 0 = [] := by decide
theorem mask_bits : restoredCpus 5 = [0, 2] := by decide

end U2120.CpuExpertPool

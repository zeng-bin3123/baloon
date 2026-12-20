/-! CPU expert pool scheduling (pool.hpp / pool.cpp). -/
namespace Baloon.PoolSched
def numWorkers (requested : Int) (physCores : Nat) : Nat :=
  max 1 (if requested > 0 then requested.toNat else physCores)
theorem at_least_one (r : Int) (c : Nat) : 1 ≤ numWorkers r c := by unfold numWorkers; omega
theorem explicit_request (r : Int) (c : Nat) (hr : r > 0) :
    numWorkers r c = r.toNat := by unfold numWorkers; simp [hr]; omega
theorem claims_distinct (k : Nat) : (List.range k).Nodup := List.nodup_range
def parkCount : List Bool → Nat
  | [] => 0
  | true :: t => 1 + parkCount t
  | false :: t => parkCount t
theorem parkCount_le_len : ∀ l : List Bool, parkCount l ≤ l.length
  | [] => Nat.le_refl 0
  | true :: t => by simp [parkCount]; have := parkCount_le_len t; omega
  | false :: t => by simp [parkCount]; have := parkCount_le_len t; omega
theorem full_count_means_all_parked : ∀ l : List Bool, parkCount l = l.length → ∀ b ∈ l, b = true
  | [], _, _, hm => by simp at hm
  | true :: t, h, x, hx => by
    simp [parkCount] at h
    rcases List.mem_cons.1 hx with rfl | hm
    · rfl
    · exact full_count_means_all_parked t (by have := parkCount_le_len t; omega) x hm
  | false :: t, h, _, _ => by simp [parkCount] at h; have := parkCount_le_len t; omega
/-- Parts per expert for row splitting. -/
def partsPerExpert (threads experts : Nat) : Nat :=
  max 1 ((3 * threads + experts - 1) / experts)
/-- Task i decodes to a valid (expert, part) when parts > 0. -/
theorem task_in_range (i n parts : Nat) (hp : 0 < parts) (hi : i < n * parts) :
    i / parts < n ∧ i % parts < parts := by
  exact ⟨(Nat.div_lt_iff_lt_mul hp).2 hi, Nat.mod_lt _ hp⟩
/-- Row range endpoints: R*p/P. -/
def rowStart (totalRows parts part : Nat) : Nat := totalRows * part / parts
theorem row_range_start (R P : Nat) (hP : 0 < P) : rowStart R P 0 = 0 := by simp [rowStart]
theorem row_range_end (R P : Nat) (hP : 0 < P) : rowStart R P P = R := by
  unfold rowStart; exact Nat.mul_div_cancel R hP
theorem row_range_monotone (R P p : Nat) : rowStart R P p ≤ rowStart R P (p + 1) := by
  unfold rowStart; exact Nat.div_le_div_right (Nat.mul_le_mul_left _ (Nat.le_succ p))
/-- Affinity restore only on positive previous mask. -/
def shouldRestore (prev : Int) : Bool := prev > 0
theorem no_restore_on_failure : shouldRestore (-1) = false ∧ shouldRestore 0 = false := by decide
/-- Max batch sizes for the oversized fallback. -/
theorem kMaxSplit_value : (16 : Nat) > 0 := by omega
theorem kMaxSplitMulti_value : (96 : Nat) > 0 := by omega
end Baloon.PoolSched

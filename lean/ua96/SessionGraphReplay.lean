/-!
Session graph replay: layer numbering, arena allocation, stage scheduling, and timing invariants.
Covers the session.cpp one-token-through-all-layers path with its GDN/QSA interleaving.
-/
namespace Ref.SessionGraphReplay

-- Layer classification

def isQsa (l : Nat) : Bool := decide (l % 4 = 3)

def gdnBefore : Nat → Nat
  | 0 => Nat.zero
  | l + 1 => gdnBefore l + (if l % 4 = 3 then 0 else 1)

theorem gdnBefore_eq : ∀ l, gdnBefore l = l - l / 4
  | 0 => by rfl
  | l + 1 => by
      simp only [gdnBefore]
      have := gdnBefore_eq l
      split <;> omega

theorem gdn_count_48 : gdnBefore 48 = 36 := by decide

theorem gdn_index_strict (l : Nat) (h : l % 4 ≠ 3) : gdnBefore (l + 1) = gdnBefore l + 1 := by
  simp only [gdnBefore, if_neg h]

theorem qsa_no_advance (l : Nat) (h : l % 4 = 3) : gdnBefore (l + 1) = gdnBefore l := by
  simp only [gdnBefore, if_pos h, Nat.add_zero]

-- Slice geometry

theorem slice_end_le (i n F : Nat) (h : i < n) : i * F + F ≤ n * F := by
  calc i * F + F = (i + 1) * F := by ring
    _ ≤ n * F := Nat.mul_le_mul_right F (by omega)

theorem slice_disjoint (i j F : Nat) (h : i < j) : i * F + F ≤ j * F := by
  exact slice_end_le i j F h

-- Arena alignment

def align256 (n : Nat) : Nat := (n + 255) / 256 * 256

theorem align256_ge (n : Nat) : n ≤ align256 n := by
  simp only [align256]; omega

theorem align256_mod (n : Nat) : align256 n % 256 = 0 := by
  simp only [align256]; omega

theorem session_bytes_cover (n : Nat) : n + 4096 ≤ align256 n + 4096 := by
  linarith [align256_ge n]

theorem qsa_arena (first rest q : Nat) (h : 1 ≤ q) :
    first + (q - 1) * rest ≤ q * (first + rest) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [Nat.add_sub_cancel]
  nlinarith

-- Stage flag logic

def runStage (half pfx i : Nat) : Prop :=
  if Nat.ble 1 pfx then i + 1 ≤ pfx
  else if i ≤ 2 then (half = 0 ∨ half = 1) else (half = 0 ∨ half = 2)

theorem prefix_runs_below (half pfx i : Nat) (h : 0 < pfx) : runStage half pfx i ↔ i + 1 ≤ pfx := by
  simp only [runStage, if_pos h]

theorem prefix5_all (half i : Nat) (hi : i < 5) : runStage half 5 i := by
  simp only [runStage, if_pos (show 0 < 5 by omega)]; omega

theorem half0_all (i : Nat) (hi : i < 5) : runStage 0 0 i := by
  simp only [runStage, if_neg (show ¬ 0 < 0 by omega)]
  split <;> simp

theorem half1_mixer_only (i : Nat) (hi : 3 ≤ i) : ¬ runStage 1 0 i := by
  simp only [runStage, if_neg (show ¬ 0 < 0 by omega), if_neg (show ¬ i ≤ 2 by omega)]
  omega

theorem half2_skips_mixer (i : Nat) (hi : i ≤ 2) : ¬ runStage 2 0 i := by
  simp only [runStage, if_neg (show ¬ 0 < 0 by omega), if_pos hi]
  omega

-- Timing telescoping

theorem stage_times_telescope (t1 t2 t3 t4 t5 : Int) :
    t1 + (t2 - t1) + (t3 - t2) + (t4 - t3) + (t5 - t4) = t5 := by
  linarith

theorem event_index (l n k : Nat) (hl : l < n) (hk : k ≤ 5) : l * 6 + k < n * 6 := by
  nlinarith

theorem ring_strict (l : Nat) : (l + 1) < (l + 1) + 1 := by omega

end Ref.SessionGraphReplay

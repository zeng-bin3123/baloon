/-!
# MODULE: qsa_block_select
SOURCES: src/kernels/cuda/qsa_select.cu
Block-granular QSA selection for batched queries: one warp per pooled block scores
it against the query, then a 256-thread block runs weighted 8-bit radix select
to find the top-k cells, emitting ascending ids.
-/
set_option linter.unusedVariables false

namespace Ref.QsaSelect

-- ============ geometry constants ============

abbrev IDX_DIM   : Nat := 128
abbrev IDX_HEADS : Nat := 4
abbrev R         : Nat := 4
abbrev SCORE_WARPS : Nat := 8

-- ============ lane coverage ============

theorem lane_float4_cover (d : Nat) (hd : d < IDX_DIM) :
    d / 4 < 32 ∧ d = d / 4 * 4 + d % 4 := by
  simp only [IDX_DIM] at hd; omega

-- ============ block scoring ============

def scoreBlock (bx w : Nat) : Nat := bx * SCORE_WARPS + w

theorem score_grid_cover (M b : Nat) (hb : b < M) :
    b / SCORE_WARPS < (M + SCORE_WARPS - 1) / SCORE_WARPS ∧
    scoreBlock (b / SCORE_WARPS) (b % SCORE_WARPS) = b := by
  simp only [scoreBlock, SCORE_WARPS]; omega

def scoreActive (nBid maxB b : Nat) : Bool :=
  b ≤ nBid && b < maxB

theorem score_inactive_past (nBid maxB b : Nat) (h : nBid < b) :
    scoreActive nBid maxB b = false := by
  simp only [scoreActive, Bool.and_eq_false_iff, decide_eq_false_iff_not]; left; omega

def keyRow (nBid b : Nat) : Option Nat :=
  if b = nBid then .none else .some b

theorem keyRow_spec (nBid b : Nat) :
    (b = nBid → keyRow nBid b = none) ∧ (b ≠ nBid → keyRow nBid b = some b) := by
  unfold keyRow; exact ⟨fun h => by simp [h], fun h => by simp [h]⟩

def scoreOut (mb qi b : Nat) : Nat := qi * mb + b

theorem scoreOut_injective (mb q₁ b₁ q₂ b₂ : Nat)
    (h₁ : b₁ < mb) (h₂ : b₂ < mb)
    (he : scoreOut mb q₁ b₁ = scoreOut mb q₂ b₂) : q₁ = q₂ ∧ b₁ = b₂ := by
  unfold scoreOut at he
  have hq : q₁ = q₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have hle := Nat.mul_le_mul_right mb (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at hle; omega
    · have hle := Nat.mul_le_mul_right mb (Nat.succ_le_of_lt hgt)
      rw [Nat.succ_mul] at hle; omega
  subst hq; exact ⟨rfl, by omega⟩

theorem relu_sum_nonneg (a b c d : Int) :
    0 ≤ max a 0 + max b 0 + max c 0 + max d 0 := by omega

def bonus (nKv nBid b : Nat) : Bool := (b == nBid) && (nKv % R != 0)

theorem bonus_aligned (nKv nBid b : Nat) (h : nKv % R = 0) :
    bonus nKv nBid b = false := by
  unfold bonus; simp only [R] at h; simp [h]

-- ============ weights ============

def weight (nKv nBid b : Nat) : Nat :=
  if nBid ≤ b then nKv - nBid * R else R

def sumN (f : Nat → Nat) : Nat → Nat
  | 0     => 0
  | n + 1 => f n + sumN f n

theorem sum_full_blocks (nKv nBid m : Nat) (hm : m ≤ nBid) :
    sumN (weight nKv nBid) m = m * R := by
  induction m with
  | zero => simp [sumN]
  | succ k ih =>
    simp only [sumN]
    have hw : weight nKv nBid k = R := by
      unfold weight; rw [if_neg]; omega
    rw [hw, ih (by omega)]; ring

theorem weights_sum (nKv : Nat) :
    sumN (weight nKv (nKv / R)) (nKv / R + 1) = nKv := by
  simp only [sumN]
  rw [sum_full_blocks nKv (nKv / R) (nKv / R) (Nat.le_refl _)]
  unfold weight; rw [if_pos (Nat.le_refl _)]; simp only [R]; omega

theorem weight_le (nKv b : Nat) : weight nKv (nKv / R) b ≤ R := by
  unfold weight; split <;> simp only [R] <;> omega

-- ============ identity path ============

def identityPath (nKv w : Nat) : Option (List Nat) :=
  if nKv ≤ w then .some (List.range nKv) else .none

theorem identity_ascending (nKv w : Nat) (h : nKv ≤ w) :
    identityPath nKv w = some (List.range nKv) := by
  unfold identityPath; simp [h]

-- ============ radix select ============

theorem key_digits (k : Nat) (h : k < 2 ^ 32) :
    k = (k / 2 ^ 24) * 2 ^ 24 + ((k / 2 ^ 16) % 256) * 2 ^ 16 +
        ((k / 2 ^ 8) % 256) * 2 ^ 8 + k % 256 ∧
    k / 2 ^ 24 < 256 := by omega

theorem digits_determine (k p : Nat) (hk : k < 2 ^ 32) (hp : p < 2 ^ 32)
    (e1 : k / 2 ^ 24 = p / 2 ^ 24)
    (e2 : (k / 2 ^ 16) % 256 = (p / 2 ^ 16) % 256)
    (e3 : (k / 2 ^ 8) % 256 = (p / 2 ^ 8) % 256)
    (e4 : k % 256 = p % 256) : k = p := by omega

def radixScan (hist : Nat → Nat) (width : Nat) : Nat → Nat → Nat × Nat
  | 0,     cum => (0, cum)
  | d + 1, cum =>
    if cum + hist (d + 1) < width then radixScan hist width d (cum + hist (d + 1))
    else (d + 1, cum)

theorem radixScan_spec (hist : Nat → Nat) (width d cum : Nat) (hc : cum < width) :
    (radixScan hist width d cum).2 < width ∧
    ((radixScan hist width d cum).1 = 0 ∨
     width ≤ (radixScan hist width d cum).2 + hist (radixScan hist width d cum).1) := by
  induction d generalizing cum with
  | zero => exact ⟨hc, .inl rfl⟩
  | succ n ih =>
    unfold radixScan
    by_cases hlt : cum + hist (n + 1) < width
    · rw [if_pos hlt]; exact ih _ hlt
    · rw [if_neg hlt]
      have h : width ≤ cum + hist (n + 1) := by omega
      exact ⟨hc, .inr h⟩

theorem radixScan_skipped (hist : Nat → Nat) (width d cum : Nat) :
    cum ≤ (radixScan hist width d cum).2 := by
  induction d generalizing cum with
  | zero => simp [radixScan]
  | succ n ih =>
    unfold radixScan
    by_cases hlt : cum + hist (n + 1) < width
    · rw [if_pos hlt]; have := ih (cum + hist (n + 1)); omega
    · rw [if_neg hlt]

-- ============ equal-cell budget ============

def myEq (bud bef eq : Nat) : Nat := min eq (bud - bef)

theorem myEq_le (bud bef eq : Nat) : myEq bud bef eq ≤ eq :=
  Nat.min_le_left _ _

theorem myEq_sum (eq : Nat → Nat) (bud T : Nat) :
    sumN (fun t => myEq bud (sumN eq t) (eq t)) T = min (sumN eq T) bud := by
  induction T with
  | zero => simp [sumN]
  | succ n ih =>
    unfold sumN
    rw [ih]
    unfold myEq
    omega

-- ============ emitted ids ============

def cellId (b c : Nat) : Nat := R * b + c

theorem cellId_lt (nKv b c : Nat) (hb : b ≤ nKv / R) (hc : c < weight nKv (nKv / R) b) :
    cellId b c < nKv := by
  simp only [cellId, weight, R] at *; split at hc <;> omega

theorem cellId_injective (b₁ c₁ b₂ c₂ : Nat) (h₁ : c₁ < R) (h₂ : c₂ < R)
    (he : cellId b₁ c₁ = cellId b₂ c₂) : b₁ = b₂ ∧ c₁ = c₂ := by
  simp only [cellId, R] at *; omega

def capOk (cap wMax : Nat) : Bool := decide (wMax ≤ cap)

theorem cap_fits (cap wMax w : Nat) (hc : capOk cap wMax = true) (hw : w ≤ wMax) :
    w ≤ cap := by
  unfold capOk at hc; simp at hc; omega

end Ref.QsaSelect

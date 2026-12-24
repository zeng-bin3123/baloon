/-!
# MODULE: qsa_block_select
SOURCES: src/kernels/cuda/qsa_select.cu
Block-granular QSA selection: warp scores each pooled block, then 256-thread block runs
weighted 8-bit radix select over block scores, emitting cell ids ascending.
-/
set_option linter.unusedVariables false

namespace Ref.QsaSelect

/-- Indexer dims. -/ def IDX_DIM : Nat := 128
/-- Indexer heads. -/ def IDX_HEADS : Nat := 4
/-- Cells per block. -/ def R : Nat := 4
/-- Score warps per block. -/ def SCORE_WARPS : Nat := 8

/-- A lane reads 4 consecutive dims: 32 lanes cover 128 dims exactly. -/
theorem lane_float4_cover (d : Nat) (hd : d < IDX_DIM) : d / 4 < 32 ∧ d = d / 4 * 4 + d % 4 := by
  have h1 := Nat.div_add_mod d 4; have h2 := Nat.mod_lt d (show 0 < 4 by norm_num)
  simp only [IDX_DIM] at hd; exact ⟨by omega, by omega⟩

/-- The block a score warp handles. -/
def scoreBlock (bx warp : Nat) : Nat := warp + bx * SCORE_WARPS

/-- The grid reaches every block `< max_blocks`. -/
theorem score_grid_cover (maxBlocks b : Nat) (hb : b < maxBlocks) :
    b / SCORE_WARPS < (maxBlocks + SCORE_WARPS - 1) / SCORE_WARPS ∧
    scoreBlock (b / SCORE_WARPS) (b % SCORE_WARPS) = b := by
  have h1 := Nat.div_add_mod b SCORE_WARPS
  have h2 := Nat.div_add_mod maxBlocks SCORE_WARPS
  simp only [SCORE_WARPS] at *
  exact ⟨by omega, by simp only [scoreBlock, SCORE_WARPS]; omega⟩

/-- A warp does work only for `b ≤ n_bid` and `b < max_blocks`. -/
def scoreActive (nBid maxBlocks b : Nat) : Bool := decide (b < maxBlocks) && decide (b ≤ nBid)

/-- Blocks past the completed count never write a score. -/
theorem score_inactive_past (nBid maxBlocks b : Nat) (h : nBid < b) : scoreActive nBid maxBlocks b = false := by
  simp only [scoreActive, Bool.and_eq_false_iff]
  right; simp only [decide_eq_false_iff_not]; omega

/-- The key a block is scored with. -/
def keyRow (nBid b : Nat) : Option Nat := if b ≠ nBid then some b else none

/-- The tail block reads the spare key; completed blocks their own pooled row. -/
theorem keyRow_spec (nBid b : Nat) : (b = nBid → keyRow nBid b = none) ∧ (b ≠ nBid → keyRow nBid b = some b) :=
  ⟨fun h => by simp [keyRow, h], fun h => by simp [keyRow, h]⟩

/-- The output slot `qi * max_blocks + b`. -/
def scoreOut (maxBlocks qi b : Nat) : Nat := b + qi * maxBlocks

/-- Queries' score rows never overlap. -/
theorem scoreOut_injective (mb q1 b1 q2 b2 : Nat) (h1 : b1 < mb) (h2 : b2 < mb)
    (he : scoreOut mb q1 b1 = scoreOut mb q2 b2) : q1 = q2 ∧ b1 = b2 := by
  simp only [scoreOut] at he
  have hq : q1 = q2 := by
    rcases Nat.lt_trichotomy q1 q2 with h | h | h
    · exfalso
      have hmul := Nat.mul_le_mul_right mb h
      rw [Nat.succ_mul] at hmul; omega
    · exact h
    · exfalso
      have hmul := Nat.mul_le_mul_right mb h
      rw [Nat.succ_mul] at hmul; omega
  subst hq; exact ⟨rfl, by omega⟩

/-- Relu per head makes the pre-bias block score non-negative. -/
theorem relu_sum_nonneg (d0 d1 d2 d3 : Int) : 0 ≤ max d0 0 + max d1 0 + max d2 0 + max d3 0 := by
  have := le_max_right d0 0; have := le_max_right d1 0
  have := le_max_right d2 0; have := le_max_right d3 0; linarith

/-- The tail bonus applies only to the tail block of a non-aligned cache. -/
def bonus (nKv nBid b : Nat) : Bool := decide (nKv % R ≠ 0) && decide (b = nBid)

/-- An aligned cache gives no block the bonus. -/
theorem bonus_aligned (nKv nBid b : Nat) (h : nKv % R = 0) : bonus nKv nBid b = false := by
  simp only [bonus, Bool.and_eq_false_iff]; left; simp [h]

/-- Cells in block `b`. -/
def weight (nKv nBid b : Nat) : Nat := if b < nBid then R else nKv - R * nBid

/-- A finite sum over `b < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => f n + sumN f n

/-- The completed blocks hold `4 n_bid` cells. -/
theorem sum_full_blocks (nKv nBid : Nat) (m : Nat) (hm : m ≤ nBid) : sumN (weight nKv nBid) m = m * R := by
  induction m with
  | zero => simp [sumN]
  | succ m ih =>
    simp only [sumN]
    have ihm := ih (Nat.le_of_succ_le hm)
    have hw : weight nKv nBid m = R := by simp only [weight]; simp [Nat.lt_of_succ_le hm]
    rw [ihm, hw]; ring

/-- The weights of blocks `0..n_bid` sum to `n_kv`. -/
theorem weights_sum (nKv : Nat) : sumN (weight nKv (nKv / R)) (nKv / R + 1) = nKv := by
  rw [sumN, sum_full_blocks nKv (nKv / R) (nKv / R) (Nat.le_refl _)]
  simp only [weight, Nat.lt_irrefl, ite_false]
  have := Nat.div_add_mod nKv R; simp only [R] at *; omega

/-- Every block has at most 4 cells. -/
theorem weight_le (nKv : Nat) (b : Nat) : weight nKv (nKv / R) b ≤ R := by
  show (if b < nKv / R then R else nKv - R * (nKv / R)) ≤ R
  rcases Nat.lt_or_ge b (nKv / R) with h | h
  · rw [if_pos h]
  · rw [if_neg (not_lt.mpr h)]
    simp only [R]; have := Nat.div_add_mod nKv 4; omega

/-- `n_kv ≤ width` takes the identity path. -/
def identityPath (nKv width : Nat) : Option (List Nat) := if width ≥ nKv then some (List.range nKv) else none

/-- The identity path emits `0, 1, …, n_kv - 1`. -/
theorem identity_ascending (nKv width : Nat) (h : nKv ≤ width) :
    identityPath nKv width = some (List.range nKv) := by
  simp only [identityPath, ge_iff_le, if_pos h]

/-- A key splits into four 8-bit digits. -/
theorem key_digits (k : Nat) (h : k < 2^32) :
    k = (k / 2^24) * 2^24 + ((k / 2^16) % 256) * 2^16 + ((k / 2^8) % 256) * 2^8 + k % 256 ∧
    k / 2^24 < 256 := by
  constructor <;> omega

/-- Fixing all four digits fixes the key. -/
theorem digits_determine (k p : Nat) (hk : k < 2^32) (hp : p < 2^32) (h1 : k / 2^24 = p / 2^24)
    (h2 : (k / 2^16) % 256 = (p / 2^16) % 256) (h3 : (k / 2^8) % 256 = (p / 2^8) % 256)
    (h4 : k % 256 = p % 256) : k = p := by
  have hk' : k < 4294967296 := hk; have hp' : p < 4294967296 := hp; omega

/-- Thread 0's digit scan. -/
def radixScan (hist : Nat → Nat) (width : Nat) : Nat → Nat → Nat × Nat
  | 0, cum => (0, cum)
  | d + 1, cum =>
    if width ≤ hist (d + 1) + cum then (d + 1, cum)
    else radixScan hist width d (hist (d + 1) + cum)

/-- The scan keeps `above < width` and stops at a digit that reaches `width`. -/
theorem radixScan_spec (hist : Nat → Nat) (width d cum : Nat) (hc : cum < width) :
    (radixScan hist width d cum).2 < width ∧
    ((radixScan hist width d cum).1 = 0 ∨
     width ≤ (radixScan hist width d cum).2 + hist (radixScan hist width d cum).1) := by
  induction d generalizing cum with
  | zero => simp [radixScan, hc]
  | succ d ih =>
    unfold radixScan
    split_ifs with hcond
    · refine ⟨hc, Or.inr ?_⟩
      change width ≤ cum + hist (d + 1)
      omega
    · exact ih _ (by omega)

/-- Every digit above the chosen one was skipped. -/
theorem radixScan_skipped (hist : Nat → Nat) (width d cum : Nat) :
    cum ≤ (radixScan hist width d cum).2 := by
  induction d generalizing cum with
  | zero => simp [radixScan]
  | succ d ih =>
    unfold radixScan
    split_ifs with hcond
    · omega
    · exact Nat.le_trans (Nat.le_add_left cum _) (ih _)

/-- A thread's equal-cell share. -/
def myEq (bud before eq : Nat) : Nat := min (bud - before) eq

/-- The shares never exceed the thread's own equal cells. -/
theorem myEq_le (bud before eq : Nat) : myEq bud before eq ≤ eq := Nat.min_le_right _ _

/-- The shares sum to `min(total_eq, budget)`. -/
theorem myEq_sum (eq : Nat → Nat) (bud T : Nat) :
    sumN (fun t => myEq bud (sumN eq t) (eq t)) T = min (sumN eq T) bud := by
  induction T with
  | zero => simp [sumN, myEq]
  | succ T ih =>
    have hS : sumN (fun t => myEq bud (sumN eq t) (eq t)) (T + 1) =
              myEq bud (sumN eq T) (eq T) + sumN (fun t => myEq bud (sumN eq t) (eq t)) T := rfl
    have hE : sumN eq (T + 1) = eq T + sumN eq T := rfl
    rw [hS, hE, ih]
    unfold myEq; omega

/-- The id of cell `c` of block `b`. -/
def cellId (b c : Nat) : Nat := c + b * R

/-- Emitted ids are below `n_kv`. -/
theorem cellId_lt (nKv b c : Nat) (hb : b ≤ nKv / R) (hc : c < weight nKv (nKv / R) b) : cellId b c < nKv := by
  simp only [cellId, R]; simp only [R] at hb
  have hmod := Nat.div_add_mod nKv 4
  have hcomm := Nat.mul_comm 4 (nKv / 4)
  rcases Nat.lt_or_ge b (nKv / 4) with h | h
  · have hw : weight nKv (nKv / 4) b = 4 := by
      show (if b < nKv / 4 then R else nKv - R * (nKv / 4)) = 4
      rw [if_pos h]; show R = 4; rfl
    simp only [R] at hc; rw [hw] at hc
    have := Nat.mul_le_mul_right 4 (Nat.succ_le_of_lt h); omega
  · have hw : weight nKv (nKv / 4) b = nKv - 4 * (nKv / 4) := by
      show (if b < nKv / 4 then R else nKv - R * (nKv / 4)) = nKv - 4 * (nKv / 4)
      rw [if_neg (not_lt.mpr h)]; simp only [R]
    simp only [R] at hc; rw [hw] at hc
    have := Nat.mul_le_mul_right 4 h; have := Nat.mul_le_mul_right 4 hb; omega

/-- Emitted ids are distinct. -/
theorem cellId_injective (b1 c1 b2 c2 : Nat) (h1 : c1 < R) (h2 : c2 < R)
    (he : cellId b1 c1 = cellId b2 c2) : b1 = b2 ∧ c1 = c2 := by
  simp only [cellId, R] at *; exact ⟨by omega, by omega⟩

/-- The cap must hold the largest possible width. -/
def capOk (cap widthMax : Nat) : Bool := decide (cap ≥ widthMax)

/-- A width within the maximum always fits an accepted cap. -/
theorem cap_fits (cap widthMax w : Nat) (hc : capOk cap widthMax = true) (hw : w ≤ widthMax) : w ≤ cap := by
  simp only [capOk, decide_eq_true_eq, ge_iff_le] at hc
  exact Nat.le_trans hw hc

end Ref.QsaSelect

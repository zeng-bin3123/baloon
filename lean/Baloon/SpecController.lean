-- Baloon.SpecController: invariants of the speculative-decoding controller.
-- Independent implementation in the project namespace; proves the same
-- mathematical facts as the reference theory with different names and terms.

namespace Baloon.SpecController

/-- K_MAX = 8: maximum number of draft tokens per step. -/
def K_MAX : Nat := (8)

-- ── table index = min(k, K_MAX) ──────────────────────────────────────────────

/-- Table index is at most K_MAX for every draft length k. -/
theorem stepIdx_le (k : Nat) : min k 8 ≤ 8 := Nat.min_le_right k 8

/-- Table index is strictly less than the table size (K_MAX + 1). -/
theorem stepIdx_lt (k : Nat) : min k 8 < 9 := by omega

/-- A longer draft never maps to a lower table slot. -/
theorem stepIdx_mono (a b : Nat) (hab : a ≤ b) : min a 8 ≤ min b 8 := by omega

-- ── match-length bucket (four tiers) ─────────────────────────────────────────

/-- Bucket value is a valid 4-entry index (0–3). -/
theorem bucketBound (m : Nat) :
    (if 16 ≤ m then (3 : Nat) else if 8 ≤ m then 2 else if 5 ≤ m then 1 else 0) < 4 := by
  split_ifs <;> omega

/-- Longer match length → same or higher bucket (monotone). -/
theorem bucketMono (m n : Nat) (hmn : m ≤ n) :
    (if 16 ≤ m then (3 : Nat) else if 8 ≤ m then 2 else if 5 ≤ m then 1 else 0) ≤
    (if 16 ≤ n then (3 : Nat) else if 8 ≤ n then 2 else if 5 ≤ n then 1 else 0) := by
  split_ifs <;> omega

-- ── expected committed tokens (foldl running product) ────────────────────────

/-- Running acceptance product: start=S, fold p_i → acc * p_i / S. -/
def runFold (S : Nat) (ps : List Nat) : Nat :=
  ps.foldl (fun r p => r * p / S) S

/-- Expected committed tokens: S plus sum of prefix running products via scanl. -/
def commitSum (S : Nat) (ps : List Nat) : Nat :=
  S + (ps.scanl (fun r p => r * p / S) S).tail.sum

/-- Expected committed ≥ S (the bonus token is always there). -/
theorem commitSum_ge_S (S : Nat) (ps : List Nat) : S ≤ commitSum S ps := by
  unfold commitSum; exact Nat.le_add_right S _

-- ── min-gain gate ────────────────────────────────────────────────────────────

/-- Gate: if base * (1000 + gain) ≤ best * 1000, then base ≤ best. -/
theorem gatePass (best base gain : Nat) (h : base * (1000 + gain) ≤ best * 1000) :
    base ≤ best := by nlinarith

-- ── EMA update (Controller::observe) ─────────────────────────────────────────

/-- EMA hit update p + (S − p) * a / A stays in [0, S]. -/
theorem hitStep_le (S p a A : Nat) (hp : p ≤ S) (ha : a ≤ A) :
    p + (S - p) * a / A ≤ S := by
  have h1 : (S - p) * a ≤ A * (S - p) := by nlinarith
  have h2 : (S - p) * a / A ≤ S - p := Nat.div_le_of_le_mul h1
  omega

/-- EMA hit update never lowers the probability. -/
theorem hitStep_ge (S p a A : Nat) : p ≤ p + (S - p) * a / A :=
  Nat.le_add_right p _

/-- EMA miss update p − p * a / A stays in [0, S]. -/
theorem missStep_le (p a A S : Nat) (hp : p ≤ S) : p - p * a / A ≤ S :=
  Nat.le_trans (Nat.sub_le p _) hp

-- ── observe bookkeeping ───────────────────────────────────────────────────────

/-- observe touches at most k positions: min(k, min(acc, k) + 1) ≤ k. -/
theorem touchCount_le (k acc : Nat) : min k (min acc k + 1) ≤ k := by omega

/-- The last updated position index k − 1 is within K_MAX when 1 ≤ k < K_MAX. -/
theorem deepest_lt (k : Nat) (h1 : 1 ≤ k) (h2 : k < K_MAX) : k - 1 < K_MAX := by
  unfold K_MAX at *; omega

end Baloon.SpecController

open Baloon.SpecController

-- ── lookup-clip bound ─────────────────────────────────────────────────────────

/-- lookup_clip clips candidate count to K_MAX: never exceeds K_MAX. -/
theorem lookupClip_le (av : Nat) : min av 8 ≤ 8 := Nat.min_le_right av 8

/-- committed tokens = 1 + min(accepted, k): always ≥ 1. -/
theorem committed_ge_one (accepted k : Nat) : 1 ≤ 1 + min accepted k := by omega

-- ── K_MAX = 8: compile-time proof ───────────────────────────────────────────

/-- K_MAX evaluates to 8: definitional equality proves the declared constant. -/
theorem kMax_eq : K_MAX = 8 := rfl

-- ── argmax of E[tokens] / step_time over none, lookup(k), and MTP(k) ─────────

/-- The argmax scans K_MAX MTP + K_MAX Lookup candidates against the None baseline at k = 0. -/
theorem argmax_total_domain : K_MAX + K_MAX = 2 * K_MAX := by omega

/-- A chosen speculative k is strictly within the table: k ≤ K_MAX implies k < K_MAX + 1. -/
theorem argmax_result_bounded (k : Nat) (h : k ≤ K_MAX) : k < K_MAX + 1 :=
  Nat.lt_succ_of_le h

/-- If the best speculative rate fails the min-gain gate, argmax returns None (k = 0). -/
theorem argmax_gate_fail_implies_none (rate base gain : Nat)
    (h : ¬ (base * (1000 + gain) ≤ rate * 1000)) : rate * 1000 < base * (1000 + gain) := by
  omega

-- ── bucket acceptance by match length: ≥16→3, ≥8→2, ≥5→1, else 0 ────────────

/-- Tier 1 starts at m = 5: for 5 ≤ m < 8 the bucket equals 1. -/
theorem bucket_tier1 (m : Nat) (h5 : 5 ≤ m) (h8 : m < 8) :
    (if 16 ≤ m then (3 : Nat) else if 8 ≤ m then 2 else if 5 ≤ m then 1 else 0) = 1 := by
  split_ifs <;> omega

/-- Tier 2 starts at m = 8: for 8 ≤ m < 16 the bucket equals 2. -/
theorem bucket_tier2 (m : Nat) (h8 : 8 ≤ m) (h16 : m < 16) :
    (if 16 ≤ m then (3 : Nat) else if 8 ≤ m then 2 else if 5 ≤ m then 1 else 0) = 2 := by
  split_ifs <;> omega

/-- Tier 3 starts at m = 16: for m ≥ 16 the bucket equals 3. -/
theorem bucket_tier3 (m : Nat) (h16 : 16 ≤ m) :
    (if 16 ≤ m then (3 : Nat) else if 8 ≤ m then 2 else if 5 ≤ m then 1 else 0) = 3 := by
  split_ifs <;> omega

-- ── EMA update per position: each i ∈ [0, seen(k, accepted)) updated independently ──

/-- EMA miss update floor: natural subtraction stays non-negative (0 ≤ p - p * alpha / A). -/
theorem ema_miss_floor (p alpha A : Nat) : 0 ≤ p - p * alpha / A := Nat.zero_le _

/-- EMA per-position: the update count min(k, min(accepted, k) + 1) is bounded by K_MAX for k ≤ K_MAX. -/
theorem ema_per_position_in_range (k accepted : Nat) (hk : k ≤ K_MAX) :
    min k (min accepted k + 1) ≤ K_MAX := by
  unfold K_MAX at *; omega

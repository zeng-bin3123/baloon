/-!
Unit ua1c077067b — model of the threshold top-k of `topk_kernel` / `topk_512` (`src/ilu_qsa_step.cu`):
the device `order_key` on 32-bit float patterns (NaN → 0, -0 → +0, negatives inverted, sign bit set otherwise),
the threshold search over `count(key ≥ cand)` and `selected_count` of `qsa_cache_step.hpp`.
-/
namespace Baloon.Ua1c.ThresholdTopk

def all_ones : Nat := 4294967295
/-- The f32 sign bit: the top bit of the 32-bit pattern. -/
def sign_bit : Nat := all_ones / 2 + 1

/-- `order_key` after the NaN and -0 cases: `(u & sign) ? ~u : (u | sign)` on `u < 2^32`. -/
def key_of_bits (u : Nat) : Nat := if sign_bit ≤ u then all_ones - u else u + sign_bit

/-- -0 (only the sign bit) ties +0. -/
def fold_neg_zero (u : Nat) : Nat := if u = sign_bit then u - sign_bit else u

def order_key (is_nan : Bool) (u : Nat) : Nat := if is_nan then 0 else key_of_bits (fold_neg_zero u)

theorem key_lt (u : Nat) (h : u ≤ all_ones) : key_of_bits u ≤ all_ones := by
  unfold key_of_bits sign_bit all_ones at *; split <;> omega

theorem nonneg_above_neg (u v : Nat) (hu : u < sign_bit) (hv : sign_bit ≤ v) (hv' : v ≤ all_ones) :
    key_of_bits v < key_of_bits u := by
  unfold key_of_bits sign_bit all_ones at *; split <;> (try split) <;> omega

theorem nonneg_monotone (u v : Nat) (hv : v < sign_bit) (h : u < v) : key_of_bits u < key_of_bits v := by
  unfold key_of_bits sign_bit all_ones at *
  split <;> (try split) <;> omega

/-- For negatives a larger bit pattern is a more negative float, so its key is smaller. -/
theorem neg_reversed (u v : Nat) (hu : sign_bit ≤ u) (h : u < v) (hv : v ≤ all_ones) :
    key_of_bits v < key_of_bits u := by
  unfold key_of_bits sign_bit all_ones at *
  split <;> (try split) <;> omega

theorem neg_zero_ties_pos_zero : order_key false sign_bit = order_key false 0 := by decide

theorem nan_is_lowest (u : Nat) (is_nan : Bool) : order_key true u ≤ order_key is_nan u := by
  simp [order_key]

/-- count(key ≥ v) over the scores. -/
def count_ge : List Nat → Nat → Nat
  | [], _ => 0
  | k :: ks, v => count_ge ks v + (if v ≤ k then 1 else 0)

theorem count_ge_antitone (ks : List Nat) {v w : Nat} (h : v ≤ w) : count_ge ks w ≤ count_ge ks v := by
  induction ks with
  | nil => simp [count_ge]
  | cons k ks ih => simp only [count_ge]; split <;> split <;> omega

theorem count_ge_le_length (ks : List Nat) (v : Nat) : count_ge ks v ≤ ks.length := by
  induction ks with
  | nil => simp [count_ge]
  | cons k ks ih => simp only [count_ge, List.length_cons]; split <;> omega

/-- `selected_count(gt, eq, width)`. -/
def selected_count (gt eq width : Nat) : Nat := gt + min eq (width - gt)

theorem selected_le_width (gt eq width : Nat) (h : gt ≤ width) : selected_count gt eq width ≤ width := by
  unfold selected_count; omega

/-- With the threshold postcondition the walk emits exactly `width` ids. -/
theorem threshold_emits_width (ks : List Nat) (thr width : Nat)
    (hge : width ≤ count_ge ks thr) (hlt : count_ge ks (thr + 1) < width) :
    selected_count (count_ge ks (thr + 1)) (count_ge ks thr - count_ge ks (thr + 1)) width = width := by
  unfold selected_count; omega

end Baloon.Ua1c.ThresholdTopk

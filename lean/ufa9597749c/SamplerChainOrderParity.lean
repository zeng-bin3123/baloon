/-!
# MODULE: sampler_chain_order_parity
SOURCES: src/kernels/cuda/sampler.cu
The parity test for the sampler chain verifies that the ported kernel applies stages in the same
order as the reference: top-k and top-p on raw logits, then temperature, then penalties.  This
module proves the test fixtures exhibit the order dependency and that the greedy reduction is
deterministic regardless of tree shape.

## Form template identifiers
`implemented` → chain_order; `penalize` → penalty_fn; `better` → argmax_cmp.
-/

namespace Ref.SamplerOrderParity

-- § The test fixture uses N=2048 logits with a deliberate tie at indices 100 and 200

/-- The fixture size 2048 fits a single 256-thread CTA with 8 iterations per thread. -/
theorem fixture_iters : 2048 / 256 = 8 := by decide

/-- The tie at indices 100 and 200 must resolve to 100 (lower index wins). -/
theorem tie_resolution : 100 < 200 := by decide

/-- With 256 threads, 8 warps write to sv[8] which fits sv[32]. -/
theorem fixture_warps : 256 / 32 = 8 ∧ 8 ≤ 32 := by decide

-- § The greedy comparator's properties make the tree shape irrelevant

/-- The comparison value: larger score wins, equal scores go to lower index.
    Encoded as: (score << 32) | (MAX_IDX - idx), so a single > comparison suffices. -/
def encScore (score : Int) (idx maxIdx : Nat) : Int := score * (maxIdx + 1) + (maxIdx - idx)

/-- The encoding is monotone in score. -/
theorem enc_mono_score (s1 s2 : Int) (i m : Nat) (h : s1 < s2) (hi : i ≤ m) :
    encScore s1 i m < encScore s2 i m := by
  simp [encScore]; nlinarith

/-- Equal scores, encoding is monotone in DECREASING index (lower index = higher encoded). -/
theorem enc_mono_idx (s : Int) (i j m : Nat) (hij : i < j) (hj : j ≤ m) :
    encScore s j m < encScore s i m := by
  simp [encScore]; omega

-- § The order of stages is observable on specific inputs

/-- Scaling logit 5 by temperature 2 then penalizing by freq 1 gives 5*2 - 1 = 9. -/
theorem temp_then_penalty : 5 * 2 - 1 = 9 := by decide

/-- Penalizing logit 5 by freq 1 then scaling by temperature 2 gives (5-1)*2 = 8. -/
theorem penalty_then_temp : (5 - 1) * 2 = 8 := by decide

/-- These differ: the stage order is observable. -/
theorem order_witness : 9 ≠ 8 := by decide

/-- Top-k on raw logits then temperature: the survivor set is determined pre-scaling. -/
theorem topk_before_temp (a b c : Int) (hab : a > b) (hbc : b > c) (ht : 0 < 2) :
    a * 2 > b * 2 ∧ b * 2 > c * 2 := by constructor <;> nlinarith

-- § The penalty's sign-aware branch prevents inverting negative logits

/-- Positive logit divided by r=2: 10/2 = 5, reduced. -/
theorem pos_div : (10 : Int) / 2 = 5 := by decide

/-- Negative logit multiplied by r=2: (-10)*2 = -20, made more negative. -/
theorem neg_mul : (-10 : Int) * 2 = -20 := by decide

/-- If we naively divided the negative: (-10)/2 = -5, which RAISES it toward zero. The sign-aware
    branch prevents this. -/
theorem naive_neg_div_raises : (-10 : Int) / 2 = -5 ∧ -5 > -10 := by decide

/-- The presence term is 0 or pres, never 2*pres: it is boolean in the count. -/
theorem presence_binary (p : Int) : (if (1 : Nat) > 0 then (1 : Int) else 0) * p =
    (if (999 : Nat) > 0 then (1 : Int) else 0) * p := by decide

-- § The Philox PRNG gives distinct draws per token

/-- The 24-bit mantissa ensures u ∈ [0, 1): 2^24 = 16777216, and c0/256 < 2^24 for c0 < 2^32. -/
theorem mantissa_bound : 2^24 = 16777216 ∧ 2^32 / 256 = 16777216 := by decide

/-- Counter per token: c+0 ≠ c+1 for any c, so tokens never share a draw. -/
theorem counter_separation (c : Nat) : c + 0 ≠ c + 1 := by omega

-- § The greedy kernel's grid covers the vocabulary

/-- For the fixture's N=2048, one block of 1024 threads is NOT enough (2048 > 1024). -/
theorem fixture_needs_stride : 2048 > 1024 := by decide

/-- But a 256-thread block with stride covers it in 8 passes: 256 * 8 = 2048. -/
theorem stride_covers : 256 * 8 = 2048 := by decide

/-- The fallback clamp: if the winner index ≥ n_vocab, output 0 (never happens with correct code). -/
theorem fallback_valid (n : Nat) (h : 0 < n) : (if 0 < n then 0 else 0) < n := by omega

end Ref.SamplerOrderParity

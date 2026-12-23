/-!
# MODULE: expert_multi_token_test
SOURCES: src/kernels/cpu/expert_multi_test.cpp
The CPU-only test of the multi-token expert kernel: on synthetic blobs it requires every token of
`s2_expert_vnni_multi` for n = 1..MAXT to be bitwise equal to the single-token kernel, and in `--bench` mode
times one thread over E synthetic experts (default 256, about 354 MB — beyond L3) to measure the extra cost of
each additional token routed to an expert.

## Source semantics
- Synthetic blobs: code bytes are random; each fp16 scale is 0x1C00 + r mod 0x800, a positive normal fp16 in
  [2^-8, 2^-6) (≈ 0.004–0.016).
- The test mode uses 4 experts; the bench uses argv[2] or 256 experts of BLOB = 1,382,400 bytes each.
- Every token of every n is compared with memcmp over the H outputs; any difference is a failure and the exit
  code is 1 iff there was a failure.
- Bench: time per expert for n = 1..5 relative to n = 1; the extra-token cost is (us/base − 1)/(n − 1), which
  recovers c exactly when us = base·(1 + c·(n − 1)); n = 1 reports 0.

## Form template identifiers
make_blob scale → `synthScale`; expert count → `expertCount`; failure tally → `exitCode`; extra_use_cost →
`extraCost`.
-/
set_option linter.unusedVariables false

namespace ExpertMultiTokenTest

-- § synthetic scales

/-- The fp16 bits of a synthetic scale. -/
def synthScale (r : Nat) : Nat := 0x1C00 + r % 0x0800
/-- A synthetic scale has exponent field 7 or 8 (value in [2^-8, 2^-6)), so it is a normal, finite fp16. -/
theorem synth_exponent (r : Nat) : synthScale r / 1024 = 7 ∨ synthScale r / 1024 = 8 := by
  unfold synthScale; have := Nat.mod_lt r (show 0 < 0x0800 by decide); omega
/-- A synthetic scale is positive: its sign bit is clear. -/
theorem synth_positive (r : Nat) : synthScale r < 0x8000 := by
  unfold synthScale; have := Nat.mod_lt r (show 0 < 0x0800 by decide); omega
/-- A synthetic scale is never zero, so no row is trivially zero. -/
theorem synth_nonzero (r : Nat) : 0 < synthScale r := by unfold synthScale; omega

-- § expert counts

/-- Experts used: 4 for the bitwise test, argv[2] or 256 for the bench. -/
def expertCount (bench : Bool) (arg : Option Nat) : Nat := if bench then arg.getD 256 else 4
/-- The default bench set. -/
theorem default_bench : expertCount true none = 256 := rfl
/-- The test mode ignores any count. -/
theorem test_mode (a : Option Nat) : expertCount false a = 4 := rfl
/-- 256 experts of 1,382,400 bytes are 353,894,400 bytes ≈ 354 MB, far beyond any L3: the blob comes from DRAM. -/
theorem bench_bytes : 256 * 1382400 = 353894400 := by decide

-- § the bitwise check

/-- The comparisons: one per (expert, n, token) with token < n ≤ MAXT. -/
def comparisons (E maxT : Nat) : Nat := E * ((List.range (maxT + 1)).sum)
/-- With MAXT = 8 each expert is compared 1+2+…+8 = 36 times. -/
theorem per_expert_comparisons : comparisons 1 8 = 36 := by decide
/-- Bitwise equality is list equality of the outputs: memcmp = 0 exactly when every float's bits agree. -/
def bitwiseEq (a b : List Nat) : Bool := a == b
/-- A single differing output bit pattern makes the token fail. -/
theorem differs_fails (a b : List Nat) (h : a ≠ b) : bitwiseEq a b = false := by simp [bitwiseEq, h]
/-- The exit code: 1 iff any token failed. -/
def exitCode (fail : Nat) : Nat := if fail = 0 then 0 else 1
/-- All tokens equal: exit 0. -/
theorem all_equal_ok : exitCode 0 = 0 := rfl
/-- Any failure: exit 1. -/
theorem fail_exit (f : Nat) (h : 0 < f) : exitCode f = 1 := by unfold exitCode; split <;> omega

-- § the bench numbers

/-- The extra-token cost, on an integer grid: (us − base) / (base · (n − 1)), 0 for n = 1. -/
def extraCost (us base n : Nat) : Nat := if n ≤ 1 then 0 else (us - base) / (base * (n - 1))
/-- When the time is linear, us = base + c·base·(n − 1), the formula recovers the per-token cost c. -/
theorem extraCost_recovers (base c n : Nat) (hb : 0 < base) (hn : 2 ≤ n) :
    extraCost (base + c * (base * (n - 1))) base n = c := by
  unfold extraCost
  have hp : 0 < base * (n - 1) := Nat.mul_pos hb (by omega)
  rw [if_neg (by omega), Nat.add_sub_cancel_left, Nat.mul_div_cancel _ hp]
/-- A single token has no extra cost. -/
theorem extraCost_one (us base : Nat) : extraCost us base 1 = 0 := rfl
/-- The bench walks n = 1..5. -/
theorem bench_ns : (List.range 5).map (· + 1) = [1, 2, 3, 4, 5] := rfl

end ExpertMultiTokenTest

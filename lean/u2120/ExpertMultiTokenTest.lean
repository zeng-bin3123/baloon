/-!
# ExpertMultiTokenTest — tests/u2120530232/expert_multi_test.cpp and synth_blob.hpp
`make_blob` writes each fp16 scale `0x1C00 + r % 0x800` as two bytes, low byte first; `expert_count` is 4 for the
test and `max(1, atoi(argv[2]))` or 256 for `--bench`; the test returns 1 when the comparison count is not 36 per
expert or when any memcmp differs, else 0; the bench reports `(us/base − 1)/(n − 1)` and 0 for n = 1.
-/
namespace U2120.ExpertMultiTokenTest

/-- The two bytes `make_blob` stores for random value r: (low, high). -/
def scaleBytes (r : Nat) : Nat × Nat := ((0x1C00 + r % 0x800) % 256, (0x1C00 + r % 0x800) / 256)
/-- The high byte is 0x1C..0x23: sign bit clear and exponent field 7 or 8 — a positive normal fp16, never zero. -/
theorem high_byte (r : Nat) : 0x1C ≤ (scaleBytes r).2 ∧ (scaleBytes r).2 ≤ 0x23 := by
  have := Nat.mod_lt r (show 0 < 0x800 by decide) <;> simp [scaleBytes] <;> omega
theorem exponent_field (r : Nat) : (scaleBytes r).2 / 4 % 32 = 7 ∨ (scaleBytes r).2 / 4 % 32 = 8 := by
  have := Nat.mod_lt r (show 0 < 0x800 by decide) <;> simp [scaleBytes] <;> omega

/-- `expert_count(bench, argc, argv)`. -/
def expertCount (bench : Bool) (arg : Option Nat) : Nat := if bench then max 1 (arg.getD 256) else 4
theorem counts : expertCount false (some 9) = 4 ∧ expertCount true none = 256 ∧ expertCount true (some 0) = 1 := by decide
/-- The bench's blob buffer for the default count: 256 · BLOB bytes. -/
theorem default_bench_buffer : expertCount true none * 1382400 = 353894400 := by decide

/-- Comparisons per expert: Σ_{n=1}^{MAXT} n. -/
def perExpert : Nat → Nat
  | 0 => 0
  | n + 1 => (n + 1) + perExpert n
theorem perExpert_table : (List.range 9).map perExpert = [0, 1, 3, 6, 10, 15, 21, 28, 36] := by decide

/-- The test's return value from its tallies. -/
def testExit (fail compared E : Nat) : Nat := if compared ≠ 36 * E then 1 else if fail = 0 then 0 else 1
/-- A full run with no differing token passes. -/
theorem full_clean_run (E : Nat) : testExit 0 (E * perExpert 8) E = 0 := by
  have h36 : perExpert 8 = 36 := by decide
  unfold testExit
  rw [h36, Nat.mul_comm E 36]
  all_goals simp
/-- A skipped comparison is caught even when nothing differed. -/
theorem short_run_fails (E c : Nat) (h : c ≠ 36 * E) : testExit 0 c E = 1 := by simp [testExit, h]
theorem any_difference_fails (f E : Nat) (h : 0 < f) : testExit f (36 * E) E = 1 := by simp [testExit] <;> omega

def extraCost (us base : Rat) (n : Nat) : Rat := if n ≤ 1 then 0 else (us / base - 1) / ((n : Rat) - 1)
theorem extra_one (u b : Rat) : extraCost u b 1 = 0 := by simp [extraCost]

end U2120.ExpertMultiTokenTest

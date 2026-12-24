/-!
# ExpertParityTest — tests/u2120530232/expert_parity.cpp
The test seeks to `(layer·512 + e)·BLOB` and reads that blob and the next; it exits 2 for bad arguments (e ≥ 512 or
negative) or a short read, 0 with SKIPPED when the CPU lacks the AVX-512 features, otherwise 1 iff its `failed`
counter is non-zero. Counted checks: live scales (more than 25600 of the 51200 gate/up fp16 scales non-zero, all
finite), the next blob differing in more than 138240 of 1382400 bytes, VNNI vs scalar rel_l1 ≤ 3e-3 and the contract
cost > 1e-4 (both carried in parts per million here). `f16_at` decodes fp16 independently of the kernel.
-/
namespace U2120.ExpertParityTest

/-- BLOB as the sum of its four planes (gate/up codes, down codes, gate/up scales, down scales). -/
def blobSize : Nat := 2 * 640 * 640 + 2560 * 160 + 2 * 640 * 40 * 2 + 2560 * 10 * 2
/-- The byte the test seeks to. -/
def seekOf (layer e : Nat) : Nat := (layer * 512 + e) * blobSize
/-- Reading BLOB bytes from there leaves the stream at the next expert's blob: the "next" check reads blob e + 1. -/
theorem next_follows (l e : Nat) (h : e + 1 < 512) : seekOf l e + blobSize = seekOf l (e + 1) := by
  simp [seekOf, Nat.add_mul] <;> omega
/-- Different experts of one layer never share a seek position. -/
theorem seek_distinct (l e e' : Nat) (h : seekOf l e = seekOf l e') : e = e' := by
  simp only [seekOf, blobSize] at h <;> omega

/-- f32 bits of a normal / zero / Inf-NaN fp16 (s, e, m). -/
def f16Bits (s e m : Nat) : Nat :=
  if e = 0 ∧ m = 0 then s * 2 ^ 31 else if e = 31 then s * 2 ^ 31 + 0x7F800000 + m * 2 ^ 13 else s * 2 ^ 31 + (e + 112) * 2 ^ 23 + m * 2 ^ 13
theorem normal_rebias (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) : f16Bits 0 e m / 2 ^ 23 = e + 112 := by
  have h0 : ¬(e = 0 ∧ m = 0) := by omega
  have h31 : e ≠ 31 := by omega
  simp only [f16Bits, h0, h31, ite_false]
  all_goals omega
theorem subnormal_exp (k : Nat) (h : k ≤ 10) : 103 ≤ 113 - k := by omega

/-- The gate/up scale plane holds (O_D_SCALES − O_GU_SCALES)/2 fp16 values. -/
theorem scale_count : (1331200 - 1228800) / 2 = 51200 := by decide
/-- The structural verdict, specialised to the blob's 51200 scales and BLOB bytes. -/
def structuralOk (nonzero : Nat) (finite : Bool) (diffBytes : Nat) : Bool :=
  decide (25600 < nonzero) && finite && decide (blobSize < diffBytes * 10)
theorem identical_next_blob_fails (nz : Nat) (f : Bool) : structuralOk nz f 0 = false := by simp [structuralOk, blobSize]
theorem dead_plane_fails (f : Bool) (d : Nat) : structuralOk 0 f d = false := by simp [structuralOk]
theorem synthetic_pack_passes : structuralOk 51200 true 1367000 = true := by decide

/-- The test's exit, in the order the C++ checks: arguments, read, CPU, then the failed counter. -/
def parityExit (argsOk readOk usable : Bool) (kernelPpm contractPpm : Nat) (structural : Bool) : Nat :=
  if !argsOk || !readOk then 2 else if !usable then 0 else
    let failed := (if structural then 0 else 1) + (if kernelPpm ≤ 3000 then 0 else 1) + (if 100 < contractPpm then 0 else 1)
    if failed = 0 then 0 else 1
/-- An unobservable contract fails the run even when the kernel matches exactly (check 1 would be vacuous). -/
theorem vacuous_contract (c : Nat) (h : c ≤ 100) : parityExit true true true 0 c true = 1 := by
  simp [parityExit] <;> omega
/-- A large contract cost alone never fails the run: it is reported only. -/
theorem cost_not_counted (c : Nat) (h : 100 < c) : parityExit true true true 0 c true = 0 := by
  simp [parityExit] <;> omega
/-- The synthetic run measured here: kernel 0 ppm, contract 3080 ppm → exit 0. -/
theorem measured_run : parityExit true true true 0 3080 true = 0 := by decide
theorem io_error_is_two (u s : Bool) (k c : Nat) : parityExit true false u k c s = 2 := by simp [parityExit]
theorem skipped_is_zero (k c : Nat) (s : Bool) : parityExit true true false k c s = 0 := by simp [parityExit]

end U2120.ExpertParityTest

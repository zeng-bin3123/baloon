/-!
# MODULE: expert_parity_test
SOURCES: src/kernels/cpu/expert_parity.cpp
P2.S3's test of the CPU expert path on a real blob from the pack: the VNNI kernel against the scalar oracle fed
the SAME int8 activations (asserted ≤ 3e-3: only evaluation order differs), against the oracle fed exact f32
activations (the activation contract's cost, reported only), the contract asserted observable, and structural
checks that the blob decodes to live scales and that the next expert is different data.

## Source semantics
- Expert (layer, e) is blob number layer·512 + e of experts.bin; reading at the wrong stride lands on another
  plausible expert, which a self-consistent comparison cannot detect.
- Structural checks: more than half of the gate/up scales are non-zero and all are finite; more than 10 % of
  the bytes of the next blob differ.
- The fp16 scale is decoded by an independent transcription of the kernel's rule: ±0, Inf/NaN, normal
  (exponent rebias +112, mantissa ≪ 13), subnormal (normalized).
- rel_l1 = Σ|a−b| / max(Σ|a|, 1e-30), with the mean |ref| reported.
- Failures: structural, contract not observable (≤ 1e-4), kernel over 3e-3; the contract cost never fails.
- A CPU without the AVX-512 features is reported SKIPPED, not passed; bad arguments or an unreadable blob exit 2.

## Form template identifiers
blob index → `blobIndex`; f16_at → `f16Bits`; structural checks → `liveScales`/`nextDiffers`; verdict →
`Outcome`/`verdict`.
-/
set_option linter.unusedVariables false

namespace ExpertParityTest

-- § which blob

/-- The blob number of (layer, expert): the layer stride is 512 experts. -/
def blobIndex (layer e : Nat) : Nat := layer * 512 + e
/-- Distinct (layer, expert) pairs with expert < 512 read distinct blobs. -/
theorem blobIndex_inj (l e l' e' : Nat) (he : e < 512) (he' : e' < 512) (h : blobIndex l e = blobIndex l' e') :
    l = l' ∧ e = e' := by unfold blobIndex at h; omega
/-- The "next expert" is the following blob, never the same one. -/
theorem next_is_other (l e : Nat) : blobIndex l e + 1 ≠ blobIndex l e := by omega
/-- Byte offset of a blob in experts.bin. -/
def blobOffset (idx blob : Nat) : Nat := idx * blob
/-- Consecutive blobs are contiguous, so a seek to idx·BLOB reads exactly one expert. -/
theorem blobs_contiguous (idx blob : Nat) : blobOffset idx blob + blob = blobOffset (idx + 1) blob := by
  unfold blobOffset; rw [Nat.succ_mul]

/-- A SELF-CONSISTENT TEST CANNOT CATCH A WRONG OFFSET: if kernel and oracle both compute the same function of
the blob they read, they agree on every blob, the wrong one included. -/
theorem self_consistent_blind {B O : Type} (kernel oracle : B → O) (h : ∀ b, kernel b = oracle b) (b b' : B) :
    kernel b = oracle b ∧ kernel b' = oracle b' := ⟨h b, h b'⟩

-- § structural checks

/-- Live scales: more than half non-zero, all finite. -/
def liveScales (nonzero total : Nat) (finite : Bool) : Bool := decide (total / 2 < nonzero) && finite
/-- An all-zero scale plane (e.g. a read past the data) fails. -/
theorem zero_plane_fails (t : Nat) (f : Bool) : liveScales 0 t f = false := by simp [liveScales]
/-- A non-finite scale fails regardless of the count. -/
theorem nonfinite_fails (n t : Nat) : liveScales n t false = false := by simp [liveScales]
/-- The next blob differs: strictly more than 10 % of bytes (diff/total > 0.1). -/
def nextDiffers (diff total : Nat) : Bool := decide (total < diff * 10)
/-- Reading the same blob twice (a zero stride) shows 0 % different and fails. -/
theorem same_blob_fails (t : Nat) : nextDiffers 0 t = false := by simp [nextDiffers]
/-- Exactly 10 % is not enough. -/
theorem ten_percent_fails (t : Nat) : nextDiffers t (t * 10) = false := by simp [nextDiffers]

-- § fp16 decode

/-- The f32 bits of a non-subnormal fp16 (sign s, exponent field e, mantissa m), as f16_at transcribes it. -/
def f16Bits (s e m : Nat) : Nat :=
  if e = 0 ∧ m = 0 then s * 2^31
  else if e = 31 then s * 2^31 + 0x7F800000 + m * 2^13
  else s * 2^31 + (e + 112) * 2^23 + m * 2^13
/-- ±0 decodes to ±0.0: only the sign bit. -/
theorem decode_zero (s : Nat) : f16Bits s 0 0 = s * 2^31 := by simp [f16Bits]
/-- Inf/NaN keep their class: exponent field all ones in f32. -/
theorem decode_infnan (m : Nat) (hm : m < 1024) : f16Bits 0 31 m / 2^23 = 255 := by simp [f16Bits]; omega
/-- A normal fp16 rebias: f32 exponent e − 15 + 127 = e + 112. -/
theorem decode_normal (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) : f16Bits 0 e m / 2^23 = e + 112 := by
  simp [f16Bits]; split <;> (try split) <;> omega
/-- The mantissa is kept bit for bit (shifted by 13). -/
theorem decode_mantissa (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) : (f16Bits 0 e m % 2^23) / 2^13 = m := by
  simp [f16Bits]; split <;> (try split) <;> omega
/-- The structural check's transcription and the kernel's are the same rule (an independent copy of it). -/
theorem transcription_agrees (kernelRule : Nat → Nat → Nat → Nat) (h : kernelRule = f16Bits) (s e m : Nat) :
    kernelRule s e m = f16Bits s e m := by rw [h]

-- § tolerances

/-- The kernel check: VNNI vs scalar on the same int8 activations, rel ≤ 3e-3 (num/den ≤ 3/1000). -/
def kernelOk (num den : Nat) : Bool := decide (num * 1000 ≤ 3 * den)
/-- The contract is observable when the two oracle readings differ by more than 1e-4. -/
def contractVisible (num den : Nat) : Bool := decide (den < num * 10000)
/-- 3e-3 is loose enough for evaluation order but far below the contract's typical ~1 % cost: they are different
questions. -/
theorem tolerances_separate : 3 * 100 < 1 * 1000 := by decide
/-- Identical paths pass the kernel check. -/
theorem identical_ok (den : Nat) : kernelOk 0 den = true := by simp [kernelOk]
/-- A contract that makes no difference is not observable — check 1 would be vacuous — and fails. -/
theorem vacuous_contract (den : Nat) : contractVisible 0 den = false := by simp [contractVisible]

-- § the verdict

/-- A run's outcome. -/
inductive Outcome | passed | failed | skipped
deriving DecidableEq

/-- The verdict: SKIPPED without the CPU features; otherwise failed iff any counted check failed. The contract
cost (check 2) is reported and never counted. -/
def verdict (usable structural visible kernel : Bool) (contractCost : Nat) : Outcome :=
  if !usable then .skipped else if structural && visible && kernel then .passed else .failed
/-- A CPU without the kernel's features is SKIPPED, never passed. -/
theorem skip_not_pass (s v k : Bool) (c : Nat) : verdict false s v k c = .skipped := rfl
/-- Skipped is distinguishable from passed. -/
theorem skipped_ne_passed : Outcome.skipped ≠ Outcome.passed := by decide
/-- The contract's own cost, however large, does not change the verdict. -/
theorem cost_reported_only (u s v k : Bool) (c c' : Nat) : verdict u s v k c = verdict u s v k c' := rfl
/-- An unobservable contract fails the run even if the kernel agrees. -/
theorem invisible_fails (s k : Bool) (c : Nat) : verdict true s false k c = .failed := by
  simp [verdict]

/-- Exit code: 0 passed or skipped, 1 failed; argument and I/O errors exit 2 earlier. -/
def exitCode : Outcome → Nat
  | .passed => 0 | .skipped => 0 | .failed => 1
/-- A failure exits 1. -/
theorem failed_exits_one : exitCode .failed = 1 := rfl

end ExpertParityTest

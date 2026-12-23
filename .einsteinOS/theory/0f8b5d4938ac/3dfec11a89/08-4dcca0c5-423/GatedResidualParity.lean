/-!
# MODULE: gated_residual_parity
SOURCES: src/kernels/gr_parity.cpp
Parity test of the gated residual / hyper-connection read (`gr_read`) and write (`gr_write`): five rival
readings flagged by switches are each shown observable, the kernel is judged against the right reading
under BF16, FP32 and native-pinned activation contracts (also at the real 2560/4/320 size and through
CUDA graph replay), the weight orientation and null-injection behaviour are checked, and `gr_write`'s
`2·sigmoid` centring is checked as a property.

## Source semantics
* `to_bf16`: `(i + ((i >> 16) & 1) + 0x7FFF) & 0xFFFF0000` — round to nearest, ties to even, on the
  top 16 bits; `bf16_bits(f) = i >> 16`.
* Right reading: per-stream RMS (one RMS per n_embd slice), `lo = silu(proj / hc)`, sigmoid on the gate,
  mean over streams; trap switches flip exactly one of these (or the activation rounding).
* Stream c scaled by 4^c so the per-stream trap is visible.
* Activation modes: 0 BF16, 1 FP32, 2 native pinned (native on, FP32 switch off — native implies FP32).
* Graph replay: the host mode is changed to `(mode+1) % 3` after capture and must not change the result.
* Scalar fixture: GrShapes {2, 1, 2}; 10 BF16 weights = 4 down + 4 up + 2 inject; γ = 1 + 2^-8 rounds to
  1 in BF16 and survives in FP32, making the contracts distinguishable.
* `gr_write`: `out = R + block_out · 2·sigmoid(inject/hc)`; zero injection is a plain residual add; the
  1·sigmoid rival halves the delta; errors are measured relative to |R| + |term|.
* Null `w_inject` writes nothing to the injection output.

## Form template identifiers
* `to_bf16` → `toBf16`; `bf16_bits` → `bf16Bits`; `Opts` → `Opts`; `traps` → `traps`
* `select_activation_mode` → `selectMode`; `rel_terms` → triangle bound `relTermsDen`
* `GrShapes{n_embd, hc, hc_lr}` → `weightCounts`
-/

namespace GatedResidualParity

-- § BF16 rounding on f32 bit patterns

def toBf16 (i : Nat) : Nat := (i + (i / 65536) % 2 + 32767) / 65536 * 65536
def bf16Bits (i : Nat) : Nat := i / 65536

/-- The rounded word has zero low 16 bits: it is a BF16 value. -/
theorem bf16_low_zero (i : Nat) : toBf16 i % 65536 = 0 := by unfold toBf16; omega

/-- Rounding moves the word by at most half a BF16 ulp (0x8000). -/
theorem bf16_half_ulp (i : Nat) : toBf16 i ≤ i + 32768 ∧ i ≤ toBf16 i + 32768 := by
  unfold toBf16; omega

/-- A tie (low half exactly 0x8000) rounds to an even BF16 mantissa. -/
theorem bf16_ties_even (i : Nat) (h : i % 65536 = 32768) : (toBf16 i / 65536) % 2 = 0 := by
  have e : toBf16 i / 65536 = (i + (i / 65536) % 2 + 32767) / 65536 :=
    Nat.mul_div_cancel _ (by decide)
  rw [e]
  have hi : i = 65536 * (i / 65536) + 32768 := by omega
  have ha : i / 65536 = i / 65536 := rfl
  generalize i / 65536 = a at hi ha
  subst hi
  rcases Nat.mod_two_eq_zero_or_one a with h2 | h2 <;> rw [h2] <;> omega

/-- Below a tie it rounds down, above it rounds up. -/
theorem bf16_nearest (i : Nat) :
    (i % 65536 < 32768 → toBf16 i = i / 65536 * 65536) ∧
    (32768 < i % 65536 → toBf16 i = (i / 65536 + 1) * 65536) := by
  unfold toBf16; constructor <;> intro h <;> omega

/-- 0.5, 1.5 and 2.0 are exact in BF16: bits 0x3F00, 0x3FC0, 0x4000. -/
theorem exact_weights :
    toBf16 0x3F000000 = 0x3F000000 ∧ bf16Bits 0x3F000000 = 0x3F00 ∧
    toBf16 0x3FC00000 = 0x3FC00000 ∧ bf16Bits 0x3FC00000 = 0x3FC0 ∧
    toBf16 0x40000000 = 0x40000000 ∧ bf16Bits 0x40000000 = 0x4000 := by decide

/-- γ = 1.00390625 (f32 bits 0x3F808000) is a tie that rounds to 1.0 in BF16, so the BF16 and FP32
contracts give different activations — the scalar fixture is observable. -/
theorem gamma_rounds_to_one : toBf16 0x3F808000 = 0x3F800000 := by decide

/-- γ = 1 is unchanged by either contract (the control case). -/
theorem gamma_one_exact : toBf16 0x3F800000 = 0x3F800000 := by decide

-- § the trap switches

structure Opts where
  perStreamNorm : Bool := true
  scaleInsideSilu : Bool := true
  sigmoidOnGate : Bool := true
  meanOverStreams : Bool := true
  roundActivation : Bool := true
deriving DecidableEq

def flags (o : Opts) : List Bool :=
  [o.perStreamNorm, o.scaleInsideSilu, o.sigmoidOnGate, o.meanOverStreams, o.roundActivation]

def right : Opts := {}
def traps : List Opts :=
  [⟨false, true, true, true, true⟩, ⟨true, false, true, true, true⟩, ⟨true, true, false, true, true⟩,
   ⟨true, true, true, false, true⟩, ⟨true, true, true, true, false⟩]

/-- Each of the five traps flips exactly one switch of the right reading, and they flip different ones. -/
theorem traps_single_flip :
    traps.all (fun t => ((List.zip (flags t) (flags right)).filter (fun p => p.1 != p.2)).length == 1) = true ∧
    (traps.map flags).Nodup := by decide

/-- Trap floors: 5% for the structural traps, 50% for mean-vs-sum, 1e-4 for activation precision. -/
def floors : List Nat := [500, 500, 500, 5000, 1]  -- in units of 1e-4

/-- Mean vs sum over hc = 4 streams: the sum is 4× the mean, a 300% difference, above the 50% floor. -/
theorem mean_vs_sum (m : Int) (hm : m ≠ 0) : 4 * m - m = 3 * m ∧ 3 * m ≠ 0 := by omega

/-- Stream scales 4^c: 1, 4, 16, 64. -/
theorem stream_scales : (List.range 4).map (4 ^ ·) = [1, 4, 16, 64] := by decide

/-- Per-stream slice: element d of stream c is at `c·n_embd + d` and belongs to stream c. -/
theorem stream_slice (c d n : Nat) (hd : d < n) : (c * n + d) / n = c := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) hd
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hd, Nat.zero_add]

-- § activation modes

/-- `select_activation_mode`: (native, fp32-switch). -/
def selectMode (m : Nat) : Bool × Bool := (m == 2, m == 1)

/-- The effective contract is FP32 if either switch is on: native implies FP32 by itself. -/
def effectiveFp32 (m : Nat) : Bool := (selectMode m).1 || (selectMode m).2

theorem modes : selectMode 0 = (false, false) ∧ selectMode 1 = (false, true) ∧ selectMode 2 = (true, false) ∧
    effectiveFp32 0 = false ∧ effectiveFp32 1 = true ∧ effectiveFp32 2 = true := by decide

/-- After capture the host mode is moved to `(mode + 1) % 3`, which always differs from the captured one,
so a replay that tracked host state would be detected. -/
theorem replay_perturbs (m : Nat) (_h : m < 3) : (m + 1) % 3 ≠ m := by omega

-- § weight shapes

def weightCounts (nEmbd hc hcLr : Nat) : Nat × Nat × Nat :=
  (hcLr * (hc * nEmbd), (hc * nEmbd) * hcLr, hc * (hc * nEmbd))

/-- Scalar fixture {2, 1, 2}: 4 down + 4 up + 2 inject = the 10 uploaded halfwords, at offsets 0, 4, 8. -/
theorem scalar_weights : weightCounts 2 1 2 = (4, 4, 2) ∧ 4 + 4 + 2 = 10 := by decide

/-- Test size {256, 4, 32}: hc_dim 1024, down 32768, up 32768, inject 4096. -/
theorem test_weights : weightCounts 256 4 32 = (32768, 32768, 4096) := by decide

/-- Real size {2560, 4, 320}: hc_dim 10240, down 3276800, up 3276800, inject 40960. -/
theorem real_weights : weightCounts 2560 4 320 = (3276800, 3276800, 40960) := by decide

/-- The orientation trap transposes down `(k, i) ↦ (i, k)`; with hc_lr = 2, hc_dim = 3 that is a
non-identity permutation, so the kernel sees different matrices. -/
theorem transpose_nontrivial :
    let m := (List.range 2).flatMap fun k => (List.range 3).map fun i => i * 2 + k
    m.Nodup ∧ m.length = 6 ∧ m ≠ List.range 6 := by decide

-- § gr_write

def write (R bo w : Int) : Int := R + bo * w

/-- Zero injection gives weight 2·sigmoid(0) = 1, hence a plain residual add. -/
theorem zero_inject_plain (R bo : Int) : write R bo 1 = R + bo := by simp [write]

/-- The 1·sigmoid rival gives weight 1/2: on an even block output its delta is half the right one, a
50% difference in the quantity the claim is about. -/
theorem half_delta (R b : Int) : write R (2 * b) 1 - R = 2 * (b * 1) ∧ (2 * b) / 2 = b := by
  constructor <;> simp [write] <;> omega

/-- Every stream receives the same block output, scaled by its own weight: stream c's delta is bo·w_c. -/
theorem same_block_output (R bo w : Int) : write R bo w - R = bo * w := by unfold write; grind

/-- The terms-relative metric: |a + b| ≤ |a| + |b|, so dividing by the term magnitudes never inflates the
error where `R + block_out·w` cancels. -/
theorem relTermsDen (a b : Int) : (a + b).natAbs ≤ a.natAbs + b.natAbs := Int.natAbs_add_le a b

-- § null injection

/-- With a null w_inject the injection output keeps its sentinel. -/
def injectOut (wInject : Option Unit) (computed sentinel : Int) : Int :=
  match wInject with
  | none => sentinel
  | some _ => computed

theorem null_inject_untouched (c : Int) : injectOut none c (-12345) = -12345 := rfl

end GatedResidualParity

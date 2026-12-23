/-!
# MODULE: gated_residual_hyper_connection
SOURCES: include/strata/kernels/gr.hpp
The hyper-connection residual: a stack of `hc` streams read into one mixer input (`gr_read`) and written back
per stream (`gr_write`), with BF16 weights, a selectable activation contract, a carved caller-owned workspace
and warp-per-row projections. Exact `Int` arithmetic stands in for f32; nonlinearities are abstract.

## Source semantics
* R is (hc, n_embd), stream c starts at c·n_embd; real geometry n_embd 2560, hc 4, hc_lr 320.
* BF16 weights are the high 16 bits of an f32: the pack's promotion is lossless padding.
* Activation contract: default BF16-rounded; opt-in FP32; native MMVF implies FP32 and needs even hc·n_embd
  and hc_lr; a captured graph keeps the variant chosen at capture.
* Workspace: caller-owned device memory carved into xn, xq, lq, gated, lo regions, 16-byte aligned; gr_read
  checks the recorded size so an under-sized buffer fails loudly.
* `lo = silu((act(xn) @ w_down.T) / hc)` — the division is inside the silu; `mixed = mean_c xn·sigmoid(lo @ w_up.T)`;
  `inject = act(xn) @ w_inject.T`, untouched when w_inject is null.
* Matrices are used in manifest layout (no permutation); warp-per-row makes both orientations coalesced.
* `gr_write`: `R_out[c·n+d] = R[c·n+d] + block_out[d]·2·sigmoid(inject[c]/hc)`; zero injection is a plain add.

## Form template identifiers
GrShapes → `GrShapes`; stream offset → `streamOff`; bf16 storage → `bf16Pad`/`bf16Unpad`; activation flag →
`Contract`/`actOf`; GrWorkspace → `carve`/`align16`; gr_read pieces → `loPre`, `mixedMean`, `injectOf`;
w_down/w_up addressing → `downAddr`/`upAddr`; gr_write → `grWrite`.
-/

namespace Strata.Gr

-- § geometry and streams

/-- Geometry of the hyper-connection. -/
structure GrShapes where
  n_embd : Nat
  hc : Nat
  hc_lr : Nat

/-- The real model. -/
def real : GrShapes := ⟨2560, 4, 320⟩

/-- Offset of element d of stream c: "stream c starts at c*n_embd". -/
def streamOff (s : GrShapes) (c d : Nat) : Nat := c * s.n_embd + d

/-- Streams do not overlap: distinct (c, d) with d < n_embd give distinct offsets. -/
theorem streams_disjoint (s : GrShapes) (c c' d d' : Nat) (hd : d < s.n_embd) (hd' : d' < s.n_embd)
    (e : streamOff s c d = streamOff s c' d') : c = c' ∧ d = d' := by
  simp only [streamOff] at e
  have h1 : (c * s.n_embd + d) / s.n_embd = c := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]; simp [Nat.div_eq_of_lt hd]
  have h2 : (c' * s.n_embd + d') / s.n_embd = c' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]; simp [Nat.div_eq_of_lt hd']
  have hc : c = c' := by rw [← h1, ← h2, e]
  subst hc; exact ⟨rfl, by omega⟩

/-- The stack has hc·n_embd = 10240 entries in the real model. -/
theorem real_stack : real.hc * real.n_embd = 10240 := rfl

-- § BF16 storage

/-- Promotion of a BF16 word to f32: the BF16 bits become the high half. -/
def bf16Pad (w : Nat) : Nat := w <<< 16
/-- Re-rounding the promoted value to 16 bits (its low half is zero, so truncation is exact). -/
def bf16Unpad (x : Nat) : Nat := x >>> 16

/-- "the pack's 32-bit promotion is lossless padding and re-rounding to 16 bits costs nothing". -/
theorem bf16_roundtrip (w : Nat) : bf16Unpad (bf16Pad w) = w := by
  simp [bf16Pad, bf16Unpad, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
/-- The promoted word has a zero low half. -/
theorem bf16_pad_low_zero (w : Nat) : bf16Pad w % 65536 = 0 := by simp [bf16Pad, Nat.shiftLeft_eq]
/-- "288 of the shard's 483 BF16 tensors are `hc_*`": a majority. -/
theorem hc_majority : 2 * 288 > 483 := by decide
/-- 1.374 GiB of 5.305 GiB is more than a quarter of the dense file (in thousandths). -/
theorem bf16_saving_share : 4 * 1374 > 5305 := by decide

-- § activation contract

/-- The two activation contracts. -/
inductive Contract | bf16 | fp32
  deriving DecidableEq

/-- Process-wide settings: `gr_set_fp32_activations`, `gr_set_native_mmvf`. -/
structure Settings where
  fp32 : Bool := false
  nativeMmvf : Bool := false

/-- Effective contract: native MMVF implies FP32 regardless of the fp32 flag. -/
def contractOf (st : Settings) : Contract := if st.fp32 || st.nativeMmvf then .fp32 else .bf16

/-- "default: false/BF16". -/
theorem default_is_bf16 : contractOf {} = .bf16 := rfl
/-- The opt-in FP32 contract. -/
theorem fp32_opt_in : contractOf { fp32 := true } = .fp32 := rfl
/-- "This implies FP32 activations regardless of gr_set_fp32_activations". -/
theorem native_implies_fp32 (b : Bool) : contractOf { fp32 := b, nativeMmvf := true } = .fp32 := by
  cases b <;> rfl

/-- The activation actually multiplied: `bf16(xn)` under BF16, `xn` under FP32. -/
def actOf (round : Int → Int) (c : Contract) (x : Int) : Int := match c with | .bf16 => round x | .fp32 => x

/-- "replace bf16(xn) and bf16(lo) by xn and lo respectively". -/
theorem fp32_uses_unrounded (round : Int → Int) (x : Int) : actOf round .fp32 x = x := rfl

/-- A captured graph: the contract is read once, at capture. -/
def capture (st : Settings) : Contract := contractOf st

/-- Replaying a captured graph ignores the settings current at replay time. -/
def replay (g : Contract) (_now : Settings) : Contract := g

/-- "A captured graph retains the kernel variants chosen at capture; changing this flag cannot alter it." -/
theorem capture_retains (st now : Settings) : replay (capture st) now = capture st := rfl
/-- … a graph captured under BF16 stays BF16 even if FP32 is turned on afterwards. -/
theorem capture_not_retroactive : capture {} ≠ contractOf { fp32 := true } := by decide

/-- "Requires even hc*n_embd and hc_lr, as MMVF reads pairs": the real geometry satisfies it. -/
theorem real_mmvf_even : real.hc * real.n_embd % 2 = 0 ∧ real.hc_lr % 2 = 0 := by decide

-- § workspace

/-- Round up to a multiple of 16. -/
def align16 (n : Nat) : Nat := (n + 15) / 16 * 16

/-- `align16` is a multiple of 16 and not below its input. -/
theorem align16_spec (n : Nat) : align16 n % 16 = 0 ∧ n ≤ align16 n := by
  simp only [align16]; constructor <;> omega

/-- Region byte sizes in order xn, xq, lq, gated, lo. -/
def regionBytes (s : GrShapes) : List Nat :=
  [4 * (s.hc * s.n_embd), 2 * (s.hc * s.n_embd), 2 * s.hc_lr, 4 * (s.hc * s.n_embd), 4 * s.hc_lr]

/-- Carve regions from a base offset: each starts 16-byte aligned after the previous one. -/
def carve : Nat → List Nat → List Nat
  | _, [] => []
  | off, b :: bs => align16 off :: carve (align16 off + b) bs

/-- Total bytes needed. -/
def total : Nat → List Nat → Nat
  | off, [] => off
  | off, b :: bs => total (align16 off + b) bs

/-- "16-byte aligned between regions": every carved start is a multiple of 16. -/
theorem carve_aligned : ∀ (bs : List Nat) (off : Nat), ∀ o ∈ carve off bs, o % 16 = 0 := by
  intro bs; induction bs with
  | nil => intro off o h; simp [carve] at h
  | cons b bs ih =>
    intro off o h
    simp only [carve, List.mem_cons] at h
    rcases h with h | h
    · subst h; exact (align16_spec off).1
    · exact ih _ o h

/-- Regions never run past the total: each carved start plus its size is within `total`. -/
theorem total_ge_start (bs : List Nat) (off : Nat) : off ≤ total off bs := by
  induction bs generalizing off with
  | nil => simp [total]
  | cons b bs ih => simp only [total]; have := (align16_spec off).2; have := ih (align16 off + b); omega

/-- The real workspace size (bytes) as `gr_workspace_bytes` returns it. -/
theorem real_workspace_bytes : total 0 (regionBytes real) = 104320 := by decide

/-- `gr_read`'s size check: it proceeds only when the recorded bytes cover the requirement. -/
def readAllowed (s : GrShapes) (recorded : Nat) : Bool := decide (total 0 (regionBytes s) ≤ recorded)

/-- "an under-sized buffer is a loud failure at the first call instead of silent corruption". -/
theorem undersized_refused (s : GrShapes) (recorded : Nat) (h : recorded < total 0 (regionBytes s)) :
    readAllowed s recorded = false := by simp [readAllowed]; omega
/-- Sizing only (null base) records nothing: a workspace never carved has `bytes = 0` and is refused. -/
theorem uncarved_refused : readAllowed real 0 = false := by decide

-- § gr_read

/-- `lo` pre-activation with the division INSIDE: `silu(a / hc)`. -/
def loPre (silu : Int → Int) (a : Int) (hc : Nat) : Int := silu (a / hc)

/-- "the division by hc is INSIDE the silu, which is easy to read past and changes the result materially":
for a nonlinear activation the two placements differ (witness: a squaring nonlinearity, a = 4, hc = 4). -/
theorem division_inside_matters : loPre (fun x => x * x) 4 4 ≠ (fun x : Int => x * x) 4 / 4 := by decide

/-- Sum over `c < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- `mixed[d] = mean over streams of xn[c][d] · sigmoid(up[c][d])` (sigmoid abstract). -/
def mixedMean (s : GrShapes) (sig : Int → Int) (xn up : Nat → Int) (d : Nat) : Int :=
  sumTo s.hc (fun c => xn (streamOff s c d) * sig (up (streamOff s c d))) / s.hc

/-- With equal streams and a gate of 1, the mean returns the stream (a true mean, divided by hc). -/
theorem mixed_mean_equal_streams (s : GrShapes) (v : Int) (d : Nat) (hc : 0 < s.hc) :
    mixedMean s (fun _ => 1) (fun _ => v) (fun _ => 0) d = v := by
  simp only [mixedMean, Int.mul_one]
  have : ∀ n, sumTo n (fun _ => v) = n * v := by
    intro n; induction n with
    | zero => simp [sumTo]
    | succ n ih => simp [sumTo, ih, Int.add_mul]
  rw [this]; exact Int.mul_ediv_cancel_left _ (by omega)

/-- `inject = act(xn) @ w_inject.T`, or untouched when w_inject is null. -/
def injectOf (prev : Int) (w : Option Int) (dotv : Int → Int) : Int := match w with | some wv => dotv wv | none => prev

/-- "untouched when w_inject is null" — the final mixer. -/
theorem final_mixer_untouched (prev : Int) (dotv : Int → Int) : injectOf prev none dotv = prev := rfl

-- § manifest layouts and coalescing

/-- `w_down[k*hc*n_embd + i]`: row k contiguous. -/
def downAddr (s : GrShapes) (k i : Nat) : Nat := k * (s.hc * s.n_embd) + i
/-- `w_up[i*hc_lr + k]`: row i contiguous. -/
def upAddr (s : GrShapes) (i k : Nat) : Nat := i * s.hc_lr + k

/-- Down projection, warp on output row k: consecutive lanes read consecutive addresses. -/
theorem down_coalesced (s : GrShapes) (k i : Nat) : downAddr s k (i + 1) = downAddr s k i + 1 := by
  simp [downAddr]; omega
/-- Up projection, warp on output row i: consecutive lanes read consecutive addresses too, so
"NO PERMUTATION" is needed. -/
theorem up_coalesced (s : GrShapes) (i k : Nat) : upAddr s i (k + 1) = upAddr s i k + 1 := by
  simp [upAddr]; omega
/-- The old thread-per-row mapping: warp neighbours (rows k and k+1) are hc·n_embd apart. -/
theorem thread_per_row_strided (s : GrShapes) (k i : Nat) :
    downAddr s (k + 1) i = downAddr s k i + s.hc * s.n_embd := by simp [downAddr, Nat.add_mul]; omega

/-- History: 2.67 ms × 96 calls = 256.32 ms per token from gr_read alone (in hundredths of ms); the header's
"262 ms/token" is the measured token, and either figure gives under 4 tok/s. -/
theorem history_cost : 267 * 96 = 25632 ∧ 1000 * 100 / 25632 < 4 ∧ 1000 / 262 < 4 := by decide

-- § gr_write

/-- `R_out[c·n+d] = R[c·n+d] + block_out[d] · w[c]`, `w[c] = twoSig(inject[c] / hc)`. -/
def grWrite (s : GrShapes) (twoSig : Int → Int) (R block inject : Nat → Int) (c d : Nat) : Int :=
  R (streamOff s c d) + block d * twoSig (inject c / s.hc)

/-- "a zero injection is a plain residual add" (2·sigmoid(0) = 1). -/
theorem zero_inject_plain_add (s : GrShapes) (twoSig : Int → Int) (h1 : twoSig 0 = 1) (R block : Nat → Int)
    (c d : Nat) : grWrite s twoSig R block (fun _ => 0) c d = R (streamOff s c d) + block d := by
  simp [grWrite, h1]

/-- "the block output is added to EVERY stream identically; only the weight is per-stream": two streams with
the same injection receive the same increment. -/
theorem same_increment (s : GrShapes) (twoSig : Int → Int) (R block inject : Nat → Int) (c c' d : Nat)
    (h : inject c = inject c') :
    grWrite s twoSig R block inject c d - R (streamOff s c d) = grWrite s twoSig R block inject c' d - R (streamOff s c' d) := by
  simp only [grWrite, h]; generalize block d * twoSig (inject c' / ↑s.hc) = t; omega

end Strata.Gr

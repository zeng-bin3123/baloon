/-!
# MODULE: ple_block
SOURCES: include/strata/kernels/ple.hpp
The PLE block's GPU half (`build_ple`): grouped-norm key/query, value projection, signed-square-root sigmoid
gate, gated value, grouped-norm conv input over a dilated causal history, and the residual update; plus the
weight/history layouts, the caller-owned capture-safe workspace, the output aliasing rules and the history advance.
Exact `Int` arithmetic stands in for f32; norms, sigmoid, sqrt and SiLU are abstract where only their role matters.

## Source semantics
* `gate[c] = sigmoid(sign(s)·sqrt(max(|s|, 1e-6)))`, `s[c] = Σ_d key[c]·query[c] / sqrt(n_embd)`; value is
  broadcast over the hc streams; `normalized = grouped_norm(gated)` — NOT `gated` — is the conv input.
* `conv[c] = Σ_k kW[k][c]·padded[hist + t − (kern−1−k)·dil][c]`; `out = hidden + gated + silu(conv)`.
* `ple_conv1d.weight` is GGML-native `k + 4·c` (the reference's `k·10240 + c` is its transpose).
* `hist_rows` is row-fastest `hist[row + NG_HIST·channel]`; the block never writes it (pure function);
  `ple_history_advance` shifts each channel by one row and appends the new normalized row last.
* Workspace is caller-owned (the block is captured): five hc_dim buffers, one n_embd, one hc, plus the Q8 image
  and the BF16 embedding copy. Outputs must be disjoint from the scratch; `result` may alias `hidden`.
* Native flags default off; a native Q2_0 key needs type 42 and `native_q8_1_bytes(2560)` scratch; a BF16 key
  replaces both key paths; norm weights carry no (1+w) folding.

## Form template identifiers
signed-sqrt gate → `gateArg`; s[c] → `score`; gated → `gatedVal`; conv → `convIdx`/`convOut`; ple_conv1d layout →
`convW`/`convWRef`; hist_rows layout → `histOff`; ple_history_advance → `histAdvance`; ple_block_scratch_bytes →
`scratchBytes`; PleOut disjointness → `outputsOk`; key path selection → `keyPath`.
-/

namespace Strata.Ple

def N_EMBD : Nat := 2560
def HC : Nat := 4
def HC_DIM : Nat := 10240
def KERN : Nat := 4
def HIST : Nat := 9
def DIL : Nat := 3

-- § gate

/-- Sign of an integer: −1, 0 or 1. -/
def sgn (s : Int) : Int := if 0 < s then 1 else if s < 0 then -1 else 0

/-- `sign(s) * sqrt(max(|s|, eps))`, sqrt abstract. -/
def gateArg (sqrtF : Int → Int) (eps s : Int) : Int := sgn s * sqrtF (max s.natAbs eps)

/-- "signed square root": a negative score gives a nonpositive argument when sqrt is nonnegative. -/
theorem gate_sign_neg (sqrtF : Int → Int) (eps s : Int) (hs : s < 0) (hq : 0 ≤ sqrtF (max s.natAbs eps)) :
    gateArg sqrtF eps s ≤ 0 := by
  simp only [gateArg, sgn, show ¬ (0 < s) by omega, hs, ite_true, ite_false]; omega
/-- A positive score gives a nonnegative argument. -/
theorem gate_sign_pos (sqrtF : Int → Int) (eps s : Int) (hs : 0 < s) (hq : 0 ≤ sqrtF (max s.natAbs eps)) :
    0 ≤ gateArg sqrtF eps s := by simp only [gateArg, sgn, hs, ite_true]; omega
/-- A zero score gives argument 0, hence gate sigmoid(0). -/
theorem gate_zero (sqrtF : Int → Int) (eps : Int) : gateArg sqrtF eps 0 = 0 := by simp [gateArg, sgn]
/-- The `max(|s|, 1e-6)` floor: below the floor the root is taken of eps. -/
theorem gate_floor (sqrtF : Int → Int) (eps s : Int) (h : (s.natAbs : Int) ≤ eps) (hs : 0 < s) :
    gateArg sqrtF eps s = sqrtF eps := by simp [gateArg, sgn, hs, Int.max_eq_right h]

/-- Sum over `d < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- Congruence of `sumTo`. -/
theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- `s[c] = Σ_d key[c][d]·query[c][d] / sqrt(n_embd)` with the root abstract (`rootN`). -/
def score (key query : Nat → Int) (rootN : Int) (c : Nat) : Int :=
  sumTo N_EMBD (fun d => key (c * N_EMBD + d) * query (c * N_EMBD + d)) / rootN

/-- One score per stream: streams are separate slices of the hc_dim vectors. -/
theorem score_per_stream (k q k' q' : Nat → Int) (r : Int) (c : Nat)
    (h : ∀ d, d < N_EMBD → k (c * N_EMBD + d) * q (c * N_EMBD + d) = k' (c * N_EMBD + d) * q' (c * N_EMBD + d)) :
    score k q r c = score k' q' r c := by
  unfold score
  rw [sumTo_congr N_EMBD _ _ h]

/-- `gated[c][d] = value[d] · gate[c]`: value broadcast over the hc streams. -/
def gatedVal (value gate : Nat → Int) (c d : Nat) : Int := value d * gate c

/-- The same value row feeds every stream; only the gate is per-stream. -/
theorem value_broadcast (v g : Nat → Int) (c c' d : Nat) (h : g c = g c') : gatedVal v g c d = gatedVal v g c' d := by
  simp [gatedVal, h]

-- § conv over the normalized history

/-- Index into `padded = [hist rows | this chunk's normalized rows]` read by tap k for token t. -/
def convIdx (t k : Nat) : Nat := HIST + t - (KERN - 1 - k) * DIL

/-- "(PLE_CONV_KERNEL - 1) * dil = NG_HIST": the oldest tap of token 0 reaches exactly the first history row. -/
theorem oldest_tap_first_row : convIdx 0 0 = 0 := rfl
/-- The last tap reads the current token's own normalized row. -/
theorem last_tap_current (t : Nat) : convIdx t (KERN - 1) = HIST + t := by simp [convIdx]
/-- Taps are `dil = 3` rows apart (one n-gram stride). -/
theorem taps_dilated (t : Nat) : convIdx t 1 = convIdx t 0 + DIL ∧ convIdx t 2 = convIdx t 1 + DIL := by
  simp [convIdx, KERN, DIL, HIST]; omega

/-- `conv[c] = Σ_k kW[k][c] · padded[convIdx t k][c]` over the normalized rows. -/
def convOut (kW : Nat → Nat → Int) (padded : Nat → Nat → Int) (t c : Nat) : Int :=
  sumTo KERN (fun k => kW k c * padded (convIdx t k) c)

/-- `out = hidden + gated + silu(conv)`. -/
def outRow (siluF : Int → Int) (hidden gated conv : Int) : Int := hidden + gated + siluF conv

/-- "`normalized` IS THE CONV INPUT": feeding the raw gated values instead changes the conv whenever the norm
is not the identity (witness: a norm that halves). -/
theorem conv_input_is_normalized :
    convOut (fun _ _ => 1) (fun _ _ => 2 / 2) 0 0 ≠ convOut (fun _ _ => 1) (fun _ _ => 2) 0 0 := by decide

/-- The residual update adds both the gated value and silu(conv). -/
theorem out_three_terms (siluF : Int → Int) (h g c : Int) (hs : siluF c = 0) : outRow siluF h g c = h + g := by
  simp [outRow, hs]

-- § layouts

/-- GGML-native conv weight address `k + 4·c`. -/
def convW (k c : Nat) : Nat := k + KERN * c
/-- The reference's numpy (4, 10240) address `k·10240 + c`. -/
def convWRef (k c : Nat) : Nat := k * HC_DIM + c

/-- "They are transposes": same set of (k, c), different addresses. -/
theorem conv_layouts_transposed : convW 1 0 = 1 ∧ convWRef 1 0 = 10240 ∧ convW 0 1 = 4 ∧ convWRef 0 1 = 1 := by decide
/-- In the GGML layout one channel's 4 taps are contiguous. -/
theorem conv_taps_contiguous (k c : Nat) : convW (k + 1) c = convW k c + 1 := by simp [convW]; omega

/-- `hist_rows[row + NG_HIST*channel]`: row fastest. -/
def histOff (row ch : Nat) : Nat := row + HIST * ch

/-- "ne0 = the history row varies fastest". -/
theorem hist_row_fastest (r c : Nat) : histOff (r + 1) c = histOff r c + 1 := by simp [histOff]; omega
/-- The transposed reading (channel fastest) addresses a different element. -/
theorem hist_transposed_differs : histOff 1 0 ≠ 0 + HC_DIM * 1 := by decide

-- § history advance

/-- `hist[r,c] = old[r+1,c]` for r < NG_HIST−1, `hist[NG_HIST−1, c] = normalized[c]`. -/
def histAdvance (old : Nat → Int) (normalized : Nat → Int) : Nat → Int := fun i =>
  let r := i % HIST; let c := i / HIST
  if r + 1 < HIST then old (histOff (r + 1) c) else normalized c

/-- The new token lands in the last row of its channel. -/
theorem advance_appends (old nz : Nat → Int) (c : Nat) : histAdvance old nz (histOff (HIST - 1) c) = nz c := by
  have e1 : histOff (HIST - 1) c % HIST = HIST - 1 := by simp only [histOff, HIST]; omega
  have e2 : histOff (HIST - 1) c / HIST = c := by simp only [histOff, HIST]; omega
  simp only [histAdvance, e1, e2]
  simp [HIST]
/-- Older rows shift down by one. -/
theorem advance_shifts (old nz : Nat → Int) (r c : Nat) (h : r + 1 < HIST) :
    histAdvance old nz (histOff r c) = old (histOff (r + 1) c) := by
  have e1 : histOff r c % HIST = r := by simp only [histOff, HIST] at *; omega
  have e2 : histOff r c / HIST = c := by simp only [histOff, HIST] at *; omega
  simp only [histAdvance, e1, e2, h, ite_true]
/-- "One thread owns each channel": channel c's new row depends only on channel c's old rows. -/
theorem advance_channel_local (old old' nz : Nat → Int) (c r : Nat) (hr : r < HIST)
    (h : ∀ r', r' < HIST → old (histOff r' c) = old' (histOff r' c)) :
    histAdvance old nz (histOff r c) = histAdvance old' nz (histOff r c) := by
  by_cases hl : r + 1 < HIST
  · rw [advance_shifts _ _ _ _ hl, advance_shifts _ _ _ _ hl, h _ hl]
  · have : r = HIST - 1 := by omega
    subst this; rw [advance_appends, advance_appends]

/-- The block itself is a pure function of its inputs: the history passed in is returned unchanged. -/
def blockHist (hist : Nat → Int) : Nat → Int := hist
/-- "The block does NOT write back to the history". -/
theorem block_pure (h : Nat → Int) : blockHist h = h := rfl

-- § workspace and outputs

/-- `ple_block_scratch_bytes`: five hc_dim, one n_embd and one hc f32 buffer, plus the Q8 image and BF16 copy. -/
def scratchBytes (q8Bytes bf16Bytes : Nat) : Nat := 4 * (5 * HC_DIM + N_EMBD + HC) + q8Bytes + bf16Bytes

/-- The f32 part of the workspace is 215,056 bytes. -/
theorem scratch_f32_part : scratchBytes 0 0 = 215056 := rfl
/-- The BF16 embedding copy is 2 bytes per n_embd element. -/
theorem scratch_with_bf16 (q8 : Nat) : scratchBytes q8 (2 * N_EMBD) = 215056 + q8 + 5120 := by
  simp [scratchBytes, N_EMBD, HC_DIM, HC]

/-- Byte interval [a, a+n). -/
structure Region where
  base : Nat
  len : Nat

/-- Two regions are disjoint. -/
def disjoint (a b : Region) : Prop := a.base + a.len ≤ b.base ∨ b.base + b.len ≤ a.base

instance (a b : Region) : Decidable (disjoint a b) := by unfold disjoint; infer_instance

/-- Launch precondition: every nonnull output is disjoint from the scratch region (`result` may alias hidden). -/
def outputsOk (scratch : Region) (outs : List Region) : Bool := outs.all (fun o => decide (disjoint o scratch))

/-- "The block rejects scratch/output overlap before launching any work". -/
theorem overlap_rejected (s o : Region) (rest : List Region) (h : ¬ disjoint o s) : outputsOk s (o :: rest) = false := by
  simp [outputsOk, h]
/-- "result may alias hidden": hidden is an input and does not enter the check. -/
theorem result_alias_hidden_ok (s r : Region) (hr : disjoint r s) : outputsOk s [r] = true := by simp [outputsOk, hr]

-- § weights and flags

/-- Feature flags, all default false. -/
structure PleFlags where
  nativeBf16 : Bool := false
  nativePostops : Bool := false

/-- "default false" for both opt-ins. -/
theorem flags_default : ({} : PleFlags).nativeBf16 = false ∧ ({} : PleFlags).nativePostops = false := by decide

/-- Which key projection runs. -/
inductive KeyPath | bf16 | nativeQ2_0 | canonicalS2 deriving DecidableEq

/-- "when set it replaces both key paths above"; native data requires type 42. -/
def keyPath (hasBf16 hasNative : Bool) (nativeType : Int) : Option KeyPath :=
  if hasBf16 then some .bf16
  else if hasNative then (if nativeType = 42 then some .nativeQ2_0 else none)
  else some .canonicalS2

/-- The BF16 key wins over both other paths. -/
theorem bf16_key_wins (n : Bool) (t : Int) : keyPath true n t = some .bf16 := rfl
/-- "Nonnull data requires type 42". -/
theorem native_requires_42 : keyPath false true 13 = none ∧ keyPath false true 42 = some .nativeQ2_0 := by decide
/-- "Null data preserves the canonical key projection". -/
theorem null_native_canonical (t : Int) : keyPath false false t = some .canonicalS2 := rfl
/-- The native key scratch is `native_q8_1_bytes(2560)` = 2560/32·36 bytes. -/
theorem native_key_scratch : N_EMBD / 32 * 36 = 2880 := rfl

/-- Canonical S2 key sizes: codes hc_dim·(n_embd/4) bytes, scales hc_dim·(n_embd/64) floats (group 64). -/
theorem key_plane_sizes : HC_DIM * (N_EMBD / 4) = 6553600 ∧ HC_DIM * (N_EMBD / 64) = 409600 := by decide
/-- "the LOADER widens them once": f32 scales read 2× the bytes of the fp16 ones per kernel pass. -/
theorem widened_scales_bytes : 4 * (HC_DIM * (N_EMBD / 64)) = 2 * (2 * (HC_DIM * (N_EMBD / 64))) := by decide

/-- Norm application without folding: `y = x̂ · w`. -/
def normApply (xhat w : Int) : Int := xhat * w
/-- "NO (1+w) folding": differs from `x̂·(1+w)` for every nonzero x̂. -/
theorem no_fold (x w : Int) (hx : x ≠ 0) : normApply x w ≠ x * (1 + w) := by
  simp only [normApply, Int.mul_add, Int.mul_one]; omega

end Strata.Ple

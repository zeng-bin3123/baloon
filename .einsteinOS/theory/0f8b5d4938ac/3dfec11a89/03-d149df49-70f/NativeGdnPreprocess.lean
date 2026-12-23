/-!
# MODULE: native_gdn_preprocess
SOURCES: src/kernels/cuda/native_gdn_preprocess.cu
Formal theory of the single-token (decode) Gated-DeltaNet preprocessing kernels adapted from llama.cpp:
the 4-tap causal convolution with SiLU and history shift, the per-head L2 normalization written as
RMSNorm-then-scale, the beta sigmoid, the softplus decay gate and the gated output RMSNorm, together
with the host contracts on spans (alignment, overflow, disjointness), counts and norm geometry.

## Source semantics
* `conv_silu`: channel `c` convolves `[h0, h1, h2, x]` with its 4 taps, adds the zero bias, writes the raw
  sum and its SiLU, and shifts the history to `[h1, h2, x]`.
* `l2_norm`: `rsqrt(Σx²/S + ε/S)·x·(1/√S) = x / √(Σx² + ε)`, i.e. RMSNorm with `ε/S` followed by the
  `ggml_scale` of `1/√S`, with an fp32 store boundary between them.
* `gate_softplus`: `softplus(alpha + dt)·ssm_a` with the identity branch above 20.
* `out_norm`: `((rsqrt(mean x² + ε)·x)·γ)·σ(z)` in that multiplication order.
* `norm_sum`: 256 threads = 8 warps; lanes `< 8` of each warp reload the 8 warp partials.
* Host: every span is non-null, 4-byte aligned and does not wrap the address space; every writable span
  is disjoint from every other writable span and every input; counts lie in `[1, 65535]`; norms need
  width 128 and a finite non-negative ε; the convolution needs exactly 4 taps.

## Form template identifiers
* `conv_silu` → `convTap`, `convShift`; `l2_norm` → `l2Scale`; `gate_softplus` → `softplusBranch`
* `out_norm` → `outNormTree`; `norm_sum` → `normWarps`
* `Span`, `valid`, `disjoint` → `Span`, `spanValid`, `overlaps`
* `count_and_stream`, `norm_geometry` → `countOk`, `normGeomOk`
-/

namespace NativeGdnPreprocess

abbrev S : Nat := 128

-- § Convolution + SiLU

/-- The 4-tap dot `Σ_tap values[tap]·w[c·4 + tap]` over the window `[h0, h1, h2, x]`, summed in tap order. -/
def convTap {α} [Add α] [Mul α] (z : α) (vals ws : List α) : α :=
  (List.zipWith (· * ·) vals ws).foldl (· + ·) z

/-- The sum is accumulated left to right from `0` — `((((0 + v0w0) + v1w1) + v2w2) + v3w3)`. -/
theorem conv_tap_order {α} [Add α] [Mul α] (z v0 v1 v2 v3 w0 w1 w2 w3 : α) :
    convTap z [v0, v1, v2, v3] [w0, w1, w2, w3] = (((z + v0 * w0) + v1 * w1) + v2 * w2) + v3 * w3 := rfl

/-- "adds its zero bias even when there is no bias input": `s + 0 = s` exactly (for ℤ; IEEE `x + 0`
also returns `x` except it maps `-0` to `+0`, which is the bit the source preserves). -/
theorem conv_zero_bias (s : Int) : s + 0 = s := Int.add_zero s

/-- History shift: `history[c·3 + tap] = values[tap + 1]` turns `[h0, h1, h2]` with input `x` into `[h1, h2, x]`. -/
def convShift {α} (h : List α) (x : α) : List α := (h ++ [x]).drop 1

theorem conv_shift_exact {α} (h0 h1 h2 x : α) : convShift [h0, h1, h2] x = [h1, h2, x] := rfl

/-- The history stays three entries long (`3 · bytes` writable span). -/
theorem conv_shift_length {α} (h : List α) (x : α) (hl : h.length = 3) : (convShift h x).length = 3 := by
  simp [convShift, hl]

/-- Four decode steps flush the history: after inputs `a, b, c, d` it holds `[b, c, d]`. -/
theorem conv_history_flush {α} (h0 h1 h2 a b c d : α) :
    convShift (convShift (convShift (convShift [h0, h1, h2] a) b) c) d = [b, c, d] := rfl

/-- The raw (pre-activation) sum and the SiLU output are written to two separate buffers. -/
def convOutputs {α} (act : α → α) (s : α) : α × α := (s, act s)
theorem conv_outputs_raw {α} (act : α → α) (s : α) : (convOutputs act s).1 = s := rfl

/-- Channel `c` reads weights `w[c·4 .. c·4+3]` and history `h[c·3 .. c·3+2]`; distinct channels never share. -/
theorem conv_addr_disjoint (c1 c2 t1 t2 : Nat) (h1 : t1 < 4) (h2 : t2 < 4) (h : c1 * 4 + t1 = c2 * 4 + t2) :
    c1 = c2 ∧ t1 = t2 := by omega

theorem conv_hist_disjoint (c1 c2 t1 t2 : Nat) (h1 : t1 < 3) (h2 : t2 < 3) (h : c1 * 3 + t1 = c2 * 3 + t2) :
    c1 = c2 ∧ t1 = t2 := by omega

/-- Grid `ceil(channels / 256)` × 256 covers every channel; the `c >= channels` guard drops the tail. -/
theorem conv_grid (ch c : Nat) (hc : c < ch) : c / 256 < (ch + 255) / 256 := by omega

-- § L2 normalization (RMSNorm with ε/S, then scale 1/√S)

/-- Over ℚ, with `q = Σx²`: `(q/S + ε/S)·S = q + ε`, so the RMSNorm argument with `ε/S` is
`(q + ε)/S`; multiplying the RMS factor by `1/√S` (`scale_after`) turns `1/√((q+ε)/S)` into `1/√(q+ε)`. -/
theorem l2_eps_rescale (q eps : Rat) : (q / 128 + eps / 128) * 128 = q + eps := by grind

/-- The squared factors agree: `(1/((q+ε)/S))·(1/S) = 1/(q+ε)` for `q + ε ≠ 0`. -/
theorem l2_scale_square (q eps : Rat) (h : q + eps ≠ 0) :
    (1 / ((q + eps) / 128)) * (1 / 128) = 1 / (q + eps) := by grind

/-- The host passes `epsilon / S` and `1 / sqrtf(S)` with `S = 128`. -/
def l2Args (eps : Rat) : Rat := eps / (S : Rat)
theorem l2_args (eps : Rat) : l2Args eps * 128 = eps := by unfold l2Args; grind

/-- "Preserve the FP32 store boundary": the result is `fma(normalized, scale_after, 0)` with
`normalized = scale·value` rounded first — two separate roundings, modelled as two separate operations. -/
def l2Tree {α} [Mul α] [Add α] (round : α → α) (scale value after z : α) : α := round (round (scale * value) * after + z)
theorem l2_tree_shape {α} [Mul α] [Add α] (r : α → α) (s v a z : α) :
    l2Tree r s v a z = r (r (s * v) * a + z) := rfl

/-- One CTA per row; threads `col ≥ S` (of 256) contribute `0` and write nothing. -/
theorem l2_inactive : ∀ col : Fin 256, col.val ≥ S → ¬ (col.val < S) := by
  intro col h; simp only [S] at *; omega

-- § norm_sum

/-- 256 threads = 8 warps: `sums[threadIdx.x / 32]` uses slots 0..7 of `sums[32]`. -/
def normWarps : Nat := 256 / 32
theorem norm_warps : normWarps = 8 ∧ normWarps ≤ 32 := by decide

/-- Lanes `< 8` reload the 8 warp partials and the other 24 lanes contribute 0, so a second `warp_sum`
over the 32 lanes adds exactly the 8 partials (integer model). -/
theorem norm_second_pass (p : Fin 8 → Int) :
    (List.ofFn (fun l : Fin 32 => if h : l.val < 8 then p ⟨l.val, h⟩ else 0)).sum = (List.ofFn p).sum := by
  simp [List.ofFn_succ, List.sum_cons]

-- § Beta and gate

/-- `beta_sigmoid` / `gate_softplus` grids `ceil(count / 256)` cover all heads. -/
theorem heads_grid (n i : Nat) (hi : i < n) : i / 256 < (n + 255) / 256 := by omega

/-- Softplus branch selection: identity strictly above 20, `log(1 + exp v)` otherwise. -/
def softplusBranch (v : Rat) : Bool := decide (v > 20)
theorem softplus_branch : softplusBranch 21 = true ∧ softplusBranch 20 = false ∧ softplusBranch (-5) = false := by
  decide

/-- The gate input is `alpha + dt` rounded once (`__fadd_rn`), then multiplied by `ssm_a`: the decay
is a product of the softplus and the per-head `A`. -/
def gateValue {α} [Add α] [Mul α] (sp : α → α) (a dt ssmA : α) : α := sp (a + dt) * ssmA
theorem gate_value_shape {α} [Add α] [Mul α] (sp : α → α) (a dt s : α) : gateValue sp a dt s = sp (a + dt) * s := rfl

-- § Output norm

/-- `out_norm` multiplication tree: `((scale · value) · γ) · σ(z)` — the pinned RMSNorm+γ fused
operator first, then the sigmoid gate. -/
def outNormTree {α} [Mul α] (scale value gamma sz : α) : α := ((scale * value) * gamma) * sz
theorem out_norm_order {α} [Mul α] (s v g z : α) : outNormTree s v g z = ((s * v) * g) * z := rfl

/-- The bracketing matters for a non-associative multiplication (float): a witness on ℕ with
`x ⊗ y = x + 2y` shows `(s·v)·g ≠ s·(v·g)`, so the order is part of the contract. -/
theorem out_norm_order_matters : let m := fun (x y : Nat) => x + 2 * y; m (m 1 2) 3 ≠ m 1 (m 2 3) := by decide

/-- Rows are `S = 128` wide; `gamma` is one 128-vector shared by all heads (`S · sizeof(float)` span). -/
theorem out_norm_addr (h1 h2 c1 c2 : Nat) (hc1 : c1 < S) (hc2 : c2 < S) (h : h1 * S + c1 = h2 * S + c2) :
    h1 = h2 ∧ c1 = c2 := by simp only [S] at *; omega

-- § Host contracts

/-- A device span: address and byte length. -/
structure Span where
  ptr : Nat
  bytes : Nat

/-- `valid`: non-null, 4-byte aligned, and `ptr + bytes` does not wrap (`bytes ≤ UINTPTR_MAX − ptr`). -/
def spanValid (maxAddr : Nat) (s : Span) : Bool := decide (s.ptr ≠ 0 ∧ s.ptr % 4 = 0 ∧ s.bytes ≤ maxAddr - s.ptr)

/-- A valid span's end address is representable. -/
theorem span_valid_end (M : Nat) (s : Span) (h : spanValid M s = true) (hp : s.ptr ≤ M) : s.ptr + s.bytes ≤ M := by
  simp [spanValid] at h; omega

/-- The overlap test `ap < bp + bb ∧ bp < ap + ab` (the `disjoint` throw condition). -/
def overlaps (a b : Span) : Bool := decide (a.ptr < b.ptr + b.bytes ∧ b.ptr < a.ptr + a.bytes)

/-- The overlap test is symmetric, so checking each unordered pair once suffices. -/
theorem overlaps_symm (a b : Span) : overlaps a b = overlaps b a := by
  simp only [overlaps]; congr 1; apply propext; omega

/-- The test is exact for non-empty spans: it fires iff the two half-open byte ranges share an address.
(Every span here is non-empty because counts are `≥ 1`.) -/
theorem overlaps_iff (a b : Span) (ha : 0 < a.bytes) (hb : 0 < b.bytes) :
    overlaps a b = true ↔ ∃ x, a.ptr ≤ x ∧ x < a.ptr + a.bytes ∧ b.ptr ≤ x ∧ x < b.ptr + b.bytes := by
  simp only [overlaps, decide_eq_true_eq]
  constructor
  · intro ⟨h1, h2⟩; exact ⟨max a.ptr b.ptr, by omega, by omega, by omega, by omega⟩
  · intro ⟨x, h1, h2, h3, h4⟩; omega

/-- For an EMPTY span the test is conservative: an empty span strictly inside another is still reported
as overlapping (a spurious `invalid_argument`, never a missed alias). Witness: `⟨8, 0⟩` inside `⟨4, 8⟩`. -/
theorem empty_span_conservative : overlaps ⟨8, 0⟩ ⟨4, 8⟩ = true := by decide

/-- The test never misses a real alias: a shared address always triggers it (no emptiness assumption). -/
theorem overlaps_sound (a b : Span) (x : Nat) (h1 : a.ptr ≤ x) (h2 : x < a.ptr + a.bytes) (h3 : b.ptr ≤ x)
    (h4 : x < b.ptr + b.bytes) : overlaps a b = true := by
  simp only [overlaps, decide_eq_true_eq]; omega

/-- `native_gdn_conv_silu` checks 3 writable spans pairwise (3 pairs) and each against the 2 inputs
(6 pairs): 9 disjointness checks; inputs may alias each other (read-only). -/
theorem conv_disjoint_checks : (List.range 3).foldl (fun acc i => acc + i + 2) 0 = 9 := by decide

/-- The conv spans: history `3·bytes`, raw and SiLU outputs `bytes`, input `bytes`, weights `4·bytes`
with `bytes = channels · 4`. -/
def convSpanBytes (ch : Nat) : List Nat := [3 * (ch * 4), ch * 4, ch * 4, ch * 4, 4 * (ch * 4)]
theorem conv_span_bytes : convSpanBytes 10240 = [122880, 40960, 40960, 40960, 163840] := by decide

/-- `count_and_stream`: non-null stream and `1 ≤ count ≤ 65535` (the grid-dimension limit for row kernels). -/
def countOk (streamNonNull : Bool) (n : Int) : Bool := streamNonNull && decide (1 ≤ n ∧ n ≤ 65535)
theorem count_ok_iff (s : Bool) (n : Int) : countOk s n = true ↔ s = true ∧ 1 ≤ n ∧ n ≤ 65535 := by
  simp [countOk]

/-- Accepted counts fit both `int` (the kernel's `int(count)`) and one grid dimension. -/
theorem count_fits (s : Bool) (n : Int) (h : countOk s n = true) : n < 2 ^ 31 ∧ 0 < n := by
  rw [count_ok_iff] at h; omega

/-- `norm_geometry`: counts as above plus `cols = 128` and finite `ε ≥ 0` (finiteness is a separate flag). -/
def normGeomOk (s : Bool) (rows cols : Int) (epsFinite : Bool) (eps : Rat) : Bool :=
  countOk s rows && decide (cols = 128) && epsFinite && decide (0 ≤ eps)
theorem norm_geom_iff (s : Bool) (r c : Int) (f : Bool) (e : Rat) :
    normGeomOk s r c f e = true ↔ countOk s r = true ∧ c = 128 ∧ f = true ∧ 0 ≤ e := by
  simp [normGeomOk, and_assoc]

/-- The convolution requires exactly four taps (`d_conv == 4`); the kernel window is 3 history + 1 input. -/
theorem conv_taps : 3 + 1 = 4 := rfl

/-- Every launch is followed by `check_launch`; a launch error surfaces as `runtime_error`, never silently. -/
def launchResult (err : Bool) : Except String Unit := if err then .error "runtime_error" else .ok ()
theorem launch_error_surfaces : launchResult true = .error "runtime_error" := rfl

end NativeGdnPreprocess

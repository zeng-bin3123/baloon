/-!
# MODULE: fused_gated_delta_net
SOURCES: src/kernels/cuda/fused_gdn.cu
The fused single-token Gated DeltaNet step: the 4-tap causal conv with SiLU and per-head L2 norm on q/k
(`gdn_conv_l2`), the alpha/beta projections from bf16 weights with softplus gate and sigmoid beta
(`gdn_ab`), and the delta-rule state update with output, gated RMS norm (`gdn_step_norm`), one block of
128 × 4 threads per value head over a 128 × 128 state.

## Source semantics
* State is 128 × 128 per value head; thread `(col, rg)` owns rows `rg*32 .. rg*32+31` of column `col`; the
  state element `(row, head, col)` is at `(row * h_v + head) * 128 + col`.
* Value head `head` uses key/query head `head % h_k`; the launcher requires `h_v % h_k = 0`.
* `kv_col = Σ_rows s · k`, split over the 4 row groups; `δ = (v - g · kv_col) β`; `s' = g s + k δ`;
  `o = Σ_rows s' · q / sqrt(128)`; with `β = 1` and `‖k‖² = 1` the new state reproduces `v` along `k`.
* The conv keeps the last 3 inputs per channel and outputs `h0 w0 + h1 w1 + h2 w2 + x w3`; channels of the
  first `qk_heads` blocks are L2-normalized; `channels % 128 = 0`.
* `gdn_ab` reads 8 bf16 per `uint4`: the low half is `w << 16`, the high half `w & 0xffff0000`; rows
  `< h_v` are gates (`softplus(acc + dt) · a`, linear above 20), rows `≥ h_v` betas (`sigmoid`).

## Form template identifiers
gdn_step_norm_kernel → `rowOf`/`stateIdx`/`deltaRule`/`delta_recovers_v`; gdn_conv_l2_kernel → `shift`/`histAt`/
`convOut`; gdn_ab_kernel → `bf16Lo`/`bf16Hi`/`abRow`/`softplusApprox`; fused_gdn_* validation → `stepArgsOk`/`convArgsOk`.
-/
set_option linter.unusedVariables false

namespace Strata.FusedGdn

/-- State size. -/ def S : Nat := 128
/-- Row groups. -/ def RG : Nat := 4
/-- Rows per thread. -/ def RPG : Nat := S / RG

-- § thread ownership

/-- The state row a thread's `r`-th register holds. -/
def rowOf (rg r : Nat) : Nat := rg * RPG + r

/-- Each of the 128 rows is held by exactly one `(rg < 4, r < 32)`. -/
theorem rowOf_cover (row : Nat) (h : row < S) : row / RPG < RG ∧ row % RPG < RPG ∧ rowOf (row / RPG) (row % RPG) = row := by
  simp only [rowOf, RPG, RG, S] at *; omega

/-- No row is held twice. -/
theorem rowOf_injective (a1 r1 a2 r2 : Nat) (h1 : r1 < RPG) (h2 : r2 < RPG) (he : rowOf a1 r1 = rowOf a2 r2) : a1 = a2 ∧ r1 = r2 := by
  simp only [rowOf, RPG, RG, S] at *; omega

/-- The state element `(row, head, col)` at `(row * h_v + head) * 128 + col` (row stride `h_v * 128`). -/
def stateIdx (hv row head col : Nat) : Nat := (row * hv + head) * S + col

/-- Every element of every head's 128 × 128 state lies inside the `128 * h_v * 128` buffer. -/
theorem stateIdx_bounds (hv row head col : Nat) (hr : row < S) (hh : head < hv) (hc : col < S) :
    stateIdx hv row head col < S * hv * S := by
  simp only [stateIdx]
  have a : row * hv + head + 1 ≤ S * hv := by
    have : (row + 1) * hv ≤ S * hv := Nat.mul_le_mul_right _ hr
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have : (row * hv + head + 1) * S ≤ S * hv * S := Nat.mul_le_mul_right _ a
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Distinct `(row, head, col)` never share a state element. -/
theorem stateIdx_injective (hv r1 h1 c1 r2 h2 c2 : Nat) (hh1 : h1 < hv) (hh2 : h2 < hv) (hc1 : c1 < S) (hc2 : c2 < S)
    (he : stateIdx hv r1 h1 c1 = stateIdx hv r2 h2 c2) : r1 = r2 ∧ h1 = h2 ∧ c1 = c2 := by
  simp only [stateIdx, S] at he hc1 hc2
  have hc : c1 = c2 := by omega
  have hrh : r1 * hv + h1 = r2 * hv + h2 := by omega
  subst hc
  rcases Nat.lt_trichotomy r1 r2 with h | h | h
  · have : (r1 + 1) * hv ≤ r2 * hv := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega, rfl⟩
  · have : (r2 + 1) * hv ≤ r1 * hv := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The launcher's check for the step kernel. -/
def stepArgsOk (hk hv : Nat) : Prop := 0 < hk ∧ 0 < hv ∧ hv % hk = 0

/-- Value head `head` reads key/query head `head % h_k`, which exists. -/
theorem qk_head_exists (hk hv head : Nat) (h : stepArgsOk hk hv) : head % hk < hk := Nat.mod_lt _ h.1

/-- With `h_v % h_k = 0` every key head serves the same number `h_v / h_k` of value heads. -/
theorem qk_groups_even (hk hv : Nat) (h : stepArgsOk hk hv) : hv / hk * hk = hv :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h.2.2)

-- § sums over rows

/-- A finite sum over `i < n`. -/
def sumZ (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumZ f n + f n

/-- A sum over `m + n` rows is the first `m` plus the next `n`. -/
theorem sumZ_append (f : Nat → Int) (m n : Nat) : sumZ f (m + n) = sumZ f m + sumZ (fun i => f (m + i)) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => rw [← Nat.add_assoc]; simp only [sumZ]; rw [ih]; omega

/-- `kv_col` is the four row groups' partials added: `red[0] + red[1] + red[2] + red[3]` is the full 128-row dot. -/
theorem row_groups_sum (f : Nat → Int) :
    sumZ f S = sumZ f RPG + sumZ (fun i => f (32 + i)) RPG + sumZ (fun i => f (64 + i)) RPG +
               sumZ (fun i => f (96 + i)) RPG := by
  have a : sumZ f 128 = sumZ f 96 + sumZ (fun i => f (96 + i)) 32 := sumZ_append f 96 32
  have b : sumZ f 96 = sumZ f 64 + sumZ (fun i => f (64 + i)) 32 := sumZ_append f 64 32
  have c : sumZ f 64 = sumZ f 32 + sumZ (fun i => f (32 + i)) 32 := sumZ_append f 32 32
  show sumZ f 128 = sumZ f 32 + sumZ (fun i => f (32 + i)) 32 + sumZ (fun i => f (64 + i)) 32 +
    sumZ (fun i => f (96 + i)) 32
  omega

-- § the delta rule

/-- The updated state column entry `s' = g s + k δ`. -/
def deltaRule (g d : Int) (s k : Nat → Int) (r : Nat) : Int := g * s r + k r * d

/-- `Σ s' k = g (Σ s k) + δ ‖k‖²`. -/
theorem delta_dot (g d : Int) (s k : Nat → Int) (n : Nat) :
    sumZ (fun r => deltaRule g d s k r * k r) n = g * sumZ (fun r => s r * k r) n + d * sumZ (fun r => k r * k r) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ]; rw [ih]; simp only [deltaRule]; grind

/-- With `β = 1` and `‖k‖² = 1`, `δ = v - g kv` makes the new state read back exactly `v` along `k`. -/
theorem delta_recovers_v (g v : Int) (s k : Nat → Int) (n : Nat) (hk : sumZ (fun r => k r * k r) n = 1) :
    sumZ (fun r => deltaRule g ((v - g * sumZ (fun r => s r * k r) n) * 1) s k r * k r) n = v := by
  rw [delta_dot, hk]; grind

/-- The output column `o = Σ s' q` (before the `1/sqrt(128)` scale) is linear in the decayed state and the update. -/
theorem output_dot (g d : Int) (s k q : Nat → Int) (n : Nat) :
    sumZ (fun r => deltaRule g d s k r * q r) n = g * sumZ (fun r => s r * q r) n + d * sumZ (fun r => k r * q r) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ]; rw [ih]; simp only [deltaRule]; grind

/-- The RMS norm's 128 outputs are row group 0's threads `0..127`, exactly 4 warps. -/
theorem rms_warps (tid : Nat) (h : tid < S) : tid / 32 < 4 := by simp only [S] at h; omega

-- § the causal conv

/-- One conv step on the 3-entry history: `(h0, h1, h2) ← (h1, h2, x)`. -/
def shift (h : Int × Int × Int) (x : Int) : Int × Int × Int := (h.2.1, h.2.2, x)

/-- The history after feeding inputs `0 .. n-1` from a zero state. -/
def histAt (xs : Nat → Int) : Nat → Int × Int × Int
  | 0 => (0, 0, 0)
  | n + 1 => shift (histAt xs n) (xs n)

/-- After at least 3 inputs the history holds exactly the last three, oldest first. -/
theorem histAt_last3 (xs : Nat → Int) (n : Nat) : histAt xs (n + 3) = (xs n, xs (n + 1), xs (n + 2)) := by
  induction n with
  | zero => rfl
  | succ n ih => show shift (histAt xs (n + 3)) (xs (n + 3)) = _; rw [ih]; rfl

/-- The conv's pre-activation `h0 w0 + h1 w1 + h2 w2 + x w3`. -/
def convOut (h : Int × Int × Int) (x w0 w1 w2 w3 : Int) : Int := h.1 * w0 + h.2.1 * w1 + h.2.2 * w2 + x * w3

/-- At step `n + 3` the conv is the 4-tap causal filter over inputs `n .. n+3`. -/
theorem conv_causal (xs : Nat → Int) (n : Nat) (w0 w1 w2 w3 : Int) :
    convOut (histAt xs (n + 3)) (xs (n + 3)) w0 w1 w2 w3 = xs n * w0 + xs (n + 1) * w1 + xs (n + 2) * w2 + xs (n + 3) * w3 := by
  rw [histAt_last3]; rfl

/-- The launcher's check for the conv kernel. -/
def convArgsOk (channels qkHeads : Nat) : Prop := channels % S = 0 ∧ qkHeads ≤ channels / S

/-- Channel `c = block * 128 + thread`: every channel belongs to one block, and only q/k blocks are L2-normed. -/
theorem conv_channel_block (channels qkHeads c : Nat) (h : convArgsOk channels qkHeads) (hc : c < channels) :
    c / S < channels / S ∧ c = c / S * S + c % S := by
  obtain ⟨h1, -⟩ := h; simp only [S] at *; omega

/-- History slots of channel `c` are `3c, 3c+1, 3c+2` and weights `4c .. 4c+3`: channels never share them. -/
theorem conv_slots_disjoint (c1 c2 i j : Nat) (hi : i < 3) (hj : j < 3) (he : 3 * c1 + i = 3 * c2 + j) : c1 = c2 ∧ i = j := by omega

-- § alpha / beta projections

/-- The bf16 in a word's low half, as f32 bits: `w << 16` (mod 2^32). -/
def bf16Lo (w : Nat) : Nat := (w * 65536) % 2^32
/-- The bf16 in a word's high half, as f32 bits: `w & 0xffff0000`. -/
def bf16Hi (w : Nat) : Nat := w / 65536 * 65536

/-- For a word `lo + 65536 hi`, the two extractions give `lo` and `hi` in the top 16 bits of an f32. -/
theorem bf16_unpack (lo hi : Nat) (hl : lo < 65536) (hh : hi < 65536) :
    bf16Lo (lo + 65536 * hi) = lo * 65536 ∧ bf16Hi (lo + 65536 * hi) = hi * 65536 := by
  simp only [bf16Lo, bf16Hi]; omega

/-- A `uint4` is 8 bf16 values; with `n % 8 = 0` the `n/8` loads cover the `n` inputs once. -/
theorem uint4_cover (n e : Nat) (hn : n % 8 = 0) (he : e < n) : e / 8 < n / 8 ∧ e = e / 8 * 8 + e % 8 := by omega

/-- Row `row < 2 h_v` of the projection: gate row `row` or beta row `row - h_v`. -/
def abRow (hv row : Nat) : Bool × Nat := if hv ≤ row then (true, row - hv) else (false, row)

/-- Every gate and every beta row is produced by exactly one projection row. -/
theorem abRow_partition (hv row : Nat) (h : row < 2 * hv) : (abRow hv row).2 < hv := by
  simp only [abRow]; split <;> simp <;> omega

/-- Gate row `r` and beta row `r` come from rows `r` and `h_v + r`. -/
theorem abRow_inverse (hv r : Nat) (h : r < hv) : abRow hv r = (false, r) ∧ abRow hv (hv + r) = (true, r) := by
  simp only [abRow]; constructor
  · simp; omega
  · simp

/-- The softplus with its linear cut-over above 20. -/
def softplusApprox (sp : Int → Int) (v : Int) : Int := if v > 20 then v else sp v

/-- Above the threshold the softplus is the identity (no overflow in `exp`). -/
theorem softplus_linear (sp : Int → Int) (v : Int) (h : 20 < v) : softplusApprox sp v = v := by
  simp [softplusApprox]; omega

end Strata.FusedGdn

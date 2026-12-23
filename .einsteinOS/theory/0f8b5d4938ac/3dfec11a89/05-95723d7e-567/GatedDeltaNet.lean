/-!
# MODULE: gated_delta_net
SOURCES: include/strata/kernels/gdn.hpp
The gated delta-net layer's non-projection parts: the delta-rule recurrence step, the causal conv step with
carried state, the L2 norm, the beta sigmoid and the closing gated RMS norm. Exact `Int` arithmetic stands in
for f32; `exp`, `sigmoid` and `sqrt` are abstract where only their role matters.

## Source semantics
* Geometry: S = 128, h_k = 16, h_v = 48, C = 2·128·16 + 128·48 = 10240, d_conv = 4; h_v is a multiple of h_k.
* State layout is (S, h_v, S) = (i, h, j) with j fastest (coalesced), deliberately not the reference (S, S, h_v).
* Every line of the recurrence touches only column (j, h), so a thread can own a column with no barrier;
  the decay is applied BEFORE the rank-1 update; head pairing is `h % h_k`, not interleave.
* `gdn_conv_step`: `out[c] = Σ_i inp[i][c]·kW[c·d_conv + i]`, inp = [conv_state | x]; kW is GGML-native
  (d_conv fastest); tap 0 reads the oldest row; the new input lands in the last state row.
* `gdn_l2_norm` divides by sqrt(SUM(x²)+eps) — no division by the width (the mean reading is sqrt(S) off).
* `gdn_beta_gate` is a sigmoid the layer must apply: the step's write strength must be a fraction.
* `gdn_out_norm`: rms_norm(o)·ssm_norm·SIGMOID(z), one RMS per head row.

## Form template identifiers
GdnShapes → `GdnShapes`; gdn_step → `gdnStep` (state `St`, decay `dec`, write `d`, output `o`);
state offset → `stateOff` vs `refOff`; head map → `kvHead`; gdn_conv_step → `convOut`/`convAdvance`;
gdn_l2_norm → `l2Den`; gdn_beta_gate → `betaFrac`; gdn_out_norm → `outNorm`.
-/

namespace Strata.Gdn

-- § geometry

/-- Geometry of one GDN layer. -/
structure GdnShapes where
  S : Nat
  h_k : Nat
  h_v : Nat

/-- The real artifact. -/
def real : GdnShapes := ⟨128, 16, 48⟩

/-- Channel count `2·S·h_k + S·h_v`. -/
def channels (s : GdnShapes) : Nat := 2 * s.S * s.h_k + s.S * s.h_v

/-- "C = 2*128*16 + 128*48 = 10240". -/
theorem real_channels : channels real = 10240 := rfl
/-- "h_v must be a multiple of h_k": 48 = 3·16. -/
theorem real_hv_multiple : real.h_v % real.h_k = 0 := rfl
/-- "head_k_dim == head_v_dim": q/k rows and v rows are both S wide, so the q, k and v parts of C are S·h_k,
S·h_k and S·h_v. -/
theorem real_channel_split : channels real = real.S * real.h_k + real.S * real.h_k + real.S * real.h_v := rfl

-- § state layout

/-- Kernel layout (S, h_v, S) = (i, h, j), j fastest. -/
def stateOff (s : GdnShapes) (i h j : Nat) : Nat := (i * s.h_v + h) * s.S + j
/-- Reference layout (S, S, h_v) = (i, j, h), h fastest. -/
def refOff (s : GdnShapes) (i j h : Nat) : Nat := (i * s.S + j) * s.h_v + h

/-- "a warp walking consecutive j reads CONTIGUOUS memory": stride 1 in j. -/
theorem state_j_contiguous (s : GdnShapes) (i h j : Nat) : stateOff s i h (j + 1) = stateOff s i h j + 1 := by
  simp [stateOff]; omega
/-- In the reference layout consecutive j are h_v apart (not coalesced). -/
theorem ref_j_stride (s : GdnShapes) (i h j : Nat) : refOff s i (j + 1) h = refOff s i j h + s.h_v := by
  simp only [refOff, Nat.add_mul, Nat.one_mul]; omega
/-- "the two layouts index the same three numbers and a mismatch is silent": they disagree on real geometry. -/
theorem layouts_differ : stateOff real 0 1 0 ≠ refOff real 0 0 1 := by decide

-- § head pairing

/-- `idx[h] = h % h_k` (MODULO). -/
def kvHead (s : GdnShapes) (h : Nat) : Nat := h % s.h_k
/-- The rival INTERLEAVE reading `h / (h_v / h_k)`. -/
def kvHeadInterleave (s : GdnShapes) (h : Nat) : Nat := h / (s.h_v / s.h_k)

/-- Both conventions are in range (well-formed output either way). -/
theorem kvHead_in_range (s : GdnShapes) (h : Nat) (hk : 0 < s.h_k) : kvHead s h < s.h_k := Nat.mod_lt _ hk
/-- … but they pick different heads: v head 1 pairs with k head 1, not 0. -/
theorem modulo_not_interleave : kvHead real 1 = 1 ∧ kvHeadInterleave real 1 = 0 := by decide

-- § recurrence

/-- Sum over `i < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- Congruence of `sumTo`. -/
theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumTo, ih (fun i hi => h i (by omega)), h n (by omega)]

/-- State as a function of (i, j, h). -/
abbrev St := Nat → Nat → Nat → Int

/-- `st = state * dec`. -/
def decayed (st : St) (dec : Nat → Int) : St := fun i j h => st i j h * dec h
/-- `sk[h,j] = Σ_i st[i,j,h] · k[idx h][i]`. -/
def skv (s : GdnShapes) (st : St) (k : Nat → Nat → Int) (h j : Nat) : Int :=
  sumTo s.S (fun i => st i j h * k (kvHead s h) i)
/-- `d[h,j] = (v[h,j] − sk[h,j]) · beta[h]`. -/
def dWrite (s : GdnShapes) (st : St) (k v : Nat → Nat → Int) (beta : Nat → Int) (h j : Nat) : Int :=
  (v h j - skv s st k h j) * beta h

/-- One step: decay first, then the rank-1 update; returns the new state. -/
def gdnStep (s : GdnShapes) (st : St) (k v : Nat → Nat → Int) (dec beta : Nat → Int) : St :=
  let st1 := decayed st dec
  fun i j h => st1 i j h + k (kvHead s h) i * dWrite s st1 k v beta h j

/-- `o[h,j] = Σ_i st'[i,j,h] · q[idx h][i]`. -/
def gdnOut (s : GdnShapes) (st : St) (q k v : Nat → Nat → Int) (dec beta : Nat → Int) (h j : Nat) : Int :=
  sumTo s.S (fun i => gdnStep s st k v dec beta i j h * q (kvHead s h) i)

/-- "Every line touches ONLY the (j, h) column": if two states agree on column (j, h), the new state agrees
there. -/
theorem step_column_local (s : GdnShapes) (st st' : St) (k v : Nat → Nat → Int) (dec beta : Nat → Int)
    (j h : Nat) (hc : ∀ i, st i j h = st' i j h) (i : Nat) :
    gdnStep s st k v dec beta i j h = gdnStep s st' k v dec beta i j h := by
  simp only [gdnStep, dWrite, skv, decayed, hc]

/-- "one thread can own a column for the whole step and no barrier is needed": the output of a column depends
only on that column of the state. -/
theorem out_column_local (s : GdnShapes) (st st' : St) (q k v : Nat → Nat → Int) (dec beta : Nat → Int)
    (j h : Nat) (hc : ∀ i, st i j h = st' i j h) :
    gdnOut s st q k v dec beta h j = gdnOut s st' q k v dec beta h j := by
  unfold gdnOut
  exact sumTo_congr _ _ _ (fun i _ => by rw [step_column_local s st st' k v dec beta j h hc i])

/-- The wrong order: rank-1 update from the undecayed state, decay afterwards. -/
def gdnStepDecayAfter (s : GdnShapes) (st : St) (k v : Nat → Nat → Int) (dec beta : Nat → Int) : St :=
  fun i j h => (st i j h + k (kvHead s h) i * dWrite s st k v beta h j) * dec h

/-- "The decay must still be applied BEFORE the rank-1 update": the other order gives a different state. -/
theorem decay_order_matters :
    gdnStep ⟨1, 1, 1⟩ (fun _ _ _ => 1) (fun _ _ => 1) (fun _ _ => 5) (fun _ => 2) (fun _ => 1) 0 0 0 = 5 ∧
    gdnStepDecayAfter ⟨1, 1, 1⟩ (fun _ _ _ => 1) (fun _ _ => 1) (fun _ _ => 5) (fun _ => 2) (fun _ => 1) 0 0 0 = 10 := by
  decide

/-- "`dec = exp(gate)` is formed here": the step receives the pre-exp gate and its decay is `exp gate`. -/
def gdnStepGate (s : GdnShapes) (expF : Int → Int) (st : St) (k v : Nat → Nat → Int) (gate beta : Nat → Int) : St :=
  gdnStep s st k v (fun h => expF (gate h)) beta

/-- The gate form is the decay form with `dec h = exp (gate h)`. -/
theorem gate_forms_dec (s : GdnShapes) (expF : Int → Int) (st : St) (k v : Nat → Nat → Int) (gate beta : Nat → Int) :
    gdnStepGate s expF st k v gate beta = gdnStep s st k v (fun h => expF (gate h)) beta := rfl

-- § conv step

/-- `inp = [conv_state | x]`: rows 0..d−2 are the state (oldest first), row d−1 is x. -/
def inp (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) : Int := if i + 1 < d then cs i c else x c

/-- `out[c] = Σ_{i<d} inp[i][c] · kW[c·d + i]` (GGML-native weight, d fastest). -/
def convOut (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (kW : Nat → Int) (c : Nat) : Int :=
  sumTo d (fun i => inp d cs x i c * kW (c * d + i))

/-- State advance: drop the oldest row, the new input becomes the last state row. -/
def convAdvance (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) : Nat → Nat → Int :=
  fun i c => if i + 2 < d then cs (i + 1) c else x c

/-- "`kernel[0]` reads the OLDEST state row". -/
theorem tap0_oldest (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 1 < d) :
    inp d cs x 0 c = cs 0 c := by simp [inp]; omega
/-- The last tap reads the new column x. -/
theorem last_tap_new (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 0 < d) :
    inp d cs x (d - 1) c = x c := by simp [inp]; omega
/-- "the new input lands in the LAST state row". -/
theorem new_input_last_row (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 1 < d) :
    convAdvance d cs x (d - 2) c = x c := by simp [convAdvance]; omega
/-- The state keeps the d−1 most recent columns: row i takes old row i+1. -/
theorem state_shifts (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) (h : i + 2 < d) :
    convAdvance d cs x i c = cs (i + 1) c := by simp [convAdvance, h]
/-- GGML-native `c·d + i` and the reference row-major `i·C + c` address different weights. -/
theorem conv_weight_layout_differs : (1 * 4 + 0 : Nat) ≠ 0 * 10240 + 1 := by decide
/-- Real conv: d_conv = 4 and the state holds 3 rows. -/
theorem real_conv_state_rows : 4 - 1 = 3 := rfl

-- § l2 norm and beta

/-- Squared L2 denominator: SUM(x²) + eps, no division by the width. -/
def l2Den (sumSq eps : Int) : Int := sumSq + eps
/-- The rival mean reading: SUM/cols + eps. -/
def meanDen (sumSq eps : Int) (cols : Nat) : Int := sumSq / cols + eps

/-- "the sum is formed first and there is NO division by the width". -/
theorem l2_no_width (sumSq eps : Int) : l2Den sumSq eps = sumSq + eps := rfl
/-- The eps floors the SQUARED NORM: a zero row has squared denominator eps. -/
theorem l2_eps_floor (eps : Int) : l2Den 0 eps = eps := by simp [l2Den]
/-- "differs by sqrt(S) = 11.3x": the squared ratio is S = 128, and 11² < 128 < 12². -/
theorem l2_vs_mean_ratio (m : Int) : l2Den (128 * m) 0 = 128 * meanDen (128 * m) 0 128 ∧ 11 * 11 < 128 ∧ 128 < 12 * 12 := by
  refine ⟨?_, by decide, by decide⟩
  simp [l2Den, meanDen]

/-- Beta as a fraction `bn / bd` produced by the sigmoid: 0 ≤ bn ≤ bd. -/
def betaFrac (bn bd : Int) : Prop := 0 ≤ bn ∧ bn ≤ bd

/-- With a sigmoided beta the write is bounded by the error: |(v−sk)·bn| ≤ |v−sk|·bd. -/
theorem beta_bounds_write (e bn bd : Int) (h : betaFrac bn bd) : (e * bn).natAbs ≤ e.natAbs * bd.natAbs := by
  obtain ⟨h0, h1⟩ := h
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul_left _ (by omega)

/-- "Passing the raw `ssm_beta @ cur` leaves the delta-net write strength unbounded and signed": a raw negative
beta reverses the direction of the write. -/
theorem raw_beta_signed : dWrite ⟨1, 1, 1⟩ (fun _ _ _ => 0) (fun _ _ => 1) (fun _ _ => 1) (fun _ => -3) 0 0 = -3 := by
  decide

-- § output norm

/-- `y = o · invrms(row) · ssm_norm · sigmoid(z)`, with invrms computed from this head's row only. -/
def outNorm (invrms : (Nat → Int) → Int) (sig : Int → Int) (o z gamma : Nat → Nat → Int) (h j : Nat) : Int :=
  o h j * invrms (o h) * gamma h j * sig (z h j)

/-- "one RMS per head, so it is per-ROW": changing another head's row does not change this head's output. -/
theorem out_norm_per_row (invrms : (Nat → Int) → Int) (sig : Int → Int) (o o' z g : Nat → Nat → Int) (h j : Nat)
    (hr : o h = o' h) : outNorm invrms sig o z g h j = outNorm invrms sig o' z g h j := by
  simp [outNorm, hr]

/-- "SIGMOID, not SiLU": SiLU(z) = z·sigmoid(z) differs from sigmoid(z) whenever sigmoid(z) ≠ 0 and z ≠ 1. -/
theorem sigmoid_not_silu (s z : Int) (hs : s ≠ 0) (hz : z ≠ 1) : s ≠ z * s := by
  intro h
  have : (z - 1) * s = 0 := by rw [Int.sub_mul, Int.one_mul]; omega
  rcases Int.mul_eq_zero.mp this with h1 | h1 <;> omega

end Strata.Gdn

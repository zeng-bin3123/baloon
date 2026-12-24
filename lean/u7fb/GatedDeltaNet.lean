/-!
# MODULE: gated_delta_net (unit u7fb2c42158)
SOURCES: src/kernels/gpu/gdn_core.cu
Model of the gated delta-net kernels as implemented: the state pointer arithmetic of `gdn_step_kernel`, the launch
validation of `gdn_step` (including h_v a multiple of h_k), the two passes of one column, the conv step's per-channel
history, the L2 denominator and the out-norm gate. Integers stand in for f32; exp, sigmoid and sqrt stay abstract.
-/
namespace U7fb.GatedDeltaNet

/-- `col = state + h*S + j`, row i at `col + i*(h_v*S)`. -/
def kernelAddr (S hv h j i : Nat) : Nat := (h * S + j) + i * (hv * S)
/-- The layout the kernel implements: (S, h_v, S) = (i, h, j), j fastest. -/
def layout (S hv i h j : Nat) : Nat := (i * hv + h) * S + j

theorem kernelAddr_eq_layout (S hv h j i : Nat) : kernelAddr S hv h j i = layout S hv i h j := by
  unfold kernelAddr layout
  rw [Nat.add_mul, Nat.mul_assoc]; omega

/-- Neighbouring j are adjacent words: a 64-lane wave walking j reads contiguous memory. -/
theorem j_adjacent (S hv h j i : Nat) : kernelAddr S hv h (j + 1) i = kernelAddr S hv h j i + 1 := by
  unfold kernelAddr; omega

/-- `src = h % h_k`. -/
def srcHead (hk h : Nat) : Nat := h % hk
theorem srcHead_lt (hk h : Nat) (p : 0 < hk) : srcHead hk h < hk := Nat.mod_lt _ p
/-- value head 1 reads key head 1 under the modulo pairing, where an interleave `h / (hv/hk)` would read head 0. -/
theorem modulo_pairing_witness : srcHead 16 1 = 1 ∧ 1 / (48 / 16) = 0 := by decide

/-- `gdn_step`'s launch validation. -/
def stepAccepts (S hk hv : Nat) : Bool :=
  decide (0 < S) && decide (S ≤ 128) && decide (0 < hk) && decide (0 < hv) && decide (hv % hk = 0)
theorem accepts_artifact : stepAccepts 128 16 48 = true := by decide
theorem accepts_model_config : stepAccepts 128 32 32 = true := by decide
theorem refuses_ragged_heads : stepAccepts 128 4 10 = false := by decide
/-- Accepted geometries give every key head the same number of value heads. -/
theorem accepted_even_split (S hk hv : Nat) (h : stepAccepts S hk hv = true) : hv % hk = 0 := by
  simp [stepAccepts] at h; omega

/-- Dot product of two columns. -/
def dot : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- Pass 1: decay the column. Pass 2: rank-1 update with d computed from the DECAYED column. -/
def stepCol (col ks qs : List Int) (dec b v : Int) : List Int × Int :=
  let c1 := col.map (· * dec)
  let d := (v - dot c1 ks) * b
  let c2 := List.zipWith (fun s k => s + k * d) c1 ks
  (c2, dot c2 qs)

/-- The other order (update from the undecayed column, decay afterwards). -/
def stepColDecayAfter (col ks qs : List Int) (dec b v : Int) : List Int × Int :=
  let d := (v - dot col ks) * b
  let c2 := (List.zipWith (fun s k => s + k * d) col ks).map (· * dec)
  (c2, dot c2 qs)

/-- The order is observable: one cell, state 1, k 1, v 5, decay 2, beta 1. -/
theorem decay_before_update_matters :
    (stepCol [1] [1] [1] 2 1 5).1 = [5] ∧ (stepColDecayAfter [1] [1] [1] 2 1 5).1 = [10] := by decide

/-- The read-out uses the updated column. -/
theorem readout_uses_updated (col ks qs : List Int) (dec b v : Int) :
    (stepCol col ks qs dec b v).2 = dot (stepCol col ks qs dec b v).1 qs := rfl

/-- A column's step needs nothing but that column (one thread per column, no barrier between columns). -/
theorem column_local (col col' ks qs : List Int) (dec b v : Int) (h : col = col') :
    stepCol col ks qs dec b v = stepCol col' ks qs dec b v := by rw [h]

-- § conv step: per channel, history `st` of d-1 rows (oldest first) and weights `w` of d taps at c*d + i

/-- Weight address of tap i of channel c. -/
def convW (d c i : Nat) : Nat := c * d + i
theorem conv_taps_adjacent (d c i : Nat) : convW d c (i + 1) = convW d c i + 1 := by unfold convW; omega

/-- `acc = sum_{i < d-1} st[i]*w[i] + x*w[d-1]`. -/
def convOut (st w : List Int) (x : Int) : Int := dot st w + x * w.getLast?.getD 0
/-- History advance: drop the oldest row, append x as the last row. -/
def convAdvance (st : List Int) (x : Int) : List Int := st.drop 1 ++ [x]

theorem advance_last (st : List Int) (x : Int) : (convAdvance st x).getLast? = some x := by
  simp [convAdvance]
theorem advance_length (st : List Int) (x : Int) (h : st ≠ []) : (convAdvance st x).length = st.length := by
  cases st with
  | nil => exact absurd rfl h
  | cons a t => simp [convAdvance]
/-- Tap 0 multiplies the oldest history row. -/
theorem tap0_oldest (a : Int) (t : List Int) (w0 : Int) (ws : List Int) :
    dot (a :: t) (w0 :: ws) = a * w0 + dot t ws := rfl

-- § L2 norm, beta, out norm

/-- `inv = 1/sqrt(ssum + eps)`: the squared denominator is the plain sum plus eps. -/
def l2Den (ssum eps : Int) : Int := ssum + eps
def meanDen (ssum eps : Int) (cols : Int) : Int := ssum / cols + eps
theorem l2_not_mean : l2Den 256 0 ≠ meanDen 256 0 128 := by decide

/-- `y = o * inv * w * g(z)`; the kernel passes the sigmoid as g. SiLU would multiply by z again. -/
def outNorm (g : Int → Int) (o inv w z : Int) : Int := o * inv * w * g z
theorem sigmoid_not_silu (sig : Int → Int) (h : sig 3 = 1) :
    outNorm sig 1 1 1 3 ≠ outNorm (fun z => z * sig z) 1 1 1 3 := by simp [outNorm, h]

/-- The beta gate stores sigmoid(beta); a sigmoid with values in [0, D] keeps the write a fraction of the error. -/
theorem beta_fraction_bounds (e bn D : Int) (h0 : 0 ≤ bn) (h1 : bn ≤ D) : (e * bn).natAbs ≤ e.natAbs * D.natAbs := by
  rw [Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (by omega)

end U7fb.GatedDeltaNet

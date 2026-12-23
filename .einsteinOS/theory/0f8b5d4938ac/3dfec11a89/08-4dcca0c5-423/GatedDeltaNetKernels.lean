/-!
# MODULE: gated_delta_net_kernels
SOURCES: src/kernels/cuda/gdn.cu
The gated delta-net's non-projection kernels: the per-column state recurrence (`gdn_step`), the causal
depthwise conv with its sliding state (`gdn_conv_step`), the two norms (`gdn_l2_norm`, `gdn_out_norm`),
the beta sigmoid that the layer glue owes the recurrence (`gdn_beta_gate`), and the launch guards.

## Source semantics
* State layout (S, h_v, S) with j fastest: element (i, h, j) at `(i*h_v + h)*S + j`; one thread owns a
  whole (h, j) column, walking i with stride `h_v*S`, so the recurrence needs no barrier.
* Head pairing is MODULO: value head h reads q/k row `h % h_k`.
* Per column: decay every state entry by `exp(gate[h])` FIRST, contract with k, `d = (v - sk) * beta`,
  rank-1 update `s += k_i * d`, then read out `o = Σ s_i q_i` against the UPDATED state.
* `MAX_H = 1`: grid (S/32, h_v) = 192 blocks for S=128, h_v=48; the column count S*h_v = 6144 is
  independent of MAX_H.
* `softplus(x) = x` for x > 20, else `log1p(exp(x))`.
* Conv: `out[c] = Σ_{i<dc-1} st[i]*w[i] + x*w[dc-1]`, then the state slides: drop oldest, append x.
* l2: `x / sqrt(Σx² + eps)`; out-norm: `o / sqrt(Σo²/S + eps) * ssm_norm * sigmoid(z)`.
* `gdn_beta_gate`: `beta[i] = sigmoid(beta[i])` for i < h_v, in place.
* Guards: nothing launches for non-positive shapes; S > 128 aborts; cols > 1024 aborts l2.

## Form template identifiers
* `gdn_step_kernel` → `stepCol`; `state` index → `stateIdx`; `h % h_k` → `srcHead`
* `gdn_conv_kernel` → `convOut`, `convSlide`; `gdn_beta_gate_kernel` → `betaGate`
* `softplus_f` → `softplus` (abstract `log1pExp`); `MAX_H`, `JTHREADS` → `maxH`, `jThreads`
-/

namespace GatedDeltaNetKernels

-- § head pairing and layout

def srcHead (h hk : Nat) : Nat := h % hk

/-- Modulo pairing always names a valid k/q head. -/
theorem src_in_range (h hk : Nat) (hk0 : 0 < hk) : srcHead h hk < hk := Nat.mod_lt _ hk0

/-- Modulo pairing for h_k = 2, h_v = 4 is [0,1,0,1], not the interleave [0,0,1,1]. -/
theorem modulo_pairing_small : (List.range 4).map (srcHead · 2) = [0, 1, 0, 1] := by decide

/-- For the real 16/48 geometry, value heads 16 and 32 both read head 0 (modulo), whereas the interleave
`h / 3` would send them to heads 5 and 10. -/
theorem modulo_pairing_real : srcHead 16 16 = 0 ∧ srcHead 32 16 = 0 ∧ 16 / 3 = 5 ∧ 32 / 3 = 10 := by decide

def stateIdx (S hv i h j : Nat) : Nat := (i * hv + h) * S + j

/-- The flat index recovers j: it is the fast axis. -/
theorem idx_j (S hv i h j : Nat) (hj : j < S) : stateIdx S hv i h j % S = j := by
  unfold stateIdx; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]

/-- The flat index recovers the (i, h) row: `idx / S = i*h_v + h`. -/
theorem idx_row (S hv i h j : Nat) (hj : j < S) : stateIdx S hv i h j / S = i * hv + h := by
  unfold stateIdx
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) hj
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hj, Nat.zero_add]

/-- A thread's column pointer `h*S + j` advanced by `i` strides of `h_v*S` is exactly `stateIdx`. -/
theorem column_walk (S hv i h j : Nat) : h * S + j + i * (hv * S) = stateIdx S hv i h j := by
  unfold stateIdx
  rw [Nat.add_mul, ← Nat.mul_assoc]; omega

/-- Every index stays inside the S × h_v × S buffer. -/
theorem idx_bound (S hv i h j : Nat) (hi : i < S) (hh : h < hv) (hj : j < S) :
    stateIdx S hv i h j < S * hv * S := by
  unfold stateIdx
  have h1 : i * hv + h + 1 ≤ S * hv := by
    have : (i + 1) * hv ≤ S * hv := Nat.mul_le_mul_right _ hi
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have h2 : (i * hv + h + 1) * S ≤ S * hv * S := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at h2; omega

-- § the launch geometry

def jThreads : Nat := 32
def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b
def blocks (S hv maxH : Nat) : Nat := ceilDiv S jThreads * ceilDiv hv maxH

/-- MAX_H = 1: 4 × 48 = 192 blocks of 32 threads. -/
theorem grid_maxh1 : blocks 128 48 1 = 192 := by decide
/-- MAX_H = 8 (the old setting): 4 × 6 = 24 blocks, half of the 48 SMs idle. -/
theorem grid_maxh8 : blocks 128 48 8 = 24 ∧ 24 < 48 := by decide
/-- The thread count is the column count 128 × 48 = 6144 under either setting. -/
theorem threads_fixed : blocks 128 48 1 * jThreads = 6144 ∧ blocks 128 48 8 * 8 * jThreads = 6144 := by decide
/-- 192 blocks over 48 SMs is 4 warps per SM. -/
theorem warps_per_sm : 192 / 48 = 4 := by decide

/-- S ≤ 128 is enforced before launch, so every staged index fits the 128-wide `ks`/`qs` rows. -/
theorem staged_fits (S i : Nat) (hS : S ≤ 128) (hi : i < S) : i < 128 := by omega

-- § the recurrence

def dot : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- One column step: decay first, contract with k, rank-1 update, read out against the updated state. -/
def stepCol (dec b v : Int) (s k q : List Int) : List Int × Int :=
  let s1 := s.map (· * dec)
  let d := (v - dot s1 k) * b
  let s2 := List.zipWith (fun x ki => x + ki * d) s1 k
  (s2, dot s2 q)

/-- The rival reading: update first, decay after. -/
def stepColDecayAfter (dec b v : Int) (s k q : List Int) : List Int × Int :=
  let d := (v - dot s k) * b
  let s2 := (List.zipWith (fun x ki => x + ki * d) s k).map (· * dec)
  (s2, dot s2 q)

theorem zipWith_fst (s k : List Int) (h : s.length = k.length) :
    List.zipWith (fun x _ => x) s k = s := by
  induction s generalizing k with
  | nil => simp
  | cons a as ih => cases k with
    | nil => simp at h
    | cons b bs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp [ih bs h]

/-- With beta = 0 the step is pure decay: no write happens. -/
theorem beta_zero_pure_decay (dec v : Int) (s k q : List Int) (h : s.length = k.length) :
    (stepCol dec 0 v s k q).1 = s.map (· * dec) := by
  simp only [stepCol, Int.mul_zero, Int.add_zero]
  exact zipWith_fst _ _ (by simp [h])

/-- gate = 0 (dec = 1) and beta = 0 leave the state untouched — the reference's PROPERTY 4 setup. -/
theorem gate_beta_zero_noop (v : Int) (s k q : List Int) (h : s.length = k.length) :
    (stepCol 1 0 v s k q).1 = s := by
  rw [beta_zero_pure_decay _ _ _ _ _ h]; simp

/-- The read-out uses the UPDATED state. -/
theorem readout_updated (dec b v : Int) (s k q : List Int) :
    (stepCol dec b v s k q).2 = dot (stepCol dec b v s k q).1 q := rfl

/-- Decay before vs after is observable: one entry, dec = 2, beta = 1, k = q = 1, v = 1. -/
theorem decay_order_observable : stepCol 2 1 1 [1] [1] [1] ≠ stepColDecayAfter 2 1 1 [1] [1] [1] := by
  decide

/-- With dec = 1 the two orders coincide (a single entry, symbolic values). -/
theorem decay_order_same_at_one (b v s k q : Int) :
    stepCol 1 b v [s] [k] [q] = stepColDecayAfter 1 b v [s] [k] [q] := by
  simp [stepCol, stepColDecayAfter, dot]

/-- The step keeps the column length (lengths of state and k agree). -/
theorem step_length (dec b v : Int) (s k q : List Int) (h : s.length = k.length) :
    (stepCol dec b v s k q).1.length = s.length := by
  simp [stepCol, List.length_zipWith, h]

-- § softplus and the beta gate

/-- ggml's softplus: identity above 20, `log1p(exp x)` otherwise (the latter left abstract). -/
def softplus (log1pExp : Int → Int) (x : Int) : Int := if x > 20 then x else log1pExp x

/-- Above the threshold the large-x branch returns x itself, so exp never overflows there. -/
theorem softplus_large (f : Int → Int) (x : Int) (hx : 20 < x) : softplus f x = x := by
  simp [softplus, hx]

/-- At or below the threshold the ordinary formula is used. -/
theorem softplus_small (f : Int → Int) (x : Int) (hx : x ≤ 20) : softplus f x = f x := by
  simp [softplus]; omega

/-- `gdn_beta_gate`: every per-head scalar is replaced by its sigmoid, in place, length kept. -/
def betaGate (sigmoid : Int → Int) (beta : List Int) : List Int := beta.map sigmoid

/-- After the gate, element i is `sigmoid(beta[i])` — the glue that `gdn_step` relies on. -/
theorem beta_gate_elem (sg : Int → Int) (beta : List Int) (i : Nat) (hi : i < beta.length) :
    (betaGate sg beta)[i]'(by simp [betaGate, hi]) = sg (beta[i]) := by simp [betaGate]

/-- The gate grid covers all h_v heads: ceil(48/128) blocks × 128 threads ≥ 48. -/
theorem beta_grid : ceilDiv 48 128 * 128 ≥ 48 := by decide

-- § the conv

/-- Conv output: tap i < dc-1 reads state row i (row 0 the oldest), the last tap reads x. -/
def convOut (st w : List Int) (x : Int) : Int := dot (st ++ [x]) w

/-- The slide: drop the oldest row, append the newest input. -/
def convSlide (st : List Int) (x : Int) : List Int := st.tail ++ [x]

/-- The slide keeps the state length `dc - 1`. -/
theorem slide_length (st : List Int) (x : Int) (h : st ≠ []) : (convSlide st x).length = st.length := by
  cases st with
  | nil => contradiction
  | cons a as => simp [convSlide]

/-- The new input lands in the LAST state row. -/
theorem slide_last (st : List Int) (x : Int) : (convSlide st x).getLast? = some x := by
  simp [convSlide]

/-- d_conv = 4: out = st0*w0 + st1*w1 + st2*w2 + x*w3, kernel[0] on the oldest row. -/
theorem conv_dc4 (a b c x w0 w1 w2 w3 : Int) :
    convOut [a, b, c] [w0, w1, w2, w3] x = a * w0 + (b * w1 + (c * w2 + (x * w3 + 0))) := by
  simp [convOut, dot]

/-- Reversing the slide direction is observable on a labelled state. -/
theorem slide_direction_observable : convSlide [10, 20, 30] 100 = [20, 30, 100] := by decide

/-- The conv grid covers all channels: 256-thread blocks, ceil(C/256) of them. -/
theorem conv_grid (C : Nat) : C ≤ (C + 255) / 256 * 256 := by omega

-- § the norms

/-- l2 floors the squared NORM: `Σx² + eps`; the out-norm floors the MEAN: `Σx²/S + eps`. For S > 1 and
a non-zero sum the mean reading has a strictly smaller divisor (`Σ/S < Σ`). -/
theorem mean_below_sum (sum S : Nat) (hs : 0 < sum) (hS : 1 < S) : sum / S < sum :=
  Nat.div_lt_self hs hS

/-- The warp reduction is 32 lanes and l2 aborts above 1024 columns: each lane strides at most 32 times. -/
theorem l2_lane_work (cols : Nat) (h : cols ≤ 1024) : (cols + 31) / 32 ≤ 32 := by omega

/-- Out-norm: one block per head, so the norm runs over that head's own S values `[h*S, h*S+S)`. -/
theorem out_norm_head_slice (h S i : Nat) (hi : i < S) : (h * S + i) / S = h := by
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hi, Nat.zero_add]

-- § guards

/-- Launch decision of `gdn_step`: skip on non-positive shapes, abort on S > 128, else launch. -/
inductive Launch | skip | abort | run deriving DecidableEq

def stepLaunch (S hk hv : Int) : Launch :=
  if S ≤ 0 ∨ hk ≤ 0 ∨ hv ≤ 0 then .skip else if S > 128 then .abort else .run

/-- A non-positive shape launches nothing. -/
theorem guard_skip (hk hv : Int) : stepLaunch 0 hk hv = .skip := by simp [stepLaunch]
/-- S = 256 aborts. -/
theorem guard_abort : stepLaunch 256 16 48 = .abort := by decide
/-- The real geometry runs. -/
theorem guard_run : stepLaunch 128 16 48 = .run := by decide

end GatedDeltaNetKernels

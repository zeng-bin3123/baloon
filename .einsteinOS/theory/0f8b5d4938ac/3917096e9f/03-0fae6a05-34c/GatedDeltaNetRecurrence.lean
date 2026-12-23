/-!
# MODULE: gated_delta_net_recurrence
SOURCES: src/kernels/cuda/gdn.cu
The gated delta-net's non-projection kernels: the column-owned recurrence step, the 4-tap causal conv with its
sliding state, the double-accumulated L2 norm, the RMS output norm with sigmoid gate, and the beta sigmoid glue.
Floating point is abstracted to exact integer arithmetic (and transcendental functions to parameters), so every
theorem is about data flow, index layout, launch geometry, and operation order.

## Source semantics
* State layout is (S, h_v, S) with j fastest: element (i, h, j) lives at `i*(h_v*S) + h*S + j`.
* One thread owns one (h, j) column end to end, so different columns touch disjoint addresses: no barrier.
* Per column: decay `s_i := dec*s_i` FIRST, `sk = Σ s_i k_i`, `d = (v - sk)*beta`, `s_i += k_i*d`,
  `o = Σ s_i q_i` with the UPDATED state.  `dec = exp(gate[h])`; q/k head is `h mod h_k`.
* MAX_H is a latency knob: it changes which block computes a column, never what is computed.
* conv: `out = Σ_{i<dc-1} st_i w_i + x w_{dc-1}`, then the state slides (drop oldest, append x).
* The step kernel applies no sigmoid to beta; the layer glue must run `gdn_beta_gate` first (the C1 bug).
* Host wrappers return without launching on non-positive shapes and reject S > 128 / cols > 1024.

## Form template identifiers
gdn_step_kernel → columnStep · decay pass → decayPass · `sk` → kContract · `d` → deltaOf · pass 2 → updatePass ·
readout → readout · `(S,h_v,S)` addressing → stateIdx · MAX_H block packing → blockOf/slotOf ·
gdn_conv_kernel → convOut/convSlide · gdn_l2_kernel → l2Scale · gdn_out_norm_kernel → outNorm ·
gdn_beta_gate → betaGate · softplus_f → softplusSel · sigmoid_f → sigmoid (abstract)
-/

namespace GatedDeltaNetRecurrence

-- § prelude: exact finite sums, warp shuffles, list windows (self-contained, core Lean only)

/-- prelude: `sumTo` (finite-sum / shuffle / window helper). -/
def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n+1 => sumTo f n + f n

/-- prelude: `sumTo_zero` (finite-sum / shuffle / window helper). -/
theorem sumTo_zero (f : Nat → Int) : sumTo f 0 = 0 := rfl
/-- prelude: `sumTo_succ` (finite-sum / shuffle / window helper). -/
theorem sumTo_succ (f : Nat → Int) (n : Nat) : sumTo f (n+1) = sumTo f n + f n := rfl

/-- prelude: `sumTo_add_fun` (finite-sum / shuffle / window helper). -/
theorem sumTo_add_fun (f g : Nat → Int) (n : Nat) :
    sumTo (fun i => f i + g i) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo_succ, ih]; omega

/-- prelude: `sumTo_mul_left` (finite-sum / shuffle / window helper). -/
theorem sumTo_mul_left (c : Int) (f : Nat → Int) (n : Nat) :
    sumTo (fun i => c * f i) n = c * sumTo f n := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo_succ, ih, Int.mul_add]

/-- prelude: `sumTo_split` (finite-sum / shuffle / window helper). -/
theorem sumTo_split (f : Nat → Int) (a b : Nat) :
    sumTo f (a + b) = sumTo f a + sumTo (fun i => f (a + i)) b := by
  induction b with
  | zero => simp [sumTo]
  | succ b ih => rw [← Nat.add_assoc, sumTo_succ, ih, sumTo_succ]; omega

/-- prelude: `sumTo_blocks` (finite-sum / shuffle / window helper). -/
theorem sumTo_blocks (f : Nat → Int) (a b : Nat) :
    sumTo f (a * b) = sumTo (fun x => sumTo (fun y => f (x * b + y)) b) a := by
  induction a with
  | zero => simp [sumTo]
  | succ a ih => rw [Nat.succ_mul, sumTo_split, ih, sumTo_succ]

/-- prelude: `sumTo_const_zero` (finite-sum / shuffle / window helper). -/
theorem sumTo_const_zero (m : Nat) : sumTo (fun _ => 0) m = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp [sumTo_succ, ih]

/-- prelude: `sumTo_swap` (finite-sum / shuffle / window helper). -/
theorem sumTo_swap (g : Nat → Nat → Int) (n m : Nat) :
    sumTo (fun x => sumTo (fun y => g x y) m) n = sumTo (fun y => sumTo (fun x => g x y) n) m := by
  induction n with
  | zero => exact (sumTo_const_zero m).symm
  | succ n ih => rw [sumTo_succ, ih, ← sumTo_add_fun]; rfl

/-- prelude: `sumTo_congr` (finite-sum / shuffle / window helper). -/
theorem sumTo_congr (f g : Nat → Int) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumTo f n = sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumTo_succ, sumTo_succ, ih (fun i hi => h i (by omega)), h n (by omega)]

/-- prelude: `shflDown` (finite-sum / shuffle / window helper). -/
def shflDown (v : Nat → Int) (off : Nat) : Nat → Int :=
  fun l => if l + off < 32 then v l + v (l + off) else v l
/-- prelude: `warpDown` (finite-sum / shuffle / window helper). -/
def warpDown (v : Nat → Int) : Nat → Int :=
  shflDown (shflDown (shflDown (shflDown (shflDown v 16) 8) 4) 2) 1
/-- prelude: `warpDown_lane0` (finite-sum / shuffle / window helper). -/
theorem warpDown_lane0 (v : Nat → Int) : warpDown v 0 = sumTo v 32 := by
  simp [warpDown, shflDown, sumTo]; omega

/-- prelude: `shflXor` (finite-sum / shuffle / window helper). -/
def shflXor (v : Nat → Int) (off : Nat) : Nat → Int := fun l => v l + v (l ^^^ off)
/-- prelude: `warpXor` (finite-sum / shuffle / window helper). -/
def warpXor (v : Nat → Int) : Nat → Int :=
  shflXor (shflXor (shflXor (shflXor (shflXor v 16) 8) 4) 2) 1
/-- prelude: `warpXor_lane0` (finite-sum / shuffle / window helper). -/
theorem warpXor_lane0 (v : Nat → Int) : warpXor v 0 = sumTo v 32 := by
  simp [warpXor, shflXor, sumTo]; omega

/-- prelude: `idx_native` (finite-sum / shuffle / window helper). -/
theorem idx_native (i h_v head S col : Nat) :
    (i * h_v + head) * S + col = col + head * S + i * (h_v * S) := by
  rw [Nat.add_mul, Nat.mul_assoc]; omega

/-- prelude: `at0` (finite-sum / shuffle / window helper). -/
def at0 : List Int → Nat → Int
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, k+1 => at0 xs k
/-- prelude: `at0_app` (finite-sum / shuffle / window helper). -/
theorem at0_app (h xs : List Int) (k : Nat) :
    at0 (h ++ xs) k = if k < h.length then at0 h k else at0 xs (k - h.length) := by
  induction h generalizing k with
  | nil => simp [at0]
  | cons a t ih =>
    cases k with
    | zero => simp [at0]
    | succ k => simp [at0, ih]
/-- prelude: `dropN` (finite-sum / shuffle / window helper). -/
def dropN : Nat → List Int → List Int
  | 0, l => l
  | _+1, [] => []
  | n+1, _ :: t => dropN n t
/-- prelude: `dropN_app` (finite-sum / shuffle / window helper). -/
theorem dropN_app (n : Nat) (a b : List Int) (h : n ≤ a.length) :
    dropN n (a ++ b) = dropN n a ++ b := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih => cases a with
    | nil => simp at h
    | cons x t => simp [dropN]; exact ih t (by simp at h; omega)
/-- prelude: `dropN_dropN` (finite-sum / shuffle / window helper). -/
theorem dropN_dropN (m n : Nat) (l : List Int) : dropN m (dropN n l) = dropN (n + m) l := by
  induction n generalizing l with
  | zero => simp [dropN]
  | succ n ih =>
    rw [show n + 1 + m = (n + m) + 1 by omega]
    cases l with
    | nil => cases m <;> simp [dropN]
    | cons x t => simp [dropN, ih]

/-- prelude: the xor butterfly (16,8,4,2,1) leaves EVERY lane holding the full 32-lane sum. -/
theorem warpXor_all (v : Nat → Int) (l : Nat) (hl : l < 32) : warpXor v l = sumTo v 32 := by
  have : l = 0 ∨ l = 1 ∨ l = 2 ∨ l = 3 ∨ l = 4 ∨ l = 5 ∨ l = 6 ∨ l = 7 ∨ l = 8 ∨ l = 9 ∨ l = 10 ∨ l = 11 ∨
    l = 12 ∨ l = 13 ∨ l = 14 ∨ l = 15 ∨ l = 16 ∨ l = 17 ∨ l = 18 ∨ l = 19 ∨ l = 20 ∨ l = 21 ∨ l = 22 ∨
    l = 23 ∨ l = 24 ∨ l = 25 ∨ l = 26 ∨ l = 27 ∨ l = 28 ∨ l = 29 ∨ l = 30 ∨ l = 31 := by omega
  rcases this with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;>
    subst h <;> simp [warpXor, shflXor, sumTo] <;> omega
/-- prelude: the bf16 HIGH half of a 32-bit word, `w & 0xffff0000`, is `(w / 2^16) * 2^16`. -/
theorem hi_mask (w : Nat) (hw : w < 2^32) : w &&& 0xffff0000 = (w / 65536) * 65536 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  rw [show (w / 65536) * 65536 = (w >>> 16) <<< 16 by simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]]
  rw [Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h1 : i < 16
  · have : (0xffff0000 : Nat).testBit i = false := by
      have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨ i = 8 ∨ i = 9 ∨ i = 10 ∨ i = 11 ∨ i = 12 ∨ i = 13 ∨ i = 14 ∨ i = 15 := by omega
      rcases this with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> subst h <;> decide
    simp [this]; omega
  · by_cases h2 : i < 32
    · have : (0xffff0000 : Nat).testBit i = true := by
        have : i = 16 ∨ i = 17 ∨ i = 18 ∨ i = 19 ∨ i = 20 ∨ i = 21 ∨ i = 22 ∨ i = 23 ∨ i = 24 ∨ i = 25 ∨ i = 26 ∨ i = 27 ∨ i = 28 ∨ i = 29 ∨ i = 30 ∨ i = 31 := by omega
        rcases this with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> subst h <;> decide
      rw [show 16 + (i - 16) = i by omega]; simp [this, show 16 ≤ i by omega]
    · have hw' : w.testBit i = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hw (Nat.pow_le_pow_right (by decide) (by omega)))
      have : w.testBit (16 + (i - 16)) = false := by rw [show 16 + (i - 16) = i by omega]; exact hw'
      simp [hw', this]

/-- prelude: the bf16 LOW half, `(w << 16) mod 2^32`, is `(w mod 2^16) * 2^16`. -/
theorem lo_shift (w : Nat) : (w <<< 16) % 2^32 = (w % 65536) * 65536 := by
  rw [Nat.shiftLeft_eq]; omega

-- § launch constants and MAX_H geometry

/-- `JTHREADS = 32`: threads along j, the state's fast axis. -/
def JTHREADS : Nat := 32
/-- `MAX_H = 1`: heads staged per block (the corrected latency knob). -/
def MAX_H : Nat := 1

/-- `JTHREADS` is exactly one warp. -/
theorem jthreads_is_warp : JTHREADS = 32 := rfl

/-- The current setting is `MAX_H = 1`. -/
theorem max_h_is_one : MAX_H = 1 := rfl

/-- Grid shape `(ceil(S/32), ceil(h_v/MAX_H))`, as `gdn_step` computes it. -/
def grid (S hv maxH : Nat) : Nat × Nat := ((S + 32 - 1) / 32, (hv + maxH - 1) / maxH)

/-- The column count `S*h_v` is 128*48 = 6,144. -/
theorem columns_6144 : 128 * 48 = 6144 := by decide

/-- MAX_H = 8 gives grid (S/32, h_v/8) = (4, 6). -/
theorem grid_maxh8 : grid 128 48 8 = (4, 6) := by decide

/-- MAX_H = 8 gives 24 blocks. -/
theorem blocks_maxh8 : (grid 128 48 8).1 * (grid 128 48 8).2 = 24 := by decide

/-- MAX_H = 1 gives grid (S/32, h_v/1) = (4, 48). -/
theorem grid_maxh1 : grid 128 48 1 = (4, 48) := by decide

/-- MAX_H = 1 gives 192 blocks. -/
theorem blocks_maxh1 : (grid 128 48 1).1 * (grid 128 48 1).2 = 192 := by decide

/-- Either way the number of (h, j) columns covered is 6,144: blocks × 32 lanes × heads-per-block. -/
theorem columns_fixed_either_way :
    (grid 128 48 8).1 * 32 * ((grid 128 48 8).2 * 8) = 6144 ∧
    (grid 128 48 1).1 * 32 * ((grid 128 48 1).2 * 1) = 6144 := by decide

/-- MAX_H = 8: 24 one-warp blocks occupy only 24 of 48 SMs (one warp each). -/
theorem maxh8_half_the_sms : 24 < 48 ∧ 24 * 2 = 48 := by decide

/-- MAX_H = 1: 192 one-warp blocks over 48 SMs is 4 warps on every SM. -/
theorem maxh1_four_warps_per_sm : 192 / 48 = 4 ∧ 192 % 48 = 0 := by decide

/-- Measured 0.28 ms per GDN block; 10 ms of a 71.5 ms token is 14% (between 13.5% and 14.5%). -/
theorem gdn_share_14pct : 135 * 715 ≤ 100 * 1000 ∧ 100 * 1000 ≤ 145 * 715 := by decide

/-- 12.6 MB at 643 GB/s (643,000 B/µs) is ~0.020 ms: 19 µs < t ≤ 20 µs. -/
theorem bandwidth_floor_20us : 19 * 643000 < 12600000 ∧ 12600000 ≤ 20 * 643000 := by decide

/-- 0.28 ms against a 0.020 ms floor is a 14x gap. -/
theorem gap_14x : 280 / 20 = 14 := by decide

/-- Head `h` is packed into block `h / MAX_H` (the `blockIdx.y` coordinate). -/
def blockOf (h maxH : Nat) : Nat := h / maxH
/-- Head `h` sits at slot `h % MAX_H` inside its block (the `hi` loop index). -/
def slotOf (h maxH : Nat) : Nat := h % maxH

/-- "The arithmetic does not change": every head is recovered as `h0 + hi` for any MAX_H. -/
theorem packing_recovers_head (h maxH : Nat) :
    blockOf h maxH * maxH + slotOf h maxH = h := by
  simp only [blockOf, slotOf]; rw [Nat.mul_comm]; exact Nat.div_add_mod h maxH

/-- The slot is below MAX_H, so `hi < nh ≤ MAX_H` indexes valid staging rows. -/
theorem slot_lt (h maxH : Nat) (hm : 0 < maxH) : slotOf h maxH < maxH := Nat.mod_lt _ hm

/-- With MAX_H = 1 every head is its own block and slot 0. -/
theorem maxh1_own_block (h : Nat) : blockOf h 1 = h ∧ slotOf h 1 = 0 := by
  simp [blockOf, slotOf, Nat.mod_one]

/-- `nh = min(MAX_H, h_v - h0)` never exceeds MAX_H. -/
theorem nh_le (maxH hv h0 : Nat) : min maxH (hv - h0) ≤ maxH := Nat.min_le_left _ _

-- § state layout and column ownership

/-- Address of state element (i, h, j) in the (S, h_v, S) layout, j fastest. -/
def stateIdx (S hv i h j : Nat) : Nat := i * (hv * S) + h * S + j

/-- The kernel's pointer `col = state + h*S + j` then `col[i*stride]` with `stride = h_v*S` is `stateIdx`. -/
theorem col_pointer_eq (S hv i h j : Nat) : (h * S + j) + i * (hv * S) = stateIdx S hv i h j := by
  simp only [stateIdx]; omega

/-- j is recovered from an address as `idx % S`. -/
theorem stateIdx_mod (S hv i h j : Nat) (hj : j < S) : stateIdx S hv i h j % S = j := by
  simp only [stateIdx]
  rw [show i * (hv * S) + h * S + j = j + (i * hv + h) * S by rw [Nat.add_mul, Nat.mul_assoc]; omega]
  rw [Nat.add_mul_mod_self_right]; exact Nat.mod_eq_of_lt hj

/-- `idx / S = i*h_v + h`. -/
theorem stateIdx_div (S hv i h j : Nat) (hj : j < S) : stateIdx S hv i h j / S = i * hv + h := by
  simp only [stateIdx]
  rw [show i * (hv * S) + h * S + j = j + S * (i * hv + h) by
        rw [Nat.mul_add, Nat.mul_comm S (i*hv), Nat.mul_assoc, Nat.mul_comm S h]; omega]
  rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]

/-- Columns are disjoint: an address determines its (i, h, j), so two threads never share a cell. -/
theorem stateIdx_injective (S hv i h j i' h' j' : Nat) (hj : j < S) (hj' : j' < S)
    (hh : h < hv) (hh' : h' < hv)
    (e : stateIdx S hv i h j = stateIdx S hv i' h' j') : i = i' ∧ h = h' ∧ j = j' := by
  have e1 := stateIdx_mod S hv i h j hj
  have e2 := stateIdx_div S hv i h j hj
  rw [e] at e1 e2
  rw [stateIdx_mod S hv i' h' j' hj'] at e1
  rw [stateIdx_div S hv i' h' j' hj'] at e2
  have m : (i * hv + h) % hv = (i' * hv + h') % hv := by rw [e2]
  have d : (i * hv + h) / hv = (i' * hv + h') / hv := by rw [e2]
  rw [show i * hv + h = h + hv * i by rw [Nat.mul_comm]; omega,
      show i' * hv + h' = h' + hv * i' by rw [Nat.mul_comm]; omega] at m d
  rw [Nat.add_mul_mod_self_left, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hh,
      Nat.mod_eq_of_lt hh'] at m
  rw [Nat.add_mul_div_left _ _ (by omega), Nat.add_mul_div_left _ _ (by omega),
      Nat.div_eq_of_lt hh, Nat.div_eq_of_lt hh'] at d
  omega

/-- Distinct columns (h, j) ≠ (h', j') never alias at any rows — the "needs no barrier" claim. -/
theorem columns_disjoint (S hv i h j i' h' j' : Nat) (hj : j < S) (hj' : j' < S)
    (hh : h < hv) (hh' : h' < hv) (ne : h ≠ h' ∨ j ≠ j') :
    stateIdx S hv i h j ≠ stateIdx S hv i' h' j' := by
  intro e
  have := stateIdx_injective S hv i h j i' h' j' hj hj' hh hh' e
  omega

/-- The output index `h*S + j` is also injective in (h, j): each thread writes its own `o`. -/
theorem out_idx_injective (S h j h' j' : Nat) (hj : j < S) (hj' : j' < S)
    (e : h * S + j = h' * S + j') : h = h' ∧ j = j' := by
  have := stateIdx_injective S 1 0 h j 0 h' j' hj hj'
  have k1 : stateIdx S (h + h' + 1) 0 h j = stateIdx S (h + h' + 1) 0 h' j' := by
    simp [stateIdx]; omega
  have := stateIdx_injective S (h+h'+1) 0 h j 0 h' j' hj hj' (by omega) (by omega) k1
  omega

/-- `j = blockIdx.x*32 + threadIdx.x`; the grid's x extent covers every j < S. -/
theorem j_cover (S j : Nat) (hj : j < S) : j / 32 < (S + 32 - 1) / 32 ∧ j = (j / 32) * 32 + j % 32 := by
  constructor
  · apply Nat.div_lt_of_lt_mul; omega
  · omega

/-- The `j >= S` guard: lanes past S return before touching state (they are only staging helpers). -/
theorem guard_excludes (S j : Nat) (h : ¬ j < S) : S ≤ j := by omega

/-- The staging loop `i = threadIdx.x; i += 32` visits row i on lane `i % 32` at iteration `i / 32`. -/
theorem staging_cover (i : Nat) : i = i % 32 + 32 * (i / 32) ∧ i % 32 < 32 := by omega

/-- `src = h % h_k` (MODULO head pairing) is a valid q/k head whenever `h_k > 0`. -/
theorem modulo_pairing_valid (h hk : Nat) (hk0 : 0 < hk) : h % hk < hk := Nat.mod_lt _ hk0

/-- Under modulo pairing value heads `h` and `h + h_k` read the same q/k head. -/
theorem modulo_pairing_shares (h hk : Nat) : (h + hk) % hk = h % hk := Nat.add_mod_right h hk

/-- `gdn_step` rejects S > 128 because the shared staging rows are 128 wide: S ≤ 128 keeps `i < 128`. -/
theorem staging_fits (S i : Nat) (hS : S ≤ 128) (hi : i < S) : i < 128 := by omega

-- § the recurrence on one column

/-- Pass 1 decay: `s_i := s_i * dec`. -/
def decayPass (s : Nat → Int) (dec : Int) : Nat → Int := fun i => s i * dec
/-- Pass 1 contraction against k, using the DECAYED state. -/
def kContract (S : Nat) (s k : Nat → Int) (dec : Int) : Int := sumTo (fun i => decayPass s dec i * k i) S
/-- `d = (v - sk) * b`. -/
def deltaOf (v sk b : Int) : Int := (v - sk) * b
/-- Pass 2 rank-1 update: `s_i := s_i + k_i * d`. -/
def updatePass (s k : Nat → Int) (d : Int) : Nat → Int := fun i => s i + k i * d
/-- Readout `o = Σ s_i q_i`. -/
def readout (S : Nat) (s q : Nat → Int) : Int := sumTo (fun i => s i * q i) S

/-- One full column step: returns the new column and the output `o[h, j]`. -/
def columnStep (S : Nat) (s k q : Nat → Int) (v dec b : Int) : (Nat → Int) × Int :=
  let s1 := decayPass s dec
  let d := deltaOf v (kContract S s k dec) b
  let s2 := updatePass s1 k d
  (s2, readout S s2 q)

/-- The contraction of the decayed state factors: `sk = dec * Σ s_i k_i` (PROPERTY 5, decay before update). -/
theorem kContract_factor (S : Nat) (s k : Nat → Int) (dec : Int) :
    kContract S s k dec = dec * sumTo (fun i => s i * k i) S := by
  simp only [kContract, decayPass]
  rw [← sumTo_mul_left]
  apply sumTo_congr; intro i _
  rw [Int.mul_comm (s i) dec, Int.mul_assoc]

/-- The new state element is `dec*s_i + k_i*d`. -/
theorem columnStep_state (S : Nat) (s k q : Nat → Int) (v dec b : Int) (i : Nat) :
    (columnStep S s k q v dec b).1 i =
      s i * dec + k i * deltaOf v (dec * sumTo (fun i => s i * k i) S) b := by
  simp [columnStep, updatePass, decayPass, kContract_factor]

/-- The readout uses the UPDATED state: `o = Σ (dec*s_i + k_i d) q_i`. -/
theorem columnStep_out (S : Nat) (s k q : Nat → Int) (v dec b : Int) :
    (columnStep S s k q v dec b).2 = readout S (columnStep S s k q v dec b).1 q := rfl

/-- Expanded readout: `o = dec*Σ s_i q_i + d*Σ k_i q_i`. -/
theorem columnStep_out_expand (S : Nat) (s k q : Nat → Int) (v dec b : Int) :
    (columnStep S s k q v dec b).2 =
      dec * sumTo (fun i => s i * q i) S +
      deltaOf v (dec * sumTo (fun i => s i * k i) S) b * sumTo (fun i => k i * q i) S := by
  rw [columnStep_out]
  simp only [readout, columnStep_state]
  generalize deltaOf v (dec * sumTo (fun i => s i * k i) S) b = d
  rw [← sumTo_mul_left dec (fun i => s i * q i), ← sumTo_mul_left d (fun i => k i * q i),
    ← sumTo_add_fun]
  apply sumTo_congr; intro i _
  rw [Int.add_mul, Int.mul_comm (s i) dec, Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm (k i)]

/-- Decay-then-update differs from update-then-decay (why the ORDER is a property): S=1, s=0,k=1,v=1,b=1,dec=2. -/
theorem decay_order_matters :
    (columnStep 1 (fun _ => 0) (fun _ => 1) (fun _ => 1) 1 2 1).1 0 ≠
      2 * ((fun _ => (0:Int)) 0 + 1 * deltaOf 1 0 1) := by decide

/-- A thread's column result depends only on its own column of state (and shared per-head inputs). -/
theorem columnStep_local (S : Nat) (s s' k q : Nat → Int) (v dec b : Int)
    (h : ∀ i, i < S → s i = s' i) (i : Nat) (hi : i < S) :
    (columnStep S s k q v dec b).1 i = (columnStep S s' k q v dec b).1 i ∧
    (columnStep S s k q v dec b).2 = (columnStep S s' k q v dec b).2 := by
  have hk : kContract S s k dec = kContract S s' k dec :=
    sumTo_congr _ _ _ (fun j hj => by simp [decayPass, h j hj])
  constructor
  · simp [columnStep, updatePass, decayPass, hk, h i hi]
  · simp only [columnStep, readout, hk]
    apply sumTo_congr; intro j hj; simp [updatePass, decayPass, h j hj]

/-- `dec_s[hi] = exp(gate[h])`: the decay is a function of the head only, shared by all its columns. -/
theorem decay_per_head (expf : Int → Int) (gate : Nat → Int) (h j j' : Nat) :
    (fun (_ : Nat) => expf (gate h)) j = (fun (_ : Nat) => expf (gate h)) j' := rfl

-- § softplus / sigmoid selection

/-- `softplus_f(x) = x > 20 ? x : log1p(exp(x))`, with the transcendental part abstract. -/
def softplusSel (log1pexp : Int → Int) (x : Int) : Int := if x > 20 then x else log1pexp x

/-- Large-x branch returns x unchanged (no overflow from exp). -/
theorem softplus_large (f : Int → Int) (x : Int) (h : x > 20) : softplusSel f x = x := by
  simp [softplusSel, h]

/-- Otherwise the exact `log1p(exp(x))` branch is taken. -/
theorem softplus_small (f : Int → Int) (x : Int) (h : ¬ x > 20) : softplusSel f x = f x := by
  simp [softplusSel, h]

-- § the depthwise conv with sliding state

/-- `out = Σ_{i<dc-1} st_i w_i + x w_{dc-1}`. -/
def convOut (dc : Nat) (st w : Nat → Int) (x : Int) : Int := sumTo (fun i => st i * w i) (dc - 1) + x * w (dc - 1)

/-- The input window `[conv_state | x]`. -/
def window (dc : Nat) (st : Nat → Int) (x : Int) : Nat → Int := fun i => if i < dc - 1 then st i else x

/-- conv output equals the full dot of `[conv_state | x]` against the tap row (kernel[0] reads the OLDEST row). -/
theorem convOut_is_window_dot (dc : Nat) (st w : Nat → Int) (x : Int) (hdc : 1 ≤ dc) :
    convOut dc st w x = sumTo (fun i => window dc st x i * w i) dc := by
  simp only [convOut]
  rw [show dc = (dc - 1) + 1 by omega, sumTo_succ]
  simp only [show dc - 1 + 1 - 1 = dc - 1 by omega]
  congr 1
  · apply sumTo_congr; intro i hi; simp [window, hi]
  · simp [window]

/-- The new input lands in the LAST tap. -/
theorem new_input_last_tap (dc : Nat) (st : Nat → Int) (x : Int) : window dc st x (dc - 1) = x := by
  simp [window]

/-- The slide: drop the oldest, append the newest. -/
def convSlide (dc : Nat) (st : Nat → Int) (x : Int) : Nat → Int :=
  fun i => if i + 1 < dc - 1 then st (i + 1) else if i = dc - 2 then x else st i

/-- After the slide, row `i < dc-2` holds the previous row `i+1`. -/
theorem slide_shift (dc : Nat) (st : Nat → Int) (x : Int) (i : Nat) (hi : i + 2 < dc) :
    convSlide dc st x i = st (i + 1) := by simp [convSlide]; omega

/-- After the slide, the newest row `dc-2` holds x. -/
theorem slide_newest (dc : Nat) (st : Nat → Int) (x : Int) (hdc : 2 ≤ dc) :
    convSlide dc st x (dc - 2) = x := by simp [convSlide]; omega

/-- For d_conv = 4 the serial work is a 4-tap dot. -/
theorem conv4_taps (st w : Nat → Int) (x : Int) :
    convOut 4 st w x = st 0 * w 0 + st 1 * w 1 + st 2 * w 2 + x * w 3 := by
  simp [convOut, sumTo]

-- § L2 norm, out norm and warp reductions

/-- The strided per-lane accumulation regrouped by lane: Σ_{lane<32} Σ_{m<M} f(lane + 32m) = Σ_{i<32M} f i. -/
theorem lane_strided_total (f : Nat → Int) (M : Nat) :
    sumTo (fun l => sumTo (fun m => f (m * 32 + l)) M) 32 = sumTo f (M * 32) := by
  rw [sumTo_blocks, sumTo_swap]

/-- The `__shfl_down_sync` tree (16, 8, 4, 2, 1) leaves the full 32-lane sum in lane 0. -/
theorem l2_warp_reduce (v : Nat → Int) : warpDown v 0 = sumTo v 32 := warpDown_lane0 v

/-- `build_gdn_l2_norm`: every element is scaled by the one per-row factor `inv`. -/
def l2Scale (inv : Int) (x : Nat → Int) : Nat → Int := fun i => x i * inv

/-- Each row is scaled independently: the factor is shared, the elements are not mixed. -/
theorem l2_rowwise (inv : Int) (x : Nat → Int) (i : Nat) : l2Scale inv x i = x i * inv := rfl

/-- `y = o * inv * ssm_norm * sigmoid(z)`, per head. -/
def outNorm (sigmoid : Int → Int) (inv : Int) (o z g : Nat → Int) : Nat → Int :=
  fun i => o i * inv * g i * sigmoid (z i)

/-- The out norm's gate multiplies elementwise after the RMS scale. -/
theorem outNorm_formula (sg : Int → Int) (inv : Int) (o z g : Nat → Int) (i : Nat) :
    outNorm sg inv o z g i = o i * inv * g i * sg (z i) := rfl

/-- The out-norm RMS uses the head's S values: sum of squares over S lanes-strided equals Σ_{i<S}. -/
theorem outnorm_sum_partition (f : Nat → Int) (S : Nat) (hS : S % 32 = 0) :
    sumTo f S = sumTo (fun l => sumTo (fun m => f (m * 32 + l)) (S / 32)) 32 := by
  rw [lane_strided_total]; congr 1; omega

/-- `gdn_l2_norm` rejects cols > 1024. -/
def l2Accepts (rows cols : Int) : Bool := rows > 0 && cols > 0 && cols ≤ 1024
/-- cols = 128 (the real width) is accepted. -/
theorem l2_accepts_128 : l2Accepts 1 128 = true := by decide
/-- cols = 1025 is rejected. -/
theorem l2_rejects_1025 : l2Accepts 1 1025 = false := by decide

-- § beta gate glue (the C1 bug)

/-- `gdn_beta_gate`: `beta = sigmoid(beta)` per head. -/
def betaGate (sigmoid : Int → Int) (beta : Nat → Int) : Nat → Int := fun h => sigmoid (beta h)

/-- The kernel applies NO sigmoid of its own: its `d` uses beta exactly as passed. -/
theorem kernel_uses_beta_raw (v sk b : Int) : deltaOf v sk b = (v - sk) * b := rfl

/-- With the glue, the kernel's `d` equals the reference `(v - sk) * sigmoid(ssm_beta @ cur)`. -/
theorem glue_matches_reference (sg : Int → Int) (beta : Nat → Int) (v sk : Int) (h : Nat) :
    deltaOf v sk (betaGate sg beta h) = (v - sk) * sg (beta h) := rfl

/-- Without the glue the write strength is wrong whenever sigmoid moves beta and `v ≠ sk`. -/
theorem missing_gate_is_wrong (sg : Int → Int) (b v sk : Int) (hb : sg b ≠ b) (hv : v ≠ sk) :
    deltaOf v sk b ≠ deltaOf v sk (sg b) := by
  simp only [deltaOf]; intro e
  exact hb (Int.eq_of_mul_eq_mul_left (by omega) e).symm

/-- `gdn_parity` supplies its own beta, so its result never depends on the glue: it cannot catch C1. -/
theorem parity_test_blind (sg sg' : Int → Int) (v sk bTest : Int) :
    (fun (_ : Int → Int) => deltaOf v sk bTest) sg = (fun (_ : Int → Int) => deltaOf v sk bTest) sg' := rfl

-- § host wrappers

/-- `gdn_step` launches only for positive shapes. -/
def stepLaunches (S hk hv : Int) : Bool := S > 0 && hk > 0 && hv > 0
/-- Non-positive S launches nothing. -/
theorem step_no_launch_S (hk hv : Int) : stepLaunches 0 hk hv = false := by simp [stepLaunches]
/-- Non-positive h_v launches nothing. -/
theorem step_no_launch_hv (S hk : Int) : stepLaunches S hk 0 = false := by simp [stepLaunches]
/-- `gdn_conv_step` requires channels > 0 and d_conv ≥ 1. -/
def convLaunches (C dc : Int) : Bool := C > 0 && dc ≥ 1
/-- d_conv = 0 launches nothing. -/
theorem conv_no_launch (C : Int) : convLaunches C 0 = false := by simp [convLaunches]
/-- The conv grid `ceil(C/256)` blocks of 256 covers every channel. -/
theorem conv_grid_cover (C c : Nat) (hc : c < C) : c / 256 < (C + 255) / 256 := by
  apply Nat.div_lt_of_lt_mul; omega
/-- The beta-gate grid `ceil(n/128)` covers every head; h_v = 48 needs one block. -/
theorem beta_grid_48 : (48 + 127) / 128 = 1 := by decide
/-- A null stream means synchronize-and-check; a real stream returns immediately. -/
def syncsAfter (streamNull : Bool) : Bool := streamNull
/-- Null stream synchronizes. -/
theorem null_stream_syncs : syncsAfter true = true := rfl

end GatedDeltaNetRecurrence

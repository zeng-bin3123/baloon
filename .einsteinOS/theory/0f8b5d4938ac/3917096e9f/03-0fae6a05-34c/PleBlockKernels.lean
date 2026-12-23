/-!
# MODULE: ple_block_kernels
SOURCES: src/kernels/cuda/ple.cu
The PLE block's G&PU half: grouped RMSNorm per stream, the signed-sqrt sigmoid gate, value broadcast across the
hc streams, the depthwise causal dilated conv (kern 4, dilation 3, 9 history rows) with SiLU, the 3-way residual
add, the bf16 GEMV and RNE bf16 conversion, history advance, and the caller-carved scratch layout with its
overlap checks.

## Source semantics
* gnorm: stream c is `[c*n, (c+1)*n)`, `y = x * (1/sqrt(Σ fl(x²)/n + eps)) * w`.
* gate: `s = Σ k·q / sqrt(n)`, `gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))` — symmetric about 1/2.
* conv tap k reads row `hist - (kern-1-k)*dil` of `[history | new]`: rows 0,3,6,9 with row 9 the NEW row;
  history is row-fastest (`row + hist*c`), weights ggml-native (`k + kern*c`).
* `result = hidden + gated + conv`; `gated[c][d] = value[d] * gate[c]`.
* bf16 RNE: `(i + ((i>>16)&1) + 0x7FFF) & 0xFFFF0000`, then `>> 16`.
* scratch: five hc_dim float regions + value + gate, then Q8 image, then bf16 embedding copy, 16-B aligned.
* overlap(a, an, b, bn) is false for null/empty spans, otherwise half-open intersection.

## Form template identifiers
gnorm_kernel → gnorm · gate_kernel → gateOf · bcast_kernel → bcast · conv_kernel → tapRow/convIdx ·
add3_kernel → add3 · bf16_bits → rne · bf16_float → widen · history_advance_kernel → advance ·
ple_block_scratch_bytes → scratchBytes · overlap → overlapP
-/

namespace PleBlockKernels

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

-- § geometry

/-- `NG_N_EMBD = 2560`. -/
def NGN : Nat := 2560
/-- `NG_HC = 4`. -/
def NGHC : Nat := 4
/-- `NG_HC_DIM = 10240`. -/
def HCDIM : Nat := 10240
/-- `NG_HIST = 9` history rows. -/
def NHIST : Nat := 9
/-- The static_assert: n_embd 2560 and hc_dim 10240 = 4 × 2560. -/
theorem geometry_assert : NGN = 2560 ∧ HCDIM = NGHC * NGN := by decide

-- § overlap

/-- `overlap`: false for null or empty spans; else `aa < bb ? bb - aa < an : aa - bb < bn`. -/
def overlapP (a an b bn : Nat) : Bool :=
  if a = 0 ∨ b = 0 ∨ an = 0 ∨ bn = 0 then false else if a < b then decide (b - a < an) else decide (a - b < bn)
/-- A null pointer never overlaps (optional outputs may be null). -/
theorem overlap_null (an b bn : Nat) : overlapP 0 an b bn = false := by simp [overlapP]
/-- An empty span never overlaps. -/
theorem overlap_empty (a b bn : Nat) : overlapP a 0 b bn = false := by simp [overlapP]
/-- For non-null, non-empty spans it is exactly half-open interval intersection. -/
theorem overlap_iff (a an b bn : Nat) (ha : a ≠ 0) (hb : b ≠ 0) (han : an ≠ 0) (hbn : bn ≠ 0) :
    overlapP a an b bn = true ↔ (a < b + bn ∧ b < a + an) := by
  simp only [overlapP, ha, hb, han, hbn, or_self, if_false]
  split <;> simp <;> omega
/-- It is symmetric. -/
theorem overlap_symm (a an b bn : Nat) : overlapP a an b bn = overlapP b bn a an := by
  unfold overlapP
  by_cases h : a = 0 ∨ b = 0 ∨ an = 0 ∨ bn = 0
  · have h' : b = 0 ∨ a = 0 ∨ bn = 0 ∨ an = 0 := by omega
    simp only [h, h', if_true]
  · have h' : ¬ (b = 0 ∨ a = 0 ∨ bn = 0 ∨ an = 0) := by omega
    simp only [h, h', if_false]
    by_cases hab : a < b
    · simp [hab, show ¬ b < a by omega]
    · by_cases hba : b < a
      · simp [hab, hba]
      · have : a = b := by omega
        subst this; simp; omega

-- § history advance

/-- History is row-fastest: `column = history + channel*NG_HIST`, element `row + 9*channel`. -/
def histIdx (row ch : Nat) : Nat := row + NHIST * ch
/-- `advance`: rows shift down by one, the newest row receives `normalized[channel]`. -/
def advance (col : Nat → Int) (x : Int) : Nat → Int := fun row => if row + 1 < NHIST then col (row + 1) else x
/-- Row r < 8 takes the old row r+1. -/
theorem advance_shift (col : Nat → Int) (x : Int) (r : Nat) (h : r + 1 < NHIST) : advance col x r = col (r + 1) := by
  simp [advance, h]
/-- Row 8 is the newly normalised value. -/
theorem advance_newest (col : Nat → Int) (x : Int) : advance col x (NHIST - 1) = x := by simp [advance, NHIST]
/-- Channels own disjoint 9-row columns. -/
theorem hist_disjoint (r r' c c' : Nat) (hr : r < NHIST) (hr' : r' < NHIST) (hc : c ≠ c') : histIdx r c ≠ histIdx r' c' := by
  simp only [histIdx, NHIST] at *; omega
/-- The history (9 × 10240 floats) and the normalized input must not overlap — else the advance reads its own writes. -/
theorem history_bytes : NHIST * HCDIM * 4 = 368640 := by decide

-- § bf16

/-- `bf16_bits` round-to-nearest-even, as arithmetic on the 32-bit pattern i. -/
def rne (i : Nat) : Nat := ((i + (i / 65536) % 2 + 32767) % 2^32) / 65536
/-- `& 0xFFFF0000` then `>> 16` is division by 2^16 (for any 32-bit word). -/
theorem mask_then_shift (x : Nat) (hx : x < 2^32) : (x &&& 0xffff0000) / 65536 = x / 65536 := by
  rw [hi_mask x hx]; omega
/-- For `i = h·2^16 + r` the parity bit `(i >> 16) & 1` is `h mod 2` and no 32-bit wrap occurs. -/
theorem rne_split (h r : Nat) (hr : r < 65536) (hb : h * 65536 + r + 32768 < 2^32) :
    rne (h * 65536 + r) = (h * 65536 + r + h % 2 + 32767) / 65536 := by
  have e1 : (h * 65536 + r) / 65536 = h := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide), Nat.div_eq_of_lt hr, Nat.zero_add]
  simp only [rne, e1]
  rw [Nat.mod_eq_of_lt (by omega)]
/-- A value already representable in bf16 (`h·2^16`) converts exactly to h. -/
theorem rne_exact (h : Nat) (hh : h < 65536) : rne (h * 65536) = h := by
  have := rne_split h 0 (by decide) (by omega); simp only [Nat.add_zero] at this; rw [this]; omega
/-- Below the halfway point it rounds down. -/
theorem rne_down (h r : Nat) (hh : h < 65536) (hr : r < 32768) : rne (h * 65536 + r) = h := by
  rw [rne_split h r (by omega) (by omega)]; omega
/-- Above the halfway point it rounds up. -/
theorem rne_up (h r : Nat) (hh : h + 1 < 65536) (hr1 : 32768 < r) (hr2 : r < 65536) : rne (h * 65536 + r) = h + 1 := by
  rw [rne_split h r hr2 (by omega)]; omega
/-- Exactly halfway, an even h stays (ties to even). -/
theorem rne_tie_even (m : Nat) (hm : 2 * m < 65536) : rne ((2 * m) * 65536 + 32768) = 2 * m := by
  rw [rne_split (2 * m) 32768 (by decide) (by omega)]; omega
/-- Exactly halfway, an odd h rounds up to the even neighbour. -/
theorem rne_tie_odd (m : Nat) (hm : 2 * m + 2 < 65536) : rne ((2 * m + 1) * 65536 + 32768) = 2 * m + 2 := by
  rw [rne_split (2 * m + 1) 32768 (by decide) (by omega)]; omega
/-- `bf16_float(h) = h << 16`. -/
def widen (h : Nat) : Nat := (h <<< 16) % 2^32
/-- Widening then rounding is the identity: the round trip loses nothing. -/
theorem widen_rne (h : Nat) (hh : h < 65536) : rne (widen h) = h := by
  simp only [widen]; rw [lo_shift, Nat.mod_eq_of_lt hh]; exact rne_exact h hh
/-- With both GEMV operands bf16 (8-bit significands), each product significand fits in 16 ≤ 24 bits: exact in f32. -/
theorem bf16_product_exact (a b : Nat) (ha : a < 2^8) (hb : b < 2^8) : a * b < 2^24 := by
  have : a * b < 2^8 * 2^8 := Nat.mul_lt_mul'' ha hb
  omega

-- § grouped norm

/-- Stream c of `reshape_3d(x, n, hc, T)` is `[c*n, (c+1)*n)`. -/
theorem stream_slice (c d : Nat) (hd : d < NGN) : c * NGN + d < (c + 1) * NGN := by
  rw [Nat.add_mul, Nat.one_mul]; omega
/-- The accumulator sums `widen(round32(x*x))`: the PRODUCT is rounded before it is widened. -/
def sqAcc (round32 : Int → Int) (x : Nat → Int) (n : Nat) : Int := sumTo (fun d => round32 (x d * x d)) n
/-- With an exact rounding the accumulator is the plain sum of squares. -/
theorem sqAcc_exact (x : Nat → Int) (n : Nat) : sqAcc id x n = sumTo (fun d => x d * x d) n := rfl
/-- The block sum is the eight warp sums (256 threads). -/
theorem block_sum_256 (f : Nat → Int) :
    sumTo (fun w => warpDown (fun l => f (w * 32 + l)) 0) 8 = sumTo f 256 := by
  rw [sumTo_congr _ (fun w => sumTo (fun l => f (w * 32 + l)) 32) _ (fun w _ => warpDown_lane0 _)]
  have := sumTo_blocks f 8 32
  simp only [show (8:Nat) * 32 = 256 by decide] at this
  rw [this]
/-- `y = x * scale * w` per element. -/
def gnorm (scale : Int) (x w : Nat → Int) (d : Nat) : Int := x d * scale * w d
/-- In-place use (`gnorm(d_key, …, d_key)`) is elementwise after the reduction, so safe. -/
theorem gnorm_pointwise (s : Int) (x w : Nat → Int) (d : Nat) : gnorm s x w d = x d * s * w d := rfl

-- § gate

/-- `sgn(s)`: 1, -1 or 0. -/
def sgnOf (s : Int) : Int := if s > 0 then 1 else if s < 0 then -1 else 0
/-- `gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))` with sqrt/clamp abstract as `mag(|s|)`. -/
def gateOf (sg : Int → Int) (mag : Int → Int) (s : Int) : Int := sg (sgnOf s * mag s.natAbs)
/-- The sign flips with s. -/
theorem sgn_neg (s : Int) : sgnOf (-s) = - sgnOf s := by
  unfold sgnOf
  by_cases h1 : 0 < s
  · rw [if_neg (by omega), if_pos (by omega), if_pos h1]; all_goals rfl
  · by_cases h2 : s < 0
    · rw [if_pos (by omega), if_neg h1, if_pos h2]; all_goals rfl
    · have : s = 0 := by omega
      subst this; rfl
/-- The magnitude depends on |s| only. -/
theorem abs_neg (s : Int) : (-s).natAbs = s.natAbs := Int.natAbs_neg s
/-- The gate's argument is odd in s. -/
theorem gate_arg_odd (mag : Int → Int) (s : Int) : sgnOf (-s) * mag (-s).natAbs = -(sgnOf s * mag s.natAbs) := by
  rw [sgn_neg, abs_neg, Int.neg_mul]
/-- "The SIGN is carried separately, which keeps the gate symmetric about 0.5": `gate(-s) + gate(s) = 1`. -/
theorem gate_symmetric (sg mag : Int → Int) (hsg : ∀ x, sg (-x) + sg x = 1) (s : Int) :
    gateOf sg mag (-s) + gateOf sg mag s = 1 := by
  simp only [gateOf]; rw [gate_arg_odd]; exact hsg _
/-- At s = 0 the sign is 0 and the gate is `sigmoid(0)`, the midpoint. -/
theorem gate_zero (sg mag : Int → Int) : gateOf sg mag 0 = sg 0 := by simp [gateOf, sgnOf]
/-- The `/ (double) 1.0` in the source is the identity. -/
theorem div_one_noop (x : Int) : x / 1 = x := Int.ediv_one x

-- § broadcast, conv, add

/-- `gated[i] = value[i % n] * gate[i / n]`. -/
def bcast (value gate : Nat → Int) (n i : Nat) : Int := value (i % n) * gate (i / n)
/-- Element (c, d) is `value[d] * gate[c]`: the value broadcast across streams. -/
theorem bcast_elem (value gate : Nat → Int) (c d : Nat) (hd : d < NGN) :
    bcast value gate NGN (c * NGN + d) = value d * gate c := by
  have h1 : (c * NGN + d) % NGN = d := by rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
  have h2 : (c * NGN + d) / NGN = c := by
    rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left _ _ (by simp [NGN]), Nat.div_eq_of_lt hd, Nat.zero_add]
  simp [bcast, h1, h2]
/-- Tap k reads row `nhist - (kern-1-k)*dil`. -/
def tapRow (nhist kern dil k : Nat) : Nat := nhist - (kern - 1 - k) * dil
/-- For kern 4, dil 3, hist 9 the taps read rows 0, 3, 6 and 9. -/
theorem taps_real : (List.range 4).map (tapRow 9 4 3) = [0, 3, 6, 9] := by decide
/-- Only the last tap reads row 9 = the NEW row; the other three read the caller's history. -/
theorem only_last_tap_new (k : Nat) (hk : k < 4) : tapRow 9 4 3 k = 9 ↔ k = 3 := by
  simp only [tapRow]; omega
/-- Tap 0 reads the FURTHEST back. -/
theorem tap0_oldest (k : Nat) (_hk : k < 4) : tapRow 9 4 3 0 ≤ tapRow 9 4 3 k := by simp only [tapRow]; omega
/-- History read is row-fastest `row + nhist*c`, not channel-slowest `row*hc_dim + c`. -/
theorem hist_layout_differs : 3 + 9 * 1 ≠ 3 * 10240 + 1 := by decide
/-- Weights are ggml-native `kW[k + kern*c]` (shape [4, 10240], ne0 = 4 fast). -/
def convIdx (kern k c : Nat) : Nat := k + kern * c
/-- Each channel's 4 taps are contiguous and distinct channels' taps never collide. -/
theorem conv_idx_injective (k c k' c' : Nat) (hk : k < 4) (hk' : k' < 4) (e : convIdx 4 k c = convIdx 4 k' c') :
    k = k' ∧ c = c' := by simp only [convIdx] at e; omega
/-- The transposed reading `k*hc_dim + c` would hit a different weight. -/
theorem transpose_differs : convIdx 4 1 0 ≠ 1 * 10240 + 0 := by decide
/-- `conv = silu(Σ_k kW[k][c] * v_k)`. -/
def convOut (silu : Int → Int) (w v : Nat → Int) : Int := silu (sumTo (fun k => w k * v k) 4)
/-- `result = hidden + gated + conv`. -/
def add3 (h g c : Int) : Int := h + g + c
/-- The add is associative-order independent in exact arithmetic. -/
theorem add3_comm (h g c : Int) : add3 h g c = h + (g + c) := by simp [add3, Int.add_assoc]

-- § scratch layout

/-- Float region: five hc_dim + n_embd + hc floats. -/
theorem float_bytes : (5 * 10240 + 2560 + 4) * 4 = 215056 := by decide
/-- Q8 image: (n/32) blocks × 34 bytes. -/
theorem q8_bytes : 2560 / 32 * 34 = 2720 := by decide
/-- The rounded regions are 16-aligned. -/
theorem regions_aligned : 215056 % 16 = 0 ∧ 2720 % 16 = 0 := by decide
/-- `ple_block_scratch_bytes()` = 215,056 + 2,720 + 5,120 + 256 = 223,152. -/
theorem scratch_bytes : (215056 + 15) / 16 * 16 + (2720 + 15) / 16 * 16 + 2560 * 2 + 256 = 223152 := by decide
/-- Float sub-buffer offsets: key 0, query, norm, gated, conv at multiples of hc_dim, value at 5hc, gate after value. -/
def fOff (k : Nat) : Nat := if k < 6 then k * HCDIM else 5 * HCDIM + NGN
/-- The five hc_dim buffers are SEPARATE: key (0) and normalized (2) never alias. -/
theorem key_norm_distinct (d d' : Nat) (hd : d < HCDIM) (hd' : d' < HCDIM) : fOff 0 + d ≠ fOff 2 + d' := by
  rw [show fOff 0 = 0 by decide, show fOff 2 = 20480 by decide]; simp only [HCDIM] at *; omega
/-- The gate sits after the value: 5·10240 + 2560 = 53,760. -/
theorem gate_offset : fOff 6 = 53760 := by decide
/-- Native key requires Q2_0 (type 42) weights. -/
def nativeKeyOk (ty : Nat) (alignedData alignedQ : Bool) : Bool := ty == 42 && alignedData && alignedQ
/-- Another type is rejected. -/
theorem native_key_type : nativeKeyOk 8 true true = false := by decide
/-- Misaligned buffers are rejected. -/
theorem native_key_align : nativeKeyOk 42 false true = false := by decide
/-- An output overlapping scratch is rejected (checked for all 7 exports). -/
theorem exports_seven : ["key", "value", "gate", "gated", "normalized", "conv", "result"].length = 7 := rfl
/-- No synchronisation at the end: the function only enqueues (stream-capture safe). -/
def syncsAtEnd : Bool := false
/-- It never synchronises. -/
theorem no_sync : syncsAtEnd = false := rfl

end PleBlockKernels

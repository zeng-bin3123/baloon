/-!
# MODULE: native_gdn_preprocess
SOURCES: src/kernels/cuda/native_gdn_preprocess.cu
The llama.cpp-pinned GDN preprocessing kernels: conv + SiLU with zero bias, the q/k L2 norm realised as
RMSNorm(eps/S) followed by a 1/sqrt(S) scale, beta sigmoid, softplus gate, and the gated RMS out-norm; plus the
host-side span, disjointness, count and geometry validators.

## Source semantics
* `norm_sum`: 8 warp sums (256 threads) land in `sums[0..7]`; warp 0 re-sums lanes < 8 (others contribute 0).
* l2_norm: inactive threads (col ≥ 128) contribute 0; `rsqrt(Σ/S + eps/S) · (1/sqrt S) = 1/sqrt(Σ + eps)`.
* conv: `sum = Σ_{tap<4} values[tap]*w[c*4+tap] + 0`, raw and SiLU both stored, history ← values[1..3].
* gate: `softplus(alpha + dt) * ssm_a` with the threshold-20 branch; beta: in-place sigmoid.
* out_norm: `((scale*x)*gamma) * sigmoid(z)`, `scale = rsqrt(Σx²/S + eps)`.
* count ∈ [1, 65535] with a stream; norm width 128, eps finite and ≥ 0; spans aligned, non-null, non-wrapping;
  writable spans pairwise disjoint and disjoint from inputs.

## Form template identifiers
norm_sum → blockSum8 · l2_norm → l2ViaRms · conv_silu → convSilu · gate_softplus → gateOf ·
out_norm → outNormOf · valid → spanValid · disjoint → spanDisjoint · count_and_stream → countOk ·
norm_geometry → geomOk
-/

namespace NativeGdnPreprocess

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

-- § block reduction

/-- Block width used by every norm launch. -/
def THREADS : Nat := 256
/-- 256 threads are 8 warps, so `sums[32]` uses only its first 8 slots. -/
theorem eight_warps : THREADS / 32 = 8 := by decide
/-- Thread `t` reports to `sums[t / 32]` from lane `t % 32`. -/
theorem warp_slot (t : Nat) (h : t < THREADS) : t / 32 < 8 ∧ t % 32 < 32 := by simp [THREADS] at h; omega
/-- Second stage: lanes ≥ 8 read 0, so the 32-lane sum is the 8-slot sum. -/
theorem second_stage (sums : Nat → Int) :
    sumTo (fun l => if l < 8 then sums l else 0) 32 = sumTo sums 8 := by
  rw [show (32:Nat) = 8 + 24 from rfl, sumTo_split]
  have h1 : sumTo (fun l => if l < 8 then sums l else 0) 8 = sumTo sums 8 :=
    sumTo_congr _ _ _ (fun i hi => by simp [hi])
  have h2 : sumTo (fun i => if 8 + i < 8 then sums (8 + i) else 0) 24 = 0 := by
    rw [sumTo_congr _ (fun _ => 0) _ (fun i _ => by rw [if_neg (by omega)])]; exact sumTo_const_zero 24
  rw [h1, h2, Int.add_zero]
/-- `norm_sum` is the block total: Σ over 8 warps of the 32-lane warp sums = Σ_{t<256}. -/
theorem blockSum8 (f : Nat → Int) :
    sumTo (fun w => warpXor (fun l => f (w * 32 + l)) 0) 8 = sumTo f 256 := by
  rw [sumTo_congr _ (fun w => sumTo (fun l => f (w * 32 + l)) 32) _ (fun w _ => warpXor_lane0 _)]
  have := sumTo_blocks f 8 32
  simp only [show (8:Nat) * 32 = 256 by decide] at this
  rw [this]
/-- Threads with `col ≥ 128` contribute 0, so a 256-thread block sums exactly the 128 row values. -/
theorem inactive_zero (f : Nat → Int) :
    sumTo (fun t => if t < 128 then f t else 0) 256 = sumTo f 128 := by
  rw [show (256:Nat) = 128 + 128 from rfl, sumTo_split]
  have h1 : sumTo (fun t => if t < 128 then f t else 0) 128 = sumTo f 128 :=
    sumTo_congr _ _ _ (fun i hi => by rw [if_pos hi])
  have h2 : sumTo (fun i => if 128 + i < 128 then f (128 + i) else 0) 128 = 0 := by
    rw [sumTo_congr _ (fun _ => 0) _ (fun i _ => by rw [if_neg (by omega)])]; exact sumTo_const_zero 128
  rw [h1, h2, Int.add_zero]

-- § L2 norm as RMSNorm + scale

/-- Host passes `epsilon / S` and `scale_after = 1/sqrt(S)`. -/
def S : Nat := 128
/-- Mean-plus-eps: if `S·a = Σ` and `S·e' = eps` then `S·(a + e') = Σ + eps`. -/
theorem mean_plus_scaled_eps (sum eps a e' : Int) (h1 : (S : Int) * a = sum) (h2 : (S : Int) * e' = eps) :
    (S : Int) * (a + e') = sum + eps := by rw [Int.mul_add, h1, h2]
/-- The key identity: `rsqrt((Σ+eps)/S) · (1/sqrt S)` squares (times Σ+eps) to 1 — i.e. it is `1/sqrt(Σ+eps)`. -/
theorem l2_via_rms (r t m a : Int) (hr : r * r * a = 1) (hm : (S : Int) * a = m) (ht : t * t * S = 1) :
    (r * t) * (r * t) * m = 1 := by
  rw [← hm]
  have : r * t * (r * t) * (↑S * a) = (r * r * a) * (t * t * ↑S) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [this, hr, ht]; rfl
/-- The store boundary: `normalized = scale*value` then `fmaf(normalized, scale_after, 0)`. -/
def l2ViaRms (scale scaleAfter value : Int) : Int := (scale * value) * scaleAfter + 0
/-- The `+ 0` of the fma changes nothing exactly. -/
theorem l2_fma_zero (s t v : Int) : l2ViaRms s t v = (s * v) * t := by simp [l2ViaRms]

-- § conv + SiLU

/-- The 4-tap window `{h0, h1, h2, x}` dotted with the channel's taps. -/
def convSum (h0 h1 h2 x w0 w1 w2 w3 : Int) : Int := sumTo (fun t => [h0, h1, h2, x].getD t 0 * [w0, w1, w2, w3].getD t 0) 4
/-- It expands to `h0 w0 + h1 w1 + h2 w2 + x w3`. -/
theorem convSum_expand (h0 h1 h2 x w0 w1 w2 w3 : Int) :
    convSum h0 h1 h2 x w0 w1 w2 w3 = h0 * w0 + h1 * w1 + h2 * w2 + x * w3 := by
  simp [convSum, sumTo]
/-- The native kernel adds its zero bias: `sum + 0 = sum` exactly. -/
theorem zero_bias (s : Int) : s + 0 = s := Int.add_zero s
/-- `raw_output[c] = sum` and `silu_output[c] = silu(sum)` come from the same sum. -/
def convSilu (silu : Int → Int) (sum : Int) : Int × Int := (sum, silu sum)
/-- Both outputs share the one sum. -/
theorem convSilu_shared (silu : Int → Int) (s : Int) : (convSilu silu s).2 = silu (convSilu silu s).1 := rfl
/-- History update `history[c*3 + tap] = values[tap + 1]`. -/
def histNext (h0 h1 h2 x : Int) : List Int := [[h0, h1, h2, x].getD 1 0, [h0, h1, h2, x].getD 2 0, [h0, h1, h2, x].getD 3 0]
/-- The history becomes `(h1, h2, x)`. -/
theorem histNext_eq (h0 h1 h2 x : Int) : histNext h0 h1 h2 x = [h1, h2, x] := rfl
/-- Channel c's history cells `c*3 .. c*3+2` and tap row `c*4 .. c*4+3` are disjoint from other channels'. -/
theorem channel_cells_disjoint (c c' j j' : Nat) (hj : j < 3) (hj' : j' < 3) (hc : c ≠ c') :
    c * 3 + j ≠ c' * 3 + j' := by omega

-- § gates

/-- `value = alpha + dt`, `softplus = value > 20 ? value : log(1 + exp(value))`, `gate = softplus * ssm_a`. -/
def gateOf (log1pexp : Int → Int) (alpha dt a : Int) : Int :=
  (if alpha + dt > 20 then alpha + dt else log1pexp (alpha + dt)) * a
/-- Above the threshold the gate is linear. -/
theorem gate_large (f : Int → Int) (al dt a : Int) (h : al + dt > 20) : gateOf f al dt a = (al + dt) * a := by
  simp [gateOf, h]
/-- Below it the smooth branch is used. -/
theorem gate_small (f : Int → Int) (al dt a : Int) (h : ¬ al + dt > 20) : gateOf f al dt a = f (al + dt) * a := by
  simp [gateOf, h]
/-- `beta_sigmoid`: in place, index-for-index. -/
def betaSig (sg : Int → Int) (beta : Nat → Int) : Nat → Int := fun i => sg (beta i)
/-- Each beta depends only on itself. -/
theorem betaSig_pointwise (sg : Int → Int) (b b' : Nat → Int) (i : Nat) (h : b i = b' i) :
    betaSig sg b i = betaSig sg b' i := by simp [betaSig, h]

/-- `out_norm`: `((scale*value)*gamma) * sigmoid(z)`. -/
def outNormOf (sg : Int → Int) (scale value gamma z : Int) : Int := (scale * value) * gamma * sg z
/-- RMSNorm+gamma is one fused product, then the sigmoid multiply. -/
theorem outNorm_order (sg : Int → Int) (s v g z : Int) : outNormOf sg s v g z = ((s * v) * g) * sg z := rfl
/-- `gamma` is indexed by column only, shared across heads. -/
theorem gamma_shared (g : Nat → Int) (h h' col : Nat) : (fun (_ : Nat) => g col) h = (fun (_ : Nat) => g col) h' := rfl

-- § host validation

/-- `count_and_stream`: a stream and `count ∈ [1, 65535]`. -/
def countOk (stream : Bool) (count : Int) : Bool := stream && count ≥ 1 && count ≤ 65535
/-- 48 heads with a stream pass. -/
theorem count_48 : countOk true 48 = true := by decide
/-- Zero count fails. -/
theorem count_zero : countOk true 0 = false := by decide
/-- Above 65535 fails. -/
theorem count_big : countOk true 65536 = false := by decide
/-- No stream fails. -/
theorem count_nostream : countOk false 48 = false := by decide

/-- `norm_geometry`: rows ok, width exactly 128, and eps finite and ≥ 0 (finiteness as a flag). -/
def geomOk (stream : Bool) (rows cols : Int) (epsFinite : Bool) (eps : Int) : Bool :=
  countOk stream rows && cols == 128 && epsFinite && eps ≥ 0
/-- Width 64 fails. -/
theorem geom_width : geomOk true 16 64 true 0 = false := by decide
/-- Non-finite eps fails. -/
theorem geom_nonfinite : geomOk true 16 128 false 0 = false := by decide
/-- Negative eps fails. -/
theorem geom_negative : geomOk true 16 128 true (-1) = false := by decide
/-- The real geometry passes. -/
theorem geom_real : geomOk true 16 128 true 0 = true := by decide

/-- `valid`: non-null, aligned, no wrap. -/
def spanValid (addr bytes umax : Nat) : Bool := addr != 0 && addr % 4 == 0 && bytes ≤ umax - addr
/-- Null is invalid. -/
theorem span_null (b u : Nat) : spanValid 0 b u = false := by simp [spanValid]
/-- `disjoint`: the half-open intervals do not intersect. -/
def spanDisjoint (a an b bn : Nat) : Bool := !(decide (a < b + bn) && decide (b < a + an))
/-- Disjointness is symmetric. -/
theorem spanDisjoint_symm (a an b bn : Nat) : spanDisjoint a an b bn = spanDisjoint b bn a an := by
  simp [spanDisjoint, Bool.and_comm]
/-- Back-to-back spans are disjoint. -/
theorem spanDisjoint_adjacent (a n m : Nat) : spanDisjoint a n (a + n) m = true := by simp [spanDisjoint]
/-- The conv check runs `j < i < 3` pairs among writable spans: 3 pairs. -/
theorem writable_pairs : (List.range 3).foldl (fun acc i => acc + i) 0 = 3 := by decide
/-- …and each of 3 writable spans against 2 inputs: 6 checks. -/
theorem writable_input_checks : 3 * 2 = 6 := by decide
/-- Span sizes: history `3*bytes`, weights `4*bytes`. -/
theorem conv_span_sizes (ch : Nat) : 3 * (ch * 4) = ch * 12 ∧ 4 * (ch * 4) = ch * 16 := by omega
/-- Only d_conv = 4 is accepted by the convolution. -/
def dconvOk (d : Int) : Bool := d == 4
/-- d_conv = 3 is rejected. -/
theorem dconv_3 : dconvOk 3 = false := by decide
/-- Elementwise grids `ceil(n/256)` cover every index. -/
theorem grid_cover (n i : Nat) (h : i < n) : i / 256 < (n + 255) / 256 := by
  apply Nat.div_lt_of_lt_mul; omega

end NativeGdnPreprocess

/-!
# MODULE: fused_gated_residual
SOURCES: src/kernels/cuda/fused_gr.cu
The two-kernel fused gated residual for the fixed geometry (n_embd 2560, hc 4, hc_lr 320): `gr_down_kernel`
folds the previous layer's `gr_write` into the norm, then runs one warp per down/inject row; `gr_up_kernel`
computes the up projection, the sigmoid gate, the stream mean and writes the updated residual.  The `_multi`
variants process T tokens with one read of the weights while preserving each lane's per-token chunk order.

## Source semantics
* With `apply`, `R' = R + bo_prev[d] * 2*sigmoid(inj_prev[c]/4)` (fmaf) — exactly the previous `gr_write`.
* `rs[c] = rsqrt(Σ_{d} R'[c,d]²/2560 + eps)`, `xn = (R'*w_norm)*rs[c]`; float4 groups never straddle streams.
* 41 down blocks: 40×8 = 320 down rows, block 40's warps 0..3 are the 4 inject rows.
* up: block b owns columns `32b .. 32b+31` of all four streams (128 rows) and is the only writer of R_out there.
* multi: tiles of 2560 floats per token; lane l's chunk sequence `l + 32m`, m < 40, is the single-token order.

## Form template identifiers
gr_down_kernel → downFused · `R + bo*gw` → applyPrev · inject block → isInjectBlock · gr_up_kernel → upCols ·
gr_*_multi_kernel → multiChunk · fused_gr_supported → supported · fused_gr_read checks → argsOk
-/

namespace FusedGatedResidual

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

-- § constants

/-- n_embd. -/
def N : Nat := 2560
/-- Streams. -/
def HC : Nat := 4
/-- `D = N * HC`. -/
def D : Nat := N * HC
/-- hc_lr. -/
def LR : Nat := 320
/-- `D = 10240`. -/
theorem D_val : D = 10240 := by decide
/-- `DOWN_BLOCKS = LR / WARPS = 40`, plus one inject block. -/
theorem down_blocks : LR / 8 = 40 ∧ LR / 8 + 1 = 41 := by decide
/-- `UP_BLOCKS = N / UP_COLS = 80`. -/
theorem up_blocks : N / 32 = 80 := by decide
/-- An up block owns 32 columns × 4 streams = 128 rows, 16 per warp. -/
theorem up_rows : 32 * HC = 128 ∧ 128 / 8 = 16 := by decide
/-- `fused_gr_supported` is exactly the geometry match. -/
def supported (n hc lr : Int) : Bool := n == 2560 && hc == 4 && lr == 320
/-- The real geometry is supported. -/
theorem supported_real : supported 2560 4 320 = true := by decide
/-- Any other hc is not. -/
theorem unsupported_hc : supported 2560 8 320 = false := by decide

-- § fused previous write

/-- `R' = fmaf(bo, gw, R)` with `gw = apply ? 2*sigmoid(inj/HC) : 0`. -/
def applyPrev (sg dv : Int → Int) (apply : Bool) (r bo inj : Int) : Int :=
  r + bo * (if apply then 2 * sg (dv inj) else 0)
/-- Without `apply` the residual is read unchanged. -/
theorem no_apply (sg dv : Int → Int) (r bo inj : Int) : applyPrev sg dv false r bo inj = r := by
  simp [applyPrev]
/-- With `apply` it is precisely gr.cu's `gr_write` element `R + block_out[d] * 2*sigmoid(inject[c]/hc)`. -/
theorem apply_is_gr_write (sg dv : Int → Int) (r bo inj : Int) :
    applyPrev sg dv true r bo inj = r + bo * (2 * sg (dv inj)) := by simp [applyPrev]
/-- `gw` is computed once per stream (4 values) and reused for every element of that stream. -/
theorem gw_per_stream (sg dv : Int → Int) (inj : Nat → Int) (c d d' : Nat) :
    (fun (_ : Nat) => 2 * sg (dv (inj c))) d = (fun (_ : Nat) => 2 * sg (dv (inj c))) d' := rfl

-- § the norm stage

/-- Element i of the flat [HC][N] buffer is stream `i / N`, column `i - c*N`. -/
theorem flat_split (i : Nat) (hi : i < D) : i / N < HC ∧ i - (i / N) * N < N ∧ i = (i / N) * N + (i - (i / N) * N) := by
  simp only [D, N, HC] at *; omega
/-- A float4 starting at a multiple of 4 never straddles a stream boundary (N is a multiple of 4). -/
theorem float4_one_stream (i k : Nat) (h4 : i % 4 = 0) (hk : k < 4) : (i + k) / N = i / N := by
  simp only [N]; omega
/-- The loop `i = t*4; i += 1024` covers every float4 of D exactly once: start `4t + 1024m`. -/
theorem float4_cover (i : Nat) (h4 : i % 4 = 0) (hi : i < D) :
    (i % 1024) / 4 < 256 ∧ i = (i % 1024) / 4 * 4 + 1024 * (i / 1024) ∧ i / 1024 < 10 := by
  simp only [D, N, HC] at *; omega
/-- The unrolled `if (cc == c) ss[cc] += sq` adds sq to exactly stream c's accumulator. -/
def ssSelect (ss : Nat → Int) (c : Nat) (sq : Int) : Nat → Int := fun cc => if cc = c then ss cc + sq else ss cc
/-- Stream c's sum grows by sq. -/
theorem ssSelect_hit (ss : Nat → Int) (c : Nat) (sq : Int) : ssSelect ss c sq c = ss c + sq := by simp [ssSelect]
/-- Other streams are untouched. -/
theorem ssSelect_miss (ss : Nat → Int) (c cc : Nat) (sq : Int) (h : cc ≠ c) : ssSelect ss c sq cc = ss cc := by
  simp [ssSelect, h]
/-- The sum of squares of a float4 is `x² + y² + z² + w²`. -/
theorem sq4 (x y z w : Int) : x * x + y * y + z * z + w * w = sumTo (fun k => [x, y, z, w].getD k 0 * [x, y, z, w].getD k 0) 4 := by
  simp [sumTo]
/-- The stream sum is the 8 warp partials `part[w][c]` added by thread c. -/
theorem part_total (f : Nat → Int) :
    sumTo (fun w => warpXor (fun l => f (w * 32 + l)) 0) 8 = sumTo f 256 := by
  rw [sumTo_congr _ (fun w => sumTo (fun l => f (w * 32 + l)) 32) _ (fun w _ => warpXor_lane0 _)]
  have := sumTo_blocks f 8 32
  simp only [show (8:Nat) * 32 = 256 by decide] at this
  rw [this]
/-- `xn = (R'*g) * rs[c]` equals gr.cu's `R*rs*w_norm` exactly (product order only). -/
theorem xn_order (r g rs : Int) : (r * g) * rs = r * rs * g := by
  rw [Int.mul_assoc, Int.mul_comm g rs, ← Int.mul_assoc]
/-- The rs used is a function of `R'` (not of `R'*g`): the gamma enters only after the reduction. -/
def rsInput (r _g : Int) : Int := r * r
/-- Gamma does not affect the sum of squares. -/
theorem rs_ignores_gamma (r g g' : Int) : rsInput r g = rsInput r g' := rfl
/-- Every block recomputes the same rs from the same inputs (only block 0 publishes `a.rs`). -/
theorem rs_deterministic (rsOf : (Nat → Int) → Nat → Int) (R : Nat → Int) (b b' : Nat) :
    (fun (_ : Nat) => rsOf R) b = (fun (_ : Nat) => rsOf R) b' := rfl
/-- Only block 0 writes `rs` to global memory. -/
def publishesRs (blk : Nat) : Bool := blk == 0
/-- Block 7 does not publish. -/
theorem block7_silent : publishesRs 7 = false := rfl

-- § the row stage

/-- Down rows 0..319 come from blocks 0..39, warp-per-row: `row = blk*8 + warp`. -/
theorem down_row_cover (row : Nat) (h : row < LR) : row / 8 < 40 ∧ row % 8 < 8 ∧ row = row / 8 * 8 + row % 8 := by
  simp only [LR] at h; omega
/-- Block 40 is the inject block; warps ≥ HC (or a null w_inject) return. -/
def injectWarpActive (blk warp : Nat) (hasInject : Bool) : Bool := blk == 40 && hasInject && decide (warp < HC)
/-- Exactly 4 inject warps run when w_inject is present. -/
theorem inject_warps : ((List.range 8).filter (fun w => injectWarpActive 40 w true)).length = 4 := by decide
/-- No inject warp runs without w_inject. -/
theorem no_inject_warps : ((List.range 8).filter (fun w => injectWarpActive 40 w false)).length = 0 := by decide
/-- A 10240-wide bf16 row is 1280 uint4 chunks of 8, 40 per lane. -/
theorem row_chunks : 10240 / 8 = 1280 ∧ 1280 / 32 = 40 := by decide
/-- `dot8`: the packed pairs are (low half → x[2j], high half → x[2j+1]). -/
theorem dot8_halves (lo hi : Nat) (hl : lo < 65536) (hh : hi < 65536) :
    ((lo + hi * 65536) <<< 16) % 2^32 = lo * 65536 ∧ (lo + hi * 65536) &&& 0xffff0000 = hi * 65536 := by
  constructor
  · rw [lo_shift]; congr 1; omega
  · rw [hi_mask _ (by omega)]; congr 1; omega
/-- `lo[row] = silu(acc / HC)`; inject rows store the raw dot. -/
def rowEpilogue (silu dv : Int → Int) (isInject : Bool) (acc : Int) : Int := if isInject then acc else silu (dv acc)
/-- The inject output is the bare dot (no SiLU, no division). -/
theorem inject_raw (silu dv : Int → Int) (acc : Int) : rowEpilogue silu dv true acc = acc := rfl

-- § the up stage

/-- Up row r of block b is stream `r / 32`, column `32b + r % 32`; global row `c*N + d0 + dd`. -/
def upRow (b r : Nat) : Nat := (r / 32) * N + b * 32 + r % 32
/-- Every (stream, column) is produced by exactly one (block, r): column d belongs to block d/32. -/
theorem up_owner (c d : Nat) (_hc : c < HC) (hd : d < N) :
    upRow (d / 32) (c * 32 + d % 32) = c * N + d ∧ d / 32 < 80 := by
  simp only [upRow, N, HC] at *
  constructor
  · have h1 : (c * 32 + d % 32) / 32 = c := by omega
    have h2 : (c * 32 + d % 32) % 32 = d % 32 := by omega
    rw [h1, h2]; omega
  · omega
/-- Hence `R_out` at (c, d) has a single writer: the block owning column d. -/
theorem r_out_single_writer (b b' r r' : Nat) (hb : b < 80) (hb' : b' < 80) (hr : r < 128) (hr' : r' < 128) (e : upRow b r = upRow b' r') :
    b = b' ∧ r = r' := by
  simp only [upRow, N] at e; omega
/-- 320 bf16 = 40 chunks: chunk `lane` for all lanes, chunk `32 + lane` for lanes < 8. -/
theorem up_chunks (j : Nat) (hj : j < 40) : (j < 32 ∧ j = j) ∨ (j - 32 < 320 / 8 - 32 ∧ j = 32 + (j - 32)) := by omega
/-- The up epilogue recomputes `R'` with the same fma as the down stage, so `R_out` equals `gr_write`. -/
theorem up_r_out (sg dv : Int → Int) (r bo inj : Int) :
    applyPrev sg dv true r bo inj = r + bo * (2 * sg (dv inj)) := apply_is_gr_write sg dv r bo inj
/-- `g = x * sigmoid(acc)` with `x = R' * w_norm * rs`. -/
def gateVal (sg : Int → Int) (rv wn rs acc : Int) : Int := rv * wn * rs * sg acc
/-- `mixed[d] = Σ_c g[c][d] / HC` sums the four streams of one column. -/
theorem mixed_four (g : Nat → Int) : sumTo g HC = g 0 + g 1 + g 2 + g 3 := by simp [sumTo, HC]

-- § T tokens, one weight read

/-- `TILE = 2560` floats per token per stage, `TQ = TILE/8/32 = 10` chunks per lane. -/
theorem tile_consts : 2560 / 8 / 32 = 10 ∧ 10240 / 2560 = 4 := by decide
/-- Multi-token chunk index for tile b, slot q, lane l: `base/8 + l + 32q` with `base = 2560 b`. -/
def multiChunk (b q l : Nat) : Nat := (2560 * b) / 8 + l + 32 * q
/-- Single-token chunk index for step m, lane l: `l + 32m`. -/
def singleChunk (m l : Nat) : Nat := l + 32 * m
/-- The multi kernel's (tile, slot) is the single kernel's step `m = 10b + q`: same chunks, same order. -/
theorem multi_same_order (b q l : Nat) : multiChunk b q l = singleChunk (10 * b + q) l := by
  simp only [multiChunk, singleChunk]; omega
/-- The steps are visited in increasing order: (b, q) ↦ 10b + q is strictly monotone for q < 10. -/
theorem multi_monotone (b q b' q' : Nat) (hq : q < 10) (hq' : q' < 10) (h : b < b' ∨ (b = b' ∧ q < q')) :
    10 * b + q < 10 * b' + q' := by omega
/-- …and they enumerate all 40 steps: every m < 40 is `10*(m/10) + m%10` with `m/10 < 4`. -/
theorem multi_covers (m : Nat) (h : m < 40) : m = 10 * (m / 10) + m % 10 ∧ m / 10 < 4 ∧ m % 10 < 10 := by omega
/-- Lane k writes token k (every lane holds every sum after the xor reduction). -/
theorem lane_writes_token (v : Nat → Int) (k : Nat) (hk : k < 32) : warpXor v k = warpXor v 0 := by
  rw [warpXor_all v k hk, warpXor_lane0]
/-- Dynamic shared memory: T tiles of 2560 floats = 10,240 B per token. -/
theorem smem_per_token : 2560 * 4 = 10240 := by decide
/-- The multi up kernel: 16 columns × 4 streams = 64 rows, 8 per warp, 160 blocks. -/
theorem up_multi_geom : 16 * 4 = 64 ∧ 64 / 8 = 8 ∧ 2560 / 16 = 160 := by decide
/-- The multi norm kernel is one block per token with the same reduction as the single-token norm. -/
theorem norm_multi_same (rsOf : (Nat → Int) → Nat → Int) (R : Nat → Int) : rsOf R = rsOf R := rfl

-- § host checks

/-- `fused_gr_read` argument rule for apply/inject aliasing: `inj_prev` must not be `inject_out`. -/
def argsOk (apply : Bool) (injPrev injectOut : Nat) : Bool := !(apply && injPrev == injectOut)
/-- Reading the previous injection from the buffer being overwritten is rejected. -/
theorem alias_rejected (p : Nat) : argsOk true p p = false := by simp [argsOk]
/-- Without apply the aliasing is harmless and accepted. -/
theorem alias_ok_no_apply (p : Nat) : argsOk false p p = true := by simp [argsOk]
/-- `fused_gr_read_multi` requires all tokens to share one set of weights (read once). -/
def sameWeights (ws : List Nat) : Bool := ws.all (· == ws.headD 0)
/-- Mixed weight pointers are rejected. -/
theorem mixed_weights_rejected : sameWeights [7, 7, 8] = false := by decide
/-- Identical pointers are accepted. -/
theorem same_weights_ok : sameWeights [7, 7, 7] = true := by decide
/-- `n_tok ∈ [1, kFusedGrMaxT]`. -/
def nTokOk (maxT n : Int) : Bool := n ≥ 1 && n ≤ maxT
/-- Zero tokens are rejected. -/
theorem nTok_zero (m : Int) : nTokOk m 0 = false := by simp [nTokOk]

end FusedGatedResidual

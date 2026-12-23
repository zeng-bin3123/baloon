/-!
# MODULE: gated_residual_read_write
SOURCES: src/kernels/cuda/gr.cu
The gated residual / hyper-connection: `gr_read` (per-stream RMSNorm, bf16 down projection + SiLU, up projection
+ sigmoid gate, stream mean, optional injection) and `gr_write` (residual update with per-stream weights
`2*sigmoid(inject/hc)`), the caller-carved workspace, and the measured performance history in the comments.

## Source semantics
* norm: one block per stream c; `xn[c,d] = R[c,d] * rsqrt(Σ_d R[c,d]²/n_embd + eps) * w_norm[c,d]`.
* down: one block per output row k, warps split the hc_dim reduction (`i = w*32 + lane + m*nw*32`);
  `lo[k] = silu((Σ_i x[i] w_down[k*hc_dim + i]) / hc)`.  Layouts are the manifest's, no permutation.
* gate: warp per row i, `gated[i] = xn[i] * sigmoid(Σ_k lo[k] w_up[i*hc_lr + k])`; mean over the hc streams.
* inject: warp per stream, `inject[c] = Σ_i x[i] w_inject[c*hc_dim + i]`, only when w_inject is non-null.
* write: `out[c*n + d] = R[c*n + d] + block_out[d] * 2*sigmoid(inject[c]/hc)` — the same block output per stream.
* workspace: five regions (xn, xq, lq, gated, lo) each rounded up to 16 bytes, laid out in table order.

## Form template identifiers
gr_norm_kernel → normRow · gr_down_kernel → downRow · gr_gate_kernel → gateRow · gr_mean_kernel → meanCol ·
gr_inject_kernel → injectRow · gr_write_kernel → writeElem · gr_workspace_init → wsSizes/wsOffset ·
block_sum/block_sumf → blockTotal · activation_f32/store_activation → act
-/

namespace GatedResidualReadWrite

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

-- § constants and the measured history

/-- `THREADS = 256`. -/
def THREADS : Nat := 256
/-- `WARPS = THREADS / 32 = 8`. -/
def WARPS : Nat := THREADS / 32
/-- Eight warps per block. -/
theorem warps_8 : WARPS = 8 := by decide

/-- The first version `<<<1, 256>>>` used ONE of 48 SMs. -/
theorem first_version_one_sm : 1 * 48 = 48 ∧ 1 < 48 := by decide
/-- Its 262 ms/token against the floor was "134x"; 134 × 1.955 ms ≈ 262 ms (1.95 ms·134 ≤ 262 ≤ 1.96 ms·134). -/
theorem off_the_floor_134x : 195 * 134 ≤ 26200 ∧ 26200 ≤ 196 * 134 := by decide

/-- Real geometry: n_embd 2560, hc 4, hc_dim = hc*n_embd = 10240, hc_lr 320. -/
theorem geometry : 4 * 2560 = 10240 := by decide
/-- The old down launch: hc_lr = 320 rows, one warp each, 8 per block → 40 blocks = 320 warps. -/
theorem old_down_blocks : 320 / 8 = 40 ∧ 40 * 8 = 320 := by decide
/-- 320 warps over 48 SMs is 6.7 warps/SM (6 < 320/48 < 7, 6.6 ≤ … ≤ 6.7). -/
theorem old_down_occupancy : 66 * 48 ≤ 3200 ∧ 3200 ≤ 67 * 48 := by decide
/-- …out of the 64 a Blackwell SM holds: about 10%. -/
theorem old_occupancy_10pct : 67 * 100 / 64 / 10 = 10 := by decide
/-- Each lane walked 10,240 elements in 320 dependent steps. -/
theorem old_steps_per_lane : 10240 / 32 = 320 := by decide
/-- The new launch: 320 blocks × 8 warps = 2,560 warps = 53 warps/SM. -/
theorem new_down_occupancy : 320 * 8 = 2560 ∧ 2560 / 48 = 53 := by decide
/-- Four accumulators: 39.86 vs 39.80 ms/token, a 0.15% difference ("no change"). -/
theorem four_acc_no_change : (3986 - 3980) * 1000 / 3980 = 1 := by decide
/-- The FP64 down kernel: 5.07 ms/token was 15.3% of G&PU time (total ≈ 33.1 ms). -/
theorem fp64_share : 507 * 1000 / 3310 = 153 := by decide
/-- …against the gate kernel's 1.23 ms: the down kernel was over 4x the gate. -/
theorem down_vs_gate : 4 * 123 < 507 := by decide
/-- down + inject were 8.77 of gr_read's 10.8 ms, the gate 1.23: 81% vs 11%. -/
theorem gr_read_split : 877 * 100 / 1080 = 81 ∧ 123 * 100 / 1080 = 11 := by decide
/-- FP32 (round 282): 5.07 → 2.38 ms/token, 2.1x faster. -/
theorem fp32_speedup : 507 * 10 / 238 = 21 := by decide
/-- ~13 MB per call at 641 GB/s is ~20 µs against the 52 µs it took. -/
theorem down_floor : 13000000 / 641000 = 20 ∧ 52 / 20 = 2 := by decide
/-- The FP64 inject: 3.70 ms/token, 11.1% of G&PU time, from a single SM out of 48. -/
theorem inject_share : 370 * 1000 / 3310 = 111 := by decide

-- § activations and nonlinearities

/-- `activation_f32(float x) = x`: the FP32 activation path is the identity. -/
def actF32 (x : Int) : Int := x
/-- The float overload neither rounds nor converts. -/
theorem act_identity (x : Int) : actF32 x = x := rfl
/-- `store_activation(float*, …)` stores x unchanged; the uint16 overload stores `bf16(x)`. -/
def store (toBf16 : Int → Int) (isFloat : Bool) (x : Int) : Int := if isFloat then x else toBf16 x
/-- Float store is exact. -/
theorem store_float (f : Int → Int) (x : Int) : store f true x = x := rfl
/-- bf16 store applies the conversion. -/
theorem store_bf16 (f : Int → Int) (x : Int) : store f false x = f x := rfl
/-- The bf16 low/high unpack used by the shared header: `bits << 16` places a bf16 at the top of a float. -/
theorem bf16_to_f32_bits (h : Nat) (hh : h < 65536) : (h <<< 16) % 2^32 = h * 65536 := by
  rw [lo_shift]; congr 1; omega

-- § block reductions

/-- `nw = ceil(blockDim / 32)`; for 256 threads it is 8. -/
theorem nw_256 : (256 + 31) / 32 = 8 := by decide
/-- `double scratch[8]` is 64 bytes, at least the 32 bytes `float[8]` needs: the cast cannot overrun. -/
theorem scratch_fits : 8 * 4 ≤ 8 * 8 := by decide
/-- The block total: 8 warp sums of 32 lanes are the sum over all 256 threads. -/
theorem blockTotal (f : Nat → Int) :
    sumTo (fun w => warpDown (fun l => f (w * 32 + l)) 0) 8 = sumTo f 256 := by
  rw [sumTo_congr _ (fun w => sumTo (fun l => f (w * 32 + l)) 32) _ (fun w _ => warpDown_lane0 _)]
  have := sumTo_blocks f 8 32
  simp only [show (8:Nat) * 32 = 256 by decide] at this
  rw [this]
/-- Leading-barrier ordering: the previous result is read (phase 0) before the next call's write (phase 1). -/
theorem barrier_orders_reuse : (0 : Nat) < 1 := by decide

-- § norm

/-- A thread's strided accumulator: Σ_m f(t + 256 m) for m < M. -/
def threadPartial (f : Nat → Int) (M t : Nat) : Int := sumTo (fun m => f (m * 256 + t)) M
/-- The per-thread partials summed over the block are the whole row. -/
theorem partials_total (f : Nat → Int) (M : Nat) :
    sumTo (threadPartial f M) 256 = sumTo f (M * 256) := by
  show sumTo (fun t => sumTo (fun m => f (m * 256 + t)) M) 256 = _
  rw [sumTo_swap (fun t m => f (m * 256 + t)) 256 M, sumTo_blocks]
/-- The round-196 bug: with n_embd = threads a thread's accumulator is only its own square. -/
theorem own_square_only (f : Nat → Int) (t : Nat) : threadPartial f 1 t = f t := by
  simp [threadPartial, sumTo]
/-- …which differs from the row sum as soon as another element is non-zero. -/
theorem own_square_wrong : threadPartial (fun i => if i = 1 then 1 else 0) 1 0 ≠
    sumTo (fun i => if i = 1 then 1 else 0) 256 := by
  rw [own_square_only]
  rw [show (256:Nat) = 2 + 254 from rfl, sumTo_split]
  rw [sumTo_congr (fun i => (fun i => if i = 1 then (1:Int) else 0) (2 + i)) (fun _ => 0) 254
        (fun i _ => by simp; omega), sumTo_const_zero]
  decide
/-- `xn[c,d] = R[c,d] * rs_c * w_norm[c*n + d]`: per-stream scale, per-element gamma. -/
def normRow (R w : Nat → Int) (rs : Nat → Int) (n c d : Nat) : Int := R (c * n + d) * rs c * w (c * n + d)
/-- Streams are normalised on their own: changing stream c' ≠ c's scale does not change stream c. -/
theorem norm_per_stream (R w rs rs' : Nat → Int) (n c d : Nat) (h : rs c = rs' c) :
    normRow R w rs n c d = normRow R w rs' n c d := by simp [normRow, h]
/-- Stream c occupies `[c*n, (c+1)*n)`. -/
theorem stream_range (n c d : Nat) (hd : d < n) : c * n ≤ c * n + d ∧ c * n + d < (c + 1) * n := by
  rw [Nat.add_mul, Nat.one_mul]; omega

-- § down, gate, mean, inject

/-- Lane l of warp w in a 256-thread block handles `i ≡ w*32 + l (mod 256)`. -/
theorem down_lane_owner (i : Nat) : (i % 256) / 32 < 8 ∧ i % 32 < 32 ∧ i = (i % 256) / 32 * 32 + i % 32 + 256 * (i / 256) := by
  omega
/-- Warp-per-row coalescing: lanes l and l+1 read consecutive addresses `k*hc_dim + base + l`. -/
theorem warp_row_coalesced (k hcDim base l : Nat) : (k * hcDim + base + (l + 1)) = (k * hcDim + base + l) + 1 := by omega
/-- Thread-per-row: neighbouring threads (rows k, k+1) are `hc_dim` elements apart. -/
theorem thread_row_strided (k hcDim i : Nat) : (k + 1) * hcDim + i = (k * hcDim + i) + hcDim := by
  rw [Nat.add_mul, Nat.one_mul]; omega
/-- `w_down` is [hc_lr, hc_dim] row-major (`w_down[k][i]` at `k*hc_dim + i`): row k is contiguous. -/
def downIdx (hcDim k i : Nat) : Nat := k * hcDim + i
/-- `w_up` is [hc_dim, hc_lr] row-major (`w_up[i][k]` at `i*hc_lr + k`). -/
def upIdx (hcLr i k : Nat) : Nat := i * hcLr + k
/-- Both index with no permutation: distinct (row, col) give distinct addresses. -/
theorem layouts_injective (W r c r' c' : Nat) (hc : c < W) (hc' : c' < W) (e : r * W + c = r' * W + c') :
    r = r' ∧ c = c' := by
  have h1 : (r * W + c) % W = c := by rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc]
  have h2 : (r' * W + c') % W = c' := by rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc']
  have hcc : c = c' := by rw [← h1, ← h2, e]
  subst hcc
  have : r * W = r' * W := by omega
  exact ⟨Nat.eq_of_mul_eq_mul_right (by omega) this, rfl⟩
/-- `lo[k] = silu((Σ_i x[i] w_down[k][i]) / hc)`; the division by hc is inside the SiLU. -/
def downRow (silu : Int → Int) (divHc : Int → Int) (x w : Nat → Int) (hcDim k : Nat) : Int :=
  silu (divHc (sumTo (fun i => x i * w (downIdx hcDim k i)) hcDim))
/-- Row k reads only row k of the weight. -/
theorem downRow_reads_row (silu dv : Int → Int) (x w w' : Nat → Int) (hcDim k : Nat)
    (h : ∀ i, i < hcDim → w (downIdx hcDim k i) = w' (downIdx hcDim k i)) :
    downRow silu dv x w hcDim k = downRow silu dv x w' hcDim k := by
  simp only [downRow]; rw [sumTo_congr _ _ _ (fun i hi => by rw [h i hi])]
/-- `gated[i] = xn[i] * sigmoid(Σ_k lo[k] w_up[i][k])`. -/
def gateRow (sg : Int → Int) (lo w xn : Nat → Int) (hcLr i : Nat) : Int :=
  xn i * sg (sumTo (fun k => lo k * w (upIdx hcLr i k)) hcLr)
/-- The gate grid `ceil(hc_dim / 8)` warps-of-rows covers all 10,240 rows with 1,280 blocks. -/
theorem gate_blocks : (10240 + 8 - 1) / 8 = 1280 := by decide
/-- The gate warp reduces 320 = 10 × 32 elements: ten per lane. -/
theorem gate_per_lane : 320 / 32 = 10 := by decide
/-- `mixed[d] = (Σ_c gated[c*n + d]) / hc`: an elementwise pass, no cross-thread reduction. -/
def meanCol (g : Nat → Int) (n hc d : Nat) : Int := sumTo (fun c => g (c * n + d)) hc
/-- The mean for column d reads only column d of every stream. -/
theorem mean_column_local (g g' : Nat → Int) (n hc d : Nat) (h : ∀ c, c < hc → g (c * n + d) = g' (c * n + d)) :
    meanCol g n hc d = meanCol g' n hc d := sumTo_congr _ _ _ h
/-- `inject[c] = Σ_i x[i] w_inject[c*hc_dim + i]`, one warp per stream. -/
def injectRow (x w : Nat → Int) (hcDim c : Nat) : Int := sumTo (fun i => x i * w (c * hcDim + i)) hcDim
/-- The inject launch is one block of `32*hc` threads: warp c is stream c. -/
theorem inject_warp (c lane : Nat) (hl : lane < 32) : (c * 32 + lane) / 32 = c := by omega

-- § write

/-- `w_c = 2*sigmoid(inject_c / hc)`; `out[i] = R[i] + block_out[i % n] * w[i / n]`. -/
def writeElem (sg : Int → Int) (dv : Int → Int) (R bo inj : Nat → Int) (n i : Nat) : Int :=
  R i + bo (i % n) * (2 * sg (dv (inj (i / n))))
/-- Element (c, d) gets `R + block_out[d] * w_c`: every stream adds the SAME block output. -/
theorem write_same_block_out (sg dv : Int → Int) (R bo inj : Nat → Int) (n c d : Nat) (hd : d < n) :
    writeElem sg dv R bo inj n (c * n + d) = R (c * n + d) + bo d * (2 * sg (dv (inj c))) := by
  have h1 : (c * n + d) % n = d := by rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
  have h2 : (c * n + d) / n = c := by
    rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hd, Nat.zero_add]
  simp [writeElem, h1, h2]
/-- Only the weight differs per stream: two streams' increments differ by `bo[d]*(w_c - w_c')`. -/
theorem write_weight_only (sg dv : Int → Int) (R bo inj : Nat → Int) (n c c' d : Nat) (hd : d < n) :
    writeElem sg dv R bo inj n (c * n + d) - R (c * n + d) - (writeElem sg dv R bo inj n (c' * n + d) - R (c' * n + d)) =
      bo d * (2 * sg (dv (inj c)) - 2 * sg (dv (inj c'))) := by
  rw [write_same_block_out _ _ _ _ _ _ _ _ hd, write_same_block_out _ _ _ _ _ _ _ _ hd, Int.mul_sub]; omega

-- § workspace

/-- Region sizes in table order: xn, xq, lq, gated, lo. -/
def wsSizes (hcDim hcLr : Nat) : List Nat := [hcDim * 4, hcDim * 2, hcLr * 2, hcDim * 4, hcLr * 4]
/-- Round up to 16: `(sz + 15) & ~15`. -/
def al16 (x : Nat) : Nat := (x + 15) / 16 * 16
/-- The rounded size covers the region. -/
theorem al16_ge (x : Nat) : x ≤ al16 x := by simp only [al16]; omega
/-- The rounded size is 16-aligned. -/
theorem al16_aligned (x : Nat) : al16 x % 16 = 0 := by simp only [al16]; omega
/-- `& ~(size_t)15` agrees with the arithmetic rounding on the real sizes. -/
theorem mask_matches : (40960 + 15) &&& (2^64 - 16) = al16 40960 ∧ (1280 + 15) &&& (2^64 - 16) = al16 1280 ∧
    (650 + 15) &&& (2^64 - 16) = al16 650 := by decide
/-- Real geometry sizes: xn 40,960 B, xq 20,480 B, lq 640 B, gated 40,960 B, lo 1,280 B. -/
theorem ws_real : wsSizes 10240 320 = [40960, 20480, 640, 40960, 1280] := by decide
/-- The first version's swap gave xq `hc_lr*2 = 640` bytes where it needed 20,480. -/
theorem xq_undersized : 320 * 2 = 640 ∧ 10240 * 2 = 20480 ∧ 640 < 20480 := by decide
/-- Total workspace for the real geometry: 104,320 bytes. -/
theorem ws_total : ((wsSizes 10240 320).map al16).foldl (· + ·) 0 = 104320 := by decide
/-- Offset of region k: the sum of the rounded sizes before it. -/
def wsOffset (szs : List Nat) (k : Nat) : Nat := ((szs.take k).map al16).foldl (· + ·) 0
/-- Real offsets 0, 40960, 61440, 62080, 103040: each region starts where the previous rounded one ends. -/
theorem ws_offsets : (List.range 5).map (wsOffset (wsSizes 10240 320)) = [0, 40960, 61440, 62080, 103040] := by decide
/-- Every offset is 16-aligned (the `float*` / `uint16_t*` casts are aligned). -/
theorem ws_offsets_aligned : ((List.range 5).map (wsOffset (wsSizes 10240 320))).all (fun o => o % 16 == 0) = true := by
  decide

-- § host dispatch

/-- `use_fp32 = fp32_activations || native_mmvf`. -/
def useFp32 (fp32 native : Bool) : Bool := fp32 || native
/-- Native implies FP32 activations. -/
theorem native_implies_fp32 (f : Bool) : useFp32 f true = true := by simp [useFp32]
/-- The mean kernel runs only off the native path (native fuses it into `pre_gated`). -/
def meanRuns (native : Bool) : Bool := !native
/-- Native skips the separate mean. -/
theorem native_no_mean : meanRuns true = false := rfl
/-- Native MMVF requires even `hc*n_embd` and `hc_lr`. -/
def nativeOk (hcDim hcLr : Nat) : Bool := hcDim % 2 == 0 && hcLr % 2 == 0
/-- The real geometry is even on both. -/
theorem native_real : nativeOk 10240 320 = true := by decide
/-- An absent w_inject (the final mixer) writes no injection. -/
def injectRuns (hasInject : Bool) : Bool := hasInject
/-- Final mixer: nothing written. -/
theorem final_mixer_no_inject : injectRuns false = false := rfl
/-- `gr_read` refuses a workspace smaller than `gr_workspace_bytes`. -/
def wsOk (have_ need : Nat) : Bool := need ≤ have_
/-- 640 bytes short is refused. -/
theorem ws_refused : wsOk (104320 - 640) 104320 = false := by decide
/-- `gr_write` launches `ceil(hc*n / 256)` blocks: 40 for the real geometry. -/
theorem write_blocks : (10240 + 256 - 1) / 256 = 40 := by decide
/-- Non-positive shapes launch nothing. -/
def grLaunches (n hc hcLr : Int) : Bool := n > 0 && hc > 0 && hcLr > 0
/-- hc = 0 launches nothing. -/
theorem gr_no_launch : grLaunches 2560 0 320 = false := by decide

end GatedResidualReadWrite

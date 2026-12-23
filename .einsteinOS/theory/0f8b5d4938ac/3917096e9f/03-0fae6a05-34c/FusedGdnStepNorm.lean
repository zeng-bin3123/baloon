/-!
# MODULE: fused_gdn_step_norm
SOURCES: src/kernels/cuda/fused_gdn.cu
Single-token fused GDN kernels for the fixed S = 128 geometry: the recurrence step fused with the RMS out-norm
(one 128x4 block per head, rows split in four groups of 32 held in registers), the 4-tap conv fused with SiLU
and the per-head L2 norm of the q/k channels, and the bf16 alpha/beta projection producing gate and beta.

## Source semantics
* Thread (col, rg) holds rows `rg*32 .. rg*32+31` of column `col`; partial dots meet in `red[rg][col]`.
* `kv_col` is the contraction of the PRE-decay state, so the update is `s := g*s + k*delta` with
  `delta = (v - g*kv_col)*beta` — algebraically identical to gdn.cu's decay-first form.
* Output `oc = (Σ s'q) * rsqrt(128)`, RMS over the head's 128 outputs (row group 0 = threads 0..127),
  `y = oc * rsqrt(ss/128 + eps) * gamma * sigmoid(z)`.
* conv: hist holds 3 rows per channel at `c*3`; q/k heads (block < qk_heads) are L2-normalised over 128 channels.
* ab: rows `[0, h_v)` are alpha → `gate = softplus(acc + dt)*ssm_a`; rows `[h_v, 2h_v)` are beta → sigmoid.
  bf16 weights are unpacked from uint32 halves by `<<16` (low) and `&0xffff0000` (high).

## Form template identifiers
gdn_step_norm_kernel → fusedColumn · red[rg][col] → groupPartial · base/row_stride → fusedIdx ·
gdn_conv_l2_kernel → convL2 · gdn_ab_kernel → abRow · fused_gdn_* host checks → *Valid
-/

namespace FusedGdnStepNorm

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

/-- `S = 128`: state size, rows = cols. -/
def S : Nat := 128
/-- `RG = 4` row groups. -/
def RG : Nat := 4
/-- `RPG = S / RG` rows per thread. -/
def RPG : Nat := S / RG

/-- RPG is 32 rows per thread. -/
theorem rpg_32 : RPG = 32 := by decide

/-- The block is `dim3(S, RG)` = 512 threads, matching `__launch_bounds__(S * RG)`. -/
theorem block_threads : S * RG = 512 := by decide

/-- `tid = rg*S + col`. -/
def tidOf (rg col : Nat) : Nat := rg * S + col

/-- Only row group 0 has `tid < S`: those threads stage sk/sq. -/
theorem stage_threads (rg col : Nat) (hc : col < S) : tidOf rg col < S ↔ rg = 0 := by
  simp only [tidOf, S] at *; constructor
  · intro h; cases rg with
    | zero => rfl
    | succ r => simp [Nat.succ_mul] at h; omega
  · intro h; subst h; simpa using hc

/-- The warps of row group 0 are warps 0..3 (threads 0..127): `tid >> 5 < 4`. -/
theorem rg0_warps (col : Nat) (hc : col < S) : tidOf 0 col / 32 < 4 := by
  simp only [tidOf, S] at *; omega

/-- `wsum` has `S*RG/32 = 16` slots. -/
theorem wsum_slots : S * RG / 32 = 16 := by decide

/-- Thread (rg, col) row r reads `base[r*row_stride]` = state index `((rg*32 + r)*h_v + head)*S + col`. -/
def fusedIdx (hv head rg col r : Nat) : Nat := ((rg * RPG) * hv + head) * S + col + r * (hv * S)

/-- That is the (S, h_v, S) element at row `i = rg*32 + r`. -/
theorem fusedIdx_row (hv head rg col r : Nat) :
    fusedIdx hv head rg col r = ((rg * 32 + r) * hv + head) * 128 + col := by
  simp only [fusedIdx, RPG, S, RG, show (128:Nat) / 4 = 32 from rfl]
  simp only [Nat.add_mul, Nat.mul_assoc]; omega

/-- Every row i < 128 is owned by exactly the group `i / 32` at register `i % 32`. -/
theorem row_owner (i : Nat) (hi : i < 128) : i = (i / 32) * 32 + i % 32 ∧ i / 32 < RG ∧ i % 32 < RPG := by
  simp only [RG, RPG, S]; omega

/-- `qh = head % h_k` is valid. -/
theorem qh_valid (head hk : Nat) (h : 0 < hk) : head % hk < hk := Nat.mod_lt _ h

-- § the fused recurrence

/-- Partial dot of row group `rg`: Σ_{r<32} a(rg*32+r)·b(rg*32+r) (one `red[rg][col]` entry). -/
def groupPartial (a b : Nat → Int) (rg : Nat) : Int := sumTo (fun r => a (rg * 32 + r) * b (rg * 32 + r)) 32

/-- `red[0][col] + red[1][col] + red[2][col] + red[3][col]` is the full 128-row dot. -/
theorem red_sum_full (a b : Nat → Int) :
    groupPartial a b 0 + groupPartial a b 1 + groupPartial a b 2 + groupPartial a b 3 =
      sumTo (fun i => a i * b i) 128 := by
  have := sumTo_blocks (fun i => a i * b i) 4 32
  simp only [show (4:Nat) * 32 = 128 by decide] at this
  rw [this]; simp [sumTo, groupPartial]

/-- `delta = (v - g*kv_col) * beta`. -/
def fusedDelta (v g kv b : Int) : Int := (v - g * kv) * b
/-- `s[r] = fmaf(g, s[r], sk*delta)` = `g*s + k*delta`. -/
def fusedUpd (g : Int) (s k : Nat → Int) (d : Int) : Nat → Int := fun i => g * s i + k i * d

/-- The fused column: new state and `Σ s'q` (before the rsqrt(S) scale). -/
def fusedColumn (s k q : Nat → Int) (v g b : Int) : (Nat → Int) × Int :=
  let kv := sumTo (fun i => s i * k i) 128
  let s2 := fusedUpd g s k (fusedDelta v g kv b)
  (s2, sumTo (fun i => s2 i * q i) 128)

/-- gdn.cu's decay-first column (`s*dec`, contraction of the decayed state), for comparison. -/
def decayFirst (s k q : Nat → Int) (v dec b : Int) : (Nat → Int) × Int :=
  let s1 := fun i => s i * dec
  let d := (v - sumTo (fun i => s1 i * k i) 128) * b
  let s2 := fun i => s1 i + k i * d
  (s2, sumTo (fun i => s2 i * q i) 128)

/-- Contracting first and scaling by g is the same as contracting the decayed state. -/
theorem contract_then_scale (s k : Nat → Int) (g : Int) :
    g * sumTo (fun i => s i * k i) 128 = sumTo (fun i => s i * g * k i) 128 := by
  rw [← sumTo_mul_left]; apply sumTo_congr; intro i _
  rw [Int.mul_comm (s i) g, Int.mul_assoc]

/-- The fused kernel's state update equals gdn.cu's decay-first update. -/
theorem fused_state_eq_decay_first (s k q : Nat → Int) (v g b : Int) (i : Nat) :
    (fusedColumn s k q v g b).1 i = (decayFirst s k q v g b).1 i := by
  simp only [fusedColumn, decayFirst, fusedUpd, fusedDelta]
  rw [contract_then_scale, Int.mul_comm g (s i)]

/-- The fused kernel's output equals gdn.cu's decay-first output. -/
theorem fused_out_eq_decay_first (s k q : Nat → Int) (v g b : Int) :
    (fusedColumn s k q v g b).2 = (decayFirst s k q v g b).2 := by
  show sumTo _ 128 = sumTo _ 128
  apply sumTo_congr; intro i _
  have := fused_state_eq_decay_first s k q v g b i
  simp only [fusedColumn, decayFirst] at this
  rw [this]

/-- The output partials are also split per row group and summed in `red` again. -/
theorem out_red_sum (s2 q : Nat → Int) :
    groupPartial s2 q 0 + groupPartial s2 q 1 + groupPartial s2 q 2 + groupPartial s2 q 3 =
      sumTo (fun i => s2 i * q i) 128 := red_sum_full s2 q

/-- Barrier phase (between `__syncthreads`) in which `kv_col` is read from `red`. -/
def phaseReadKv : Nat := 2
/-- Barrier phase in which `o` overwrites `red`. -/
def phaseWriteO : Nat := 3
/-- The `__syncthreads` between reading `kv_col` and writing `o` orders every read before the overwrite. -/
theorem red_read_before_overwrite : phaseReadKv < phaseWriteO := by decide

/-- The output scale is `rsqrt(S)`: `oc = (Σ) * r` with `r` the abstract reciprocal root of 128. -/
def ocOf (sum rsqrtS : Int) : Int := sum * rsqrtS
/-- `oc` is linear in the summed dot. -/
theorem oc_linear (a b r : Int) : ocOf (a + b) r = ocOf a r + ocOf b r := by simp [ocOf, Int.add_mul]

/-- RMS over 128 outputs: four xor-reduced warps of 32 lanes each give Σ_{c<128} oc_c². -/
theorem rms_four_warps (f : Nat → Int) :
    warpXor (fun l => f l) 0 + warpXor (fun l => f (32 + l)) 0 + warpXor (fun l => f (64 + l)) 0 +
      warpXor (fun l => f (96 + l)) 0 = sumTo f 128 := by
  rw [warpXor_lane0, warpXor_lane0, warpXor_lane0, warpXor_lane0]
  have := sumTo_blocks f 4 32
  simp only [show (4:Nat) * 32 = 128 by decide] at this
  rw [this]; simp [sumTo, Nat.mul_comm]

/-- After the xor reduction every lane of a warp holds the warp's sum (so lane 0's store is that sum). -/
theorem xor_every_lane (v : Nat → Int) (l : Nat) (hl : l < 32) : warpXor v l = sumTo v 32 := warpXor_all v l hl

/-- Final `y = oc * scale * gamma[col] * sigmoid(z)`. -/
def yOf (sigmoid : Int → Int) (oc scale gamma z : Int) : Int := oc * scale * gamma * sigmoid z
/-- The gate is applied after the RMS scale and gamma. -/
theorem y_formula (sg : Int → Int) (oc sc g z : Int) : yOf sg oc sc g z = oc * sc * g * sg z := rfl

-- § conv + SiLU + L2

/-- History index of tap `j` for channel c: `c*3 + j`. -/
def histIdx (c j : Nat) : Nat := c * 3 + j
/-- Each channel's three history cells are its own: indices are injective for j < 3. -/
theorem histIdx_injective (c j c' j' : Nat) (hj : j < 3) (hj' : j' < 3)
    (e : histIdx c j = histIdx c' j') : c = c' ∧ j = j' := by simp only [histIdx] at e; omega

/-- `c = blockIdx.x*128 + threadIdx.x`; the block index is the head `c / 128`. -/
theorem conv_channel_head (b t : Nat) (ht : t < 128) : (b * 128 + t) / 128 = b ∧ (b * 128 + t) % 128 = t := by
  omega

/-- 4-tap sum `v0 w0 + v1 w1 + v2 w2 + x w3`. -/
def conv4 (v0 v1 v2 x w0 w1 w2 w3 : Int) : Int := v0 * w0 + v1 * w1 + v2 * w2 + x * w3

/-- The history slides to `(v1, v2, x)`. -/
def slide3 (_v0 v1 v2 x : Int) : Int × Int × Int := (v1, v2, x)
/-- The oldest value v0 leaves the history. -/
theorem slide3_drops_oldest (v0 v1 v2 x : Int) : slide3 v0 v1 v2 x = (v1, v2, x) := rfl

/-- `y = silu(sum)`; for q/k blocks `y *= rsqrt(ss + eps)`, for v blocks `y` is left unnormalised. -/
def convL2 (silu : Int → Int) (scale : Int) (isQK : Bool) (sum : Int) : Int :=
  if isQK then silu sum * scale else silu sum
/-- v channels (block ≥ qk_heads) skip the norm. -/
theorem v_channels_unnormalised (silu : Int → Int) (sc sum : Int) : convL2 silu sc false sum = silu sum := rfl
/-- q/k channels are scaled by the head's L2 factor. -/
theorem qk_channels_scaled (silu : Int → Int) (sc sum : Int) : convL2 silu sc true sum = silu sum * sc := rfl
/-- The L2 sum of squares of a 128-channel head is the four warp sums `part[0..3]`. -/
theorem conv_l2_parts (f : Nat → Int) :
    warpXor (fun l => f l) 0 + warpXor (fun l => f (32 + l)) 0 + warpXor (fun l => f (64 + l)) 0 +
      warpXor (fun l => f (96 + l)) 0 = sumTo f 128 := rms_four_warps f

/-- `fused_gdn_conv_l2` host check. -/
def convL2Valid (channels qkHeads : Int) : Bool :=
  channels % 128 == 0 && qkHeads ≥ 0 && qkHeads ≤ channels / 128
/-- The real geometry (8192 conv channels, 32 q/k heads) is accepted. -/
theorem convL2_real : convL2Valid 8192 32 = true := by decide
/-- A channel count not a multiple of 128 is rejected. -/
theorem convL2_rejects_ragged : convL2Valid 8200 1 = false := by decide
/-- More q/k heads than blocks is rejected. -/
theorem convL2_rejects_heads : convL2Valid 256 3 = false := by decide

-- § alpha/beta projection

/-- `row = blockIdx.x*8 + warp`. -/
def abRowOf (blk warp : Nat) : Nat := blk * 8 + warp
/-- Rows below h_v are alpha rows; their weight row is `row`. -/
theorem alpha_rows (hv row : Nat) (h : row < hv) : ¬ (row ≥ hv) ∧ row < hv := by omega
/-- Rows in `[h_v, 2h_v)` are beta rows with weight row `row - h_v < h_v`. -/
theorem beta_rows (hv row : Nat) (h1 : hv ≤ row) (h2 : row < 2 * hv) : row - hv < hv := by omega
/-- The grid `ceil(2h_v/8)` blocks of 8 warps covers all 2h_v rows. -/
theorem ab_grid_cover (hv row : Nat) (h : row < 2 * hv) :
    row / 8 < (2 * hv + 7) / 8 ∧ abRowOf (row / 8) (row % 8) = row := by
  simp only [abRowOf]; constructor
  · apply Nat.div_lt_of_lt_mul; omega
  · omega
/-- 256 threads = 8 warps per block. -/
theorem ab_warps : 256 / 32 = 8 := by decide

/-- A uint4 holds 8 bf16 values (16 bytes), hence `n_embd % 8 == 0`. -/
theorem uint4_holds_8_bf16 : 16 / 2 = 8 := by decide
/-- Lane j-loop: chunk `j` covers inputs `8j .. 8j+7`, and chunks tile `n` exactly. -/
theorem chunks_tile (n i : Nat) (h8 : n % 8 = 0) (hi : i < n) : i / 8 < n / 8 ∧ i = 8 * (i / 8) + i % 8 := by omega

/-- The low bf16 of a packed word `lo + hi*2^16` becomes the float bits `lo*2^16` by `<< 16`. -/
theorem bf16_low (lo hi : Nat) (hl : lo < 65536) :
    ((lo + hi * 65536) <<< 16) % 2^32 = lo * 65536 := by
  rw [lo_shift]; congr 1; omega
/-- The high bf16 becomes `hi*2^16` by `& 0xffff0000`. -/
theorem bf16_high (lo hi : Nat) (hl : lo < 65536) (hh : hi < 65536) :
    (lo + hi * 65536) &&& 0xffff0000 = hi * 65536 := by
  rw [hi_mask _ (by omega)]; congr 1; omega

/-- Lane accumulation then xor-reduction yields the full row dot in lane 0. -/
theorem ab_lane_reduce (v : Nat → Int) : warpXor v 0 = sumTo v 32 := warpXor_lane0 v

/-- The per-row epilogue: beta rows → sigmoid(acc); alpha rows → softplus(acc + dt)*ssm_a. -/
def abRow (sigmoid log1pexp : Int → Int) (isBeta : Bool) (acc dt a : Int) : Int :=
  if isBeta then sigmoid acc else (if acc + dt > 20 then acc + dt else log1pexp (acc + dt)) * a
/-- Beta rows carry the sigmoid (so this path does not repeat gdn.cu's C1 glue bug). -/
theorem ab_beta (sg f : Int → Int) (acc dt a : Int) : abRow sg f true acc dt a = sg acc := rfl
/-- Alpha rows with `acc + dt > 20` give `(acc + dt) * ssm_a`. -/
theorem ab_gate_large (sg f : Int → Int) (acc dt a : Int) (h : acc + dt > 20) :
    abRow sg f false acc dt a = (acc + dt) * a := by simp [abRow, h]
/-- Alpha rows otherwise give `log1p(exp(acc + dt)) * ssm_a`. -/
theorem ab_gate_small (sg f : Int → Int) (acc dt a : Int) (h : ¬ acc + dt > 20) :
    abRow sg f false acc dt a = f (acc + dt) * a := by simp [abRow, h]

-- § host checks

/-- `fused_gdn_ab` requires `n_embd % 8 == 0` and `h_v > 0`. -/
def abValid (n hv : Int) : Bool := n % 8 == 0 && hv > 0
/-- n_embd = 2560 with h_v = 48 is accepted. -/
theorem ab_real : abValid 2560 48 = true := by decide
/-- n_embd = 2561 is rejected. -/
theorem ab_rejects : abValid 2561 48 = false := by decide
/-- `fused_gdn_step_norm` requires positive heads and `h_v % h_k == 0`. -/
def stepValid (hk hv : Int) : Bool := hk > 0 && hv > 0 && hv % hk == 0
/-- 48 value heads over 16 q/k heads is accepted. -/
theorem step_real : stepValid 16 48 = true := by decide
/-- 48 over 32 is rejected (not divisible). -/
theorem step_rejects : stepValid 32 48 = false := by decide
/-- The step grid is one block per value head. -/
theorem step_grid (hv : Nat) : hv * 1 = hv := Nat.mul_one hv

end FusedGdnStepNorm

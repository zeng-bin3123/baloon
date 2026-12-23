/-!
# MODULE: gated_residual_read_write
SOURCES: src/kernels/cuda/gr.cu
The unfused hyper-connection `gr_read` (per-stream RMSNorm → `down` GEMV + SiLU → `up` gate GEMV →
stream mean, plus the optional 4-value injection) and `gr_write` (`out = R + block_out * 2σ(inject/hc)`),
with a caller-carved workspace and three numerically distinct variants (bf16, fp32, native MMVF).

## Source semantics
* The workspace is ONE table of five regions (xn, xq, lq, gated, lo), each rounded to 16 bytes and
  laid out by the same index that assigns the pointers; regions are disjoint.
* The norm reduces PER STREAM (one block per stream); a per-thread accumulator is not a sum.
* `down`: one block per output row, its 8 warps splitting the `hc*n_embd` reduction (2560 warps).
* `gate`: one warp per output row, lanes striding `hc_lr`; `mean` averages the `hc` streams.
* `inject`: one warp per stream; `write`: every stream adds the SAME block output with its own weight.
* Manifest layouts are used without permutation: `w_down[k][i]` at `k*hc_dim + i`, `w_up[i][k]` at `i*hc_lr + k`.

## Form template identifiers
`gr_workspace_init` -> `wsSizes`/`wsOffset`; `(x + 15) & ~15` -> `align16`; `gr_down_kernel` -> `downElem`;
`gr_gate_kernel` -> `gateRow`; `gr_mean_kernel` -> `streamMean`; `gr_inject_kernel` -> `injectLane`;
`gr_write_kernel` -> `grWrite`; `GrShapes` -> (`nEmbd`, `hc`, `hcLr`).
-/

namespace GatedResidualRead

-- § alignment

/-- The 64-bit mask `~15`. -/
theorem mask15_bits : ∀ i, i < 64 → (2^64 - 16 : Nat).testBit i = decide (4 ≤ i) := by decide

/-- `x & ~(size_t)15` rounds a 64-bit value down to a multiple of 16. -/
theorem and_not15 (x : Nat) (hx : x < 2^64) : x &&& (2^64 - 16) = x / 16 * 16 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  rw [show x / 16 * 16 = (x / 2^4) * 2^4 from rfl, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow,
    Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h64 : i < 64
  · rw [mask15_bits i h64]; by_cases h4 : 4 ≤ i
    · simp [h4]
    · simp [h4]
  · have hb : ∀ n, n < 2^64 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb x hx, hb (2^64 - 16) (by decide), show 4 + (i - 4) = i by omega, hb x hx]; simp

/-- `(sz + 15) & ~15`. -/
def align16 (sz : Nat) : Nat := (sz + 15) / 16 * 16

/-- `align16` is the source expression for 64-bit sizes. -/
theorem align16_mask (sz : Nat) (h : sz + 15 < 2^64) : (sz + 15) &&& (2^64 - 16) = align16 sz := and_not15 _ h

/-- An aligned region holds its contents, is a multiple of 16 and wastes under 16 bytes. -/
theorem align16_props (sz : Nat) : sz ≤ align16 sz ∧ align16 sz % 16 = 0 ∧ align16 sz < sz + 16 := by
  unfold align16; omega

-- § the workspace table

/-- The five region sizes, in the order the pointers are assigned: xn, xq, lq, gated, lo. -/
def wsSizes (nEmbd hc hcLr : Nat) : List Nat :=
  [hc * nEmbd * 4, hc * nEmbd * 2, hcLr * 2, hc * nEmbd * 4, hcLr * 4]

/-- Region `k` starts at the sum of the aligned sizes before it. -/
def wsOffset (sz : List Nat) (k : Nat) : Nat := ((sz.take k).map align16).foldl (· + ·) 0

/-- Total workspace bytes (`out.bytes`). -/
def wsBytes (sz : List Nat) : Nat := wsOffset sz sz.length

/-- Real geometry (2560, 4, 320): offsets 0, 40960, 61440, 62080, 103040 and 104320 bytes in total. -/
theorem ws_real : (List.range 6).map (wsOffset (wsSizes 2560 4 320)) = [0, 40960, 61440, 62080, 103040, 104320] := by
  decide

/-- At the real geometry every region `k` fits strictly before region `k+1` starts (disjoint). -/
theorem ws_real_disjoint : ∀ k, k < 5 →
    wsOffset (wsSizes 2560 4 320) k + (wsSizes 2560 4 320).getD k 0 ≤ wsOffset (wsSizes 2560 4 320) (k + 1) := by
  decide

/-- Every offset is 16-byte aligned (pointers are cast to float/uint16 there). -/
theorem ws_real_aligned : ∀ k, k ≤ 5 → wsOffset (wsSizes 2560 4 320) k % 16 = 0 := by decide

/-- `xq` (index 1) needs `hc*n_embd*2 = 20480` bytes. The first version sized it as `hc_lr*2 = 640`
(its locals were in a different order from the pointers), 31.5x too small: the overlap bug. -/
theorem old_xq_too_small : (wsSizes 2560 4 320).getD 1 0 = 20480 ∧ 320 * 2 = 640 ∧ 640 < 20480 := by decide

/-- General disjointness: consecutive regions never overlap for any geometry. -/
theorem ws_step (sz : List Nat) (k : Nat) (hk : k < sz.length) :
    wsOffset sz (k + 1) = wsOffset sz k + align16 (sz.getD k 0) := by
  unfold wsOffset
  rw [List.take_add_one, List.map_append, List.foldl_append]
  rw [List.getElem?_eq_getElem hk]
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]

/-- Hence region `k` (with its size) ends no later than region `k+1` begins. -/
theorem ws_disjoint (sz : List Nat) (k : Nat) (hk : k < sz.length) :
    wsOffset sz k + sz.getD k 0 ≤ wsOffset sz (k + 1) := by
  rw [ws_step sz k hk]; have := align16_props (sz.getD k 0); omega

/-- `gr_read` refuses a workspace smaller than the geometry needs. -/
def wsOk (have_ need : Nat) : Bool := need ≤ have_

/-- Exactly enough passes; one byte short is refused. -/
theorem ws_check : wsOk 104320 104320 = true ∧ wsOk 104319 104320 = false := by decide

-- § manifest layouts

/-- `w_down[k][i]` at `k*hc_dim + i`: distinct (row, element) pairs read distinct weights. -/
theorem down_layout (hcDim k k' i i' : Nat) (hi : i < hcDim) (hi' : i' < hcDim)
    (h : k * hcDim + i = k' * hcDim + i') : k = k' ∧ i = i' := by
  have h1 : (k * hcDim + i) / hcDim = k := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (k' * hcDim + i') / hcDim = k' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi', Nat.zero_add]
  have : k = k' := by rw [← h1, ← h2, h]
  subst this; omega

/-- `w_up[i][k]` at `i*hc_lr + k`: the same row-major form, no transpose. -/
theorem up_layout (hcLr i i' k k' : Nat) (hk : k < hcLr) (hk' : k' < hcLr)
    (h : i * hcLr + k = i' * hcLr + k') : i = i' ∧ k = k' := down_layout hcLr i i' k k' hk hk' h

/-- In a warp on one row, lanes read consecutive addresses: `row + (base + lane)`. -/
theorem warp_coalesced (row base lane : Nat) : row + (base + (lane + 1)) = (row + (base + lane)) + 1 := by omega

-- § the kernels

/-- Norm: thread `t` of 256 sums `d = t + 256m`; every element of the stream belongs to exactly one
thread, so the block reduction is the stream's full sum of squares. -/
theorem norm_cover (d : Nat) : d = d % 256 + 256 * (d / 256) ∧ d % 256 < 256 := by omega

/-- With `n_embd ≤ 256` each thread holds at most one element: its private accumulator is a single
square, not a sum — why the reduction must be block-wide (the round-196 mistake). -/
theorem per_thread_not_sum (n d d' : Nat) (hn : n ≤ 256) (hd : d < n) (hd' : d' < n)
    (h : d % 256 = d' % 256) : d = d' := by omega

/-- `down`: warp `w`, lane `l` of a row take `i = 32w + l + 256m`; every element once. -/
theorem downElem (i : Nat) : i = 32 * ((i % 256) / 32) + (i % 32) + 256 * (i / 256) ∧
    (i % 256) / 32 < 8 ∧ i % 32 < 32 := by omega

/-- 320 blocks × 8 warps = 2560 warps ≈ 53 per SM on 48 SMs, against 320 warps (6) before. -/
theorem down_occupancy : 320 * 8 = 2560 ∧ 2560 / 48 = 53 ∧ 320 / 48 = 6 := by decide

/-- `gate`: row `i = 8*block + warp`, grid `(hc_dim + 7)/8 = 1280` blocks covers all 10240 rows. -/
theorem gateRow (hcDim i : Nat) (h : i < hcDim) : i / 8 < (hcDim + 8 - 1) / 8 ∧ i = 8 * (i / 8) + i % 8 := by
  omega

/-- At the real geometry the gate grid is 1280 blocks and each lane reduces 10 of the 320 terms. -/
theorem gate_real : (10240 + 7) / 8 = 1280 ∧ 320 / 32 = 10 := by decide

/-- `mean`: `mixed[d] = (Σ_c gated[c*n + d]) / hc` reads one element per stream, all in column `d`. -/
theorem streamMean (n c d : Nat) (hd : d < n) : (c * n + d) % n = d ∧ (c * n + d) / n = c := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd, Nat.zero_add]

/-- `inject`: `32*hc` threads, warp `c = tid/32` is stream `c < hc`. -/
theorem injectLane (hc tid : Nat) (h : tid < 32 * hc) : tid / 32 < hc := by omega

/-- `write`: flat `i` → stream `i / n_embd`, column `i % n_embd`. -/
def grWrite (R bo : Nat → Int) (w : Nat → Int) (n i : Nat) : Int := R i + bo (i % n) * w (i / n)

/-- Every stream adds the SAME block output; only the per-stream weight differs. -/
theorem write_same_output (R bo w : Nat → Int) (n c c' d : Nat) (hd : d < n) :
    grWrite R bo w n (c * n + d) - R (c * n + d) = bo d * w c ∧
    grWrite R bo w n (c' * n + d) - R (c' * n + d) = bo d * w c' := by
  unfold grWrite
  obtain ⟨h1, h2⟩ := streamMean n c d hd
  obtain ⟨h3, h4⟩ := streamMean n c' d hd
  rw [h1, h2, h3, h4]; omega

/-- With equal stream weights the write is a plain broadcast add. -/
theorem write_uniform (R bo : Nat → Int) (k : Int) (n i : Nat) :
    grWrite R bo (fun _ => k) n i = R i + bo (i % n) * k := rfl

/-- The write's weights are computed by threads `t < hc` into shared memory before the barrier. -/
theorem write_weight_threads : (List.range 256).filter (· < 4) = List.range 4 := by decide

/-- The grid-stride write loop covers every index `i < hc*n_embd` exactly once. -/
theorem write_cover (i blocks : Nat) (_hb : 0 < blocks) :
    i = i % (blocks * 256) + (blocks * 256) * (i / (blocks * 256)) := by
  have := Nat.mod_add_div i (blocks * 256); omega

/-- The native MMVF variant requires even `hc*n_embd` and `hc_lr`; the real geometry has both. -/
theorem native_even : 10240 % 2 = 0 ∧ 320 % 2 = 0 := by decide

/-- `gr_read`'s launch sizes at the real geometry: norm 4 blocks, down 320, gate 1280, mean 10. -/
theorem launch_real : 10240 / 2560 = 4 ∧ 10240 / 32 = 320 ∧ (10240 + 7) / 8 = 1280 ∧ (2560 + 255) / 256 = 10 := by
  decide

end GatedResidualRead

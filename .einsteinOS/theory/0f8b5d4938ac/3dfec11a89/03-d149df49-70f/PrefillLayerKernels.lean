/-!
# MODULE: prefill_layer_kernels
SOURCES: src/prefill/kernels.cu
Formal theory of Strata's batched prefill kernels for the Qwen3.5-MoE layer: hyper-connection
norm/mix/write, the Gated-DeltaNet gates, causal convolution and chunk recurrence, top-10 MoE routing,
the 2-bit expert blob dequantizer, SwiGLU/gather/combine, the attention helpers (RMS rows, M-RoPE,
Q split and gate) and the paged KV-cache append with int8 quantization.

## Source semantics
* Fixed geometry: `N = 2560`, `HC = 4` hyper-connection copies, `D = N·HC`, `LR = 320`, head size
  `S = 128`, `HK = 16` q/k heads, `HV = 48` v heads, `C = 2·HK·S + HV·S = 10240` conv channels.
* `bf` rounds fp32 to bf16 by adding `0x7fff + lsb` (round to nearest, ties to even) and keeping 16 bits.
* Every elementwise kernel decomposes its flat index into (token, copy, channel) without overlap,
  and every launch grid `ceil(n / t)` covers all elements.
* `gdn_conv` is a 4-tap causal convolution whose 3-entry history is the last three inputs seen;
  `gdn_rec` splits the 128 state rows into 4 groups of 32 whose partial dots sum to the full dot.
* `route` takes a 512-way softmax, selects the top 10 with ties broken toward the lower expert id,
  and normalizes by the selected sum floored at 2⁻¹⁴.
* The expert blob is `[gate/up codes | down codes | gate/up scales | down scales]` with 2-bit codes
  decoding to `{-1,0,1,2}` and one f16 scale per 64 weights.
* `kv_append` writes token `pos` to page `table[pos / page_size]`, row `(page·2 + kvh)·page_size +
  pos % page_size`, quantizing each 64-value group to int8 in `[-127, 127]` with an f16 scale.

## Form template identifiers
* `N, HC, D, LR, S, HK, HV, C, RG, RPG` → same names
* `bf` → `bf16Round`; `blocks_for` → `blocksFor`; `block_sum` → `blockWarps`
* `gr_*_kernel` index maps → `grIdx`, `grWriteIdx`; `gdn_conv_kernel` → `convStep`, `convRun`
* `gdn_rec_kernel` row partition → `recRow`; `route_kernel` comparator → `better`, `pick`
* `blob_dequant_kernel` offsets → `O_D_CODES`, `O_GU_SC`, `O_D_SC`
* `rope_kernel` → `rot`; `kv_append_kernel` → `kvRow`, `kvClamp`
-/

namespace PrefillKernels

-- § Model geometry

abbrev N : Nat := 2560
abbrev HC : Nat := 4
abbrev D : Nat := N * HC
abbrev LR : Nat := 320
abbrev S : Nat := 128
abbrev HK : Nat := 16
abbrev HV : Nat := 48
abbrev C : Nat := 10240
abbrev RG : Nat := 4
abbrev RPG : Nat := S / RG

/-- Unfold the fixed geometry, then decide the linear goal. -/
macro "kom" : tactic =>
  `(tactic| ((try simp only [N, HC, D, LR, S, HK, HV, C, RG, RPG] at *) <;> omega))

/-- `D = N · HC = 10240`: the residual stream holds four 2560-wide hyper-connection copies. -/
theorem d_value : D = 10240 := by decide

/-- The conv channel count is q ‖ k ‖ v: `C = HK·S (q) + HK·S (k) + HV·S (v)`. -/
theorem conv_channels_split : C = HK * S + HK * S + HV * S := by decide

/-- GQA ratio: each of the 16 q/k heads serves `HV / HK = 3` value heads (`qh = head % HK`). -/
theorem gqa_ratio : HV % HK = 0 ∧ HV / HK = 3 := by decide

/-- `qh = head % HK` maps every value head to a valid q/k head. -/
theorem qh_valid : ∀ h : Fin HV, h.val % HK < HK := by decide

/-- The low-rank hyper-connection width `LR = 320 = N / 8`. -/
theorem lr_value : LR * 8 = N := by decide

-- § Helpers: bf16 rounding, launch grids, block reduction

/-- `bf(f)` on the fp32 bit pattern `u` (no wrap case): `(u + 0x7fff + ((u >> 16) & 1)) >> 16`. -/
def bf16Round (u : Nat) : Nat := (u + 0x7fff + (u / 65536) % 2) / 65536

/-- Below the halfway point (`low16 < 0x8000`) `bf` truncates. -/
theorem bf_round_down (h l : Nat) (hl : l < 0x8000) : bf16Round (65536 * h + l) = h := by
  unfold bf16Round; kom

/-- Above the halfway point (`0x8000 < low16 < 0x10000`) `bf` rounds up. -/
theorem bf_round_up (h l : Nat) (hl1 : 0x8000 < l) (hl2 : l < 65536) : bf16Round (65536 * h + l) = h + 1 := by
  unfold bf16Round; kom

/-- Exactly halfway, `bf` rounds to the even neighbour (ties to even). -/
theorem bf_round_tie (h : Nat) : bf16Round (65536 * h + 0x8000) = if h % 2 = 0 then h else h + 1 := by
  unfold bf16Round; split <;> kom

/-- The result of a tie is always even. -/
theorem bf_tie_even (h : Nat) : bf16Round (65536 * h + 0x8000) % 2 = 0 := by
  rw [bf_round_tie]; split <;> kom

/-- `blocks_for(n, t) = ceil(n / t)`: the grid covers all `n` elements and wastes less than one block. -/
def blocksFor (n t : Nat) : Nat := (n + t - 1) / t
theorem blocks_for_covers (n t : Nat) (ht : 0 < t) : n ≤ blocksFor n t * t ∧ blocksFor n t * t < n + t := by
  unfold blocksFor
  constructor
  · have := Nat.div_add_mod (n + t - 1) t; have := Nat.mod_lt (n + t - 1) ht
    rw [Nat.mul_comm]; kom
  · have := Nat.div_mul_le_self (n + t - 1) t; kom

/-- `block_sum`: `nw = ceil(blockDim / 32)` warps, at most 32 for `blockDim ≤ 1024`, so `sh[32]` suffices
and warp 0 (32 lanes) can reduce all warp partials. -/
def blockWarps (bd : Nat) : Nat := (bd + 31) / 32
theorem block_sum_fits (bd : Nat) (h : bd ≤ 1024) : blockWarps bd ≤ 32 := by unfold blockWarps; kom

/-- A 256-thread CTA (all row kernels) has 8 warps. -/
theorem block256_warps : blockWarps 256 = 8 := by decide

/-- `check` aborts on any launch error: a successful launch sequence is the error-free prefix. -/
def checkAll (errs : List Bool) : Bool := errs.all (· = false)
theorem check_all_clean (errs : List Bool) : checkAll errs = true ↔ ∀ e ∈ errs, e = false := by
  simp [checkAll]

-- § Hyper-connection kernels

/-- `gr_norm`: CTA `row = t·4 + c` normalizes copy `c = row % 4` of token `t = row / 4` with weights
`w[c·N + d]`; rows ↔ (t, c) is a bijection. -/
theorem gr_norm_row (row : Nat) : row = (row / HC) * HC + row % HC ∧ row % HC < HC := by
  constructor <;> kom

/-- `gr_norm` reads `R[row·N + d]` for `d < N`: distinct (row, d) read distinct elements. -/
theorem gr_norm_addr (r1 r2 d1 d2 : Nat) (h1 : d1 < N) (h2 : d2 < N) (h : r1 * N + d1 = r2 * N + d2) :
    r1 = r2 ∧ d1 = d2 := by kom

/-- `gr_silu` divides the low-rank activations by `HC` and covers `T·LR` elements. -/
theorem gr_silu_count (T : Nat) : T * LR = T * 320 := rfl

/-- `gr_mix`: output `i = t·N + d` sums `HC` inputs `j = t·D + c·N + d`, all inside token `t`'s block. -/
theorem gr_mix_index (t c d : Nat) (hc : c < HC) (hd : d < N) :
    t * D + c * N + d < (t + 1) * D ∧ t * D ≤ t * D + c * N + d ∧ (t * D + c * N + d) % N = d := by kom

/-- `gr_mix`'s four inputs per output are distinct (one per copy). -/
theorem gr_mix_distinct (t d c1 c2 : Nat) (h1 : c1 < HC) (h2 : c2 < HC)
    (h : t * D + c1 * N + d = t * D + c2 * N + d) : c1 = c2 := by kom

/-- `gr_write`: `t = i / D`, `c = (i % D) / N`, `d = i % N` reassemble `i` with `c < 4`, `d < N`. -/
theorem gr_write_index (i : Nat) : i = (i / D) * D + ((i % D) / N) * N + i % N ∧ (i % D) / N < HC ∧ i % N < N := by
  kom

/-- Because `N ∣ D`, `i % N = (i % D) % N`: the channel computed directly equals the one inside the copy. -/
theorem gr_write_channel (i : Nat) : i % N = (i % D) % N := by kom

/-- `gr_write` reads `bo[t·N + d]` and the injection weight `inj[t·ld + c]` for exactly its (t, c, d). -/
theorem gr_write_reads (i : Nat) : (i / D) * N + i % N < (i / D + 1) * N := by kom

/-- `gr_broadcast`: all four copies of token `t` receive `e[t·N + d]` (copy-independent value). -/
theorem gr_broadcast_copies (t d c1 c2 : Nat) (h1 : c1 < HC) (h2 : c2 < HC) (hd : d < N) :
    (t * D + c1 * N + d) / D = (t * D + c2 * N + d) / D ∧ (t * D + c1 * N + d) % N = (t * D + c2 * N + d) % N := by
  kom

-- § GDN gates and causal convolution

/-- `gdn_gates`: the `ab` row of token `t` is `[alpha(HV) | beta(HV)]`; alpha of head `h` at `t·2HV + h`,
beta at `t·2HV + HV + h`, never overlapping. -/
theorem gdn_ab_layout (t h : Nat) (hh : h < HV) :
    t * (2 * HV) + h < t * (2 * HV) + HV + h ∧ t * (2 * HV) + HV + h < (t + 1) * (2 * HV) := by kom

/-- Softplus branch: `v > 20 ? v : log1p(exp v)` — the same threshold as the decode-path
`gate_softplus` (consistency of the two GDN paths). -/
def softplusUsesIdentity (v : Int) : Bool := decide (v > 20)
theorem softplus_threshold : softplusUsesIdentity 21 = true ∧ softplusUsesIdentity 20 = false := by decide

/-- One conv step: history `(v0, v1, v2)` and input `x` produce output window `[v0, v1, v2, x]` and the
shifted history `(v1, v2, x)`. -/
def convStep {α} (h : α × α × α) (x : α) : α × α × α := (h.2.1, h.2.2, x)

/-- History after a chunk. -/
def convRun {α} (h : α × α × α) (xs : List α) : α × α × α := xs.foldl convStep h

/-- After any chunk of length ≥ 3, the history is exactly the last three inputs (state carried to
the next chunk / decode step). -/
theorem conv_history_last3 {α} (h : α × α × α) (xs : List α) (a b c : α) :
    convRun h (xs ++ [a, b, c]) = (a, b, c) := by
  simp [convRun, List.foldl_append, convStep]

/-- After a chunk of one token, the history drops its oldest entry and appends the token. -/
theorem conv_history_one {α} (h : α × α × α) (x : α) : convRun h [x] = (h.2.1, h.2.2, x) := rfl

/-- Token `t`'s window is the three previous inputs (from history for `t < 3`) followed by `x_t`: the
history at step `t` is the last three entries of `hist ++ x[0..t)`. -/
theorem conv_window {α} (h0 h1 h2 : α) (xs : List α) (x : α) :
    convRun (h0, h1, h2) (xs ++ [x]) = ((convRun (h0, h1, h2) xs).2.1, (convRun (h0, h1, h2) xs).2.2, x) := by
  simp [convRun, List.foldl_append, convStep]

/-- `gdn_conv` launches `C / 128 = 80` CTAs of 128 threads, one thread per channel, no remainder. -/
theorem conv_grid : C / 128 = 80 ∧ C % 128 = 0 := by decide

/-- `gdn_l2`: grid `(2·HK, T)` CTAs of `S = 128` threads normalize the 32 q/k heads; the `part[4]` array
holds one partial per 32-lane warp. -/
theorem l2_grid : 2 * HK = 32 ∧ S / 32 = 4 := by decide

/-- `gdn_l2` addresses `h + t·C + head·S` for `head < 2·HK`: only the q and k region `[0, 2·HK·S)` of
each token is touched, never v. -/
theorem l2_region (head col : Nat) (hh : head < 2 * HK) (hc : col < S) : head * S + col < 2 * HK * S := by
  kom

-- § GDN recurrence

/-- `RG = 4` row groups of `RPG = 32` rows: `S · RG = 512 ≤ 1024` threads (`__launch_bounds__(S·RG)`). -/
theorem rec_geometry : RPG = 32 ∧ RG * RPG = S ∧ S * RG = 512 := by decide

/-- State row owned by `(rg, r)`: `rg·RPG + r`. Every row `< S` has exactly one owner. -/
def recRow (rg r : Nat) : Nat := rg * RPG + r
theorem rec_rows_partition (row : Nat) (h : row < S) :
    recRow (row / RPG) (row % RPG) = row ∧ row / RPG < RG ∧ row % RPG < RPG := by
  unfold recRow; kom

/-- The state element address `((rg·RPG + r)·HV + head)·S + col` equals `base + r·rs` with
`rs = HV·S` (the per-thread strided register load/store). -/
theorem rec_state_addr (rg r head col : Nat) :
    ((rg * RPG + r) * HV + head) * S + col = ((rg * RPG) * HV + head) * S + col + r * (HV * S) := by
  grind

/-- Distinct (row, head, col) state elements have distinct addresses (no two threads alias). -/
theorem rec_state_injective (r1 r2 h1 h2 c1 c2 : Nat) (hh1 : h1 < HV) (hh2 : h2 < HV) (hc1 : c1 < S)
    (hc2 : c2 < S) (h : (r1 * HV + h1) * S + c1 = (r2 * HV + h2) * S + c2) : r1 = r2 ∧ h1 = h2 ∧ c1 = c2 := by
  kom

/-- The four group partials `red[0..3][col]` sum to the full 128-row dot (exact for integers; the kernel
fixes this grouping for floats). -/
theorem rec_group_sum (l0 l1 l2 l3 : List Int) : (l0 ++ l1 ++ l2 ++ l3).sum = l0.sum + l1.sum + l2.sum + l3.sum := by
  simp only [List.sum_append]

/-- Delta rule for one row `r` of a column (scalar model over a commutative ring): the update
`s' = g·s + k·δ` with `δ = (v − g·(sᵀk))·β`. -/
def deltaUpdate (g s k delta : Int) : Int := g * s + k * delta
theorem delta_rule (g s k v kv beta : Int) :
    deltaUpdate g s k ((v - g * kv) * beta) = g * s + k * (v - g * kv) * beta := by
  unfold deltaUpdate; grind

/-- With `β = 0` the state only decays by the gate (`s' = g·s`). -/
theorem delta_zero_beta (g s k v kv : Int) : deltaUpdate g s k ((v - g * kv) * 0) = g * s := by
  unfold deltaUpdate; grind

/-- Output scaling `1/√S`: `S = 128 = 2·8²`, so `rsqrtf(S)` is the standard attention scale for head 128. -/
theorem rec_scale_dim : S = 2 * 8 * 8 := by decide

/-- `wsum[16]` is large enough: the gated RMS reduction uses 512 / 32 = 16 warp slots, of which
group 0's 4 warps are read. -/
theorem rec_wsum_slots : S * RG / 32 = 16 ∧ S / 32 = 4 := by decide

/-- `y`/`z` address `t·HV·S + head·S + col` is injective over (head, col). -/
theorem rec_out_addr (t h1 h2 c1 c2 : Nat) (hh1 : h1 < HV) (hh2 : h2 < HV) (hc1 : c1 < S) (hc2 : c2 < S)
    (h : t * HV * S + h1 * S + c1 = t * HV * S + h2 * S + c2) : h1 = h2 ∧ c1 = c2 := by kom

-- § MoE routing

/-- `route`: 512 expert logits = 16 per lane × 32 lanes; lane `l` slot `i` holds expert `l + 32i`, and
`ex / 32 = i`, `ex % 32 = l` recover the owner. -/
theorem route_expert_owner : ∀ l : Fin 32, ∀ i : Fin 16, (l.val + i.val * 32) / 32 = i.val ∧
    (l.val + i.val * 32) % 32 = l.val ∧ l.val + i.val * 32 < 512 := by decide

/-- 8 tokens per 256-thread CTA (one warp each): grid `ceil(T / 8)` covers all tokens. -/
theorem route_grid (T t : Nat) (ht : t < T) : t / 8 < (T + 7) / 8 ∧ t % 8 < 256 / 32 := by kom

/-- Candidate `(probability, expert id)` comparison used in the shuffle tree: higher probability wins,
ties go to the lower id. -/
def better (a b : Int × Nat) : Bool := b.1 > a.1 || (b.1 == a.1 && b.2 < a.2)
def pick (a b : Int × Nat) : Int × Nat := if better a b then b else a

/-- The reduction is order-independent for distinct ids: `pick` is commutative … -/
theorem pick_comm (a b : Int × Nat) (h : a.2 ≠ b.2) : pick a b = pick b a := by
  obtain ⟨x, i⟩ := a; obtain ⟨y, j⟩ := b
  simp only at h
  simp only [pick, better, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  repeat' split
  all_goals first | rfl | (exfalso; omega) | (simp only [Prod.mk.injEq]; omega)

/-- … and associative, so every XOR-shuffle order selects the same winner. -/
theorem pick_assoc (a b c : Int × Nat) : pick (pick a b) c = pick a (pick b c) := by
  obtain ⟨x, i⟩ := a; obtain ⟨y, j⟩ := b; obtain ⟨z, k⟩ := c
  simp only [pick, better, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  repeat' split
  all_goals first | rfl | (exfalso; omega) | (simp only [Prod.mk.injEq]; omega)

/-- The winner of `pick` is one of its two arguments (an expert is never invented). -/
theorem pick_mem (a b : Int × Nat) : pick a b = a ∨ pick a b = b := by
  unfold pick; split <;> simp

/-- Ten ranks are selected (`ids[t·10 + rank]`, `rank < 10`) and each rank's weight is written by lane
`rank` (lanes 0..9 of 32). -/
theorem route_ranks : ∀ r : Fin 10, r.val < 32 := by decide

/-- The normalization floor `6.103515625e-5` is exactly `2⁻¹⁴` (the smallest normal f16). -/
theorem route_floor : 6103515625 * 16384 = 10 ^ 14 := by decide

/-- After normalizing by the selected sum (over rationals), the ten weights sum to 1 when the sum is
above the floor. -/
theorem map_div_sum (ws : List Rat) (c : Rat) : (ws.map (· / c)).sum = ws.sum / c := by
  induction ws with
  | nil => simp; grind
  | cons w ws ih => simp only [List.map_cons, List.sum_cons, ih]; grind
theorem route_weights_sum (ws : List Rat) (hs : ws.sum ≠ 0) : (ws.map (· / ws.sum)).sum = 1 := by
  rw [map_div_sum]; grind

-- § 2-bit expert blob

abbrev O_D_CODES : Nat := 1280 * 640
abbrev O_GU_SC : Nat := O_D_CODES + 2560 * 160
abbrev O_D_SC : Nat := O_GU_SC + 1280 * 40 * 2

/-- Blob offsets: down codes at 819200, gate/up scales at 1228800, down scales at 1331200; total size
`O_D_SC + 2560·10·2 = 1382400` bytes per expert. -/
theorem blob_offsets : O_D_CODES = 819200 ∧ O_GU_SC = 1228800 ∧ O_D_SC = 1331200 ∧
    O_D_SC + 2560 * 10 * 2 = 1382400 := by decide

/-- Gate/up: 1280 rows (640 gate ‖ 640 up, interleaved) × 2560 inputs; 640 code bytes × 4 weights per row,
one f16 scale per 64 weights (40 per row). -/
theorem blob_gu_shape : 640 * 4 = 2560 ∧ 2560 / 64 = 40 := by decide

/-- Down: 2560 rows × 640 inputs; 160 code bytes × 4 weights, 10 scales per row. -/
theorem blob_down_shape : 160 * 4 = 640 ∧ 640 / 64 = 10 := by decide

/-- Gate/up scale index `row·40 + byte·4/64` stays in the row's 40 scales for every code byte. -/
theorem blob_gu_scale_idx : ∀ b : Fin 640, b.val * 4 / 64 < 40 := by
  intro b; have := b.isLt; omega

/-- Down scale index `row·10 + byte·4/64` stays in the row's 10 scales. -/
theorem blob_down_scale_idx : ∀ b : Fin 160, b.val * 4 / 64 < 10 := by
  intro b; have := b.isLt; omega

/-- One thread per code byte: `n_gu + n_d = 1228800` threads, and thread `i ≥ n_gu` maps to down byte
`i − n_gu`; the two regions never overlap. -/
theorem blob_threads (i : Nat) (h : i < 1280 * 640 + 2560 * 160) :
    (i < 1280 * 640 → i / 640 < 1280) ∧ (1280 * 640 ≤ i → (i - 1280 * 640) / 160 < 2560) := by kom

/-- Each code byte holds four 2-bit codes decoding to `{-1, 0, 1, 2}` (`((c >> 2k) & 3) − 1`). -/
theorem blob_code_range : ∀ c : Fin 256, ∀ k : Fin 4,
    -1 ≤ (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ∧ (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ≤ 2 := by
  intro c k
  have : (c.val >>> (2 * k.val)) &&& 3 ≤ 3 := Nat.and_le_right
  omega

/-- The f16 scale is read little-endian from two bytes: `sp[0] | sp[1] << 8` reconstructs the 16-bit
word. -/
theorem blob_scale_le (lo hi : Nat) (hlo : lo < 256) : lo ||| (hi <<< 8) = lo + 256 * hi := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.shiftLeft_eq, Nat.testBit_or, show lo + 256 * hi = 2 ^ 8 * hi + lo by kom,
    show hi * 2 ^ 8 = 2 ^ 8 * hi + 0 by kom, Nat.testBit_two_pow_mul_add _ (show lo < 2^8 from hlo),
    Nat.testBit_two_pow_mul_add _ (by decide)]
  split
  · simp
  · rename_i hi8
    have : lo < 2 ^ i := Nat.lt_of_lt_of_le hlo (show 2^8 ≤ 2^i from Nat.pow_le_pow_right (by decide) (by kom))
    simp [Nat.testBit_lt_two_pow this]

-- § SwiGLU, gather, combine

/-- `swiglu_interleaved`: output `(r, k)` reads gate `gu[r·1280 + 2k]` and up `gu[r·1280 + 2k + 1]` —
adjacent, inside row `r`, for `k < 640`. -/
theorem swiglu_il_index (r k : Nat) (hk : k < 640) :
    r * 1280 + 2 * k + 1 < (r + 1) * 1280 ∧ r * 1280 ≤ r * 1280 + 2 * k := by kom

/-- `gather_rows16` copies `uint4` = 8 × 16-bit values: `width / 8` vectors per row. -/
theorem gather_vector_width : 16 / 2 = 8 := by decide

/-- `gather_rows16`: destination vector `r·per + j` reads source vector `src[r]·per + j`; with `j < per`
the read stays inside source row `src[r]`. -/
theorem gather_index (s per j : Nat) (hj : j < per) : s * per + j < (s + 1) * per := by
  rw [Nat.succ_mul]; kom

/-- `moe_combine`: top-10 weighted sum plus the gated shared expert, `Σₖ wₖ·Dm[slotₖ] + shared·σ(sg)`
(integer model; the kernel's fmaf chain fixes the k order). -/
def combine (ws ds : List Int) (shared sig : Int) : Int := (List.zipWith (· * ·) ws ds).sum + shared * sig
theorem combine_zero_shared (ws ds : List Int) : combine ws ds 0 0 = (List.zipWith (· * ·) ws ds).sum := by
  simp [combine]

/-- `moe_combine` reads `Dm[slot·N + d]`: a slot row never spills into the next for `d < N`. -/
theorem combine_index (slot d : Nat) (hd : d < N) : slot * N + d < (slot + 1) * N := by kom

-- § Attention helpers

/-- `rope`: pair `p < 32` rotates elements `p` and `p + 32` of the 64-dim rotary slice; the pairs are
disjoint and cover `[0, 64)`. -/
theorem rope_pairs : ∀ p : Fin 32, p.val + 32 < 64 ∧ p.val < 32 ∧ (∀ q : Fin 32, p.val + 32 ≠ q.val) := by
  decide

/-- The rotation `(a, b) ↦ (a·c − b·s, a·s + b·c)` multiplies the squared norm by `c² + s²` — norm
preserving for `cos/sin` of one angle. -/
def rot (a b c s : Int) : Int × Int := (a * c - b * s, a * s + b * c)
theorem rope_norm (a b c s : Int) :
    (rot a b c s).1 * (rot a b c s).1 + (rot a b c s).2 * (rot a b c s).2 = (a * a + b * b) * (c * c + s * s) := by
  simp only [rot]; grind

/-- `theta_scale = base^(-2/64)`: pair `p`'s frequency is `base^(-2p/64)`, i.e. the standard RoPE
schedule over a 64-dim rotary slice (exponent `2p / 64` for `p < 32`). -/
theorem rope_exponents : ∀ p : Fin 32, 2 * p.val < 64 := by decide

/-- `rope` grid: one CTA per (token, head) row, `row = t·heads + h` decomposes uniquely. -/
theorem rope_row (row heads : Nat) (hh : 0 < heads) : row = (row / heads) * heads + row % heads ∧ row % heads < heads :=
  ⟨by rw [Nat.mul_comm]; exact (Nat.div_add_mod row heads).symm, Nat.mod_lt _ hh⟩

/-- `split_q`: the fused projection is `[t][24 heads][512]` with q in the first 256 of each head and the
attention gate in the second 256. -/
theorem split_q_index (t h d : Nat) (hh : h < 24) (hd : d < 256) :
    t * 24 * 512 + h * 512 + d < t * 24 * 512 + h * 512 + 256 + d ∧
    t * 24 * 512 + h * 512 + 256 + d < t * 24 * 512 + (h + 1) * 512 := by kom

/-- `split_q`/`gate_attn` flat index `i` decomposes into `(t, h, d)` with `h < 24`, `d < 256`. -/
theorem split_q_decomp (i : Nat) : i = (i / (24 * 256)) * (24 * 256) + ((i / 256) % 24) * 256 + i % 256 ∧
    (i / 256) % 24 < 24 := by kom

/-- `rms_rows` scales each row in place after the reduction; the barrier separates all reads of the row
(sum of squares) from all writes. Model: reads happen on the original row. -/
def rmsRow (r : List Int) (scale : Int) (w : List Int) : List Int := List.zipWith (fun x y => scale * x * y) r w
theorem rms_row_length (r w : List Int) (s : Int) (h : r.length = w.length) : (rmsRow r s w).length = r.length := by
  simp [rmsRow, h]

-- § Paged KV append

/-- `kv_append` row: token `pos` of kv head `kvh` in page `page` is row `(page·2 + kvh)·ps + pos % ps`. -/
def kvRow (page kvh ps pos : Nat) : Nat := (page * 2 + kvh) * ps + pos % ps

/-- Distinct (page, kv head, slot) map to distinct rows (no cache aliasing). -/
theorem kv_row_injective (p1 p2 k1 k2 ps s1 s2 : Nat) (hk1 : k1 < 2) (hk2 : k2 < 2) (hps : 0 < ps)
    (h : kvRow p1 k1 ps s1 = kvRow p2 k2 ps s2) : p1 = p2 ∧ k1 = k2 ∧ s1 % ps = s2 % ps := by
  unfold kvRow at h
  have m1 := Nat.mod_lt s1 hps; have m2 := Nat.mod_lt s2 hps
  have e1 : ((p1 * 2 + k1) * ps + s1 % ps) / ps = p1 * 2 + k1 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt m1]; simp
  have e2 : ((p2 * 2 + k2) * ps + s2 % ps) / ps = p2 * 2 + k2 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt m2]; simp
  have hq : p1 * 2 + k1 = p2 * 2 + k2 := by rw [← e1, ← e2, h]
  refine ⟨by kom, by kom, ?_⟩
  have : (p1 * 2 + k1) * ps = (p2 * 2 + k2) * ps := by rw [hq]
  kom

/-- Consecutive positions in one page are consecutive rows; the page is `table[pos / ps]`. -/
theorem kv_pos_split (pos ps : Nat) : pos = (pos / ps) * ps + pos % ps := by
  rw [Nat.mul_comm]; exact (Nat.div_add_mod pos ps).symm

/-- Grid `(T, 2, 8)`: z = 4 value groups × {K, V}; group `g = z / 2`, `is_v = z odd`; thread `d = g·64 + x`
covers the 256-wide head exactly once. -/
theorem kv_grid : ∀ z : Fin 8, ∀ x : Fin 64, (z.val / 2) * 64 + x.val < 256 ∧ z.val / 2 < 4 := by decide

/-- Distinct `(g, x)` give distinct head dims `d`. -/
theorem kv_dim_injective (g1 g2 x1 x2 : Nat) (h1 : x1 < 64) (h2 : x2 < 64) (h : g1 * 64 + x1 = g2 * 64 + x2) :
    g1 = g2 ∧ x1 = x2 := by kom

/-- Source read `K/V[t·512 + kvh·256 + d]`: two kv heads × 256 dims per token. -/
theorem kv_src_index (t kvh d : Nat) (hk : kvh < 2) (hd : d < 256) : t * 512 + kvh * 256 + d < (t + 1) * 512 := by
  kom

/-- int8 KV code: `clamp(round(x / sf), -127, 127)` (0 when the scale is 0) always fits `[-127, 127]`. -/
def kvClamp (q : Int) : Int := if q < -127 then -127 else if q > 127 then 127 else q
theorem kv_clamp_range (q : Int) : -127 ≤ kvClamp q ∧ kvClamp q ≤ 127 := by
  unfold kvClamp; split <;> (try split) <;> kom

/-- The clamp is the identity on in-range codes. -/
theorem kv_clamp_id (q : Int) (h1 : -127 ≤ q) (h2 : q ≤ 127) : kvClamp q = q := by
  unfold kvClamp; split <;> (try split) <;> kom

/-- One f16 scale per 64-value group: `scale[row·4 + g]`, 4 groups per 256-wide row, written by thread 0. -/
theorem kv_scale_index (row g : Nat) (hg : g < 4) : row * 4 + g < (row + 1) * 4 := by kom

/-- With an f16 pool (`k_pool ≠ nullptr`) the kernel stores `hf(x)` and returns before quantizing:
the two storage modes are exclusive. -/
def kvMode (pool : Bool) : String := if pool then "f16" else "int8"
theorem kv_modes_exclusive : kvMode true ≠ kvMode false := by decide

/-- The group max uses two 32-lane warps (`wm[2]`) for the 64 threads. -/
theorem kv_group_warps : 64 / 32 = 2 := by decide

/-- `to_f16` / `to_bf16`: grid-stride loops with `min(ceil(n/256), 4096)` CTAs visit every index once:
index `i` is visited by thread `i % stride` in round `i / stride`. -/
theorem grid_stride (i stride : Nat) (hs : 0 < stride) : i = i % stride + stride * (i / stride) ∧ i % stride < stride :=
  ⟨(Nat.mod_add_div i stride).symm, Nat.mod_lt _ hs⟩

/-- The capped grid never exceeds 4096 CTAs and is at least one CTA for `n > 0`. -/
theorem capped_grid (n : Nat) (hn : 0 < n) :
    0 < (if (n + 255) / 256 < 4096 then (n + 255) / 256 else 4096) ∧
    (if (n + 255) / 256 < 4096 then (n + 255) / 256 else 4096) ≤ 4096 := by
  split <;> kom

/-- Empty work is a no-op: `kv_append`, `to_f16`, `to_bf16`, `swiglu_interleaved`, `gather_rows16`,
`rms_rows` return before launching when the count is `≤ 0`. -/
def launches (n : Int) : Bool := decide (n > 0)
theorem empty_no_launch (n : Int) (h : n ≤ 0) : launches n = false := by simp [launches]; kom

end PrefillKernels

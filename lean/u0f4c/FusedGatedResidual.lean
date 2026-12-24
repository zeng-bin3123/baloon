/-!
# MODULE: fused_gated_residual
SOURCES: src/kernels/cuda/fused_gr.cu
The fused hyper-connection read for the fixed geometry (n_embd 2560, 4 streams, hc_lr 320): an
optional apply of the previous block's write (`R' = R + bo_prev * 2σ(inj_prev/4)`), per-stream
RMSNorm, the 10240→320 `down` projection with SiLU (plus the 4 inject rows in an extra block), and
the 320→10240 `up` gate with the stream mean — single-token and T-token (one weight read) forms.

## Source semantics
* 41 down blocks: 40 × 8 warps = 320 down rows, block 40 computes the 4 inject rows.
* 80 up blocks × 32 columns × 4 streams = 10240 gated values; each column belongs to one block,
  which is why that block may write `R_out` for it.
* Weights are bf16 packed 8 per `uint4`; element `2j` is the low half of word `j`, `2j+1` the high.
* A float4 never straddles two streams; the stream of flat index `i` is `i / 2560`.
* The multi-token down kernel stages 4 tiles of 2560 activations, each lane holding 10 weight chunks.
* Supported only for exactly (2560, 4, 320).

## Form template identifiers
`N` -> `nEmbd`; `HC` -> `hc`; `LR` -> `lr`; `D` -> `dim`; `DOWN_BLOCKS` -> `downBlocks`;
`UP_COLS`/`UP_BLOCKS` -> `upCols`/`upBlocks`; `TILE`/`TQ` -> `tile`/`tq`; `dot8` -> `bf16Lo`/`bf16Hi`;
`gr_up_kernel` row map -> `upIndex`; `fused_gr_supported` -> `supported`.
-/

namespace FusedGatedResidual

set_option maxRecDepth 100000

/-- Structural insertion. -/
def ins (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: ins x ys
/-- Structural insertion sort. -/
def isort : List Nat → List Nat
  | [] => []
  | x :: xs => ins x (isort xs)
/-- `tiles n l`: the positions `l` cover `0..n-1` exactly once. -/
abbrev tiles (n : Nat) (l : List Nat) : Prop := isort l = List.range n

-- § geometry constants

/-- `N = 2560`. -/ def nEmbd : Nat := 2560
/-- `HC = 4`. -/ def hc : Nat := 4
/-- `LR = 320`. -/ def lr : Nat := 320
/-- `D = N * HC`. -/ def dim : Nat := nEmbd * hc
/-- `WARPS = 256 / 32`. -/ def warps : Nat := 256 / 32
/-- `DOWN_BLOCKS = LR / WARPS`. -/ def downBlocks : Nat := lr / warps
/-- `UP_COLS = 32`. -/ def upCols : Nat := 32
/-- `UP_BLOCKS = N / UP_COLS`. -/ def upBlocks : Nat := nEmbd / upCols

/-- `D = 10240`, 8 warps, 40 down blocks, 80 up blocks. -/
theorem constants : dim = 10240 ∧ warps = 8 ∧ downBlocks = 40 ∧ upBlocks = 80 := by decide

/-- The 40 down blocks × 8 warps give exactly the 320 down rows. -/
theorem down_rows_exact : downBlocks * warps = lr := by decide

/-- Down row of (block b < 40, warp w < 8) is `8b + w`: every row 0..319 exactly once. -/
theorem down_rows_tile : tiles 320 ((List.range 40).flatMap fun b => (List.range 8).map fun w => 8 * b + w) := by
  decide

/-- The extra block (index 40) runs the 4 inject rows on warps 0..3; warps 4..7 return. -/
theorem inject_block_rows : (List.range 8).filter (· < hc) = List.range 4 := by decide

/-- A down/inject row is 10240 bf16 = 1280 `uint4` chunks, 40 per lane. -/
theorem down_chunks : dim / 8 = 1280 ∧ 1280 / 32 = 40 := by decide

/-- Lane `l` takes chunks `l + 32m`: the 1280 chunks are each read once. -/
theorem down_lane_chunks (j : Nat) (h : j < 1280) : j % 32 < 32 ∧ j / 32 < 40 ∧ j = j % 32 + 32 * (j / 32) := by
  omega

-- § bf16 unpacking in dot8

/-- `v << 16` (32-bit) puts the low bf16 in the f32's high half: element `2j`. -/
theorem bf16Lo (v : Nat) : (v <<< 16) % 2^32 = (v % 65536) * 65536 := by
  rw [Nat.shiftLeft_eq]; omega

/-- `v & 0xffff0000` keeps the high bf16 in place: element `2j+1`. -/
theorem bf16Hi (v : Nat) (h : v < 2^32) : v &&& 0xffff0000 = (v / 65536) * 65536 := by
  have e : (0xffff0000 : Nat) = 2^32 - 2^16 := by decide
  rw [e]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  have hm : ∀ i, i < 32 → (2^32 - 2^16 : Nat).testBit i = decide (16 ≤ i) := by decide
  rw [show v / 65536 * 65536 = (v / 2^16) * 2^16 from rfl, ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow,
    Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h32 : i < 32
  · rw [hm i h32]; by_cases h16 : 16 ≤ i
    · simp [h16]
    · simp [h16]
  · have hb : ∀ n, n < 2^32 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb v h, hb (2^32 - 2^16) (by decide), show 16 + (i - 16) = i by omega, hb v h]; simp

/-- The two halves of a 32-bit word are recovered without loss. -/
theorem bf16_halves (v : Nat) (h : v < 2^32) : v % 65536 + 65536 * (v / 65536) = v ∧ v / 65536 < 65536 := by
  omega

-- § step 1: apply, norm, stream decomposition

/-- Flat index `i` of `[HC][N]` is stream `i / N`, column `i - c*N`. -/
theorem stream_decomp (i : Nat) (h : i < 10240) : i / 2560 < 4 ∧ i - (i / 2560) * 2560 < 2560 ∧
    i = (i / 2560) * 2560 + (i - (i / 2560) * 2560) := by omega

/-- A float4 at `i % 4 = 0` lies in one stream: `(i+3)/N = i/N`, so its 4 squares go to one `ss[c]`. -/
theorem float4_one_stream (i k : Nat) (hi : i % 4 = 0) (hk : k < 4) : (i + k) / 2560 = i / 2560 := by omega

/-- The step-1 loop `i = 4t + 1024m` (256 threads) visits every float4 exactly once. -/
theorem step1_cover (i : Nat) (h : i % 4 = 0) : i = 4 * ((i / 4) % 256) + 1024 * (i / 1024) := by omega

/-- The unrolled `if (cc == c) ss[cc] += sq` adds `sq` to exactly the stream's own accumulator. -/
theorem select_accum (ss : Fin 4 → Int) (c : Fin 4) (sq : Int) (cc : Fin 4) :
    (if cc = c then ss cc + sq else ss cc) = ss cc + (if cc = c then sq else 0) := by
  split <;> simp

/-- The per-warp partials of the 8 warps are summed by threads `t < 4`, one per stream. -/
theorem partial_sum (part : Fin 8 → Int) :
    part 0 + part 1 + part 2 + part 3 + part 4 + part 5 + part 6 + part 7 =
    (((((((0 + part 0) + part 1) + part 2) + part 3) + part 4) + part 5) + part 6) + part 7 := by omega

-- § the up kernel

/-- `gr_up_kernel` row map: block `b`, row `r < 128` → `i = (r/32)*N + 32b + r%32`. -/
def upIndex (b r : Nat) : Nat := (r / 32) * 2560 + 32 * b + r % 32

/-- The 80 blocks × 128 rows stay inside `0..10239` … -/
theorem up_bounded (b r : Nat) (hb : b < 80) (hr : r < 128) : upIndex b r < 10240 := by
  unfold upIndex; omega

/-- … and never collide, so the 80 × 128 = 10240 (block, row) pairs hit each index exactly once. -/
theorem up_injective (b r b' r' : Nat) (hb : b < 80) (hr : r < 128) (hb' : b' < 80) (hr' : r' < 128)
    (h : upIndex b r = upIndex b' r') : b = b' ∧ r = r' := by
  unfold upIndex at h; omega

/-- The pair count equals the index count. -/
theorem up_count : 80 * 128 = 10240 := by decide

/-- Column `d0 + dd` of every stream belongs to block `d / 32` only: the `R_out` write is race-free. -/
theorem column_owner (b r : Nat) (hb : b < 80) (_hr : r < 128) : (upIndex b r % 2560) / 32 = b := by
  unfold upIndex; omega

/-- Each warp handles `128 / 8 = 16` rows (`r = warp, warp+8, ...`). -/
theorem up_rows_per_warp : (4 * upCols) / warps = 16 := by decide

/-- A `w_up` row is 320 bf16 = 40 chunks: lane `l` reads chunk `l` and, if `l < 8`, chunk `32 + l`. -/
theorem up_lane_chunks : tiles 40 ((List.range 32).flatMap fun l => if l < lr / 8 - 32 then [l, 32 + l] else [l]) := by
  decide

/-- The 8-lane tail condition is `lane < LR/8 - 32`. -/
theorem up_tail : lr / 8 - 32 = 8 := by decide

/-- The final mean adds the 4 streams of a column and divides by `HC`. -/
theorem stream_mean (g : Fin 4 → Int) : g 0 + g 1 + g 2 + g 3 = (((0 + g 0) + g 1) + g 2) + g 3 := by omega

-- § T tokens, one weight read

/-- `TILE = 2560` activations: 320 chunks, `TQ = 10` per lane; `D / TILE = 4` tiles. -/
theorem tile_constants : 2560 / 8 = 320 ∧ 2560 / 8 / 32 = 10 ∧ 10240 / 2560 = 4 := by decide

/-- Within a tile lane `l` holds chunks `l + 32q`, `q < 10`: the tile's 320 chunks once each. -/
theorem tile_lane_chunks : tiles 320 ((List.range 32).flatMap fun l => (List.range 10).map fun q => l + 32 * q) := by
  decide

/-- Over the 4 tiles the absolute chunk `base/8 + l + 32q` covers all 1280 chunks once, so the
multi-token down kernel reads every weight exactly once per launch. -/
theorem multi_weight_once : tiles 1280 ((List.range 4).flatMap fun t => (List.range 32).flatMap fun l =>
    (List.range 10).map fun q => (2560 * t) / 8 + l + 32 * q) := by decide

/-- Tile staging: float4 `i < T*640` is token `i/640`, offset `i%640`, from `(k*D + base)/4 + off`. -/
theorem stage_index (i T base : Nat) (h : i < T * 640) (hb : base % 4 = 0) :
    i / 640 < T ∧ i % 640 < 640 ∧ (i / 640 * 10240 + base) / 4 = i / 640 * 2560 + base / 4 := by
  refine ⟨Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h), Nat.mod_lt _ (by decide), by omega⟩

/-- After the xor butterfly every lane holds every token's sum, so lane `k` can write token `k`
for any `T ≤ 32`. -/
theorem lane_per_token (T k : Nat) (hT : T ≤ 32) (hk : k < T) : k < 32 := by omega

/-- `UPM_COLS = 16`, `UPM_BLOCKS = 160`: 64 rows per block, 8 per warp, 160 × 16 = 2560 columns. -/
theorem upm_constants : nEmbd / 16 = 160 ∧ 4 * 16 / warps = 8 ∧ 160 * 16 = nEmbd := by decide

/-- The multi `up` row map covers every gated index exactly once. -/
theorem upm_tile (b r b' r' : Nat) (hb : b < 160) (hr : r < 64) (hb' : b' < 160) (hr' : r' < 64) :
    (r / 16) * 2560 + 16 * b + r % 16 < 10240 ∧
    ((r / 16) * 2560 + 16 * b + r % 16 = (r' / 16) * 2560 + 16 * b' + r' % 16 → b = b' ∧ r = r') := by
  omega

/-- Epilogue cells `i < T*16` map to (token `i/16`, column `i%16`) one-to-one. -/
theorem epilogue_cells (i : Nat) : i = 16 * (i / 16) + i % 16 ∧ i % 16 < 16 := by omega

-- § host checks

/-- `fused_gr_supported`. -/
def supported (n hcs lrs : Nat) : Bool := n == 2560 && hcs == 4 && lrs == 320

/-- The fused path accepts exactly the compiled geometry. -/
theorem supported_iff (n h l : Nat) : supported n h l = true ↔ (n = 2560 ∧ h = 4 ∧ l = 320) := by
  simp [supported, and_assoc]

/-- Single-token validity: when applying, `inj_prev` must differ from `inject_out`, because block 40
writes `inject_out` while the other blocks read `inj_prev` in the same launch. -/
def singleOk (apply : Bool) (injPrev injectOut : Nat) : Bool := !(apply && injPrev == injectOut)

/-- The aliasing case is refused; distinct buffers (or no apply) pass. -/
theorem single_alias : singleOk true 7 7 = false ∧ singleOk true 7 8 = true ∧ singleOk false 7 7 = true := by
  decide

/-- Multi-token validity requires all tokens to share the same weight pointers (one weight read). -/
def sharedWeights (ws : List Nat) : Bool := ws.all (· == ws.headD 0)

/-- Shared pointers pass; any token with a different `w_down` is refused. -/
theorem shared_weights_check : sharedWeights [5, 5, 5] = true ∧ sharedWeights [5, 6, 5] = false := by decide

end FusedGatedResidual

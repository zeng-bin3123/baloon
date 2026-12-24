/-!
# MODULE: fused_gated_residual
SOURCES: src/kernels/cuda/fused_gr.cu
Fused hyper-connection read path for the locked geometry (n_embd=2560, hc=4, hc_lr=320).
-/

namespace FusedGatedResidual

set_option maxRecDepth 100000

/-- Ordered insertion into a sorted list. -/
def ins (x : Nat) : List Nat → List Nat
  | [] => [x]
  | h :: tl => if x ≤ h then x :: h :: tl else h :: ins x tl
/-- Sort via repeated insertion. -/
def isort : List Nat → List Nat
  | [] => []
  | hd :: rest => ins hd (isort rest)
/-- The permutation `l` tiles `0..n-1` when sorting it yields `List.range n`. -/
abbrev tiles (n : Nat) (l : List Nat) := isort l = List.range n

-- § fixed geometry

def nEmbd : Nat := 2560
def hc : Nat := 4
def lr : Nat := 320
def dim : Nat := nEmbd * hc
def warps : Nat := 256 / 32
def downBlocks : Nat := lr / warps
def upCols : Nat := 32
def upBlocks : Nat := nEmbd / upCols

theorem constants : dim = 10240 ∧ warps = 8 ∧ downBlocks = 40 ∧ upBlocks = 80 := by
  unfold dim warps downBlocks upBlocks nEmbd hc lr upCols; decide

theorem down_rows_exact : downBlocks * warps = lr := by
  unfold downBlocks warps lr; decide

theorem down_rows_tile : tiles 320 ((List.range 40).flatMap fun b => (List.range 8).map fun w => 8 * b + w) := by
  unfold tiles isort ins; decide

theorem inject_block_rows : (List.range 8).filter (· < hc) = List.range 4 := by
  unfold hc; decide

theorem down_chunks : dim / 8 = 1280 ∧ 1280 / 32 = 40 := by
  refine ⟨?_, ?_⟩
  · unfold dim nEmbd hc; decide
  · decide

theorem down_lane_chunks (j : Nat) (h : j < 1280) : j % 32 < 32 ∧ j / 32 < 40 ∧ j = j % 32 + 32 * (j / 32) := by
  refine ⟨Nat.mod_lt _ (by omega), ?_, ?_⟩ <;> omega

-- § bf16 extraction via dot8

theorem bf16Lo (v : Nat) : (v <<< 16) % 2^32 = (v % 65536) * 65536 := by
  rw [Nat.shiftLeft_eq]
  omega

theorem bf16Hi (v : Nat) (h : v < 2^32) : v &&& 0xffff0000 = (v / 65536) * 65536 := by
  have mask_val : (0xffff0000 : Nat) = 2^32 - 2^16 := by decide
  rw [mask_val]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  have hmask : ∀ i, i < 32 → (2^32 - 2^16 : Nat).testBit i = decide (16 ≤ i) := by decide
  rw [show v / 65536 * 65536 = (v / 2^16) * 2^16 from rfl,
      ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow,
      Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases hi32 : i < 32
  · rw [hmask i hi32]; by_cases hi16 : 16 ≤ i <;> simp [hi16]
  · have hlt : ∀ n, n < 2^32 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hlt v h, hlt (2^32 - 2^16) (by decide),
        show 16 + (i - 16) = i by omega, hlt v h]; simp

theorem bf16_halves (v : Nat) (h : v < 2^32) : v % 65536 + 65536 * (v / 65536) = v ∧ v / 65536 < 65536 := by
  constructor <;> omega

-- § step 1: apply / norm / stream decomposition

theorem stream_decomp (i : Nat) (h : i < 10240) : i / 2560 < 4 ∧ i - (i / 2560) * 2560 < 2560 ∧
    i = (i / 2560) * 2560 + (i - (i / 2560) * 2560) := by
  refine ⟨?_, ?_, ?_⟩ <;> omega

theorem float4_one_stream (i k : Nat) (hi : i % 4 = 0) (hk : k < 4) : (i + k) / 2560 = i / 2560 := by
  have hk3 : k ≤ 3 := by omega
  omega

theorem step1_cover (i : Nat) (h : i % 4 = 0) : i = 4 * ((i / 4) % 256) + 1024 * (i / 1024) := by
  have := Nat.div_add_mod (i / 4) 256; omega

theorem select_accum (ss : Fin 4 → Int) (c : Fin 4) (sq : Int) (cc : Fin 4) :
    (if cc = c then ss cc + sq else ss cc) = ss cc + (if cc = c then sq else 0) := by
  split <;> simp_all

theorem partial_sum (part : Fin 8 → Int) :
    part 0 + part 1 + part 2 + part 3 + part 4 + part 5 + part 6 + part 7 =
    (((((((0 + part 0) + part 1) + part 2) + part 3) + part 4) + part 5) + part 6) + part 7 := by ring

-- § up projection kernel

def upIndex (b r : Nat) : Nat := (r / 32) * nEmbd + 32 * b + r % 32

theorem up_bounded (b r : Nat) (hb : b < 80) (hr : r < 128) : upIndex b r < 10240 := by
  simp only [upIndex, nEmbd]; omega

theorem up_injective (b r b' r' : Nat) (hb : b < 80) (hr : r < 128) (hb' : b' < 80) (hr' : r' < 128)
    (h : upIndex b r = upIndex b' r') : b = b' ∧ r = r' := by
  simp only [upIndex, nEmbd] at h; omega

theorem up_count : 80 * 128 = 10240 := by norm_num

theorem column_owner (b r : Nat) (hb : b < 80) (_hr : r < 128) : (upIndex b r % 2560) / 32 = b := by
  simp only [upIndex, nEmbd]; omega

theorem up_rows_per_warp : (4 * upCols) / warps = 16 := by
  unfold upCols warps; decide

theorem up_lane_chunks : tiles 40 ((List.range 32).flatMap fun l => if l < lr / 8 - 32 then [l, 32 + l] else [l]) := by
  unfold tiles isort ins lr; decide

theorem up_tail : lr / 8 - 32 = 8 := by unfold lr; decide

theorem stream_mean (g : Fin 4 → Int) : g 0 + g 1 + g 2 + g 3 = (((0 + g 0) + g 1) + g 2) + g 3 := by ring

-- § batched path (T tokens, single weight load)

theorem tile_constants : 2560 / 8 = 320 ∧ 2560 / 8 / 32 = 10 ∧ 10240 / 2560 = 4 := by
  refine ⟨?_, ?_, ?_⟩ <;> decide

theorem tile_lane_chunks : tiles 320 ((List.range 32).flatMap fun l => (List.range 10).map fun q => l + 32 * q) := by
  unfold tiles isort ins; decide

theorem multi_weight_once : tiles 1280 ((List.range 4).flatMap fun t => (List.range 32).flatMap fun l =>
    (List.range 10).map fun q => (2560 * t) / 8 + l + 32 * q) := by
  unfold tiles isort ins; decide

theorem stage_index (i T base : Nat) (h : i < T * 640) (hb : base % 4 = 0) :
    i / 640 < T ∧ i % 640 < 640 ∧ (i / 640 * 10240 + base) / 4 = i / 640 * 2560 + base / 4 := by
  refine ⟨Nat.div_lt_of_lt_mul (by linarith), Nat.mod_lt _ (by omega), by omega⟩

theorem lane_per_token (T k : Nat) (hT : T ≤ 32) (hk : k < T) : k < 32 := by
  exact Nat.lt_of_lt_of_le hk hT

theorem upm_constants : nEmbd / 16 = 160 ∧ 4 * 16 / warps = 8 ∧ 160 * 16 = nEmbd := by
  unfold nEmbd warps; decide

theorem upm_tile (b r b' r' : Nat) (hb : b < 160) (hr : r < 64) (hb' : b' < 160) (hr' : r' < 64) :
    (r / 16) * 2560 + 16 * b + r % 16 < 10240 ∧
    ((r / 16) * 2560 + 16 * b + r % 16 = (r' / 16) * 2560 + 16 * b' + r' % 16 → b = b' ∧ r = r') := by
  constructor
  · omega
  · intro heq; omega

theorem epilogue_cells (i : Nat) : i = 16 * (i / 16) + i % 16 ∧ i % 16 < 16 := by
  exact ⟨by omega, Nat.mod_lt _ (by omega)⟩

-- § host-side checks

def supported (n hcs lrs : Nat) : Bool := (n == 2560) && (hcs == 4) && (lrs == 320)

theorem supported_iff (n h l : Nat) : supported n h l = true ↔ (n = 2560 ∧ h = 4 ∧ l = 320) := by
  simp only [supported, Bool.and_eq_true, beq_iff_eq, and_assoc]

def singleOk (apply : Bool) (injPrev injectOut : Nat) : Bool := !apply || !(injPrev == injectOut)

theorem single_alias : singleOk true 7 7 = false ∧ singleOk true 7 8 = true ∧ singleOk false 7 7 = true := by
  unfold singleOk; decide

def sharedWeights (ws : List Nat) : Bool := ws.all fun w => w == ws.headD 0

theorem shared_weights_check : sharedWeights [5, 5, 5] = true ∧ sharedWeights [5, 6, 5] = false := by
  unfold sharedWeights; decide

end FusedGatedResidual

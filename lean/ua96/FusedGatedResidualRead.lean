/-!
Fused gated-residual read kernel geometry: block/warp tiling for the specialised
n_embd=2560, hc=4, lr=320 path of gr_read.
-/

namespace Ref.FusedGr

def N : Nat := 2560
def HC : Nat := 4
def D : Nat := 10240
def LR : Nat := 320
def THREADS : Nat := 256
def WARPS : Nat := 8
def DOWN_BLOCKS : Nat := 40
def UP_COLS : Nat := 32
def UP_BLOCKS : Nat := 80
def TILE : Nat := 2560
def TQ : Nat := 10
def UPM_COLS : Nat := 16
def UPM_BLOCKS : Nat := 160

theorem d_eq : N * HC = D := by decide

theorem warps_eq : THREADS / 32 = WARPS := by
  unfold THREADS WARPS; norm_num

theorem down_blocks_eq : LR / WARPS = DOWN_BLOCKS := by
  unfold LR WARPS DOWN_BLOCKS; norm_num

theorem down_rows_exact : DOWN_BLOCKS * WARPS = LR := by
  unfold DOWN_BLOCKS WARPS LR; norm_num

theorem up_blocks_eq : N / UP_COLS = UP_BLOCKS ∧ UP_BLOCKS * UP_COLS = N := by
  unfold N UP_COLS UP_BLOCKS; exact ⟨by norm_num, by norm_num⟩

theorem upm_blocks_eq : N / UPM_COLS = UPM_BLOCKS ∧ UPM_BLOCKS * UPM_COLS = N := by
  unfold N UPM_COLS UPM_BLOCKS; exact ⟨by norm_num, by norm_num⟩

theorem up_rows_per_warp : HC * UP_COLS = 128 ∧ HC * UP_COLS / WARPS = 16 := by
  unfold HC UP_COLS WARPS; exact ⟨by norm_num, by norm_num⟩

theorem upm_rows_per_warp : HC * UPM_COLS = 64 ∧ HC * UPM_COLS / WARPS = 8 := by
  unfold HC UPM_COLS WARPS; exact ⟨by norm_num, by norm_num⟩

theorem down_chunks : D / 8 = 1280 ∧ 1280 / 32 = 40 := by
  unfold D; exact ⟨by norm_num, by norm_num⟩

theorem up_chunks : LR / 8 = 40 ∧ 40 = 32 + 8 := by
  unfold LR; exact ⟨by norm_num, by norm_num⟩

theorem tile_geometry : D / TILE = 4 ∧ TILE / 8 / 32 = TQ ∧ TQ * 32 * 8 = TILE := by
  unfold D TILE TQ; exact ⟨by norm_num, by norm_num, by norm_num⟩

theorem dyn_smem_bytes (T : Nat) : T * 2560 * 4 = T * 10240 := by ring

theorem stream_decomp (i : Nat) (hi : i < 10240) :
    i / 2560 < 4 ∧ i / 2560 * 2560 + i % 2560 = i := by
  constructor <;> omega

theorem float4_same_stream (i : Nat) (hi : i < 10240) (h4 : i % 4 = 0) :
    (i + 3) / 2560 = i / 2560 := by
  show (i + 3) / 2560 = i / 2560; omega

theorem norm_loop_cover (i : Nat) (hi : i < 10240) (h4 : i % 4 = 0) :
    ∃ t k, t < 256 ∧ k < 10 ∧ i = t * 4 + k * 1024 := by
  exact ⟨(i % 1024) / 4, i / 1024, by omega, by omega, by omega⟩

theorem down_row_lt (blk warp : Nat) (hb : blk < 40) (hw : warp < 8) : blk * 8 + warp < 320 := by
  nlinarith

theorem down_row_cover (row : Nat) (h : row < 320) :
    ∃ blk warp, blk < 40 ∧ warp < 8 ∧ row = blk * 8 + warp :=
  ⟨row / 8, row % 8, by omega, by omega, by omega⟩

theorem up_row_lt (c blk dd : Nat) (hc : c < 4) (hb : blk < 80) (hd : dd < 32) :
    c * 2560 + (blk * 32 + dd) < 10240 := by nlinarith

theorem up_col_cover (d : Nat) (h : d < 2560) :
    ∃ blk dd, blk < 80 ∧ dd < 32 ∧ blk * 32 + dd = d :=
  ⟨d / 32, d % 32, by omega, by omega, by omega⟩

theorem up_col_unique (blk dd blk' dd' : Nat) (hd : dd < 32) (hd' : dd' < 32)
    (h : blk * 32 + dd = blk' * 32 + dd') : blk = blk' ∧ dd = dd' :=
  And.intro (by omega) (by omega)

theorem upm_col_cover (d : Nat) (h : d < 2560) :
    ∃ blk dd, blk < 160 ∧ dd < 16 ∧ blk * 16 + dd = d :=
  ⟨d / 16, d % 16, by omega, by omega, by omega⟩

theorem lane_token_fits (T k : Nat) (hT : T ≤ 32) (hk : k < T) : k < 32 := by
  linarith

theorem lr_lane_cover (k : Nat) (h : k < 320) :
    ∃ lane j, lane < 32 ∧ j < 10 ∧ k = lane + 32 * j :=
  ⟨k % 32, k / 32, by omega, by omega, by omega⟩

end Ref.FusedGr

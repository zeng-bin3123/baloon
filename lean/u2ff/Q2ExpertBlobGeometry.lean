/-!
# MODULE: q2_expert_blob_geometry
Expert blob layout verification for the Q2_0 routed-expert format.
-/

namespace Ref.Q2ExpertGeometry

def hidden_width : Nat := 2560
def expert_inner_width : Nat := 640
def num_experts : Nat := 512
def weight_block : Nat := 64
def activation_chunk : Nat := 32
def block_bytes : Nat := 18
def max_chunks : Nat := hidden_width / activation_chunk
def code_bytes_per_gu_row : Nat := hidden_width * 2 / 8
def code_bytes_per_d_row : Nat := expert_inner_width * 2 / 8
def scale_blocks_gu : Nat := hidden_width / weight_block
def scale_blocks_d : Nat := expert_inner_width / weight_block
def expert_blob : Nat := 3 * (hidden_width * expert_inner_width * block_bytes / weight_block)
def offset_gu_codes : Nat := 0
def offset_d_codes : Nat := 2 * expert_inner_width * code_bytes_per_gu_row
def offset_gu_scales : Nat := offset_d_codes + 1 * hidden_width * code_bytes_per_d_row
def offset_d_scales : Nat := offset_gu_scales + 2 * expert_inner_width * scale_blocks_gu * 2

theorem hidden_width_val : hidden_width = 2560 := by unfold hidden_width; rfl
theorem expert_inner_width_val : expert_inner_width = 640 := by unfold expert_inner_width; rfl
theorem max_chunks_is_80 : max_chunks = 80 := by unfold max_chunks hidden_width activation_chunk; decide
theorem gu_row_bytes_is_640 : code_bytes_per_gu_row = 640 := by unfold code_bytes_per_gu_row hidden_width; decide
theorem d_row_bytes_is_160 : code_bytes_per_d_row = 160 := by unfold code_bytes_per_d_row expert_inner_width; decide
theorem gu_blocks_is_40 : scale_blocks_gu = 40 := by unfold scale_blocks_gu hidden_width weight_block; decide
theorem d_blocks_is_10 : scale_blocks_d = 10 := by unfold scale_blocks_d expert_inner_width weight_block; decide
theorem blob_is_1382400 : expert_blob = 1382400 := by
  unfold expert_blob hidden_width expert_inner_width block_bytes weight_block; decide
theorem d_codes_at_819200 : offset_d_codes = 819200 := by
  unfold offset_d_codes expert_inner_width code_bytes_per_gu_row hidden_width; decide
theorem gu_scales_at_1228800 : offset_gu_scales = 1228800 := by
  unfold offset_gu_scales offset_d_codes expert_inner_width code_bytes_per_gu_row hidden_width code_bytes_per_d_row; decide
theorem d_scales_at_1331200 : offset_d_scales = 1331200 := by
  unfold offset_d_scales offset_gu_scales offset_d_codes expert_inner_width code_bytes_per_gu_row hidden_width
         code_bytes_per_d_row scale_blocks_gu weight_block; decide

theorem block_decomposition : block_bytes = 2 + weight_block * 2 / 8 := by
  unfold block_bytes weight_block; decide
theorem block_is_two_chunks : weight_block = 2 * activation_chunk := by
  unfold weight_block activation_chunk; decide
theorem hidden_tiles_by_chunks : hidden_width = max_chunks * activation_chunk := by
  unfold hidden_width max_chunks activation_chunk; decide
theorem gu_chunks_eq_twice_blocks : hidden_width / activation_chunk = 2 * scale_blocks_gu := by
  unfold hidden_width activation_chunk scale_blocks_gu weight_block; decide
theorem d_chunks_eq_twice_blocks : expert_inner_width / activation_chunk = 2 * scale_blocks_d := by
  unfold expert_inner_width activation_chunk scale_blocks_d weight_block; decide
theorem inner_in_scratch : expert_inner_width / activation_chunk ≤ max_chunks := by
  unfold expert_inner_width activation_chunk max_chunks hidden_width; decide

-- anonymous constructor to avoid sequential simp issues
theorem sixteen_code_bytes_per_block :
    code_bytes_per_gu_row = scale_blocks_gu * 16 ∧ code_bytes_per_d_row = scale_blocks_d * 16 :=
  ⟨by rw [gu_row_bytes_is_640, gu_blocks_is_40],
   by rw [d_row_bytes_is_160, d_blocks_is_10]⟩

theorem planes_ordered :
    offset_gu_codes ≤ offset_d_codes ∧ offset_d_codes ≤ offset_gu_scales ∧
    offset_gu_scales ≤ offset_d_scales := by
  rw [d_codes_at_819200, gu_scales_at_1228800, d_scales_at_1331200, show offset_gu_codes = 0 from rfl]
  decide

theorem planes_tile_blob :
    offset_d_scales + 1 * hidden_width * scale_blocks_d * 2 = expert_blob := by
  rw [d_scales_at_1331200, hidden_width_val, d_blocks_is_10, blob_is_1382400]

theorem code_plane_total :
    offset_gu_scales = 3 * (hidden_width * expert_inner_width * 2 / 8) := by
  rw [gu_scales_at_1228800, hidden_width_val, expert_inner_width_val]

theorem scale_plane_total :
    expert_blob - offset_gu_scales = 3 * (hidden_width * expert_inner_width / weight_block * 2) := by
  rw [blob_is_1382400, gu_scales_at_1228800, hidden_width_val, expert_inner_width_val]
  unfold weight_block; decide

theorem gu_row_in_plane (r : Nat) (hr : r < expert_inner_width) :
    offset_gu_codes + (2 * r + 1) * code_bytes_per_gu_row + code_bytes_per_gu_row ≤ offset_d_codes := by
  simp only [gu_row_bytes_is_640, d_codes_at_819200, expert_inner_width_val, show offset_gu_codes = 0 from rfl] at hr ⊢
  omega
theorem down_row_in_plane (r : Nat) (hr : r < hidden_width) :
    offset_d_codes + (r + 1) * code_bytes_per_d_row ≤ offset_gu_scales := by
  simp only [d_row_bytes_is_160, d_codes_at_819200, gu_scales_at_1228800, hidden_width_val] at hr ⊢; omega
theorem gu_scale_in_plane (r : Nat) (hr : r < expert_inner_width) :
    offset_gu_scales + ((2 * r + 1) * scale_blocks_gu * 2 + scale_blocks_gu * 2) ≤ offset_d_scales := by
  simp only [gu_blocks_is_40, gu_scales_at_1228800, d_scales_at_1331200, expert_inner_width_val] at hr ⊢; omega
theorem down_scale_in_plane (r : Nat) (hr : r < hidden_width) :
    offset_d_scales + (r + 1) * scale_blocks_d * 2 ≤ expert_blob := by
  simp only [d_blocks_is_10, d_scales_at_1331200, blob_is_1382400, hidden_width_val] at hr ⊢; omega
theorem chunk_idx_bounded (b : Nat) (hb : b < scale_blocks_gu) : 2 * b + 1 < max_chunks := by
  simp only [gu_blocks_is_40, max_chunks_is_80] at hb ⊢; omega

end Ref.Q2ExpertGeometry

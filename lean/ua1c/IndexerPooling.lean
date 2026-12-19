/-!
Unit ua1c077067b — model of the indexer key pooling in `indexer_key_append` (`src/ilu_qsa_step.cu`) with the
helpers of `include/baloon/qsa_cache_step.hpp` (`block_completes`, `indexer_buffers`, `align16`), r = 4,
idx_dim = 128 floats.
-/
namespace Baloon.Ua1c.KeyPooling

def block_completes (pos : Nat) : Bool := pos % 4 == 3
def tail_row (pos : Nat) : Nat := pos % 4
def pooled_block (pos : Nat) : Nat := pos / 4
def rope_pos (pos_base pos : Nat) : Nat := pos_base + pos / 4 * 4

/-- Pad `n` by its distance to the next multiple of 16. -/
def align16_bytes (n : Nat) : Nat := n + (16 - n % 16) % 16

/-- `indexer_buffers(max_cells, 128, 4)` byte layout: tail | pooled | dead. -/
def rows_of (max_cells : Nat) : Nat := max_cells / 4 + 1
def pooled_off : Nat := align16_bytes (3 * 128 * 4)
def dead_off (max_cells : Nat) : Nat := pooled_off + align16_bytes (rows_of max_cells * 128 * 4)
def total_bytes (max_cells : Nat) : Nat := dead_off max_cells + align16_bytes (128 * 4)

theorem completes_iff (pos : Nat) : block_completes pos = true ↔ (pos + 1) % 4 = 0 := by
  simp [block_completes]; omega

theorem tail_row_lt (pos : Nat) (h : block_completes pos = false) : tail_row pos < 3 := by
  simp [block_completes] at h; unfold tail_row; omega

theorem completion_count (pos : Nat) (h : block_completes pos = true) :
    pooled_block pos + 1 = (pos + 1) / 4 := by
  rw [completes_iff] at h; unfold pooled_block; omega

theorem block_starts_three_back (pos : Nat) (h : block_completes pos = true) :
    pooled_block pos * 4 + 3 = pos := by
  rw [completes_iff] at h; unfold pooled_block; omega

theorem same_block_until_completion (pos : Nat) (h : block_completes pos = false) :
    pooled_block (pos + 1) = pooled_block pos := by
  simp [block_completes] at h; unfold pooled_block; omega

theorem rope_pos_le (pos_base pos : Nat) : rope_pos pos_base pos ≤ pos_base + pos := by
  unfold rope_pos; omega

theorem rope_pos_zero : rope_pos 0 0 = 0 := rfl

theorem rope_pos_aligned (pos_base pos : Nat) (h : pos_base % 4 = 0) : rope_pos pos_base pos % 4 = 0 := by
  unfold rope_pos; omega

theorem completed_row_fits (pos max_cells : Nat) (hp : pos < max_cells) (h : block_completes pos = true) :
    pooled_block pos + 1 < rows_of max_cells := by
  rw [completes_iff] at h; unfold pooled_block rows_of; omega

theorem align16_bytes_covers (n : Nat) : n ≤ align16_bytes n := by unfold align16_bytes; omega
theorem align16_bytes_aligned (n : Nat) : align16_bytes n % 16 = 0 := by unfold align16_bytes; omega

theorem indexer_regions_ordered (max_cells : Nat) :
    3 * 128 * 4 ≤ pooled_off ∧
    pooled_off + rows_of max_cells * 128 * 4 ≤ dead_off max_cells ∧
    dead_off max_cells + 128 * 4 ≤ total_bytes max_cells := by
  refine ⟨align16_bytes_covers _, ?_, ?_⟩
  · unfold dead_off; have := align16_bytes_covers (rows_of max_cells * 128 * 4); omega
  · unfold total_bytes; have := align16_bytes_covers (128 * 4); omega

theorem offsets_aligned (max_cells : Nat) : pooled_off % 16 = 0 ∧ dead_off max_cells % 16 = 0 := by
  refine ⟨align16_bytes_aligned _, ?_⟩
  unfold dead_off
  have := align16_bytes_aligned (3 * 128 * 4); have := align16_bytes_aligned (rows_of max_cells * 128 * 4)
  unfold pooled_off; omega

end Baloon.Ua1c.KeyPooling

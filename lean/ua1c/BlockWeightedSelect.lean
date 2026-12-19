/-!
Unit ua1c077067b — model of the block-weighted top-k of `src/kernels/gpu/qsa_select_native.cu`
(`block_scores_kernel`, `block_topk_kernel`, `qsa_block_topk`) with `block_weight` of `qsa_cache_step.hpp`:
4 cells per completed block, the remainder for the tail block n_bid.
-/
namespace Baloon.Ua1c.WeightedBlocks

def block_weight (b n_bid n_kv : Nat) : Nat := if b < n_bid then 4 else n_kv - n_bid * 4

/-- Weight of blocks `0 .. k-1`. -/
def weight_prefix (n_bid n_kv : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => weight_prefix n_bid n_kv k + block_weight k n_bid n_kv

/-- Cell `c` of block `b`: the offset inside the block plus the block's first cell. -/
def cell_id (b c : Nat) : Nat := c + 4 * b

theorem prefix_of_full (n_bid n_kv k : Nat) (hk : k ≤ n_bid) : weight_prefix n_bid n_kv k = 4 * k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [weight_prefix, block_weight, if_pos (show k < n_bid by omega)]
    rw [ih (by omega)]; omega

theorem weights_cover_cache (n_kv : Nat) : weight_prefix (n_kv / 4) n_kv (n_kv / 4 + 1) = n_kv := by
  simp only [weight_prefix, block_weight, if_neg (Nat.lt_irrefl _)]
  rw [prefix_of_full _ _ _ (Nat.le_refl _)]; omega

theorem tail_weight_small (n_kv : Nat) : block_weight (n_kv / 4) (n_kv / 4) n_kv < 4 := by
  simp only [block_weight, if_neg (Nat.lt_irrefl _)]; omega

theorem tail_weight_zero_of_aligned (n_kv : Nat) (h : n_kv % 4 = 0) :
    block_weight (n_kv / 4) (n_kv / 4) n_kv = 0 := by
  simp only [block_weight, if_neg (Nat.lt_irrefl _)]; omega

theorem expanded_cell_lt (n_kv b c : Nat) (hb : b ≤ n_kv / 4) (hc : c < block_weight b (n_kv / 4) n_kv) :
    cell_id b c < n_kv := by
  unfold block_weight at hc; unfold cell_id; split at hc <;> omega

theorem expanded_cells_disjoint (b1 b2 c1 c2 : Nat) (hc1 : c1 < 4) (hc2 : c2 < 4) (hb : b1 ≠ b2) :
    cell_id b1 c1 ≠ cell_id b2 c2 := by
  unfold cell_id; omega

theorem identity_path_in_width (n_kv width j : Nat) (h : n_kv ≤ width) (hj : j ∈ List.range n_kv) : j < width := by
  rw [List.mem_range] at hj; omega

theorem score_slot_lt {qi nq b mb : Nat} (hq : qi < nq) (hb : b < mb) : qi * mb + b < nq * mb := by
  have h1 : qi * mb + b < (qi + 1) * mb := by rw [Nat.succ_mul]; omega
  have h2 : (qi + 1) * mb ≤ nq * mb := Nat.mul_le_mul_right mb hq
  omega

/-- SCORE_WARPS = 8 blocks per CUDA block: the score grid covers every block. -/
theorem score_grid_covers (mb : Nat) : mb ≤ (mb + 7) / 8 * 8 := by omega

end Baloon.Ua1c.WeightedBlocks

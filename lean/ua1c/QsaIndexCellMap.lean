/-!
Unit ua1c077067b — model of the cell → pooled-block map the index scorer uses: `cell_block`, `cell_in_tail`,
`has_tail`, `block_weight` (`include/baloon/qsa_cache_step.hpp`), the tail bias of `qsa_index_kernel`
(`src/ilu_qsa_step.cu`) and the per-head ReLU sum. r = 4.
-/
namespace Baloon.Ua1c.CellBlocks

def cell_block (j n_kv : Nat) : Nat := if j / 4 < n_kv / 4 then j / 4 else n_kv / 4
def cell_in_tail (j n_kv : Nat) : Prop := n_kv / 4 * 4 ≤ j
def has_tail (n_kv : Nat) : Prop := n_kv % 4 ≠ 0
def tail_biased (b n_kv : Nat) : Prop := b = n_kv / 4 ∧ has_tail n_kv

theorem cell_block_of_live (j n_kv : Nat) (h : j < n_kv) : cell_block j n_kv = j / 4 := by
  unfold cell_block; split <;> omega

theorem cell_block_le (j n_kv : Nat) : cell_block j n_kv ≤ n_kv / 4 := by
  unfold cell_block; split <;> omega

theorem cell_inside_block (j n_kv : Nat) (h : j < n_kv) :
    cell_block j n_kv * 4 ≤ j ∧ j < cell_block j n_kv * 4 + 4 := by
  rw [cell_block_of_live j n_kv h]; omega

theorem tail_iff_last_block (j n_kv : Nat) (h : j < n_kv) :
    cell_in_tail j n_kv ↔ cell_block j n_kv = n_kv / 4 := by
  rw [cell_block_of_live j n_kv h]; unfold cell_in_tail; omega

theorem aligned_cache_has_no_tail_cell (j n_kv : Nat) (ha : n_kv % 4 = 0) (h : j < n_kv) :
    ¬ cell_in_tail j n_kv := by
  unfold cell_in_tail; omega

theorem tail_cell_is_biased (j n_kv : Nat) (h : j < n_kv) (ht : cell_in_tail j n_kv) :
    tail_biased (cell_block j n_kv) n_kv := by
  refine ⟨(tail_iff_last_block j n_kv h).1 ht, ?_⟩
  unfold cell_in_tail at ht; unfold has_tail; omega

theorem capacity_covers (n_kv max_cells : Nat) (h : n_kv ≤ max_cells) : n_kv / 4 + 1 ≤ max_cells / 4 + 1 := by
  omega

def relu (x : Int) : Int := if x < 0 then 0 else x

def head_sum : List Int → Int
  | [] => 0
  | x :: xs => relu x + head_sum xs

theorem relu_nonneg (x : Int) : 0 ≤ relu x := by unfold relu; split <;> omega

theorem head_sum_nonneg (xs : List Int) : 0 ≤ head_sum xs := by
  induction xs with
  | nil => simp [head_sum]
  | cons x xs ih => simp only [head_sum]; have := relu_nonneg x; omega

end Baloon.Ua1c.CellBlocks

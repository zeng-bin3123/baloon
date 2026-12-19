/-!
Unit ua1c077067b — model of the buffer rules of `src/kernels/gpu/qsa_native.cu` (`valid`, `byte_overlap`, `elements`,
`buffers`, the `norm` wave loop), the byte-range test `overlaps` of `src/kernels/cuda/native_rope.cu`, and the
gate half of the `q_full` row from `qsa_shapes` (`src/core/layer.cpp`).
-/
namespace Baloon.Ua1c.NativeBuffers

def int_max : Nat := 2147483647

/-- `byte_overlap(a, an, b, bn)`: half-open byte ranges share a byte. -/
def byte_overlap (a an b bn : Nat) : Prop := ¬ (a + an ≤ b ∨ b + bn ≤ a)

/-- `elements(rows, cols)`: rows > 0, cols > 0, rows <= INT_MAX / cols. -/
def elements (rows cols : Nat) : Prop := 0 < rows ∧ 0 < cols ∧ rows ≤ int_max / cols

/-- `buffers(a, b, bytes)`: non-null, non-empty, and disjoint or the exact same span. -/
def buffers (a b bytes : Nat) : Prop := 0 < a ∧ 0 < b ∧ 0 < bytes ∧ (a = b ∨ ¬ byte_overlap a bytes b bytes)

/-- native_rope `overlaps`: `x <= y ? y - x < an : x - y < bn`. -/
def rope_overlaps (x an y bn : Nat) : Prop := (x ≤ y ∧ y < x + an) ∨ (y < x ∧ x < y + bn)

theorem elements_product (rows cols : Nat) (h : elements rows cols) : rows * cols ≤ int_max := by
  obtain ⟨_, hc, hr⟩ := h
  have := Nat.div_mul_le_self int_max cols
  exact Nat.le_trans (Nat.mul_le_mul_right cols hr) this

theorem elements_real : elements 24 256 := by unfold elements int_max; decide

theorem buffers_exact_alias (a bytes : Nat) (ha : 0 < a) (hb : 0 < bytes) : buffers a a bytes :=
  ⟨ha, ha, hb, Or.inl rfl⟩

theorem buffers_rejects_partial (a b bytes : Nat) (hne : a ≠ b) (ho : byte_overlap a bytes b bytes) :
    ¬ buffers a b bytes := by
  rintro ⟨_, _, _, h | h⟩
  · exact hne h
  · exact h ho

/-- The gate never reads or writes outside a span it was not given: accepted spans are equal or disjoint. -/
theorem accepted_equal_or_disjoint (a b bytes x : Nat) (h : buffers a b bytes)
    (hx : a ≤ x ∧ x < a + bytes) (hy : b ≤ x ∧ x < b + bytes) : a = b := by
  obtain ⟨_, _, _, h | h⟩ := h
  · exact h
  · exact (h (by unfold byte_overlap; omega)).elim

theorem rope_overlaps_agrees (x an y bn : Nat) (ha : 0 < an) (hb : 0 < bn) :
    rope_overlaps x an y bn ↔ byte_overlap x an y bn := by
  unfold rope_overlaps byte_overlap; omega

/-- `norm`: lane `l` of the row's wave touches columns `l, l+64, ...`; every column has exactly one (lane, step). -/
theorem norm_columns_once (c : Nat) :
    c % 64 < 64 ∧ c = c / 64 * 64 + c % 64 ∧
      ∀ l k, l < 64 → c = k * 64 + l → l = c % 64 ∧ k = c / 64 := by
  refine ⟨Nat.mod_lt _ (by decide), by omega, fun l k hl e => by omega⟩

/-- 4 rows per 256-thread block: the grid `(rows + 3) / 4` covers every row. -/
theorem norm_grid_covers (rows : Nat) : rows ≤ (rows + 3) / 4 * 4 := by omega

/-- `q_full = n_head * 2 * head_dim`; the gate half of head `h` is `h*2*hd + hd + d`, inside `q_full`. -/
theorem gate_half_in_q_full (h n_head hd d : Nat) (hh : h < n_head) (hd' : d < hd) :
    h * (2 * hd) + hd + d < n_head * (2 * hd) := by
  have e : (h + 1) * (2 * hd) = h * (2 * hd) + 2 * hd := Nat.succ_mul h (2 * hd)
  have h2 : (h + 1) * (2 * hd) ≤ n_head * (2 * hd) := Nat.mul_le_mul_right _ hh
  omega

end Baloon.Ua1c.NativeBuffers

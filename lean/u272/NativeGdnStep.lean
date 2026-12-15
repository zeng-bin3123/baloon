/-!
# MODULE: native_gdn_step
SOURCES: src/kernels/cuda/native_gdn.cu
Warp-per-(head, column) gated delta-net step for BI-V100: each warp owns four state rows
per lane in registers, reduces via xor-shuffle lanes, and the host wrapper checks every span
for alignment and disjointness before launching.
-/

namespace Ref.NativeGdnStep

/-- Side length of the GDN state matrix (rows = columns = state_size). -/
def state_size : Nat := 128

/-- The 128 columns are partitioned into 32 z-blocks of 4 columns each. -/
theorem columns_per_z : state_size / 4 = 32 := by decide

/-- Every column index < 128 is uniquely assigned to some (z, y) pair. -/
theorem column_partition (c : Nat) (hc : c < state_size) :
    ∃ z y, z < 32 ∧ y < 4 ∧ z * 4 + y = c := by
  unfold state_size at hc
  exact ⟨c / 4, c % 4, by omega, by omega, by omega⟩

/-- Column assignment is injective: distinct (z, y) pairs give distinct columns. -/
theorem column_unique (z y z' y' : Nat) (hy : y < 4) (hy' : y' < 4)
    (h : z * 4 + y = z' * 4 + y') : z = z' ∧ y = y' := by omega

/-- Every row index < 128 is uniquely assigned to some (r, l) pair. -/
theorem row_partition (i : Nat) (hi : i < state_size) :
    ∃ r l, r < 4 ∧ l < 32 ∧ r * 32 + l = i := by
  unfold state_size at hi
  exact ⟨i / 32, i % 32, by omega, by omega, by omega⟩

/-- Row assignment is injective: distinct (r, l) pairs give distinct rows. -/
theorem row_assignment_unique (r l r' l' : Nat) (hl : l < 32) (hl' : l' < 32)
    (heq : r * 32 + l = r' * 32 + l') : r = r' ∧ l = l' := by omega

/-- Thread block is 32 lanes × 4 warp-groups = 128 threads (matches __launch_bounds__(128, 2)). -/
theorem threads_per_block : 32 * 4 = 128 := by decide

/-- The query key-head index is always a valid key-head. -/
theorem qhead_valid (head h_k : Nat) (hk : 0 < h_k) : head % h_k < h_k :=
  Nat.mod_lt head hk

/-- State buffer byte size: state_size × state_size × h_v × float32. -/
theorem state_buffer_bytes (h_v : Nat) : state_size * state_size * h_v * 4 = 65536 * h_v := by
  unfold state_size; omega

/-- Output buffer byte size: state_size × h_v × float32. -/
theorem output_buffer_bytes (h_v : Nat) : state_size * h_v * 4 = 512 * h_v := by
  unfold state_size; omega

/-- Two byte spans intersect when neither ends before the other begins. -/
def interval_overlap (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Interval overlap is symmetric. -/
theorem interval_overlap_comm (a an b bn : Nat) :
    interval_overlap a an b bn ↔ interval_overlap b bn a an := by
  simp only [interval_overlap]; constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨h2, h1⟩

/-- An empty span strictly inside [b, b+bn) triggers the overlap test. -/
theorem empty_span_inside (a b bn : Nat) (h : interval_overlap a 0 b bn) : b < a ∧ a < b + bn := by
  simp only [interval_overlap] at h; omega

/-- A span whose end does not reach b is disjoint from [b, b+bn). -/
theorem prefix_disjoint (a an b bn : Nat) (h : a + an ≤ b) : ¬ interval_overlap a an b bn := by
  simp only [interval_overlap]; omega

/-- A nonempty span overlaps itself. -/
theorem self_overlap (a n : Nat) (hn : 0 < n) : interval_overlap a n a n := by
  unfold interval_overlap; omega

/-- A device-pointer range is valid: address nonzero, 4-byte aligned, range does not wrap. -/
def aligned_bounded_span (maxAddr addr bytes : Nat) : Prop :=
  addr ≠ 0 ∧ addr % 4 = 0 ∧ bytes ≤ maxAddr - addr

/-- Given addr ≤ maxAddr, a valid span ends within the address space. -/
theorem span_end_in_range (maxAddr addr bytes : Nat) (hv : aligned_bounded_span maxAddr addr bytes)
    (hm : addr ≤ maxAddr) : addr + bytes ≤ maxAddr := by
  obtain ⟨_, _, hb⟩ := hv; omega

/-- h_v value-head blocks fit in CUDA's x-dimension limit of 65535. -/
theorem hv_fits_grid (h_v : Nat) (h : h_v ≤ 65535) : h_v < 65536 :=
  Nat.lt_succ_of_le h

/-- When h_v is divisible by h_k, floor division restores h_v exactly. -/
theorem div_exact (h_v h_k : Nat) (hk : 0 < h_k) (hdvd : h_v % h_k = 0) :
    h_v / h_k * h_k = h_v :=
  Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hdvd)

end Ref.NativeGdnStep

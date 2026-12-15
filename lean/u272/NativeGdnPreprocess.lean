/-!
# MODULE: native_gdn_preprocess
SOURCES: src/kernels/cuda/native_gdn_preprocess.cu
GDN preprocessing: conv+SiLU (3-tap history slide), per-row L2/RMS norm with scale,
beta sigmoid, gate softplus, and output RMS-norm with sigmoid gating.
Kernel widths are head_width; counts must satisfy launch_count_guard.
-/

namespace Ref.NativeGdnPreprocess

/-- Channel width for all GDN preprocessing kernels. -/
def head_width : Nat := 128

/-- A count `n` is usable for a kernel launch when it lies in [1, 65535]. -/
def launch_count_guard (n : Nat) : Prop := 1 ≤ n ∧ n ≤ 65535

/-- An accepted count yields a launch grid of 1–256 blocks. -/
theorem grid_size_bounds (n : Nat) (h : launch_count_guard n) :
    1 ≤ (n + 255) / 256 ∧ (n + 255) / 256 ≤ 256 := by
  obtain ⟨hlo, hhi⟩ := h; constructor <;> omega

/-- The grid covers all n elements. -/
theorem grid_footprint (n : Nat) : n ≤ (n + 255) / 256 * 256 := by omega

/-- A 256-thread block has 8 warps of 32. -/
theorem warps_per_block : 256 / 32 = 8 := by norm_num

/-- All head_width channels fit in the 256-thread block. -/
theorem block_covers_channels : head_width ≤ 256 := by decide

/-- History index c*3+tap is one-to-one for tap < 3. -/
theorem history_index_inj (c t c' t' : Nat) (ht : t < 3) (ht' : t' < 3)
    (heq : c * 3 + t = c' * 3 + t') : c = c' ∧ t = t' := by omega

/-- Weight index c*4+tap is one-to-one for tap < 4. -/
theorem weight_index_inj (c t c' t' : Nat) (ht : t < 4) (ht' : t' < 4)
    (heq : c * 4 + t = c' * 4 + t') : c = c' ∧ t = t' := by omega

/-- Any history address c*3+tap lies within the 3·channels allocation. -/
theorem history_addr_bound (channels c t : Nat) (hc : c < channels) (ht : t < 3) :
    c * 3 + t < 3 * channels := by omega

/-- Any weight address c*4+tap lies within the 4·channels allocation. -/
theorem weight_addr_bound (channels c t : Nat) (hc : c < channels) (ht : t < 4) :
    c * 4 + t < 4 * channels := by omega

/-- After processing input x the history ring shifts: tap 0 drops, x appends at tap 2. -/
def history_slide (h1 h2 x : Int) : Int × Int × Int := (h1, h2, x)

/-- The slide moves old tap 1 → tap 0, tap 2 → tap 1, and places x at tap 2. -/
theorem history_slide_result (h0 h1 h2 x : Int) : history_slide h1 h2 x = (h1, h2, x) := rfl

/-- Four-tap convolution output: sum of tap-weight products. -/
def tap_conv (v0 v1 v2 v3 w0 w1 w2 w3 : Int) : Int :=
  v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3

/-- The source appends a literal 0.0f bias; adding zero is a no-op. -/
theorem zero_bias_noop (s : Int) : s + 0 = s := by omega

/-- The large-value branch of softplus is taken when v exceeds 20. -/
def softplus_pass_through (v : Int) : Bool := decide (v > 20)

/-- The pass-through branch is active exactly when v > 20. -/
theorem softplus_pass_through_iff (v : Int) : softplus_pass_through v = true ↔ v > 20 := by
  simp [softplus_pass_through]

/-- Norm output: `rows` rows of head_width floats occupy 512*rows bytes. -/
theorem norm_output_bytes (rows : Nat) : rows * head_width * 4 = 512 * rows := by
  unfold head_width; ring

/-- The gamma vector (one row of head_width floats) is 512 bytes. -/
theorem gamma_size_bytes : head_width * 4 = 512 := by decide

/-- Two device-memory spans overlap when their byte intervals intersect. -/
def spans_overlap (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Span overlap is symmetric. -/
theorem spans_overlap_comm (a an b bn : Nat) :
    spans_overlap a an b bn ↔ spans_overlap b bn a an := by
  unfold spans_overlap; constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨h2, h1⟩

/-- A span ending exactly where the next begins is disjoint from it. -/
theorem adjacent_disjoint (a an bn : Nat) : ¬ spans_overlap a an (a + an) bn := by
  unfold spans_overlap; omega

/-- Three sequentially-laid-out spans are pairwise disjoint. -/
theorem triple_sequential_disjoint (a n1 n2 n3 : Nat) :
    ¬ spans_overlap a n1 (a + n1) n2 ∧
    ¬ spans_overlap a n1 (a + n1 + n2) n3 ∧
    ¬ spans_overlap (a + n1) n2 (a + n1 + n2) n3 := by
  unfold spans_overlap; refine ⟨?_, ?_, ?_⟩ <;> omega

end Ref.NativeGdnPreprocess

/-!
# MODULE: gated_residual_read_write
SOURCES: src/kernels/cuda/gr.cu
Unfused hyper-connection read/write paths with workspace management.
-/

namespace GatedResidualRead

-- § 16-byte alignment

theorem mask15_bits : ∀ i, i < 64 → (2^64 - 16 : Nat).testBit i = decide (4 ≤ i) := by
  intro i hi; interval_cases i <;> decide

theorem and_not15 (x : Nat) (hx : x < 2^64) : x &&& (2^64 - 16) = x / 16 * 16 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  rw [show x / 16 * 16 = (x / 2^4) * 2^4 from rfl,
      ← Nat.shiftLeft_eq, ← Nat.shiftRight_eq_div_pow,
      Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h64 : i < 64
  · rw [mask15_bits i h64]; by_cases h4 : 4 ≤ i <;> simp [h4]
  · have hb : ∀ n, n < 2^64 → n.testBit i = false := fun n hn =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [hb x hx, hb (2^64 - 16) (by decide), show 4 + (i - 4) = i by omega, hb x hx]; simp

def align16 (bytes : Nat) : Nat := (bytes + 15) / 16 * 16

theorem align16_mask (sz : Nat) (h : sz + 15 < 2^64) : (sz + 15) &&& (2^64 - 16) = align16 sz := by
  exact and_not15 _ h

theorem align16_props (sz : Nat) : sz ≤ align16 sz ∧ align16 sz % 16 = 0 ∧ align16 sz < sz + 16 := by
  simp only [align16]; omega

-- § workspace layout

def wsSizes (ne hcs lr : Nat) : List Nat := [hcs * ne * 4, hcs * ne * 2, lr * 2, hcs * ne * 4, lr * 4]

def wsOffset (sizes : List Nat) (k : Nat) : Nat := ((sizes.take k).map align16).foldl (· + ·) 0

def wsBytes (sizes : List Nat) : Nat := wsOffset sizes sizes.length

theorem ws_real : (List.range 6).map (wsOffset (wsSizes 2560 4 320)) = [0, 40960, 61440, 62080, 103040, 104320] := by
  simp only [wsSizes, wsOffset, align16]; decide

theorem ws_real_disjoint : ∀ k, k < 5 →
    wsOffset (wsSizes 2560 4 320) k + (wsSizes 2560 4 320).getD k 0 ≤ wsOffset (wsSizes 2560 4 320) (k + 1) := by
  intro k hk; interval_cases k <;> decide

theorem ws_real_aligned : ∀ k, k ≤ 5 → wsOffset (wsSizes 2560 4 320) k % 16 = 0 := by
  intro k hk; interval_cases k <;> decide

theorem old_xq_too_small : (wsSizes 2560 4 320).getD 1 0 = 20480 ∧ 320 * 2 = 640 ∧ 640 < 20480 := by
  refine ⟨?_, ?_, ?_⟩ <;> decide

theorem ws_step (sz : List Nat) (k : Nat) (hk : k < sz.length) :
    wsOffset sz (k + 1) = wsOffset sz k + align16 (sz.getD k 0) := by
  simp only [wsOffset]
  rw [List.take_add_one, List.map_append, List.foldl_append]
  rw [List.getElem?_eq_getElem hk]
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]

theorem ws_disjoint (sz : List Nat) (k : Nat) (hk : k < sz.length) :
    wsOffset sz k + sz.getD k 0 ≤ wsOffset sz (k + 1) := by
  rw [ws_step sz k hk]
  have := align16_props (sz.getD k 0)
  omega

def wsOk (have_ need : Nat) : Bool :=
  decide (need ≤ have_)

theorem ws_check : wsOk 104320 104320 = true ∧ wsOk 104319 104320 = false := by
  constructor <;> rfl

-- § weight layouts

theorem down_layout (hcDim k k' i i' : Nat) (hi : i < hcDim) (hi' : i' < hcDim)
    (h : k * hcDim + i = k' * hcDim + i') : k = k' ∧ i = i' := by
  have hpos : 0 < hcDim := by omega
  have h1 : (k * hcDim + i) / hcDim = k := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (k' * hcDim + i') / hcDim = k' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hi', Nat.zero_add]
  have hk : k = k' := by rw [← h1, ← h2, h]
  exact ⟨hk, by { subst hk; omega }⟩

theorem up_layout (hcLr i i' k k' : Nat) (hk : k < hcLr) (hk' : k' < hcLr)
    (h : i * hcLr + k = i' * hcLr + k') : i = i' ∧ k = k' := by
  exact down_layout hcLr i i' k k' hk hk' h

theorem warp_coalesced (row base lane : Nat) : row + (base + (lane + 1)) = (row + (base + lane)) + 1 := by
  simp only [Nat.add_assoc]

-- § kernel work decomposition

theorem norm_cover (d : Nat) : d = d % 256 + 256 * (d / 256) ∧ d % 256 < 256 := by
  exact ⟨by omega, Nat.mod_lt _ (by omega)⟩

theorem per_thread_not_sum (n d d' : Nat) (hn : n ≤ 256) (hd : d < n) (hd' : d' < n)
    (h : d % 256 = d' % 256) : d = d' := by
  have : d < 256 := by omega
  have : d' < 256 := by omega
  rw [Nat.mod_eq_of_lt ‹d < 256›] at h; rw [Nat.mod_eq_of_lt ‹d' < 256›] at h; exact h

theorem downElem (i : Nat) : i = 32 * ((i % 256) / 32) + (i % 32) + 256 * (i / 256) ∧
    (i % 256) / 32 < 8 ∧ i % 32 < 32 := by
  refine ⟨?_, ?_, Nat.mod_lt _ (by omega)⟩ <;> omega

theorem down_occupancy : 320 * 8 = 2560 ∧ 2560 / 48 = 53 ∧ 320 / 48 = 6 := by
  refine ⟨?_, ?_, ?_⟩ <;> decide

theorem gateRow (hcDim i : Nat) (h : i < hcDim) : i / 8 < (hcDim + 8 - 1) / 8 ∧ i = 8 * (i / 8) + i % 8 := by
  constructor <;> omega

theorem gate_real : (10240 + 7) / 8 = 1280 ∧ 320 / 32 = 10 := by
  constructor <;> decide

theorem streamMean (n c d : Nat) (hd : d < n) : (c * n + d) % n = d ∧ (c * n + d) / n = c := by
  refine ⟨?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd, Nat.zero_add]

theorem injectLane (hc tid : Nat) (h : tid < 32 * hc) : tid / 32 < hc := by
  exact Nat.div_lt_of_lt_mul (by linarith)

def grWrite (R bo : Nat → Int) (wt : Nat → Int) (n i : Nat) : Int := R i + bo (i % n) * wt (i / n)

theorem write_same_output (R bo w : Nat → Int) (n c c' d : Nat) (hd : d < n) :
    grWrite R bo w n (c * n + d) - R (c * n + d) = bo d * w c ∧
    grWrite R bo w n (c' * n + d) - R (c' * n + d) = bo d * w c' := by
  simp only [grWrite]
  obtain ⟨h1, h2⟩ := streamMean n c d hd
  obtain ⟨h3, h4⟩ := streamMean n c' d hd
  rw [h1, h2, h3, h4]; constructor <;> omega

theorem write_uniform (R bo : Nat → Int) (k : Int) (n i : Nat) :
    grWrite R bo (fun _ => k) n i = R i + bo (i % n) * k := by rfl

theorem write_weight_threads : (List.range 256).filter (· < 4) = List.range 4 := by { decide }

theorem write_cover (i blocks : Nat) (_hb : 0 < blocks) :
    i = i % (blocks * 256) + (blocks * 256) * (i / (blocks * 256)) := by
  have := Nat.mod_add_div i (blocks * 256)
  omega

theorem native_even : 10240 % 2 = 0 ∧ 320 % 2 = 0 := by
  constructor <;> decide

theorem launch_real : 10240 / 2560 = 4 ∧ 10240 / 32 = 320 ∧ (10240 + 7) / 8 = 1280 ∧ (2560 + 255) / 256 = 10 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> decide

end GatedResidualRead

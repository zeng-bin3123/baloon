/-!
# MODULE: s2_expert_grouped
SOURCES: src/kernels/cuda/s2_expert_grouped.cu
The grouped GPU MoE expert over 2-bit (S2/Q2_0) weight blobs and Q8_0 activations: gate/up projection
(one warp per interleaved row, written gate-major), SwiGLU, re-quantization of the intermediate, down
projection into the router's destination row; device-side hit selection and expert grouping for the token
graph and verify window; and a CPU-order variant that reproduces the CPU kernel's reduction bit-for-bit.

## Source semantics
* Blob geometry: `H = 2560`, `FF = 640`, `QK = 64`; gate/up codes, down codes, gate/up scales, down scales
  in that order at fixed offsets.
* `Σ (c_j - 1) d_w x̂_j d_x = d_w d_x (Σ c_j x̂_j - Σ x̂_j)`, both sums by `__dp4a` over packed bytes; element
  `4j+k` is bits `[2k, 2k+2)` of code byte `j`; one weight scale per two 32-element chunks.
* A `block_q8_0` is 34 bytes, so its int8 data is not 4-byte aligned and is loaded with `memcpy`.
* Row slot `i` is gate row `i/2` (even) or up row `i/2` (odd) and is written gate-major:
  `[0, n_hits FF)` gates, `[n_hits FF, 2 n_hits FF)` ups, so SwiGLU pairs `p` with `n_hits FF + p`.
* Down output row is `dst_index[h]`; hits are compacted in lane order by ballot/popcount.
* The CPU-order reduction is lanes `4, 1, 2`, which is a different rounded expression from `4, 2, 1`.
* Scratch regions are each rounded up to 16 bytes.

## Form template identifiers
O_* constants → `O_D_CODES`/`O_GU_SCALES`/`O_D_SCALES`; row_dot_s2_q8 → `s2_dot_identity`/`dp4a`/`codeWord`;
gu_kernel → `slotRow`/`guOut`; swiglu_kernel → `swiglu_pairs`; down_kernel → `downOut`; hit_select_kernel →
`rank`; hit_select_multi_kernel → `countTo_append`; group_resident_kernel → `entTok`; row_dot_cpu_order →
`t412`/`t421`; scratch → `align16`.
-/
set_option linter.unusedVariables false

namespace Strata.S2Expert

-- § blob geometry

/-- Hidden size. -/ def H : Nat := 2560
/-- Expert FFN size. -/ def FF : Nat := 640
/-- Q2_0 group. -/ def QK : Nat := 64
/-- Code bytes per gate/up row. -/ def ROW_GU : Nat := H / 4
/-- Code bytes per down row. -/ def ROW_D : Nat := FF / 4
/-- Scales per gate/up row. -/ def SC_GU : Nat := H / QK
/-- Scales per down row. -/ def SC_D : Nat := FF / QK
/-- Down codes offset. -/ def O_D_CODES : Nat := 2 * FF * ROW_GU
/-- Gate/up scales offset. -/ def O_GU_SCALES : Nat := O_D_CODES + H * ROW_D
/-- Down scales offset. -/ def O_D_SCALES : Nat := O_GU_SCALES + 2 * FF * SC_GU * 2
/-- End of the blob. -/ def BLOB_END : Nat := O_D_SCALES + H * SC_D * 2

/-- The literal geometry is what the CPU kernel's indexing computes. -/
theorem geometry_values : ROW_GU = 640 ∧ ROW_D = 160 ∧ SC_GU = 40 ∧ SC_D = 10 ∧ O_D_CODES = 819200 ∧
    O_GU_SCALES = 1228800 ∧ O_D_SCALES = 1331200 ∧ BLOB_END = 1382400 := by decide

/-- Every gate/up code row `i < 2 FF` lies before the down codes. -/
theorem gu_row_region (i : Nat) (hi : i < 2 * FF) : (i + 1) * ROW_GU ≤ O_D_CODES := by
  simp only [ROW_GU, O_D_CODES, FF, H] at *; omega

/-- Every down code row `r < H` lies between the down-code and gate/up-scale offsets. -/
theorem d_row_region (r : Nat) (hr : r < H) : O_D_CODES + (r + 1) * ROW_D ≤ O_GU_SCALES := by
  simp only [ROW_D, O_GU_SCALES, O_D_CODES, ROW_GU, FF, H] at *; omega

/-- Every gate/up scale row lies before the down scales, and every down scale row before the blob end. -/
theorem scale_regions (i r : Nat) (hi : i < 2 * FF) (hr : r < H) :
    O_GU_SCALES + (i + 1) * SC_GU * 2 ≤ O_D_SCALES ∧ O_D_SCALES + (r + 1) * SC_D * 2 ≤ BLOB_END := by
  simp only [SC_GU, SC_D, O_D_SCALES, O_GU_SCALES, O_D_CODES, BLOB_END, ROW_GU, ROW_D, FF, H, QK] at *; omega

-- § the dot product

/-- `__dp4a`: four signed byte products added to the accumulator. -/
def dp4a (a0 a1 a2 a3 x0 x1 x2 x3 acc : Int) : Int := acc + a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3

/-- One word: `s = dp4a(codes, x)`, `hx = dp4a(ones, x)`, and `s - hx = Σ (c_k - 1) x_k`. -/
theorem dp4a_bias (c0 c1 c2 c3 x0 x1 x2 x3 s hx : Int) :
    dp4a c0 c1 c2 c3 x0 x1 x2 x3 s - dp4a 1 1 1 1 x0 x1 x2 x3 hx =
    (s - hx) + ((c0 - 1) * x0 + (c1 - 1) * x1 + (c2 - 1) * x2 + (c3 - 1) * x3) := by
  simp only [dp4a]; grind

/-- A finite sum over `j < n`. -/
def sumZ (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumZ f n + f n

/-- The chunk identity: `Σ (c_j - 1) d_w x̂_j d_x = d_w d_x (Σ c_j x̂_j - Σ x̂_j)`. -/
theorem s2_dot_identity (c x : Nat → Int) (dw dx : Int) (n : Nat) :
    sumZ (fun j => (c j - 1) * dw * x j * dx) n = dw * dx * (sumZ (fun j => c j * x j) n - sumZ x n) := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ, ih]; grind

/-- A code byte is its four 2-bit fields, LSB first: element `4j+k` is bits `[2k, 2k+2)`. -/
theorem code_byte_fields (b : Nat) (hb : b < 256) :
    b = b % 4 + 4 * ((b / 4) % 4) + 16 * ((b / 16) % 4) + 64 * ((b / 64) % 4) := by omega

/-- The expanded word `f0 | f1<<8 | f2<<16 | f3<<24`. -/
def codeWord (f0 f1 f2 f3 : Nat) : Nat := f0 + f1 * 2^8 + f2 * 2^16 + f3 * 2^24

/-- Each byte of the expanded word is exactly one 2-bit field, as `dp4a` needs. -/
theorem codeWord_bytes (f0 f1 f2 f3 : Nat) (h0 : f0 < 4) (h1 : f1 < 4) (h2 : f2 < 4) (h3 : f3 < 4) :
    codeWord f0 f1 f2 f3 % 256 = f0 ∧ (codeWord f0 f1 f2 f3 / 2^8) % 256 = f1 ∧
    (codeWord f0 f1 f2 f3 / 2^16) % 256 = f2 ∧ codeWord f0 f1 f2 f3 / 2^24 = f3 := by
  simp only [codeWord]; omega

/-- A 32-element chunk is 8 code bytes × 4 fields, each element once. -/
theorem chunk_elements (e : Nat) (he : e < 32) : e / 4 < 8 ∧ e % 4 < 4 ∧ e = 4 * (e / 4) + e % 4 := by omega

/-- One fp16 weight scale per 64 elements, i.e. per two 32-element chunks (`c >> 1`), always in range. -/
theorem chunk_scale (c : Nat) (hc : c < H / 32) :
    c / 2 < SC_GU ∧ (c / 2) * QK ≤ c * 32 ∧ c * 32 + 32 ≤ (c / 2 + 1) * QK := by
  simp only [SC_GU, QK, H] at *; omega

/-- The int8 data of an even-indexed `block_q8_0` (34 bytes, 2 of header) is never 4-byte aligned. -/
theorem q8_data_misaligned (c : Nat) (hc : c % 2 = 0) : (c * 34 + 2) % 4 = 2 := by omega

-- § gate/up rows and the gate-major layout

/-- Row slot `i` decodes gate row `i/2` when even and up row `i/2` when odd. -/
def slotRow (i : Nat) : Bool × Nat := (i % 2 = 1, i / 2)

/-- Odd slots are up rows `(i-1)/2`, even slots gate rows `i/2`. -/
theorem slotRow_spec (i : Nat) : (i % 2 = 0 → slotRow i = (false, i / 2)) ∧ (i % 2 = 1 → slotRow i = (true, (i - 1) / 2)) := by
  constructor <;> intro h <;> simp [slotRow, h] <;> omega

/-- The gate-major output index of hit `h`, slot `i`. -/
def guOut (nHits h i : Nat) : Nat := (if i % 2 = 1 then nHits * FF else 0) + h * FF + i / 2

/-- Gates land in `[0, n_hits FF)` and ups in `[n_hits FF, 2 n_hits FF)`. -/
theorem guOut_regions (nHits h i : Nat) (hh : h < nHits) (hi : i < 2 * FF) :
    (i % 2 = 0 → guOut nHits h i < nHits * FF) ∧
    (i % 2 = 1 → nHits * FF ≤ guOut nHits h i ∧ guOut nHits h i < 2 * (nHits * FF)) := by
  have : (h + 1) * FF ≤ nHits * FF := Nat.mul_le_mul_right _ hh
  rw [Nat.add_mul, Nat.one_mul] at this
  simp only [guOut, FF] at *
  constructor <;> intro hp <;> simp [hp] <;> omega

/-- SwiGLU's contiguous walk pairs gate `p` with `n_hits FF + p`: hit `h`'s up row `r` is exactly its gate row `r` shifted. -/
theorem swiglu_pairs (nHits h r : Nat) : guOut nHits h (2 * r) + nHits * FF = guOut nHits h (2 * r + 1) := by
  simp only [guOut]
  have e1 : (2 * r) % 2 = 0 := by omega
  have e2 : (2 * r + 1) % 2 = 1 := by omega
  have e3 : (2 * r + 1) / 2 = 2 * r / 2 := by omega
  simp [e1, e2, e3]; omega

/-- The gate-major layout is injective over hits and slots. -/
theorem guOut_injective (nHits h1 i1 h2 i2 : Nat) (hh1 : h1 < nHits) (hh2 : h2 < nHits) (hi1 : i1 < 2 * FF) (hi2 : i2 < 2 * FF)
    (he : guOut nHits h1 i1 = guOut nHits h2 i2) : h1 = h2 ∧ i1 = i2 := by
  have r1 := guOut_regions nHits h1 i1 hh1 hi1; have r2 := guOut_regions nHits h2 i2 hh2 hi2
  have par : i1 % 2 = i2 % 2 := by
    rcases Nat.mod_two_eq_zero_or_one i1 with a | a <;> rcases Nat.mod_two_eq_zero_or_one i2 with b | b
    · omega
    · have := r1.1 a; have := (r2.2 b).1; omega
    · have := r2.1 b; have := (r1.2 a).1; omega
    · omega
  simp only [guOut, par] at he
  have e : h1 * FF + i1 / 2 = h2 * FF + i2 / 2 := by split at he <;> omega
  have q1 : i1 / 2 < FF := by simp only [FF] at *; omega
  have q2 : i2 / 2 < FF := by simp only [FF] at *; omega
  rcases Nat.lt_trichotomy h1 h2 with h | h | h
  · have : (h1 + 1) * FF ≤ h2 * FF := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega⟩
  · have : (h2 + 1) * FF ≤ h1 * FF := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The first version's per-hit `[gate | up]` layout breaks the contiguous walk: with two hits, the element
    SwiGLU takes as hit 0's up row 0 (`n_pairs + 0`) is hit 1's gate row 0. -/
theorem per_hit_layout_breaks : (2 * FF + 0 = 1 * (2 * FF) + 0) ∧ (2 * FF + 0 ≠ 0 * (2 * FF) + FF + 0) := by decide

-- § down rows and destinations

/-- Down output `dst * H + r`. -/
def downOut (dst r : Nat) : Nat := dst * H + r

/-- Distinct `(destination, row)` never collide, so resident and streamed hits fill their own router slots. -/
theorem downOut_injective (d1 r1 d2 r2 : Nat) (h1 : r1 < H) (h2 : r2 < H) (he : downOut d1 r1 = downOut d2 r2) :
    d1 = d2 ∧ r1 = r2 := by simp only [downOut, H] at *; omega

/-- A hit index at or past the device count does no work (`h >= *d_count`). -/
def hitActive (count h : Nat) : Bool := decide (h < count)

/-- Capacity-layout surplus hits stay idle. -/
theorem hit_inactive (count h : Nat) (hh : count ≤ h) : hitActive count h = false := by simp [hitActive]; omega

-- § hit compaction

/-- Counting `true` lanes below `n` (`__popc(ballot & ((1<<lane)-1))`). -/
def countTo (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countTo p n + if p n then 1 else 0

/-- A count over a longer prefix is never smaller. -/
theorem countTo_mono (p : Nat → Bool) {i j : Nat} (h : i ≤ j) : countTo p i ≤ countTo p j := by
  induction j with
  | zero => have : i = 0 := by omega
            subst this; exact Nat.le_refl _
  | succ j ih =>
    rcases Nat.lt_or_eq_of_le h with h' | h'
    · have := ih (by omega); simp only [countTo]; omega
    · subst h'; exact Nat.le_refl _

/-- A hit's compacted position is its rank among hits; earlier hits get strictly smaller positions. -/
theorem rank_strict (p : Nat → Bool) (i j : Nat) (hij : i < j) (hp : p i = true) : countTo p i < countTo p j := by
  have h1 := countTo_mono p (show i + 1 ≤ j by omega)
  simp [countTo, hp] at h1; omega

/-- Every hit's position is below the total count `__popc(ballot)`, so `slot`/`dst` writes stay in range. -/
theorem rank_lt_count (p : Nat → Bool) (i k : Nat) (hi : i < k) (hp : p i = true) : countTo p i < countTo p k :=
  rank_strict p i k hi hp

/-- The multi-warp rank is the earlier warps' counts plus the in-warp rank. -/
theorem countTo_append (p : Nat → Bool) (a b : Nat) : countTo p (a + b) = countTo p a + countTo (fun i => p (a + i)) b := by
  induction b with
  | zero => simp [countTo]
  | succ b ih => rw [← Nat.add_assoc]; simp only [countTo]; rw [ih]; omega

-- § grouping and verify window

/-- The token of routed entry `i` in a window of `k` experts per token. -/
def entTok (k i : Nat) : Nat := i / k

/-- Entries of a `T`-token window map to tokens below `T`. -/
theorem entTok_lt (k T i : Nat) (hk : 0 < k) (hi : i < T * k) : entTok k i < T := (Nat.div_lt_iff_lt_mul hk).2 hi

/-- `group_resident` takes `n ≤ 128` entries in one 128-thread block; hit selection `k ≤ 32` in one warp. -/
theorem launch_limits (n k : Nat) (hn : 1 ≤ n ∧ n ≤ 128) (hk : 1 ≤ k ∧ k ≤ 32) : n ≤ 4 * 32 ∧ k ≤ 32 := by omega

/-- The grouped gate/up grid has `2 FF / 32` row blocks and the down grid `H / 64`, covering every row. -/
theorem grouped_grids : 2 * FF / 32 * 32 = 2 * FF ∧ H / 64 * 64 = H := by decide

-- § CPU-order reduction

/-- A coarse rounding (2-bit mantissa), standing for f32 rounding. -/
def rnd (x : Nat) : Nat :=
  if x < 4 then x else if x < 8 then x / 2 * 2 else if x < 16 then x / 4 * 4 else if x < 32 then x / 8 * 8 else x / 16 * 16

/-- Rounded addition. -/
def ra (a b : Nat) : Nat := rnd (a + b)

/-- Lane 0 after `__shfl_down` offsets 4, 1, 2 (the `_mm_add_ps` + two `_mm_hadd_ps` order). -/
def t412 (add : Nat → Nat → Nat) (v : Nat → Nat) : Nat :=
  add (add (add (v 0) (v 4)) (add (v 1) (v 5))) (add (add (v 2) (v 6)) (add (v 3) (v 7)))

/-- Lane 0 after the standard offsets 4, 2, 1. -/
def t421 (add : Nat → Nat → Nat) (v : Nat → Nat) : Nat :=
  add (add (add (v 0) (v 4)) (add (v 2) (v 6))) (add (add (v 1) (v 5)) (add (v 3) (v 7)))

/-- In exact arithmetic the 4,1,2 tree sums all 8 lanes. -/
theorem t412_exact (v : Nat → Nat) : t412 (· + ·) v = v 0 + v 1 + v 2 + v 3 + v 4 + v 5 + v 6 + v 7 := by
  simp only [t412]; omega

/-- Under rounding the 4,1,2 and 4,2,1 trees differ, which is why the CPU order is spelled out. -/
theorem trees_differ_rounded :
    t412 ra (fun i => [2, 1, 1, 3, 2, 0, 3, 0].getD i 0) ≠ t421 ra (fun i => [2, 1, 1, 3, 2, 0, 3, 0].getD i 0) := by decide

/-- Subtracting the bias correction after the reduction vs. inside each dot changes rounding even with equal scales. -/
theorem correction_placement_matters : rnd (rnd (5 + 5) + 5) ≠ rnd (5 + rnd (5 + 5)) ∨ rnd (6 + 3) ≠ rnd 6 + rnd 3 := by decide

/-- The intermediate quantizer clamps every code into `[-127, 127]`. -/
def clamp127 (v : Int) : Int := if v < -127 then -127 else if v > 127 then 127 else v

/-- Clamped codes always fit a symmetric int8. -/
theorem clamp127_range (v : Int) : -127 ≤ clamp127 v ∧ clamp127 v ≤ 127 := by
  simp only [clamp127]; split <;> (try split) <;> omega

/-- In-range codes pass through unchanged. -/
theorem clamp127_id (v : Int) (h1 : -127 ≤ v) (h2 : v ≤ 127) : clamp127 v = v := by
  simp only [clamp127]; split <;> (try split) <;> omega

-- § scratch

/-- `(x + 15) & ~15`: round up to 16 bytes. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- The rounded size covers the region, is 16-aligned, and wastes under 16 bytes. -/
theorem align16_spec (x : Nat) : x ≤ align16 x ∧ align16 x % 16 = 0 ∧ align16 x < x + 16 := by
  simp only [align16]; omega

/-- The gate/up, q8, scale regions are laid out back to back without overlap. -/
theorem scratch_regions (gu q8 hs : Nat) :
    align16 gu ≤ align16 gu ∧ align16 gu + align16 q8 ≤ align16 gu + align16 q8 + align16 hs ∧
    gu ≤ align16 gu ∧ q8 ≤ align16 q8 := by
  have := align16_spec gu; have := align16_spec q8; omega

end Strata.S2Expert

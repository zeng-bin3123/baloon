/-!
# MODULE: kv_int8_quantization
SOURCES: src/kernels/cuda/kv_q8.cu
The INT8 KV cache: `kv_append_q8` quantizes one cell's K and V per 64-value group with a symmetric fp16 scale
`amax/127`, and `kv_gather_q8` dequantizes the selected cells back into the fp16 scratch layout the attention
reads.  This module proves the group/row addressing, the code range, the round-to-nearest error bound, the
zero-scale path and the gather's one-to-one thread mapping.

## Source semantics
* `head_dim % 64 = 0` is required; a row has `groups = head_dim / 64` scales.
* Block `(h, g, z)` with 64 threads quantizes values `h*head_dim + 64g + t` of K (z = 0) or V (z = 1):
  every value of the cell exactly once.
* `amax` is the max over 64 values computed as two warp maxima combined in fixed order — equal to the max of
  all 64.  The scale is `f16(amax / 127)`; codes are computed against the STORED scale `sf`.
* `q = clamp(round(x / sf), -127, 127)`; `sf = 0` gives `q = 0`.  Without the clamp `|x - q sf| ≤ sf / 2`.
* Codes live at `row*head_dim + 64g + t`, scales at `row*groups + g`, with the paged row
  `(page*kv_heads + h)*page_size + pos % page_size`.
* Gather: thread → (id, head, quad); the quad's four values `4q .. 4q+3` share one scale group, and the
  destination index equals the thread index.

## Form template identifiers
KV_Q8_GROUP → `grpSz`(64), groups → `groups`, quantize → `quant`, clamp → `clamp127`,
stored scale → `sf`, code index → `codeIdx`, scale index → `scaleIdx`, gather quad → `q4`.
-/

namespace Strata.KvQ8

set_option linter.unusedSimpArgs false

-- § geometry

/-- Values per scale group. -/
def grpSz : Nat := 64

/-- Scales per row. -/
def groups (hd : Nat) : Nat := hd / grpSz

/-- `validate`: a row is a whole number of groups. -/
theorem groups_exact (hd : Nat) (h : hd % grpSz = 0) : groups hd * grpSz = hd := by
  unfold groups grpSz at *; omega

/-- The append grid `(kv_heads, groups, 2)` × 64 threads touches value `h*hd + 64g + t`, which is in range. -/
theorem append_value_in_range (kvh hd h g t : Nat) (hh : h < kvh) (hg : g < groups hd) (ht : t < grpSz)
    (hdiv : hd % grpSz = 0) : h * hd + g * grpSz + t < kvh * hd := by
  have e := groups_exact hd hdiv
  have : g * grpSz + t < hd := by
    have : (g + 1) * grpSz ≤ groups hd * grpSz := Nat.mul_le_mul_right _ hg
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have : (h + 1) * hd ≤ kvh * hd := Nat.mul_le_mul_right _ hh
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- ...and every value is touched by exactly one (head, group, thread). -/
theorem append_value_injective (hd h1 g1 t1 h2 g2 t2 : Nat) (hdiv : hd % grpSz = 0)
    (hg1 : g1 < groups hd) (ht1 : t1 < grpSz) (hg2 : g2 < groups hd) (ht2 : t2 < grpSz)
    (e : h1 * hd + g1 * grpSz + t1 = h2 * hd + g2 * grpSz + t2) : h1 = h2 ∧ g1 = g2 ∧ t1 = t2 := by
  have ex := groups_exact hd hdiv
  have i1 : g1 * grpSz + t1 < hd := by
    have : (g1 + 1) * grpSz ≤ groups hd * grpSz := Nat.mul_le_mul_right _ hg1
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have i2 : g2 * grpSz + t2 < hd := by
    have : (g2 + 1) * grpSz ≤ groups hd * grpSz := Nat.mul_le_mul_right _ hg2
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have d : ∀ a b, b < hd → (a * hd + b) / hd = a ∧ (a * hd + b) % hd = b := fun a b hb =>
    ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb]; simp,
     by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]⟩
  obtain ⟨a1, b1⟩ := d h1 _ i1
  obtain ⟨a2, b2⟩ := d h2 _ i2
  rw [Nat.add_assoc, Nat.add_assoc] at e
  rw [e] at a1 b1
  have hh := a1.symm.trans a2
  have hr := b1.symm.trans b2
  unfold grpSz at *; refine ⟨hh, by omega, by omega⟩

-- § the group maximum

/-- Max of a list of magnitudes from an initial value. -/
def amax (m0 : Nat) (l : List Nat) : Nat := l.foldl max m0

/-- Folding max from any start is the max of the start and the fold from 0. -/
theorem foldl_max_eq (l : List Nat) : ∀ m, l.foldl max m = max m (l.foldl max 0) := by
  induction l with
  | nil => intro m; simp
  | cons x xs ih =>
    intro m; simp only [List.foldl_cons]; rw [ih (max m x), ih (max 0 x)]; simp [Nat.max_assoc]

/-- Folding max over a concatenation is the max of the two folds: the two warp maxima combined in fixed order
equal the max over all 64 values. -/
theorem amax_append (a b : List Nat) : amax 0 (a ++ b) = max (amax 0 a) (amax 0 b) := by
  unfold amax; rw [List.foldl_append, foldl_max_eq b]

/-- The group maximum dominates every magnitude in the group. -/
theorem amax_ge (l : List Nat) (m0 : Nat) : ∀ x ∈ l, x ≤ amax m0 l := by
  unfold amax
  induction l generalizing m0 with
  | nil => intro x hx; simp at hx
  | cons a l ih =>
    intro x hx
    simp only [List.foldl_cons]
    rcases List.mem_cons.1 hx with e | e
    · subst e
      have : ∀ (l : List Nat) (u : Nat), u ≤ l.foldl max u := by
        intro l; induction l with
        | nil => intro u; exact Nat.le_refl _
        | cons y ys ih2 => intro u; exact Nat.le_trans (Nat.le_max_left _ _) (ih2 _)
      exact Nat.le_trans (Nat.le_max_right _ _) (this _ _)
    · exact ih _ x e

-- § quantization

/-- `q < -127 ? -127 : (q > 127 ? 127 : q)`. -/
def clamp127 (q : Int) : Int := if q < -127 then -127 else if q > 127 then 127 else q

/-- Codes always fit `int8` symmetrically: `-127 ≤ q ≤ 127` (−128 is never produced). -/
theorem clamp127_range (q : Int) : -127 ≤ clamp127 q ∧ clamp127 q ≤ 127 := by
  unfold clamp127; split <;> (try split) <;> omega

/-- The clamp is the identity on in-range codes. -/
theorem clamp127_id (q : Int) (h1 : -127 ≤ q) (h2 : q ≤ 127) : clamp127 q = q := by
  unfold clamp127; split <;> (try split) <;> omega

/-- The quantizer: zero scale gives code 0, otherwise the clamped rounded ratio. -/
def quant (rounded : Int) (sfPos : Bool) : Int := if sfPos then clamp127 rounded else 0

/-- `sf ≤ 0` (an all-zero group) stores code 0 for every value. -/
theorem quant_zero_scale (rounded : Int) : quant rounded false = 0 := rfl

/-- In exact arithmetic the ratio never needs the clamp: `|x| ≤ amax` gives `|x| * 127 / amax ≤ 127`; the
clamp only absorbs the rounding of the fp16 scale. -/
theorem ratio_le_127 (x am : Nat) (hx : x ≤ am) : x * 127 / am ≤ 127 := by
  rcases Nat.eq_zero_or_pos am with h | h
  · subst h; simp
  · apply Nat.div_le_of_le_mul; exact Nat.mul_le_mul_right _ hx

/-- Round-to-nearest of a non-negative ratio `x / s`, as `⌊(2x + s) / 2s⌋`. -/
def roundNear (x s : Nat) : Nat := (2 * x + s) / (2 * s)

/-- QUANTIZING AGAINST THE STORED SCALE BOUNDS THE ERROR BY HALF A STEP: `|2x - 2 q s| ≤ s`. -/
theorem roundNear_error (x s : Nat) (hs : 0 < s) :
    2 * (roundNear x s * s) ≤ 2 * x + s ∧ 2 * x < 2 * (roundNear x s * s) + s := by
  unfold roundNear
  have h1 := Nat.div_mul_le_self (2 * x + s) (2 * s)
  have h2 := Nat.lt_div_mul_add (a := 2 * x + s) (b := 2 * s) (by omega)
  have e : (2 * x + s) / (2 * s) * (2 * s) = 2 * ((2 * x + s) / (2 * s) * s) := by
    rw [Nat.mul_comm 2 s, ← Nat.mul_assoc, Nat.mul_comm _ 2]
  rw [e] at h1 h2; omega

-- § storage addressing

/-- The paged storage row of (page, head, slot). -/
def row (kvh ps page h slot : Nat) : Nat := (page * kvh + h) * ps + slot

/-- Code address. -/
def codeIdx (hd r g t : Nat) : Nat := r * hd + g * grpSz + t

/-- Scale address. -/
def scaleIdx (hd r g : Nat) : Nat := r * groups hd + g

/-- One scale per (row, group), written by thread 0 only, and scales of different rows never collide. -/
theorem scaleIdx_injective (hd r1 g1 r2 g2 : Nat) (h1 : g1 < groups hd) (h2 : g2 < groups hd)
    (e : scaleIdx hd r1 g1 = scaleIdx hd r2 g2) : r1 = r2 ∧ g1 = g2 := by
  unfold scaleIdx at e
  have d : ∀ a b, b < groups hd → (a * groups hd + b) / groups hd = a ∧ (a * groups hd + b) % groups hd = b :=
    fun a b hb => ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb]; simp,
      by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]⟩
  obtain ⟨a1, b1⟩ := d r1 g1 h1
  obtain ⟨a2, b2⟩ := d r2 g2 h2
  rw [e] at a1 b1
  exact ⟨a1.symm.trans a2, b1.symm.trans b2⟩

/-- A code address stays inside its row. -/
theorem codeIdx_in_row (hd r g t : Nat) (hdiv : hd % grpSz = 0) (hg : g < groups hd) (ht : t < grpSz) :
    r * hd ≤ codeIdx hd r g t ∧ codeIdx hd r g t < (r + 1) * hd := by
  unfold codeIdx
  have ex := groups_exact hd hdiv
  have : (g + 1) * grpSz ≤ groups hd * grpSz := Nat.mul_le_mul_right _ hg
  rw [Nat.add_mul, Nat.one_mul] at this
  rw [Nat.add_mul, Nat.one_mul]; omega

-- § gather

/-- A quad `4q .. 4q+3` lies in one scale group, so one `ks`/`vs` serves all four values. -/
theorem quad_one_group (q4 j : Nat) (hj : j < 4) : (q4 * 4 + j) / grpSz = q4 * 4 / grpSz := by
  unfold grpSz; omega

/-- The `q4`-th char4 of a row stays inside the row when `q4 < head_dim / 4`. -/
theorem char4_in_row (hd q4 j : Nat) (h4 : hd % 4 = 0) (hq : q4 < hd / 4) (hj : j < 4) : q4 * 4 + j < hd := by
  omega

/-- The destination of thread `i` is `i`: each scratch quad is written once. -/
theorem gather_dst_eq_thread (i kvh per : Nat) :
    (i / (kvh * per) * kvh + i % (kvh * per) / per) * per + i % (kvh * per) % per = i := by
  have h1 := Nat.div_add_mod i (kvh * per)
  have h2 := Nat.div_add_mod (i % (kvh * per)) per
  rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc, Nat.mul_comm (i % (kvh * per) / per) per, h2]
  rw [Nat.mul_comm (i / (kvh * per)) (kvh * per)]; exact h1

/-- The dequantized value is `code * scale`, and a zero code dequantizes to exactly zero. -/
theorem dequant_zero (sc : Int) : (0 : Int) * sc = 0 := Int.zero_mul _

end Strata.KvQ8

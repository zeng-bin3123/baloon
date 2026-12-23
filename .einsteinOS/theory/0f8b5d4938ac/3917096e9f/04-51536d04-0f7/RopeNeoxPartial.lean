/-!
# MODULE: rope_neox_partial
SOURCES: src/kernels/cuda/rope.cu
NEOX partial rotary embedding: the first `n_rot` dims of each head row are rotated in pairs `(i, i + n_rot/2)`
by a host-built cos/sin table indexed `pos * half + i`; the remaining dims are copied.  This module proves the
pairing structure (an involution, not the adjacent pairing), the untouched tail, the position-0 identity, norm
preservation and angle composition of the pair rotation, the table layout, and the race-freedom of the
one-thread-per-row launch.

## Source semantics
* `half = n_rot / 2`; `out[i] = a cos - b sin`, `out[half+i] = a sin + b cos` with `a = x[i]`, `b = x[half+i]`.
* The pairing is NEOX `(i, i + half)`, NOT the adjacent `(2i, 2i+1)`; picking wrongly mixes the wrong dims.
* PARTIAL: dims `≥ n_rot` are copied unchanged.
* The table holds `cos/sin` at `[p * half + i]` for `p < max_pos`, `i < half`.
* At position 0 the table is `cos = 1, sin = 0`, so the rotation is the exact identity (used by the QSA spare key).
* One thread owns one whole row, so no two threads write the same element.
* `n_rot` must be even and `≤ head_dim`.

## Form template identifiers
n_rot → `nrot`, half → `half`, rope_neox_pair → `ropeOut`, partner dim → `partner`,
table offset → `tabIdx`, row base → `rowBase`, adjacent ("NORMAL") pairing → `adjPartner`.
-/

namespace Strata.Rope

set_option linter.unusedSimpArgs false

-- § validation and pairing

/-- The host check of `rope_neox_apply`. -/
def validRot (nrot hd : Nat) : Prop := nrot % 2 = 0 ∧ nrot ≤ hd

/-- A valid rotation width is twice its half. -/
theorem validRot_half (nrot hd : Nat) (h : validRot nrot hd) : 2 * (nrot / 2) = nrot := by
  unfold validRot at h; omega

/-- NEOX partner of a rotated dim. -/
def partner (half i : Nat) : Nat := if i < half then i + half else i - half

/-- The partner of a rotated dim is a rotated dim. -/
theorem partner_lt (half i : Nat) (hi : i < 2 * half) : partner half i < 2 * half := by
  unfold partner; split <;> omega

/-- Pairing is an involution: each rotated dim belongs to exactly one pair. -/
theorem partner_involutive (half i : Nat) (hi : i < 2 * half) : partner half (partner half i) = i := by
  unfold partner; split <;> split <;> omega

/-- No dim is its own partner (for `half > 0`). -/
theorem partner_ne (half i : Nat) (hi : i < 2 * half) : partner half i ≠ i := by
  unfold partner; split <;> omega

/-- The adjacent ("NORMAL") pairing. -/
def adjPartner (i : Nat) : Nat := if i % 2 = 0 then i + 1 else i - 1

/-- NEOX is not the adjacent pairing: with `n_rot = 4`, dim 0 pairs with 2, not 1. -/
theorem neox_ne_adjacent : partner 2 0 ≠ adjPartner 0 := by decide

/-- `ggml`'s NEOX layout `[ccccssss]` for `n_dims = 8`: the first four dims are the "cos" members. -/
theorem neox_layout_8 : (List.range 8).map (fun i => decide (i < 4)) = [true, true, true, true, false, false, false, false] := by
  decide

-- § the rotation

/-- The output of the row rotation at dim `i` for input `x` and per-pair `c, s`. -/
def ropeOut (half nrot : Nat) (x c s : Nat → Int) (i : Nat) : Int :=
  if i < half then x i * c i - x (half + i) * s i
  else if i < nrot then x (i - half) * s (i - half) + x i * c (i - half)
  else x i

/-- PARTIAL: dims at or past `n_rot` are copied unchanged. -/
theorem tail_untouched (half nrot : Nat) (x c s : Nat → Int) (i : Nat) (hh : half ≤ nrot) (hi : nrot ≤ i) :
    ropeOut half nrot x c s i = x i := by
  unfold ropeOut; rw [if_neg (by omega), if_neg (by omega)]

/-- At position 0 (`cos = 1, sin = 0` exactly) the rotation is the identity on every dim. -/
theorem position_zero_identity (half nrot : Nat) (x : Nat → Int) (i : Nat) :
    ropeOut half nrot x (fun _ => 1) (fun _ => 0) i = x i := by
  unfold ropeOut
  split
  · simp
  · split
    · simp
    · rfl

/-- The first member reads `a = x[i]` and `b = x[half + i]`. -/
theorem first_member (half nrot : Nat) (x c s : Nat → Int) (i : Nat) (hi : i < half) :
    ropeOut half nrot x c s i = x i * c i - x (half + i) * s i := by
  unfold ropeOut; rw [if_pos hi]

/-- The second member `half + i` uses the SAME table entry `i` as its partner. -/
theorem second_member (half nrot : Nat) (x c s : Nat → Int) (i : Nat) (hi : i < half) (hn : nrot = 2 * half) :
    ropeOut half nrot x c s (half + i) = x i * s i + x (half + i) * c i := by
  unfold ropeOut; rw [if_neg (by omega), if_pos (by omega)]
  have : half + i - half = i := by omega
  rw [this]

/-- The pair rotation preserves the pair's squared norm up to `cos² + sin²` (= 1 for a table entry). -/
theorem pair_norm (a b c s : Int) :
    (a * c - b * s) * (a * c - b * s) + (a * s + b * c) * (a * s + b * c) = (a * a + b * b) * (c * c + s * s) := by
  grind

/-- With a unit table entry the pair norm is exactly preserved. -/
theorem pair_norm_unit (a b c s : Int) (hu : c * c + s * s = 1) :
    (a * c - b * s) * (a * c - b * s) + (a * s + b * c) * (a * s + b * c) = a * a + b * b := by
  rw [pair_norm, hu, Int.mul_one]

/-- Rotations compose by angle addition: rotating by `(c1,s1)` then `(c2,s2)` is rotating by
`(c1 c2 - s1 s2, s1 c2 + c1 s2)`. -/
theorem pair_compose (a b c1 s1 c2 s2 : Int) :
    let a1 := a * c1 - b * s1
    let b1 := a * s1 + b * c1
    a1 * c2 - b1 * s2 = a * (c1 * c2 - s1 * s2) - b * (s1 * c2 + c1 * s2) ∧
    a1 * s2 + b1 * c2 = a * (s1 * c2 + c1 * s2) + b * (c1 * c2 - s1 * s2) := by
  constructor <;> grind

-- § table and rows

/-- Table offset of (position, pair). -/
def tabIdx (half p i : Nat) : Nat := p * half + i

/-- The table is a `max_pos × half` array: every lookup is in range. -/
theorem tabIdx_lt (half maxPos p i : Nat) (hp : p < maxPos) (hi : i < half) : tabIdx half p i < maxPos * half := by
  unfold tabIdx
  have : (p + 1) * half ≤ maxPos * half := Nat.mul_le_mul_right _ hp
  rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- Distinct (position, pair) entries are distinct table cells. -/
theorem tabIdx_injective (half p1 i1 p2 i2 : Nat) (h1 : i1 < half) (h2 : i2 < half)
    (e : tabIdx half p1 i1 = tabIdx half p2 i2) : p1 = p2 ∧ i1 = i2 := by
  unfold tabIdx at e
  have d : ∀ a b, b < half → (a * half + b) / half = a ∧ (a * half + b) % half = b := fun a b hb =>
    ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb]; simp,
     by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]⟩
  obtain ⟨a1, b1⟩ := d p1 i1 h1
  obtain ⟨a2, b2⟩ := d p2 i2 h2
  rw [e] at a1 b1
  exact ⟨a1.symm.trans a2, b1.symm.trans b2⟩

/-- Base of row `r`. -/
def rowBase (hd r : Nat) : Nat := r * hd

/-- ONE THREAD PER ROW: thread `r` writes only `[r*hd, r*hd + hd)`, and two rows' ranges are disjoint, so
the copy and the rotation of a row cannot race with another thread. -/
theorem rows_disjoint (hd r1 d1 r2 d2 : Nat) (h1 : d1 < hd) (h2 : d2 < hd)
    (e : rowBase hd r1 + d1 = rowBase hd r2 + d2) : r1 = r2 ∧ d1 = d2 := by
  unfold rowBase at e
  have d : ∀ a b, b < hd → (a * hd + b) / hd = a ∧ (a * hd + b) % hd = b := fun a b hb =>
    ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb]; simp,
     by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]⟩
  obtain ⟨a1, b1⟩ := d r1 d1 h1
  obtain ⟨a2, b2⟩ := d r2 d2 h2
  rw [e] at a1 b1
  exact ⟨a1.symm.trans a2, b1.symm.trans b2⟩

/-- `ceil(rows / 128)` blocks of 128 threads launch a thread for every row. -/
theorem rope_grid_cover (rows r : Nat) (hr : r < rows) : r / 128 < (rows + 127) / 128 := by omega

/-- The default model: `n_rot = 64` of `head_dim = 256` is a valid partial rotation with `half = 32`. -/
theorem model_rot_valid : validRot 64 256 ∧ 64 / 2 = 32 := ⟨⟨by decide, by decide⟩, by decide⟩

end Strata.Rope

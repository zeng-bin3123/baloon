/-!
# MODULE: neox_rope_parity
SOURCES: src/kernels/rope_parity.cpp
P2.S2's parity test for NEOX partial RoPE: the cos/sin table against the float64 reference, the rotation against
a host rotation using the same table, and the NEOX pairing asserted structurally with a basis vector.

## Source semantics
n_rot = 64 of head_dim = 256 dims rotate, theta = 1e7; the table has `max_pos × n_rot/2` cos and sin entries at
`pos·theta^(-2i/n_rot)`.  NEOX pairs dim `i` with `i + n_rot/2`: `o[i] = a·c − b·s`, `o[half+i] = a·s + b·c`;
dims ≥ n_rot pass through.  A basis vector at dim 0 moves only dims 0 and `half` (never dim 1, which the
adjacent convention would move), and only at a position where sin ≠ 0 (position 7, not 0).  The rotation
error is measured against the row's input magnitude, because `a·c − b·s` cancels.

## Form template identifiers
`build_rope_table` → rope_table_index; `rope_neox_apply` → rot_neox; adjacent convention → rot_adjacent;
`row_scale` → row_input_scale.
-/

namespace Strata.Rope

-- § Geometry

/-- Rotated dims (rope.dimension_count). -/
def N_ROT : Nat := 64
/-- Head dimension. -/
def HEAD_DIM : Nat := 256
/-- Half of the rotated span. -/
def HALF : Nat := N_ROT / 2
/-- Table positions. -/
def MAX_POS : Nat := 32
/-- Rows: 24 heads over 8 positions. -/
def ROWS : Nat := 24 * 8

/-- The geometry: half = 32, 192 rows, 2048 table entries (cos and sin). -/
theorem geometry : HALF = 32 ∧ ROWS = 192 ∧ MAX_POS * HALF * 2 = 2048 ∧ N_ROT ≤ HEAD_DIM := by decide

/-- The table entry for (position, frequency) sits at `p·half + i`, inside the table. -/
theorem table_index (p i : Nat) (hp : p < MAX_POS) (hi : i < HALF) : p * HALF + i < MAX_POS * HALF := by
  simp [MAX_POS, HALF, N_ROT] at *; omega

/-- The inverse-frequency exponent `2i/n_rot` lies in [0, 1) for every frequency index. -/
theorem freq_exponent (i : Nat) (hi : i < HALF) : 2 * i < N_ROT := by simp [HALF, N_ROT] at *; omega

/-- Row `r` uses position `r % 32`, so the 192 rows exercise every table position. -/
theorem rows_cover_positions (p : Nat) (hp : p < MAX_POS) : ∃ r, r < ROWS ∧ r % MAX_POS = p :=
  ⟨p, by simp [ROWS, MAX_POS] at *; omega, Nat.mod_eq_of_lt hp⟩

-- § The NEOX rotation

/-- `rope_neox_apply` on one row with cos/sin `c`, `s` per frequency. -/
def rotNeox (x c s : Nat → Int) (d : Nat) : Int :=
  if d < HALF then x d * c d - x (d + HALF) * s d
  else if d < N_ROT then x (d - HALF) * s (d - HALF) + x d * c (d - HALF)
  else x d

/-- The adjacent-pair convention, pairing (2i, 2i+1). -/
def rotAdj (x c s : Nat → Int) (d : Nat) : Int :=
  if d < N_ROT then
    if d % 2 = 0 then x d * c (d / 2) - x (d + 1) * s (d / 2)
    else x (d - 1) * s (d / 2) + x d * c (d / 2)
  else x d

/-- "the tail passes through": dims at or past n_rot are untouched. -/
theorem tail_passthrough (x c s : Nat → Int) (d : Nat) (h : N_ROT ≤ d) : rotNeox x c s d = x d := by
  unfold rotNeox; split <;> (try split) <;> simp_all [HALF, N_ROT] <;> omega

/-- "NEOX pairs (i, i+half)": the first half of the pair is `a·c − b·s`. -/
theorem neox_first (x c s : Nat → Int) (i : Nat) (h : i < HALF) :
    rotNeox x c s i = x i * c i - x (i + HALF) * s i := by
  simp [rotNeox, h]

/-- ...and the second half is `a·s + b·c`. -/
theorem neox_second (x c s : Nat → Int) (i : Nat) (h : i < HALF) :
    rotNeox x c s (i + HALF) = x i * s i + x (i + HALF) * c i := by
  have h1 : ¬ (i + HALF < HALF) := by omega
  have h2 : i + HALF < N_ROT := by simp [HALF, N_ROT] at *; omega
  simp [rotNeox, h1, h2]

/-- The unit basis vector at dim 0. -/
def e0 (d : Nat) : Int := if d = 0 then 1 else 0

/-- "under NEOX only dims 0 and half may change": the rotated basis vector is zero everywhere else. -/
theorem neox_basis_support (c s : Nat → Int) (d : Nat) (hd0 : d ≠ 0) (hdh : d ≠ HALF) :
    rotNeox e0 c s d = 0 := by
  unfold rotNeox e0
  split
  · have : d + HALF ≠ 0 := by simp [HALF, N_ROT]
    simp [hd0, this]
  · split
    · have : d - HALF ≠ 0 := by simp [HALF, N_ROT] at *; omega
      simp [hd0, this]
    · simp [hd0]

/-- Dim 1 does not move under NEOX ... -/
theorem neox_dim1_still (c s : Nat → Int) : rotNeox e0 c s 1 = 0 :=
  neox_basis_support c s 1 (by decide) (by decide)

/-- ...while dim `half` receives `sin`. -/
theorem neox_half_moves (c s : Nat → Int) : rotNeox e0 c s HALF = s 0 := by
  have := neox_second e0 c s 0 (by decide); simpa [e0, HALF, N_ROT] using this

/-- "adjacent would move dim 1": under the adjacent convention dim 1 receives `sin` instead. -/
theorem adjacent_dim1_moves (c s : Nat → Int) : rotAdj e0 c s 1 = s 0 := by
  simp [rotAdj, e0, N_ROT]

/-- So the two conventions are distinguishable whenever `sin ≠ 0`. -/
theorem conventions_differ (c s : Nat → Int) (h : s 0 ≠ 0) : rotNeox e0 c s 1 ≠ rotAdj e0 c s 1 := by
  rw [neox_dim1_still, adjacent_dim1_moves]; exact fun e => h e.symm

/-- "at pos 0 sin is exactly 0, so dim half legitimately does not move": with `c = 1, s = 0` the rotation is the
    identity, which is why the pairing probe uses position 7. -/
theorem pos0_identity (x : Nat → Int) (d : Nat) : rotNeox x (fun _ => 1) (fun _ => 0) d = x d := by
  unfold rotNeox; split <;> (try split) <;> simp

-- § Exactness and the error metric

/-- The rotation preserves the pair's squared norm up to the table's `c² + s²`. -/
theorem pair_norm (a b c s : Int) :
    (a * c - b * s) * (a * c - b * s) + (a * s + b * c) * (a * s + b * c) = (a * a + b * b) * (c * c + s * s) := by
  grind

/-- "every output element is a combination of two inputs with |cos|,|sin| <= 1": an output is bounded by the
    sum of its two input magnitudes, so the row's largest input is the natural error scale. -/
theorem output_bounded (a b c s : Int) (hc : c.natAbs ≤ 1) (hs : s.natAbs ≤ 1) :
    (a * c - b * s).natAbs ≤ a.natAbs + b.natAbs := by
  have h1 : (a * c).natAbs ≤ a.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hc) (by simp)
  have h2 : (b * s).natAbs ≤ b.natAbs := by rw [Int.natAbs_mul]; exact Nat.le_trans (Nat.mul_le_mul_left _ hs) (by simp)
  have := Int.natAbs_sub_le (a * c) (b * s)
  omega

/-- "A RELATIVE TOLERANCE, NOT BIT EQUALITY": a structural error (a wrong pairing) changes the basis output by
    a whole unit (`|sin|`), far above any 1e-6 rounding residual. -/
theorem pairing_error_is_order_one (c s : Nat → Int) (h : s 0 ≠ 0) :
    1 ≤ (rotNeox e0 c s HALF - rotNeox e0 c s 1).natAbs := by
  rw [neox_half_moves, neox_dim1_still]; simp; omega

end Strata.Rope

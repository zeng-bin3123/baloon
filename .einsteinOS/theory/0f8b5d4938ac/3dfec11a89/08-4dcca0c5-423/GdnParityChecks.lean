/-!
# MODULE: gdn_parity_checks
SOURCES: src/kernels/gdn_parity.cpp
Parity test of the GDN recurrence, conv, l2 norm and closing norm against `ref/gdn.py` transcriptions:
each rival reading (interleave pairing, decay after update, transposed conv weight, eps on the mean,
SiLU gate) is first shown observable, then the kernel is judged; the state is read back through the
(S, h_v, S) layout from a coordinate-labelled fill.

## Source semantics
* Reference state layout (S, S, h_v): (i, j, h) at `(i*S + j)*h_v + h`; device layout (S, h_v, S):
  `(i*h_v + h)*S + j`.
* Fill value `0.001·(i + 2j + 3h) − 1`.
* Pairing: modulo `h % h_k` vs interleave `h / (h_v/h_k)`.
* Decay-before and decay-after differ by `k ⊗ (β·v·(1 − dec))`-type terms; gate in [−6, −2] gives deep decay.
* gate = beta = 0 from a zero state is a no-op.
* Conv state: reference (dc−1, C) row-major `i*C + c`, device (C, dc−1) `c*(dc−1) + i`; weight: reference
  (dc, C) `i*C + c`, device `c*dc + i`.
* l2 trap: ‖x‖² ≈ 1152 at cols = 128 → divisor sqrt(1152) vs sqrt(9): ×11.3.
* Closing norm uses sigmoid(z), not SiLU z·sigmoid(z).
* Thresholds: traps need > 5% apart; o/state ≤ 1e-5; conv, l2, out-norm ≤ 1e-6.

## Form template identifiers
* `ref_step` → `refIdx`/`devIdx`; `modulo_heads` → `pairMod`/`pairInterleave`
* `to_dev_layout`/`to_ref_layout` → `convDev`/`convRef`; `kW` → `weightDev`
* fill → `label`
-/

namespace GdnParityChecks

-- § layouts

def refIdx (S hv i j h : Nat) : Nat := (i * S + j) * hv + h
def devIdx (S hv i j h : Nat) : Nat := (i * hv + h) * S + j

/-- Both layouts index the same S·S·h_v buffer size; for the tiny 2×2×3 case each is a permutation of
0..11, so reading through the declared layout reaches every element exactly once. -/
theorem layouts_are_permutations :
    let ref := (List.range 2).flatMap fun i => (List.range 2).flatMap fun j => (List.range 3).map fun h => refIdx 2 3 i j h
    let dev := (List.range 2).flatMap fun i => (List.range 2).flatMap fun j => (List.range 3).map fun h => devIdx 2 3 i j h
    ref.Nodup ∧ dev.Nodup ∧ ref.length = 12 ∧ dev.length = 12 ∧
    (List.range 12).all (fun x => ref.contains x && dev.contains x) = true := by decide

/-- The two layouts are genuinely different: (i, j, h) = (0, 1, 0) sits at 3 in one and 1 in the other. -/
theorem layouts_differ : refIdx 2 3 0 1 0 = 3 ∧ devIdx 2 3 0 1 0 = 1 := by decide

-- § the coordinate label

def label (i j h : Nat) : Nat := i + 2 * j + 3 * h

/-- Swapping the j and h axes changes the label whenever j ≠ h, so an (i,j,h) ↔ (i,h,j) mix-up is caught. -/
theorem label_detects_swap (i j h : Nat) (hne : j ≠ h) : label i j h ≠ label i h j := by
  unfold label; omega

/-- The label is NOT injective in general: (2, 0, 0) and (0, 1, 0) share it. A layout error that maps one
onto the other would be invisible to the value check alone; the state comparison over all elements and
the o comparison carry that case. -/
theorem label_not_injective : label 2 0 0 = label 0 1 0 := by decide

-- § head pairing

def pairMod (h hk : Nat) : Nat := h % hk
def pairInterleave (h hk hv : Nat) : Nat := h / (hv / hk)

/-- With H_k = 2, H_v = 4: modulo [0,1,0,1], interleave [0,0,1,1]. -/
theorem pairing_small : (List.range 4).map (pairMod · 2) = [0, 1, 0, 1] ∧
    (List.range 4).map (pairInterleave · 2 4) = [0, 0, 1, 1] := by decide

/-- They differ exactly at h = 1 and h = 2. -/
theorem pairing_differs_at : (List.range 4).filter (fun h => pairMod h 2 != pairInterleave h 2 4) = [1, 2] := by
  decide

/-- With the real 16 / 48 geometry the readings differ on 44 of the 48 heads. -/
theorem pairing_real_differs :
    ((List.range 48).filter (fun h => pairMod h 16 != pairInterleave h 16 48)).length = 44 := by decide

-- § decay order (one state entry, integer model)

def before (dec b v s k : Int) : Int := let s1 := s * dec; s1 + k * ((v - s1 * k) * b)
def after (dec b v s k : Int) : Int := (s + k * ((v - s * k) * b)) * dec

/-- The two readings agree at dec = 1. -/
theorem decay_same_at_one (b v s k : Int) : before 1 b v s k = after 1 b v s k := by
  simp [before, after]

/-- With a zero state the readings differ by `k·β·v·(1 − dec)`: the trap needs dec far from 1 and β far
from 0 to be visible. -/
theorem decay_gap_zero_state (dec b v k : Int) :
    before dec b v 0 k - after dec b v 0 k = k * b * v * (1 - dec) := by
  simp [before, after]; grind

/-- gate = −(2 + 4r/100) for r < 100, in hundredths: −600 < gate ≤ −200, i.e. dec ∈ (e^−6, e^−2]. -/
theorem gate_range (r : Nat) (hr : r < 100) : 200 ≤ 200 + 4 * r ∧ 200 + 4 * r < 600 := by omega

/-- beta = (r mod 100)/100 lies in [0, 0.99]. -/
theorem beta_range (r : Nat) : r % 100 ≤ 99 := by have := Nat.mod_lt r (show 0 < 100 by decide); omega

/-- gate = beta = 0 (dec = 1) from a zero state writes nothing. -/
theorem zero_noop (v k : Int) : before 1 0 v 0 k = 0 := by simp [before]

-- § conv layouts

def convRefIdx (C i c : Nat) : Nat := i * C + c
def convDevIdx (dc i c : Nat) : Nat := c * (dc - 1) + i

/-- The device-layout index decodes back to (c, i): the two `to_*_layout` maps are mutually inverse. -/
theorem conv_dev_decode (dc i c : Nat) (hi : i < dc - 1) :
    convDevIdx dc i c / (dc - 1) = c ∧ convDevIdx dc i c % (dc - 1) = i := by
  unfold convDevIdx
  have hp : 0 < dc - 1 := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hi, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]

/-- The reference index decodes the same way with C. -/
theorem conv_ref_decode (C i c : Nat) (hc : c < C) :
    convRefIdx C i c / C = i ∧ convRefIdx C i c % C = c := by
  unfold convRefIdx
  have hp : 0 < C := Nat.lt_of_le_of_lt (Nat.zero_le _) hc
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hc, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]

/-- The weight transcription `kW[c*dc + i] = kern[i*C + c]` with C = 24, dc = 4 is a bijection on 96
cells, and it is not the identity (so the transposed reading is observable). -/
theorem weight_transpose :
    let m := (List.range 24).flatMap fun c => (List.range 4).map fun i => i * 24 + c
    m.Nodup ∧ m.length = 96 ∧ m ≠ List.range 96 := by decide

/-- The labelled conv state `10(i+1) + c` with C = 24 is NOT distinct across (i, c): rows overlap because
the row stride 10 is smaller than C, so labels identify a row only within channels 0..9. -/
theorem conv_labels_collide :
    ((List.range 3).flatMap fun i => (List.range 24).map fun c => 10 * (i + 1) + c).Nodup = false := by
  decide

/-- A concrete collision: state row 0 channel 10 and row 1 channel 0 both hold 20. -/
theorem conv_label_collision : 10 * (0 + 1) + 10 = 10 * (1 + 1) + 0 := by decide

-- § norms

/-- l2 trap: at ‖x‖² = 1152 and cols = 128 the mean reading divides by sqrt(9) instead of sqrt(1152);
the squared ratio is 128, a factor ≈ 11.3 (113² ≈ 128·100). -/
theorem l2_trap : 1152 / 128 = 9 ∧ 1152 = 128 * 9 ∧ 113 * 113 ≤ 128 * 100 ∧ 128 * 100 < 114 * 114 := by
  decide

/-- 1152 is the expected ‖x‖² of 128 values of σ = 3: 128 · 9. -/
theorem l2_norm_expectation : 128 * 3 * 3 = 1152 := by decide

/-- SiLU `z·σ(z)` equals the sigmoid `σ(z)` only when z = 1 or σ(z) = 0: the gate choice is observable. -/
theorem silu_vs_sigmoid (z s : Int) (h : z * s = s) : z = 1 ∨ s = 0 := by
  by_cases hs : s = 0
  · exact Or.inr hs
  · left
    have : (z - 1) * s = 0 := by rw [Int.sub_mul, h, Int.one_mul, Int.sub_self]
    rcases Int.mul_eq_zero.mp this with h1 | h1
    · omega
    · exact absurd h1 hs

-- § thresholds

/-- A trap counts as observable at more than 5% apart; tolerances are 1e-5 for the recurrence and 1e-6
elsewhere — every tolerance is at least 5000× tighter than the trap floor (in units of 1e-7). -/
theorem thresholds : 100 * 5000 ≤ 500000 ∧ 10 * 50000 ≤ 500000 := by decide

end GdnParityChecks

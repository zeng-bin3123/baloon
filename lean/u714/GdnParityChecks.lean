/-!
# MODULE: gdn_parity_checks (unit u714da3d1c1)
SOURCES: tests/u714/u714_gpu_parity.cu (test_gdn_step, test_gdn_conv, test_gdn_norms), src/kernels/cuda/gdn.cu
A model of what the GDN half of the parity test does: the host oracle `gdn_ref` keeps the state as
`st[((i*S + j)*h_v + h)]`, the test copies it into the device order `dst[((i*h_v + h)*S + j)]` and copies the
device state back the same way; the fill `0.001·(i + 2j + 3h) − 1`; the oracle's two switches (`modulo`,
`decay_first`) that produce the rival readings; the conv transcriptions `stDev[c*H + i] = stRef[i*C + c]`,
`kW[c*dc + i] = kern[i*C + c]`; and the out-norm SiLU rival `ysilu = yr · z`.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.GdnParityChecks

/-- Shape of one test case. -/
structure Shape where
  S : Nat
  hv : Nat

/-- Where the oracle keeps (i, j, h), and where the device buffer keeps it. -/
def Shape.host (g : Shape) (i j h : Nat) : Nat := (i * g.S + j) * g.hv + h
def Shape.dev (g : Shape) (i j h : Nat) : Nat := (i * g.hv + h) * g.S + j

/-- The copy loop over (i, j, h) as the list of (device slot, host slot) pairs it performs. -/
def copyPairs (g : Shape) : List (Nat × Nat) :=
  (List.range g.S).flatMap fun i => (List.range g.S).flatMap fun j => (List.range g.hv).map fun h => (g.dev i j h, g.host i j h)

/-- For S = 2, h_v = 3 every device slot and every host slot is written exactly once (both sides permute 0..11). -/
theorem copy_is_bijection :
    ((copyPairs ⟨2, 3⟩).map Prod.fst).Nodup ∧ ((copyPairs ⟨2, 3⟩).map Prod.snd).Nodup ∧
    (copyPairs ⟨2, 3⟩).length = 12 ∧
    (List.range 12).all (fun x => ((copyPairs ⟨2, 3⟩).map Prod.fst).contains x) = true := by decide
/-- Reading the device buffer through the host order would mix cells up: (0, 1, 0) sits at 3 vs 1. -/
theorem orders_differ : (Shape.mk 2 3).host 0 1 0 = 3 ∧ (Shape.mk 2 3).dev 0 1 0 = 1 := by decide

/-- The fill, in thousandths: i + 2j + 3h − 1000. -/
def fill (i j h : Nat) : Int := ((i + 2 * j + 3 * h : Nat) : Int) - 1000
/-- An (i, j, h) ↔ (i, h, j) mix-up changes the filled value whenever j ≠ h. -/
theorem fill_sees_jh_swap (i j h : Nat) (hne : j ≠ h) : fill i j h ≠ fill i h j := by unfold fill; omega
/-- But (2, 0, 0) and (0, 1, 0) share a value: the o comparison and the full state comparison cover that case. -/
theorem fill_collision : fill 2 0 0 = fill 0 1 0 := by decide

-- § the oracle's switches

/-- `src = modulo ? h % hk : h / (hv / hk)`. -/
def srcOf (modulo : Bool) (h hk hv : Nat) : Nat := if modulo then h % hk else h / (hv / hk)
theorem heads_disagree_real : ((List.range 48).filter (fun h => srcOf true h 16 48 != srcOf false h 16 48)).length = 44 := by
  decide
theorem heads_small : (List.range 4).map (srcOf true · 2 4) = [0, 1, 0, 1] ∧ (List.range 4).map (srcOf false · 2 4) = [0, 0, 1, 1] := by
  decide

/-- One state entry through `gdn_ref` with `decay_first` on or off. -/
def entry (decayFirst : Bool) (dec b v s k : Int) : Int :=
  if decayFirst then (s * dec) + k * ((v - s * dec * k) * b) else (s + k * ((v - s * k) * b)) * dec
/-- The switch is invisible at dec = 1 … -/
theorem switch_idle (b v s k : Int) : entry true 1 b v s k = entry false 1 b v s k := by
  show s * 1 + k * ((v - s * 1 * k) * b) = (s + k * ((v - s * k) * b)) * 1
  simp only [Int.mul_one]
/-- … and from a zero state it is worth exactly k·β·v·(1 − dec). -/
theorem switch_gap (dec b v k : Int) : entry true dec b v 0 k - entry false dec b v 0 k = k * b * v * (1 - dec) := by
  simp only [entry, ite_true, Bool.false_eq_true, ite_false, Int.zero_mul, Int.zero_add, Int.sub_zero, Int.mul_sub, Int.mul_one]
  rw [Int.mul_assoc k b v, Int.mul_comm v b, Int.mul_assoc k (b * v) dec]
/-- The test's gate `-(2.f + 4.f * r / 100.f)` with r = rnd() % 100, in hundredths: deep decay, dec ∈ (e^-6, e^-2]. -/
def gateHundredths (rnd : Nat) : Int := -(200 + 4 * ((rnd % 100 : Nat) : Int))
theorem gate_in_range (rnd : Nat) : -600 < gateHundredths rnd ∧ gateHundredths rnd ≤ -200 := by
  unfold gateHundredths; have := Nat.mod_lt rnd (show 0 < 100 by decide); omega

-- § conv transcriptions

/-- `stDev[c*H + i] = stRef[i*C + c]` with H = d_conv − 1. -/
def devCell (H c i : Nat) : Nat := c * H + i
def refCell (C c i : Nat) : Nat := i * C + c
/-- Distinct (c, i) pairs land in distinct device cells (i < H), and distinct reference cells (c < C). -/
theorem devCell_inj (H c c' i i' : Nat) (hi : i < H) (hi' : i' < H) (e : devCell H c i = devCell H c' i') : c = c' ∧ i = i' := by
  unfold devCell at e
  have hH : 0 < H := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  have m : (c * H + i) % H = (c' * H + i') % H := by rw [e]
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi, Nat.add_comm _ i', Nat.add_mul_mod_self_right,
      Nat.mod_eq_of_lt hi'] at m
  subst m
  exact ⟨Nat.eq_of_mul_eq_mul_right hH (by omega), rfl⟩
theorem refCell_inj (C c c' i i' : Nat) (hc : c < C) (hc' : c' < C) (e : refCell C c i = refCell C c' i') : c = c' ∧ i = i' := by
  unfold refCell at e
  have hC : 0 < C := Nat.lt_of_le_of_lt (Nat.zero_le _) hc
  have m : (i * C + c) % C = (i' * C + c') % C := by rw [e]
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc, Nat.add_comm _ c', Nat.add_mul_mod_self_right,
      Nat.mod_eq_of_lt hc'] at m
  subst m
  exact ⟨rfl, Nat.eq_of_mul_eq_mul_right hC (by omega)⟩
/-- Reading kW with the reference index (the transposed rival) picks a different tap: c = 1, i = 0 with C = 10240,
dc = 4 reads cell 1 of the device weights, which is tap 1 of channel 0, not tap 0 of channel 1 (cell 4). -/
theorem transposed_rival : refCell 10240 1 0 = 1 ∧ devCell 4 1 0 = 4 := by decide

-- § out-norm rival

/-- `ysilu = o/rms · w · z · σ(z) = yr · z`: it equals yr only where yr = 0 or z = 1, so it is observable. -/
theorem silu_rival_visible (yr z : Int) (hy : yr ≠ 0) (hz : z ≠ 1) : yr * z ≠ yr := by
  intro e
  have : yr * (z - 1) = 0 := by rw [Int.mul_sub, e, Int.mul_one, Int.sub_self]
  rcases Int.mul_eq_zero.mp this with h | h
  · exact hy h
  · exact hz (by omega)
/-- l2 trap of the test: |x|² ≈ 1152 over 128 columns, the mean reading divides by √9 instead of √1152. -/
theorem l2_trap_ratio : 1152 / 128 = 9 ∧ 113 * 113 ≤ 128 * 100 ∧ 128 * 100 < 114 * 114 := by decide

end Baloon.U714.GdnParityChecks

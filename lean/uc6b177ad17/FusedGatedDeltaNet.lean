/-!
# MODULE: fused_gated_delta_net
SOURCES: src/kernels/cuda/fused_gdn.cu
Port: fused single-token Gated DeltaNet step (conv, ab, step_norm).
-/
set_option linter.unusedVariables false

namespace Ref.FusedGdn

def S : Nat := 64 * 2
def RG : Nat := 2 * 2
def RPG : Nat := S / RG

def rowOf : Nat → Nat → Nat := fun rg r => r + RPG * rg

theorem rowOf_cover (row : Nat) (h : row < S) : row / RPG < RG ∧ row % RPG < RPG ∧ rowOf (row / RPG) (row % RPG) = row := by
  unfold rowOf RPG RG S at *; exact ⟨by omega, by omega, by omega⟩

theorem rowOf_injective (a1 r1 a2 r2 : Nat) (h1 : r1 < RPG) (h2 : r2 < RPG) (he : rowOf a1 r1 = rowOf a2 r2) : a1 = a2 ∧ r1 = r2 := by
  unfold rowOf RPG at *; omega

def stateIdx : Nat → Nat → Nat → Nat → Nat := fun hv row head col =>
  col + (head + row * hv) * S

theorem stateIdx_bounds (hv row head col : Nat) (hr : row < S) (hh : head < hv) (hc : col < S) :
    stateIdx hv row head col < S * hv * S := by
  unfold stateIdx
  have a : head + row * hv < S * hv := by
    calc head + row * hv < hv + row * hv := by omega
      _ = (row + 1) * hv := by ring
      _ ≤ S * hv := Nat.mul_le_mul_right _ hr
  calc col + (head + row * hv) * S < 1 * S + (head + row * hv) * S := by omega
    _ = (head + row * hv + 1) * S := by ring
    _ ≤ (S * hv) * S := Nat.mul_le_mul_right _ a
    _ = S * hv * S := by ring

theorem stateIdx_injective (hv r1 h1 c1 r2 h2 c2 : Nat) (hh1 : h1 < hv) (hh2 : h2 < hv) (hc1 : c1 < S) (hc2 : c2 < S)
    (he : stateIdx hv r1 h1 c1 = stateIdx hv r2 h2 c2) : r1 = r2 ∧ h1 = h2 ∧ c1 = c2 := by
  unfold stateIdx S at he hc1 hc2
  have hc : c1 = c2 := by omega
  subst hc
  have hrh : h1 + r1 * hv = h2 + r2 * hv := by omega
  rcases Nat.lt_trichotomy r1 r2 with h | h | h
  · exfalso; have := Nat.mul_le_mul_right hv h; omega
  · exact ⟨h, by omega, rfl⟩
  · exfalso; have := Nat.mul_le_mul_right hv h; omega

def stepArgsOk : Nat → Nat → Prop := fun hk hv =>
  hk > 0 ∧ hv > 0 ∧ hk ∣ hv

theorem qk_head_exists (hk hv head : Nat) (h : stepArgsOk hk hv) : head % hk < hk := by
  exact Nat.mod_lt head h.1

theorem qk_groups_even (hk hv : Nat) (h : stepArgsOk hk hv) : hv / hk * hk = hv := by
  exact Nat.div_mul_cancel h.2.2

-- § sums over rows

def sumZ : (Nat → Int) → Nat → Int := fun f n =>
  match n with
  | 0 => 0
  | n + 1 => sumZ f n + f n

theorem sumZ_append (f : Nat → Int) (m n : Nat) : sumZ f (m + n) = sumZ f m + sumZ (fun i => f (m + i)) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih =>
    rw [show m + (n + 1) = m + n + 1 from by omega]
    unfold sumZ; rw [ih]; ring_nf; congr 1; omega

theorem row_groups_sum (f : Nat → Int) :
    sumZ f S = sumZ f RPG + sumZ (fun i => f (32 + i)) RPG + sumZ (fun i => f (64 + i)) RPG +
               sumZ (fun i => f (96 + i)) RPG := by
  have a := sumZ_append f 96 32
  have b := sumZ_append f 64 32
  have c := sumZ_append f 32 32
  show sumZ f 128 = _; omega

-- § the delta rule

def deltaRule : Int → Int → (Nat → Int) → (Nat → Int) → Nat → Int := fun g d s k r =>
  k r * d + g * s r

theorem delta_dot (g d : Int) (s k : Nat → Int) (n : Nat) :
    sumZ (fun r => deltaRule g d s k r * k r) n = g * sumZ (fun r => s r * k r) n + d * sumZ (fun r => k r * k r) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => unfold sumZ; rw [ih]; unfold deltaRule; ring

theorem delta_recovers_v (g v : Int) (s k : Nat → Int) (n : Nat) (hk : sumZ (fun r => k r * k r) n = 1) :
    sumZ (fun r => deltaRule g ((v - g * sumZ (fun r => s r * k r) n) * 1) s k r * k r) n = v := by
  rw [delta_dot, hk]; ring

theorem output_dot (g d : Int) (s k q : Nat → Int) (n : Nat) :
    sumZ (fun r => deltaRule g d s k r * q r) n = g * sumZ (fun r => s r * q r) n + d * sumZ (fun r => k r * q r) n := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => unfold sumZ; rw [ih]; unfold deltaRule; ring

theorem rms_warps (tid : Nat) (h : tid < S) : tid / 32 < 4 := by
  unfold S at h; omega

-- § the causal conv

def shift : Int × Int × Int → Int → Int × Int × Int := fun h x =>
  let (_, b, c) := h; (b, c, x)

def histAt : (Nat → Int) → Nat → Int × Int × Int := fun xs n =>
  match n with
  | 0 => (0, 0, 0)
  | n + 1 => shift (histAt xs n) (xs n)

theorem histAt_last3 (xs : Nat → Int) (n : Nat) : histAt xs (n + 3) = (xs n, xs (n + 1), xs (n + 2)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show shift (histAt xs (n + 3)) (xs (n + 3)) = _
    rw [ih]; rfl

def convOut : Int × Int × Int → Int → Int → Int → Int → Int → Int := fun h x w0 w1 w2 w3 =>
  x * w3 + h.2.2 * w2 + h.2.1 * w1 + h.1 * w0

theorem conv_causal (xs : Nat → Int) (n : Nat) (w0 w1 w2 w3 : Int) :
    convOut (histAt xs (n + 3)) (xs (n + 3)) w0 w1 w2 w3 = xs n * w0 + xs (n + 1) * w1 + xs (n + 2) * w2 + xs (n + 3) * w3 := by
  simp only [histAt_last3, convOut]; ring

def convArgsOk : Nat → Nat → Prop := fun channels qkHeads =>
  (channels % S = 0) ∧ (qkHeads ≤ channels / S)

theorem conv_channel_block (channels qkHeads c : Nat) (h : convArgsOk channels qkHeads) (hc : c < channels) :
    c / S < channels / S ∧ c = c / S * S + c % S := by
  obtain ⟨h1, _⟩ := h; unfold S at *; exact ⟨by omega, by omega⟩

theorem conv_slots_disjoint (c1 c2 i j : Nat) (hi : i < 3) (hj : j < 3) (he : 3 * c1 + i = 3 * c2 + j) : c1 = c2 ∧ i = j := by
  constructor <;> omega

-- § alpha / beta projections

def bf16Lo : Nat → Nat := fun w => (65536 * w) % 2^32

def bf16Hi : Nat → Nat := fun w => (w / 65536) * 65536

theorem bf16_unpack (lo hi : Nat) (hl : lo < 65536) (hh : hi < 65536) :
    bf16Lo (lo + 65536 * hi) = lo * 65536 ∧ bf16Hi (lo + 65536 * hi) = hi * 65536 := by
  unfold bf16Lo bf16Hi; constructor <;> omega

theorem uint4_cover (n e : Nat) (hn : n % 8 = 0) (he : e < n) : e / 8 < n / 8 ∧ e = e / 8 * 8 + e % 8 := by
  exact ⟨by omega, by omega⟩

def abRow : Nat → Nat → Bool × Nat := fun hv row =>
  if row ≥ hv then (true, row - hv) else (false, row)

theorem abRow_partition (hv row : Nat) (h : row < 2 * hv) : (abRow hv row).2 < hv := by
  unfold abRow; split <;> omega

theorem abRow_inverse (hv r : Nat) (h : r < hv) : abRow hv r = (false, r) ∧ abRow hv (hv + r) = (true, r) := by
  unfold abRow
  constructor
  · split <;> omega
  · simp

def softplusApprox : (Int → Int) → Int → Int := fun sp v =>
  if 20 < v then v else sp v

theorem softplus_linear (sp : Int → Int) (v : Int) (h : 20 < v) : softplusApprox sp v = v := by
  unfold softplusApprox; split <;> omega

end Ref.FusedGdn

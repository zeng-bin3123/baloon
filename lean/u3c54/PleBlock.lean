/-! PLE block port — gate, score, gated value, conv, history, workspace, key paths.
    Reference: include/ref/kernels/ple.hpp -/
namespace Baloon.Ple

abbrev NE := 2560
abbrev HC := 4
abbrev HCD := 10240
abbrev KN := 4
abbrev NH := 9
abbrev DL := 3

-- sign function: check zero first (theory checks positive first)
def sign (s : Int) : Int := if s = 0 then 0 else if 0 < s then 1 else -1

private theorem sign_of_neg {s : Int} (hs : s < 0) : sign s = -1 := by
  unfold sign; simp [show s ≠ 0 by omega, show ¬(0 < s) by omega]
private theorem sign_of_pos {s : Int} (hs : 0 < s) : sign s = 1 := by
  unfold sign; simp [show s ≠ 0 by omega, hs]
private theorem sign_of_zero : sign 0 = 0 := by unfold sign; simp

def gateInput (sq : Int → Int) (eps s : Int) : Int := sign s * sq (max s.natAbs eps)

theorem gate_neg_nonpos (sq : Int → Int) (eps s : Int) (hs : s < 0) (hq : 0 ≤ sq (max s.natAbs eps)) :
    gateInput sq eps s ≤ 0 := by unfold gateInput; rw [sign_of_neg hs]; omega
theorem gate_pos_nonneg (sq : Int → Int) (eps s : Int) (hs : 0 < s) (hq : 0 ≤ sq (max s.natAbs eps)) :
    0 ≤ gateInput sq eps s := by unfold gateInput; rw [sign_of_pos hs]; omega
theorem gate_at_zero (sq : Int → Int) (eps : Int) : gateInput sq eps 0 = 0 := by
  unfold gateInput; rw [sign_of_zero]; simp
theorem gate_eps_floor (sq : Int → Int) (eps s : Int) (hle : (s.natAbs : Int) ≤ eps) (hs : 0 < s) :
    gateInput sq eps s = sq eps := by
  unfold gateInput; rw [sign_of_pos hs, one_mul, show max (↑s.natAbs) eps = eps from max_eq_right hle]

-- integer sum
def isum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n+1, f => isum n f + f n

theorem isum_ext {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) : isum n f = isum n g := by
  induction n with
  | zero => rfl
  | succ k ih => unfold isum; rw [ih fun i p => h i (by omega), h k (by omega)]

-- score
def dotScore (key query : Nat → Int) (rootN : Int) (c : Nat) : Int :=
  isum NE (fun d => key (c * NE + d) * query (c * NE + d)) / rootN

theorem score_local (k q k2 q2 : Nat → Int) (r : Int) (c : Nat)
    (h : ∀ d, d < NE → k (c*NE+d) * q (c*NE+d) = k2 (c*NE+d) * q2 (c*NE+d)) :
    dotScore k q r c = dotScore k2 q2 r c := by unfold dotScore; exact congrArg (· / r) (isum_ext h)

-- gated value broadcast
def gated (val gate : Nat → Int) (c d : Nat) : Int := val d * gate c
theorem gated_same (v g : Nat → Int) (c1 c2 d : Nat) (h : g c1 = g c2) :
    gated v g c1 d = gated v g c2 d := by unfold gated; rw [h]

-- dilated causal conv
def tapRow (t k : Nat) : Nat := NH + t - (KN - 1 - k) * DL
example : tapRow 0 0 = 0 := by decide
theorem tap_last (t : Nat) : tapRow t (KN-1) = NH + t := by unfold tapRow KN DL; omega
theorem tap_space (t : Nat) : tapRow t 1 = tapRow t 0 + DL ∧ tapRow t 2 = tapRow t 1 + DL := by
  unfold tapRow KN DL NH; omega

def conv1d (kw : Nat → Nat → Int) (pad : Nat → Nat → Int) (t c : Nat) : Int :=
  isum KN fun k => kw k c * pad (tapRow t k) c

def residual (silu : Int → Int) (hid gat cv : Int) : Int := hid + gat + silu cv
example : conv1d (fun _ _ => 1) (fun _ _ => 2/2) 0 0 ≠ conv1d (fun _ _ => 1) (fun _ _ => 2) 0 0 := by decide
theorem residual_zero_conv (silu : Int → Int) (h g c : Int) (hz : silu c = 0) :
    residual silu h g c = h + g := by unfold residual; rw [hz]; ring

-- weight layouts
def ggmlW (k c : Nat) : Nat := k + KN * c
def refW (k c : Nat) : Nat := k * HCD + c
example : ggmlW 1 0 = 1 ∧ refW 1 0 = 10240 ∧ ggmlW 0 1 = 4 ∧ refW 0 1 = 1 := ⟨rfl, rfl, rfl, rfl⟩
theorem ggml_packed (k c : Nat) : ggmlW (k+1) c = ggmlW k c + 1 := by unfold ggmlW; ring

-- history layout: row fastest
def hoff (r ch : Nat) : Nat := r + NH * ch
theorem hoff_stride (r c : Nat) : hoff (r+1) c = hoff r c + 1 := by unfold hoff; ring
example : hoff 1 0 ≠ 0 + HCD * 1 := by decide

-- history advance: shift left, append new
def advance (old nrm : Nat → Int) (i : Nat) : Int :=
  let r := i % NH; let c := i / NH
  if r + 1 < NH then old (hoff (r+1) c) else nrm c

theorem advance_last (old nz : Nat → Int) (c : Nat) :
    advance old nz (hoff (NH-1) c) = nz c := by
  unfold advance
  have h1 : hoff (NH-1) c % NH = NH - 1 := by unfold hoff NH; omega
  have h2 : hoff (NH-1) c / NH = c := by unfold hoff NH; omega
  simp only [h1, h2, show ¬(NH - 1 + 1 < NH) from by unfold NH; omega, ite_false]

theorem advance_shift (old nz : Nat → Int) (r c : Nat) (hr : r+1 < NH) :
    advance old nz (hoff r c) = old (hoff (r+1) c) := by
  unfold advance
  have h1 : hoff r c % NH = r := by unfold hoff NH at *; omega
  have h2 : hoff r c / NH = c := by unfold hoff NH at *; omega
  simp only [h1, h2, hr, ite_true]

theorem advance_channel_local (o1 o2 nz : Nat → Int) (c r : Nat) (hr : r < NH)
    (h : ∀ r', r' < NH → o1 (hoff r' c) = o2 (hoff r' c)) :
    advance o1 nz (hoff r c) = advance o2 nz (hoff r c) := by
  by_cases hl : r+1 < NH
  · rw [advance_shift _ _ _ _ hl, advance_shift _ _ _ _ hl, h _ hl]
  · have heq : r = NH-1 := by omega
    rw [heq, advance_last, advance_last]

-- block is pure
def blockId (h : Nat → Int) : Nat → Int := h

-- workspace
def scratchSz (q8 bf16 : Nat) : Nat := 4 * (5*HCD + NE + HC) + q8 + bf16
example : scratchSz 0 0 = 215056 := by decide
theorem scratch_bf16 (q8 : Nat) : scratchSz q8 (2*NE) = 215056 + q8 + 5120 := by
  unfold scratchSz NE HCD HC; ring

-- output disjointness
structure Rgn where (base len : Nat)
def disj (a b : Rgn) : Prop := a.base + a.len ≤ b.base ∨ b.base + b.len ≤ a.base
instance (a b : Rgn) : Decidable (disj a b) := by unfold disj; exact instDecidableOr
def outsOk (sc : Rgn) (os : List Rgn) : Bool := os.all fun o => decide (disj o sc)
theorem outs_reject (s o : Rgn) (rest : List Rgn) (h : ¬disj o s) :
    outsOk s (o :: rest) = false := by unfold outsOk; simp [h]
theorem alias_ok (s r : Rgn) (hr : disj r s) : outsOk s [r] = true := by unfold outsOk; simp [hr]

-- flags and key path
structure PleFlags where (bf16Key : Bool := false) (postops : Bool := false)
example : ({} : PleFlags).bf16Key = false ∧ ({} : PleFlags).postops = false := ⟨rfl, rfl⟩

inductive KPath | kBf16 | kQ2 | kS2 deriving DecidableEq
def selectKey (hasBf16 hasNat : Bool) (natTy : Int) : Option KPath :=
  if hasBf16 then some .kBf16
  else if hasNat then if natTy = 42 then some .kQ2 else none
  else some .kS2

example (n : Bool) (t : Int) : selectKey true n t = some .kBf16 := rfl
example : selectKey false true 13 = none ∧ selectKey false true 42 = some .kQ2 := ⟨rfl, rfl⟩
example (t : Int) : selectKey false false t = some .kS2 := rfl
example : NE / 32 * 36 = 2880 := by decide
example : HCD * (NE / 4) = 6553600 ∧ HCD * (NE / 64) = 409600 := ⟨by decide, by decide⟩

-- norm: no (1+w) fold
def normW (xh w : Int) : Int := xh * w
theorem no_onepw (x w : Int) (hx : x ≠ 0) : normW x w ≠ x * (1 + w) := by
  unfold normW; intro h
  have h1 : x * w = x * w + x * 1 := by linarith
  have h2 : x = 0 := by linarith
  exact hx h2

end Baloon.Ple

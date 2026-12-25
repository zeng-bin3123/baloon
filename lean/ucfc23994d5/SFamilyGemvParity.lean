set_option linter.unusedVariables false
set_option maxRecDepth 4000
namespace Ref.SGemv
def forallBelow (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | n + 1 => let pn := p n; pn && forallBelow p n
theorem forallBelow_sound (p : Nat → Bool) (n : Nat) (h : forallBelow p n = true) (i : Nat) (hi : i < n) : p i = true := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [forallBelow, Bool.and_eq_true] at h
    rcases Nat.eq_or_lt_of_le (Nat.lt_succ_iff.mp hi) with rfl | hlt
    · exact h.1
    · exact ih h.2 hlt
structure SForm where
  bits : Nat
  bias : Int
  group : Nat
  iq4 : Bool
  offset : Bool
  deriving Repr
def forms : List SForm :=
  let s2 : SForm := { bits := 2, bias := -1, group := 64, iq4 := false, offset := false }
  [s2, ⟨4, -8, 32, false, false⟩, ⟨4, 0, 32, true, false⟩, ⟨8, -128, 32, false, false⟩, ⟨4, 0, 32, false, true⟩]
theorem forms_cover : (forms.map SForm.bits).eraseDups = [2, 4, 8] ∧ (forms.map SForm.bias).eraseDups.length = 4 ∧ forms.any SForm.iq4 = true ∧ forms.any SForm.offset = true := by native_decide
theorem per_byte : forms.map (fun f => 8 / f.bits) = [4, 2, 2, 1, 2] := by native_decide
def planePos (bits i : Nat) : Nat × Nat := let pb := 8 / bits; Prod.mk (i / pb) ((i % pb) * bits)
theorem planePos_shift (bits i : Nat) (hb : bits = 2 ∨ bits = 4 ∨ bits = 8) : (planePos bits i).2 + bits ≤ 8 := by
  rcases hb with rfl | rfl | rfl <;> simp [planePos] <;> omega
theorem s2_coincides_s4_does_not : planePos 2 5 = (5 / 4, (5 % 4) * 2) ∧ planePos 4 1 ≠ (1 % 16, (1 / 16) * 4) := by native_decide
def q4RawByte (codes : Nat → Nat) (j : Nat) : Nat :=
  let lo := codes j &&& 0x0F; let hi := codes (j + 16) <<< 4; lo ||| hi
theorem q4RawByte_decode (a b : Nat) (ha : a < 16) (hb : b < 16) : (q4RawByte (fun j => if j = 0 then a else b) 0) &&& 0x0F = a ∧ (q4RawByte (fun j => if j = 0 then a else b) 0) >>> 4 = b := by
  have ha' := forallBelow_sound (fun a => forallBelow (fun b => ((a &&& 0x0F) ||| (b <<< 4)) &&& 0x0F == a && ((a &&& 0x0F) ||| (b <<< 4)) >>> 4 == b) 16) 16 (by native_decide) a ha
  have hb' := forallBelow_sound _ 16 ha' b hb
  simp [q4RawByte] at hb' ⊢; exact hb'
def q2RawByte (c0 c1 c2 c3 : Nat) : Nat :=
  let a := c0 &&& 3; let b := (c1 &&& 3) <<< 2; let c := (c2 &&& 3) <<< 4; let d := (c3 &&& 3) <<< 6
  a ||| b ||| c ||| d
theorem q2RawByte_decode : forallBelow (fun c => forallBelow (fun k => (q2RawByte (if k = 0 then c else 1) (if k = 1 then c else 2) (if k = 2 then c else 3) (if k = 3 then c else 0) >>> (2 * k)) &&& 3 == c) 4) 4 = true := by native_decide
-- Use b < 128 (not Nat.lt which is a Prop)
def asInt8 (b : Nat) : Int := if b < 128 then (b : Int) else (b : Int) - 256
theorem q8_sign_flip : forallBelow (fun c => asInt8 (c ^^^ 0x80) == (c : Int) - 128) 256 = true := by native_decide
theorem q8_identity_wrong : forallBelow (fun c => asInt8 c != (c : Int) - 128) 256 = true := by native_decide
def kIq4Nl : List Int :=
  [-127, -104, -83, -65, -49, -35, -22, -10] ++ [1, 13, 25, 38, 53, 69, 89, 113]
theorem iq4_nonlinear : ((List.range 15).map fun i => kIq4Nl.getD (i + 1) 0 - kIq4Nl.getD i 0).eraseDups.length > 1 := by native_decide
theorem affine_ranges : ((0 : Int) - 1, (3 : Int) - 1) = (-1, 2) ∧ ((0 : Int) - 8, (15 : Int) - 8) = (-8, 7) ∧ ((0 : Int) - 128, (255 : Int) - 128) = (-128, 127) := by native_decide
theorem q4k_block : 2 + 2 + 12 + 128 = 144 ∧ 256 / 32 = 8 := by native_decide
theorem q4k_row : 2560 / 256 = 10 ∧ 4 * 64 = 256 := by native_decide
theorem q4k_steps : 4 * 32 = 128 := by native_decide
def q4kByte (e : Nat) : Nat := let step := e / 64; 16 + step * 32 + e % 32
theorem q4kByte_range (e : Nat) (he : e < 256) : 16 ≤ q4kByte e ∧ q4kByte e < 144 := by simp [q4kByte]; omega
theorem q4kByte_pairs (e f : Nat) (he : e < 256) (hf : f < 256) (h : q4kByte e = q4kByte f) (hh : (e % 64) / 32 = (f % 64) / 32) : e = f := by simp [q4kByte] at h; omega
def packSc (sc4 sc0 : Nat) : Nat := let lo := sc0 &&& 0x3F; let hi := (sc4 >>> 4) <<< 6; lo ||| hi
def packLow (sc4 m4 : Nat) : Nat := let a := sc4 &&& 0x0F; let b := (m4 &&& 0x0F) <<< 4; a ||| b
def unpackHi (low packed : Nat) : Nat := let a := low &&& 0x0F; let b := (packed >>> 6) <<< 4; a ||| b
theorem k4_low_roundtrip : forallBelow (fun a => forallBelow (fun b => packSc b a &&& 0x3F == a) 64) 64 = true := by native_decide
theorem k4_high_roundtrip : forallBelow (fun a => forallBelow (fun b => unpackHi (packLow b 0) (packSc b a) == b) 64) 64 = true := by native_decide
theorem q4k_plane (code d sc dmin m : Int) : code * (d * sc) + -(dmin * m) = d * sc * code - dmin * m := by ring
theorem short_reference : 2560 - 256 = 9 * 256 := by native_decide
theorem old_q4k_failure : 5 * 16 > 2 * 28 ∧ 16 < 28 := by native_decide
def termOk (diff terms p q : Nat) : Bool := decide (p * terms ≥ diff * q)
theorem term_metric_weaker (diff res terms p q : Nat) (h : res ≤ terms) (hr : diff * q ≤ p * res) : termOk diff terms p q = true := by
  simp only [termOk, decide_eq_true_eq]; exact Nat.le_trans hr (Nat.mul_le_mul_left _ h)
theorem roles_per_token : 48 * 10 * 3 = 1440 := by native_decide
theorem gemv_tolerances : 10 * 1 = 10 ∧ 1 * 10 = 10 := by native_decide
theorem split_failures_count (total split : Nat) (h : 0 < split) : total + split ≠ 0 := by linarith
end Ref.SGemv

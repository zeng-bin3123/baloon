set_option linter.unusedVariables false
namespace Ref.S2Gemv
def QK : Nat := 64
def RAW_BYTES : Nat := 18
theorem raw_bytes : RAW_BYTES = 18 := rfl
def code (qs : Nat → Nat) (i : Nat) : Nat :=
  let shift := (i % 4) * 2; (qs (i / 4) >>> shift) &&& 3
theorem code_range (qs : Nat → Nat) (i : Nat) : code qs i < 4 := Nat.lt_of_le_of_lt (Nat.and_le_right ..) (by omega)
def mult (c : Nat) : Int := Int.ofNat c - 1
theorem mult_values : (List.range 4).map mult = [-1, 0, 1, 2] := by native_decide
theorem block_bytes (i : Nat) (h : i < QK) : i / 4 < 16 := by simp only [QK] at h; omega
-- Remove omega: simp [List.range_succ] alone closes the goal
theorem quad_offsets (b : Nat) : (List.range 4).map (fun j => ((4 * b + j) % 4) * 2) = [0, 2, 4, 6] := by
  simp [List.range_succ, Nat.add_mul_mod_self_left]
-- Use b + o * nb (commuted) for blockIndex
def blockIndex (nb o b : Nat) : Nat := b + o * nb
-- Use mod-based proof for blockIndex_injective
theorem blockIndex_injective (nb o b o' b' : Nat) (hb : b < nb) (hb' : b' < nb) (h : blockIndex nb o b = blockIndex nb o' b') : o = o' ∧ b = b' := by
  simp only [blockIndex] at h
  have hnb : 0 < nb := by omega
  have hb_eq : b = b' := by
    have h1 : (b + o * nb) % nb = b := by
      conv_lhs => rw [show b + o * nb = b + nb * o from by ring]
      rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt hb
    have h2 : (b' + o' * nb) % nb = b' := by
      conv_lhs => rw [show b' + o' * nb = b' + nb * o' from by ring]
      rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt hb'
    have heq : (b + o * nb) % nb = (b' + o' * nb) % nb := by rw [h]
    rw [h1, h2] at heq; exact heq
  subst hb_eq
  exact ⟨Nat.eq_of_mul_eq_mul_right hnb (by omega), rfl⟩
theorem real_shapes : 2560 % QK = 0 ∧ 2560 / QK = 40 := by native_decide
def scaleBytes (d : Nat) : Nat × Nat := Prod.mk (d &&& 0xFF) (d >>> 8)
theorem scaleBytes_roundtrip (d : Nat) (_h : d < 65536) : (scaleBytes d).1 + (scaleBytes d).2 * 256 = d := by
  simp only [scaleBytes, Nat.and_two_pow_sub_one_eq_mod (n := 8) (by omega), Nat.shiftRight_eq_div_pow]; omega
def f32BitsOfF16 (h : Nat) : Nat :=
  let s := (h &&& 0x8000) <<< 16; let ex := (h >>> 10) &&& 0x1F; let mn := h &&& 0x3FF
  if ex = 31 then s ||| 0x7F800000 ||| (mn <<< 13)
  else if ex = 0 then (if mn = 0 then s else let k := Nat.log2 mn; s ||| ((k + 103) <<< 23) ||| ((mn - 2 ^ k) <<< (23 - k)))
  else s ||| ((ex + 112) <<< 23) ||| (mn <<< 13)
def kScales : List Nat :=
  [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000, 0xBC00, 0xB800, 0xB400, 0xB000, 0xAC00, 0x1800, 0x1400] ++
  [0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B, 0xBE00, 0xB555, 0xC248, 0x2AAB, 0x4A2C, 0x2AAB]
def narrow (w : Nat) : Option Nat := kScales.findSome? (fun c => if f32BitsOfF16 c == w then some c else none)
theorem narrow_exact : kScales.all (fun c => narrow (f32BitsOfF16 c) == some c) = true := by native_decide
theorem full_mantissas : [0x3E00, 0x3555, 0x3C01, 0x4248, 0x4123, 0x2AAA, 0x4A2B].all (fun c => c &&& 0x3FF != 0) = true := by native_decide
theorem pow2_group : [0x3C00, 0x3800, 0x3400, 0x3000, 0x2C00, 0x2800, 0x2000].all (fun c => c &&& 0x3FF == 0) = true := by native_decide
theorem products_fit_f32 (m : Nat) (hm : m < 2 ^ 11) (k : Nat) (hk : k ≤ 2) : m * k < 2 ^ 24 := by
  have : m * k ≤ m * 2 := Nat.mul_le_mul_left _ hk; linarith [hm]
theorem table_finite : kScales.all (fun c => (c >>> 10) &&& 0x1F != 31) = true := by native_decide
def rowOk (refv got : Int) (p q : Nat) : Bool := decide (p * refv.natAbs ≥ (refv - got).natAbs * q)
theorem zero_agrees (p q : Nat) : rowOk 0 0 p q = true := by unfold rowOk; simp
def spreadOk (lo hi : Int) : Bool := decide (0 < hi - lo)
theorem constant_rejected (v : Int) : spreadOk v v = false := by unfold spreadOk; simp
theorem tol_vs_spec : 100 * 1 = 100 ∧ (1 : Nat) * 1000 ≤ 100000 := by native_decide
end Ref.S2Gemv

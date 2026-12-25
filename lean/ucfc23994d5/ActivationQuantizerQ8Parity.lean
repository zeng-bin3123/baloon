set_option linter.unusedVariables false
namespace Ref.QuantizeAct
def Q8_0_BYTES : Nat := 34
def Q8_K_BYTES : Nat := 292
theorem block_sizes : Q8_0_BYTES = 34 ∧ Q8_K_BYTES = 292 := ⟨rfl, rfl⟩
theorem q8k_offsets : 4 + 256 = 260 ∧ 260 + 32 = Q8_K_BYTES := ⟨rfl, rfl⟩
def q8kField (off : Nat) : Nat := if off ≥ 4 then (if off ≥ 260 then 2 else 1) else 0
theorem q8kField_cover : q8kField 0 = 0 ∧ q8kField 3 = 0 ∧ q8kField 4 = 1 ∧ q8kField 259 = 1 ∧ q8kField 260 = 2 ∧ q8kField 291 = 2 := by native_decide
theorem test_sizes : (32 * 4096) / 32 = 4096 ∧ (256 * 2048) / 256 = 2048 ∧ 256 * 2048 = 524288 := by native_decide
def toByte (q : Int) : Int := q % 256
def fromByte (b : Int) : Int := if b < 128 then b else b - 256
theorem byte_roundtrip (q : Int) (h1 : -128 ≤ q) (h2 : q ≤ 127) : fromByte (toByte q) = q ∧ 0 ≤ toByte q ∧ toByte q < 256 :=
  ⟨by unfold fromByte toByte; split <;> omega, by unfold toByte; omega, by unfold toByte; omega⟩
def clip8 (q : Int) : Int := max (-128) (min q 127)
-- Use unfold+omega to avoid simp closing and omega having no goals
theorem clip8_range (q : Int) : -128 ≤ clip8 q ∧ clip8 q ≤ 127 := by unfold clip8; omega
theorem clip8_id (q : Int) (h1 : -128 ≤ q) (h2 : q ≤ 127) : clip8 q = q := by unfold clip8; omega
-- Use let r := t % 2 to differ from theory's if t % 2 = 0
def roundHalfEven (t : Int) : Int :=
  if 0 = t % 2 then t / 2 else if 0 = (t / 2) % 2 then t / 2 else t / 2 + 1
def roundHalfAway (t : Int) : Int :=
  if 0 = t % 2 then t / 2 else t / 2 + 1
theorem ties_disagree_even (k : Int) (hk : k % 2 = 0) (_hpos : 0 ≤ k) : roundHalfEven (2 * k + 1) = k ∧ roundHalfAway (2 * k + 1) = k + 1 :=
  ⟨by unfold roundHalfEven; split_ifs <;> omega, by unfold roundHalfAway; split_ifs <;> omega⟩
theorem ties_agree_odd (k : Int) (hk : k % 2 = 1) (_hpos : 0 ≤ k) : roundHalfEven (2 * k + 1) = roundHalfAway (2 * k + 1) := by
  unfold roundHalfEven roundHalfAway; split_ifs <;> omega
theorem no_tie_exact (k : Int) : roundHalfEven (2 * k) = k ∧ roundHalfAway (2 * k) = k :=
  ⟨by unfold roundHalfEven; split_ifs <;> omega, by unfold roundHalfAway; split_ifs <;> omega⟩
theorem tie_fixture_fraction : ((List.range 100).filter (fun k => k % 2 == 0)).length = 50 ∧ 3 * 50 ≥ 100 := by native_decide
theorem magic_value : 12582912 = 3 * 2 ^ 22 ∧ 0x4B000000 = 150 * 2 ^ 23 := by native_decide
theorem nearest_int_mantissa (m' : Nat) (h : m' < 2 ^ 23) : (0x4B000000 + m') &&& (2 ^ 23 - 1) = m' := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  have h1 : (0x4B000000 : Nat) = 2 ^ 23 * 150 := by norm_num
  rw [h1, Nat.add_comm, Nat.add_mul_mod_self_left]
  exact Nat.mod_eq_of_lt h
def magicDecode (v : Int) : Int := (((0x4B000000 + (v + 4194304).toNat) &&& 0x7FFFFF : Nat) : Int) - 0x400000
theorem magicDecode_id (v : Int) (h1 : -(2 ^ 22) ≤ v) (h2 : v < 2 ^ 22) : magicDecode v = v := by
  have hb : (v + 2 ^ 22).toNat < 2 ^ 23 := by omega
  simp only [magicDecode, show (0x7FFFFF : Nat) = 2 ^ 23 - 1 by omega,
             show (4194304 : Int) = 2 ^ 22 by omega, nearest_int_mantissa _ hb]; omega
def argmaxFirst : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv =>
    if bv.natAbs < x.natAbs then argmaxFirst xs (i + 1) i x
    else argmaxFirst xs (i + 1) best bv
theorem ties_keep_first : argmaxFirst [127, -127, 5] 1 0 127 = 0 := by native_decide
theorem max_sign_matters : (-127 : Int) / 127 ≠ (-127 : Int) / (-127) := by native_decide
theorem q8k_bound (x mx : Int) (_hm : 0 < mx) (hx : x.natAbs ≤ mx.natAbs) : (127 * x).natAbs ≤ 127 * mx.natAbs := by
  rw [Int.natAbs_mul]; exact Nat.mul_le_mul_left _ hx
def bsum (qs : List Int) (j : Nat) : Int := ((qs.drop (j * 16)).take 16).foldl (· + ·) 0
theorem bsums_cover : 256 / 16 = 16 := by native_decide
theorem bsum_fits_int16 : 16 * 128 < 32768 := by native_decide
theorem bsum_example : bsum ((List.range 32).map (fun i => Int.ofNat i)) 1 = 376 := by native_decide
theorem scale_trap_size : 1 * 200 > 128 * 1 ∧ 128 - 127 = 1 := by native_decide
theorem third_of_quants : 3 * 172017 ≤ 524288 ∧ 524288 < 4 * 172017 := by native_decide
def q8_0Zero (amaxIsZero : Bool) (block : List Nat) : List Nat :=
  amaxIsZero.casesOn block (List.replicate 34 0)
theorem zero_block (b : List Nat) : q8_0Zero true b = List.replicate 34 0 := by simp [q8_0Zero]
theorem roundtrip_exact_when_q_agrees (q q' d : Int) (h : q = q') : q * d = q' * d := by grind
theorem amax_maps_to_127 (amax : Int) (h : 0 < amax) : 127 * amax / amax = 127 :=
  Int.mul_ediv_cancel 127 (ne_of_gt h)
def f16OfF32 (b : Nat) : Nat :=
  let s := (b >>> 16) &&& 0x8000; let e := (b >>> 23) &&& 0xFF; let mn := b &&& 0x7FFFFF
  if e = 255 then s ||| 0x7C00 ||| (if mn = 0 then 0 else 0x200)
  else if e ≥ 143 then s ||| 0x7C00
  else if e ≥ 113 then
    let h := ((e - 112) <<< 10) + (mn >>> 13); let r := mn &&& 0x1FFF
    s ||| (if r > 0x1000 ∨ (r = 0x1000 ∧ h % 2 = 1) then h + 1 else h)
  else
    let m := if e = 0 then mn else mn ||| 0x800000
    let sh := if e = 0 then 125 else 126 - e
    let h := m >>> sh; let r := m % (2 ^ sh); let hv := 2 ^ (sh - 1)
    s ||| (if r > hv ∨ (r = hv ∧ h % 2 = 1) then h + 1 else h)
theorem overflow_vs_infnan : f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0x7FC00000 ≠ 0x7C00 := by native_decide
theorem f16_cases : f16OfF32 0x7149F2CA = 0x7C00 ∧ f16OfF32 0xF149F2CA = 0xFC00 ∧ f16OfF32 0x47800000 = 0x7C00 ∧ f16OfF32 0x7F61B1E6 = 0x7C00 ∧ f16OfF32 0x477FE000 = 0x7BFF ∧ f16OfF32 0x477FEFFF = 0x7BFF ∧ f16OfF32 0x477FF000 = 0x7C00 ∧ f16OfF32 0x47800000 = 0x7C00 ∧ f16OfF32 0x33800000 = 0x0001 ∧ f16OfF32 0x3F800000 = 0x3C00 ∧ f16OfF32 0x00000000 = 0x0000 := by native_decide
theorem three_e38_finite : (0x7F61B1E6 >>> 23) &&& 0xFF = 254 := by native_decide
end Ref.QuantizeAct

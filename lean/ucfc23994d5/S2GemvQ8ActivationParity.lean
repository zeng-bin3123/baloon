set_option linter.unusedVariables false
namespace Ref.S2GemvQ8
def N_IN : Nat := 2560
def N_OUT : Nat := 64
theorem act_shapes : N_IN / 32 = 80 ∧ (N_IN / 32) * 34 = 2720 ∧ N_IN / 64 = 40 ∧ N_OUT * N_IN / 4 = 40960 := by native_decide
theorem group_spans_two_blocks (g j : Nat) (_hj : j < 64) : (g * 64 + j) / 32 = 2 * g + j / 32 := by
  have : g * 64 / 32 = 2 * g := by omega
  omega
def actByte (i : Nat) : Nat := let blk := i / 32; blk * 34 + 2 + i % 32
theorem actByte_in_block (i : Nat) : (i / 32) * 34 + 2 ≤ actByte i ∧ actByte i < (i / 32) * 34 + 34 :=
  ⟨Nat.le_add_right _ _, by simp [actByte]; have := Nat.mod_lt i (show 32 > 0 by omega); omega⟩
theorem actByte_injective (i j : Nat) (h : actByte i = actByte j) : i = j := by
  simp only [actByte] at h
  have hi := Nat.mod_lt i (show 32 > 0 by omega); have hj := Nat.mod_lt j (show 32 > 0 by omega); omega
def actScaleBits (d : Nat) : Nat :=
  let s := (d &&& 0x8000) <<< 16; let ex := (d >>> 10) &&& 0x1F; let mn := d &&& 0x3FF
  if ex = 0 then s else s ||| ((ex + 112) <<< 23) ||| (mn <<< 13)
theorem actScale_normal : actScaleBits 0x3C00 = 0x3F800000 ∧ actScaleBits 0x3800 = 0x3F000000 ∧ actScaleBits 0x7BFF = 0x477FE000 ∧ actScaleBits 0x3555 = 0x3EAAA000 := by native_decide
theorem actScale_flushes_subnormal : actScaleBits 0x0001 = 0 := by native_decide
def wcode (byte i : Nat) : Nat := let shift := (i % 4) * 2; (byte >>> shift) &&& 3
theorem wcode_range (byte i : Nat) : wcode byte i < 4 := Nat.lt_of_le_of_lt (Nat.and_le_right ..) (by omega)
theorem weight_indices (o i : Nat) (ho : o < N_OUT) (hi : i < N_IN) : o * (N_IN / 4) + i / 4 < N_OUT * (N_IN / 4) ∧ o * (N_IN / 64) + i / 64 < N_OUT * (N_IN / 64) := by
  simp only [N_OUT, N_IN] at *; constructor <;> omega
def gapVisible (num den : Nat) : Bool := decide (den ≤ 10000 * num)
theorem identical_paths_fail (den : Nat) (h : 0 < den) : gapVisible 0 den = false := by
  unfold gapVisible; simp; omega
theorem one_percent_visible : gapVisible 1 100 = true := by native_decide
def f32BitsOfF16 (h : Nat) : Nat :=
  let s := (h &&& 0x8000) <<< 16; let ex := (h >>> 10) &&& 0x1F; let mn := h &&& 0x3FF
  if ex = 31 then s ||| 0x7F800000 ||| (mn <<< 13)
  else if ex = 0 then (if mn = 0 then s else let k := Nat.log2 mn; s ||| ((k + 103) <<< 23) ||| ((mn - 2 ^ k) <<< (23 - k)))
  else s ||| ((ex + 112) <<< 23) ||| (mn <<< 13)
def localF16 (b : Nat) : Nat :=
  let s := (b >>> 16) &&& 0x8000; let e := (b >>> 23) &&& 0xFF; let mn := b &&& 0x7FFFFF
  if e + 15 ≥ 31 + 127 then s ||| 0x7C00 ||| (if mn ≠ 0 then 0x200 else 0)
  else if e + 15 ≤ 127 then
    if e + 15 + 10 < 127 then s
    else let m := mn ||| 0x800000; let sh := 14 + 127 - (e + 15)
         let h := (m >>> sh) &&& 0x3FF; let r := m &&& (2 ^ sh - 1)
         s ||| (if r > 2 ^ (sh - 1) ∨ (r = 2 ^ (sh - 1) ∧ h % 2 = 1) then h + 1 else h)
  else let h := s ||| ((e + 15 - 127) <<< 10) ||| (mn >>> 13); let r := mn &&& 0x1FFF
       if r > 0x1000 ∨ (r = 0x1000 ∧ h % 2 = 1) then h + 1 else h
theorem local_encoder_on_fixture_range : localF16 0x40000000 = 0x4000 ∧ localF16 0x3F800000 = 0x3C00 ∧ localF16 0xBF000000 = 0xB800 ∧ localF16 0x3EAAAAAB = 0x3555 ∧ localF16 0x3F801000 = 0x3C00 := by native_decide
theorem local_encoder_overflow_hazard : localF16 0x7149F2CA = 0x7E00 := by native_decide
theorem raw_bits_bug : 0x3C00 + 2 * 64 = 0x3C80 ∧ f32BitsOfF16 0x3C80 = 0x3F900000 ∧ f32BitsOfF16 0x3D00 = 0x3FA00000 ∧ f32BitsOfF16 0x4000 = 0x40000000 := by native_decide
theorem q8_tolerances : 1479 < 10000 ∧ 10 * 1 = 10 := by native_decide
end Ref.S2GemvQ8

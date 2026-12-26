/-! # MODULE: s_gemv_q8k_activation_parity — SOURCES: src/kernels/s_gemv_q8k_parity.cpp -/
namespace Ref.SGemvQ8K
structure DenseForm where
  bits : Nat
  bias : Int
  group : Nat
  offset : Bool
  deriving DecidableEq
def cases : List DenseForm :=
  [{ bits := 4, bias := -8, group := 32, offset := false },
   { bits := 4, bias := 0,  group := 32, offset := true  },
   { bits := 8, bias := 0,  group := 32, offset := true  }]
theorem cases_shape : (cases.filter DenseForm.offset).length = 2 ∧ cases.all (fun c => c.group == 32) = true := by
  { decide }
theorem test_width : 512 / 256 = 2 ∧ 512 % 256 = 0 ∧ 512 / 32 = 16 := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num
def intValue (code : Nat) (bias : Int) : Int := Int.ofNat code + bias
def weight (code : Nat) (bias scale off : Int) (hasOff : Bool) : Int :=
  match hasOff with
  | false => intValue code bias * scale
  | true  => intValue code bias * scale + off
theorem one_multiply (code : Nat) (bias s : Int) :
    intValue code bias * s = (code : Int) * s + bias * s := by
  simp only [intValue]
  rw [show Int.ofNat code = (code : Int) from rfl]; ring
theorem no_offset (code : Nat) (bias scale off : Int) :
    weight code bias scale off false = intValue code bias * scale := by
  simp only [weight]
theorem weight_indices (bits nIn nOut o i : Nat) (hb : 0 < 8 / bits) (hg : 0 < nIn / 32) (ho : o < nOut)
    (hi : i < nIn) (hdiv : nIn % (8 / bits) = 0) (hdiv2 : nIn % 32 = 0) :
    o * (nIn / (8 / bits)) + i / (8 / bits) < nOut * (nIn / (8 / bits)) ∧
    o * (nIn / 32) + i / 32 < nOut * (nIn / 32) := by
  have h1 : i / (8 / bits) < nIn / (8 / bits) :=
    Nat.div_lt_div_of_lt_of_dvd (Nat.dvd_of_mod_eq_zero hdiv) hi
  have h2 : i / 32 < nIn / 32 := Nat.div_lt_div_of_lt_of_dvd (Nat.dvd_of_mod_eq_zero hdiv2) hi
  constructor
  · nlinarith [Nat.mul_le_mul_right (nIn / (8 / bits)) (Nat.le_of_lt ho)]
  · nlinarith [Nat.mul_le_mul_right (nIn / 32) (Nat.le_of_lt ho)]
def q8kByte (i : Nat) : Nat := 4 + i % 256 + (i / 256) * 292
theorem q8kByte_in_qs (i : Nat) : (i / 256) * 292 + 4 ≤ q8kByte i ∧ q8kByte i < (i / 256) * 292 + 260 := by
  simp only [q8kByte]; have := Nat.mod_lt i (show 256 > 0 by norm_num); constructor <;> omega
def q8_0Byte (i : Nat) : Nat := 2 + i % 32 + (i / 32) * 34
theorem q8_0Byte_in_qs (i : Nat) : (i / 32) * 34 + 2 ≤ q8_0Byte i ∧ q8_0Byte i < (i / 32) * 34 + 34 := by
  simp only [q8_0Byte]; have := Nat.mod_lt i (show 32 > 0 by norm_num); constructor <;> omega
theorem down_shexp_needs_q8_0 : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by constructor <;> norm_num
def actValue (d q : Int) : Int := d * q
def dot : List (Int × Int) → Int
  | [] => 0
  | (w, a) :: xs => a * w + dot xs
theorem dot_append (xs ys : List (Int × Int)) : dot (xs ++ ys) = dot xs + dot ys := by
  induction xs with
  | nil => simp [dot]
  | cons p xs ih =>
    obtain ⟨w, a⟩ := p
    simp only [dot, List.cons_append]
    linarith
theorem f32_floor : 512 * 6 = 3072 := by norm_num
def gapVisible (num den : Nat) : Bool := 1000 * num > den
theorem prior_gaps_visible : gapVisible 6175 1000000 = true ∧ gapVisible 141 100000 = true ∧ gapVisible 156 100000 = true := by
  simp only [gapVisible]; decide
theorem identical_caught (den : Nat) : gapVisible 0 den = false := by
  unfold gapVisible; simp
end Ref.SGemvQ8K

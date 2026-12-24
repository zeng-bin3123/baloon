/-!
# MODULE: s_gemv_q8k_activation_parity
SOURCES: src/kernels/s_gemv_q8k_parity.cpp
The Q8_K (and Q8_0) activation paths of the S-form GEMV, checked against a double-precision host reference over
the same activation bytes and weight planes, on the three forms the dense weights actually use, with the
Q8_K-vs-fp16 activation gap measured on K-quant weights.

## Source semantics
Weight element `(o, i)`: code at byte `o·(n_in/per_byte) + i/per_byte`, shift `(i%per_byte)·bits`, value
`cb[code]` (IQ4_NL) or `code + bias` in the integer domain, times `scale[o·n_groups + i/group]`, plus
`offset[...]` if the form has one.  Q8_K activation element `i`: `f32 d` at block `i/256` (292 bytes) times
`int8 qs[i%256]`.  Q8_0 activation: `fp16 d` at block `i/32` (34 bytes) times `int8 qs[i%32]` — needed because
`ffn_down_shexp` has n_in = 640, not a multiple of 256.  Both kernels (naive and warp) must match at 1e-5; the
Q8_K-vs-fp16 gap must exceed 0.1%.

## Form template identifiers
`weight_at` → weight_decode; `q8k_at` → q8k_act_decode; `s_gemv_q8k`/`s_gemv_q8k_split` → gemv_q8k;
`s_gemv_q8_0_split` → gemv_q8_0; `Case` → dense_form.
-/

namespace Strata.SGemvQ8K

-- § The dense forms

/-- A dense weight form: bits, bias, group, offset. -/
structure DenseForm where
  bits : Nat
  bias : Int
  group : Nat
  offset : Bool

/-- `attn_qkv` IQ4_XS, `attn_gate` Q4_K, `ssm_out` Q5_K, as taken from the manifest. -/
def cases : List DenseForm := [⟨4, -8, 32, false⟩, ⟨4, 0, 32, true⟩, ⟨8, 0, 32, true⟩]

/-- Two of the three dense forms carry an offset plane; all are group 32. -/
theorem cases_shape : (cases.filter DenseForm.offset).length = 2 ∧ cases.all (fun c => c.group == 32) = true := by decide

/-- "2 Q8_K blocks wide": n_in 512 is two 256-element Q8_K blocks and 16 groups of 32. -/
theorem test_width : 512 / 256 = 2 ∧ 512 % 256 = 0 ∧ 512 / 32 = 16 := by decide

-- § Weight decode

/-- The integer value before the scale: `code + bias` (affine) or the codebook entry. -/
def intValue (code : Nat) (bias : Int) : Int := (code : Int) + bias

/-- "the integer bias applied INSIDE the integer domain before the one multiply": one product of the biased
    integer, which equals the two-product form exactly in the integers. -/
theorem one_multiply (code : Nat) (bias s : Int) : intValue code bias * s = (code : Int) * s + bias * s := by
  simp [intValue, Int.add_mul]

/-- The weight value with an optional offset. -/
def weight (code : Nat) (bias scale off : Int) (hasOff : Bool) : Int :=
  intValue code bias * scale + (if hasOff then off else 0)

/-- Without an offset plane the offset never contributes. -/
theorem no_offset (code : Nat) (bias scale off : Int) : weight code bias scale off false = intValue code bias * scale := by
  simp [weight]

/-- Weight element `(o, i)`'s code byte and scale index stay inside the planes. -/
theorem weight_indices (bits nIn nOut o i : Nat) (hb : 0 < 8 / bits) (hg : 0 < nIn / 32) (ho : o < nOut)
    (hi : i < nIn) (hdiv : nIn % (8 / bits) = 0) (hdiv2 : nIn % 32 = 0) :
    o * (nIn / (8 / bits)) + i / (8 / bits) < nOut * (nIn / (8 / bits)) ∧
    o * (nIn / 32) + i / 32 < nOut * (nIn / 32) := by
  have h1 : i / (8 / bits) < nIn / (8 / bits) := by
    apply Nat.div_lt_div_of_lt_of_dvd (Nat.dvd_of_mod_eq_zero hdiv) hi
  have h2 : i / 32 < nIn / 32 := Nat.div_lt_div_of_lt_of_dvd (Nat.dvd_of_mod_eq_zero hdiv2) hi
  constructor
  · have : (o + 1) * (nIn / (8 / bits)) ≤ nOut * (nIn / (8 / bits)) := Nat.mul_le_mul_right _ ho
    rw [Nat.add_mul] at this; omega
  · have : (o + 1) * (nIn / 32) ≤ nOut * (nIn / 32) := Nat.mul_le_mul_right _ ho
    rw [Nat.add_mul] at this; omega

-- § Activation decode

/-- Q8_K activation: block offset `(i/256)·292`, quant byte `+4 + i%256`. -/
def q8kByte (i : Nat) : Nat := (i / 256) * 292 + 4 + i % 256

/-- The quant byte sits after the 4-byte f32 scale and before the 32 bytes of bsums. -/
theorem q8kByte_in_qs (i : Nat) : (i / 256) * 292 + 4 ≤ q8kByte i ∧ q8kByte i < (i / 256) * 292 + 260 := by
  simp only [q8kByte]; have := Nat.mod_lt i (show 256 > 0 by decide); constructor <;> omega

/-- Q8_0 activation: block offset `(i/32)·34`, quant byte `+2 + i%32`. -/
def q8_0Byte (i : Nat) : Nat := (i / 32) * 34 + 2 + i % 32

/-- The Q8_0 quant byte sits after its 2-byte fp16 scale. -/
theorem q8_0Byte_in_qs (i : Nat) : (i / 32) * 34 + 2 ≤ q8_0Byte i ∧ q8_0Byte i < (i / 32) * 34 + 34 := by
  simp only [q8_0Byte]; have := Nat.mod_lt i (show 32 > 0 by decide); constructor <;> omega

/-- "`ffn_down_shexp` cannot use Q8_K at all (n_in = 640 is not a multiple of 256)" but is a multiple of 32. -/
theorem down_shexp_needs_q8_0 : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by decide

/-- The activation decode is `d · q`, one product per element. -/
def actValue (d q : Int) : Int := d * q

/-- The dot over the same bytes: the double reference Σ weight·act. -/
def dot : List (Int × Int) → Int
  | [] => 0
  | (w, a) :: xs => w * a + dot xs

/-- The reference dot is additive over the two Q8_K blocks of the row. -/
theorem dot_append (xs ys : List (Int × Int)) : dot (xs ++ ys) = dot xs + dot ys := by
  induction xs with
  | nil => simp [dot]
  | cons p xs ih => obtain ⟨w, a⟩ := p; simp [dot, ih]; omega

-- § Tolerances and the gap

/-- "1e-5 is the arithmetic's floor": f32 accumulation over 512 terms, 512 · 6e-8 ≈ 3.1e-5 worst case. -/
theorem f32_floor : 512 * 6 = 3072 := by decide

/-- The gap is visible when above 0.1% (num/den > 1/1000). -/
def gapVisible (num den : Nat) : Bool := decide (1000 * num > den)

/-- The previously measured gaps (0.6175% on Q2_0, 0.141–0.156% on BF16) all clear the 0.1% bar. -/
theorem prior_gaps_visible : gapVisible 6175 1000000 = true ∧ gapVisible 141 100000 = true ∧ gapVisible 156 100000 = true := by
  decide

/-- An activation path identical to fp16 is caught. -/
theorem identical_caught (den : Nat) : gapVisible 0 den = false := by simp [gapVisible]

end Strata.SGemvQ8K

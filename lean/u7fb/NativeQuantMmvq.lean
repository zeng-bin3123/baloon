/-!
# MODULE: native_quant_mmvq (unit u7fb2c42158)
SOURCES: src/cu/native_mmvq.cu
Model of the native MMVQ host contract as implemented: the capability switch, the throwing byte-count and launch
helpers, `validate_shape`, `native_q8_1_bytes(n_in, ncols = 1)`, the column offsets, the launcher choice under
`multi_exact`, and the Q8_1 block sum taken from the original floats.
-/
namespace U7fb.NativeQuantMmvq

/-- `native_mmvq_supported`: the switch's ten cases. -/
def supported (t : Nat) : Bool := [2, 6, 8, 11, 12, 13, 14, 20, 23, 42].contains t
-- The implementation recognises exactly 10 out of 64 possible type IDs in [0, 63].
theorem supported_exactly_ten : ((List.range 64).filter supported).length = 10 := by decide
theorem iq2_xxs_not_native : supported 16 = false := by decide

/-- (elements, bytes) per block for the ten formats. -/
def geom : Nat → Option (Nat × Nat)
  | 2 => some (32, 18) | 6 => some (32, 22) | 8 => some (32, 34) | 20 => some (32, 18) | 42 => some (64, 18)
  | 11 => some (256, 110) | 12 => some (256, 144) | 13 => some (256, 176) | 14 => some (256, 210) | 23 => some (256, 136)
  | _ => none
theorem geom_iff_supported : ∀ t, t < 64 → ((geom t).isSome = supported t) := by decide

/-- The helpers' outcome: a value, or the thrown `std::invalid_argument`. -/
inductive Res (α : Type) | ok (a : α) | throws

/-- `native_mmvq_weight_bytes`: throws for an unsupported id, 0 for a bad shape, else unmodified row-major blocks. -/
def weightBytes (t nIn nOut : Nat) : Res Nat :=
  if supported t then
    match geom t with
    | some (e, b) => if 0 < nIn ∧ 0 < nOut ∧ nIn % e = 0 then .ok (nOut * (nIn / e) * b) else .ok 0
    | none => .throws
  else .throws

def isThrow {α : Type} : Res α → Bool | .throws => true | .ok _ => false
theorem unsupported_throws (t nIn nOut : Nat) (h : supported t = false) : isThrow (weightBytes t nIn nOut) = true := by
  simp [weightBytes, h, isThrow]
theorem q4k_bytes : (match weightBytes 12 2560 2560 with | .ok v => v | .throws => 0) = 3686400 := by decide
theorem q2_0_bytes : (match weightBytes 42 128 3 with | .ok v => v | .throws => 0) = 108 := by decide

/-- `validate_shape`: n_in a positive multiple of the block (and of 32), n_out positive, 1..8 columns. -/
def shapeOk (e nIn nOut ncols : Nat) : Bool :=
  decide (0 < nIn) && decide (0 < nOut) && decide (1 ≤ ncols) && decide (ncols ≤ 8) && decide (nIn % e = 0) && decide (nIn % 32 = 0)
theorem q8_0_640_ok : shapeOk 32 640 2560 1 = true := by decide
theorem q4_k_640_refused : shapeOk 256 640 2560 1 = false := by decide
theorem nine_columns_refused : shapeOk 256 2560 2560 9 = false := by decide

/-- `native_q8_1_bytes(n_in, ncols = 1)`. -/
def q81Bytes (nIn : Nat) (ncols : Nat := 1) : Nat := ncols * (nIn / 32) * 36
theorem q81_single : q81Bytes 2560 = 2880 := rfl
theorem q81_eight : q81Bytes 2560 8 = 8 * 80 * 36 := rfl
/-- The order matters: swapping the arguments asks for a different size. -/
theorem q81_order_matters : q81Bytes 2560 8 ≠ q81Bytes 8 2560 := by decide

/-- Column j: activations at j*n_in, its Q8_1 blocks at j*n_in/32, outputs at j*n_out (`y[c*n_out + row]`). -/
theorem q_columns_back_to_back (nIn j : Nat) (h : nIn % 32 = 0) : (j + 1) * nIn / 32 = j * nIn / 32 + nIn / 32 := by
  rw [Nat.add_mul, Nat.one_mul]; omega
theorem y_columns_back_to_back (nOut j : Nat) : (j + 1) * nOut = j * nOut + nOut := by rw [Nat.add_mul, Nat.one_mul]

/-- Launcher choice: the upstream 2-warp layout only when multi_exact is off and there are 5..8 columns. -/
inductive Layout | exact | upstream deriving DecidableEq
def layout (multiExact : Bool) (ncols : Nat) : Layout := if !multiExact && 5 ≤ ncols then .upstream else .exact
/-- With the default (true) every column count runs the single-column layout, so each column is bitwise a
    single-column call. -/
theorem default_is_exact (ncols : Nat) : layout true ncols = .exact := by simp [layout]
theorem off_uses_upstream : layout false 6 = .upstream := by decide

/-- Stored block sum: the sum of the original values (the kernel reduces `v`, not `qc`). -/
def sumList : List Int → Int | [] => 0 | x :: xs => x + sumList xs
def storedSum (orig : List Int) : Int := sumList orig
def reconstructed (d : Int) (qs : List Int) : Int := d * sumList qs
theorem sum_from_original : storedSum [3, 4] = 7 ∧ reconstructed 2 [1, 2] = 6 := by decide

end U7fb.NativeQuantMmvq

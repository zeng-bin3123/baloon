/-! # MODULE: shared_expert_moe_combine_parity — SOURCES: src/kernels/shared_expert_parity.cpp -/
namespace Ref.SharedExpert
def swi (x sx y : Int) : Int := x * (sx * y)
theorem silu_readings_differ (g u sg su : Int) (hg : g ≠ 0) (hu : u ≠ 0) (hs : sg ≠ su) :
    swi g sg u ≠ swi u su g := by
  intro h; simp only [swi, mul_assoc] at h
  have hgu : g * u ≠ 0 := Int.mul_ne_zero hg hu
  have : g * u * sg = g * u * su := by linarith [mul_comm g (sg * u), mul_comm u (su * g), h]
  exact hs (mul_left_cancel₀ hgu this)
theorem fixture_codes :
    (List.range 4).map (fun k => (0xFF >>> (k * 2)) &&& 3) = [3, 3, 3, 3] ∧
    (List.range 4).map (fun k => (0x00 >>> (k * 2)) &&& 3) = [0, 0, 0, 0] := by
  { decide }
theorem fixture_signs (d x : Int) (hd : 0 < d) (hx : 0 < x) :
    0 < (3 - 1) * d * x ∧ (0 - 1) * d * x < 0 := by
  have hdx := Int.mul_pos hd hx; constructor <;> nlinarith
def scalarGate (x w : List Int) : List Int :=
  [List.foldl (· + ·) 0 (List.zipWith (· * ·) x w)]
def elementwiseGate (x w : List Int) : List Int := x.zipWith (· * ·) w
theorem gate_shapes (x w : List Int) (h : x.length = w.length) :
    (scalarGate x w).length = 1 ∧ (elementwiseGate x w).length = x.length := by
  refine ⟨rfl, ?_⟩; simp [elementwiseGate, List.length_zipWith, h]
def bf16Round (b : Nat) : Nat := (b + 0x7FFF + (1 &&& (b >>> 16))) >>> 16
theorem bf16_witness :
    bf16Round 0x3F808000 = 0x3F80 ∧ 0x3F808000 >>> 16 = 0x3F80 ∧ 0x3F808000 % 65536 = 0x8000 := by
  simp only [bf16Round]; decide
theorem bf16_neighbours : bf16Round 0x3F808001 = 0x3F81 ∧ bf16Round 0x3F807FFF = 0x3F80 := by
  simp only [bf16Round]; decide
theorem zero_gate_dot (x : List Int) : scalarGate x (List.replicate x.length 0) = [0] := by
  simp only [scalarGate]; congr 1
  suffices ∀ (ys : List Int) acc,
      List.foldl (· + ·) acc (List.zipWith (· * ·) ys (List.replicate ys.length 0)) = acc by
    exact this x 0
  intro ys; induction ys with
  | nil => intro acc; rfl
  | cons y ys ih => intro acc; simp [List.replicate_succ, ih]
theorem q8_max_maps_127 (amax : Int) (h : 0 < amax) : 127 * amax / amax = 127 :=
  Int.mul_ediv_cancel 127 (by linarith)
def clip127 (q : Int) : Int := min 127 (max (-127) q)
theorem clip127_symm (q : Int) : clip127 (-q) = -clip127 q := by
  simp [clip127]; omega
theorem shapes : 64 / 32 = 2 ∧ 256 / 32 = 8 ∧ 256 / 64 = 4 := by
  refine ⟨?_, ?_, ?_⟩ <;> norm_num
theorem old_fixture_overflow : 67684 > 65504 := by norm_num
def inRange (finite : Bool) (hmax : Nat) : Bool := finite && (hmax < 65504)
theorem range_guard :
    inRange true 67684 = false ∧ inRange false 10 = false ∧ inRange true 1000 = true := by
  simp only [inRange]; decide
inductive Val where | fin (x : Int) | nan deriving BEq
def rawLe : Val → Int → Bool
  | Val.fin x, t => decide (x ≤ t)
  | Val.nan, _ => false
def rawGt : Val → Int → Bool
  | Val.fin x, t => decide (x > t)
  | Val.nan, _ => false
theorem nan_safe_spelling (floor : Int) :
    (!rawGt .nan floor) = true ∧ rawLe .nan floor = false := by
  constructor <;> rfl
theorem spellings_agree_finite (x floor : Int) :
    (!rawGt (.fin x) floor) = rawLe (.fin x) floor := by
  simp only [rawGt, rawLe]
  by_cases h : x > floor
  · have h1 : decide (x > floor) = true := decide_eq_true h
    have h2 : decide (x ≤ floor) = false := decide_eq_false (not_le.mpr h)
    simp [h1, h2]
  · push_neg at h
    have h1 : decide (x > floor) = false := decide_eq_false (not_lt.mpr h)
    have h2 : decide (x ≤ floor) = true := decide_eq_true h
    simp [h1, h2]
theorem worst_takes_nan (w : Int) :
    (!rawLe .nan w) = true ∧ rawGt .nan w = false := by
  constructor <;> rfl
theorem measured_vs_tol : 10 ^ 4 * 2177 < 10 ^ 8 ∧ 10 ^ 8 < 10 ^ 5 * 2177 := by
  constructor <;> norm_num
def combine (w parts : List Int) (shared : Option Int) : Int :=
  List.foldl (· + ·) 0 (List.zipWith (· * ·) w parts) + Option.getD shared 0
def combineUnweighted (parts : List Int) (shared : Option Int) : Int :=
  List.foldl (· + ·) 0 parts + Option.getD shared 0
def combineSharedWeighted (w parts : List Int) (shared : Option Int) : Int :=
  List.foldl (· + ·) 0 (List.zipWith (· * ·) w parts) + List.headD w 0 * Option.getD shared 0
theorem rival_a_observable :
    combine [3, 1] [5, 7] (some 2) ≠ combineUnweighted [5, 7] (some 2) := by
  simp only [combine, combineUnweighted]; decide
theorem rival_b_observable :
    combine [3, 1] [5, 7] (some 2) ≠ combineSharedWeighted [3, 1] [5, 7] (some 2) := by
  simp only [combine, combineSharedWeighted]; decide
theorem null_shared (w parts : List Int) (s : Int) :
    combine w parts (some s) = combine w parts none + s := by
  simp only [combine, Option.getD]; ring
theorem uniform_weights_scale (c a b : Int) :
    combine [c, c] [a, b] none = c * combineUnweighted [a, b] none := by
  simp [combine, combineUnweighted]; ring
end Ref.SharedExpert

/-!
# MODULE: shared_expert_moe_combine_parity
SOURCES: src/kernels/shared_expert_parity.cpp
P2.S2's test of the shared expert (SwiGLU over S2 weights with Q8_0 activations and a BF16 scalar gate) and of
`moe_combine`, pinning the two structural readings believed wrong for many rounds and the two combine readings.

## Source semantics
`h = silu(gate) · up` (SiLU on GATE, not on up); the intermediate is quantized to Q8_0 (`d = amax/127`,
`q = round(x/d)` clipped to ±127) before the down projection; the output is multiplied by ONE scalar
`sigmoid(x · ffn_gate_inp_shexp)` per token, computed from the BF16 images of both operands.  The fixture uses
gate codes 3 (+2d) and up codes 0 (−d) so the two SiLU readings differ by orders of magnitude, and keeps the
intermediate below fp16's 65504.  Checks are written NaN-safe (`!(x > floor)`, `!(rel <= worst)`).
`moe_combine` is `Σ_e w_e · parts_e + shared`: the routed sum weighted, the shared output unweighted, a null
shared omitted.

## Form template identifiers
`reference(silu_on_up, elementwise_gate)` → shared_ref; `s2_weight` → s2_decode; `q8_0_host` → q8_0_act;
`shared_expert` → shared_kernel; `moe_combine` → combine; `bf16_from_f32` → bf16_round.
-/

namespace Strata.SharedExpert

-- § SiLU on gate

/-- `silu(x)·y` with `σ(x)` given abstractly as `sx`: `x · sx · y`. -/
def swi (x sx y : Int) : Int := x * sx * y

/-- "SILU ON GATE, not on up": the two readings agree only if σ(gate) = σ(up), which the fixture's
    strongly positive gate and strongly negative up rule out. -/
theorem silu_readings_differ (g u sg su : Int) (hg : g ≠ 0) (hu : u ≠ 0) (hs : sg ≠ su) :
    swi g sg u ≠ swi u su g := by
  intro h; simp only [swi] at h
  have : g * u * sg = g * u * su := by grind
  exact hs (Int.eq_of_mul_eq_mul_left (Int.mul_ne_zero hg hu) this)

/-- Gate code bytes 0xFF decode to code 3 (+2d) at every position, up bytes 0x00 to code 0 (−d). -/
theorem fixture_codes : (List.range 4).map (fun k => (0xFF >>> (k * 2)) &&& 3) = [3, 3, 3, 3] ∧
    (List.range 4).map (fun k => (0x00 >>> (k * 2)) &&& 3) = [0, 0, 0, 0] := by decide

/-- ...so with positive scales and positive activations the gate projection is positive, the up negative. -/
theorem fixture_signs (d x : Int) (hd : 0 < d) (hx : 0 < x) : 0 < (3 - 1) * d * x ∧ (0 - 1) * d * x < 0 := by
  have := Int.mul_pos hd hx
  constructor <;> (rw [Int.mul_assoc]; omega)

-- § The scalar gate

/-- `ffn_gate_inp_shexp` is (n_embd,): its dot with the activation is ONE value per token. -/
def scalarGate (x w : List Int) : List Int := [(List.zipWith (· * ·) x w).foldl (· + ·) 0]

/-- The rival elementwise gate yields n_embd values. -/
def elementwiseGate (x w : List Int) : List Int := List.zipWith (· * ·) x w

/-- "yields ONE value per token" versus the per-dimension reading. -/
theorem gate_shapes (x w : List Int) (h : x.length = w.length) :
    (scalarGate x w).length = 1 ∧ (elementwiseGate x w).length = x.length := by
  simp [scalarGate, elementwiseGate, h]

/-- BF16 round-to-nearest-even of an f32 bit pattern (the upper half after rounding). -/
def bf16Round (b : Nat) : Nat := (b + 0x7FFF + ((b >>> 16) &&& 1)) >>> 16

/-- "Deliberate BF16 halfway values": 1.00390625 = 1 + 2^-8 (f32 0x3F808000) is the exact tie between 1.0 and
    1 + 2^-7 and rounds to even, 1.0 (0x3F80), so the native F32 path and the BF16 path are separable. -/
theorem bf16_witness : bf16Round 0x3F808000 = 0x3F80 ∧ 0x3F808000 >>> 16 = 0x3F80 ∧ 0x3F808000 % 65536 = 0x8000 := by
  decide

/-- A just-above-tie value rounds up, a just-below one down. -/
theorem bf16_neighbours : bf16Round 0x3F808001 = 0x3F81 ∧ bf16Round 0x3F807FFF = 0x3F80 := by decide

/-- "A zero scalar weight first exposes half the ungated output": a zero gate vector makes the dot 0 (and
    sigmoid(0) = 1/2). -/
theorem zero_gate_dot (x : List Int) : scalarGate x (List.replicate x.length 0) = [0] := by
  simp only [scalarGate]
  suffices ∀ (ys : List Int) acc, (List.zipWith (· * ·) ys (List.replicate ys.length 0)).foldl (· + ·) acc = acc by
    rw [this]
  intro ys; induction ys with
  | nil => intro acc; rfl
  | cons y ys ih => intro acc; simp [List.replicate_succ, ih]

-- § The Q8_0 intermediate and range

/-- "d = amax / 127, q = round(x / d)": the block's largest magnitude maps to exactly 127. -/
theorem q8_max_maps_127 (amax : Int) (h : 0 < amax) : 127 * amax / amax = 127 := Int.mul_ediv_cancel 127 (by omega)

/-- The reference clips to ±127 (`fmax(-127, fmin(127, q))`). -/
def clip127 (q : Int) : Int := max (-127) (min 127 q)

/-- The clip is symmetric. -/
theorem clip127_symm (q : Int) : clip127 (-q) = -clip127 q := by simp only [clip127]; omega

/-- n_ff = 64 is two Q8_0 blocks; n_embd = 256 is eight. -/
theorem shapes : 64 / 32 = 2 ∧ 256 / 32 = 8 ∧ 256 / 64 = 4 := by decide

/-- "`h` reached **67,684 against fp16's 65,504**": the old fixture was out of fp16 range. -/
theorem old_fixture_overflow : 67684 > 65504 := by decide

/-- The range guard: finite and below 65504. -/
def inRange (finite : Bool) (hmax : Nat) : Bool := finite && decide (hmax < 65504)

/-- The guard rejects the old fixture and a non-finite one. -/
theorem range_guard : inRange true 67684 = false ∧ inRange false 10 = false ∧ inRange true 1000 = true := by decide

-- § NaN-safe checks

/-- A compared value, finite or NaN. -/
inductive Val where
  | fin (x : Int)
  | nan

/-- IEEE `x <= t`. -/
def rawLe : Val → Int → Bool
  | .fin x, t => decide (x ≤ t)
  | .nan, _ => false

/-- IEEE `x > t`. -/
def rawGt : Val → Int → Bool
  | .fin x, t => decide (x > t)
  | .nan, _ => false

/-- "WRITTEN `!(x > floor)` AND NOT `x <= floor`": on NaN the first counts a failure, the second does not. -/
theorem nan_safe_spelling (floor : Int) : (!rawGt .nan floor) = true ∧ rawLe .nan floor = false := ⟨rfl, rfl⟩

/-- On finite values the two spellings agree. -/
theorem spellings_agree_finite (x floor : Int) : (!rawGt (.fin x) floor) = rawLe (.fin x) floor := by
  simp only [rawGt, rawLe]; by_cases h : x > floor <;> simp [h] <;> omega

/-- "`!(rel <= worst)` rather than `rel > worst`": the first takes a NaN into `worst`, the second keeps 0. -/
theorem worst_takes_nan (w : Int) : (!rawLe .nan w) = true ∧ rawGt .nan w = false := ⟨rfl, rfl⟩

/-- "the MEASURED figure is 2.177e-07 - five orders better" than 1e-2 (ratio ≈ 45934, between 10^4 and 10^5). -/
theorem measured_vs_tol : 10 ^ 4 * 2177 < 10 ^ 8 ∧ 10 ^ 8 < 10 ^ 5 * 2177 := by decide

-- § moe_combine

/-- `moe_combine`: Σ_e w_e · parts_e (+ shared, unweighted, when present). -/
def combine (w parts : List Int) (shared : Option Int) : Int :=
  (List.zipWith (· * ·) w parts).foldl (· + ·) 0 + shared.getD 0

/-- Rival A: the routed sum left unweighted. -/
def combineUnweighted (parts : List Int) (shared : Option Int) : Int := parts.foldl (· + ·) 0 + shared.getD 0

/-- Rival B: the shared output router-weighted by `w[0]`. -/
def combineSharedWeighted (w parts : List Int) (shared : Option Int) : Int :=
  (List.zipWith (· * ·) w parts).foldl (· + ·) 0 + w.headD 0 * shared.getD 0

/-- "routed sum left UNWEIGHTED is observable" with weights that vary. -/
theorem rival_a_observable : combine [3, 1] [5, 7] (some 2) ≠ combineUnweighted [5, 7] (some 2) := by decide

/-- "shared output router-WEIGHTED is observable". -/
theorem rival_b_observable : combine [3, 1] [5, 7] (some 2) ≠ combineSharedWeighted [3, 1] [5, 7] (some 2) := by decide

/-- "a null `shared` must mean 'no shared expert'": it contributes exactly nothing. -/
theorem null_shared (w parts : List Int) (s : Int) : combine w parts (some s) = combine w parts none + s := by
  simp [combine]

/-- "with uniform weights the unweighted reading would coincide": equal weights c scale the plain sum by c, so
    only varying weights separate reading A beyond a constant factor. -/
theorem uniform_weights_scale (c a b : Int) : combine [c, c] [a, b] none = c * combineUnweighted [a, b] none := by
  simp [combine, combineUnweighted]; grind

end Strata.SharedExpert

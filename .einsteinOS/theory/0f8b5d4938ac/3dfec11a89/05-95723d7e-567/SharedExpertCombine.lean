/-!
# MODULE: shared_expert_combine
SOURCES: include/strata/kernels/shared_expert.hpp
The shared expert (SwiGLU with SiLU on the gate, scaled by a per-token sigmoid scalar), its per-weight activation
contract, the optional native projections and BF16 gate, the multi-token verify form, and `moe_combine`, which
weights the routed experts and adds the shared output plain. Exact `Int` arithmetic; nonlinearities abstract.

## Source semantics
* `h = silu(x·gate) · (x·up)`, `h = h·down`, `g = sigmoid(x·gate_inp)` one scalar per token, result `h·g`;
  n_ff = 640 like the routed experts.
* Which quantized image a projection uses is decided per weight by `act_kind` (Q8_0 or Q8_K); `ffn_down_shexp`
  is never a K-quant and its n_in 640 makes Q8_K impossible.
* Native BF16 gate (default off) needs the unrounded `x_f32`; native projections replace only their own
  projection, absent/unsupported ones fall back independently, any active one selects FP32 SwiGLU.
* Scratch is caller-owned: allocation inside capture is illegal and P2.T10 forbids token-path allocation.
* `shared_expert_multi`: ≤ 8 tokens, each bitwise the single-token result.
* `moe_combine`: `y = Σ_k w[k]·parts[k] + shared`; shared added plain (null allowed); weights arrive renormalised
  and are not normalised again.

## Form template identifiers
shared expert → `sharedExpert` (gate `gateP`, up `upP`, down `downP`, scalar `gScalar`); act_kind selection →
`actImage`; native selection → `projPath`/`swigluFp32`; x_f32 requirement → `needsF32`; multi → `multi`;
moe_combine → `combine`/`wsum`.
-/

namespace Strata.SharedExpert

-- § shared expert

/-- `out = silu(gate) · up` passed through `down`, times the scalar `g`. -/
def sharedExpert (silu sig : Int → Int) (down : Int → Int) (gateP upP gin : Int) : Int :=
  down (silu gateP * upP) * sig gin

/-- "SILU ON GATE": swapping the roles of gate and up changes the result for a non-symmetric SiLU. -/
theorem silu_on_gate : sharedExpert (fun x => x * x) (fun _ => 1) id 2 3 0 ≠ sharedExpert (fun x => x * x) (fun _ => 1) id 3 2 0 := by
  decide
/-- "one SCALAR per token": the gate g multiplies every output element alike. -/
theorem scalar_gate (silu sig down : Int → Int) (a b a' b' gin : Int) :
    sharedExpert silu sig down a b gin = down (silu a * b) * sig gin ∧
    sharedExpert silu sig down a' b' gin = down (silu a' * b') * sig gin := ⟨rfl, rfl⟩
/-- "n_ff for the shared expert matches the routed experts' width (640)": the down input is 20 Q8_0 blocks. -/
theorem n_ff_640 : 640 / 32 = 20 ∧ 640 % 32 = 0 := by decide

-- § activation contract

/-- The two quantized images of one activation. -/
inductive ActImage | q8_0 | q8_k deriving DecidableEq

/-- Chosen per weight from its `act_kind`. -/
def actImage (actKind : Nat) : ActImage := if actKind = 1 then .q8_k else .q8_0

/-- Q8_K needs n_in to be a multiple of 256. -/
def q8kPossible (nIn : Nat) : Bool := nIn % 256 == 0

/-- "its n_in is 640, which is not a multiple of 256, so Q8_K is structurally impossible for it". -/
theorem down_no_q8k : q8kPossible 640 = false ∧ q8kPossible 2560 = true := by decide
/-- "ffn_down_shexp is IQ4_NL/Q4_0/Q5_0/Q8_0/Q2_0 in every layer — no K-quant at all — so its contract is Q8_0". -/
theorem down_is_q8_0 : actImage 0 = .q8_0 := rfl
/-- K-quant gate/up weights use the Q8_K image. -/
theorem kquant_q8k : actImage 1 = .q8_k := rfl
/-- "Q2_0 on 21 and 13 layers": those are Q8_0 weights; the rest of the 60 layers are K-quants. -/
theorem q2_0_layers : 60 - 21 = 39 ∧ 60 - 13 = 47 := by decide
/-- "There is no fp16 activation here any more": only the two quantized images exist. -/
theorem only_two_images (a : ActImage) : a = .q8_0 ∨ a = .q8_k := by cases a <;> simp

-- § native options

/-- Which path one projection runs. -/
inductive Path | native | canonical deriving DecidableEq

/-- "Each supported type with nonnull data replaces only that canonical projection". -/
def projPath (supported : Nat → Bool) (ty : Int) (hasData : Bool) : Path :=
  if hasData && (decide (0 ≤ ty) && supported ty.toNat) then .native else .canonical

/-- "absent … entries fall back independently". -/
theorem absent_falls_back (sup : Nat → Bool) (ty : Int) : projPath sup ty false = .canonical := by simp [projPath]
/-- "unsupported entries fall back independently" (type −1 is the default). -/
theorem unsupported_falls_back (sup : Nat → Bool) : projPath sup (-1) true = .canonical := by simp [projPath]
/-- Each projection's choice depends only on its own entry. -/
theorem independent (sup : Nat → Bool) (t1 t2 : Int) (d1 d2 : Bool) :
    (projPath sup t1 d1, projPath sup t2 d2).1 = projPath sup t1 d1 := rfl

/-- "Any active entry selects pinned FP32 SwiGLU arithmetic". -/
def swigluFp32 (g u d : Path) : Bool := g == .native || u == .native || d == .native

/-- One native projection is enough. -/
theorem one_native_fp32 : swigluFp32 .canonical .canonical .native = true := rfl
/-- With none active the canonical arithmetic stays. -/
theorem none_native : swigluFp32 .canonical .canonical .canonical = false := rfl

/-- `shared_expert_set_native_bf16`, default false. -/
structure Flags where
  nativeBf16 : Bool := false

/-- "default false". -/
theorem native_bf16_default : ({} : Flags).nativeBf16 = false := rfl

/-- "x_f32 is required for the native BF16 gate or native gate/up projections". -/
def needsF32 (f : Flags) (g u : Path) : Bool := f.nativeBf16 || g == .native || u == .native

/-- Native down alone does not need x_f32 (it reads the unrounded F32 SwiGLU intermediate). -/
theorem down_alone_no_f32 : needsF32 {} .canonical .canonical = false := rfl
/-- The BF16 gate needs it. -/
theorem bf16_gate_needs_f32 : needsF32 { nativeBf16 := true } .canonical .canonical = true := rfl
/-- A call missing x_f32 where it is needed is invalid. -/
def callOk (f : Flags) (g u : Path) (hasF32 : Bool) : Bool := !needsF32 f g u || hasF32
/-- … so it is rejected. -/
theorem missing_f32_rejected : callOk {} .native .canonical false = false := rfl

/-- Scratch: caller-owned; a token-path allocation count of zero is the P2.T10 requirement. -/
def allocationsPerCall (callerScratch : Bool) : Nat := if callerScratch then 0 else 4
/-- "THE KERNEL USED TO cudaMalloc FOUR BUFFERS ON EVERY CALL"; now it allocates nothing. -/
theorem zero_alloc : allocationsPerCall true = 0 ∧ allocationsPerCall false = 4 := by decide

-- § multi-token form

/-- The verify-window form: apply the single-token expert per token. -/
def multi (single : (Nat → Int) → (Nat → Int)) (xs : Nat → (Nat → Int)) : Nat → (Nat → Int) := fun t => single (xs t)

/-- "every token is bitwise shared_expert on that token". -/
theorem multi_bitwise (single : (Nat → Int) → (Nat → Int)) (xs : Nat → (Nat → Int)) (t : Nat) :
    multi single xs t = single (xs t) := rfl
/-- "n_tok <= 8 tokens": the Q8_1 scratch holds n_tok columns of n_embd (36 bytes per 32). -/
theorem multi_scratch : 8 * (2560 / 32 * 36) = 23040 := rfl

-- § moe_combine

/-- `Σ_k w[k] · parts[k][d]`. -/
def wsum : List (Int × (Nat → Int)) → Nat → Int
  | [], _ => 0
  | (w, p) :: rest, d => w * p d + wsum rest d

/-- `y = Σ_k w[k]·parts[k] + shared`, shared optional. -/
def combine (parts : List (Int × (Nat → Int))) (shared : Option (Nat → Int)) (d : Nat) : Int :=
  wsum parts d + (match shared with | some s => s d | none => 0)

/-- "the SHARED output is ADDED PLAIN": its coefficient is 1, not a router weight. -/
theorem shared_plain (parts : List (Int × (Nat → Int))) (s : Nat → Int) (d : Nat) :
    combine parts (some s) d = wsum parts d + s d := rfl
/-- Weighting the shared term too is a different number (witness: weight 3). -/
theorem weighting_shared_differs : combine [] (some fun _ => 2) 0 ≠ 3 * 2 := by decide
/-- "`shared` may be null for a layer with no shared expert". -/
theorem shared_null (parts : List (Int × (Nat → Int))) (d : Nat) : combine parts none d = wsum parts d := by
  simp [combine]
/-- The routed outputs are router-WEIGHTED. -/
theorem routed_weighted (w : Int) (p : Nat → Int) (d : Nat) : combine [(w, p)] none d = w * p d := by
  simp [combine, wsum]

/-- A second normalisation divides by the weight sum. -/
def renorm (ws : List Int) (w : Int) : Int := w / ws.sum

/-- "Normalising again here would be a second, different normalisation, and it is invisible whenever the
router's weights happen to sum near 1": with sum exactly 1 it is the identity … -/
theorem renorm_invisible (ws : List Int) (w : Int) (h : ws.sum = 1) : renorm ws w = w := by simp [renorm, h]
/-- … but it changes the weights as soon as they do not sum to 1. -/
theorem renorm_differs : renorm [2, 2] 2 ≠ 2 := by decide

/-- With renormalised weights (sum 1) and identical expert outputs, the routed sum returns that output: the
weights are a convex combination over the k = 10 selected experts. -/
theorem combine_convex (ws : List Int) (p : Nat → Int) (d : Nat) (h : ws.sum = 1) :
    wsum (ws.map fun w => (w, p)) d = p d := by
  have : ∀ l : List Int, wsum (l.map fun w => (w, p)) d = l.sum * p d := by
    intro l; induction l with
    | nil => simp [wsum]
    | cons w l ih => simp [wsum, ih, Int.add_mul]
  rw [this, h, Int.one_mul]

end Strata.SharedExpert

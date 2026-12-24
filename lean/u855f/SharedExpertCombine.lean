/-!
# SharedExpertCombine
Port of include/ref/kernels/shared_expert.hpp — shared expert (SwiGLU + sigmoid scalar),
per-weight activation contract, native BF16 options, multi-token form, moe_combine.
-/
set_option linter.unusedVariables false

namespace ShExpCombine

-- Shared expert: out = down(silu(gate) * up) * sigmoid(gin).
def shExp (silu sig : Int → Int) (dn : Int → Int) (gP uP gin : Int) : Int :=
  dn (silu gP * uP) * sig gin

-- SiLU is applied to gate, not up.
theorem siluOnGate : shExp (fun x => x * x) (fun _ => 1) id 2 3 0 ≠
    shExp (fun x => x * x) (fun _ => 1) id 3 2 0 := by native_decide
-- One scalar per token.
theorem scalarPerTok (silu sig dn : Int → Int) (a b a' b' gin : Int) :
    shExp silu sig dn a b gin = dn (silu a * b) * sig gin ∧
    shExp silu sig dn a' b' gin = dn (silu a' * b') * sig gin := ⟨rfl, rfl⟩
-- n_ff = 640: 20 Q8_0 blocks of 32.
theorem ff640 : 640 / 32 = 20 ∧ 640 % 32 = 0 := by native_decide

-- Two quantized activation images.
inductive ActImg | q80 | q8k deriving DecidableEq

-- Per-weight selection from act_kind.
def pickImg (ak : Nat) : ActImg := if ak = 1 then .q8k else .q80

-- Q8_K needs n_in % 256 = 0.
def q8kOk (nIn : Nat) : Bool := decide (nIn % 256 = 0)

-- 640 makes Q8_K impossible; 2560 is fine.
theorem downNoQ8k : q8kOk 640 = false ∧ q8kOk 2560 = true := by native_decide
-- ffn_down_shexp is Q8_0.
theorem downIsQ80 : pickImg 0 = .q80 := by rfl
-- K-quant weights use Q8_K.
theorem kqQ8k : pickImg 1 = .q8k := by rfl
-- Only two images.
theorem onlyTwoImgs (a : ActImg) : a = .q80 ∨ a = .q8k := by cases a <;> simp

-- Native projection path.
inductive ProjMode | nat | can deriving DecidableEq

-- Path selection per projection.
def pickPath (sup : Nat → Bool) (ty : Int) (hasData : Bool) : ProjMode :=
  if hasData && (decide (0 ≤ ty) && sup ty.toNat) then .nat else .can

-- Absent falls back.
theorem absentFb (sup : Nat → Bool) (ty : Int) : pickPath sup ty false = .can := by simp [pickPath]
-- Unsupported falls back.
theorem unsupFb (sup : Nat → Bool) : pickPath sup (-1) true = .can := by simp [pickPath]
-- Independent per projection.
theorem indep (sup : Nat → Bool) (t1 t2 : Int) (d1 d2 : Bool) :
    (pickPath sup t1 d1, pickPath sup t2 d2).1 = pickPath sup t1 d1 := by rfl

-- Any native ⟹ FP32 SwiGLU.
def fp32Swiglu (g u d : ProjMode) : Bool := g == .nat || u == .nat || d == .nat

theorem oneNatFp32 : fp32Swiglu .can .can .nat = true := by rfl
theorem noNatCan : fp32Swiglu .can .can .can = false := by rfl

-- Native BF16 flag.
structure Opts where
  natBf16 : Bool := false

theorem natBf16Def : ({} : Opts).natBf16 = false := by rfl

-- x_f32 needed for native BF16 gate or native gate/up.
def wantF32 (o : Opts) (g u : ProjMode) : Bool := o.natBf16 || g == .nat || u == .nat

-- Down alone doesn't need x_f32.
theorem downAloneNoF32 : wantF32 {} .can .can = false := by rfl
-- BF16 gate needs it.
theorem bf16GateF32 : wantF32 { natBf16 := true } .can .can = true := by rfl
-- Call validity.
def validCall (o : Opts) (g u : ProjMode) (hasF32 : Bool) : Bool := !wantF32 o g u || hasF32
theorem missingF32Bad : validCall {} .nat .can false = false := by rfl

-- Zero allocations per call (P2.T10).
def allocCount : Bool → Nat
  | true => 0
  | false => 4
theorem zeroAlloc : allocCount true = 0 ∧ allocCount false = 4 := by native_decide

-- Multi-token: per-token application.
def multiTok (single : (Nat → Int) → (Nat → Int)) (xs : Nat → (Nat → Int)) (t : Nat) : Nat → Int :=
  single (xs t)

theorem multiBitwise (single : (Nat → Int) → (Nat → Int)) (xs : Nat → (Nat → Int)) (t : Nat) :
    multiTok single xs t = single (xs t) := by rfl
-- Multi scratch: 8 tokens × (2560/32) × 36 bytes.
theorem multiScratchSz : 8 * (2560 / 32 * 36) = 23040 := by rfl

-- moe_combine: Σ_k w[k] * parts[k][d].
def wSum : List (Int × (Nat → Int)) → Nat → Int
  | [], _ => 0
  | (w, p) :: rest, d => w * p d + wSum rest d

-- y = Σ_k w[k]*parts[k] + shared (optional).
def moeCombine (parts : List (Int × (Nat → Int))) (sh : Option (Nat → Int)) (d : Nat) : Int :=
  wSum parts d + (match sh with | some s => s d | none => 0)

-- Shared added plain (coefficient 1).
theorem sharedPlain (parts : List (Int × (Nat → Int))) (s : Nat → Int) (d : Nat) :
    moeCombine parts (some s) d = wSum parts d + s d := by rfl
-- Weighting shared is different.
theorem weightingSharedDiff : moeCombine [] (some fun _ => 2) 0 ≠ 3 * 2 := by native_decide
-- Null shared is passthrough.
theorem sharedNull (parts : List (Int × (Nat → Int))) (d : Nat) :
    moeCombine parts none d = wSum parts d := by simp [moeCombine]
-- Routed outputs are weighted.
theorem routedWeighted (w : Int) (p : Nat → Int) (d : Nat) :
    moeCombine [(w, p)] none d = w * p d := by simp [moeCombine, wSum]

-- Renorm divides by weight sum.
def reNorm (ws : List Int) (w : Int) : Int :=
  let total := ws.sum; w / total

-- With sum=1 it's the identity.
theorem renormId (ws : List Int) (w : Int) (h : ws.sum = 1) : reNorm ws w = w := by
  simp [reNorm, h]
-- With sum≠1 it differs.
theorem renormDiff : reNorm [2, 2] 2 ≠ 2 := by native_decide

-- Convex combination with renormalised weights.
theorem combineConvex (ws : List Int) (p : Nat → Int) (d : Nat) (h : ws.sum = 1) :
    wSum (ws.map fun w => (w, p)) d = p d := by
  have : ∀ l : List Int, wSum (l.map fun w => (w, p)) d = l.sum * p d := by
    intro l; induction l with
    | nil => simp [wSum]
    | cons w l ih => simp [wSum, ih, Int.add_mul]
  rw [this, h, Int.one_mul]

end ShExpCombine

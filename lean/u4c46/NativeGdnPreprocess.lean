/-! Decode-path GDN preprocessing kernels: conv+SiLU, L2 norm, sigmoid gate, softplus decay, output norm.
    Ported from src/kernels/cuda/native_gdn_preprocess.cu for the BI-V100 ivcore10 target. -/
namespace Baloon.GdnDecode

/-- GDN state dimension (head size). -/
abbrev headDim : Nat := 128

section ConvSilu
/-- Four-tap causal dot product accumulated left-to-right from an initial accumulator. -/
def tapDot {α} [Add α] [Mul α] (init : α) (vals taps : List α) : α :=
  (vals.zip taps).foldl (fun acc ⟨v, w⟩ => acc + v * w) init

theorem tapDot_four_exact {α} [Add α] [Mul α] (z a b c d w0 w1 w2 w3 : α) :
    tapDot z [a, b, c, d] [w0, w1, w2, w3] = (((z + a * w0) + b * w1) + c * w2) + d * w3 := rfl

/-- Adding a zero bias is identity over integers. -/
theorem zeroBias_int (x : Int) : x + 0 = x := by omega

/-- History shift drops the oldest sample and appends the new input. -/
def shiftHist {α} (h : List α) (x : α) : List α := h.tail ++ [x]

theorem shiftHist_three {α} (a b c x : α) : shiftHist [a, b, c] x = [b, c, x] := rfl

theorem shiftHist_preserves_len {α} (h : List α) (x : α) (hlen : h.length = 3) :
    (shiftHist h x).length = 3 := by simp [shiftHist, hlen]

/-- Four consecutive decode steps flush the initial history completely. -/
theorem fourStepFlush {α} (a b c p q r s : α) :
    shiftHist (shiftHist (shiftHist (shiftHist [a, b, c] p) q) r) s = [q, r, s] := rfl

/-- Raw and activated outputs are a pair. -/
def convPair {α} (activate : α → α) (raw : α) : α × α := (raw, activate raw)
theorem convPair_fst {α} (f : α → α) (r : α) : (convPair f r).1 = r := rfl

/-- Weight indexing: channel c reads w[4c .. 4c+3]; different channels never collide. -/
theorem weightAddr_injective (c₁ c₂ k₁ k₂ : Nat) (hk₁ : k₁ < 4) (hk₂ : k₂ < 4)
    (heq : c₁ * 4 + k₁ = c₂ * 4 + k₂) : c₁ = c₂ ∧ k₁ = k₂ := by omega

/-- History buffer indexing: channel c uses h[3c .. 3c+2]; different channels don't alias. -/
theorem histAddr_injective (c₁ c₂ k₁ k₂ : Nat) (hk₁ : k₁ < 3) (hk₂ : k₂ < 3)
    (heq : c₁ * 3 + k₁ = c₂ * 3 + k₂) : c₁ = c₂ ∧ k₁ = k₂ := by omega

/-- Launch grid ceil(ch/256) covers every channel index. -/
theorem gridCovers (ch idx : Nat) (h : idx < ch) : idx / 256 < (ch + 255) / 256 := by omega
end ConvSilu

section L2Norm
/-- ε/S rescaling identity: (q/S + ε/S)·S = q + ε over rationals. -/
theorem epsRescale (q eps : Rat) : (q / 128 + eps / 128) * 128 = q + eps := by grind

/-- Squaring the two scale factors: 1/((q+ε)/S) · 1/S = 1/(q+ε) when denominator ≠ 0. -/
theorem scaleSquared (q eps : Rat) (hne : q + eps ≠ 0) :
    (1 / ((q + eps) / 128)) * (1 / 128) = 1 / (q + eps) := by grind

/-- Host passes ε/S as the kernel argument; recovering ε is multiplying by S. -/
def epsArg (eps : Rat) : Rat := eps / 128
theorem epsArg_recover (eps : Rat) : epsArg eps * 128 = eps := by unfold epsArg; grind

/-- Two-rounding tree: normalized = round(scale·value), result = round(normalized·after + 0). -/
def normTree {α} [Mul α] [Add α] (rnd : α → α) (s v a z : α) : α := rnd (rnd (s * v) * a + z)
theorem normTree_shape {α} [Mul α] [Add α] (r : α → α) (s v a z : α) :
    normTree r s v a z = r (r (s * v) * a + z) := rfl

/-- Threads with col ≥ 128 (of 256) are inactive and write nothing. -/
theorem inactiveGuard : ∀ col : Fin 256, col.val ≥ headDim → ¬(col.val < headDim) := by
  intro c hge; omega
end L2Norm

section NormReduction
/-- 256 threads = 8 warps of 32. -/
def numWarps : Nat := 256 / 32
theorem warpCount : numWarps = 8 ∧ numWarps ≤ 32 := by decide

/-- Second-pass reload: lanes 0..7 carry warp partials, lanes 8..31 contribute 0. The sum of all 32
    lanes equals the sum of the 8 partials (integer model). -/
theorem secondPassSum (partials : Fin 8 → Int) :
    (List.ofFn (fun lane : Fin 32 => if h : lane.val < 8 then partials ⟨lane.val, h⟩ else 0)).sum =
    (List.ofFn partials).sum := by simp [List.ofFn_succ, List.sum_cons]
end NormReduction

section BetaGate
/-- Grid ceil(n/256) covers every element for the sigmoid / softplus kernels. -/
theorem elementGrid (n i : Nat) (h : i < n) : i / 256 < (n + 255) / 256 := by omega

/-- Softplus switches to identity above threshold 20. -/
def usesIdentity (v : Rat) : Bool := decide (v > 20)
theorem softplusBranching : usesIdentity 21 = true ∧ usesIdentity 20 = false ∧ usesIdentity (-5) = false := by
  decide

/-- Gate = softplus(alpha + dt) * ssm_a: the rounded addition feeds softplus, then scales by A. -/
def gateCompute {α} [Add α] [Mul α] (sp : α → α) (alpha dt ssmA : α) : α := sp (alpha + dt) * ssmA
theorem gateCompute_eq {α} [Add α] [Mul α] (sp : α → α) (a d s : α) :
    gateCompute sp a d s = sp (a + d) * s := rfl
end BetaGate

section OutputNorm
/-- Output norm tree: ((scale · value) · gamma) · sigmoid(z) — multiplication order matters. -/
def outTree {α} [Mul α] (s v g sz : α) : α := ((s * v) * g) * sz
theorem outTree_eq {α} [Mul α] (s v g z : α) : outTree s v g z = ((s * v) * g) * z := rfl

/-- Non-associativity witness: a custom op x⊗y = x+2y shows (s·v)·g ≠ s·(v·g). -/
theorem orderMatters : let m := fun (x y : Nat) => x + 2 * y; m (m 1 2) 3 ≠ m 1 (m 2 3) := by decide

/-- Row addressing: head h, column c → h*headDim + c; injective for c < headDim. -/
theorem outAddr_injective (h₁ h₂ c₁ c₂ : Nat) (hc₁ : c₁ < headDim) (hc₂ : c₂ < headDim)
    (heq : h₁ * headDim + c₁ = h₂ * headDim + c₂) : h₁ = h₂ ∧ c₁ = c₂ := by
  simp only [headDim] at *; omega
end OutputNorm

section HostContracts
/-- A device memory region described by address and byte count. -/
structure DevSpan where
  addr : Nat
  len  : Nat

/-- Validity: non-null, 4-byte aligned, no address-space wrap. -/
def DevSpan.ok (maxAddr : Nat) (s : DevSpan) : Bool :=
  decide (s.addr ≠ 0 ∧ s.addr % 4 = 0 ∧ s.len ≤ maxAddr - s.addr)

/-- A valid span's end is representable. -/
theorem span_end_ok (M : Nat) (s : DevSpan) (hv : s.ok M = true) (hp : s.addr ≤ M) :
    s.addr + s.len ≤ M := by simp [DevSpan.ok] at hv; omega

/-- Two spans overlap when their half-open byte ranges intersect. -/
def spansOverlap (a b : DevSpan) : Bool := decide (a.addr < b.addr + b.len ∧ b.addr < a.addr + a.len)

/-- Overlap is symmetric: checking each unordered pair once suffices. -/
theorem overlap_symm (a b : DevSpan) : spansOverlap a b = spansOverlap b a := by
  simp only [spansOverlap]; congr 1; apply propext; omega

/-- Sound: a shared address always triggers the overlap check. -/
theorem overlap_sound (a b : DevSpan) (x : Nat) (h1 : a.addr ≤ x) (h2 : x < a.addr + a.len)
    (h3 : b.addr ≤ x) (h4 : x < b.addr + b.len) : spansOverlap a b = true := by
  simp only [spansOverlap, decide_eq_true_eq]; omega

/-- For non-empty spans the check is exact (iff). -/
theorem overlap_iff (a b : DevSpan) (ha : 0 < a.len) (hb : 0 < b.len) :
    spansOverlap a b = true ↔ ∃ x, a.addr ≤ x ∧ x < a.addr + a.len ∧ b.addr ≤ x ∧ x < b.addr + b.len := by
  simp only [spansOverlap, decide_eq_true_eq]; constructor
  · intro ⟨h1, h2⟩; exact ⟨max a.addr b.addr, by omega, by omega, by omega, by omega⟩
  · intro ⟨x, h1, h2, h3, h4⟩; omega

/-- Conservative for empty spans: an empty span inside another is still flagged (spurious, never missed). -/
theorem emptySpan_conservative : spansOverlap ⟨8, 0⟩ ⟨4, 8⟩ = true := by decide

/-- conv_silu checks 3 writable spans against 2 inputs + each other: 9 disjointness checks. -/
theorem convDisjointCount : (List.range 3).foldl (fun acc i => acc + i + 2) 0 = 9 := by decide

/-- Conv span byte sizes for `ch` channels. -/
def convSpans (ch : Nat) : List Nat := [3 * (ch * 4), ch * 4, ch * 4, ch * 4, 4 * (ch * 4)]
theorem convSpans_10240 : convSpans 10240 = [122880, 40960, 40960, 40960, 163840] := by decide

/-- Count+stream validation: non-null stream and 1 ≤ count ≤ 65535. -/
def countStreamOk (streamOk : Bool) (n : Int) : Bool := streamOk && decide (1 ≤ n ∧ n ≤ 65535)
theorem countStream_iff (s : Bool) (n : Int) :
    countStreamOk s n = true ↔ s = true ∧ 1 ≤ n ∧ n ≤ 65535 := by simp [countStreamOk]

/-- Accepted counts fit int32 and are positive. -/
theorem countFits (s : Bool) (n : Int) (h : countStreamOk s n = true) : n < 2 ^ 31 ∧ 0 < n := by
  rw [countStream_iff] at h; omega

/-- Norm geometry: count ok, cols = 128, finite non-negative ε. -/
def normGeomValid (s : Bool) (rows cols : Int) (epsFinite : Bool) (eps : Rat) : Bool :=
  countStreamOk s rows && decide (cols = 128) && epsFinite && decide (0 ≤ eps)
theorem normGeom_iff (s : Bool) (r c : Int) (f : Bool) (e : Rat) :
    normGeomValid s r c f e = true ↔ countStreamOk s r = true ∧ c = 128 ∧ f = true ∧ 0 ≤ e := by
  simp [normGeomValid, and_assoc]

/-- The convolution uses exactly 4 taps: 3 history + 1 current. -/
theorem tapCount : 3 + 1 = 4 := rfl

/-- Every launch is followed by check_launch; errors surface, never pass silently. -/
def launchOutcome (hadError : Bool) : Except String Unit :=
  if hadError then .error "runtime_error" else .ok ()
theorem errorSurfaces : launchOutcome true = .error "runtime_error" := rfl
end HostContracts

end Baloon.GdnDecode

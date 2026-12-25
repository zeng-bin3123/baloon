/-! Batched prefill kernels for the Qwen3.5-MoE layer: hyper-connection norm/mix/write,
    GDN gates/conv/recurrence, MoE routing/blob/SwiGLU, QSA helpers, KV append.
    Formalizes src/prefill/kernels.cu semantics. -/
namespace Baloon.PrefillGpu

section Geometry
abbrev W  : Nat := 2560   -- model width
abbrev NC : Nat := 4      -- hyper-connection copies
abbrev WC : Nat := W * NC -- residual dimension
abbrev LR : Nat := 320    -- low-rank width
abbrev HD : Nat := 128    -- head size
abbrev QK : Nat := 16     -- q/k heads
abbrev VH : Nat := 48     -- v heads
abbrev CC : Nat := 10240  -- conv channels
abbrev SG : Nat := 4      -- state row groups
abbrev SGR : Nat := HD / SG -- rows per group

macro "geom" : tactic =>
  `(tactic| ((try simp only [W, NC, WC, LR, HD, QK, VH, CC, SG, SGR] at *) <;> omega))

theorem wc_value : WC = 10240 := by decide
theorem cc_split : CC = QK * HD + QK * HD + VH * HD := by decide
theorem gqa : VH % QK = 0 ∧ VH / QK = 3 := by decide
theorem qhValid : ∀ h : Fin VH, h.val % QK < QK := by decide
theorem lrTimesEight : LR * 8 = W := by decide
end Geometry

section Bf16
def bfRound (u : Nat) : Nat := let lo := u % 65536; let hi := u / 65536; (u + 32767 + hi % 2) / 65536

theorem bf16_truncates (hi lo : Nat) (hlo : lo < 0x8000) : bfRound (65536 * hi + lo) = hi := by
  unfold bfRound; geom

theorem bf16_roundsUp (hi lo : Nat) (h1 : 0x8000 < lo) (h2 : lo < 65536) :
    bfRound (65536 * hi + lo) = hi + 1 := by unfold bfRound; geom

theorem bf16_tiesToEven (hi : Nat) :
    bfRound (65536 * hi + 0x8000) = if hi % 2 = 0 then hi else hi + 1 := by
  unfold bfRound; split <;> geom

theorem bf16_tieIsEven (hi : Nat) : bfRound (65536 * hi + 0x8000) % 2 = 0 := by
  rw [bf16_tiesToEven]; split <;> geom
end Bf16

section LaunchGrid
def gridBlocks (n t : Nat) : Nat := let padded := n + t - 1; padded / t

theorem gridBlocks_covers (n t : Nat) (ht : 0 < t) :
    n ≤ gridBlocks n t * t ∧ gridBlocks n t * t < n + t := by
  unfold gridBlocks; constructor
  · have := Nat.div_add_mod (n + t - 1) t; have := Nat.mod_lt (n + t - 1) ht
    rw [Nat.mul_comm]; geom
  · have := Nat.div_mul_le_self (n + t - 1) t; geom

def warpCount (blockDim : Nat) : Nat := (blockDim + 31) / 32

theorem warpsFit (bd : Nat) (h : bd ≤ 1024) : warpCount bd ≤ 32 := by unfold warpCount; geom
theorem warps256 : warpCount 256 = 8 := by decide

def launchesClean (errs : List Bool) : Bool := errs.all (· == false)
theorem launchesClean_iff (es : List Bool) : launchesClean es = true ↔ ∀ e ∈ es, e = false := by simp [launchesClean]
end LaunchGrid

section HyperConnection
theorem grNorm_row (row : Nat) : row = (row / NC) * NC + row % NC ∧ row % NC < NC := by
  constructor <;> geom

theorem grNorm_addr (r₁ r₂ d₁ d₂ : Nat) (h₁ : d₁ < W) (h₂ : d₂ < W)
    (heq : r₁ * W + d₁ = r₂ * W + d₂) : r₁ = r₂ ∧ d₁ = d₂ := by geom

theorem grSilu_count (T : Nat) : T * LR = T * 320 := by unfold LR; rfl

theorem grMix_idx (t c d : Nat) (hc : c < NC) (hd : d < W) :
    t * WC + c * W + d < (t + 1) * WC ∧ t * WC ≤ t * WC + c * W + d ∧ (t * WC + c * W + d) % W = d := by
  geom

theorem grMix_unique (t d c₁ c₂ : Nat) (h₁ : c₁ < NC) (h₂ : c₂ < NC)
    (heq : t * WC + c₁ * W + d = t * WC + c₂ * W + d) : c₁ = c₂ := by geom

theorem grWrite_decomp (i : Nat) :
    i = (i / WC) * WC + ((i % WC) / W) * W + i % W ∧ (i % WC) / W < NC ∧ i % W < W := by geom

theorem grWrite_modEquiv (i : Nat) : i % W = (i % WC) % W := by geom

theorem grWrite_srcBound (i : Nat) : (i / WC) * W + i % W < (i / WC + 1) * W := by geom

theorem grBroadcast_copies (t d c₁ c₂ : Nat) (h₁ : c₁ < NC) (h₂ : c₂ < NC) (hd : d < W) :
    (t * WC + c₁ * W + d) / WC = (t * WC + c₂ * W + d) / WC ∧
    (t * WC + c₁ * W + d) % W = (t * WC + c₂ * W + d) % W := by geom
end HyperConnection

section GdnKernels
theorem gdnAb_layout (t h : Nat) (hh : h < VH) :
    t * (2 * VH) + h < t * (2 * VH) + VH + h ∧ t * (2 * VH) + VH + h < (t + 1) * (2 * VH) := by geom

def spAbove (v : Int) : Bool := decide (20 < v)
theorem spThreshold : spAbove 21 = true ∧ spAbove 20 = false := by decide

def cStep {α} (st : α × α × α) (x : α) : α × α × α := (st.2.1, st.2.2, x)
def convChunk {α} (h : α × α × α) (xs : List α) : α × α × α := xs.foldl cStep h

theorem convLast3 {α} (h : α × α × α) (xs : List α) (a b c : α) :
    convChunk h (xs ++ [a, b, c]) = (a, b, c) := by simp [convChunk, List.foldl_append, cStep]

theorem convSingle {α} (h : α × α × α) (x : α) : convChunk h [x] = (h.2.1, h.2.2, x) := rfl

theorem convWindow {α} (h₀ h₁ h₂ : α) (xs : List α) (x : α) :
    convChunk (h₀, h₁, h₂) (xs ++ [x]) = ((convChunk (h₀, h₁, h₂) xs).2.1, (convChunk (h₀, h₁, h₂) xs).2.2, x) := by
  simp [convChunk, List.foldl_append, cStep]

theorem convLaunchGrid : CC / 128 = 80 ∧ CC % 128 = 0 := by decide
theorem l2Grid : 2 * QK = 32 ∧ HD / 32 = 4 := by decide

theorem l2Region (head col : Nat) (hh : head < 2 * QK) (hc : col < HD) :
    head * HD + col < 2 * QK * HD := by geom
end GdnKernels

section Recurrence
theorem recGeom : SGR = 32 ∧ SG * SGR = HD ∧ HD * SG = 512 := by decide

def stateRow (rg r : Nat) : Nat := rg * SGR + r
theorem recPartition (row : Nat) (h : row < HD) :
    stateRow (row / SGR) (row % SGR) = row ∧ row / SGR < SG ∧ row % SGR < SGR := by
  unfold stateRow; geom

theorem recStateAddr (rg r head col : Nat) :
    ((rg * SGR + r) * VH + head) * HD + col = ((rg * SGR) * VH + head) * HD + col + r * (VH * HD) := by grind

theorem recStateInjective (r₁ r₂ h₁ h₂ c₁ c₂ : Nat) (hh₁ : h₁ < VH) (hh₂ : h₂ < VH)
    (hc₁ : c₁ < HD) (hc₂ : c₂ < HD) (heq : (r₁ * VH + h₁) * HD + c₁ = (r₂ * VH + h₂) * HD + c₂) :
    r₁ = r₂ ∧ h₁ = h₂ ∧ c₁ = c₂ := by geom

theorem recGroupSum (a b c d : List Int) : (a ++ b ++ c ++ d).sum = a.sum + b.sum + c.sum + d.sum := by
  simp only [List.sum_append]

def stateUpdate (gate state key delta : Int) : Int := gate * state + key * delta
theorem deltaExpansion (g s k v kv beta : Int) :
    stateUpdate g s k ((v - g * kv) * beta) = g * s + k * (v - g * kv) * beta := by unfold stateUpdate; grind
theorem deltaZeroBeta (g s k v kv : Int) : stateUpdate g s k ((v - g * kv) * 0) = g * s := by
  unfold stateUpdate; grind

theorem recScaleDim : HD = 2 * 8 * 8 := by decide
theorem recWsumSlots : HD * SG / 32 = 16 ∧ HD / 32 = 4 := by decide

theorem recOutInjective (t h₁ h₂ c₁ c₂ : Nat) (hh₁ : h₁ < VH) (hh₂ : h₂ < VH)
    (hc₁ : c₁ < HD) (hc₂ : c₂ < HD) (heq : t * VH * HD + h₁ * HD + c₁ = t * VH * HD + h₂ * HD + c₂) :
    h₁ = h₂ ∧ c₁ = c₂ := by geom
end Recurrence

section MoeRouting
theorem routeOwnership : ∀ l : Fin 32, ∀ i : Fin 16, let e := l.val + 32 * i.val; e / 32 = i.val ∧
    (l.val + i.val * 32) / 32 = i.val ∧ (l.val + i.val * 32) % 32 = l.val ∧ l.val + i.val * 32 < 512 := by
  decide

theorem routeGrid (T t : Nat) (ht : t < T) : t / 8 < (T + 7) / 8 ∧ t % 8 < 256 / 32 := by geom

def isBetter (a b : Int × Nat) : Bool := a.1 < b.1 || (a.1 == b.1 && b.2 < a.2)
def winner (a b : Int × Nat) : Int × Nat := if isBetter a b then b else a

theorem winner_comm (a b : Int × Nat) (h : a.2 ≠ b.2) : winner a b = winner b a := by
  obtain ⟨x, i⟩ := a; obtain ⟨y, j⟩ := b; simp only at h
  simp only [winner, isBetter, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  repeat' split
  all_goals first | rfl | (exfalso; omega) | (simp only [Prod.mk.injEq]; omega)

theorem winner_assoc (a b c : Int × Nat) : winner (winner a b) c = winner a (winner b c) := by
  obtain ⟨x, i⟩ := a; obtain ⟨y, j⟩ := b; obtain ⟨z, k⟩ := c
  simp only [winner, isBetter, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  repeat' split
  all_goals first | rfl | (exfalso; omega) | (simp only [Prod.mk.injEq]; omega)

theorem winner_isInput (a b : Int × Nat) : winner a b = a ∨ winner a b = b := by
  unfold winner; split <;> simp

theorem tenRanksInWarp : ∀ r : Fin 10, r.val < 32 := by intro r; exact Nat.lt_of_lt_of_le r.isLt (by omega)
theorem normFloorIdentity : 6103515625 * (2 ^ 14) = 10 ^ 14 := by norm_num

theorem mapDivSum (ws : List Rat) (c : Rat) : (ws.map (· / c)).sum = ws.sum / c := by
  induction ws with
  | nil => simp
  | cons w ws ih => simp only [List.map_cons, List.sum_cons, ih]; grind

theorem normalizedSum (ws : List Rat) (hs : ws.sum ≠ 0) : (ws.map (· / ws.sum)).sum = 1 := by
  rw [mapDivSum]; grind
end MoeRouting

section ExpertBlob
abbrev DCOFF : Nat := 1280 * 640
abbrev GUSCOFF : Nat := DCOFF + 2560 * 160
abbrev DSCOFF : Nat := GUSCOFF + 1280 * 40 * 2

theorem blobLayout : DCOFF = 819200 ∧ GUSCOFF = 1228800 ∧ DSCOFF = 1331200 ∧ DSCOFF + 2560 * 10 * 2 = 1382400 := by
  decide

theorem guGeom : 640 * 4 = 2560 ∧ 2560 / 64 = 40 := by omega
theorem downGeom : 160 * 4 = 640 ∧ 640 / 64 = 10 := by omega

theorem guScaleBound : ∀ b : Fin 640, b.val * 4 / 64 < 40 := by intro b; exact Nat.div_lt_of_lt_mul (by omega)
theorem downScaleBound : ∀ b : Fin 160, b.val * 4 / 64 < 10 := by intro b; exact Nat.div_lt_of_lt_mul (by omega)

theorem blobThreads (i : Nat) (h : i < 1280 * 640 + 2560 * 160) :
    (i < 1280 * 640 → i / 640 < 1280) ∧ (1280 * 640 ≤ i → (i - 1280 * 640) / 160 < 2560) := by geom

theorem codeRange : ∀ c : Fin 256, ∀ k : Fin 4,
    -1 ≤ (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ∧
    (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ≤ 2 := by
  intro c k; have : (c.val >>> (2 * k.val)) &&& 3 ≤ 3 := Nat.and_le_right; omega

theorem scaleLE (lo hi : Nat) (hlo : lo < 256) : lo ||| (hi <<< 8) = lo + 256 * hi := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.shiftLeft_eq, Nat.testBit_or, show lo + 256 * hi = 2 ^ 8 * hi + lo by geom,
    show hi * 2 ^ 8 = 2 ^ 8 * hi + 0 by geom, Nat.testBit_two_pow_mul_add _ (show lo < 2^8 from hlo),
    Nat.testBit_two_pow_mul_add _ (by decide)]
  split
  · simp
  · rename_i hi8
    have : lo < 2 ^ i := Nat.lt_of_lt_of_le hlo (show 2^8 ≤ 2^i from Nat.pow_le_pow_right (by decide) (by geom))
    simp [Nat.testBit_lt_two_pow this]
end ExpertBlob

section SwiGluGather
theorem swigluIdx (r k : Nat) (hk : k < 640) :
    r * 1280 + 2 * k + 1 < (r + 1) * 1280 ∧ r * 1280 ≤ r * 1280 + 2 * k := by geom

theorem gatherVecWidth : 16 / 2 = 8 := by decide
theorem gatherBound (s per j : Nat) (hj : j < per) : s * per + j < (s + 1) * per := by rw [Nat.succ_mul]; geom

def moeCombination (ws ds : List Int) (shared sig : Int) : Int :=
  (ws.zipWith (fun w d => w * d) ds).sum + shared * sig
theorem moeCombination_noShared (ws ds : List Int) :
    moeCombination ws ds 0 0 = (ws.zipWith (fun w d => w * d) ds).sum := by simp [moeCombination]
theorem moeSlotBound (slot d : Nat) (hd : d < W) : slot * W + d < (slot + 1) * W := by geom
end SwiGluGather

section AttnHelpers
theorem ropePairBounds : ∀ p : Fin 32, p.val + 32 < 64 ∧ p.val < 32 ∧ (∀ q : Fin 32, p.val + 32 ≠ q.val) := by
  intro p; refine ⟨by omega, by omega, fun q => by omega⟩

def rotatePair (a b c s : Int) : Int × Int := (a * c - b * s, b * c + a * s)
theorem ropeNormPreserving (a b c s : Int) :
    (rotatePair a b c s).1 * (rotatePair a b c s).1 + (rotatePair a b c s).2 * (rotatePair a b c s).2 =
    (a * a + b * b) * (c * c + s * s) := by simp only [rotatePair]; grind

theorem ropeExpBound : ∀ p : Fin 32, 2 * p.val < 64 := by intro p; omega

theorem ropeRowSplit (row heads : Nat) (hh : 0 < heads) :
    row = (row / heads) * heads + row % heads ∧ row % heads < heads :=
  by exact ⟨by rw [Nat.mul_comm (row / heads)]; exact (Nat.div_add_mod row heads).symm, Nat.mod_lt row hh⟩

theorem splitQIdx (t h d : Nat) (hh : h < 24) (hd : d < 256) :
    t * 24 * 512 + h * 512 + d < t * 24 * 512 + h * 512 + 256 + d ∧
    t * 24 * 512 + h * 512 + 256 + d < t * 24 * 512 + (h + 1) * 512 := by geom

theorem splitQDecomp (i : Nat) :
    i = (i / (24 * 256)) * (24 * 256) + ((i / 256) % 24) * 256 + i % 256 ∧ (i / 256) % 24 < 24 := by geom

def rmsScale (r : List Int) (s : Int) (w : List Int) : List Int := List.zipWith (fun x y => s * x * y) r w
theorem rmsScale_len (r w : List Int) (s : Int) (h : r.length = w.length) :
    (rmsScale r s w).length = r.length := by simp [rmsScale, h]
end AttnHelpers

section KvAppend
def kvRowAddr (page kvh ps pos : Nat) : Nat := (2 * page + kvh) * ps + pos % ps

theorem kvRow_injective (p₁ p₂ k₁ k₂ ps s₁ s₂ : Nat) (hk₁ : k₁ < 2) (hk₂ : k₂ < 2) (hps : 0 < ps)
    (heq : kvRowAddr p₁ k₁ ps s₁ = kvRowAddr p₂ k₂ ps s₂) :
    p₁ = p₂ ∧ k₁ = k₂ ∧ s₁ % ps = s₂ % ps := by
  unfold kvRowAddr at heq
  have m₁ := Nat.mod_lt s₁ hps; have m₂ := Nat.mod_lt s₂ hps
  have e₁ : ((p₁ * 2 + k₁) * ps + s₁ % ps) / ps = p₁ * 2 + k₁ := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt m₁]; simp
  have e₂ : ((p₂ * 2 + k₂) * ps + s₂ % ps) / ps = p₂ * 2 + k₂ := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt m₂]; simp
  have hq : p₁ * 2 + k₁ = p₂ * 2 + k₂ := by rw [← e₁, ← e₂]; congr 1; linarith
  refine ⟨by geom, by geom, ?_⟩
  have hmul : (2 * p₁ + k₁) * ps = (2 * p₂ + k₂) * ps := by congr 1; linarith
  omega

theorem kvPositionDecomp (pos ps : Nat) : pos = ps * (pos / ps) + pos % ps := by
  exact (Nat.div_add_mod pos ps).symm

theorem kvGrid : ∀ z : Fin 8, ∀ x : Fin 64, (z.val / 2) * 64 + x.val < 256 ∧ z.val / 2 < 4 := by
  intro z x; constructor <;> omega

theorem kvDimInjective (g₁ g₂ x₁ x₂ : Nat) (h₁ : x₁ < 64) (h₂ : x₂ < 64)
    (heq : g₁ * 64 + x₁ = g₂ * 64 + x₂) : g₁ = g₂ ∧ x₁ = x₂ := by geom

theorem kvSrcBound (t kvh d : Nat) (hk : kvh < 2) (hd : d < 256) :
    t * 512 + kvh * 256 + d < (t + 1) * 512 := by geom

def kvClampCode (q : Int) : Int := if q ≤ -127 then -127 else if 127 ≤ q then 127 else q
theorem clampRange (q : Int) : -127 ≤ kvClampCode q ∧ kvClampCode q ≤ 127 := by
  unfold kvClampCode; split <;> (try split) <;> omega
theorem clampIdentity (q : Int) (h₁ : -127 ≤ q) (h₂ : q ≤ 127) : kvClampCode q = q := by
  unfold kvClampCode; split <;> (try split) <;> omega

theorem kvScaleBound (row g : Nat) (hg : g < 4) : row * 4 + g < (row + 1) * 4 := by geom

def kvStorageMode (hasPool : Bool) : String := if hasPool then "f16" else "int8"
theorem kvStoreModesExclusive : kvStorageMode true ≠ kvStorageMode false := by decide
theorem kvGroupWarps : 64 / 32 = 2 := by decide
end KvAppend

section GridStride
theorem gridStrideIdx (i stride : Nat) (hs : 0 < stride) :
    i = i % stride + stride * (i / stride) ∧ i % stride < stride :=
  by constructor; exact (Nat.mod_add_div i stride).symm; exact Nat.mod_lt i hs

theorem cappedGrid (n : Nat) (hn : 0 < n) :
    0 < (if (n + 255) / 256 < 4096 then (n + 255) / 256 else 4096) ∧
    (if (n + 255) / 256 < 4096 then (n + 255) / 256 else 4096) ≤ 4096 := by split <;> geom

def shouldLaunch (n : Int) : Bool := decide (0 < n)
theorem noLaunchIfEmpty (n : Int) (h : n ≤ 0) : shouldLaunch n = false := by simp [shouldLaunch]; omega
end GridStride

end Baloon.PrefillGpu

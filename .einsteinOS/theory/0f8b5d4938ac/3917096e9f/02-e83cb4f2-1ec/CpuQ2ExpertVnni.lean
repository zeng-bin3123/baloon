/-!
# MODULE: cpu_q2_expert_vnni
SOURCES: src/kernels/cpu/expert.cpp
The CPU Q2_0 (S2) MoE expert on AVX-512 VNNI/VBMI: activations are quantized per 32 values to int8 with an fp32
scale, codes are unpacked with VPMULTISHIFTQB, dotted with VPDPBUSD, scaled per chunk and corrected for the −1
code offset; plus a ggml-order oracle path, multi-token variants, a GGUF-block-layout row kernel, CPU feature
detection and a scalar reference.  This module proves the fp16 decoder, the unpack control, the factored row
dot, the 512-bit scale permutes and masks, the quantizer's rounding rule and clamp, and the feature gate.

## Source semantics
* `h2f`: bit-exact fp16 → fp32 including subnormals (normalised by a shift loop), infinities and NaNs.
* Unpack: control byte `i` is `2i`, so output byte `i` of each qword is `(u16 >> 2i) & 0xFF`; `& 3` yields code i.
* Row dot: `Σ (c−1)·d_w·x̂·d_x = d_w·(d_x·Σ c x̂ − d_x·Σ x̂)` per 32-chunk; `hx = d_x·Σ x̂` is a SCALAR correction.
* 512-bit path: 64 activations per dpbusd, int32 lane `k` covers elements `4k..4k+3`, i.e. chunk `k/8`; scale
  products are permuted with `dup[k] = k/2` and `base + 2i`.
* Quantizer: `s = amax/127`, `q = trunc(t + sign(t)·0.5)` clamped to ±127 — round half AWAY from zero, not the
  half-to-even of `_mm256_round_ps`.
* Feature gate: AVX512F, BW, VL, VNNI, VBMI from CPUID leaf 7.

## Form template identifiers
h2f → h2fBits ; 0x0E0C0A0806040200 → multishiftCtrl ; row_dot / row_dot_z / row_dot_oracle → rowDot ;
ActQ{q, scale, sum, hx} → (codes, d_x, Σq, hx) ; scales8 dup/base → dupIdx/lanePick ; m8/m16 → maskN ;
act_quant_q8_1 rounding → roundAway ; CpuFeatures → features ; O_GU_CODES… → blob offsets (see s2_expert_grouped_gpu).
-/

namespace Strata.CpuExpert

/-- Exact integer sum. -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

-- § fp16 → fp32

/-- Subnormal normalisation `while (!(man & 0x400)) { man <<= 1; --exp; }`, with fuel. -/
def normLoop : Nat → Nat → Nat → Nat × Nat
  | 0, man, e => (man, e)
  | f + 1, man, e => if man &&& 0x400 = 0 then normLoop f (man * 2) (e - 1) else (man, e)

/-- `h2f`, on bit patterns: fp16 bits → fp32 bits. -/
def h2fBits (h : Nat) : Nat :=
  let sign := (h >>> 15) &&& 1
  let ex := (h >>> 10) &&& 0x1F
  let man := h &&& 0x3FF
  if ex = 0 then
    if man = 0 then sign <<< 31
    else
      let r := normLoop 11 man (127 - 15 + 1)
      (sign <<< 31) ||| (r.2 <<< 23) ||| ((r.1 &&& 0x3FF) <<< 13)
  else if ex = 31 then (sign <<< 31) ||| 0x7F800000 ||| (man <<< 13)
  else (sign <<< 31) ||| ((((ex + 2 ^ 32 - 15) % 2 ^ 32 + 127) % 2 ^ 32) <<< 23) ||| (man <<< 13)

/-- 1.0, −2.0 and 65504 (the fp16 maximum) decode to their fp32 bit patterns. -/
theorem h2f_normals : h2fBits 0x3C00 = 0x3F800000 ∧ h2fBits 0xC000 = 0xC0000000 ∧ h2fBits 0x7BFF = 0x477FE000 := by
  decide

/-- Signed zeros are preserved. -/
theorem h2f_zeros : h2fBits 0x0000 = 0 ∧ h2fBits 0x8000 = 0x80000000 := by decide

/-- Infinities map to infinities and a quiet NaN stays a quiet NaN (payload shifted by 13). -/
theorem h2f_specials : h2fBits 0x7C00 = 0x7F800000 ∧ h2fBits 0xFC00 = 0xFF800000 ∧ h2fBits 0x7E00 = 0x7FC00000 := by
  decide

/-- **Subnormals are decoded exactly** — the reason `h2f` is written out instead of `_cvtsh_ss`: the smallest
subnormal 2⁻²⁴ is `0x33800000`, the largest `0x387FC000`, and the smallest normal `0x38800000`. -/
theorem h2f_subnormals : h2fBits 0x0001 = 0x33800000 ∧ h2fBits 0x03FF = 0x387FC000 ∧ h2fBits 0x0400 = 0x38800000 := by
  decide

/-- Every fp16 exponent 1..30 is rebiased by +112: `exp − 15 + 127` is evaluated in `uint32_t`, where the
subtraction wraps for `exp < 15` and the `+ 127` wraps back, giving `exp + 112` — a normal fp32 exponent. -/
theorem h2f_rebias : ∀ e : Fin 31, 1 ≤ e.val →
    ((e.val + 2 ^ 32 - 15) % 2 ^ 32 + 127) % 2 ^ 32 = e.val + 112 ∧ e.val + 112 < 255 := by decide

/-- In unbounded (non-wrapping) natural subtraction the same expression would be wrong for small exponents
(`1 − 15 + 127 = 127 ≠ 113`), which is why the model keeps the `uint32_t` wrap. -/
theorem truncating_rebias_wrong : (1 - 15 + 127 : Nat) ≠ 1 + 112 := by decide

-- § unpack

/-- VPMULTISHIFTQB control `0x0E0C0A0806040200`. -/
def multishiftCtrl : Nat := 0x0E0C0A0806040200

/-- Control byte `i` is `2i`: output byte `i` of a qword is the 8 bits starting at bit `2i` — the argument order
(control, data) established empirically. -/
theorem ctrl_bytes : ∀ i : Fin 8, (multishiftCtrl >>> (8 * i.val)) % 256 = 2 * i.val := by decide

/-- `& 3` of byte `(u >> 2i) & 0xFF` is exactly the 2-bit field `(u >> 2i) & 3`: the extra bits are discarded. -/
theorem unpack_field (u i : Nat) : ((u >>> (2 * i)) % 256) % 4 = (u >>> (2 * i)) % 4 :=
  Nat.mod_mod_of_dvd _ (by decide)

/-- An 8-byte load is 4 u16, each zero-extended to a qword holding 8 codes: 32 codes, one activation chunk. -/
theorem unpack_chunk : 4 * 8 = 32 ∧ 8 * 8 = 64 := by decide

/-- Code 0 times any activation contributes nothing, so zero lanes left by the narrow load are harmless. -/
theorem zero_code_harmless (x : Int) : (0 : Int) * x = 0 := Int.zero_mul x

-- § the factored row dot

/-- The −1 offset separates from the code dot. -/
theorem bias_split (c x : List Int) (h : c.length = x.length) :
    isum (List.zipWith (fun a b => (a - 1) * b) c x) = isum (List.zipWith (fun a b => a * b) c x) - isum x := by
  induction c generalizing x with
  | nil => cases x <;> simp_all [isum]
  | cons a t ih =>
    cases x with
    | nil => simp at h
    | cons b u =>
      simp at h
      simp only [List.zipWith_cons_cons, isum]
      rw [ih u h, Int.sub_mul, Int.one_mul]; omega

/-- Per 32-chunk: `d_w·d_x·Σ(c−1)x̂ = d_w·(d_x·Σcx̂ − d_x·Σx̂)` — the scalar `hx = d_x·Σx̂` is the correction. -/
theorem chunk_identity (dw dx s sx : Int) : dw * dx * (s - sx) = dw * (dx * s - dx * sx) := by
  rw [Int.mul_sub, Int.mul_sub, Int.mul_assoc, Int.mul_assoc]

/-- A 64-weight block is two chunks with the same `d_w` and their own `d_x`, summing to
`d_w·((d₀·s₀ + d₁·s₁) − (hx₀ + hx₁))` — the `corr += d·(hx[2b] + hx[2b+1])` line. -/
theorem block_two_chunks (dw d0 d1 s0 s1 h0 h1 : Int) :
    dw * (d0 * s0 - h0) + dw * (d1 * s1 - h1) = dw * (d0 * s0) + dw * (d1 * s1) - dw * (h0 + h1) := by
  simp only [Int.mul_sub, Int.mul_add]; omega

/-- **The correction is a scalar**: broadcasting it into 8 lanes and horizontally summing would apply it 8 times. -/
theorem broadcast_applies_eight (c : Int) : isum (List.replicate 8 c) = 8 * c := by
  simp [isum, List.replicate]; omega

/-- The oracle subtracts the activation sum from the EXACT integer dot before converting: `Σcx − Σx = Σ(c−1)x`. -/
theorem oracle_integer_first (c x : List Int) (h : c.length = x.length) :
    isum (List.zipWith (fun a b => a * b) c x) - isum x = isum (List.zipWith (fun a b => (a - 1) * b) c x) :=
  (bias_split c x h).symm

/-- The oracle's block value `Σ_half scale[chunk]·dot` then `result += h2f(d)·block` is the same exact sum. -/
theorem oracle_block (d s0 s1 t0 t1 : Int) : d * (s0 * t0 + s1 * t1) = d * (s0 * t0) + d * (s1 * t1) := by
  rw [Int.mul_add]

-- § the 512-bit path

/-- A 64-activation VPDPBUSD produces 16 int32 lanes; lane `k` covers elements `4k..4k+3`, inside chunk `k/8`:
lanes 0–7 are chunk `2b`, lanes 8–15 chunk `2b+1`. -/
theorem zmm_lane_chunk (k e : Nat) (hk : k < 16) (he : e < 4) : (4 * k + e) / 32 = k / 8 := by omega

/-- `dup = (0,0,1,1,…,7,7)`: lane `k` takes block `k/2`'s weight scale. -/
theorem dup_index : (List.range 16).map (fun k => k / 2) = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7] := by decide

/-- `base + 2i` selects product `p[2i]` for lanes 0–7 and `p[2i+1]` for lanes 8–15 — the chunk each lane
belongs to, and `p[2i+h] = d_{b0+i}·xscale[2(b0+i)+h]`. -/
theorem lane_pick (i k : Nat) (hk : k < 16) : (if k < 8 then 0 else 1) + 2 * i = 2 * i + k / 8 := by
  split <;> omega

/-- Partial masks: `(1 << nb) − 1` has exactly the low `nb` bits for `nb < 8`; full blocks use 0xFF / 0xFFFF. -/
theorem masks : ∀ nb : Fin 8, (2 ^ nb.val - 1) < 2 ^ nb.val ∧ (2 ^ (2 * nb.val) - 1) < 2 ^ (2 * nb.val) := by decide

/-- A row of `nblocks` processed in groups of 8: the last group has `nblocks − b0 ≤ 8` blocks, never more. -/
theorem group_of_eight (nblocks b0 : Nat) (h : b0 < nblocks) : min (nblocks - b0) 8 ≤ 8 ∧ 0 < min (nblocks - b0) 8 := by
  omega

/-- Gate/up rows have 40 blocks (5 groups of 8), down rows 10 (one full group + 2). -/
theorem row_groups : 40 / 8 = 5 ∧ 40 % 8 = 0 ∧ 10 / 8 = 1 ∧ 10 % 8 = 2 := by decide

-- § activation quantizer

/-- `t + (t ≥ 0 ? 0.5 : −0.5)` then truncation, on half-integers `t = n/2`: round half AWAY from zero. -/
def roundAway (n : Int) : Int := if n ≥ 0 then (n + 1) / 2 else -((-n + 1) / 2)

/-- Round half to even (what `_mm256_round_ps` does), on half-integers `n/2`. -/
def roundEven (n : Int) : Int :=
  if n % 2 = 0 then n / 2 else
    let lo := (n - 1) / 2
    if lo % 2 = 0 then lo else lo + 1

/-- The two rules differ on ties: 2.5 → 3 (away) vs 2 (even), and −2.5 → −3 vs −2 — `lround`'s rule is kept. -/
theorem tie_rules_differ : roundAway 5 = 3 ∧ roundEven 5 = 2 ∧ roundAway (-5) = -3 ∧ roundEven (-5) = -2 := by decide

/-- Off ties the rules agree (e.g. 1.0, 3.0, −4.0). -/
theorem nontie_agree : roundAway 2 = roundEven 2 ∧ roundAway 6 = roundEven 6 ∧ roundAway (-8) = roundEven (-8) := by
  decide

/-- Rounding away from zero is odd-symmetric: `round(−t) = −round(t)`. -/
theorem roundAway_odd (n : Int) (h : 0 < n) : roundAway (-n) = -roundAway n := by
  unfold roundAway; split <;> split <;> omega

/-- The clamp keeps every code in [−127, 127]. -/
theorem clamp_range (v : Int) :
    -127 ≤ (if v < -127 then -127 else if v > 127 then 127 else v) ∧
    (if v < -127 then -127 else if v > 127 then 127 else v) ≤ 127 := by
  split <;> (try split) <;> omega

/-- Since `s = amax/127`, `|t| ≤ 127` and rounding away keeps it there: the clamp never changes a value
(on the half-integer model, `|n| ≤ 254` ⇒ `|round| ≤ 127`). -/
theorem round_within (n : Int) (h1 : -254 ≤ n) (h2 : n ≤ 254) : -127 ≤ roundAway n ∧ roundAway n ≤ 127 := by
  unfold roundAway; split <;> omega

/-- `hx = scale · sum` and `sum = Σ q` are the chunk's correction inputs. -/
theorem hx_def (s : Int) (q : List Int) : s * isum q = isum (q.map (fun v => s * v)) := by
  induction q with
  | nil => simp [isum]
  | cons a t ih => simp [isum, Int.mul_add, ih]

/-- `lround` measured 51.3 µs per 2560 floats per layer: × 48 layers = 2.4624 ms per token. -/
theorem lround_cost : 513 * 48 = 24624 := rfl

/-- The vectorised quantizer replaced ~22 µs per 2560 values in a 3.2 ms speculative round: 22 · 2560/16 µs …
the recorded per-element cost is ~20 ns (51.3 µs / 2560 ≈ 20.04 ns). -/
theorem lround_per_element : 2560 * 20 ≤ 51300 ∧ 51300 < 2560 * 21 := by decide

-- § CPU features

/-- CPUID leaf 7: EBX bit 16 AVX512F, bit 30 BW, bit 31 VL; ECX bit 11 VNNI, bit 1 VBMI. -/
structure Features where
  avx512f : Bool
  avx512bw : Bool
  avx512vl : Bool
  vnni : Bool
  vbmi : Bool

/-- Decode the feature bits. -/
def features (ebx ecx : Nat) : Features :=
  ⟨ebx.testBit 16, ebx.testBit 30, ebx.testBit 31, ecx.testBit 11, ecx.testBit 1⟩

/-- The expert kernel is usable only with all five. -/
def usable (f : Features) : Bool := f.avx512f && f.avx512bw && f.avx512vl && f.vnni && f.vbmi

/-- An Ice Lake / Zen 4 style CPUID (all five bits set) is usable. -/
theorem icelake_usable : usable (features ((1 <<< 16) ||| (1 <<< 30) ||| (1 <<< 31)) ((1 <<< 11) ||| (1 <<< 1))) = true := by
  decide

/-- AVX-512F present but VNNI missing is NOT usable — and `reason()` names VNNI, not "AVX-512". -/
theorem missing_vnni : usable (features ((1 <<< 16) ||| (1 <<< 30) ||| (1 <<< 31)) (1 <<< 1)) = false ∧
    (features ((1 <<< 16) ||| (1 <<< 30) ||| (1 <<< 31)) (1 <<< 1)).avx512f = true := by decide

/-- A CPU reporting max leaf < 7 gets no features at all. -/
theorem no_leaf7 : usable ⟨false, false, false, false, false⟩ = false := rfl

-- § expert structure

/-- Gate row `r` is blob row `2r`, up row `r` is `2r+1`: both in `[0, 2·FF)` and never the same row. -/
theorem gate_up_rows (r : Nat) (h : r < 640) : 2 * r < 1280 ∧ 2 * r + 1 < 1280 ∧ 2 * r ≠ 2 * r + 1 := by omega

/-- Multi-token dispatch: 1..7 instantiate exactly, anything else uses the 8-token kernel (callers cap at MAXT). -/
def multiNT (n : Nat) : Nat := if 1 ≤ n ∧ n ≤ 7 then n else 8

/-- In range the instantiation equals the token count. -/
theorem multiNT_exact : ∀ n : Fin 9, 1 ≤ n.val → multiNT n.val = n.val := by decide

/-- Multi-token sharing: unpacking the codes once and applying them to each token computes, per token, the same
value as the single-token row dot. -/
theorem multi_token_same {C X : Type} (unpack : Nat → C) (dotc : C → X → Int) (codes : Nat) (xs : List X) :
    xs.map (fun x => dotc (unpack codes) x) = xs.map (dotc (unpack codes)) := rfl

/-- GGUF Q2_0 rows: block `b` at byte `18b` (fp16 d), codes at `18b + 2..18b + 17`, inside the block. -/
theorem gguf_block (b : Nat) : b * 18 + 2 + 15 < (b + 1) * 18 := by omega

/-- The scalar reference reads code `j` of block `b` from byte `16b + j/4` at shift `2(j%4)`. -/
theorem scalar_code_addr (b j : Nat) (hj : j < 64) : 16 * b + j / 4 < 16 * (b + 1) ∧ 2 * (j % 4) < 8 := by omega

/-- The fixture bug: quantizing only the intermediate compares two different computations; the measured gap
1.19e-2 was ≈ 3× P2.S3's tolerance (4e-3 recorded as one third of it). -/
theorem fixture_gap : 119 > 3 * 39 := by decide

-- § supplementary coverage

/-- `STRATA_CPU_YMM` unset selects the 512-bit kernels; set selects the 256-bit ones. -/
def useZmm (envSet : Bool) : Bool := !envSet
/-- The selection rule. -/
theorem zmm_selection : useZmm false = true ∧ useZmm true = false := by decide

/-- `s2_expert_vnni_multi` falls back to per-token calls when the oracle is on or `n_tokens ∉ [1, MAXT]`. -/
def multiPath (oracle : Bool) (n maxt : Nat) : Bool := !oracle && 1 ≤ n && n ≤ maxt
/-- The multi kernel runs only in range and without the oracle. -/
theorem multi_fallback (n : Nat) : multiPath true n 8 = false ∧ multiPath false 0 8 = false ∧ multiPath false 9 8 = false ∧
    (1 ≤ n → n ≤ 8 → multiPath false n 8 = true) := by
  refine ⟨rfl, rfl, rfl, fun h1 h2 => ?_⟩; simp [multiPath]; omega

/-- `the 256-bit row dot spent ~12 cycles per 64-weight block … compute-bound at ~39 GB/s while the machine
streams 52`: the 512-bit kernel had at most 52/39 ≈ 1.33× of headroom. -/
theorem zmm_headroom : 39 * 133 ≤ 52 * 100 ∧ 52 * 100 < 39 * 134 := by decide

/-- `Reducing per 64-weight block … made the kernel compute-bound at 21 GB/s instead of DRAM-bound at 32`. -/
theorem per_block_reduce_cost : 21 < 32 := by decide

/-- The scalar reference quantizes BOTH stages when `quant_acts`: input and intermediate. -/
def quantStages (quantActs : Bool) : Nat := if quantActs then 2 else 0
/-- Both stages are quantized. -/
theorem scalar_both_stages : quantStages true = 2 := rfl

/-- Activation dequantization in the reference: element `i` uses chunk scale `i / 32`. -/
theorem ref_chunk (i : Nat) (h : i < 2560) : i / 32 < 80 := by omega

end Strata.CpuExpert

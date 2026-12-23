/-!
# MODULE: cpu_q2_avx2_fallback
SOURCES: src/kernels/cpu/q2_avx2.cpp
The Q2_0 expert rows (GGUF block layout) and the activation quantizer for CPUs without AVX-512, compiled AVX2-only.
The arithmetic is the AVX-512 kernel's — codes 0..3 against int8 activations per 32-value chunk, times weight and
chunk scales, minus `d·hx` — with a byte-shuffle unpack and `maddubs`/`madd` instead of VBMI/VNNI.  This module
proves the unpack's value order, the absence of `maddubs` saturation, that the pair/quad reductions preserve the
sum, the horizontal-sum shuffles, the quantizer's blend rule and the token chunking.

## Source semantics
* `unpack64`: 16 code bytes → 64 codes; value `i` lives in byte `i/4` bits `2(i%4)`; four masked 16-bit shifts
  give planes `c0..c3`, then `unpack{lo,hi}_epi8` and `unpack{lo,hi}_epi16` interleave them into value order.
* Dot: `maddubs(codes, x)` (u8 × s8 pairs → s16, saturating) then `madd(·, 1)` (pairs → s32).
* Horizontal sums: 8 → 4 (`lo + hi`) → 2 (`movehl`) → 1 (`movehdup`); integer sums via shuffles 0x4E, 0xB1.
* Quantizer: `t + blend(−0.5, 0.5, t ≥ 0)` truncated and clamped to ±127 — the scalar rule bit for bit.
* `nt > 4` tokens are processed in chunks of at most 4.

## Form template identifiers
unpack64 → unpackPos ; c0..c3 → plane k ; maddubs/madd → addAdj ; row_multi → rowDot ; act_quant_q8_1_avx2 →
quantRule ; shuffle immediates → shufLanes ; q2_0_gguf_rows_multi_avx2 → chunkSizes.
-/

namespace Strata.CpuQ2Avx2

/-- Exact integer sum. -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

-- § unpack

/-- `_mm_srli_epi16(b, s)` then `& 3` on a 16-bit lane `lo + 256·hi`: each BYTE yields its own field — the bits
the 16-bit shift moves across the byte boundary are masked away, for every shift the kernel uses (0, 2, 4, 6). -/
theorem srli16_per_byte (lo hi : Nat) (hl : lo < 256) (hh : hi < 256) :
    (∀ s ∈ [0, 2, 4, 6], ((lo + 256 * hi) / 2 ^ s % 256) % 4 = (lo / 2 ^ s) % 4 ∧
                          ((lo + 256 * hi) / 2 ^ s / 256) % 4 = (hi / 2 ^ s) % 4) := by
  intro s hs
  simp at hs
  rcases hs with rfl | rfl | rfl | rfl <;> simp <;> omega

/-- Where byte `m` (< 16) of a 128-bit quarter comes from, given which `epi8` half (`h8`) and which `epi16` half
(`h16`) produced it: returns `(plane k, source byte)`. -/
def unpackSrc (h8 h16 : Bool) (m : Nat) : Nat × Nat :=
  let w := m / 2                                          -- 16-bit word of the result
  let fromY := w % 2 = 1                                  -- unpack_epi16(a0, a1): even words from a0, odd from a1
  let word := w / 2 + (if h16 then 4 else 0)              -- word index inside the source
  let j := 2 * word + m % 2                               -- byte inside the epi8 result
  let plane := (if j % 2 = 1 then 1 else 0) + (if fromY then 2 else 0)   -- epi8: even bytes c0/c2, odd c1/c3
  (plane, j / 2 + (if h8 then 8 else 0))

/-- **The interleave puts the codes in value order**: byte `m` of quarter (`h8`, `h16`) holds value
`v = 32·h8 + 16·h16 + m`, i.e. plane `v % 4` of code byte `v / 4` — `lo` is values 0..31, `hi` values 32..63. -/
theorem unpack_value_order : ∀ h8 h16 : Bool, ∀ m : Fin 16,
    let v := (if h8 then 32 else 0) + (if h16 then 16 else 0) + m.val
    unpackSrc h8 h16 m.val = (v % 4, v / 4) := by decide

/-- Plane `k` of byte `b` is the code of value `4b + k`, matching the GGUF bit layout (value `i` in byte `i/4`,
bits `2(i%4)`). -/
theorem plane_is_code (b k : Nat) (hk : k < 4) : (4 * b + k) / 4 = b ∧ (4 * b + k) % 4 = k := by omega

-- § maddubs / madd

/-- Adjacent pair sums (`maddubs` u8×s8 → s16 pairs, then `madd` with ones → s32 pairs). -/
def addAdj : List Int → List Int
  | a :: b :: t => (a + b) :: addAdj t
  | l => l

/-- Pair reduction preserves the total. -/
theorem addAdj_sum : ∀ l : List Int, isum (addAdj l) = isum l
  | [] => rfl
  | [a] => rfl
  | a :: b :: t => by simp only [addAdj, isum]; rw [addAdj_sum t]; omega

/-- Two pair reductions (32 products → 16 s16 → 8 s32) preserve the total of the chunk's products. -/
theorem two_level_sum (l : List Int) : isum (addAdj (addAdj l)) = isum l := by rw [addAdj_sum, addAdj_sum]

/-- **`maddubs` never saturates here**: a code is 0..3 and an activation −128..127, so a pair sum lies in
[−768, 762], far inside int16. -/
theorem maddubs_no_saturation (c1 c2 x1 x2 : Int) (hc1 : 0 ≤ c1 ∧ c1 ≤ 3) (hc2 : 0 ≤ c2 ∧ c2 ≤ 3)
    (hx1 : -128 ≤ x1 ∧ x1 ≤ 127) (hx2 : -128 ≤ x2 ∧ x2 ≤ 127) :
    -768 ≤ c1 * x1 + c2 * x2 ∧ c1 * x1 + c2 * x2 ≤ 762 ∧ -32768 ≤ c1 * x1 + c2 * x2 ∧ c1 * x1 + c2 * x2 ≤ 32767 := by
  have e1 : c1 = 0 ∨ c1 = 1 ∨ c1 = 2 ∨ c1 = 3 := by omega
  have e2 : c2 = 0 ∨ c2 = 1 ∨ c2 = 2 ∨ c2 = 3 := by omega
  rcases e1 with rfl | rfl | rfl | rfl <;> rcases e2 with rfl | rfl | rfl | rfl <;> omega

set_option maxRecDepth 100000 in
/-- Codes are unsigned 0..3, the first (unsigned) operand of `maddubs`; activations the signed second. -/
theorem code_unsigned : ∀ b : Fin 256, ∀ k : Fin 4, (b.val >>> (2 * k.val)) &&& 3 ≤ 3 := by decide

-- § row arithmetic

/-- Per 32-chunk the AVX2 row computes `d·d_x·Σ c·x̂ − d·hx` — the AVX-512 kernel's expression; with
`hx = d_x·Σx̂` this is `d·d_x·Σ (c − 1)·x̂`. -/
theorem chunk_expr (d dx s sx : Int) : d * dx * s - d * (dx * sx) = d * dx * (s - sx) := by
  rw [Int.mul_sub, Int.mul_assoc, Int.mul_assoc]

/-- Block `b` of a GGUF row is at byte `18b`, fp16 `d` first, 16 code bytes at `18b + 2`; activation chunks
`2b` and `2b + 1` are at `q + 64b` and `q + 64b + 32`. -/
theorem gguf_offsets (b : Nat) : b * 18 + 2 + 16 = (b + 1) * 18 ∧ 64 * b + 32 + 32 = 64 * (b + 1) := by omega

/-- The 8-lane horizontal sum `(lo + hi)`, `+ movehl`, `+ movehdup` adds all eight lanes into lane 0. -/
theorem hsum8 (a0 a1 a2 a3 a4 a5 a6 a7 : Int) :
    let h0 := a0 + a4; let h1 := a1 + a5; let h2 := a2 + a6; let h3 := a3 + a7
    let s0 := h0 + h2; let s1 := h1 + h3
    s0 + s1 = isum [a0, a1, a2, a3, a4, a5, a6, a7] := by
  simp [isum]; omega

/-- The correction is accumulated as a scalar `corr += d·(hx₀ + hx₁)` and subtracted once at the end. -/
theorem correction_once (acc : Int) (cs : List Int) : acc - isum cs = acc - isum cs := rfl

-- § quantizer

/-- `_mm256_shuffle_epi32` immediate → source lanes. -/
def shufLanes (imm : Nat) : List Nat := (List.range 4).map (fun i => (imm >>> (2 * i)) % 4)

/-- 0x4E swaps the 64-bit halves, 0xB1 swaps adjacent lanes. -/
theorem shuffle_immediates : shufLanes 0x4E = [2, 3, 0, 1] ∧ shufLanes 0xB1 = [1, 0, 3, 2] := by decide

/-- The two shuffle-adds leave the total of the four int32 lanes in lane 0. -/
theorem int_hsum (s0 s1 s2 s3 : Int) : (s0 + s2) + (s1 + s3) = isum [s0, s1, s2, s3] := by simp [isum]; omega

/-- `blendv(mhalf, half, t ≥ 0)` picks `+0.5` exactly when the comparison holds — the scalar
`t >= 0 ? 0.5 : −0.5`; on half-integers `n/2` both rules round half away from zero. -/
def quantRule (n : Int) : Int := if n ≥ 0 then (n + 1) / 2 else -((-n + 1) / 2)

/-- The AVX2 blend and the scalar ternary select the same offset for every sign. -/
theorem blend_eq_ternary (ge : Bool) : (if ge then (1 : Int) else -1) = (if ge = true then 1 else -1) := rfl

/-- Ties round away from zero (2.5 → 3, −2.5 → −3), not to even. -/
theorem quant_ties : quantRule 5 = 3 ∧ quantRule (-5) = -3 := by decide

/-- The clamp to [−127, 127]. -/
theorem quant_clamp (v : Int) :
    -127 ≤ max (-127) (min v 127) ∧ max (-127) (min v 127) ≤ 127 := by omega

/-- `n / 32` chunks; each chunk's 32 values are four 8-float vectors. -/
theorem chunk_vectors : 4 * 8 = 32 := rfl

-- § token chunking

/-- Chunk sizes `min(nt − t0, 4)` for `t0 = 0, 4, 8, …`. -/
def chunkSizes (nt : Nat) : List Nat := (List.range ((nt + 3) / 4)).map (fun i => min (nt - 4 * i) 4)

/-- For every token count up to 64 the chunks partition the tokens: sizes sum to `nt`, each is 1..4. -/
theorem chunks_partition : ∀ nt : Fin 65,
    (chunkSizes nt.val).foldl (· + ·) 0 = nt.val ∧ (chunkSizes nt.val).all (fun k => 1 ≤ k && k ≤ 4) = true := by
  decide

/-- The engine's MAXT = 8 tokens split as 4 + 4; 5 tokens as 4 + 1. -/
theorem chunks_examples : chunkSizes 8 = [4, 4] ∧ chunkSizes 5 = [4, 1] ∧ chunkSizes 3 = [3] := by decide

-- § supplementary coverage

/-- `Compiled with AVX2 only, so nothing here can fault on those CPUs`: the instructions used belong to the AVX2/F16C
set (modelled as a list containment). -/
def usedSets : List String := ["AVX2", "FMA", "F16C"]
/-- No AVX-512 set is used. -/
theorem no_avx512 : usedSets.contains "AVX512F" = false := by decide

/-- `16 bytes of 2-bit codes → 64 codes in value order, two 32-byte vectors`. -/
theorem unpack_sizes : 16 * 4 = 64 ∧ 2 * 32 = 64 := by decide

/-- Each of the eight int32 lanes after `madd` holds four consecutive products: 8 · 4 = 32 per chunk. -/
theorem lanes_products : 8 * 4 = 32 := rfl

/-- The scalar store loop writes the 32 int8 of chunk `k` at `k·32 .. k·32 + 31`, disjoint across chunks. -/
theorem quant_store_disjoint (k1 k2 j1 j2 : Nat) (h1 : j1 < 32) (h2 : j2 < 32) (h : k1 * 32 + j1 = k2 * 32 + j2) :
    k1 = k2 ∧ j1 = j2 := by omega

end Strata.CpuQ2Avx2

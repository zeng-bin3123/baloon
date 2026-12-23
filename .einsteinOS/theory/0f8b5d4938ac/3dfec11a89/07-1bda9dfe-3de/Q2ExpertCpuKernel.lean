/-!
# MODULE: q2_expert_cpu_kernel
SOURCES: src/kernels/cpu/expert.cpp
The CPU Q2_0 expert kernel: activations are quantized per 32-value chunk to int8 (Q8_1 rule, or ggml's Q8_0 in
oracle mode), 2-bit weight codes are unpacked by VPMULTISHIFTQB and dotted with VNNI, and the −1 code offset is
removed as a weight-independent correction; gate/up rows go through SiLU(gate)·up, are re-quantized, and the
down rows produce the expert's output, for one token or up to MAXT tokens at once.

## Source semantics
- A weight row is Σ_j (c_j − 1)·d_w·x̂_j·d_x = d_w·(d_x·Σ c·x̂ − d_x·Σ x̂), split per 32-chunk because d_x
  changes at the chunk boundary and d_w does not; Σ d_x·x̂ is the precomputed `hx`.
- The correction is a scalar applied once per block, not broadcast into 8 lanes.
- A code byte holds four 2-bit codes, value i at bits 2i; the multishift control's byte i is 2i.
- The 512-bit path builds the per-chunk scale vector with the dup permutation (lane i → block i/2) and picks a
  block's two chunk scales with base + 2i (lanes 0–7 → chunk 2i, 8–15 → 2i+1); a partial group of nb < 8 blocks
  masks 2·nb lanes.
- The quantizer: s = amax/127, |x/s| ≤ 127, round half away from zero (not half to even), clamp to ±127,
  sum and hx = s·sum per chunk.
- The multi-token kernel unpacks each block once and gives each token exactly the single-token operations, so
  it equals the single-token kernel per token; dispatch takes 1..7 tokens exactly and 8 for the rest.
- The oracle subtracts the chunk's integer sum before converting to float (exact).
- The CPU must have AVX512 F, BW, VL, VNNI and VBMI; a missing feature is named individually.
- The GGUF Q2_0 block is 18 bytes: an fp16 scale and 16 code bytes for 64 weights.

## Form template identifiers
row_dot → `rowSum`; hx → `hxOf`; unpack_q2_0 → `code`; multishift ctrl → `ctrl`; scales8 dup/base → `dup`,
`chunkLane`; mask16 → `mask16`; act_quant_q8_1 → `roundAway`/`clamp127`; expert_multi → `multiAcc`;
s2_expert_vnni_multi dispatch → `dispatchNT`; CpuFeatures → `Feat`/`usable`.
-/
set_option linter.unusedVariables false

namespace Q2ExpertCpuKernel

-- § the row identity

/-- Σ (c_j − 1)·x_j over a row, the arithmetic the ggml formula defines. -/
def offsetDot : List (Int × Int) → Int
  | [] => 0
  | (c, x) :: r => (c - 1) * x + offsetDot r
/-- Σ c_j·x_j, what one VNNI dot computes from the unsigned codes. -/
def codeDot : List (Int × Int) → Int
  | [] => 0
  | (c, x) :: r => c * x + codeDot r
/-- Σ x_j, the weight-independent part. -/
def actSum : List (Int × Int) → Int
  | [] => 0
  | (_, x) :: r => x + actSum r

/-- THE CODE OFFSET COMES OUT OF THE DOT: Σ(c−1)x = Σ c·x − Σ x, so the unsigned VNNI dot plus one scalar
correction is the signed row. -/
theorem offset_split (r : List (Int × Int)) : offsetDot r = codeDot r - actSum r := by
  induction r with
  | nil => rfl
  | cons p r ih => obtain ⟨c, x⟩ := p; simp only [offsetDot, codeDot, actSum, ih, Int.sub_mul, Int.one_mul]; omega

/-- With the scales: d_w·d_x·Σ(c−1)x̂ = d_w·(d_x·Σ c x̂ − d_x·Σ x̂), the formula the kernel evaluates. -/
theorem scaled_split (dw dx : Int) (r : List (Int × Int)) :
    dw * (dx * offsetDot r) = dw * (dx * codeDot r - dx * actSum r) := by
  rw [offset_split, Int.mul_sub]

/-- A 64-weight block is two 32-value chunks, and its sum is the sum of the chunk sums (the split per chunk
needed because d_x changes at 32). -/
theorem block_two_chunks (r : List (Int × Int)) : codeDot r = codeDot (r.take 32) + codeDot (r.drop 32) := by
  have h : ∀ (a b : List (Int × Int)), codeDot (a ++ b) = codeDot a + codeDot b := by
    intro a b; induction a with
    | nil => simp [codeDot]
    | cons p a ih => obtain ⟨c, x⟩ := p; simp only [List.cons_append, codeDot, ih]; omega
  rw [← h, List.take_append_drop]

/-- `hx = s·sum`: the chunk's dequantized activation total, precomputed once per activation. -/
def hxOf (s : Int) (q : List Int) : Int := s * q.sum
/-- hx is exactly Σ s·q_j, the correction each row subtracts (times its own d_w). -/
theorem hx_is_sum (s : Int) (q : List Int) : hxOf s q = (q.map (s * ·)).sum := by
  unfold hxOf; induction q with
  | nil => simp
  | cons x xs ih => simp only [List.sum_cons, List.map_cons, Int.mul_add, ih]

/-- Broadcasting the scalar correction into 8 lanes and horizontally summing applies it eight times. -/
theorem broadcast_bug (c : Int) : (List.replicate 8 c).sum = 8 * c := by simp; omega
/-- …which is wrong whenever the correction is non-zero; the kernel keeps it scalar. -/
theorem broadcast_wrong (c : Int) (h : c ≠ 0) : (List.replicate 8 c).sum ≠ c := by rw [broadcast_bug]; omega

-- § code unpacking

/-- Code i (0..3) of a byte: `(b >> 2i) & 3`. -/
def code (b i : Nat) : Nat := (b >>> (2 * i)) % 4
/-- Every unpacked code is a 2-bit value 0..3. -/
theorem code_lt (b i : Nat) : code b i < 4 := Nat.mod_lt _ (by decide)
/-- The four codes of a byte reassemble it: nothing is dropped or duplicated by the unpack. -/
theorem code_reassemble (b : Nat) (hb : b < 256) :
    code b 0 + 4 * code b 1 + 16 * code b 2 + 64 * code b 3 = b := by
  simp only [code, Nat.shiftRight_eq_div_pow]
  show b / 1 % 4 + 4 * (b / 4 % 4) + 16 * (b / 16 % 4) + 64 * (b / 64 % 4) = b
  omega
/-- The scalar oracle's address of weight j: byte j>>2, slot j&3; distinct weights of a block never share a slot. -/
theorem code_slot_injective (j k : Nat) (h1 : j / 4 = k / 4) (h2 : j % 4 = k % 4) : j = k := by omega
/-- 16 code bytes hold exactly one 64-weight block. -/
theorem block_bytes : 16 * 4 = 64 := rfl

/-- The VPMULTISHIFTQB control 0x0E0C0A0806040200. -/
def ctrl : Nat := 0x0E0C0A0806040200
/-- Byte i of the control is 2i: output byte i is the u16 lane shifted by 2i, i.e. code i after `& 3`. -/
theorem ctrl_bytes : ∀ i, i < 8 → (ctrl >>> (8 * i)) % 256 = 2 * i := by decide

-- § the 512-bit scale shuffles

/-- The `dup` permutation of scales8: lane i reads block scale i/2 (each block's d serves its two chunks). -/
def dup : List Nat := [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
/-- Lane i of the duplicated scale vector is block i/2. -/
theorem dup_lane : ∀ i, (h : i < 16) → dup[i]'(by simp [dup]; omega) = i / 2 := by decide
/-- The `base` index vector: lanes 0–7 read 0, lanes 8–15 read 1. -/
def base : List Nat := [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
/-- Lane k of base is k/8. -/
theorem base_lane : ∀ k, (h : k < 16) → base[k]'(by simp [base]; omega) = k / 8 := by decide
/-- base + 2i selects chunk 2i for the low 8 lanes and chunk 2i+1 for the high 8: the two halves of block i. -/
theorem chunkLane (k i : Nat) (h : k < 16) : base[k]'(by simp [base]; omega) + 2 * i = 2 * i + k / 8 := by
  rw [base_lane k h]; omega
/-- `mask16` of a group of nb blocks: all 16 lanes when nb ≥ 8, else the low 2·nb lanes. -/
def mask16 (nb : Nat) : Nat := if nb ≥ 8 then 0xFFFF else 2 ^ (2 * nb) - 1
/-- A partial group masks exactly the 2·nb chunk lanes it has, and a full group masks all 16. -/
theorem mask16_lanes : ∀ nb, nb ≤ 8 → mask16 nb = 2 ^ (2 * nb) - 1 := by decide
/-- `m8` of the scale load: the low nb fp16 scales. -/
def mask8 (nb : Nat) : Nat := if nb ≥ 8 then 0xFF else 2 ^ nb - 1
/-- The scale load reads exactly nb scales, never past the row's last block. -/
theorem mask8_lanes : ∀ nb, nb ≤ 8 → mask8 nb = 2 ^ nb - 1 := by decide
/-- Groups of 8 blocks cover the row: ⌈nblocks/8⌉ groups whose sizes add to nblocks. -/
theorem groups_cover (nblocks : Nat) : nblocks / 8 * 8 + nblocks % 8 = nblocks := by omega

-- § the activation quantizer

/-- Round num/den (den > 0) half away from zero: trunc(t + copysign(0.5, t)), as `lround` does. -/
def roundAway (num den : Int) : Int := if num ≥ 0 then (2 * num + den) / (2 * den) else -((2 * -num + den) / (2 * den))
/-- Round half to even, `_mm256_round_ps` with TO_NEAREST_INT. -/
def roundEven (num den : Int) : Int :=
  let f := num / den; let r := num - f * den
  if 2 * r < den then f else if 2 * r > den then f + 1 else if f % 2 = 0 then f else f + 1

/-- A positive tie goes away from zero: 2.5 → 3. -/
theorem tie_pos : roundAway 5 2 = 3 := by decide
/-- A negative tie goes away from zero: −2.5 → −3 (symmetric). -/
theorem tie_neg : roundAway (-5) 2 = -3 := by decide
/-- Half-to-even would give 2 on the same tie, quietly changing the activation — so it is not used. -/
theorem even_differs : roundEven 5 2 = 2 ∧ roundAway 5 2 ≠ roundEven 5 2 := by decide
/-- Off a tie the two rules agree (2.4 → 2), so only ties distinguish them. -/
theorem nontie_agree : roundAway 12 5 = 2 ∧ roundEven 12 5 = 2 := by decide

/-- Clamp to the int8 code range ±127. -/
def clamp127 (v : Int) : Int := if v < -127 then -127 else if v > 127 then 127 else v
/-- Every stored code is in [−127, 127]. -/
theorem clamp_range (v : Int) : -127 ≤ clamp127 v ∧ clamp127 v ≤ 127 := by
  unfold clamp127; by_cases h1 : v < -127 <;> by_cases h2 : v > 127 <;> simp [h1, h2] <;> omega
/-- A code already in range is left unchanged: since |x/s| ≤ 127 by construction, the clamp is a guard only. -/
theorem clamp_id (v : Int) (h : -127 ≤ v ∧ v ≤ 127) : clamp127 v = v := by
  unfold clamp127; by_cases h1 : v < -127 <;> by_cases h2 : v > 127 <;> simp [h1, h2] <;> omega

/-- amax: the largest |x| of the chunk. -/
def amax (xs : List Nat) : Nat := xs.foldl max 0
/-- Every |x_j| is at most amax, hence |x_j|/s = 127·|x_j|/amax ≤ 127. -/
theorem le_amax (xs : List Nat) : ∀ x ∈ xs, x ≤ amax xs := by
  unfold amax
  suffices h : ∀ (a : Nat) (xs : List Nat), (∀ x ∈ xs, x ≤ xs.foldl max a) ∧ a ≤ xs.foldl max a from (h 0 xs).1
  intro a xs; induction xs generalizing a with
  | nil => simp
  | cons y ys ih =>
    have := ih (max a y); simp only [List.foldl_cons, List.mem_cons]
    refine ⟨fun x hx => ?_, by omega⟩
    rcases hx with rfl | hx
    · omega
    · exact this.1 x hx
/-- The scaled magnitude never exceeds 127: 127·x ≤ 127·amax. -/
theorem scaled_le_127 (xs : List Nat) (x : Nat) (hx : x ∈ xs) : 127 * x ≤ 127 * amax xs := by
  have := le_amax xs x hx; omega

/-- The model's chunk count: n/32 chunks of QKA = 32 values. -/
theorem chunks_of_embd : 2560 / 32 = 80 ∧ 2560 % 32 = 0 := by decide

-- § one token or several

/-- One token's accumulator over the blocks of a row. -/
def singleAcc (c : Nat → Nat → Int) (blocks : List Nat) (t : Nat) (a0 : Int) : Int :=
  blocks.foldl (fun acc b => acc + c b t) a0
/-- The multi-token loop: each block is decoded once and every token's accumulator gets its contribution. -/
def multiAcc (c : Nat → Nat → Int) (blocks : List Nat) (accs : List (Nat × Int)) : List (Nat × Int) :=
  blocks.foldl (fun as b => as.map (fun p => (p.1, p.2 + c b p.1))) accs

/-- EACH TOKEN SEES EXACTLY THE SINGLE-TOKEN OPERATIONS, IN THE SAME ORDER: the multi kernel equals the
single-token kernel per token (what expert_multi_test checks bitwise). -/
theorem multi_eq_single (c : Nat → Nat → Int) (blocks : List Nat) (ts : List Nat) (a0 : Nat → Int) :
    multiAcc c blocks (ts.map (fun t => (t, a0 t))) = ts.map (fun t => (t, singleAcc c blocks t (a0 t))) := by
  induction blocks generalizing a0 with
  | nil => simp [multiAcc, singleAcc]
  | cons b bs ih =>
    simp only [multiAcc, singleAcc, List.foldl_cons, List.map_map] at *
    have := ih (fun t => a0 t + c b t)
    simpa [Function.comp_def] using this

/-- The token-count dispatch: 1..7 select their own instantiation, anything larger the 8-token one. -/
def dispatchNT (n : Nat) : Nat := if n ≤ 7 then n else 8
/-- For every window size 1..MAXT = 8 the instantiation computes exactly n tokens. -/
theorem dispatch_exact (n : Nat) (h1 : 1 ≤ n) (h8 : n ≤ 8) : dispatchNT n = n := by
  unfold dispatchNT; split <;> omega
/-- Outside 1..MAXT (or in oracle mode) the multi entry falls back to one token at a time. -/
def multiFallback (oracle : Bool) (n maxT : Nat) : Bool := oracle || n < 1 || n > maxT
/-- In oracle mode the multi kernel is never used. -/
theorem oracle_falls_back (n m : Nat) : multiFallback true n m = true := rfl

-- § oracle (Q8_0) reduction

/-- The oracle's chunk dot: the exact integer Σ c·q minus the chunk's Σ q, before any float conversion. -/
def oracleChunk (r : List (Int × Int)) : Int := codeDot r - actSum r
/-- The oracle's integer partial is exactly the signed row Σ(c−1)q: no rounding before the scale. -/
theorem oracle_exact (r : List (Int × Int)) : oracleChunk r = offsetDot r := (offset_split r).symm

-- § CPU features

/-- The five feature bits read from CPUID leaf 7: EBX 16 (F), 30 (BW), 31 (VL), ECX 11 (VNNI), 1 (VBMI). -/
structure Feat where
  f : Bool
  bw : Bool
  vl : Bool
  vnni : Bool
  vbmi : Bool
/-- Bit k of a register. -/
def bit (r k : Nat) : Bool := (r >>> k) % 2 == 1
/-- Decode the feature bits from EBX and ECX. -/
def decode (ebx ecx : Nat) : Feat := ⟨bit ebx 16, bit ebx 30, bit ebx 31, bit ecx 11, bit ecx 1⟩
/-- The kernel runs only when all five are present. -/
def usable (f : Feat) : Bool := f.f && f.bw && f.vl && f.vnni && f.vbmi

/-- A CPU reporting all five bits is usable. -/
theorem all_bits_usable : usable (decode (2^16 + 2^30 + 2^31) (2^11 + 2^1)) = true := by decide
/-- AVX-512F without VNNI is refused (the narrower gap the message names individually). -/
theorem no_vnni_refused : usable (decode (2^16 + 2^30 + 2^31) (2^1)) = false := by decide
/-- Missing any one feature makes the CPU unusable. -/
theorem missing_one (f : Feat) (h : f.vbmi = false) : usable f = false := by simp [usable, h]

-- § GGUF block geometry

/-- A GGUF Q2_0 block: 2 bytes of fp16 d then 16 code bytes. -/
def q2Block : Nat := 2 + 16
/-- 18 bytes per 64 weights: 2.25 bits per weight (18·8 = 144 = 64·2.25·1). -/
theorem q2_block_bits : q2Block * 8 * 4 = 64 * 9 := by decide
/-- The codes of block b start 2 bytes into it, at b·18 + 2, and end before block b+1. -/
theorem q2_codes_inside (b : Nat) : b * q2Block + 2 + 16 = (b + 1) * q2Block := by
  unfold q2Block; rw [Nat.succ_mul]

-- § fp16 decode

/-- A subnormal fp16 mantissa is normalized by k ≤ 10 left shifts, giving f32 exponent 113 − k ≥ 103 > 0, a
normal f32: h2f represents every fp16 subnormal exactly. -/
theorem subnormal_exponent (k : Nat) (hk : k ≤ 10) : 0 < 127 - 15 + 1 - k ∧ 103 ≤ 127 - 15 + 1 - k := by omega
/-- An fp16 Inf/NaN (exponent 31) maps to f32 exponent 255 with the mantissa shifted by 13. -/
theorem infnan_exponent : 0x7F800000 / 8388608 = 255 := by decide

end Q2ExpertCpuKernel

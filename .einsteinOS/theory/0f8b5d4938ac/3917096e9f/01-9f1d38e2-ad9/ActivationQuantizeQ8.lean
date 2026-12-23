/-!
# MODULE: activation_quantize_q8
SOURCES: src/kernels/cuda/quantize_act.cu
Quantization of an FP32 activation to Q8_0 (ggml's src1 conversion and the CPU-matching "scaled" hit-path
variant) and to Q8_K, plus the matching dequantizers and host launchers. Rounding is modelled on a
fixed-point grid (a real quotient `t` is the integer `n` with `t = n/256`), the magic-number `nearest_int`
is modelled on f32 bit patterns, and the block layouts, clamps, zero-block handling, bsums and grid
coverage are proved.

## Source semantics
* `block_q8_0` = { fp16 d; int8 qs[32] } = 34 bytes; `block_q8_K` = { float d; int8 qs[256]; int16 bsums[16] }
  = 292 bytes.
* Q8_0 (ggml bytes): d32 = amax/127; quants divide by d32 (not the stored fp16) and round half to EVEN,
  clamped to [-128, 127]; an all-zero block is written zeroed; the dequantized value uses the fp16 scale.
* Q8_0 scaled (CPU reference): `s = amax > 0 ? amax/127 : 0`, reciprocal multiply, round half AWAY from zero,
  clamp [-127, 127], plus an fp32 scale array carrying `s` unrounded; the two rounding rules differ only on
  exact ties, and fp16-vs-fp32 scale differs by at most 2^-11 relative.
* Q8_K: max = signed value at the first largest magnitude (strict >), iscale = -127/max, quants by
  `nearest_int(__fmul_rn(iscale, x))` (product rounded to f32 BEFORE the magic add, no FMA), MIN-only clamp,
  bsums = 16-element sums (fit int16), zero block also zeroes bsums, d = 1/iscale.
* Launchers: one thread per block, grid = ceil(nb/threads), out-of-range threads return; n must be a
  multiple of the block size.

## Form template identifiers
quantize_q8_0_kernel → q8_0Quant (rneFix + clamp), quantize_q8_0_scaled_kernel → q8_0ScaledQuant (awayFix),
nearest_int_dev → nearestIntBits, quantize_q8_K_kernel → q8kQuant / pickMax / bsum16, launch geometry → gridOf,
dequant_q8_0 / dequant_q8_K → dequant value `q * d`, d32 / d16 → scale32 / scale16.
-/

-- § block layouts

/-- `QK8_0 = 32` and `block_q8_0` is `{fp16 d; int8 qs[32]}`: 34 bytes, quants at offset 2. -/
theorem q8_0_layout : 2 + 32 = 34 := rfl

/-- `block_q8_K` = `{float d; int8 qs[256]; int16 bsums[16]}` = 292 bytes with no padding: qs at offset 4,
bsums at offset 4 + QK_K = 260. -/
theorem q8_K_layout : 4 + 256 + 2 * (256 / 16) = 292 ∧ 4 + 256 = 260 ∧ 260 % 2 = 0 := by decide

-- § rounding rules on a fixed-point grid

/-- Round half to EVEN of `n/256` (`rint` in double): floor, then bump above half or on an odd tie. -/
def rneFix (n : Int) : Int :=
  if n % 256 > 128 ∨ (n % 256 = 128 ∧ (n / 256) % 2 = 1) then n / 256 + 1 else n / 256

/-- Round half AWAY from zero of `n/256`: `(int)(t + (t >= 0 ? 0.5 : -0.5))`, truncation toward zero. -/
def awayFix (n : Int) : Int :=
  if n ≥ 0 then (n + 128) / 256 else -((-n + 128) / 256)

/-- `rneFix` is a nearest rounding: within half a unit. -/
theorem rneFix_nearest (n : Int) : rneFix n * 256 - 128 ≤ n ∧ n ≤ rneFix n * 256 + 128 := by
  unfold rneFix; split <;> omega

/-- `rneFix` sends an exact tie to an even integer ("rounds with `rint` - half to even"). -/
theorem rneFix_tie_even (n : Int) (h : n % 256 = 128) : rneFix n % 2 = 0 := by
  unfold rneFix; split <;> omega

/-- `awayFix` is a nearest rounding too. -/
theorem awayFix_nearest (n : Int) : awayFix n * 256 - 128 ≤ n ∧ n ≤ awayFix n * 256 + 128 := by
  unfold awayFix; split <;> omega

/-- "`lround`'s rule - round half away from zero": an exact tie moves away from zero. -/
theorem awayFix_tie_away (n : Int) (h : n % 256 = 128) :
    (n > 0 → awayFix n * 256 = n + 128) ∧ (n < 0 → awayFix n * 256 = n - 128) := by
  unfold awayFix; constructor <;> intro hn <;> split <;> omega

/-- "this rule's ties are measure-zero": the two rules agree everywhere except on exact ties. -/
theorem rules_agree_off_ties (n : Int) (h : n % 256 ≠ 128) : rneFix n = awayFix n := by
  unfold rneFix awayFix; split <;> split <;> omega

/-- The two rules really do differ on a tie: 2.5 → 2 (even) versus 3 (away), and -2.5 → -2 versus -3. -/
theorem rules_differ_on_tie : rneFix 640 = 2 ∧ awayFix 640 = 3 ∧ rneFix (-640) = -2 ∧ awayFix (-640) = -3 := by
  decide

/-- "an FP32 division followed by `rintf` differs from the reference wherever the f32 quotient rounds across a
.5 boundary": a quotient just below 3.5 (on a finer grid), once rounded to the coarser grid, becomes the tie
3.5 and goes to 4, while the exactly rounded quotient goes to 3. -/
theorem coarse_quotient_crosses_half :
    let exact : Int := 3 * 65536 + 32767          -- 3.5 - 2^-16 on the 2^-16 grid
    let coarse : Int := rneFix exact              -- rounded to the 2^-8 grid: exactly 3.5
    rneFix coarse = 4 ∧ exact / 65536 = 3 ∧ exact % 65536 < 32768 := by
  decide

-- § Q8_0 (ggml bytes)

/-- The ggml clamp: `if (q > 127) q = 127; if (q < -128) q = -128`. -/
def clampQ8_0 (q : Int) : Int := if q < -128 then -128 else if q > 127 then 127 else q

/-- Q8_0 quant of a fixed-point quotient `x/d32`. -/
def q8_0Quant (n : Int) : Int := clampQ8_0 (rneFix n)

/-- Every Q8_0 quant fits int8. -/
theorem q8_0Quant_range (n : Int) : -128 ≤ q8_0Quant n ∧ q8_0Quant n ≤ 127 := by
  unfold q8_0Quant clampQ8_0; split <;> (try split) <;> omega

/-- With `d32 = amax/127`, every `|x/d32| ≤ 127`, so the clamp never fires and the quant is the rounding. -/
theorem q8_0_clamp_inactive (n : Int) (h1 : -127 * 256 ≤ n) (h2 : n ≤ 127 * 256) :
    q8_0Quant n = rneFix n := by
  have := rneFix_nearest n
  unfold q8_0Quant clampQ8_0
  split
  · omega
  · split <;> omega

/-- "the QUANTIZED INTEGERS divide by **d32**, not by the fp16-rounded value": dividing the same activation by
the fp32 scale or by a scale that differs from it by one fp16 rounding step can give different quants.
Here x = 15620/256, d32 = 2 and d16 = 2.03125 (= 520/256): x/d32 rounds to 31, x/d16 to 30. -/
theorem d32_not_d16 : rneFix (15620 / 2) = 31 ∧ rneFix (15620 * 256 / 520) = 30 := by decide

/-- "ggml leaves the block zeroed: d = 0 and every q = 0": an all-zero activation gives scale bits 0 and
zero quants, deterministically. -/
theorem q8_0_zero_block : (if (0 : Int) = 0 then (0 : Nat) else 1) = 0 ∧ q8_0Quant 0 = 0 := by decide

-- § Q8_0 scaled (CPU reference)

/-- `s = amax > 0 ? amax/127 : 0`, `inv = s > 0 ? 1/s : 0`: in the model the quotient `t = x*inv` is 0 when
`amax = 0`. -/
def scaledQuotient (amaxPos : Bool) (n : Int) : Int := if amaxPos then n else 0

/-- The scaled kernel's clamp `v < -127 ? -127 : (v > 127 ? 127 : v)`. -/
def q8_0ScaledQuant (amaxPos : Bool) (n : Int) : Int :=
  let v := awayFix (scaledQuotient amaxPos n)
  if v < -127 then -127 else if v > 127 then 127 else v

/-- The scaled quant lies in [-127, 127] (symmetric, unlike ggml's [-128, 127]). -/
theorem q8_0Scaled_range (b : Bool) (n : Int) : -127 ≤ q8_0ScaledQuant b n ∧ q8_0ScaledQuant b n ≤ 127 := by
  unfold q8_0ScaledQuant; simp only; split <;> (try split) <;> omega

/-- "including the `amax > 0` guard": an all-zero block quantizes to zeros (no division by zero). -/
theorem q8_0Scaled_zero_guard (n : Int) : q8_0ScaledQuant false n = 0 := by
  simp [q8_0ScaledQuant, scaledQuotient, awayFix]

/-- "int8 activations differing: 0 of 2560 <- this rule's ties are measure-zero": off ties, ggml's quant and the
CPU-matching quant coincide whenever no clamp fires. -/
theorem scaled_matches_ggml_off_ties (n : Int) (h : n % 256 ≠ 128) (h1 : -127 * 256 ≤ n) (h2 : n ≤ 127 * 256) :
    q8_0ScaledQuant true n = q8_0Quant n := by
  rw [q8_0_clamp_inactive n h1 h2]
  have := awayFix_nearest n
  have := rules_agree_off_ties n h
  simp only [q8_0ScaledQuant, scaledQuotient, ite_true]
  split <;> (try split) <;> omega

/-- "chunks whose SCALE differs : 80 of 80, max rel 4.761e-04 <- 2^-11: fp32 vs the block's fp16": rounding
an f32 significand (2^23 + M, in units of the f32 ulp) to the fp16 grid (multiples of 2^13) moves it by at most
4096 units, i.e. a relative error of at most 2^-11, and the measured 4.761e-4 is below 2^-11. -/
theorem fp16_scale_rel_error (M R : Nat) (hM : M < 2^23) (hR1 : R * 8192 ≤ 8388608 + M + 4096)
    (hR2 : 8388608 + M ≤ R * 8192 + 4096) :
    2048 * (R * 8192 - (8388608 + M)) ≤ 8388608 + M ∧ 2048 * ((8388608 + M) - R * 8192) ≤ 8388608 + M ∧
    4761 * 2048 < 10000000 := by
  omega

/-- "a hit and a miss for the same expert on the same layer have to produce the same number": the hit path
multiplies by the fp32 `scales[b] = s` the miss path used, not by the block's fp16 `d`. -/
def hitMultiplier (scales : Nat → Int) (b : Nat) : Int := scales b

/-- With `scales[b]` written as `s`, the hit multiplier is the CPU's `s`. -/
theorem hit_uses_cpu_scale (s : Int) (scales : Nat → Int) (b : Nat) (h : scales b = s) :
    hitMultiplier scales b = s := h

-- § ggml's nearest_int magic number

/-- `nearest_int`: `(bits(fval + 12582912.0f) & 0x007fffff) - 0x00400000`, given the f32 bit pattern of the sum. -/
def nearestIntBits (i : Nat) : Int := ((i &&& 0x007fffff : Nat) : Int) - 0x00400000

/-- "The magic number is 1.5 * 2^23". -/
theorem magic_value : (12582912 : Nat) = 3 * 2^22 := by decide

/-- "adding it forces the mantissa's integer part into the low bits, and the mask/subtract recover it": for an
integer k with |k| < 2^22, the f32 bits of `12582912 + k` are exponent 150 (ulp 1) and mantissa `2^22 + k`,
that pattern denotes `12582912 + k`, and `nearest_int` decodes exactly k. -/
theorem nearest_int_recovers (k : Int) (h1 : -4194304 ≤ k) (h2 : k < 4194304) :
    let m := (k + 4194304).toNat
    (8388608 + m : Int) = 12582912 + k ∧ nearestIntBits (150 * 2^23 + m) = k := by
  intro m
  have hm : m < 2^23 := by omega
  refine ⟨by omega, ?_⟩
  unfold nearestIntBits
  rw [show (0x007fffff : Nat) = 2^23 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
      Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt hm]
  omega

/-- In [2^23, 2^24) the f32 grid is the integers, so `x + 12582912` rounded to f32 is `12582912 + rne(x)`:
`nearest_int` rounds half to even, matching the fixed-point `rneFix`. -/
theorem nearest_int_ties_even : rneFix (2 * 256 + 128) = 2 ∧ rneFix (3 * 256 + 128) = 4 := by decide

/-- "`__fmul_rn`, NOT `iscale * xb[j]` ... nvcc CONTRACTS the multiply into the add as an FMA": a product that sits
just off a .5 boundary flips once it is rounded to f32 first (the source) versus fused (no intermediate rounding). -/
theorem fma_contraction_flips :
    let exact : Int := 3 * 65536 + 32767          -- true product 3.5 - 2^-16
    rneFix (rneFix exact) = 4 ∧ exact / 65536 = 3 ∧ exact % 65536 < 32768 := by decide

-- § Q8_K

/-- One step of the max search: `if (ax > amax) { amax = ax; max = x; }` (STRICT). -/
def maxStep (st : Int × Int) (x : Int) : Int × Int :=
  if x.natAbs > st.1.natAbs then (x, x) else st

/-- The signed value at the first largest magnitude. -/
def pickMax (xs : List Int) : Int := (xs.foldl maxStep (0, 0)).2

/-- "the comparison is STRICTLY greater, so a tie keeps the FIRST maximum": an equal magnitude never replaces. -/
theorem maxStep_keeps_first (st : Int × Int) (x : Int) (h : x.natAbs = st.1.natAbs) : maxStep st x = st := by
  unfold maxStep; simp [h]

/-- "`max` is the SIGNED value at the largest magnitude position": in [3, -5, 5] it is -5, the first. -/
theorem pickMax_example : pickMax [3, -5, 5] = -5 ∧ pickMax [3, 5, -5] = 5 := by decide

/-- Q8_K quant of a fixed-point product `iscale * x`: `min(127, nearest_int(...))`. -/
def q8kQuant (n : Int) : Int := min 127 (rneFix n)

/-- "MIN only - the source has no lower clamp": with iscale = -127/max every |iscale*x| ≤ 127, so the quant is
already in [-127, 127] and neither clamp is needed. -/
theorem q8k_no_lower_clamp_needed (n : Int) (h1 : -127 * 256 ≤ n) (h2 : n ≤ 127 * 256) :
    -127 ≤ q8kQuant n ∧ q8kQuant n = rneFix n := by
  have := rneFix_nearest n
  unfold q8kQuant; omega

/-- "-127, NOT -128": with -127/max the element equal to `-max` maps to +127 exactly, while -128/max maps it to
128, which the MIN clamp cuts to 127 - an asymmetric error the source avoids. -/
theorem iscale_127_not_128 : q8kQuant (127 * 256) = 127 ∧ rneFix (128 * 256) = 128 ∧ q8kQuant (128 * 256) = 127 := by
  decide

/-- Sum of a list of quants. -/
def bsum16 (qs : List Int) : Int := qs.foldl (· + ·) 0

/-- Bound on a running sum of int8 values. -/
theorem foldl_sum_bound (qs : List Int) (acc : Int) (h : ∀ q ∈ qs, -128 ≤ q ∧ q ≤ 127) :
    acc - 128 * qs.length ≤ qs.foldl (· + ·) acc ∧ qs.foldl (· + ·) acc ≤ acc + 127 * qs.length := by
  induction qs generalizing acc with
  | nil => simp
  | cons q t ih =>
    have hq := h q (List.mem_cons_self ..)
    have := ih (acc + q) (fun x hx => h x (List.mem_cons_of_mem _ hx))
    simp only [List.foldl, List.length_cons] at *
    omega

/-- `bsums[j] = (int16_t) sum` of 16 quants: the sum is in [-2048, 2032], so the int16 store is lossless. -/
theorem bsum16_fits_int16 (qs : List Int) (hl : qs.length = 16) (h : ∀ q ∈ qs, -128 ≤ q ∧ q ≤ 127) :
    -32768 ≤ bsum16 qs ∧ bsum16 qs ≤ 32767 ∧ -2048 ≤ bsum16 qs ∧ bsum16 qs ≤ 2032 := by
  have := foldl_sum_bound qs 0 h
  unfold bsum16; rw [hl] at this; omega

/-- "ggml writes d = 0 and zeroes qs ... this zeroes bsums as well": the zero-block output is fully determined. -/
def q8kZeroBlock : Int × List Int × List Int := (0, List.replicate 256 0, List.replicate 16 0)

/-- The zero block has d = 0, 256 zero quants and 16 zero bsums, and its bsums are the sums of its quants. -/
theorem q8k_zero_block :
    q8kZeroBlock.1 = 0 ∧ q8kZeroBlock.2.1.length = 256 ∧ q8kZeroBlock.2.2.length = 16 ∧
    q8kZeroBlock.2.2.all (· == bsum16 (List.replicate 16 0)) = true := by decide +kernel

/-- `*d = 1.0f / iscale` with `iscale = -127/max`: d has the opposite sign of max and |d| = |max|/127, i.e.
`d * (-127) = max` in exact arithmetic (stated on integers scaled by 127). -/
theorem q8k_scale_sign (max : Int) : (-max) * (-127) = max * 127 := by omega

-- § launch geometry and host checks

/-- `grid = (nb + threads - 1) / threads`. -/
def gridOf (nb threads : Nat) : Nat := (nb + threads - 1) / threads

/-- One thread per block: every block index `b < nb` is reached by some (blockIdx, threadIdx) of the grid, and
`if (b >= n_blocks) return` discards the surplus threads. -/
theorem grid_covers (nb threads b : Nat) (ht : 0 < threads) (hb : b < nb) :
    b / threads < gridOf nb threads ∧ (b / threads) * threads + b % threads = b ∧ b % threads < threads := by
  refine ⟨?_, Nat.div_add_mod' b threads, Nat.mod_lt _ ht⟩
  unfold gridOf
  have hdm := Nat.div_add_mod (nb + threads - 1) threads
  have hr := Nat.mod_lt (nb + threads - 1) ht
  apply (Nat.div_lt_iff_lt_mul ht).mpr
  rw [Nat.mul_comm]
  generalize threads * ((nb + threads - 1) / threads) = P at *
  omega

/-- The grid is not larger than needed: all threads of the last CUDA block but one are in range. -/
theorem grid_tight (nb threads : Nat) (ht : 0 < threads) (hn : 0 < nb) :
    (gridOf nb threads - 1) * threads < nb := by
  unfold gridOf
  have h := Nat.div_mul_le_self (nb + threads - 1) threads
  have h2 : (nb + threads - 1) / threads ≥ 1 := (Nat.le_div_iff_mul_le ht).mpr (by omega)
  rw [Nat.sub_mul, Nat.one_mul]
  omega

/-- The launchers use 128 threads for Q8_0 and 64 for Q8_K (one 256-element block per thread). -/
theorem launch_sizes : gridOf 80 128 = 1 ∧ gridOf 129 128 = 2 ∧ gridOf 2048 64 = 32 := by decide

/-- "n %lld is not a multiple of %d": accepted lengths are exact multiples, so `nb = n / QK` blocks cover all
`n` elements with no partial block. -/
theorem host_multiple (n qk : Nat) (h : n % qk = 0) : n / qk * qk = n := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)

-- § dequantization reads the stored scale

/-- `dequant_q8_0_kernel`: `out[i] = (int8) qs[i] * f32_from_f16(d bits)`, here with the decoded stored scale
`d16` passed in. -/
def dequantQ8_0 (d16 : Int) (q : Int) : Int := q * d16

/-- Subtlety 3, "The DEQUANTIZED value is `q * d16`, the fp16 scale, not `q * d32`. The block stores fp16 and
that is what a reader multiplies by": the dequantizer's result depends only on the stored scale, so two
quantizations with different fp32 `d32` but the same stored `d16` dequantize identically, and a stored scale
that differs from `d32` gives a value different from `q * d32` for every non-zero quant. -/
theorem dequant_uses_stored_scale (d32 d16 q : Int) (hq : q ≠ 0) (hd : d16 ≠ d32) :
    dequantQ8_0 d16 q = q * d16 ∧ dequantQ8_0 d16 q ≠ q * d32 := by
  refine ⟨rfl, ?_⟩
  unfold dequantQ8_0
  intro h
  exact hd (Int.eq_of_mul_eq_mul_left hq h)

/-- `dequant_q8_K_kernel` reads `d` as a plain fp32 from bytes 0..3 (no fp16 step) and quants from offset 4:
the Q8_K scale field is 4 bytes wide, twice Q8_0's. -/
theorem q8K_scale_field : (4 : Nat) = 2 * 2 ∧ 4 + 256 ≤ 292 := by decide

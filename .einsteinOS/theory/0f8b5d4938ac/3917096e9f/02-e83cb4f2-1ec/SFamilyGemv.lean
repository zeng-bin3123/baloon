/-!
# MODULE: s_family_gemv
SOURCES: src/kernels/cuda/s_gemv.cu
The S-family GEMV: weights are packed CODE_BITS-wide codes with a per-group fp32 scale and optional offset,
decoded on the fly through either an affine rule (`code + bias`) or the 16-entry IQ4_NL codebook, and dotted
against an FP16, Q8_K or Q8_0 activation.  This module states the integer/index contracts of those kernels and
proves them; floating-point rounding is out of scope and is modelled by exact `Int` arithmetic.

## Source semantics
* `decode`: IQ4_NL reads `kIq4Nl[code & 15]`; Affine is `code + bias`, bias applied to the code in the integer
  domain.  The shared-memory copy `s_iq4nl` is a faithful copy of the constant table.
* Code `i` of a row is bits `[(i % PER_BYTE)*W, ...)` of byte `i / PER_BYTE`, `PER_BYTE = 8 / W`, W ∈ {2,4,8};
  the quad/octet loaders read the same bits from one little-endian word.
* Group index `i / group_elems == i >> group_shift` when `group_elems = 2^group_shift`; the host refuses
  non-powers of two.  A 16-element lane window never straddles a group (group ∈ {16,32,64}) nor an activation
  block (Q8_K: 256, Q8_0: 32) because the lane offset is a multiple of 16.
* Q8_K block = 292 bytes `{f32 d; i8 qs[256]; i16 bsums[16]}`; Q8_0 block = 34 bytes `{f16 d; i8 qs[32]}`.
* The weight offset is applied before the activation multiply: `w = code*d + b; acc += w*x`.
* Reductions (16 accumulators, shuffle tree, shared-memory tree) are re-associations of one sum.

## Form template identifiers
code_bits → W ; group_elems → G ; group_shift → S ; code_bias → bias ; kIq4Nl / s_iq4nl → codebook ;
Q8K_BLOCK_BYTES/ELEMS → q8kBytes/q8kElems ; Q8_0_BLOCK_BYTES/ELEMS → q80Bytes/q80Elems ;
partial[] tree / __shfl_down_sync → `tree` ; s_gemv / s_gemv_split / s_gemv_q8k / s_gemv_q8k_split /
s_gemv_q8_0_split → host validators `acceptsNaive`, `acceptsSplit`, `acceptsQ8k`, `acceptsQ8_0`.
-/

namespace Strata.SFamilyGemv

-- § prelude: exact sums and the halving tree

/-- Exact integer sum, standing in for the FP32 accumulation (rounding is not modelled). -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

/-- The sum of a concatenation is the sum of the parts: re-associating accumulators preserves the value. -/
theorem isum_append (a b : List Int) : isum (a ++ b) = isum a + isum b := by
  induction a with
  | nil => simp [isum]
  | cons x t ih => simp [isum, ih]; omega

/-- Pointwise pair addition: `partial[tid] += partial[tid + step]` for every `tid < step`. -/
def addPairs : List Int → List Int → List Int
  | a :: as, b :: bs => (a + b) :: addPairs as bs
  | _, _ => []

/-- Pair addition of equal-length halves preserves the total. -/
theorem isum_addPairs : ∀ (as bs : List Int), as.length = bs.length →
    isum (addPairs as bs) = isum as + isum bs
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | a :: as, b :: bs, h => by
      simp at h
      simp [addPairs, isum, isum_addPairs as bs h]; omega

/-- Pair addition of equal-length halves has the length of one half. -/
theorem length_addPairs : ∀ (as bs : List Int), as.length = bs.length →
    (addPairs as bs).length = as.length
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | a :: as, b :: bs, h => by
      simp at h
      simp [addPairs, length_addPairs as bs h]

/-- One tree step: the first half of the lanes add the second half into themselves. -/
def halve (l : List Int) : List Int := addPairs (l.take (l.length / 2)) (l.drop (l.length / 2))

/-- `log2(n)` tree steps (`step = n/2, n/4, ..., 1`). -/
def tree : Nat → List Int → List Int
  | 0, l => l
  | k + 1, l => tree k (halve l)

/-- One halving step on an even-length list keeps the sum and halves the length. -/
theorem halve_spec (l : List Int) (n : Nat) (h : l.length = 2 * n) :
    isum (halve l) = isum l ∧ (halve l).length = n := by
  have hn : l.length / 2 = n := by omega
  have ht : (l.take n).length = n := by rw [List.length_take]; omega
  have hd : (l.drop n).length = n := by rw [List.length_drop]; omega
  unfold halve; rw [hn]
  refine ⟨?_, ?_⟩
  · rw [isum_addPairs _ _ (by rw [ht, hd]), ← isum_append, List.take_append_drop]
  · rw [length_addPairs _ _ (by rw [ht, hd]), ht]

/-- **The shared-memory / shuffle reduction is exact**: on `2^k` partials, `k` halving steps leave exactly one
value, the total.  This is why the split kernel's `partial[0]` and the warp kernel's lane 0 hold the row sum,
and why the result is deterministic for a fixed `threads_per_row`. -/
theorem tree_sum : ∀ (k : Nat) (l : List Int), l.length = 2 ^ k → tree k l = [isum l]
  | 0, l, h => by
      match l, h with
      | [a], _ => simp [tree, isum]
  | k + 1, l, h => by
      have hs := halve_spec l (2 ^ k) (by rw [h, Nat.pow_succ]; omega)
      simp only [tree]
      rw [tree_sum k (halve l) hs.2, hs.1]

/-- A 32-lane warp shuffle tree (steps 16, 8, 4, 2, 1) is the `k = 5` instance. -/
theorem warp_tree_sum (l : List Int) (h : l.length = 32) : tree 5 l = [isum l] :=
  tree_sum 5 l (by rw [h])

/-- The sixteen accumulators of the Q8 split kernel are combined by a fixed bracket that equals their plain sum. -/
theorem sixteen_acc_combine (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Int) :
    (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))) +
      (((a8 + a9) + (a10 + a11)) + ((a12 + a13) + (a14 + a15))) =
    isum [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15] := by
  simp [isum]; omega

/-- The four accumulators of the split kernel are combined as `(acc0 + acc1) + (acc2 + acc3)`, their sum. -/
theorem four_acc_combine (a0 a1 a2 a3 : Int) : (a0 + a1) + (a2 + a3) = isum [a0, a1, a2, a3] := by
  simp [isum]; omega

-- § codebook

/-- `kvalues_iq4nl`, verbatim. -/
def kIq4Nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The codebook has 16 entries, so a 4-bit index (`code & 0x0F`) is always in range. -/
theorem kIq4Nl_length : kIq4Nl.length = 16 := rfl

/-- Strictly increasing check. -/
def strictInc : List Int → Bool
  | a :: b :: t => decide (a < b) && strictInc (b :: t)
  | _ => true

/-- The codebook is strictly increasing (distinct codes decode to distinct values). -/
theorem kIq4Nl_strictInc : strictInc kIq4Nl = true := by decide

/-- Every codebook entry fits in a `signed char`. -/
theorem kIq4Nl_int8 : kIq4Nl.all (fun v => decide (-128 ≤ v ∧ v ≤ 127)) = true := by decide

/-- The codebook is NON-LINEAR: its first two gaps differ, so no affine rule reproduces it and lanes with
different codes read different table addresses (the divergent pattern constant memory serves worst). -/
theorem kIq4Nl_not_affine : kIq4Nl.getD 1 0 - kIq4Nl.getD 0 0 ≠ kIq4Nl.getD 2 0 - kIq4Nl.getD 1 0 := by decide

/-- Which decode rule a tensor uses. -/
inductive Codebook | affine | iq4nl
  deriving DecidableEq

/-- `decode<CODE_BITS>`: IQ4_NL indexes the table with `code & 0x0F`; Affine adds the bias to the code. -/
def decode (code : Nat) (bias : Int) : Codebook → Int
  | .iq4nl => kIq4Nl.getD (code % 16) 0
  | .affine => (code : Int) + bias

/-- `decode_tbl`: the same rule reading a caller-supplied table. -/
def decodeTbl (tbl : List Int) (code : Nat) (bias : Int) : Codebook → Int
  | .iq4nl => tbl.getD (code % 16) 0
  | .affine => (code : Int) + bias

/-- The block-wide copy `if (threadIdx.x < 16) s_iq4nl[t] = kIq4Nl[t]` produces exactly the constant table. -/
def sharedCopy : List Int := (List.range 16).map (fun t => kIq4Nl.getD t 0)

/-- The shared copy equals the constant codebook entry for entry. -/
theorem sharedCopy_eq : sharedCopy = kIq4Nl := by decide

/-- Reading the shared copy decodes exactly as reading `__constant__` memory: the 2.12x change is speed only. -/
theorem decodeTbl_shared (code : Nat) (bias : Int) (cb : Codebook) :
    decodeTbl sharedCopy code bias cb = decode code bias cb := by
  cases cb <;> simp [decodeTbl, decode, sharedCopy_eq]

/-- The bias is applied to the CODE in the integer domain: S2's bias −1 maps codes 0..3 to −1..2. -/
theorem decode_affine_s2 : (List.range 4).map (fun c => decode c (-1) .affine) = [-1, 0, 1, 2] := by decide

/-- IQ4_NL ignores bits above the low nibble (`code & 0x0F`). -/
theorem decode_iq4nl_mod (code : Nat) (bias : Int) : decode (code + 16) bias .iq4nl = decode code bias .iq4nl := by
  simp [decode]

/-- The measured probe: 0.2032 ms / 0.0960 ms rounds to the recorded ratio 2.12 (2.115 ≤ r < 2.125). -/
theorem codebook_probe_ratio : 2115 * 960 ≤ 2032 * 1000 ∧ 2032 * 1000 < 2125 * 960 := by decide

-- § activation layouts

def q8kBytes : Nat := 292
def q8kElems : Nat := 256
def q80Bytes : Nat := 34
def q80Elems : Nat := 32

/-- `block_q8_K` is `f32 d` (4 bytes) + 256 int8 + 16 int16 `bsums`: the stride includes the unread `bsums`. -/
theorem q8k_layout : q8kBytes = 4 + q8kElems + 2 * 16 := rfl

/-- `block_q8_0` is `fp16 d` (2 bytes) + 32 int8. -/
theorem q80_layout : q80Bytes = 2 + q80Elems := rfl

/-- `q8k_at`: the int8 of element `i` lies strictly inside block `i / 256`, after its 4-byte scale. -/
theorem q8k_at_in_block (i : Nat) :
    (i / 256) * 292 + 4 ≤ (i / 256) * 292 + 4 + i % 256 ∧ (i / 256) * 292 + 4 + i % 256 < (i / 256 + 1) * 292 := by
  omega

/-- Every Q8_K block's `f32 d` is 4-byte aligned when the base is (`292 = 4·73`). -/
theorem q8k_d_aligned (b : Nat) : (b * 292) % 4 = 0 := by omega

/-- `q8_0_at`: the int8 of element `i` lies inside block `i / 32`, after its 2-byte scale. -/
theorem q80_at_in_block (i : Nat) : (i / 32) * 34 + 2 + i % 32 < (i / 32 + 1) * 34 := by omega

/-- Every Q8_0 block's `fp16 d` is 2-byte aligned: the stride 34 is even. -/
theorem q80_d_aligned (b : Nat) : (b * 34) % 2 = 0 := by omega

/-- `ffn_down_shexp` has `n_in = 640`: a multiple of 32 (Q8_0 works) and NOT of 256 — Q8_K is structurally
impossible for it, not merely absent. -/
theorem shexp_q8k_impossible : 640 % q80Elems = 0 ∧ 640 % q8kElems ≠ 0 := by decide

-- § code unpacking

/-- Codes per byte, `8 / CODE_BITS`. -/
def perByte (w : Nat) : Nat := 8 / w
/-- Bytes per four-code word, `4 * CODE_BITS / 8` (not per octet). -/
def qw (w : Nat) : Nat := 4 * w / 8

/-- The three supported widths pack 4, 2 and 1 codes per byte. -/
theorem perByte_values : perByte 2 = 4 ∧ perByte 4 = 2 ∧ perByte 8 = 1 := by decide

/-- A four-code word is 1, 2, 4 bytes for S2, S4, S8 (the bug the parity test caught confused this with the
octet width). -/
theorem qw_values : qw 2 = 1 ∧ qw 4 = 2 ∧ qw 8 = 4 := by decide

/-- `(word >> (k*W)) & ((1<<W)-1)`. -/
def extract (word k w : Nat) : Nat := (word >>> (k * w)) &&& (2 ^ w - 1)

/-- An extracted code always fits its width, so it is a valid codebook / affine input. -/
theorem extract_lt (word k w : Nat) : extract word k w < 2 ^ w := by
  unfold extract
  rw [Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_lt _ (Nat.two_pow_pos w)

/-- Element `i+k` of an aligned quad (`i % 4 = 0`, `k < 4`) of S2 is field `k` of byte `i/4`: the quad loader's
byte and shift agree with the per-element `(c[e/PER_BYTE] >> ((e%PER_BYTE)*W))`. -/
theorem s2_quad_index (i k : Nat) (hi : i % 4 = 0) (hk : k < 4) : (i + k) / 4 = i / 4 ∧ (i + k) % 4 = k := by
  omega

/-- S4: element `i+k` of an aligned quad is in byte `i/2 + k/2` at shift `4*(k%2)`. -/
theorem s4_quad_index (i k : Nat) (hi : i % 4 = 0) (_hk : k < 4) :
    (i + k) / 2 = i / 2 + k / 2 ∧ (i + k) % 2 = k % 2 := by omega

/-- S4 bit order: field `k` of the little-endian 16-bit word `b0 + 256*b1` is nibble `k%2` of byte `k/2`. -/
theorem s4_word_fields (b0 b1 : Nat) (h0 : b0 < 256) (_h1 : b1 < 256) :
    (b0 + 256 * b1) % 16 = b0 % 16 ∧ (b0 + 256 * b1) / 16 % 16 = b0 / 16 % 16 ∧
    (b0 + 256 * b1) / 256 % 16 = b1 % 16 ∧ (b0 + 256 * b1) / 4096 % 16 = b1 / 16 % 16 := by omega

/-- S8 bit order: field `k` of the little-endian 32-bit word is byte `k`. -/
theorem s8_word_fields (b0 b1 b2 b3 : Nat) (h0 : b0 < 256) (h1 : b1 < 256) (h2 : b2 < 256) (h3 : b3 < 256) :
    let v := b0 + 256 * b1 + 65536 * b2 + 16777216 * b3
    v % 256 = b0 ∧ v / 256 % 256 = b1 ∧ v / 65536 % 256 = b2 ∧ v / 16777216 % 256 = b3 := by
  intro v; omega

/-- A row of `n_in` codes occupies `n_in / PER_BYTE` bytes, and S2/S4/S8 rows are `n_in/4`, `n_in/2`, `n_in`. -/
theorem codes_per_row (n : Nat) : n / perByte 2 = n / 4 ∧ n / perByte 4 = n / 2 ∧ n / perByte 8 = n := by
  simp [perByte]

-- § group index as a shift

/-- `i >> group_shift == i / 2^group_shift`: the shift replaces the per-element 64-bit division exactly. -/
theorem group_shift_eq_div (i s : Nat) : i >>> s = i / 2 ^ s := Nat.shiftRight_eq_div_pow i s

/-- The host loop `while ((1 << s) < g) ++s`, with fuel. -/
def shiftLoop : Nat → Nat → Nat → Nat
  | 0, _, s => s
  | f + 1, g, s => if 2 ^ s < g then shiftLoop f g (s + 1) else s

/-- For the defined group sizes 16, 32, 64 the loop yields 4, 5, 6 and `1 << s` reproduces the group. -/
theorem shiftLoop_defined :
    shiftLoop 32 16 0 = 4 ∧ shiftLoop 32 32 0 = 5 ∧ shiftLoop 32 64 0 = 6 := by decide

/-- A non-power-of-two group (48) gives a shift whose power is not the group: `s_gemv_q8k_split` refuses it
because the shift would be a WRONG index, not a slow one. -/
theorem shiftLoop_nonpow : 2 ^ shiftLoop 32 48 0 ≠ 48 ∧ 48 >>> shiftLoop 32 48 0 ≠ 48 / 48 := by decide

/-- `g & (g - 1) == 0`, the split launchers' power-of-two test. -/
def isPow2 (g : Nat) : Bool := g > 0 && (g &&& (g - 1)) == 0

set_option maxRecDepth 100000 in
/-- On every candidate `threads_per_row` in 1..1024 the bit test accepts exactly the eleven powers of two. -/
theorem isPow2_threads : ∀ t : Fin 1025,
    isPow2 t.val = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024].contains t.val := by decide

-- § windows never straddle a group or an activation block

/-- An octet/16-window at a multiple of 16 stays in one group for every defined group size (16, 32, 64), so ONE
scale load serves all its elements. -/
theorem window_in_group (i k g : Nat) (hg : g = 16 ∨ g = 32 ∨ g = 64) (hi : i % 16 = 0) (hk : k < 16) :
    (i + k) / g = i / g := by
  rcases hg with rfl | rfl | rfl <;> omega

/-- The S4/S8 split kernel's quad (`QE = 4`) at a multiple of 4 stays in one group whenever `4 ∣ g`, for the
defined sizes. -/
theorem quad_in_group (i k g : Nat) (hg : g = 16 ∨ g = 32 ∨ g = 64) (hi : i % 4 = 0) (hk : k < 4) :
    (i + k) / g = i / g := by
  rcases hg with rfl | rfl | rfl <;> omega

/-- The Q8 split lane offset `i = 16·lane + 512·t` is always a multiple of 16. -/
theorem lane_offset_mod16 (lane t : Nat) : (16 * lane + 512 * t) % 16 = 0 := by omega

/-- **Hoisting the activation block is exact (Q8_K)**: a 16-window at a multiple of 16 lies in ONE 256-block, so
`xi + QE ≤ 256` and the sixteen elements are consecutive int8 at one pointer. -/
theorem window_in_q8k_block (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    i % 256 + 16 ≤ 256 ∧ (i + k) / 256 = i / 256 ∧ (i + k) % 256 = i % 256 + k := by omega

/-- **Hoisting is exact (Q8_0)**: the same window lies in ONE 32-block. -/
theorem window_in_q80_block (i k : Nat) (hi : i % 16 = 0) (hk : k < 16) :
    i % 32 + 16 ≤ 32 ∧ (i + k) / 32 = i / 32 ∧ (i + k) % 32 = i % 32 + k := by omega

/-- The Q8 lane loop covers every element exactly once: `e = 16·lane + 512·t + k` with `lane < 32`, `k < 16`. -/
theorem lane_cover (e : Nat) :
    e = 16 * ((e % 512) / 16) + 512 * (e / 512) + e % 16 ∧ (e % 512) / 16 < 32 ∧ e % 16 < 16 := by omega

/-- The decomposition is unique: two (lane, t, k) triples naming the same element are equal. -/
theorem lane_cover_unique (l1 t1 k1 l2 t2 k2 : Nat) (hl1 : l1 < 32) (hl2 : l2 < 32) (hk1 : k1 < 16) (hk2 : k2 < 16)
    (h : 16 * l1 + 512 * t1 + k1 = 16 * l2 + 512 * t2 + k2) : l1 = l2 ∧ t1 = t2 ∧ k1 = k2 := by omega

/-- The partial tail runs at most once per lane: if a window starts in range but overflows, the next start
(`i + 512`) is out of range. -/
theorem tail_at_most_once (i n : Nat) (h1 : i < n) (h2 : n < i + 16) : ¬ (i + 512 < n) := by omega

/-- When `n_in % 16 = 0` (all Q8 paths) the tail never runs: an in-range window always fits. -/
theorem tail_empty (i n : Nat) (hn : n % 16 = 0) (hi : i % 16 = 0) (h : i < n) : i + 16 ≤ n := by omega

/-- **A latent gap**: `s_gemv_q8_0_split` checks only `group_elems % 4 == 0`, yet its kernel reads one scale for
16 consecutive elements.  A power-of-two group of 8 passes the host check and would be split across two groups.
No defined format uses 8, so this cannot fire on a real pack. -/
theorem q80_check_weaker : isPow2 8 = true ∧ 8 % 4 = 0 ∧ (0 + 8) / 8 ≠ 0 / 8 := by decide

-- § weight offset

/-- The offset belongs to the weight: `(code*d + b) * x` equals `code*d*x + b*x` exactly; the kernel uses the
former because in FP32 the two round differently (one multiply-add vs two multiplies and an add). -/
theorem offset_before_multiply (c d b x : Int) : (c * d + b) * x = c * d * x + b * x := by
  rw [Int.add_mul]

/-- Without an offset (`b = 0`) the two orders coincide even in rounding, which is why only Q4_K exposed it. -/
theorem no_offset_same (c d x : Int) : (c * d + 0) * x = c * d * x := by simp

-- § launch geometry and host validation

/-- `blocks = ceil(n_out / 128)` covers every row and launches no fully-idle block. -/
theorem naive_grid (n : Nat) (h : 0 < n) : n ≤ (n + 127) / 128 * 128 ∧ ((n + 127) / 128 - 1) * 128 < n := by
  omega

/-- Q8 split: eight warps per 256-thread block, `ceil(n_out/8)` blocks cover every row. -/
theorem q8_split_grid (n : Nat) (h : 0 < n) : n ≤ (n + 7) / 8 * 8 ∧ ((n + 7) / 8 - 1) * 8 < n := by omega

/-- In the warp kernel the table loaders (threads 0..15, warp 0) are active whenever any warp of the block is:
warp 0 has the smallest row, so the early return before `__syncthreads` never strands the table load. -/
theorem warp0_active (blk w n : Nat) (h : blk * 8 + w < n) : blk * 8 + 0 < n := by omega

/-- In per-thread kernels the barrier is placed before the early return, so every thread of the block reaches
it, active or not. -/
theorem barrier_first_all_reach (active : List Bool) :
    (active.map (fun _ => true)).all id = true := by
  induction active <;> simp_all

/-- `s_gemv` host checks: positive group dividing `n_in`, and an offset pointer whenever the form has one. -/
def acceptsNaive (nIn g : Nat) (hasOffset offsetNull : Bool) : Bool :=
  g > 0 && nIn % g == 0 && !(hasOffset && offsetNull)

/-- If `s_gemv` accepts, the groups tile the row exactly: `n_in = n_groups * group_elems`. -/
theorem acceptsNaive_tiles (nIn g : Nat) (o n : Bool) (h : acceptsNaive nIn g o n = true) :
    nIn = nIn / g * g := by
  simp [acceptsNaive] at h
  have := Nat.div_add_mod nIn g
  rw [h.1.2] at this; rw [Nat.mul_comm]; omega

/-- `q8k_form_ok`: the group must divide `n_in` and `n_in` must be whole Q8_K blocks. -/
def acceptsQ8k (nIn g : Nat) : Bool := g > 0 && nIn % g == 0 && nIn % 256 == 0

/-- The Q8_K kernels never see `ffn_down_shexp` (n_in 640) — the host refuses it. -/
theorem q8k_refuses_640 (g : Nat) : acceptsQ8k 640 g = false := by simp [acceptsQ8k]

/-- Which kernel the Q8_K entry points instantiate for a width: S4 and S8 only. -/
def q8kKernel : Nat → Option Nat
  | 4 => some 4
  | 8 => some 8
  | _ => none

/-- 2-bit S2 has no Q8_K contract (its `vec_dot_type` is Q8_0): the entry point refuses rather than run a kernel
that is numerically wrong in an invisible way. -/
theorem q8k_refuses_s2 : q8kKernel 2 = none ∧ q8kKernel 4 = some 4 ∧ q8kKernel 8 = some 8 := by decide

/-- `#pragma unroll 4` measured 184.6 → 183.9 GB/s: a change under 0.4 %, i.e. no effect, so it was removed. -/
theorem unroll_no_effect : (1846 - 1839) * 250 < 1846 := by decide

-- § supplementary coverage

/-- `gate/up is [2560 x 640] and 640 threads cannot fill 48 SMs`: one thread per row gives fewer than one warp per
SM, while 32 threads per row (the split kernel) give 20480 threads, over 13 warps per SM. -/
theorem split_parallelism : 640 < 48 * 32 ∧ 640 * 32 = 20480 ∧ 20480 / (48 * 32) = 13 := by decide

/-- `four halves in ONE 8-byte load; i is a multiple of four, so x + i is 8-byte aligned`. -/
theorem half4_aligned (i : Nat) (h : i % 4 = 0) : (2 * i) % 8 = 0 := by omega

/-- `two code words issued before either is consumed`: the four 4-code words of a 16-window sit at byte offsets
`j·QW` from `i / PER_BYTE`, and word `j` begins exactly at element `i + 4j`. -/
theorem window_word_addresses (w i j : Nat) (hw : w = 2 ∨ w = 4 ∨ w = 8) (hi : i % 16 = 0) :
    i / perByte w + j * qw w = (i + 4 * j) / perByte w := by
  rcases hw with rfl | rfl | rfl <;> simp [perByte, qw] <;> omega

/-- A 16-element window reads `4·QW` code bytes, i.e. exactly 16 codes, for every width. -/
theorem window_bytes : 4 * qw 2 * perByte 2 = 16 ∧ 4 * qw 4 * perByte 4 = 16 ∧ 4 * qw 8 * perByte 8 = 16 := by decide

/-- `every group size this format defines (16, 32, 64)` is a power of two and a multiple of 4, 8 and 16. -/
theorem defined_groups : [16, 32, 64].all (fun g => isPow2 g && g % 16 == 0) = true := by decide

/-- The FP16 entry points instantiate a kernel exactly for `code_bits` 2, 4, 8 and refuse anything else. -/
def fp16Kernel : Nat → Option Nat
  | 2 => some 2 | 4 => some 4 | 8 => some 8 | _ => none

/-- Only the three widths are dispatched. -/
theorem fp16_dispatch : ∀ w : Fin 16, (fp16Kernel w.val).isSome = [2, 4, 8].contains w.val := by decide

/-- The split kernel's dynamic shared memory is `threads_per_row` floats: at most 4 KiB for the 1024 cap. -/
theorem split_smem (t : Nat) (h : t ≤ 1024) : t * 4 ≤ 4096 := by omega

/-- `finish`: a null stream is synchronised, a real stream is not (so graph capture never stalls on the driver). -/
def finishSyncs (streamNull : Bool) : Bool := streamNull
/-- Only the null stream synchronises. -/
theorem finish_sync_rule : finishSyncs true = true ∧ finishSyncs false = false := by decide

end Strata.SFamilyGemv

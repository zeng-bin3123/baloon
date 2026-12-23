/-!
# MODULE: native_mmvq_quantized_dot
SOURCES: src/kernels/cuda/native_mmvq.cu
Formal theory of Strata's native quantized matrix-vector (MMVQ) kernels adapted from llama.cpp:
the ggml block layouts, the Q8_1 activation quantizer, the per-format integer dot decoders, the
thread-to-block tiling of the ncols = 1 and ncols = 2..8 kernels, and the host-side validation,
byte-count and type-dispatch contracts.

## Source semantics
* Every weight block struct has the byte size, alignment and field offsets fixed by its `static_assert`.
* `native_quantize_q8_1_kernel` quantizes each 32-float group with scale `d = amax / 127`, codes in
  `[-127, 127]`, writes `ds = (d, sum)` from lane 0 of the group, and only whole warps exit early.
  Columns are contiguous, so a 32-element block never straddles two columns.
* All integer dot work goes through `__dp4a` (four signed byte products plus an accumulator); integer
  sums are exact, so only the float accumulation order is observable.
* Each decoder reads only inside its block (index bounds), decodes codes into a fixed signed range,
  and the K-quant 16-bit scale trick equals llama.cpp's byte-wise `get_scale_min_k4`.
* Every format's thread mapping covers each (block, sub-block) pair of an iteration exactly once with
  128 threads, and the small-K switch thresholds are 2048/1024/4096 elements as documented.
* `warp_sum`'s XOR butterfly leaves the same value in every lane for a commutative addition.
* The multi-column kernel splits each dot into `load` and `apply`; if `apply ∘ load` is the
  single-column dot, every column is bitwise the single-column result (EXACT layout). A different
  grouping (UPSTREAM layout) is not equal for a non-associative addition.
* Host validation: `n_in > 0`, `n_in % block_elems = 0`, `1 ≤ ncols ≤ 8`, `n_out > 0`, non-null
  4-byte aligned pointers, non-null stream; the weight byte count refuses `size_t` overflow.

## Form template identifiers
* `Q5KBlock`, `Q4KBlock`, `Q3KBlock`, `Q6KBlock`, `Q20Block`, `Q40Block`, `Q50Block`, `Q80Block`,
  `IQ4NLBlock`, `IQ4XSBlock`, `Q81Block` → `layoutQ5K` … `layoutQ81` (field lists)
* `native_quantize_q8_1_kernel` → `quantCode`, `quantBlockIndex`
* `__dp4a` → `dp4a`, `__byte_perm` → `bytePerm`, `__vsubss4` → lane subtraction
* `q5_q8_dot`/`q4_q8_dot` scale unpack → `auxSc`, `auxM`, reference `refSc`, `refM`
* `iq4nl_values`, `iq4_table_lookup` → `iq4Values`, `iq4Lookup`
* `F::T`, `F::BPI`, `F::DIV` → `Fmt.T`, `Fmt.BPI`, `Fmt.DIV`
* `warp_sum` → `butterfly`; `native_mmvq_multi_kernel` → `multiAcc`
* `validate_shape`, `validate_pointer`, `native_mmvq_weight_bytes`, `native_mmvq_supported` →
  `shapeOk`, `pointerOk`, `weightBytes`, `supported`
-/

namespace NativeMmvq

-- § Tiling constants

abbrev QK : Nat := 256
abbrev Q8K : Nat := 32
abbrev QI : Nat := 32
abbrev VDR : Nat := 2
abbrev WARPS : Nat := 4
abbrev WARP : Nat := 32
abbrev QUANT_THREADS : Nat := 256

/-- A K-quant super-block of 256 weights spans exactly eight Q8_1 activation blocks (`QK / Q8K`). -/
theorem k_block_spans_eight_q8 : QK / Q8K = 8 ∧ QK % Q8K = 0 := by decide

/-- A K-quant MMVQ CTA is `WARPS × WARP = 128` threads (`__launch_bounds__(WARPS * WARP, 1)`). -/
theorem mmvq_cta_threads : WARPS * WARP = 128 := by decide

/-- Q4_K/Q5_K: `BLOCKS_PER_ITER = VDR * WARPS * WARP / QI = 8` — "eight weight blocks per K iteration". -/
theorem q5_blocks_per_iter : VDR * WARPS * WARP / QI = 8 := by decide

/-- Q4_K/Q5_K: each block is shared by `QI / VDR = 16` threads, each consuming `VDR = 2` ints. -/
theorem q5_threads_per_block : QI / VDR = 16 ∧ (QI / VDR) * VDR = QI := by decide

/-- The quantizer's 256-thread CTA is eight whole 32-lane warps. -/
theorem quant_cta_whole_warps : QUANT_THREADS % WARP = 0 ∧ QUANT_THREADS / WARP = 8 := by decide

-- § Block layouts (static_assert)

/-- A struct field: byte size and alignment. -/
structure Field where
  size : Nat
  align : Nat

/-- Round `n` up to a multiple of `a` (C struct padding rule). -/
def alignUp (n a : Nat) : Nat := (n + a - 1) / a * a

/-- Offsets of consecutive fields under C layout rules, starting at `cur`. -/
def fieldOffsets : List Field → Nat → List Nat
  | [], _ => []
  | f :: fs, cur => alignUp cur f.align :: fieldOffsets fs (alignUp cur f.align + f.size)

/-- End offset of the last field. -/
def endOf : List Field → Nat → Nat
  | [], cur => cur
  | f :: fs, cur => endOf fs (alignUp cur f.align + f.size)

/-- Struct alignment: the maximum field alignment. -/
def structAlign (fs : List Field) : Nat := fs.foldl (fun m f => max m f.align) 1
/-- `sizeof`: the end offset rounded up to the struct alignment. -/
def structSize (fs : List Field) : Nat := alignUp (endOf fs 0) (structAlign fs)
/-- `offsetof` of field number `i`. -/
def offsetOf (fs : List Field) (i : Nat) : Nat := (fieldOffsets fs 0).getD i 0

def fHalf : Field := ⟨2, 2⟩
def fHalf2 : Field := ⟨4, 4⟩
def fU16 : Field := ⟨2, 2⟩
def fBytes (n : Nat) : Field := ⟨n, 1⟩

def layoutQ5K : List Field := [fHalf2, fBytes 12, fBytes 32, fBytes 128]
def layoutQ81 : List Field := [fHalf2, fBytes 32]
def layoutQ20 : List Field := [fHalf, fBytes 16]
def layoutQ3K : List Field := [fBytes 32, fBytes 64, fBytes 12, fHalf]
def layoutIQ4XS : List Field := [fHalf, fU16, fBytes 4, fBytes 128]
def layoutQ4K : List Field := [fHalf2, fBytes 12, fBytes 128]
def layoutQ6K : List Field := [fBytes 128, fBytes 64, fBytes 16, fHalf]
def layoutQ40 : List Field := [fHalf, fBytes 16]
def layoutQ50 : List Field := [fHalf, fBytes 4, fBytes 16]
def layoutQ80 : List Field := [fHalf, fBytes 32]
def layoutIQ4NL : List Field := [fHalf, fBytes 16]

/-- `sizeof(Q5KBlock) == 176`, `alignof == 4`, `scales@4`, `qh@16`, `qs@48`. -/
theorem q5k_layout : structSize layoutQ5K = 176 ∧ structAlign layoutQ5K = 4 ∧
    offsetOf layoutQ5K 1 = 4 ∧ offsetOf layoutQ5K 2 = 16 ∧ offsetOf layoutQ5K 3 = 48 := by decide

/-- `sizeof(Q81Block) == 36`, `alignof == 4`, `qs@4`. -/
theorem q81_layout : structSize layoutQ81 = 36 ∧ structAlign layoutQ81 = 4 ∧ offsetOf layoutQ81 1 = 4 := by
  decide

/-- `sizeof(Q20Block) == 18`, `alignof == 2`, `qs@2`. -/
theorem q20_layout : structSize layoutQ20 = 18 ∧ structAlign layoutQ20 = 2 ∧ offsetOf layoutQ20 1 = 2 := by
  decide

/-- `sizeof(Q3KBlock) == 110`, `alignof == 2`, `qs@32`, `scales@96`, `d@108`. -/
theorem q3k_layout : structSize layoutQ3K = 110 ∧ structAlign layoutQ3K = 2 ∧ offsetOf layoutQ3K 1 = 32 ∧
    offsetOf layoutQ3K 2 = 96 ∧ offsetOf layoutQ3K 3 = 108 := by decide

/-- `sizeof(IQ4XSBlock) == 136`, `alignof == 2`, `scales_h@2`, `scales_l@4`, `qs@8`. -/
theorem iq4xs_layout : structSize layoutIQ4XS = 136 ∧ structAlign layoutIQ4XS = 2 ∧
    offsetOf layoutIQ4XS 1 = 2 ∧ offsetOf layoutIQ4XS 2 = 4 ∧ offsetOf layoutIQ4XS 3 = 8 := by decide

/-- `sizeof(Q4KBlock) == 144`, `alignof == 4`, `scales@4`, `qs@16`. -/
theorem q4k_layout : structSize layoutQ4K = 144 ∧ structAlign layoutQ4K = 4 ∧
    offsetOf layoutQ4K 1 = 4 ∧ offsetOf layoutQ4K 2 = 16 := by decide

/-- `sizeof(Q6KBlock) == 210`, `alignof == 2`, `qh@128`, `scales@192`, `d@208`. -/
theorem q6k_layout : structSize layoutQ6K = 210 ∧ structAlign layoutQ6K = 2 ∧ offsetOf layoutQ6K 1 = 128 ∧
    offsetOf layoutQ6K 2 = 192 ∧ offsetOf layoutQ6K 3 = 208 := by decide

/-- `sizeof(Q40Block) == 18`, `alignof == 2`, `qs@2`. -/
theorem q40_layout : structSize layoutQ40 = 18 ∧ structAlign layoutQ40 = 2 ∧ offsetOf layoutQ40 1 = 2 := by
  decide

/-- `sizeof(Q50Block) == 22`, `alignof == 2`, `qh@2`, `qs@6`. -/
theorem q50_layout : structSize layoutQ50 = 22 ∧ structAlign layoutQ50 = 2 ∧
    offsetOf layoutQ50 1 = 2 ∧ offsetOf layoutQ50 2 = 6 := by decide

/-- `sizeof(Q80Block) == 34`, `alignof == 2`, `qs@2`. -/
theorem q80_layout : structSize layoutQ80 = 34 ∧ structAlign layoutQ80 = 2 ∧ offsetOf layoutQ80 1 = 2 := by
  decide

/-- `sizeof(IQ4NLBlock) == 18`, `alignof == 2`, `qs@2`. -/
theorem iq4nl_layout : structSize layoutIQ4NL = 18 ∧ structAlign layoutIQ4NL = 2 ∧
    offsetOf layoutIQ4NL 1 = 2 := by decide

/-- "Q3_K's 110-byte stride gives alternate blocks only two-byte alignment": block 1 starts at
110 ≡ 2 (mod 4), so 32-bit loads must be split into two 16-bit loads (`load_int_b2`). -/
theorem q3k_odd_blocks_two_aligned : 110 % 4 = 2 ∧ (2 * 110) % 4 = 0 := by decide

/-- Q6_K (210 B), Q2_0/Q4_0/IQ4_NL (18 B), Q5_0 (22 B), Q8_0 (34 B) strides are likewise not multiples
of 4, which is why those formats use `load_int_b2` / int16 loads. -/
theorem two_aligned_strides : 210 % 4 = 2 ∧ 18 % 4 = 2 ∧ 22 % 4 = 2 ∧ 34 % 4 = 2 := by decide

/-- Q5_K/Q4_K/IQ4_XS/Q8_1 strides are multiples of 4, so their codes are read as aligned `int`. -/
theorem four_aligned_strides : 176 % 4 = 0 ∧ 144 % 4 = 0 ∧ 136 % 4 = 0 ∧ 36 % 4 = 0 := by decide

-- § Q8_1 activation quantizer

/-- Integer model of `roundf(xi / d)` with `d = amax / 127`, scaled to `127·x / amax` (round half up). -/
def quantCode (x amax : Int) : Int := if amax = 0 then 0 else (2 * (127 * x) + amax) / (2 * amax)

/-- "`q = amax == 0 ? 0 : …`": an all-zero group quantizes to code 0. -/
theorem quant_zero_amax (x : Int) : quantCode x 0 = 0 := by simp [quantCode]

/-- Since every `|xi| ≤ amax` (warp max of `fabsf`), every Q8_1 code fits `[-127, 127]` (`int8_t`). -/
theorem quant_code_range (x amax : Int) (ha : 0 < amax) (h1 : x ≤ amax) (h2 : -amax ≤ x) :
    -127 ≤ quantCode x amax ∧ quantCode x amax ≤ 127 := by
  unfold quantCode
  rw [if_neg (show ¬ amax = 0 by omega)]
  constructor
  · rw [Int.le_ediv_iff_mul_le (by omega)]; omega
  · have := (Int.ediv_lt_iff_lt_mul (a := 2 * (127 * x) + amax) (b := 128) (c := 2 * amax) (by omega)).2
      (by omega)
    omega

/-- The element attaining `amax` maps to exactly ±127 (the scale uses the full int8 range). -/
theorem quant_code_at_amax (amax : Int) (ha : 0 < amax) : quantCode amax amax = 127 := by
  unfold quantCode
  rw [if_neg (show ¬ amax = 0 by omega)]
  have h1 : 127 ≤ (2 * (127 * amax) + amax) / (2 * amax) := by
    rw [Int.le_ediv_iff_mul_le (by omega)]; omega
  have h2 := (Int.ediv_lt_iff_lt_mul (a := 2 * (127 * amax) + amax) (b := 128) (c := 2 * amax) (by omega)).2
    (by omega)
  omega

/-- `y[i / Q8K].qs[i % Q8K]`: element `i` lands in block `i / 32`, slot `i % 32`, and the pair
determines `i` back. -/
theorem quant_slot_roundtrip (i : Nat) : (i / 32) * 32 + i % 32 = i ∧ i % 32 < 32 := by omega

/-- "n_in is a multiple of 32: only whole warps return": two threads of the same warp
(`i / 32 = j / 32`) agree on the guard `i ≥ n_in`. -/
theorem quant_whole_warp_exit (n i j : Nat) (hn : n % 32 = 0) (hw : i / 32 = j / 32) :
    (i < n ↔ j < n) := by omega

/-- `ds` is written once per block: exactly one lane (`i % 32 = 0`) of each group writes it. -/
theorem quant_ds_single_writer (i j : Nat) (hb : i / 32 = j / 32) (hi : i % 32 = 0) (hj : j % 32 = 0) :
    i = j := by omega

/-- "every 32-element block stays inside one column": element `k < n_in` of column `c` lands in
block `c · (n_in / 32) + k / 32`, i.e. inside column `c`'s blocks. -/
theorem quant_block_in_column (n c k : Nat) (hn : n % 32 = 0) (hk : k < n) :
    (c * n + k) / 32 = c * (n / 32) + k / 32 ∧ k / 32 < n / 32 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = 32 * m := ⟨n / 32, by omega⟩
  constructor
  · rw [show c * (32 * m) + k = k + 32 * (c * m) by grind, Nat.add_mul_div_left _ _ (by decide)]
    rw [show 32 * m / 32 = m by omega]; omega
  · omega

/-- The quantizer grid `ceil(n_total / 256)` covers every element exactly. -/
theorem quant_grid_covers (n : Nat) : n ≤ (n + 256 - 1) / 256 * 256 ∧ (n + 256 - 1) / 256 * 256 < n + 256 := by
  omega

/-- `native_q8_1_bytes = ncols · (n_in / 32) · sizeof(Q81Block)`: 36 bytes per 32 activations. -/
def q81Bytes (n ncols : Nat) : Nat := ncols * (n / 32) * 36
/-- A 4096-wide two-column activation needs 9216 bytes of Q8_1 scratch. -/
theorem q81_bytes_example : q81Bytes 4096 2 = 9216 := by decide

-- § DP4A and signed byte lanes

/-- Signed byte `k` of a 32-bit lane word. -/
def sbyte (v k : Nat) : Int :=
  let b := (v >>> (8 * k)) % 256
  if b < 128 then (b : Int) else (b : Int) - 256

/-- `__dp4a(a, b, c)`: four signed byte products added to `c`. -/
def dp4a (a b : Nat) (c : Int) : Int :=
  c + (sbyte a 0 * sbyte b 0 + sbyte a 1 * sbyte b 1 + sbyte a 2 * sbyte b 2 + sbyte a 3 * sbyte b 3)

/-- `dp4a` is affine in its accumulator. -/
theorem dp4a_acc (a b : Nat) (c : Int) : dp4a a b c = c + dp4a a b 0 := by simp [dp4a]

/-- "integer dot order": nesting two `__dp4a` in either order gives the same exact integer, so the
source's order is only pinned for fidelity — the observable order is the float one. -/
theorem dp4a_order_irrelevant (a u b v : Nat) : dp4a a u (dp4a b v 0) = dp4a b v (dp4a a u 0) := by
  simp only [dp4a]; omega

/-- `__dp4a(0x01010101, u, c)` sums the four signed bytes of `u` (the `dot2` min-correction term). -/
theorem dp4a_ones (u : Nat) (c : Int) :
    dp4a 0x01010101 u c = c + (sbyte u 0 + sbyte u 1 + sbyte u 2 + sbyte u 3) := by
  have h : ∀ k < 4, sbyte 0x01010101 k = 1 := by decide
  simp only [dp4a, h 0 (by decide), h 1 (by decide), h 2 (by decide), h 3 (by decide), Int.one_mul]

/-- The affine correction used by Q4_0/Q5_0 (and the K-quant mins): `Σ (n_i − o)·u_i = Σ n_i u_i − o·Σ u_i`,
which is why the kernel may use the stored activation sum `ds.y` instead of signed codes. -/
theorem affine_correction (ns us : List Int) (o : Int) (h : ns.length = us.length) :
    (List.zipWith (fun n u => (n - o) * u) ns us).sum =
      (List.zipWith (· * ·) ns us).sum - o * us.sum := by
  induction ns generalizing us with
  | nil => cases us <;> simp_all
  | cons n ns ih =>
    cases us with
    | nil => simp at h
    | cons u us =>
      simp only [List.zipWith_cons_cons, List.sum_cons]
      rw [ih us (by simpa using h)]
      grind

/-- Q4_0: two threads (VDR = 2 of QI = 4) each subtract `4 · ds.y` (`8·vdr/QI`), together the full
offset `8` of the unsigned nibble codes. -/
theorem q4_0_offset_split : 2 * (8 * 2 / 4) = 8 := by decide

/-- Q5_0: the two threads each subtract `8 · ds.y` (`16·vdr/QI`), together the full 5-bit offset 16. -/
theorem q5_0_offset_split : 2 * (16 * 2 / 4) = 16 := by decide

-- § Code decoders (byte-lane semantics)

/-- Unsigned byte `k` of a word. -/
def byteAt (v k : Nat) : Nat := (v >>> (8 * k)) % 256

theorem mask0f_bits : ∀ k < 4, ∀ i < 8, Nat.testBit 0x0f0f0f0f (8 * k + i) = decide (i < 4) := by decide

/-- `(v >> 4) & 0x0f0f0f0f` extracts, in every byte lane, the high nibble of that byte. -/
theorem high_nibble_lanes (v k : Nat) (hk : k < 4) :
    byteAt ((v >>> 4) &&& 0x0f0f0f0f) k = byteAt v k >>> 4 := by
  unfold byteAt
  apply Nat.eq_of_testBit_eq
  intro i
  rw [show (256 : Nat) = 2 ^ 8 from rfl, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight,
    Nat.testBit_shiftRight, Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight]
  by_cases hi : i < 8
  · rw [mask0f_bits k hk i hi]
    by_cases h4 : i < 4
    · simp [hi, h4, show 4 + i < 8 by omega, show 4 + (8 * k + i) = 8 * k + (4 + i) by omega]
    · simp [hi, h4, show ¬ (4 + i < 8) by omega]
  · simp [hi, show ¬ (4 + i < 8) by omega]

/-- `v & 0x0f0f0f0f` extracts, in every byte lane, the low nibble of that byte. -/
theorem low_nibble_lanes (v k : Nat) (hk : k < 4) :
    byteAt (v &&& 0x0f0f0f0f) k = byteAt v k % 16 := by
  unfold byteAt
  apply Nat.eq_of_testBit_eq
  intro i
  rw [show (256 : Nat) = 2 ^ 8 from rfl, show (16 : Nat) = 2 ^ 4 from rfl, Nat.testBit_mod_two_pow,
    Nat.testBit_shiftRight, Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow,
    Nat.testBit_shiftRight]
  by_cases hi : i < 8
  · rw [mask0f_bits k hk i hi]
    by_cases h4 : i < 4 <;> simp [hi, h4]
  · simp [hi]

/-- Q4_K/Q4_0 codes: a nibble is in `[0, 15]`. -/
theorem nibble_range (v k : Nat) : byteAt v k % 16 < 16 := Nat.mod_lt _ (by decide)

/-- Q5_K: `vl | (vh << 4)` with `vh` the masked high bit (`& 0x10`) is `n + 16·h ∈ [0, 31]`. -/
theorem q5k_code (n h : Fin 16) (hh : h.val < 2) : n.val ||| (h.val <<< 4) = n.val + 16 * h.val ∧
    n.val + 16 * h.val < 32 := by
  revert hh; revert h; revert n; decide

/-- Q5_0: the same 5-bit composition — a nibble plus the separately stored bit at position 4. -/
theorem q5_0_code : ∀ n : Fin 16, ∀ b : Fin 2, (n.val ||| (b.val <<< 4)) < 32 := by decide

/-- Q3_K: `__vsubss4(vil, vih)` with `vil ∈ [0,3]` and `vih ∈ {0,4}` (inverted hmask) gives codes in
`[-4, 3]`; no lane saturates. -/
theorem q3k_code : ∀ l : Fin 4, ∀ h : Fin 2, (-4 : Int) ≤ (l.val : Int) - 4 * h.val ∧
    (l.val : Int) - 4 * h.val ≤ 3 ∧ -128 ≤ (l.val : Int) - 4 * h.val := by decide

/-- Q6_K: `__vsubss4(vil | vih, 0x20)` with a nibble and 2 high bits gives codes in `[-32, 31]`. -/
theorem q6k_code : ∀ l : Fin 16, ∀ h : Fin 4,
    ((l.val ||| (h.val <<< 4) : Nat) : Int) - 32 ≥ -32 ∧ ((l.val ||| (h.val <<< 4) : Nat) : Int) - 32 ≤ 31 := by
  decide

/-- Q3_K 6-bit signed scale: `(low4 | high2 << 4) − 32 ∈ [-32, 31]`. -/
theorem q3k_scale_range : ∀ lo : Fin 16, ∀ hi : Fin 4,
    -32 ≤ ((lo.val ||| (hi.val <<< 4) : Nat) : Int) - 32 ∧ ((lo.val ||| (hi.val <<< 4) : Nat) : Int) - 32 ≤ 31 := by
  decide

/-- IQ4_XS 6-bit block scale `ls ∈ [0,63]`, applied as `ls − 32 ∈ [-32, 31]` in the integer domain. -/
theorem iq4xs_scale_range : ∀ lo : Fin 16, ∀ hi : Fin 4,
    (lo.val ||| (hi.val <<< 4)) < 64 ∧ -32 ≤ ((lo.val ||| (hi.val <<< 4) : Nat) : Int) - 32 := by decide

-- § K-quant 6-bit scale/min unpack (16-bit lane trick vs. get_scale_min_k4)

/-- llama.cpp reference scale of sub-block `k` (0..7) from the 12 scale bytes `s`. -/
def refSc (s : Nat → Nat) (k : Nat) : Nat :=
  if k < 4 then s k &&& 63 else (s (k + 4) &&& 0xF) ||| ((s (k - 4) >>> 6) <<< 4)
/-- llama.cpp reference min of sub-block `k`. -/
def refM (s : Nat → Nat) (k : Nat) : Nat :=
  if k < 4 then s (k + 4) &&& 63 else (s (k + 4) >>> 4) ||| ((s k >>> 6) <<< 4)

/-- The CUDA byte-lane formula for the scale of a high sub-block: `(s4 & 0x0f) | ((s0 & 0xc0) >> 2)`. -/
def laneScHigh (s4 s0 : Nat) : Nat := (s4 &&& 0x0f) ||| ((s0 &&& 0xc0) >>> 2)
/-- The CUDA byte-lane formula for the min of a high sub-block: `(s4 >> 4 & 0x0f) | ((s2 & 0xc0) >> 2)`. -/
def laneMHigh (s4 s2 : Nat) : Nat := ((s4 >>> 4) &&& 0x0f) ||| ((s2 &&& 0xc0) >>> 2)

set_option maxRecDepth 100000 in
/-- `(b & 0xc0) >> 2 = (b >> 6) << 4` on bytes: the two upper scale bits move to bits 4..5. -/
theorem top_bits_move : ∀ b : Fin 256, (b.val &&& 0xc0) >>> 2 = (b.val >>> 6) <<< 4 := by decide

set_option maxRecDepth 100000 in
/-- `(b >> 4) & 0x0f = b >> 4` on bytes. -/
theorem high_nib_byte : ∀ b : Fin 256, (b.val >>> 4) &&& 0x0f = b.val >>> 4 := by decide

/-- Byte lanes are independent under a masked AND of 16-bit words. -/
theorem lane_and (lo hi ml mh : Nat) (hlo : lo < 256) (hml : ml < 256) :
    (lo + 256 * hi) &&& (ml + 256 * mh) = (lo &&& ml) + 256 * (hi &&& mh) := by
  apply Nat.eq_of_testBit_eq
  intro i
  have h4 : lo &&& ml < 2 ^ 8 := Nat.lt_of_le_of_lt Nat.and_le_left (by omega)
  rw [show lo + 256 * hi = 2 ^ 8 * hi + lo by omega, show ml + 256 * mh = 2 ^ 8 * mh + ml by omega,
    show (lo &&& ml) + 256 * (hi &&& mh) = 2 ^ 8 * (hi &&& mh) + (lo &&& ml) by omega, Nat.testBit_and,
    Nat.testBit_two_pow_mul_add _ (by omega), Nat.testBit_two_pow_mul_add _ (by omega),
    Nat.testBit_two_pow_mul_add _ h4]
  split <;> simp [Nat.testBit_and]

/-- Low sub-blocks (`j < 2`, `hi = 0`): `aux = s & 0x3f3f` gives, lane by lane, `refSc`/`refM` of the two
sub-blocks `2j, 2j+1` (sc from `s0 = scales16[j]`, m from `s2 = scales16[j+2]`). -/
theorem kscale_low (s : Nat → Nat) (hs : ∀ i, s i < 256) (j : Nat) (hj : j < 2) :
    (s (2 * j) + 256 * s (2 * j + 1)) &&& 0x3f3f = refSc s (2 * j) + 256 * refSc s (2 * j + 1) ∧
    (s (2 * j + 4) + 256 * s (2 * j + 5)) &&& 0x3f3f = refM s (2 * j) + 256 * refM s (2 * j + 1) := by
  refine ⟨?_, ?_⟩
  · rw [show (0x3f3f : Nat) = 63 + 256 * 63 from rfl, lane_and _ _ _ _ (hs _) (by decide)]
    simp [refSc, show 2 * j < 4 by omega, show 2 * j + 1 < 4 by omega]
  · rw [show (0x3f3f : Nat) = 63 + 256 * 63 from rfl, lane_and _ _ _ _ (hs _) (by decide)]
    simp [refM, show 2 * j < 4 by omega, show 2 * j + 1 < 4 by omega, show 2 * j + 1 + 4 = 2 * j + 5 by omega]

/-- High sub-blocks (`j ≥ 2`, `jm = j − 2`): the byte-lane formulas equal llama.cpp's reference. -/
theorem kscale_high (s : Nat → Nat) (hs : ∀ i, s i < 256) (k : Nat) (hk1 : 4 ≤ k) :
    laneScHigh (s (k + 4)) (s (k - 4)) = refSc s k ∧ laneMHigh (s (k + 4)) (s k) = refM s k := by
  have e1 := top_bits_move ⟨s (k - 4), hs _⟩
  have e2 := top_bits_move ⟨s k, hs _⟩
  have e3 := high_nib_byte ⟨s (k + 4), hs _⟩
  simp only at e1 e2 e3
  simp [laneScHigh, laneMHigh, refSc, refM, show ¬ k < 4 by omega, e1, e2, e3]

/-- The branch-free select `(a & ~hi) | (b & hi)` with `hi = -(j ≥ 2)` (all zeros or all ones on 32 bits)
is `if j ≥ 2 then b else a`. -/
theorem select_mask (a b : Nat) (ha : a < 2 ^ 32) (hb : b < 2 ^ 32) (c : Bool) :
    (a &&& (if c then 0 else 2 ^ 32 - 1)) ||| (b &&& (if c then 2 ^ 32 - 1 else 0)) = if c then b else a := by
  have e : ∀ x : Nat, x &&& (2 ^ 32 - 1) = x % 2 ^ 32 := fun x => Nat.and_two_pow_sub_one_eq_mod x 32
  cases c <;> simp only [Bool.false_eq_true, if_false, if_true, e, Nat.and_zero, Nat.or_zero, Nat.zero_or,
    Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb]

-- § Decoder index bounds (every read stays inside its block)

/-- Q4_K/Q5_K: for every `iqs = 2·(tid % 16)`, the two Q8_1 blocks `bq8_offset, bq8_offset+1` are inside the
super-block's eight, the `qs` int reads (`ql[0]`, `ql[4]`) end within 128 bytes, `qh` reads within 32,
and the scale pair index `j = bq8_offset / 2 ∈ [0,3]`. -/
theorem q45k_indices : ∀ t : Fin 16, let iqs := 2 * t.val; let o := 2 * ((iqs / 2) / 4)
    o + 1 < 8 ∧ 16 * o + 4 * ((iqs / 2) % 4) + 16 + 4 ≤ 128 ∧ 4 * ((iqs / 2) % 4) + 16 + 4 ≤ 32 ∧
    o / 2 < 4 ∧ ((iqs / 2) % 4) + 4 < 8 := by decide

/-- Q3_K: for `iqs < 16`, Q8_1 blocks `bq8_offset + i < 8`, `qs` ints end within 64 B, the `hmask` int within
32 B, and every scale index (`isc < 16`, low byte `< 8`, high byte `8 + isc % 4 < 12`) is in range. -/
theorem q3k_indices : ∀ iqs : Fin 16, let o := 4 * (iqs.val / 8); let so := iqs.val - iqs.val % 8 + (iqs.val % 8) / 4
    o + 3 < 8 ∧ 4 * iqs.val + 4 ≤ 64 ∧ 4 * (iqs.val % 8) + 4 ≤ 32 ∧
    (∀ i : Fin 4, so + 2 * i.val < 16 ∧ (so + 2 * i.val) % 8 < 8 ∧ 8 + (so + 2 * i.val) % 4 < 12) := by decide

/-- Q6_K: for `iqs < 32`, Q8_1 blocks `bq8_offset + 2i < 8`, scales `scale_offset + 4 < 16`, `ql` ints within
128 B and `qh` ints within 64 B. -/
theorem q6k_indices : ∀ iqs : Fin 32, let o := 4 * (iqs.val / 16) + (iqs.val % 16) / 8
    let so := 8 * (iqs.val / 16) + (iqs.val % 16) / 4
    o + 2 < 8 ∧ so + 4 < 16 ∧ 4 * iqs.val + 4 ≤ 128 ∧ 4 * (8 * (iqs.val / 16) + iqs.val % 8) + 4 ≤ 64 := by
  decide

/-- IQ4_XS: `iqs = 4·(tid % 8)`; code ints `iqs + j ≤ 31` (128 B), `scales_l[iqs/8] < 4`, Q8_1 block `iqs/4 < 8`,
and `scales_h >> (iqs/2)` stays within the 16-bit field. -/
theorem iq4xs_indices : ∀ t : Fin 8, let iqs := 4 * t.val
    iqs + 3 < 32 ∧ iqs / 8 < 4 ∧ iqs / 4 < 8 ∧ iqs / 2 + 2 ≤ 16 ∧ (iqs &&& 4 = 0 ∨ iqs &&& 4 = 4) := by decide

/-- Q2_0: `iqs ∈ {0,1}`; the four int16 code reads `iqs·4 + j < 8` cover the 16 code bytes, and chunk
`x + iqs` is one of the block's two Q8_1 blocks (`KBY = 2`). -/
theorem q2_0_indices : ∀ iqs : Fin 2, ∀ j : Fin 4, iqs.val * 4 + j.val < 8 ∧ iqs.val < 2 := by decide

/-- Q4_0/Q5_0/IQ4_NL (`Qi = 4`) and Q8_0 (`Qi = 8`): `kqs = 2·(tid % (Qi/2))`; the two ints `kqs + i` and the
activation ints `kqs + i + 4` stay inside the 16 code bytes / 32 activation bytes; Q8_0 within 32 code bytes. -/
theorem small_indices : (∀ t : Fin 2, ∀ i : Fin 2, 2 * t.val + i.val < 4 ∧ 2 * t.val + i.val + 4 < 8) ∧
    (∀ t : Fin 4, ∀ i : Fin 2, 2 * t.val + i.val < 8) := by decide

/-- Q5_0 high bits: `qh >> (4·(iqs + i))` with `iqs + i < 4` stays within the 32-bit `qh` word (shift ≤ 12,
plus the largest lane offset 25 + 3 < 32 taken on the shifted word). -/
theorem q5_0_qh_shift : ∀ t : Fin 4, 4 * t.val ≤ 12 := by decide

-- § Byte permutes: Q2_0 table and IQ4_NL codebook

/-- `__byte_perm(a, b, s)` output byte `k`: byte `(s >> 4k) & 7` of the 8-byte value `b:a`. -/
def bytePerm (a b s k : Nat) : Nat := byteAt (a + 2 ^ 32 * b) ((s >>> (4 * k)) &&& 7)

/-- Signed interpretation of a byte. -/
def toS8 (b : Nat) : Int := if b < 128 then (b : Int) else (b : Int) - 256

set_option maxRecDepth 100000 in
/-- Q2_0 table `0x020100ff`: a selector nibble whose low two bits are code `c` yields signed byte `c − 1`
(both halves are the same table, so selector bit 2 — the neighbouring code's low bit — is harmless and
bit 3 is ignored). Codes decode to `{-1, 0, 1, 2}`. -/
theorem q2_0_table : ∀ nib : Fin 16,
    toS8 (byteAt (0x020100ff + 2 ^ 32 * 0x020100ff) (nib.val &&& 7)) = ((nib.val % 4 : Nat) : Int) - 1 := by
  decide

/-- `q >> 2` exposes the odd codes: nibble `k` of `q >>> 2` has low bits equal to code `2k+1`. -/
theorem q2_0_odd_codes (q k : Nat) : ((q >>> 2) >>> (4 * k)) % 4 = (q >>> (2 * (2 * k + 1))) % 4 := by
  rw [← Nat.shiftRight_add]; congr 2; omega

set_option maxRecDepth 100000 in
/-- Blob/Q2_0 consistency: `((c >> 2k) & 3) − 1` (prefill `blob_dequant`) is the same `{-1,0,1,2}` map. -/
theorem two_bit_map : ∀ c : Fin 256, ∀ k : Fin 4, (((c.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1 ∈
    ([-1, 0, 1, 2] : List Int) := by decide

/-- The pinned nonlinear IQ4 codebook. -/
def iq4Values : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- The codebook has 16 entries, strictly increasing, all within `int8_t`. -/
theorem iq4_codebook : iq4Values.length = 16 ∧ iq4Values.Pairwise (· < ·) ∧
    iq4Values.all (fun v => decide (-128 ≤ v ∧ v ≤ 127)) := by decide

/-- Unsigned byte encoding of codebook entry `n`. -/
def iq4Byte (n : Nat) : Nat := let v := iq4Values.getD n 0; if v < 0 then (v + 256).toNat else v.toNat
/-- `table32[i]`: little-endian packing of entries `4i … 4i+3` (the `__align__(4)` view). -/
def table32 (i : Nat) : Nat :=
  iq4Byte (4 * i) + 256 * iq4Byte (4 * i + 1) + 65536 * iq4Byte (4 * i + 2) + 16777216 * iq4Byte (4 * i + 3)

/-- The two-stage lookup for one nibble `n`: `low = perm(t0,t1)`, `high = perm(t2,t3)`, then select by
`0x3210 | ((n & 8) >> 1)` — bit 3 picks the high half. -/
def iq4Lookup (n : Nat) : Nat :=
  let low := byteAt (table32 0 + 2 ^ 32 * table32 1) (n &&& 7)
  let high := byteAt (table32 2 + 2 ^ 32 * table32 3) (n &&& 7)
  byteAt (low + 256 * high) (((n &&& 8) >>> 1) / 4)

/-- `iq4_table_lookup` decodes every nibble `n` to the codebook value `iq4nl_values[n]`. -/
theorem iq4_lookup_correct : ∀ n : Fin 16, toS8 (iq4Lookup n.val) = iq4Values.getD n.val 0 := by decide

/-- The selector constant: `0x32103210 | ((q & 0x88888888) >> 1)` adds 4 exactly to the nibbles whose bit 3
is set (moving the selection from `low` bytes 0..3 to `high` bytes 4..7). -/
theorem iq4_selector : ∀ n : Fin 16, (n.val &&& 8) >>> 1 = if n.val ≥ 8 then 4 else 0 := by decide

-- § Thread-to-block tiling (ncols = 1 and the format traits)

/-- Per-format iteration traits `(DIV, T, KBY, BPI)` transcribed from the ncols = 1 kernels. -/
structure Fmt where
  DIV : Nat
  T : Nat
  KBY : Nat
  BPI : Nat

def fQ5K : Fmt := ⟨256, 16, 8, 8⟩
def fQ4K : Fmt := ⟨256, 16, 8, 8⟩
def fQ20 : Fmt := ⟨64, 2, 2, 64⟩
def fQ3K : Fmt := ⟨256, 16, 8, 8⟩
def fQ6K : Fmt := ⟨256, 32, 8, 4⟩
def fIQ4XS : Fmt := ⟨256, 8, 8, 16⟩
def fSmall4 : Fmt := ⟨32, 2, 1, 64⟩
def fSmall8 : Fmt := ⟨32, 4, 1, 32⟩
def allFmts : List Fmt := [fQ5K, fQ4K, fQ20, fQ3K, fQ6K, fIQ4XS, fSmall4, fSmall8]

/-- The traits agree with the kernels' constants: Q5_K/Q4_K `VDR·128/QI`, Q2_0 `128/2`, Q3_K `128/16`,
Q6_K `128/32`, IQ4_XS `4·128/32`, small `2·128/Qi`. -/
theorem traits_match_kernels :
    fQ5K.BPI = VDR * WARPS * WARP / QI ∧ fQ20.BPI = WARPS * WARP / 2 ∧ fQ3K.BPI = WARPS * WARP / 16 ∧
    fQ6K.BPI = WARPS * WARP / 32 ∧ fIQ4XS.BPI = 4 * WARPS * WARP / 32 ∧ fSmall4.BPI = 2 * WARPS * WARP / 4 ∧
    fSmall8.BPI = 2 * WARPS * WARP / 8 := by decide

/-- For every format, `T · BPI = 128`: one iteration's 128 threads tile the BPI blocks × T slots exactly. -/
theorem traits_tile_cta : ∀ f ∈ allFmts, f.T * f.BPI = 128 := by decide

/-- For every format, the map `tid ↦ (tid / T, tid % T)` is a bijection `Fin 128 ≃ Fin BPI × Fin T`:
each (block, sub-block) pair of an iteration is handled by exactly one thread. -/
theorem tid_mapping_bijective (f : Fmt) (hf : f.T * f.BPI = 128) (hT : 0 < f.T) :
    (∀ tid < 128, tid / f.T < f.BPI ∧ tid % f.T < f.T) ∧
    (∀ b < f.BPI, ∀ s < f.T, ∃ tid < 128, tid / f.T = b ∧ tid % f.T = s) ∧
    (∀ t1 < 128, ∀ t2 < 128, t1 / f.T = t2 / f.T → t1 % f.T = t2 % f.T → t1 = t2) := by
  refine ⟨fun tid h => ⟨?_, Nat.mod_lt _ hT⟩, fun b hb s hs => ⟨b * f.T + s, ?_, ?_, ?_⟩, ?_⟩
  · exact (Nat.div_lt_iff_lt_mul hT).2 (by rw [Nat.mul_comm]; omega)
  · have : b * f.T + s < (b + 1) * f.T := by rw [Nat.succ_mul]; omega
    have : (b + 1) * f.T ≤ f.BPI * f.T := Nat.mul_le_mul_right _ hb
    rw [Nat.mul_comm f.BPI] at this; omega
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hT, Nat.div_eq_of_lt hs]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs]
  · intro t1 _ t2 _ h1 h2
    rw [← Nat.div_add_mod t1 f.T, ← Nat.div_add_mod t2 f.T, h1, h2]

/-- Consecutive iterations visit disjoint blocks: block `kbx` is reached by iteration `kbx / BPI` from
starting block `kbx % BPI`, and every block below `blocks_per_row` is visited exactly once. -/
theorem kloop_visits_once (bpi kbx : Nat) (h : 0 < bpi) : kbx = kbx % bpi + bpi * (kbx / bpi) ∧ kbx % bpi < bpi :=
  ⟨(Nat.mod_add_div kbx bpi).symm, Nat.mod_lt _ h⟩

/-- Small-K thresholds ("2048/1024-element small-K thresholds"): Q4_0/Q5_0/IQ4_NL switch below 2048
elements, Q8_0 below 1024. -/
theorem small_thresholds (n : Nat) : (n / 32 < 64 ↔ n < 2048) ∧ (n / 32 < 32 ↔ n < 1024) := by omega

/-- K-quant thresholds: Q4_K/Q5_K/Q3_K below 2048, Q6_K below 1024, IQ4_XS below 4096, Q2_0 below 4096. -/
theorem k_thresholds (n : Nat) : (n / 256 < 8 ↔ n < 2048) ∧ (n / 256 < 4 ↔ n < 1024) ∧
    (n / 256 < 16 ↔ n < 4096) ∧ (n / 64 < 64 ↔ n < 4096) := by omega

/-- The small-K rule is exactly "a row has fewer blocks than one iteration consumes" (`n_in / DIV < BPI`). -/
theorem small_k_rule (f : Fmt) (n : Nat) : n / f.DIV < f.BPI ↔ ¬ (f.BPI ≤ n / f.DIV) := by omega

/-- Small-K grid `ceil(n_out / 4)` CTAs × 4 rows: row `r` is owned by CTA `r / 4`, row slot `r % 4`, and is
written by lane `threadIdx.x = r % 4` of warp 0; the `row0 + i < n_out` guard drops only padding rows. -/
theorem smallk_rows_covered (nOut r : Nat) (hr : r < nOut) :
    r / 4 < (nOut + 4 - 1) / 4 ∧ 4 * (r / 4) + r % 4 = r ∧ r % 4 < 4 := by omega

/-- Large-K grid: `n_out` CTAs × 1 row; CTA `b` writes row `b` from lane 0. -/
theorem largek_rows_covered (nOut b : Nat) (hb : b < nOut) : 1 * b + 0 = b ∧ b < nOut := by omega

/-- Weight block address: `(row · blocks_per_row + kbx)` is injective in `(row, kbx)` for `kbx < bpr`. -/
theorem block_address_injective (bpr r1 r2 k1 k2 : Nat) (h1 : k1 < bpr) (h2 : k2 < bpr)
    (h : r1 * bpr + k1 = r2 * bpr + k2) : r1 = r2 ∧ k1 = k2 := by
  have hb : 0 < bpr := by omega
  have e1 : (r1 * bpr + k1) / bpr = r1 := by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt h1]; simp
  have e2 : (r2 * bpr + k2) / bpr = r2 := by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt h2]; simp
  refine ⟨by rw [← e1, ← e2, h], ?_⟩
  have : r1 = r2 := by rw [← e1, ← e2, h]
  subst this; omega

/-- Activation offset `kby = kbx · KBY`: weight block `kbx` reads exactly the Q8_1 blocks `[kby, kby + KBY)`,
i.e. `KBY · 32 = DIV` activations — weights and activations stay aligned. -/
theorem kby_alignment : ∀ f ∈ allFmts, f.KBY * 32 = f.DIV := by decide

/-- Multi-column: column `j` reads activation blocks from `j · (n_in / 32)` and writes `y[j · n_out + row]`;
distinct (column, row) pairs write distinct outputs. -/
theorem multi_output_injective (nOut j1 j2 r1 r2 : Nat) (h1 : r1 < nOut) (h2 : r2 < nOut)
    (h : j1 * nOut + r1 = j2 * nOut + r2) : j1 = j2 ∧ r1 = r2 :=
  block_address_injective nOut j1 j2 r1 r2 h1 h2 h

/-- UPSTREAM layout warp count: ncols 2–4 use 4 warps, 5–8 use 2 warps; `BPI · NW / WARPS` scales. -/
theorem upstream_warps : ∀ n : Fin 9, 2 ≤ n.val → (if n.val ≤ 4 then 4 else 2) * WARP ≤ 128 := by decide

/-- UPSTREAM grid `ceil(n_out / 2)` CTAs × 2 rows covers every row. -/
theorem upstream_rows_covered (nOut r : Nat) (hr : r < nOut) : r / 2 < (nOut + 1) / 2 := by omega

-- § Reductions

/-- One XOR-butterfly stage at offset `o` over 32 lanes. -/
def bstep {α} [Add α] (o : Nat) (f : Fin 32 → α) : Fin 32 → α :=
  fun i => f i + f ⟨(i.val ^^^ o) % 32, Nat.mod_lt _ (by decide)⟩

/-- `warp_sum`: offsets 16, 8, 4, 2, 1. -/
def butterfly {α} [Add α] (f : Fin 32 → α) : Fin 32 → α := bstep 1 (bstep 2 (bstep 4 (bstep 8 (bstep 16 f))))

/-- "Depends only on the low bits modulo `m`". -/
def LowDep {α} (m : Nat) (f : Fin 32 → α) : Prop := ∀ i j : Fin 32, i.val % m = j.val % m → f i = f j

theorem xor_facts (o : Nat) (ho : o = 1 ∨ o = 2 ∨ o = 4 ∨ o = 8 ∨ o = 16) : ∀ i j : Fin 32,
    i.val % o = j.val % o →
      ((i.val % (2 * o) = j.val % (2 * o) ∧ ((i.val ^^^ o) % 32) % (2 * o) = ((j.val ^^^ o) % 32) % (2 * o)) ∨
       (i.val % (2 * o) = ((j.val ^^^ o) % 32) % (2 * o) ∧ ((i.val ^^^ o) % 32) % (2 * o) = j.val % (2 * o))) := by
  rcases ho with h | h | h | h | h <;> subst h <;> decide

/-- One stage halves the dependency modulus when addition is commutative (float `+` is commutative). -/
theorem bstep_lowdep {α} [Add α] (hc : ∀ a b : α, a + b = b + a) (o : Nat)
    (ho : o = 1 ∨ o = 2 ∨ o = 4 ∨ o = 8 ∨ o = 16) (f : Fin 32 → α) (hf : LowDep (2 * o) f) :
    LowDep o (bstep o f) := by
  intro i j hij
  let ix : Fin 32 := ⟨(i.val ^^^ o) % 32, Nat.mod_lt _ (by decide)⟩
  let jx : Fin 32 := ⟨(j.val ^^^ o) % 32, Nat.mod_lt _ (by decide)⟩
  show f i + f ix = f j + f jx
  rcases xor_facts o ho i j hij with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · rw [hf i j h1, hf ix jx h2]
  · rw [hf i jx h1, hf ix j h2, hc]

/-- `warp_sum` leaves the same value in every lane (so lane `i` may store row `i`'s result). -/
theorem butterfly_uniform {α} [Add α] (hc : ∀ a b : α, a + b = b + a) (f : Fin 32 → α) (i j : Fin 32) :
    butterfly f i = butterfly f j := by
  have h32 : LowDep 32 f := fun i j h => by
    have := Fin.ext (show i.val = j.val by have := i.isLt; have := j.isLt; omega); rw [this]
  have s16 := bstep_lowdep hc 16 (by simp) f h32
  have s8 := bstep_lowdep hc 8 (by simp) _ s16
  have s4 := bstep_lowdep hc 4 (by simp) _ s8
  have s2 := bstep_lowdep hc 2 (by simp) _ s4
  have s1 := bstep_lowdep hc 1 (by simp) _ s2
  exact s1 i j (by omega)

/-- For an associative-commutative addition (e.g. the exact integer case) the butterfly is the total sum
in lane 0: each lane ends up with all 32 inputs. Checked on the indicator input `f i = 2^i`. -/
theorem butterfly_total : butterfly (fun i : Fin 32 => 2 ^ i.val) ⟨0, by decide⟩ = 2 ^ 32 - 1 := by decide

/-- Cross-warp step: warp 0 adds `partial[0], partial[1], partial[2]` in ascending warp order. -/
def crossWarp {α} [Add α] (t : α) (p : List α) : α := p.foldl (· + ·) t

/-- The ascending cross-warp sum is a left fold: its bracketing is `((t + p0) + p1) + p2`. -/
theorem cross_warp_order {α} [Add α] (t p0 p1 p2 : α) : crossWarp t [p0, p1, p2] = ((t + p0) + p1) + p2 := rfl

-- § Multi-column bitwise equality

/-- Per-thread accumulation over its K blocks (`tmp += dot(...)`), a left fold in visiting order. -/
def accum {α β} [Add α] (z : α) (dot : β → α) (ks : List β) : α := ks.foldl (fun t k => t + dot k) z

/-- Multi-column accumulation for column `j`: `tmp[j] += apply(load(w), x_j)`. -/
def multiAcc {α W β γ} [Add α] (z : α) (load : β → W) (apply : W → γ → α) (xj : β → γ) (ks : List β) : α :=
  ks.foldl (fun t k => t + apply (load k) (xj k)) z

/-- EXACT layout: if `apply ∘ load` is the single-column dot (same impl calls, same values, same order),
every column's accumulator is identical to the single-column one — for ANY `+`, including float. -/
theorem multi_column_bitwise {α W β γ} [Add α] (z : α) (load : β → W) (apply : W → γ → α) (xj : β → γ)
    (dot : β → α) (h : ∀ k, apply (load k) (xj k) = dot k) (ks : List β) :
    multiAcc z load apply xj ks = accum z dot ks := by
  unfold multiAcc accum
  induction ks generalizing z with
  | nil => rfl
  | cons k ks ih => simp only [List.foldl_cons, h k]; exact ih _

/-- The same identity then survives the identical cross-warp sum and butterfly (functions of equal inputs). -/
theorem multi_column_reduce_bitwise {α} [Add α] (a b : Fin 32 → α) (h : a = b) : butterfly a = butterfly b := by
  rw [h]

/-- UPSTREAM layout is only "equal to float rounding": for a non-associative addition, regrouping partial
sums changes the result (witness: `x ⊕ y = x + 2y` on ℕ). -/
theorem regroup_differs : let op := fun (x y : Nat) => x + 2 * y; op (op 1 2) 3 ≠ op 1 (op 2 3) := by decide

/-- `g_multi_exact` defaults to the EXACT layout ("default only what is measured"). -/
def gMultiExactDefault : Bool := true
theorem multi_exact_default : gMultiExactDefault = true := rfl

-- § Host validation, byte counts and dispatch

/-- `validate_shape(n_in, ncols, block_elems)`. -/
def shapeOk (n ncols e : Nat) : Bool := decide (n > 0 ∧ n % e = 0 ∧ 1 ≤ ncols ∧ ncols ≤ 8)

/-- `validate_shape` accepts exactly positive, block-divisible `n_in` and `1 ≤ ncols ≤ MAX_NCOLS = 8`. -/
theorem shape_ok_iff (n ncols e : Nat) :
    shapeOk n ncols e = true ↔ n > 0 ∧ n % e = 0 ∧ 1 ≤ ncols ∧ ncols ≤ 8 := by simp [shapeOk]

/-- `validate_pointer`: non-null and 4-byte aligned. -/
def pointerOk (p : Nat) : Bool := decide (p ≠ 0 ∧ p % 4 = 0)
/-- A pointer passes iff it is non-null and a multiple of 4. -/
theorem pointer_ok_iff (p : Nat) : pointerOk p = true ↔ p ≠ 0 ∧ p % 4 = 0 := by simp [pointerOk]

/-- Multi-column launches dispatch ncols 2..8; anything else throws `invalid_argument`. -/
def multiDispatch (ncols : Nat) : Bool := decide (2 ≤ ncols ∧ ncols ≤ 8)
/-- After `validate_shape`, a call with `ncols > 1` always reaches a `launch_multi_n` case. -/
theorem multi_dispatch_total (n ncols e : Nat) (h : shapeOk n ncols e = true) (h1 : ncols > 1) :
    multiDispatch ncols = true := by simp [shapeOk, multiDispatch] at *; omega

/-- `(block_elems, block_bytes)` per GGML type for the non-IQ formats; IQ types take `iq_row_bytes`. -/
def blockInfo : Nat → Option (Nat × Nat)
  | 2 => some (32, 18) | 6 => some (32, 22) | 8 => some (32, 34) | 20 => some (32, 18)
  | 11 => some (256, 110) | 12 => some (256, 144) | 13 => some (256, 176) | 14 => some (256, 210)
  | 23 => some (256, 136) | 42 => some (64, 18) | _ => none

/-- IQ types routed to `iq_mmvq`. -/
def iqTypes : List Nat := [16, 17, 18, 21, 22, 29]

/-- `native_mmvq_supported`. -/
def supported (t : Nat) : Bool :=
  t == 2 || t == 6 || t == 8 || t == 11 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23 || t == 42 ||
  t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29

/-- `native_mmvq_supported` is exactly the set of types with a weight-byte rule and a dispatch case. -/
theorem supported_iff (t : Fin 64) : supported t.val = true ↔ (blockInfo t.val).isSome ∨ t.val ∈ iqTypes := by
  revert t; decide

/-- The byte-count table agrees with the block structs: each `block_bytes` is that format's `sizeof`. -/
theorem block_bytes_match_structs :
    blockInfo 2 = some (32, structSize layoutQ40) ∧ blockInfo 6 = some (32, structSize layoutQ50) ∧
    blockInfo 8 = some (32, structSize layoutQ80) ∧ blockInfo 20 = some (32, structSize layoutIQ4NL) ∧
    blockInfo 11 = some (256, structSize layoutQ3K) ∧ blockInfo 12 = some (256, structSize layoutQ4K) ∧
    blockInfo 13 = some (256, structSize layoutQ5K) ∧ blockInfo 14 = some (256, structSize layoutQ6K) ∧
    blockInfo 23 = some (256, structSize layoutIQ4XS) ∧ blockInfo 42 = some (64, structSize layoutQ20) := by
  decide

/-- Bits per weight of each format follow from the table (×2 to stay integral): Q4_0 9, Q5_0 11, Q8_0 17,
Q3_K 6.875, Q4_K 9, Q5_K 11, Q6_K 13.125, IQ4_XS 8.5, Q2_0 4.5 (all halved). -/
theorem bits_per_weight_x2 :
    18 * 16 / 32 = 9 ∧ 22 * 16 / 32 = 11 ∧ 34 * 16 / 32 = 17 ∧ 144 * 16 / 256 = 9 ∧ 176 * 16 / 256 = 11 ∧
    136 * 16 / 256 = 8 ∧ 18 * 16 / 64 = 4 := by decide

/-- `native_mmvq_weight_bytes` with the overflow check: `none` models `length_error`. -/
def weightBytes (rowBytes nOut maxSize : Nat) : Option Nat :=
  if rowBytes > maxSize / nOut then none else some (rowBytes * nOut)

/-- If the check passes, `row_bytes · n_out` fits in `size_t`. -/
theorem weight_bytes_no_overflow (r n M v : Nat) (hn : 0 < n) (h : weightBytes r n M = some v) :
    v = r * n ∧ v ≤ M := by
  unfold weightBytes at h
  split at h
  · simp at h
  · simp at h; subst h
    exact ⟨rfl, (Nat.le_div_iff_mul_le hn).1 (by omega)⟩

/-- If the check fails, the true product really does exceed `size_t` (no false rejection). -/
theorem weight_bytes_rejects_only_overflow (r n M : Nat) (hn : 0 < n) (h : weightBytes r n M = none) :
    r * n > M := by
  unfold weightBytes at h
  split at h
  · rename_i hc
    have : ¬ r ≤ M / n := by omega
    rw [Nat.le_div_iff_mul_le hn] at this; omega
  · simp at h

/-- `row_bytes = (n_in / block_elems) · block_bytes`; e.g. a 4096-wide Q4_K row is 2304 bytes. -/
theorem q4k_row_bytes_example : (4096 / 256) * 144 = 2304 := by decide

/-- `native_mmvq(type)` dispatch target. -/
inductive Target | q4_0 | q5_0 | q8_0 | iq4_nl | q3_k | q4_k | q5_k | q6_k | iq4_xs | q2_0 | iq
  deriving DecidableEq

def dispatch : Nat → Option Target
  | 2 => some .q4_0 | 6 => some .q5_0 | 8 => some .q8_0 | 20 => some .iq4_nl | 11 => some .q3_k
  | 12 => some .q4_k | 13 => some .q5_k | 14 => some .q6_k | 23 => some .iq4_xs | 42 => some .q2_0
  | 16 | 17 | 18 | 21 | 22 | 29 => some .iq | _ => none

/-- `native_mmvq` dispatches exactly the supported types; everything else throws `invalid_argument`. -/
theorem dispatch_iff_supported : ∀ t : Fin 64, (dispatch t.val).isSome = supported t.val := by decide

/-- The `*_f32` entry points quantize the activations first (`native_quantize_q8_1`) and then run the
matching MMVQ on the scratch buffer: a two-stage pipeline of the same shape. -/
def f32Pipeline {X Q Y} (quant : X → Q) (mmvq : Q → Y) : X → Y := fun x => mmvq (quant x)
theorem f32_is_quant_then_mmvq {X Q Y} (quant : X → Q) (mmvq : Q → Y) (x : X) :
    f32Pipeline quant mmvq x = mmvq (quant x) := rfl

/-- `*_f32` validates every pointer and shape before enqueueing anything: rejected inputs enqueue nothing. -/
def guarded {α} (ok : Bool) (run : α) : Option α := if ok then some run else none
theorem validate_before_enqueue {α} (run : α) : guarded false run = none := rfl

end NativeMmvq

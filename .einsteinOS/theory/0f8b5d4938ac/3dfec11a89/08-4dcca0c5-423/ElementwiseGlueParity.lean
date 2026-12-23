/-!
# MODULE: elementwise_glue_parity
SOURCES: src/kernels/elementwise_parity.cpp
Parity test of the layer-glue elementwise kernels: the GDN gate `softplus(alpha + dt) * ssm_a` with its
large-x branch, double-precision SiLU, exact scaling and the shared f32→f16 conversion, the weighted RMS
norm against its two rival readings, and the packed embedding-row gather at every code width.

## Source semantics
* Gate fixture: every third head is large (`22 + 6·(i mod 17)`, up to 118, past f32 exp overflow at 88);
  `ssm_a = -(|g| + 0.1) < 0`, so `gate = softplus·ssm_a ≤ 0` and `exp(gate) < 1`: the state decays.
* The softplus branch only changes the f32 answer where `expf` overflows; the threshold 20 is conservative.
* RMS norm: divisor `sqrt(Σx²/cols + eps)` times w; the rivals are the sum reading (`gdn_l2_norm`, off by
  sqrt(cols) = 16 at cols = 256) and the no-weight reading; a null w is legal and means "times 1".
* The kernel is in place, so the input must be re-uploaded before a second run.
* Embedding gather: code width bits ∈ {2,4,8}, `8/bits` codes per byte, code i at bits
  `(i % per_byte)·bits` of byte `i / per_byte`, bias −1/−7/−16, value `(code+bias)·scale[group] (+ offset)`;
  outputs go to `out+1 .. out+n` with guard cells at both ends untouched; the test also requires that
  unfused multiply-add differs from FMA somewhere (non-vacuity).

## Form template identifiers
* `gdn_gate` → `gate`; `softplus` → `softplus`; `rms_norm_weighted` → `rmsDivisorSq`
* `embedding_gather` → `codeAt`, `biasOf`; guard sentinel `-12345` → `guard`
-/

namespace ElementwiseGlueParity

-- § the gate fixture

def large (i : Nat) : Bool := i % 3 == 0
def alphaLarge (i : Nat) : Nat := 22 + 6 * (i % 17)

/-- Every large head's alpha is above the branch threshold 20. -/
theorem large_above_20 (i : Nat) : 20 < alphaLarge i := by unfold alphaLarge; omega

/-- Large alphas reach at most 118, and the fixture does reach past 88 (exp overflow in f32). -/
theorem large_range (i : Nat) : alphaLarge i ≤ 118 := by
  unfold alphaLarge; have := Nat.mod_lt i (show 0 < 17 by decide); omega

theorem reaches_past_overflow : alphaLarge 48 = 106 ∧ 88 < 106 := by decide

/-- Of the 48 heads, 16 are large: the fixture crosses the branch. -/
theorem sixteen_large : ((List.range 48).filter large).length = 16 := by decide

/-- `ssm_a = -(|g| + 0.1)` modelled in tenths: `-(n + 1)` is negative for every n. -/
theorem ssm_a_negative (n : Nat) : -((n : Int) + 1) < 0 := by omega

/-- softplus is non-negative and ssm_a negative, so the gate is non-positive: the state decays. -/
theorem gate_nonpos (sp a : Int) (hsp : 0 ≤ sp) (ha : a < 0) : sp * a ≤ 0 :=
  Int.mul_nonpos_of_nonneg_of_nonpos hsp (Int.le_of_lt ha)

/-- A positive ssm_a would flip the sign: gate > 0, growth instead of decay. -/
theorem positive_a_grows (sp a : Int) (hsp : 0 < sp) (ha : 0 < a) : 0 < sp * a := Int.mul_pos hsp ha

def softplus (f : Int → Int) (x : Int) : Int := if x > 20 then x else f x

/-- The branch returns x exactly above 20, so a saturating `exp` never reaches the gate. -/
theorem branch_identity (f : Int → Int) (x : Int) (h : 20 < x) : softplus f x = x := by
  simp [softplus, h]

-- § SiLU, scale, f16

/-- `scale_inplace` is exact: the kernel and the oracle evaluate the same single product per element. -/
theorem scale_same (s : Int) (xs : List Int) : xs.map (· * s) = xs.map (fun x => x * s) := rfl

/-- The scale 1/sqrt(128) belongs to head_dim 128 (128 = 2^7). -/
theorem head_dim_pow : 2 ^ 7 = 128 := by decide

-- § RMS norm and its rivals

/-- Squared divisor of the right reading, times cols: Σx² + cols·eps. -/
def rmsDivisorSq (ss cols eps : Nat) : Nat := ss + cols * eps
/-- Squared divisor of the sum reading, times cols: cols·(Σx² + eps). -/
def sumDivisorSq (ss cols eps : Nat) : Nat := cols * (ss + eps)

/-- With eps = 0 the sum reading's squared divisor is exactly cols times the mean reading's. -/
theorem sum_vs_mean (ss cols : Nat) : sumDivisorSq ss cols 0 = cols * rmsDivisorSq ss cols 0 := by
  simp [sumDivisorSq, rmsDivisorSq]

/-- At cols = 256 that is a factor sqrt(256) = 16 in the divisor. -/
theorem sixteen : 16 * 16 = 256 := by decide

/-- A null weight is legal and means multiplication by 1. -/
def weightOr (w : Option Int) : Int := w.getD 1

theorem null_weight_is_one : weightOr none = 1 := rfl

/-- In place: running the kernel again on its own output applies it twice; re-uploading x first makes the
second run see the oracle's input again. -/
theorem reupload (f : List Int → List Int) (x : List Int) :
    (let _buf := f x; let buf' := x; f buf') = f x := rfl

/-- The real `attn_q`-norm shape is 24 × 256 = 6144 elements, the count the fixture-bug report showed. -/
theorem rms_shape : 24 * 256 = 6144 := by decide

-- § embedding gather

def perByte (bits : Nat) : Nat := 8 / bits
def biasOf (bits : Nat) : Int := if bits = 2 then -1 else if bits = 4 then -7 else -16

/-- Codes per byte: 4, 2, 1 for widths 2, 4, 8. -/
theorem per_byte_values : perByte 2 = 4 ∧ perByte 4 = 2 ∧ perByte 8 = 1 := by decide

/-- Biases: −1, −7, −16. -/
theorem bias_values : biasOf 2 = -1 ∧ biasOf 4 = -7 ∧ biasOf 8 = -16 := by decide

def codeAt (bytes : List Nat) (bits i : Nat) : Nat :=
  (bytes.getD (i / perByte bits) 0 >>> ((i % perByte bits) * bits)) &&& (2 ^ bits - 1)

/-- 4-bit packing round-trips for every byte: nibble 0 then nibble 1. -/
theorem pack4_roundtrip :
    (List.range 256).all (fun b => codeAt [b] 4 0 + codeAt [b] 4 1 * 16 == b) = true := by
  set_option maxRecDepth 20000 in decide

/-- 2-bit packing round-trips for every byte. -/
theorem pack2_roundtrip :
    (List.range 256).all (fun b =>
      codeAt [b] 2 0 + codeAt [b] 2 1 * 4 + codeAt [b] 2 2 * 16 + codeAt [b] 2 3 * 64 == b) = true := by
  set_option maxRecDepth 20000 in decide

/-- Code i of a multi-byte row lives in byte i / per_byte: code 5 at width 2 is code 1 of byte 1. -/
theorem code_in_later_byte : codeAt [0x00, 0x04] 2 5 = 1 := by decide

/-- Both fixture row lengths divide by every code-per-byte count and every group size. -/
theorem row_lengths_divide :
    [320, 2560].all (fun n => [4, 2, 1, 16, 32, 64].all fun d => n % d == 0) = true := by decide

/-- Decoded integers span [bias, 2^bits − 1 + bias]: width 2 gives −1..2, width 4 gives −7..8,
width 8 gives −16..239. -/
theorem decoded_ranges :
    biasOf 2 + 3 = 2 ∧ biasOf 4 + 15 = 8 ∧ biasOf 8 + 255 = 239 := by decide

/-- Outputs go to positions 1..n of an (n+2)-cell buffer: never the guard at 0 nor the one at n+1. -/
theorem guards_untouched (n i : Nat) (hi : i < n) : i + 1 ≠ 0 ∧ i + 1 ≠ n + 1 ∧ i + 1 < n + 2 := by
  omega

/-- Row r's scales start at `r·row_groups` and its codes at `r·row_bytes`: group of element i is
`r·row_groups + i/group`, inside row r's groups. -/
theorem group_in_row (r rowGroups group i n : Nat) (hg : 0 < group) (hn : n = rowGroups * group)
    (hi : i < n) : r * rowGroups + i / group < (r + 1) * rowGroups := by
  have : i / group < rowGroups := by
    rw [Nat.div_lt_iff_lt_mul hg]; rw [hn] at hi; exact hi
  rw [Nat.add_mul, Nat.one_mul]; omega

/-- The case count: 3 widths × 3 groups × 2 lengths × 2 offset modes × 3 rows = 108 row cases. -/
theorem case_count : 3 * 3 * 2 * 2 * 3 = 108 := by decide

/-- The embedding check fails on any mismatch or guard failure, and also when no FMA difference was ever
seen (the oracle would then be unable to tell fused from unfused arithmetic). -/
def embeddingFails (mismatches guards fmaDiff : Nat) : Bool :=
  mismatches != 0 || guards != 0 || fmaDiff == 0

theorem embedding_needs_fma_witness : embeddingFails 0 0 0 = true ∧ embeddingFails 0 0 3 = false := by
  decide

end ElementwiseGlueParity

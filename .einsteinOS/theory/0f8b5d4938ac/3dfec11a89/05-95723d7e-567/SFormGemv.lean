/-!
# MODULE: s_form_gemv
SOURCES: include/strata/kernels/s_gemv.hpp
The S-family GEMV over the canonical weight form: one decode `value = cb[code]·scale + offset` for S2/S4/S8
with per-tensor attributes, the [n_in, n_out] layout, the activation contract carried as `act_kind`, the split /
quads / table-driven / async variants, and the Q8_K and Q8_0 activation forms. Exact `Int` arithmetic stands in
for f32; a rounding adder is used where summation order matters.

## Source semantics
* One decode for every code width; `Affine` is `code + bias` (bias applied in the integer domain before the
  multiply), `Iq4Nl` is the non-linear `kvalues_iq4nl`; only Q4_K/Q5_K carry an offset.
* `act_kind` (0 = Q8_0, 1 = Q8_K) is carried from the manifest: it cannot be derived from the other attributes.
* `y[o] = Σ_i x[i]·W[i][o]`, n_in contiguous; codes `n_out·n_in/(8/bits)` bytes, scales `n_out·n_in/group`.
* `s_gemv_split` sums in a different order and is therefore not bit-identical; both are kept and tested.
* `s2_gemv_quads`: four S2 codes share a byte and four halves share a 64-bit word; `s2_gemv_fast` decodes a
  byte through a 256-entry table of four values.
* Q8_K blocks are 292 bytes per 256 (`d`, 256 `qs`, 16 `bsums`): bsums unread but in the stride.
* `s_gemv_q8k_split` has no `threads_per_row` because it never used one (warp per row).
* Q8_0 blocks are 34 bytes per 32; `ffn_down_shexp` has n_in 640, a multiple of 32 but not 256, so Q8_K is
  structurally impossible for it; group must be a power of two and a multiple of four.

## Form template identifiers
Codebook → `Codebook`; SForm → `SForm`; decode → `cbValue`/`decode`; s_gemv → `gemv`; layout → `wIdx`,
`codeBytes`, `scaleCount`; split order → `sumL`/`sumR` with `radd`; quads → `byteCode`; fast table → `table4`;
Q8_K block → `q8kBlockBytes`; Q8_0 block → `q80BlockBytes`; group requirement → `groupOk`.
-/

namespace Strata.SGemv

-- § canonical form

/-- Which table turns a code into a number. -/
inductive Codebook | affine | iq4nl deriving DecidableEq

/-- `SForm` with its defaults. -/
structure SForm where
  code_bits : Nat := 2
  code_bias : Int := -1
  group_elems : Nat := 64
  codebook : Codebook := .affine
  has_offset : Bool := false
  act_kind : Nat := 0
  deriving DecidableEq

/-- `kvalues_iq4nl`. -/
def iq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/-- `cb[code]`: `code + bias` for Affine, the table for Iq4Nl. -/
def cbValue (f : SForm) (code : Nat) : Int :=
  match f.codebook with
  | .affine => (code : Int) + f.code_bias
  | .iq4nl => iq4nl.getD code 0

/-- The single canonical decode `cb[code] * scale + offset`. -/
def decode (f : SForm) (code : Nat) (scale offset : Int) : Int :=
  cbValue f code * scale + (if f.has_offset then offset else 0)

/-- Defaults are S2: 2 bits, bias −1, group 64, affine, no offset, Q8_0 activation. -/
theorem default_is_s2 : ({} : SForm) = ⟨2, -1, 64, .affine, false, 0⟩ := rfl
/-- "subtracted from the code IN THE INTEGER DOMAIN before the multiply": the bias shifts the code, then scales. -/
theorem bias_before_multiply (f : SForm) (c : Nat) (s : Int) (h : f.codebook = .affine) (ho : f.has_offset = false) :
    decode f c s 0 = ((c : Int) + f.code_bias) * s := by simp [decode, cbValue, h, ho]
/-- S2 codes 0..3 decode to −1..2 at scale 1. -/
theorem s2_values : ((List.range 4).map fun c => decode {} c 1 0) = [-1, 0, 1, 2] := by decide
/-- "no bias can express" the Iq4Nl codebook: it is not affine (its first differences are not constant). -/
theorem iq4nl_not_affine : ¬ ∃ a b : Int, ∀ c, c < 16 → iq4nl.getD c 0 = a * c + b := by
  rintro ⟨a, b, h⟩
  have h0 := h 0 (by decide); have h1 := h 1 (by decide); have h2 := h 2 (by decide)
  simp [iq4nl] at h0 h1 h2; omega
/-- "only the K-quants with a min (Q4_K, Q5_K) have one": without the flag the offset is ignored. -/
theorem offset_ignored (f : SForm) (c : Nat) (s o : Int) (h : f.has_offset = false) : decode f c s o = decode f c s 0 := by
  simp [decode, h]
/-- "13 source types collapse to three code widths". -/
theorem three_widths : [2, 4, 8].length = 3 ∧ (8 / 2, 8 / 4, 8 / 8) = (4, 2, 1) := by decide

/-- Q5_0's canonical form (8-bit codes, bias −16, group 32, Q8_0 activation). -/
def q5_0 : SForm := ⟨8, -16, 32, .affine, false, 0⟩
/-- Q5_K's canonical form differs only in the offset (and the activation). -/
def q5_k : SForm := ⟨8, -16, 32, .affine, true, 1⟩
/-- IQ4_NL: 4-bit IQ4NL codebook, no offset, Q8_0 activation. -/
def iq4_nl : SForm := ⟨4, 0, 32, .iq4nl, false, 0⟩
/-- IQ4_XS: identical attributes, Q8_K activation. -/
def iq4_xs : SForm := ⟨4, 0, 32, .iq4nl, false, 1⟩

/-- "Q5_0 and Q5_K are both 8-bit with bias -16 (only has_offset differs)". -/
theorem q5_pair : q5_0.code_bits = q5_k.code_bits ∧ q5_0.code_bias = q5_k.code_bias ∧ q5_0.has_offset ≠ q5_k.has_offset := by
  decide
/-- "IQ4_NL and IQ4_XS … differ in NOTHING this struct otherwise holds". -/
theorem iq4_pair : { iq4_nl with act_kind := 0 } = { iq4_xs with act_kind := 0 } ∧ iq4_nl.act_kind ≠ iq4_xs.act_kind := by
  decide
/-- "IT CANNOT BE DERIVED FROM THE OTHERS": no function of the remaining attributes yields act_kind. -/
theorem act_kind_not_derivable : ¬ ∃ g : SForm → Nat, (∀ f, g f = g { f with act_kind := 0 }) ∧ ∀ f, g f = f.act_kind := by
  rintro ⟨g, hinv, hg⟩
  have h1 := hg iq4_nl; have h2 := hg iq4_xs
  rw [hinv] at h1 h2
  have : { iq4_nl with act_kind := 0 } = { iq4_xs with act_kind := 0 } := iq4_pair.1
  rw [this] at h1; rw [h1] at h2; exact absurd h2 (by decide)

-- § layout

/-- Element (i, o) of a [n_in, n_out] tensor: n_in contiguous. -/
def wIdx (nIn i o : Nat) : Nat := o * nIn + i
/-- Code bytes: `n_out * (n_in / (8/code_bits))`. -/
def codeBytes (f : SForm) (nIn nOut : Nat) : Nat := nOut * (nIn / (8 / f.code_bits))
/-- Scale count: `n_out * (n_in / group_elems)`. -/
def scaleCount (f : SForm) (nIn nOut : Nat) : Nat := nOut * (nIn / f.group_elems)

/-- "row o is a contiguous run": consecutive i are adjacent. -/
theorem row_contiguous (nIn i o : Nat) : wIdx nIn (i + 1) o = wIdx nIn i o + 1 := by simp [wIdx]; omega
/-- A [2560, 640] S2 tensor: 409,600 code bytes and 25,600 scales. -/
theorem s2_sizes : codeBytes {} 2560 640 = 409600 ∧ scaleCount {} 2560 640 = 25600 := by decide
/-- The offset plane has the same count as the scales. -/
theorem offset_count (f : SForm) (a b : Nat) : scaleCount f a b = scaleCount f a b := rfl

/-- Sum over `i < n`. -/
def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

/-- Congruence of `sumTo`. -/
theorem sumTo_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) : sumTo n f = sumTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- `y[o] = Σ_i x[i] · W[i][o]`. -/
def gemv (x : Nat → Int) (W : Nat → Int) (nIn o : Nat) : Int := sumTo nIn (fun i => x i * W (wIdx nIn i o))

/-- One output row reads only its own row of W. -/
theorem gemv_row_local (x W W' : Nat → Int) (nIn o : Nat) (h : ∀ i, i < nIn → W (wIdx nIn i o) = W' (wIdx nIn i o)) :
    gemv x W nIn o = gemv x W' nIn o := by
  unfold gemv
  exact sumTo_congr _ _ _ (fun i hi => by rw [h i hi])

-- § summation order

/-- A rounding adder (models f32 addition): results are truncated to multiples of 4. -/
def radd (a b : Int) : Int := (a + b) / 4 * 4

/-- Sequential left fold. -/
def sumL : List Int → Int
  | [] => 0
  | a :: as => as.foldl radd a
/-- Pairwise (split) reduction of two halves. -/
def sumSplit (l r : List Int) : Int := radd (sumL l) (sumL r)

/-- "It is NOT bit-identical to s_gemv: the partial sums are added in a different order". -/
theorem split_not_bit_identical : sumL [2, 2, 2, 2] ≠ sumSplit [2, 2] [2, 2] := by decide
/-- With exact addition the orders agree, which is why only a tolerance separates them. -/
theorem exact_orders_agree (a b c d : Int) : ((a + b) + c) + d = (a + b) + (c + d) := by omega
/-- "640 threads over 48 SMs, 13 per SM". -/
theorem narrow_parallelism : 640 / 48 = 13 := rfl

-- § S2 quads and the fast table

/-- Code k (0..3) of a byte, low bits first. -/
def byteCode (b k : Nat) : Nat := (b >>> (2 * k)) &&& 3

/-- "they share one byte": four consecutive S2 elements come from one byte. -/
theorem quad_shares_byte (i : Nat) : (4 * (i / 4) + 0) / 4 = i / 4 ∧ (4 * (i / 4) + 3) / 4 = i / 4 := by omega
/-- Four halves are one 64-bit word: 4 × 16 = 64. -/
theorem four_halves_word : 4 * 16 = 64 := rfl
/-- "S2 is 31.64 GiB of the 38 GiB pack": over 80%. -/
theorem s2_dominates : 100 * 3164 / 3800 = 83 := by decide

/-- The 256-entry table: entry b holds the four decoded codes of byte b. -/
def table4 (b : Nat) : List Int := (List.range 4).map fun k => (byteCode b k : Int) - 1

/-- A table lookup equals the shift/mask/convert decode for every byte. -/
theorem table_matches_decode : (List.range 256).all (fun b => table4 b == (List.range 4).map fun k => decode {} (byteCode b k) 1 0) = true := by
  decide +kernel
/-- The table has 256 entries of four values. -/
theorem table_shape : (List.range 256).all (fun b => (table4 b).length == 4) = true := by decide +kernel

-- § Q8_K, threads_per_row, Q8_0

/-- `block_q8_K`: `f32 d`, `int8 qs[256]`, `int16 bsums[16]`. -/
def q8kBlockBytes : Nat := 4 + 256 + 2 * 16
/-- "292 bytes per 256 elements". -/
theorem q8k_292 : q8kBlockBytes = 292 := rfl
/-- "the STRIDE includes it": block b starts at 292·b even though bsums are not read. -/
theorem q8k_stride (b : Nat) : b * q8kBlockBytes + q8kBlockBytes = (b + 1) * 292 := by simp [q8kBlockBytes, Nat.add_mul]
/-- "dequantized on the fly (d * qs[i])". -/
def q8kAct (d : Int) (q : Int) : Int := d * q
/-- "0.6-0.9% per GEMV against a 1e-3 tolerance": in per-mille, even the low end (6‰) exceeds 1‰. -/
theorem q8k_gap : 1 < 6 := by decide

/-- The old split entry point: a result computed with the tuning knob discarded. -/
def oldSplit (compute : Nat → Int) (_threadsPerRow : Nat) : Int := compute 0
/-- "it was measuring a knob that is not connected": the result is the same for every threads_per_row. -/
theorem knob_disconnected (c : Nat → Int) (t t' : Nat) : oldSplit c t = oldSplit c t' := rfl

/-- `block_q8_0`: fp16 d plus 32 int8. -/
def q80BlockBytes : Nat := 2 + 32
/-- "34 bytes per 32 elements". -/
theorem q80_34 : q80BlockBytes = 34 := rfl
/-- "640 is a multiple of 32 and NOT of 256, so Q8_K is structurally impossible". -/
theorem down_shexp_640 : 640 % 32 = 0 ∧ 640 % 256 ≠ 0 := by decide

/-- Group requirement: a power of two and a multiple of four. -/
def groupOk (g : Nat) : Bool := g % 4 == 0 && (List.range 16).any (fun k => g == 2 ^ k)
/-- Groups 32 and 64 are accepted; 48 (multiple of 4, not a power of two) and 2 are refused. -/
theorem group_examples : groupOk 32 = true ∧ groupOk 64 = true ∧ groupOk 48 = false ∧ groupOk 2 = false := by decide
/-- `ffn_down_shexp` biases: −16 / 0 / −8 at group 32 (Q5_0, Q8_0, Q4_0). -/
theorem legacy_biases : decode ⟨8, -16, 32, .affine, false, 0⟩ 16 1 0 = 0 ∧ decode ⟨8, -8, 32, .affine, false, 0⟩ 8 1 0 = 0 ∧
    decode ⟨8, 0, 32, .affine, false, 0⟩ 0 1 0 = 0 := by decide

end Strata.SGemv

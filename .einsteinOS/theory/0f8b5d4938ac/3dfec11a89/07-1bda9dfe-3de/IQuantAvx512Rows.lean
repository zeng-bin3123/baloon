/-!
# MODULE: iquant_avx512_rows
SOURCES: src/kernels/cpu/iq_avx512.cpp
The i-quant expert rows in 512-bit lanes for several tokens at once: each 64-value chunk of a 256-value block
is decoded once into grid magnitudes, a 64-bit sign mask and a scale vector, and every token applies them with
a masked subtract, `maddubs` and `madd`; integer sums per block are scaled by d_x·d_y·K as ggml's generic
references do. Formats IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22); IQ1_M stays on ggml-cpu.

## Source semantics
- Block sizes per 256 values: IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98, IQ3_S 110 bytes, each starting with
  the fp16 d; every field chunk j (0..3) reads lies inside its block and in its own field.
- Scales are odd 2s+1 with s a 4-bit field (1..31); sign indices are 7 bits, four per u32 plus a 4-bit scale.
- Grid indices: IQ2_XS 9 bits (+7-bit sign index in a u16), IQ2_S 8 + 2 high bits from qh (10 bits), IQ3_S 8 + 1
  high bit (9 bits).
- `scales4` gives int16 lane k the scale of group k/8.
- Applying the sign to the activation (masked subtract) gives the same products as applying it to the weight.
- `maddubs` (u8·s8 pairs into s16) never saturates for grid magnitudes ≤ 62 and |y| ≤ 128, and `madd` with a
  scale ≤ 31 fits int32.
- K = 1/8 for the IQ2 formats, 1/4 for IQ3_XXS, 1 for IQ3_S.
- Dot rows take 1..4 tokens directly and split more into groups of 4; gate/up rows take up to 8.

## Form template identifiers
Fmt<TY>::bytes → `blockBytes`; Fmt<TY>::K → `kNum`/`kDen`; scales4 → `scaleLane`; masked subtract →
`signedDot`; dot_rows_nt default → `groups4`; iq512_supported → `supported`.
-/
set_option linter.unusedVariables false

namespace IQuantAvx512Rows

-- § block layouts

/-- Bytes per 256-value block of each supported ggml type. -/
def blockBytes : Nat → Nat
  | 16 => 66 | 17 => 74 | 22 => 82 | 18 => 98 | 21 => 110 | _ => 0

/-- IQ2_XXS: d (2) + 32 u16 of grid/sign data. -/
theorem iq2xxs_layout : blockBytes 16 = 2 + 32 * 2 := rfl
/-- IQ2_XS: d + 32 u16 qs + 8 scale bytes. -/
theorem iq2xs_layout : blockBytes 17 = 2 + 64 + 8 := rfl
/-- IQ2_S: d + 32 grid bytes + 32 sign bytes + 8 qh + 8 scales. -/
theorem iq2s_layout : blockBytes 22 = 2 + 32 + 32 + 8 + 8 := rfl
/-- IQ3_XXS: d + 64 grid bytes + 8 u32 of sign indices and scales. -/
theorem iq3xxs_layout : blockBytes 18 = 2 + 64 + 8 * 4 := rfl
/-- IQ3_S: d + 64 qs + 8 qh + 32 signs + 4 scales. -/
theorem iq3s_layout : blockBytes 21 = 2 + 64 + 8 + 32 + 4 := rfl

/-- IQ2_XXS chunk j reads 16 bytes at 2 + 16j, inside the block. -/
theorem iq2xxs_chunk (j : Nat) (hj : j < 4) : 2 + 16 * j + 16 ≤ blockBytes 16 := by simp [blockBytes]; omega
/-- IQ2_XS chunk j reads qs at 2 + 16j and its two scale bytes at 66 + 2j, both inside, scales after qs. -/
theorem iq2xs_chunk (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 2 ≤ blockBytes 17 := by simp [blockBytes]; omega
/-- IQ2_S chunk j: grid bytes [2+8j, +8), signs [34+8j, +8), qh at 66+2j, scales at 74+2j — four fields in order. -/
theorem iq2s_chunk (j : Nat) (hj : j < 4) :
    2 + 8 * j + 8 ≤ 34 ∧ 34 + 8 * j + 8 ≤ 66 ∧ 66 + 2 * j + 2 ≤ 74 ∧ 74 + 2 * j + 2 ≤ blockBytes 22 := by
  simp [blockBytes]; omega
/-- IQ3_XXS chunk j: 16 grid bytes at 2 + 16j and two u32 at 66 + 8j. -/
theorem iq3xxs_chunk (j : Nat) (hj : j < 4) : 2 + 16 * j + 16 ≤ 66 ∧ 66 + 8 * j + 8 ≤ blockBytes 18 := by
  simp [blockBytes]; omega
/-- IQ3_S chunk j: qs at 2 + 16j, qh at 66 + 2j, signs at 74 + 8j, its scale byte at 106 + j. -/
theorem iq3s_chunk (j : Nat) (hj : j < 4) :
    2 + 16 * j + 16 ≤ 66 ∧ 66 + 2 * j + 2 ≤ 74 ∧ 74 + 8 * j + 8 ≤ 106 ∧ 106 + j + 1 ≤ blockBytes 21 := by
  simp [blockBytes]; omega
/-- Four chunks of 64 values make one 256-value block (QK_K). -/
theorem four_chunks : 4 * 64 = 256 := rfl
/-- A row of n_embd = 2560 values is exactly 10 blocks. -/
theorem embd_blocks : 2560 / 256 = 10 ∧ 2560 % 256 = 0 := by decide

-- § scales and indices

/-- A block scale from a 4-bit field. -/
def oddScale (s : Nat) : Nat := 2 * (s % 16) + 1
/-- Every scale is odd and in [1, 31]. -/
theorem oddScale_range (s : Nat) : 1 ≤ oddScale s ∧ oddScale s ≤ 31 ∧ oddScale s % 2 = 1 := by
  unfold oddScale; have := Nat.mod_lt s (show 0 < 16 by decide); omega
/-- A u32 of IQ2_XXS / IQ3_XXS holds four 7-bit sign indices (shifts 0, 7, 14, 21) and a 4-bit scale at 28. -/
theorem sign_word_fields : 7 * 4 = 28 ∧ 28 + 4 = 32 := ⟨rfl, rfl⟩
/-- Each sign index addresses the 128-entry ksigns table. -/
theorem sign_index_lt (a k : Nat) : (a >>> k) % 128 < 128 := Nat.mod_lt _ (by decide)
/-- IQ2_XS: a u16 is a 9-bit grid index (512 entries) and a 7-bit sign index (v >> 9). -/
theorem iq2xs_u16 (v : Nat) (hv : v < 65536) : v % 512 < 512 ∧ v / 512 < 128 := by omega
/-- IQ2_S grid index: a byte plus two high bits from qh, below the 1024-entry grid. -/
theorem iq2s_index (q h : Nat) (hq : q < 256) (hh : h < 4) : q + 256 * h < 1024 := by omega
/-- IQ3_S grid index: a byte plus one high bit, below the 512-entry grid. -/
theorem iq3s_index (q b : Nat) (hq : q < 256) (hb : b < 2) : q + 256 * b < 512 := by omega

/-- `scales4`'s permutation: int16 lane k (two values each) takes group k/8's scale. -/
def scaleLane (k : Nat) : Nat := k / 8
/-- Lanes 0–7 take s0, 8–15 s1, 16–23 s2, 24–31 s3: each 16-value quarter of the chunk has one scale. -/
theorem scaleLane_quarters : (List.range 32).map scaleLane =
    List.replicate 8 0 ++ List.replicate 8 1 ++ List.replicate 8 2 ++ List.replicate 8 3 := by decide

-- § signs on the activation

/-- The chunk dot with the sign applied to the activation (masked subtract: −y where the mask bit is set). -/
def signedDot : List (Bool × Int × Int) → Int
  | [] => 0
  | (m, g, y) :: r => g * (if m then -y else y) + signedDot r
/-- The ggml reference applies the sign to the weight. -/
def refDot : List (Bool × Int × Int) → Int
  | [] => 0
  | (m, g, y) :: r => (if m then -g else g) * y + refDot r
/-- SIGNING THE ACTIVATION IS SIGNING THE WEIGHT: the two dots are equal, so one decoded weight vector serves
every token. -/
theorem sign_on_activation (r : List (Bool × Int × Int)) : signedDot r = refDot r := by
  induction r with
  | nil => rfl
  | cons p r ih =>
    obtain ⟨m, g, y⟩ := p
    cases m <;> simp [signedDot, refDot, ih, Int.mul_neg, Int.neg_mul]

-- § no saturation

/-- `maddubs` adds two u8·s8 products into s16: with grid magnitudes ≤ 62 and |y| ≤ 128 it never saturates. -/
theorem maddubs_no_saturation (g1 g2 : Nat) (y1 y2 : Int) (h1 : g1 ≤ 62) (h2 : g2 ≤ 62)
    (hy1 : -128 ≤ y1 ∧ y1 ≤ 128) (hy2 : -128 ≤ y2 ∧ y2 ≤ 128) :
    -32768 ≤ (g1 : Int) * y1 + (g2 : Int) * y2 ∧ (g1 : Int) * y1 + (g2 : Int) * y2 ≤ 32767 := by
  have a1 : (g1 : Int) * y1 ≤ 62 * 128 := by
    have : (g1 : Int) ≤ 62 := by omega
    rcases Int.le_total 0 y1 with h | h
    · exact Int.mul_le_mul this (by omega) h (by decide)
    · have : (g1 : Int) * y1 ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
  have a2 : (g2 : Int) * y2 ≤ 62 * 128 := by
    have : (g2 : Int) ≤ 62 := by omega
    rcases Int.le_total 0 y2 with h | h
    · exact Int.mul_le_mul this (by omega) h (by decide)
    · have : (g2 : Int) * y2 ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
  have b1 : -(62 * 128) ≤ (g1 : Int) * y1 := by
    have : (g1 : Int) * (-y1) ≤ 62 * 128 := by
      rcases Int.le_total 0 (-y1) with h | h
      · exact Int.mul_le_mul (by omega) (by omega) h (by decide)
      · have : (g1 : Int) * (-y1) ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
    rw [Int.mul_neg] at this; omega
  have b2 : -(62 * 128) ≤ (g2 : Int) * y2 := by
    have : (g2 : Int) * (-y2) ≤ 62 * 128 := by
      rcases Int.le_total 0 (-y2) with h | h
      · exact Int.mul_le_mul (by omega) (by omega) h (by decide)
      · have : (g2 : Int) * (-y2) ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) h; omega
    rw [Int.mul_neg] at this; omega
  omega
/-- `madd` of two s16 pair sums (|·| ≤ 15872) by a scale ≤ 31 fits comfortably in int32. -/
theorem madd_fits : 2 * 15872 * 31 < 2 ^ 31 := by decide

-- § format constants and support

/-- The format constant K as a fraction kNum/kDen. -/
def kNum : Nat → Nat | 21 => 1 | _ => 1
/-- Denominator of K. -/
def kDen : Nat → Nat | 16 => 8 | 17 => 8 | 22 => 8 | 18 => 4 | 21 => 1 | _ => 1
/-- The IQ2 formats use K = 1/8, IQ3_XXS 1/4, IQ3_S 1. -/
theorem k_values : kDen 16 = 8 ∧ kDen 17 = 8 ∧ kDen 22 = 8 ∧ kDen 18 = 4 ∧ kDen 21 = 1 := by decide

/-- The formats this file computes. -/
def supported (t : Nat) : Bool := t == 16 || t == 17 || t == 18 || t == 21 || t == 22
/-- IQ1_M (29) is not one of them: it stays on ggml-cpu. -/
theorem iq1m_unsupported : supported 29 = false := rfl
/-- Every supported format has a defined block size. -/
theorem supported_has_layout (t : Nat) (h : supported t = true) : 0 < blockBytes t := by
  simp [supported] at h; rcases h with (((rfl | rfl) | rfl) | rfl) | rfl <;> decide
/-- Q2_0 (42) is not an i-quant here; its rows use the Q2_0 kernels. -/
theorem q2_unsupported : supported 42 = false := rfl

-- § token grouping

/-- The token groups dot_rows_nt uses: up to 4 at a time. -/
def groups4 : Nat → List Nat
  | 0 => []
  | n + 1 => if n + 1 ≤ 4 then [n + 1] else 4 :: groups4 (n + 1 - 4)
termination_by n => n
decreasing_by omega
/-- The groups of 4 cover every token exactly once. -/
theorem groups4_sum (n : Nat) : (groups4 n).sum = n := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [groups4]
    | succ m =>
      unfold groups4; split
      · simp
      · simp only [List.sum_cons]; rw [ih (m + 1 - 4) (by omega)]; omega
/-- No group exceeds 4 tokens, the largest dot instantiation. -/
theorem groups4_le (n : Nat) : ∀ k ∈ groups4 n, k ≤ 4 := by
  induction n using Nat.strongRecOn with
  | _ n ih =>
    cases n with
    | zero => simp [groups4]
    | succ m =>
      unfold groups4; split
      · intro k hk; simp at hk; omega
      · intro k hk; simp only [List.mem_cons] at hk; rcases hk with rfl | hk
        · omega
        · exact ih _ (by omega) k hk
/-- A window of 5 tokens is computed as 4 + 1. -/
theorem five_tokens : groups4 5 = [4, 1] := by simp [groups4]

/-- Gate row r of an expert is at r·gu_row and its up row at up_off + r·gu_row. -/
theorem gate_up_rows (r gu nff : Nat) (hr : r < nff) : r * gu + gu ≤ nff * gu := by
  have := Nat.mul_le_mul_right gu hr; rw [Nat.succ_mul] at this; exact this

end IQuantAvx512Rows

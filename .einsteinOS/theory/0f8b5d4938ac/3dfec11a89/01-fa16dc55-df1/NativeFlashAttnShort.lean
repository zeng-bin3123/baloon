/-!
# MODULE: native_flash_attn_short
SOURCES: src/kernels/cuda/native_flash_attn.cu
A specialization of llama.cpp's fattn-vec kernel for a short context (≤ 256 cells) with 24 query heads of
256 dims over 2 f16 KV heads: one block of 4 warps per query head, 8 threads per K·Q dot, an online softmax
over 128-cell tiles with the reference's fused rescale order, then a cross-warp max/sum merge.

## Source semantics
* The host accepts only `n_head = 24`, `n_head_kv = 2`, `head_dim = 256`, `idx_block = 4`, `capacity ≥ 256`,
  `1 ≤ max_context ≤ 256`, an explicit stream, and non-null aligned pairwise-disjoint spans.
* The device trusts a step only if `1 ≤ width ≤ max_context`, `n_kv = width`, `pos = width - 1`,
  `n_bid = width / 4`; otherwise it writes the status code and a quiet NaN (`0x7fc00000`) to every output.
* Query head `h` reads KV head `h / 12`; the scale is `0.0625 = 1/sqrt(256)`.
* A lane owns query dims `2(i0 + (lane%8)*4 + j)` and `+1`; tile cell `base + 32 warp + (lane & ~7) + row`.
* Cells at or past `width` read zeros and get `-inf`, so no K/V element past the selection is read.
* The online softmax keeps `sum = Σ e^{s - m}` and `vkq = Σ e^{s - m} v` exact under max updates, and the
  cross-warp merge rescales each warp by `e^{m_w - M}`.

## Form template identifiers
native_flash_attn_short_step → `accepts`; attend step check → `stepValid`/`qNaN`; q/K dim ownership →
`qDim`; cell ownership → `tileCell`; K/V index → `kvIdx`; online softmax → `onlineSum`/`onlineAcc`;
tile store → `tileIdx`; validate_spans → `overlaps`.
-/
set_option linter.unusedVariables false

namespace Strata.NativeFlashAttn

-- § launch and step contracts

/-- The host's acceptance test. -/
def accepts (nHead nHeadKv headDim idxBlock topK capacity maxContext : Nat) (stream : Bool) : Prop :=
  stream = true ∧ nHead = 24 ∧ nHeadKv = 2 ∧ headDim = 256 ∧ idxBlock = 4 ∧ 256 ≤ topK ∧ 256 ≤ capacity ∧
  1 ≤ maxContext ∧ maxContext ≤ 256

/-- The device's step test. -/
def stepValid (maxContext width nkv pos nbid : Nat) : Prop :=
  1 ≤ width ∧ width ≤ maxContext ∧ nkv = width ∧ pos = width - 1 ∧ nbid = width / 4

/-- The step filled from position `width - 1` is valid whenever the context fits. -/
theorem fill_valid (maxContext pos : Nat) (h : pos + 1 ≤ maxContext) :
    stepValid maxContext (pos + 1) (pos + 1) pos ((pos + 1) / 4) := by
  unfold stepValid; omega

/-- The rejected-step output `0x7fc00000` is a quiet NaN: exponent all ones, top mantissa bit set. -/
def qNaN : Nat := 0x7fc00000

/-- Exponent field 255 and non-zero mantissa: NaN, so a rejected step can never pass as a result. -/
theorem qNaN_is_nan : (qNaN / 2^23) % 256 = 255 ∧ qNaN % 2^23 ≠ 0 ∧ qNaN / 2^31 = 0 := by decide

/-- Under an accepted launch and a valid step every cell read is inside the KV buffer (`width ≤ 256 ≤ capacity`). -/
theorem valid_cells_in_capacity (nh nkv hd ib tk cap mc : Nat) (st : Bool) (w n p b c : Nat)
    (ha : accepts nh nkv hd ib tk cap mc st) (hv : stepValid mc w n p b) (hc : c < w) : c < cap := by
  obtain ⟨-, -, -, -, -, -, h7, -, h9⟩ := ha; obtain ⟨-, h2, -⟩ := hv; omega

-- § heads and scale

/-- Every one of the 24 query heads reads one of the 2 KV heads, 12 heads each. -/
theorem kv_of_head (head : Nat) (h : head < 24) : head / 12 < 2 ∧ head = head / 12 * 12 + head % 12 := by omega

/-- `0.0625 = 1/16` and `16² = 256`: the scale is exactly `1/sqrt(head_dim)`. -/
theorem scale_exact : 16 * 16 = 256 ∧ 625 * 16 = 10000 := by decide

-- § dimension ownership

/-- The pair index a lane owns at `(i0 = 32a, lane % 8 = b, j)`: `i = 32a + 4b + j`, dims `2i`, `2i+1`. -/
def qDim (a b j : Nat) : Nat := 32 * a + 4 * b + j

/-- Every pair index `< 128` is owned by exactly one `(a < 4, b < 8, j < 4)`, so the 256 dims are covered once. -/
theorem qDim_cover (i : Nat) (hi : i < 128) : i / 32 < 4 ∧ (i % 32) / 4 < 8 ∧ i % 4 < 4 ∧ qDim (i / 32) ((i % 32) / 4) (i % 4) = i := by
  simp only [qDim]; omega

/-- No pair index is owned twice. -/
theorem qDim_injective (a1 b1 j1 a2 b2 j2 : Nat) (hb1 : b1 < 8) (hb2 : b2 < 8) (hj1 : j1 < 4) (hj2 : j2 < 4)
    (he : qDim a1 b1 j1 = qDim a2 b2 j2) : a1 = a2 ∧ b1 = b2 ∧ j1 = j2 := by simp only [qDim] at he; omega

/-- The register slot `i0/8 + j = 4a + j` of the 16 `float2` registers. -/
theorem qreg_slot (a j : Nat) (ha : a < 4) (hj : j < 4) : 32 * a / 8 + j < 16 := by omega

-- § cell ownership in a tile

/-- `lane & ~7` for a lane is `lane - lane % 8`, i.e. `(lane / 8) * 8`. -/
theorem lane_and_not7 (lane : Nat) : lane - lane % 8 = lane / 8 * 8 := by omega

/-- The cell a `(warp, lane group, row)` scores in the tile starting at `base`. -/
def tileCell (base warp g row : Nat) : Nat := base + warp * 32 + g * 8 + row

/-- Every cell of a 128-cell tile is scored by exactly one `(warp < 4, lane/8 < 4, row < 8)`. -/
theorem tileCell_cover (base c : Nat) (h1 : base ≤ c) (h2 : c < base + 128) :
    (c - base) / 32 < 4 ∧ ((c - base) % 32) / 8 < 4 ∧ (c - base) % 8 < 8 ∧
    tileCell base ((c - base) / 32) (((c - base) % 32) / 8) ((c - base) % 8) = c := by
  simp only [tileCell]; omega

/-- No cell is scored twice within a tile. -/
theorem tileCell_injective (base w1 g1 r1 w2 g2 r2 : Nat) (hg1 : g1 < 4) (hg2 : g2 < 4) (hr1 : r1 < 8) (hr2 : r2 < 8)
    (he : tileCell base w1 g1 r1 = tileCell base w2 g2 r2) : w1 = w2 ∧ g1 = g2 ∧ r1 = r2 := by
  simp only [tileCell] at he; omega

/-- The padded length 256 is two tiles; every cell `< max_context ≤ 256` falls in one of them. -/
theorem two_tiles (c : Nat) (h : c < 256) : (c < 128 ∧ 0 ≤ c) ∨ (128 ≤ c ∧ c < 128 + 128) := by omega

-- § K/V addressing and masking

/-- The f16 element of cell `cell`, KV head `kv`, dim `d`: `(cell*2 + kv)*256 + d`. -/
def kvIdx (cell kv d : Nat) : Nat := (cell * 2 + kv) * 256 + d

/-- For `cell < capacity`, the read stays inside the `capacity * 1024`-byte (= `capacity * 512` f16) span. -/
theorem kvIdx_in_span (cap cell kv d : Nat) (hc : cell < cap) (hk : kv < 2) (hd : d < 256) :
    kvIdx cell kv d < cap * 512 ∧ cap * 1024 = 2 * (cap * 512) := by
  simp only [kvIdx]; omega

/-- A masked read: zero past `width`, the real element before it. -/
def maskedRead (width cell : Nat) (x : Int) : Int := if cell < width then x else 0

/-- Cells at or past `width` contribute zero to both dot and value sums. -/
theorem masked_zero (width cell : Nat) (x : Int) (h : width ≤ cell) : maskedRead width cell x = 0 := by
  simp [maskedRead]; omega

-- § online softmax

/-- The exponential as a cocycle weight `E a b ≈ e^{a-b}`. -/
structure ExpW where
  E : Int → Int → Nat
  cocycle : ∀ a b c, E a b * E b c = E a c

/-- A finite sum over `i < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Scaling a sum scales every term. -/
theorem sumN_mul (f : Nat → Nat) (w n : Nat) : sumN f n * w = sumN (fun i => f i * w) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, Nat.add_mul, ih]

/-- Sums of pointwise-equal terms are equal. -/
theorem sumN_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- The running sum: `sum ← sum * e^{m_old - m_new} + e^{s - m_new}`; `m n` is the max after `n` scores. -/
def onlineSum (W : ExpW) (s m : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => onlineSum W s m n * W.E (m n) (m (n + 1)) + W.E (s n) (m (n + 1))

/-- After `n` scores the running sum is exactly `Σ_{i<n} e^{s_i - m_n}`, whatever the max sequence. -/
theorem onlineSum_exact (W : ExpW) (s m : Nat → Int) (n : Nat) :
    onlineSum W s m n = sumN (fun i => W.E (s i) (m n)) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [onlineSum, sumN, ih, sumN_mul]
    congr 1; apply sumN_congr; intro i _; exact W.cocycle _ _ _

/-- The running accumulator `vkq ← vkq * e^{m_old - m_new} + e^{s - m_new} v` (fused as `fma(rescale, old, V*w)`). -/
def onlineAcc (W : ExpW) (s m : Nat → Int) (v : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => onlineAcc W s m v n * W.E (m n) (m (n + 1)) + W.E (s n) (m (n + 1)) * v n

/-- After `n` cells the accumulator is exactly `Σ_{i<n} e^{s_i - m_n} v_i`. -/
theorem onlineAcc_exact (W : ExpW) (s m : Nat → Int) (v : Nat → Nat) (n : Nat) :
    onlineAcc W s m v n = sumN (fun i => W.E (s i) (m n) * v i) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [onlineAcc, sumN, ih, sumN_mul]
    congr 1; apply sumN_congr; intro i _
    rw [Nat.mul_assoc, Nat.mul_comm (v i), ← Nat.mul_assoc, W.cocycle]

/-- The cross-warp merge: rescaling warp `w`'s sum by `e^{m_w - M}` gives the sum relative to the global max. -/
theorem warp_merge (W : ExpW) (s : Nat → Nat → Int) (mw : Nat → Int) (n : Nat → Nat) (M : Int) (Wn : Nat) :
    sumN (fun w => sumN (fun i => W.E (s w i) (mw w)) (n w) * W.E (mw w) M) Wn =
    sumN (fun w => sumN (fun i => W.E (s w i) M) (n w)) Wn := by
  apply sumN_congr; intro w _; rw [sumN_mul]; apply sumN_congr; intro i _; exact W.cocycle _ _ _

-- § final reduction

/-- Where warp `warp`, lane group `lane/8`, pair `(i0, lane%8, j)` stores its partial in the 4096-float tile. -/
def tileIdx (warp g b a j : Nat) : Nat := warp * 4 * 256 + g * 256 + 2 * (32 * a + b * 4) + 2 * j

/-- Both halves of the stored pair stay inside the `4*4*256` tile. -/
theorem tileIdx_bounds (warp g b a j : Nat) (hw : warp < 4) (hg : g < 4) (hb : b < 8) (ha : a < 4) (hj : j < 4) :
    tileIdx warp g b a j + 1 < 4 * 4 * 256 := by simp only [tileIdx]; omega

/-- The final pass sums 16 partials (4 warps × 4 lane groups) for each of the 256 output dims. -/
theorem final_partials (w group i0 tid : Nat) (hw : w < 4) (hg : group < 4) (hi : i0 < 256) (ht : tid < 128) (hi0 : i0 % 128 = 0) :
    w * 4 * 256 + group * 256 + i0 + tid < 4 * 4 * 256 + 128 := by omega

-- § spans

/-- The pairwise overlap test of `validate_spans`. -/
def overlaps (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Overlap is symmetric, so testing `j < i` covers every pair. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn ↔ overlaps b bn a an := by
  simp only [overlaps]; omega

/-- Adjacent spans (one ends where the next begins) are accepted as disjoint. -/
theorem adjacent_disjoint (a an : Nat) : ¬ overlaps a an (a + an) 4 := by simp only [overlaps]; omega

end Strata.NativeFlashAttn

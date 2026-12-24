/-!
# MODULE: native_qsa_score_mma
SOURCES: src/kernels/cuda/native_qsa_score.cu
Tensor-tile score kernel for QSA indexer on BI-V100: 32 pooled rows per block,
two warps split K=128 into interleaved halves, partials combined via shared memory,
Relu per head, summed, biased, broadcast to cells.
-/
set_option linter.unusedVariables false

namespace Ref.NativeQsaScore

-- ============ geometry ============

abbrev D       : Nat := 128
abbrev HEADS   : Nat := 4
abbrev R       : Nat := 4
abbrev ROWS    : Nat := 32
abbrev WARPS   : Nat := 2
abbrev STRIDE  : Nat := 36
abbrev COMBINE : Nat := 68

-- ============ launch contract ============

def accepts (idxDim nHead blk topK maxC maxB : Nat) (strm : Bool) : Prop :=
  strm ∧ idxDim = D ∧ nHead = HEADS ∧ blk = R ∧ topK = 2048 ∧ 1 ≤ maxC ∧ maxB = maxC / R + 1

def stepOk (maxC n full pos w : Nat) : Prop :=
  1 ≤ n ∧ n ≤ maxC ∧ pos = n - 1 ∧ full = n / R ∧ w = min n 2051

theorem fill_passes_guard (maxC pos : Nat) (h : pos + 1 ≤ maxC) :
    stepOk maxC (pos + 1) ((pos + 1) / 4) pos (min (pos + 1) (2048 + 4 - 1)) := by
  unfold stepOk R; exact ⟨by omega, h, by omega, rfl, by omega⟩

theorem full_lt_maxBlocks (idxD hd blk topK maxC maxB n full pos w : Nat) (st : Bool)
    (ha : accepts idxD hd blk topK maxC maxB st)
    (hs : stepOk maxC n full pos w) : full < maxB := by
  obtain ⟨_, _, _, _, _, _, hm⟩ := ha
  obtain ⟨_, h2, _, h4, _⟩ := hs
  simp only [R] at *; omega

-- ============ row / column ownership ============

theorem row_owner (maxB row : Nat) (h : row < maxB) :
    row / ROWS < (maxB + ROWS - 1) / ROWS ∧ row = row / ROWS * ROWS + row % ROWS := by
  simp only [ROWS]; omega

theorem a_tiles_cover (ρ : Nat) (h : ρ < ROWS) :
    ρ / 16 < 2 ∧ ρ = ρ / 16 * 16 + ρ % 16 := by
  simp only [ROWS] at h; omega

def kCol (warp lane it : Nat) : Nat := 32 * warp + lane + 64 * it

theorem kCol_cover (c : Nat) (hc : c < D) :
    (c % 64) / 32 < WARPS ∧ c % 32 < 32 ∧ c / 64 < 2 ∧
    kCol ((c % 64) / 32) (c % 32) (c / 64) = c := by
  unfold kCol; simp only [D, WARPS] at *; omega

theorem kCol_injective (w₁ l₁ i₁ w₂ l₂ i₂ : Nat)
    (hw₁ : w₁ < 2) (hw₂ : w₂ < 2) (hl₁ : l₁ < 32) (hl₂ : l₂ < 32)
    (he : kCol w₁ l₁ i₁ = kCol w₂ l₂ i₂) : w₁ = w₂ ∧ l₁ = l₂ ∧ i₁ = i₂ := by
  unfold kCol at he; omega

-- ============ shared-memory tiles ============

theorem tile_in_slice (i lane : Nat) (hi : i < 16) (hl : lane < 32) :
    i * STRIDE + lane < 16 * STRIDE := by
  unfold STRIDE; omega

theorem tiles_disjoint (warp i lane : Nat) (hw : warp < WARPS) (hi : i < 16) (hl : lane < 32) :
    warp * 16 * STRIDE ≤ warp * 16 * STRIDE + i * STRIDE + lane ∧
    warp * 16 * STRIDE + i * STRIDE + lane < (warp + 1) * 16 * STRIDE ∧
    (warp + 1) * 16 * STRIDE ≤ WARPS * 16 * STRIDE := by
  unfold WARPS STRIDE at *
  exact ⟨by omega, by omega, by omega⟩

-- ============ C fragment layout ============

def fragRow (l lane : Nat) : Nat := l / 2 * 8 + lane / 4
def fragCol (l lane : Nat) : Nat := lane % 4 * 2 + l % 2

theorem frag_bijective (l₁ n₁ l₂ n₂ : Nat)
    (hl₁ : l₁ < 4) (hl₂ : l₂ < 4) (hn₁ : n₁ < 32) (hn₂ : n₂ < 32)
    (hr : fragRow l₁ n₁ = fragRow l₂ n₂)
    (hc : fragCol l₁ n₁ = fragCol l₂ n₂) : l₁ = l₂ ∧ n₁ = n₂ := by
  unfold fragRow fragCol at *; omega

theorem frag_bounds (l lane : Nat) (hl : l < 4) (hn : lane < 32) :
    fragRow l lane < 16 ∧ fragCol l lane < 8 := by
  unfold fragRow fragCol; omega

-- ============ combine buffer ============

def combineIdx (h warp ia row : Nat) : Nat := h * COMBINE + warp * ROWS + ia * 16 + row

theorem combine_bounds (h warp ia row : Nat)
    (hh : h < 8) (hw : warp < 2) (hia : ia < 2) (hr : row < 16) :
    combineIdx h warp ia row < 8 * COMBINE ∧ 8 * COMBINE ≤ WARPS * 16 * STRIDE := by
  unfold combineIdx; simp only [COMBINE, ROWS, WARPS, STRIDE]; omega

theorem combine_pairs_warps (h ρ : Nat) (hρ : ρ < 32) :
    combineIdx h 0 (ρ / 16) (ρ % 16) = h * COMBINE + ρ ∧
    combineIdx h 1 (ρ / 16) (ρ % 16) = h * COMBINE + ROWS + ρ := by
  unfold combineIdx; simp only [ROWS, COMBINE]; omega

-- ============ score expression ============

def headSum (h0 h1 h2 h3 : Int) : Int :=
  (max h0 0 + max h1 0) + (max h2 0 + max h3 0)

theorem headSum_nonneg (h0 h1 h2 h3 : Int) : 0 ≤ headSum h0 h1 h2 h3 := by
  unfold headSum; omega

theorem k_split_recombine (p0 p1 : Int) : 0 + p0 + p1 = p0 + p1 := by
  rw [Int.zero_add]

def tailBonus (n full row : Nat) : Bool := (row == full) && (n % R != 0)

theorem tailBonus_full_rows (n full row : Nat) (h : row < full) :
    tailBonus n full row = false := by
  unfold tailBonus; simp; omega

theorem row_cells (n row i : Nat) (hlo : row * R ≤ i)
    (hhi : i < n ∧ i < (row + 1) * R) : i / R = row ∧ i < n := by
  obtain ⟨hin, hiR⟩ := hhi
  simp only [R] at *
  constructor <;> omega

-- ============ spans ============

structure Span where
  p : Nat
  n : Nat

def overlaps (a b : Span) : Prop := b.p < a.p + a.n ∧ a.p < b.p + b.n

theorem overlaps_symm (a b : Span) : overlaps a b ↔ overlaps b a := by
  unfold overlaps; omega

theorem disjoint_of_ordered (a b : Span) (h : a.p + a.n ≤ b.p) : ¬overlaps a b := by
  unfold overlaps; omega

def Span.valid (s : Span) (top : Nat) : Prop :=
  s.p % 4 = 0 ∧ s.p ≠ 0 ∧ s.n ≤ top - s.p

theorem span_end_bounded (s : Span) (top : Nat) (h : s.valid top) (hp : s.p ≤ top) :
    s.p + s.n ≤ top := by
  unfold Span.valid at h; omega

end Ref.NativeQsaScore

/-!
MtpDrafter: 256-byte bump arena, 64-cell attention cap, step-row staging, draft chain.
Sources: src/core/mtp.cpp
-/
namespace MtpDrafter

-- § bump allocator

/-- Round byte count up to 256-byte boundary (the alignment Bump::take uses). -/
def align256 (n : Nat) : Nat := 256 * ((n + 255) / 256)

theorem align256_ge (n : Nat) : n ≤ align256 n := by
  simp only [align256]; omega

theorem align256_mod (n : Nat) : align256 n % 256 = 0 := by
  simp only [align256]; omega

theorem align256_lt (n : Nat) : align256 n < n + 256 := by
  simp only [align256]; omega

/-- Accumulate bump-allocated byte regions, padding each to 256 bytes. -/
def bump : List Nat → Nat → Nat
  | [], acc => acc
  | sz :: rest, acc => bump rest (acc + align256 sz)

theorem bump_aligned : ∀ (parts : List Nat) (s : Nat), s % 256 = 0 → bump parts s % 256 = 0
  | [], s, h => h
  | p :: ps, s, h => by
      simp only [bump]
      apply bump_aligned
      have := align256_mod p
      omega

theorem bump_ge : ∀ (parts : List Nat) (s : Nat), s ≤ bump parts s
  | [], s => le_refl s
  | p :: ps, s => by
      simp only [bump]
      have := bump_ge ps (s + align256 p)
      linarith [align256_ge p]

-- § attention capacity (64-cell rounding)

/-- Round window/max_cells up to nearest multiple of 64 (cap_). -/
def capRound (w : Nat) : Nat := 64 * ((w + 63) / 64)

theorem capRound_ge (w : Nat) : w ≤ capRound w := by
  simp only [capRound]; omega

theorem capRound_mod (w : Nat) : capRound w % 64 = 0 := by
  simp only [capRound]; omega

theorem capRound_lt (w : Nat) : capRound w < w + 64 := by
  simp only [capRound]; omega

-- § step-row layout

/-- Full-layer row: last of 2*maxT rows (2*max_t_-1). -/
def ra (maxT : Nat) : Nat := Nat.pred (2 * maxT)

/-- Chain-step row for draft j (max_t_+j-1). -/
def chainRow (maxT j : Nat) : Nat := j + maxT - 1

theorem ra_lt (maxT : Nat) (h : 1 ≤ maxT) : ra maxT < 2 * maxT := by
  simp only [ra]; omega

theorem chainRow_between (maxT j : Nat) (h1 : 1 ≤ j) (h2 : j + 2 ≤ maxT) :
    maxT ≤ chainRow maxT j ∧ chainRow maxT j < ra maxT := by
  simp only [chainRow, ra]; omega

theorem catchup_disjoint (maxT T j : Nat) (hT : T ≤ maxT) (h1 : 1 ≤ j) :
    ∀ t, t < T → t ≠ chainRow maxT j := by
  intro t ht; simp only [chainRow]; omega

/-- Four int32 fields per step row fit in R2*4*4 bytes. -/
theorem step_row_bytes (row R2 : Nat) (h : row < R2) : (row * 4 + 3) * 4 + 4 ≤ R2 * 4 * 4 := by
  linarith [Nat.mul_le_mul_right 16 h]

/-- K/V-only: negative step_row0 gives non-negative first row. -/
theorem kv_only_row0 (s : Int) (h : s < 0) : 0 ≤ -1 - s := by linarith

/-- step_row0 = -1 maps to row 0. -/
theorem kv_only_row0_prefill : (-1 : Int) - (-1) = 0 := by norm_num

-- § draft chain length

/-- Draft count after steps accepted chain steps (1 + steps). -/
def draftCount (steps : Nat) : Nat := steps + 1

theorem draftCount_le (maxT steps : Nat) (h : steps + 2 ≤ maxT) : draftCount steps ≤ maxT - 1 := by
  simp only [draftCount]; omega

/-- Zero-fill range [n, maxT-1) is disjoint from drafts [0,n) and within bounds. -/
theorem fill_range (n maxT j : Nat) (h : n ≤ j) (hj : j < maxT - 1) : n ≤ j ∧ j < maxT :=
  ⟨h, by omega⟩

-- § prefill chunk skipping

theorem skipped_chunk_cells (cell0 c T firstNeeded : Int) (h : cell0 + c + T ≤ firstNeeded) :
    ∀ t : Int, 0 ≤ t → t < T → cell0 + c + t < firstNeeded := by
  intro t _ ht; linarith

theorem skipped_cell_outside_window (cell promptLen window firstNeeded : Int)
    (hf : firstNeeded = promptLen - window - 64) (h : cell < firstNeeded) :
    cell + window + 64 < promptLen := by linarith

/-- KV-block count field never exceeds step index. -/
theorem step_pool_field (cell : Nat) : (cell + 1) / 4 ≤ cell + 1 := Nat.div_le_self (cell + 1) 4

end MtpDrafter

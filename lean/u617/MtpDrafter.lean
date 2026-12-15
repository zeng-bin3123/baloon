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
  | [], s => Nat.le_refl s
  | p :: ps, s => by
      simp only [bump]
      have := bump_ge ps (s + align256 p)
      have := align256_ge p
      omega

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

/-- `MtpDrafter::step_rows`: the staging vector `staged_` holds `2 * max_t` rows. -/
def stepRows (maxT : Nat) : Nat := maxT + maxT

/-- `mtp_draft_layer::staged_row`: the full-layer row is the last staged row. -/
def stagedRow (maxT : Nat) : Nat := stepRows maxT - 1

/-- Chain-step row for draft j (max_t_+j-1). -/
def chainRow (maxT j : Nat) : Nat := j + maxT - 1

theorem stagedRow_lt (maxT : Nat) (h : 1 ≤ maxT) : stagedRow maxT < stepRows maxT := by
  simp only [stagedRow, stepRows]; omega

theorem chainRow_between (maxT j : Nat) (h1 : 1 ≤ j) (h2 : j + 2 ≤ maxT) :
    maxT ≤ chainRow maxT j ∧ chainRow maxT j < stagedRow maxT := by
  simp only [chainRow, stagedRow, stepRows]; omega

/-- `mtp_draft_layer::rows_disjoint` holds for every chain step `capture_round` stages (`j + 2 ≤ max_t`). -/
theorem rows_disjoint_holds (maxT j : Nat) (h1 : 1 ≤ j) (h2 : j + 2 ≤ maxT) :
    maxT - 1 < chainRow maxT j ∧ chainRow maxT j < stagedRow maxT ∧ stagedRow maxT < 2 * maxT := by
  simp only [chainRow, stagedRow, stepRows]; omega

theorem catchup_disjoint (maxT T j : Nat) (hT : T ≤ maxT) (h1 : 1 ≤ j) :
    ∀ t, t < T → t ≠ chainRow maxT j := by
  intro t ht; simp only [chainRow]; omega

/-- `record_forward` rejects `row >= 2 * max_t`; every row the drafter itself records passes:
catch-up rows `r < T ≤ max_t`, chain rows of `capture_step`, and the full-layer row. -/
theorem recorded_rows_accepted (maxT T r j : Nat) (hT : T ≤ maxT) (hr : r < T)
    (h1 : 1 ≤ j) (h2 : j + 2 ≤ maxT) :
    r < stepRows maxT ∧ chainRow maxT j < stepRows maxT ∧ stagedRow maxT < stepRows maxT := by
  simp only [stepRows, chainRow, stagedRow]; omega

/-- `prefill` chunk length `T = min(max_t, n - c)`. -/
def chunkLen (maxT n c : Nat) : Nat := min maxT (n - c)

/-- While `c < n`, the chunk length is one of the `max_t` K/V-only graphs `capture_prefill` captured
(lengths `1..max_t`), and the chunk stays inside the prompt. -/
theorem chunkLen_captured (maxT n c : Nat) (hm : 1 ≤ maxT) (hc : c < n) :
    1 ≤ chunkLen maxT n c ∧ chunkLen maxT n c ≤ maxT ∧ c + chunkLen maxT n c ≤ n := by
  simp only [chunkLen]; omega

/-- step_row0 = -1 maps to row 0. -/
theorem kv_only_row0_prefill : (-1 : Int) - (-1) = 0 := by omega

-- § draft chain length

/-- Draft count after steps accepted chain steps (1 + steps). -/
def draftCount (steps : Nat) : Nat := steps + 1

theorem draftCount_le (maxT steps : Nat) (h : steps + 2 ≤ maxT) : draftCount steps ≤ maxT - 1 := by
  simp only [draftCount]; omega

/-- Zero-fill range [n, maxT-1) is disjoint from drafts [0,n) and within bounds. -/
theorem fill_range (n maxT j : Nat) (h : n ≤ j) (hj : j < maxT - 1) : n ≤ j ∧ j < maxT :=
  ⟨h, by omega⟩

-- § prefill chunk skipping

/-- `prefill`'s skip test: `below = cell0 + c + T <= first_needed`. -/
def below (cell0 : Int) (c T : Nat) (firstNeeded : Int) : Bool := decide (cell0 + c + T ≤ firstNeeded)

/-- A skipped chunk holds no cell at or past `first_needed` (the k49 invariant on skipped batches). -/
theorem below_cells_unneeded (cell0 firstNeeded : Int) (c T : Nat)
    (h : below cell0 c T firstNeeded = true) : ∀ t : Nat, t < T → cell0 + c + t < firstNeeded := by
  simp only [below, decide_eq_true_eq] at h
  intro t ht; omega

/-- The `prefill` loop: `chunks_run_` as the start cells of the chunks it does not skip. -/
def prefillRun (maxT : Nat) (cell0 firstNeeded : Int) (n : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | f + 1, c =>
    if c < n then
      let T := chunkLen maxT n c
      (if below cell0 c T firstNeeded then [] else [c]) ++ prefillRun maxT cell0 firstNeeded n f (c + T)
    else []

/-- Every chunk `prefill` runs starts inside the prompt and is not wholly below `first_needed`. -/
theorem prefillRun_sound (maxT n : Nat) (cell0 firstNeeded : Int) (hm : 1 ≤ maxT) :
    ∀ f c x, x ∈ prefillRun maxT cell0 firstNeeded n f c →
      c ≤ x ∧ x < n ∧ below cell0 x (chunkLen maxT n x) firstNeeded = false := by
  intro f
  induction f with
  | zero => intro c x hx; simp [prefillRun] at hx
  | succ f ih =>
    intro c x hx
    simp only [prefillRun] at hx
    split at hx
    · rename_i hc
      rcases List.mem_append.mp hx with h | h
      · split at h
        · simp at h
        · rename_i hb
          simp only [List.mem_singleton] at h; subst h
          exact ⟨Nat.le_refl _, hc, by simpa using hb⟩
      · have hx' := ih _ x h
        exact ⟨by omega, hx'.2.1, hx'.2.2⟩
    · simp at hx

/-- KV-block count field never exceeds step index. -/
theorem step_pool_field (cell : Nat) : (cell + 1) / 4 ≤ cell + 1 := Nat.div_le_self (cell + 1) 4

end MtpDrafter

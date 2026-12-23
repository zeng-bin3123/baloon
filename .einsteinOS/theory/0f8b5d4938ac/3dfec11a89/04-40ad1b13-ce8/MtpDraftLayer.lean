/-!
# MODULE: mtp_draft_layer
SOURCES: include/strata/core/mtp.hpp
The multi-token-prediction draft layer on the G&PU: how its cells pair residuals with tokens, the draft chain's
cells and length, its dense windowed attention, its all-resident experts, and the fact that drafts affect only
how many tokens a round emits, never which tokens.

## Source semantics
* Cell `i` pairs the main model's final residual at position `i` with the token at `i+1`, at rope position `i`;
  its output predicts the token at `i+2`, and its own residual feeds the next draft step.
* `draft(T, …)`: catch-up over T cells from `p` (row `t` pairs `R_{p+t}` with the token at `p+t+1`), then a chain
  of `T-1` drafts at cells `p+a+1, …` where `a` is the last accepted row; `drafts` receives `T-1` tokens.
* Graph slots are indexed by `T` in arrays of 9, so `1 ≤ T ≤ 8`.
* Measured greedy acceptance is 0.89 / 0.86 / 0.85 at steps 1–3.
* Attention is dense over the cells seen, identical to the model's sparse selection below 2,051 cells, and limited
  to the last `window` cells (0 = all); prefill skips cells the window can never reach again.
* All 512 routed experts live in VRAM: 512 × 1,382,400 B ≈ 708 MB.
* Every emitted token is decided by the verify window, so draft quality changes only the count.

## Form template identifiers
MtpDrafter → drafter, prefill → prefillStart, draft / draft_first → chainCells / draftCount,
cell pairing → cellInput / cellPredicts, window_ → windowCells, accepted drafts → acceptLoop,
greedy decode → greedyGen, exec arrays [9] → validT
-/

namespace Strata.MtpDraftLayer

-- § cells

/-- Cell `i`'s input: residual at position `i`, token at `i+1`, rope position `i`. -/
def cellInput (i : Nat) : Nat × Nat × Nat := (i, i + 1, i)

/-- Cell `i` predicts the token at position `i+2`. -/
def cellPredicts (i : Nat) : Nat := i + 2

/-- The token a cell reads is the one right after its residual's position. -/
theorem cell_token_next (i : Nat) : (cellInput i).2.1 = (cellInput i).1 + 1 := rfl

/-- The rope position is the residual's position (vLLM's convention). -/
theorem cell_rope (i : Nat) : (cellInput i).2.2 = i := rfl

/-- The prediction is one past the token the cell reads. -/
theorem cell_predicts_next (i : Nat) : cellPredicts i = (cellInput i).2.1 + 1 := rfl

/-- Catch-up row `t` from `p` pairs `R_{p+t}` with the token at `p+t+1`. -/
theorem catchup_row (p t : Nat) : cellInput (p + t) = (p + t, p + t + 1, p + t) := rfl

-- § the draft chain

/-- The cells of the chain after accepted row `a`: `p+a+1, …`, `T-1` of them. -/
def chainCells (T p a : Nat) : List Nat := (List.range (T - 1)).map (fun j => p + a + 1 + j)

/-- `drafts` receives `T-1` tokens. -/
theorem draft_count (T p a : Nat) : (chainCells T p a).length = T - 1 := by simp [chainCells]

/-- The chain starts right after the last accepted row. -/
theorem chain_starts (T p a : Nat) (hT : 2 ≤ T) : (chainCells T p a).head? = some (p + a + 1) := by
  unfold chainCells
  obtain ⟨n, hn⟩ : ∃ n, T - 1 = n + 1 := ⟨T - 2, by omega⟩
  rw [hn, List.range_succ_eq_map]
  simp

/-- The chain's cells are consecutive positions. -/
theorem chain_consecutive (T p a j : Nat) (hj : j < T - 1) :
    (chainCells T p a)[j]? = some (p + a + 1 + j) := by
  simp [chainCells, hj]

/-- `T` indexes arrays of 9 graph slots and `last_tokens_[8]`: valid `T` is 1..8. -/
def validT (T : Nat) : Prop := 1 ≤ T ∧ T ≤ 8

/-- Every valid `T` indexes a graph slot. -/
theorem validT_slot (T : Nat) (h : validT T) : T < 9 := by unfold validT at h; omega

/-- At most 7 drafts per round. -/
theorem max_drafts (T : Nat) (h : validT T) : T - 1 ≤ 7 := by unfold validT at h; omega

-- § measured acceptance

/-- Acceptance falls with depth: 0.89 > 0.86 > 0.85. -/
theorem acceptance_decreasing : 85 < 86 ∧ 86 < 89 := by decide

/-- Chained acceptance of three drafts is about 0.65 (0.89·0.86·0.85 = 0.650…). -/
theorem chained_acceptance : 650 * 1000000 ≤ 89 * 86 * 85 * 1000 ∧ 89 * 86 * 85 * 1000 < 651 * 1000000 := by decide

-- § attention

/-- The cells attended at a step: the last `window` of the `n` seen (all of them when `window = 0`). -/
def windowCells (n window : Nat) : List Nat :=
  if window = 0 then List.range n else (List.range n).drop (n - window)

/-- With no window every cell is attended. -/
theorem window_zero_all (n : Nat) : windowCells n 0 = List.range n := rfl

/-- A window never attends more than `window` cells. -/
theorem window_bounded (n window : Nat) (h : window ≠ 0) : (windowCells n window).length ≤ window := by
  simp [windowCells, h]; omega

/-- Below the selection capacity the model's sparse selection is every cell (dense). -/
def sparseSelect (n : Nat) : List Nat := if n < 2051 then List.range n else []

/-- So the dense attention is identical to the sparse selection below 2,051 cells. -/
theorem dense_equals_sparse (n : Nat) (h : n < 2051) : sparseSelect n = windowCells n 0 := by
  simp [sparseSelect, windowCells, h]

/-- Prefill starts at the first cell the window can still reach. -/
def prefillStart (promptLen window : Nat) : Nat := if window = 0 then 0 else promptLen - window

/-- Cells before the prefill start are never attended again by a later step. -/
theorem skipped_unreachable (promptLen window n c : Nat) (hw : window ≠ 0) (hn : promptLen ≤ n)
    (hc : c < prefillStart promptLen window) : c < n - window := by
  simp [prefillStart, hw] at hc; omega

-- § the experts

/-- All 512 routed experts in VRAM: 707,788,800 B ≈ 708 MB. -/
theorem experts_vram : 512 * 1382400 = 707788800 := by decide

/-- That is under the ~0.9 GB the drafter takes. -/
theorem experts_within_load : 707788800 < 900000000 := by decide

-- § drafts decide the count, never the tokens

/-- How many drafts the verify window accepts: each must equal the greedy next token. -/
def acceptLoop (g : List Nat → Nat) : List Nat → List Nat → Nat
  | _, [] => 0
  | pre, d :: ds => if d = g pre then 1 + acceptLoop g (pre ++ [d]) ds else 0

/-- Plain greedy decode of `n` tokens. -/
def greedyGen (g : List Nat → Nat) : List Nat → Nat → List Nat
  | _, 0 => []
  | pre, n + 1 => g pre :: greedyGen g (pre ++ [g pre]) n

/-- The accepted drafts are exactly the greedy tokens: whatever the draft layer proposes. -/
theorem accepted_are_greedy (g : List Nat → Nat) (ds pre : List Nat) :
    ds.take (acceptLoop g pre ds) = greedyGen g pre (acceptLoop g pre ds) := by
  induction ds generalizing pre with
  | nil => rfl
  | cons d ds ih =>
    simp only [acceptLoop]
    split
    · rename_i h
      rw [Nat.add_comm 1]
      simp only [List.take_succ_cons, greedyGen, ← h]
      rw [ih]
    · rfl

/-- At most all the drafts are accepted. -/
theorem accepted_le (g : List Nat → Nat) (ds pre : List Nat) : acceptLoop g pre ds ≤ ds.length := by
  induction ds generalizing pre with
  | nil => exact Nat.le_refl 0
  | cons d ds ih =>
    simp only [acceptLoop, List.length_cons]
    split
    · have := ih (pre ++ [d]); omega
    · omega

/-- A perfect draft chain is accepted in full. -/
theorem perfect_drafts_accepted (g : List Nat → Nat) (pre : List Nat) (n : Nat) :
    acceptLoop g pre (greedyGen g pre n) = n := by
  induction n generalizing pre with
  | zero => rfl
  | succ n ih => simp [greedyGen, acceptLoop, ih]; omega

end Strata.MtpDraftLayer

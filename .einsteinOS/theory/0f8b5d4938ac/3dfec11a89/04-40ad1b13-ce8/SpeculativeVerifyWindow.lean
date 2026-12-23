/-!
# MODULE: speculative_verify_window
SOURCES: include/strata/core/verify.hpp
The speculative verify window: T tokens (the last accepted one and T−1 drafts) at consecutive positions go
through all 48 layers in one graph, every row's argmax is what greedy decode would produce after that row, and
`commit(n_keep)` makes the accepted prefix permanent — so a draft is accepted exactly when greedy decode would
have produced it.

## Source semantics
* Window positions are `p0 … p0+T−1`; `out[t]` is the greedy argmax after token `t`.
* A draft is accepted iff it equals the previous row's argmax; the kept prefix (plus the bonus argmax) is
  exactly the greedy continuation, so speculation never changes the output.
* `commit(n_keep)` takes `1 ≤ n_keep ≤ T` and advances the PLE predecessors by the kept tokens; K/V cells past
  the accepted prefix are rewritten when the next window starts at `p0 + n_keep`, before any query reads them.
* `max_t ≤ kVerifyMaxT`; graph slots are arrays of 9 and `last_tokens_[8]`, so `T ≤ 8`.
* The CPU's cost is the union of the T tokens' misses: measured 1.75×, 2.4×, 3.05× one token's for T = 2, 3, 4,
  i.e. less than T×.
* The PCIe share uses 16 staging blobs; the per-(layer, group) flag table has `2 * 64 * 2` entries; the PCIe
  mode is 0 (DMA), 1 (mapped read) or 2 (copy kernel).

## Form template identifiers
Verifier::run → windowPositions / argmaxRow, acceptance → acceptLoop, greedy decode → greedyGen,
Verifier::commit → commitOk / nextWindowStart / advancePrev, kVerifyMaxT → maxT, union misses → unionRatio,
kStagingBlobs → stagingBlobs, flag_sets_ → flagSets, set_pcie_mode → pcieModeOk, PoolMultiFn → poolRows
-/

namespace Strata.SpeculativeVerifyWindow

-- § the window

/-- The window's positions: `p0, …, p0+T−1`. -/
def windowPositions (p0 T : Nat) : List Nat := (List.range T).map (p0 + ·)

/-- A window holds T positions. -/
theorem window_length (p0 T : Nat) : (windowPositions p0 T).length = T := by simp [windowPositions]

/-- Positions are consecutive. -/
theorem window_consecutive (p0 T t : Nat) (ht : t < T) : (windowPositions p0 T)[t]? = some (p0 + t) := by
  simp [windowPositions, ht]

/-- `out[t]`: greedy's next token after the context and the window's first `t+1` tokens. -/
def argmaxRow (g : List Nat → Nat) (ctx window : List Nat) (t : Nat) : Nat := g (ctx ++ window.take (t + 1))

/-- Row 0 is plain greedy decode after the last accepted token. -/
theorem row0_is_decode (g : List Nat → Nat) (ctx : List Nat) (t0 : Nat) (ds : List Nat) :
    argmaxRow g ctx (t0 :: ds) 0 = g (ctx ++ [t0]) := rfl

-- § acceptance equals greedy

/-- Drafts accepted from context `pre`: each must equal greedy's next token. -/
def acceptLoop (g : List Nat → Nat) : List Nat → List Nat → Nat
  | _, [] => 0
  | pre, d :: ds => if d = g pre then 1 + acceptLoop g (pre ++ [d]) ds else 0

/-- Greedy decode of `n` tokens from `pre`. -/
def greedyGen (g : List Nat → Nat) : List Nat → Nat → List Nat
  | _, 0 => []
  | pre, n + 1 => g pre :: greedyGen g (pre ++ [g pre]) n

/-- The accepted drafts are exactly what greedy decode would have produced. -/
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

/-- A rejected first draft keeps only the bonus token, which is plain greedy decode. -/
theorem reject_first (g : List Nat → Nat) (pre : List Nat) (d : Nat) (ds : List Nat) (h : d ≠ g pre) :
    acceptLoop g pre (d :: ds) = 0 := by
  simp [acceptLoop, h]

/-- Greedy decode is consistent with itself: `n + 1` tokens are the first `n` plus one more. -/
theorem greedy_extend (g : List Nat → Nat) (pre : List Nat) (n : Nat) :
    greedyGen g pre (n + 1) = g pre :: greedyGen g (pre ++ [g pre]) n := rfl

/-- At most every draft is accepted, so `n_keep = 1 + accepted ≤ T`. -/
theorem accepted_le (g : List Nat → Nat) (ds pre : List Nat) : acceptLoop g pre ds ≤ ds.length := by
  induction ds generalizing pre with
  | nil => exact Nat.le_refl 0
  | cons d ds ih =>
    simp only [acceptLoop, List.length_cons]
    split
    · have := ih (pre ++ [d]); omega
    · omega

/-- `n_keep` for a window of the accepted token and `ds`: the token plus the accepted drafts. -/
def nKeep (g : List Nat → Nat) (pre : List Nat) (ds : List Nat) : Nat := 1 + acceptLoop g pre ds

/-- `commit`'s range: `1 ≤ n_keep ≤ T` where `T = 1 + |ds|`. -/
theorem nKeep_range (g : List Nat → Nat) (pre ds : List Nat) :
    1 ≤ nKeep g pre ds ∧ nKeep g pre ds ≤ 1 + ds.length := by
  have := accepted_le g ds pre
  unfold nKeep; omega

-- § commit

/-- `commit`'s precondition. -/
def commitOk (nKeep T : Nat) : Bool := decide (1 ≤ nKeep ∧ nKeep ≤ T)

/-- Keeping zero tokens is refused. -/
theorem commit_refuses_zero (T : Nat) : commitOk 0 T = false := by simp [commitOk]

/-- Keeping more tokens than the window had is refused. -/
theorem commit_refuses_over (n T : Nat) (h : T < n) : commitOk n T = false := by
  simp [commitOk]; omega

/-- The next window starts right after the kept prefix. -/
def nextWindowStart (p0 nKeep : Nat) : Nat := p0 + nKeep

/-- Every rejected cell is at or after the next window's start, so it is rewritten before any query reads it. -/
theorem rejected_cells_rewritten (p0 nKeep T t : Nat) (hk : nKeep ≤ t) (ht : t < T) :
    nextWindowStart p0 nKeep ≤ p0 + t ∧ p0 + t < nextWindowStart p0 nKeep + T := by
  unfold nextWindowStart; omega

/-- The PLE predecessors advance by each kept token, oldest first. -/
def advancePrev (prev : Int × Int) : List Int → Int × Int
  | [] => prev
  | t :: ts => advancePrev (prev.2, t) ts

/-- Keeping two tokens leaves them as the predecessors. -/
theorem advance_two (prev : Int × Int) (a b : Int) : advancePrev prev [a, b] = (a, b) := rfl

/-- Keeping one token shifts the window by one. -/
theorem advance_one (prev : Int × Int) (a : Int) : advancePrev prev [a] = (prev.2, a) := rfl

-- § limits

/-- The largest window. -/
def maxT : Nat := 8

/-- `last_tokens_[8]` holds every window, and `exec_[9]` has a slot for every `T ≤ 8`. -/
theorem slots_cover (T : Nat) (h : T ≤ maxT) : T < 9 := by unfold maxT at h; omega

/-- The union of missed experts grows sublinearly: 1.75 < 2, 2.4 < 3, 3.05 < 4. -/
theorem union_sublinear : 175 < 200 ∧ 240 < 300 ∧ 305 < 400 := by decide

/-- …and still grows with T. -/
theorem union_increasing : 100 < 175 ∧ 175 < 240 ∧ 240 < 305 := by decide

/-- The CPU expert cost per token falls with T: 1.75/2 = 0.875, 2.4/3 = 0.8, 3.05/4 = 0.7625. -/
theorem per_token_cost_falls : 305 * 3 < 240 * 4 ∧ 240 * 2 < 175 * 3 := by decide

/-- 16 staging blobs: 22,118,400 B of VRAM for the PCIe share. -/
theorem staging_bytes : 16 * 1382400 = 22118400 := by decide

/-- One flag entry per (two phases, up to 64 layers, two groups): 256. -/
theorem flag_sets : 2 * 64 * 2 = 256 := by decide

/-- 48 layers with two groups each use 96 entries per phase, within the table. -/
theorem flags_fit : 48 * 2 ≤ 64 * 2 := by decide

/-- The PCIe modes accepted by `set_pcie_mode`. -/
def pcieModeOk (m : Nat) : Bool := m ≤ 2

/-- Modes 0, 1, 2 are the three documented ones; 3 is not. -/
theorem pcie_modes : pcieModeOk 0 ∧ pcieModeOk 1 ∧ pcieModeOk 2 ∧ pcieModeOk 3 = false := by decide

/-- The pool's output for a window: `n_tok * k` rows of `n_embd`. -/
def poolRows (nTok k : Nat) : Nat := nTok * k

/-- A full window with ten experts per token fills 80 rows of `parts`. -/
theorem window_rows : poolRows 8 10 = 80 := rfl

/-- The doorbell payload is `T * n_embd` floats; at T = 8 that is 20,480. -/
theorem payload_floats : 8 * 2560 = 20480 := by decide

end Strata.SpeculativeVerifyWindow

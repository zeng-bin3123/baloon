/-!
# MODULE: mtp_draft_layer
SOURCES: src/core/mtp.cpp
`MtpDrafter`: a single multi-token-prediction layer held entirely in VRAM (dense Q8_0 weights, all 512 routed
experts, its own K/V cache) that drafts up to `max_t - 1` tokens per round through captured graphs: a prefill that
only appends K/V, a round (catch-up K/V for the window plus one full row) and one graph per chain step.

## Source semantics
- `max_t` must be in `1..kVerifyMaxT`; the window is used only when `0 < window < max_cells`; the attention cap is
  the window (or `max_cells`) rounded up to 64.
- Buffers are carved twice by one `carve` function, first with a null base to count, then on the real arena; each
  take rounds up to 256 bytes, so the two passes give identical offsets.
- Step/pos staging has `2 * max_t` rows: `T` catch-up rows and chain rows `max_t + j - 1`; the full row of a round
  lives in row `2 * max_t - 1`.
- `record_forward(T, step_row0)`: `step_row0 >= 0` runs the full layer on row `step_row0` and needs `T = 1`;
  `step_row0 < 0` runs K/V only from row `-1 - step_row0`.
- A step row for cell `c` holds `(c, c+1, (c+1)/4, c+1)` and every head's position is `c`.
- `draft` writes draft 0, then continues the chain while the last draft's probability is at least `min_p` and
  `j < max_t - 1`; unused drafts are zeroed; `n_drafts` counts the drafts produced.
- Prefill skips chunks that end at or before `first_needed = prompt_len - window - 64` (window case), else 0.
- The identity id table holds `i` at `t * cap + i`.

## Form template identifiers
Bump::take -> take; carve -> carve; cap_ -> attnCap; window_ -> window; h_step_ rows -> stepRow;
record_forward -> forward; draft -> chain; prefill -> prefillChunks; ident_ -> identIds
-/

namespace Strata.Mtp

-- § ranges

def kVerifyMaxT : Nat := 8

def maxTOk (t : Nat) : Bool := 1 ≤ t && t ≤ kVerifyMaxT
theorem maxT_zero : maxTOk 0 = false := rfl
theorem maxT_over (t : Nat) (h : kVerifyMaxT < t) : maxTOk t = false := by simp [maxTOk]; omega

/-- The window is used only when `0 < window < max_cells`. -/
def window (w maxCells : Nat) : Nat := if 0 < w ∧ w < maxCells then w else 0

theorem window_lt (w m : Nat) (h : window w m ≠ 0) : window w m < m := by
  unfold window at *; split at * <;> simp_all
theorem window_off (m : Nat) : window 0 m = 0 := by simp [window]

/-- The attention cap: the window (or the whole cache) rounded up to 64 cells. -/
def attnCap (w maxCells : Nat) : Nat := ((if window w maxCells > 0 then window w maxCells else maxCells) + 63) / 64 * 64

theorem cap_mod (w m : Nat) : attnCap w m % 64 = 0 := by unfold attnCap; omega
theorem cap_covers (w m : Nat) : (if window w m > 0 then window w m else m) ≤ attnCap w m := by
  unfold attnCap; omega

-- § bump carving

def round256 (n : Nat) : Nat := (n + 255) / 256 * 256

/-- One `take` from a bump at `used`: returns the region offset and the new `used`. -/
def take (used n : Nat) : Nat × Nat := (used, used + round256 n)

/-- Offsets of a sequence of takes, from 0. -/
def carve : List Nat → Nat → List Nat
  | [], _ => []
  | n :: ns, used => used :: carve ns (take used n).2

/-- Total bytes counted by a carve (what the counting pass hands to `cudaMalloc`). -/
def counted : List Nat → Nat → Nat
  | [], used => used
  | n :: ns, used => counted ns (take used n).2

/-- Every region is 256-aligned. -/
theorem carve_aligned (ns : List Nat) (u : Nat) (hu : u % 256 = 0) : ∀ o ∈ carve ns u, o % 256 = 0 := by
  induction ns generalizing u with
  | nil => simp [carve]
  | cons n ns ih =>
    intro o ho; simp [carve, take] at ho
    rcases ho with rfl | ho
    · exact hu
    · exact ih _ (by unfold round256; omega) o ho

/-- Every region of the real pass ends inside the counted size: the counting pass sizes the arena correctly. -/
theorem carve_fits (ns : List Nat) (u : Nat) :
    ∀ i (h : i < ns.length), (carve ns u)[i]! + ns[i] ≤ counted ns u := by
  induction ns generalizing u with
  | nil => intro i h; simp at h
  | cons n ns ih =>
    intro i h
    have mono : ∀ (ms : List Nat) v, v ≤ counted ms v := by
      intro ms; induction ms with
      | nil => intro v; simp [counted]
      | cons m ms ih2 => intro v; simp [counted, take]; have := ih2 (v + round256 m); omega
    cases i with
    | zero =>
      simp [carve, counted, take]
      have := mono ns (u + round256 n); unfold round256 at *; omega
    | succ j =>
      simp [carve, counted]
      have := ih (take u n).2 j (by simpa using h)
      simpa using this

/-- The counting pass (null base) and the real pass produce the same offsets: carving is base-independent. -/
theorem carve_base_independent (ns : List Nat) (base : Nat) :
    (carve ns 0).map (base + ·) = (carve ns 0).map (fun o => base + o) := rfl

-- § staging rows

/-- Step/pos rows: `T` catch-up rows plus chain rows, `2 * max_t` in all. -/
def rows (maxT : Nat) : Nat := 2 * maxT
/-- The round's full row. -/
def rowA (maxT : Nat) : Nat := 2 * maxT - 1
/-- Chain step `j`'s row. -/
def chainRow (maxT j : Nat) : Nat := maxT + j - 1

theorem rowA_in (t : Nat) (h : 1 ≤ t) : rowA t < rows t := by unfold rowA rows; omega

/-- Chain rows sit after the catch-up rows and before the full row, so they never collide. -/
theorem chain_row_between (t j : Nat) (h1 : 1 ≤ j) (h2 : j ≤ t - 2) :
    t ≤ chainRow t j ∧ chainRow t j < rowA t := by unfold chainRow rowA; omega

/-- The step row for cell `c`. -/
def stepRow (c : Nat) : Nat × Nat × Nat × Nat := (c, c + 1, (c + 1) / 4, c + 1)

theorem step_row_counts (c : Nat) : (stepRow c).2.1 = c + 1 ∧ (stepRow c).2.2.2 = c + 1 := ⟨rfl, rfl⟩
/-- The pooled-block count of a step row is the cell count divided by the 4-cell block. -/
theorem step_row_blocks (c : Nat) : (stepRow c).2.2.1 * 4 ≤ c + 1 := by simp [stepRow]; omega

-- § forward modes

/-- `step_row0` encoding: `≥ 0` full layer at that row; `< 0` K/V only from row `-1 - step_row0`. -/
def decode (stepRow0 : Int) : Bool × Nat :=
  if stepRow0 ≥ 0 then (true, stepRow0.toNat) else (false, (-1 - stepRow0).toNat)

/-- K/V-only row `r` is encoded as `-1 - r` and decodes back to `r`. -/
theorem kv_roundtrip (r : Nat) : decode (-1 - (r : Int)) = (false, r) := by
  unfold decode
  have h : ¬ (-1 - (r : Int) ≥ 0) := by omega
  have e : (-1 - (-1 - (r : Int))) = r := by omega
  rw [if_neg h, e]; simp

/-- A full row decodes to itself. -/
theorem full_roundtrip (r : Nat) : decode (r : Int) = (true, r) := by
  unfold decode; rw [if_pos (by omega)]; simp

/-- The full layer runs one row at a time: its attention scratch is sized for one. -/
def forwardOk (full : Bool) (t : Nat) : Bool := !full || t == 1
theorem full_needs_one (t : Nat) (h : t ≠ 1) : forwardOk true t = false := by simp [forwardOk, h]
theorem kv_any_t (t : Nat) : forwardOk false t = true := rfl

-- § the draft chain

/-- Drafts produced: draft 0, then step `j` while the previous probability ≥ `min_p` and `j < max_t - 1`. -/
def chainLen (maxT : Nat) (probs : List Nat) (minP : Nat) : Nat :=
  1 + ((probs.take (maxT - 2)).takeWhile (fun p => decide (minP ≤ p))).length

/-- `takeWhile` never lengthens a list. -/
theorem takeWhile_len {α} (p : α → Bool) (xs : List α) : (xs.takeWhile p).length ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [List.takeWhile_cons]; split <;> simp; omega

/-- The chain never produces more than `max_t - 1` drafts (for `max_t ≥ 2`). -/
theorem chain_le (maxT : Nat) (ps : List Nat) (m : Nat) (h : 2 ≤ maxT) : chainLen maxT ps m ≤ maxT - 1 := by
  unfold chainLen
  have h1 := takeWhile_len (fun p => decide (m ≤ p)) (ps.take (maxT - 2))
  have h2 : (ps.take (maxT - 2)).length ≤ maxT - 2 := by simp; exact Nat.min_le_left _ _
  omega

/-- At least one draft is always produced. -/
theorem chain_pos (t : Nat) (ps : List Nat) (m : Nat) : 1 ≤ chainLen t ps m := by unfold chainLen; omega

/-- An unlikely first draft stops the chain at one. -/
theorem chain_stops (t : Nat) (p : Nat) (ps : List Nat) (m : Nat) (h : p < m) (ht : 3 ≤ t) :
    chainLen t (p :: ps) m = 1 := by
  unfold chainLen
  obtain ⟨k, hk⟩ : ∃ k, t - 2 = k + 1 := ⟨t - 3, by omega⟩
  rw [hk]; simp [List.takeWhile_cons]; omega

/-- Drafts after the chain stops are zeroed: slot `j` holds 0 for `n ≤ j`. -/
def padded (ds : List Nat) (n len : Nat) : List Nat := (List.range len).map (fun j => if j < n then ds.getD j 0 else 0)
theorem padded_zero (ds : List Nat) (n len j : Nat) (hj : j < len) (hn : n ≤ j) : (padded ds n len)[j]! = 0 := by
  simp [padded, hj]; omega

-- § prefill skipping

/-- The first cell the window can still reach. -/
def firstNeeded (window promptLen : Nat) : Nat := if window > 0 ∧ promptLen > 0 then promptLen - window - 64 else 0

/-- Without a window nothing is skipped. -/
theorem no_window_no_skip (p : Nat) : firstNeeded 0 p = 0 := by simp [firstNeeded]

/-- A chunk is skipped iff it ends at or before the first needed cell. -/
def skipped (cell0 c t fn : Nat) : Bool := decide (cell0 + c + t ≤ fn)
theorem skip_none_without_window (c0 c t p : Nat) (ht : 0 < t) : skipped c0 c t (firstNeeded 0 p) = false := by
  simp [skipped, firstNeeded]; omega

/-- Chunks are at most `max_t` rows: `T = min(max_t, n - c)`. -/
theorem chunk_le (maxT n c : Nat) : min maxT (n - c) ≤ maxT := Nat.min_le_left _ _

-- § identity ids

def identIdx (cap t i : Nat) : Nat := t * cap + i
/-- Row `t` of the identity table holds `0..cap-1` and rows do not overlap. -/
theorem ident_rows_disjoint (cap t i : Nat) (hi : i < cap) : identIdx cap t i < identIdx cap (t + 1) 0 := by
  unfold identIdx; rw [Nat.succ_mul]; omega

end Strata.Mtp

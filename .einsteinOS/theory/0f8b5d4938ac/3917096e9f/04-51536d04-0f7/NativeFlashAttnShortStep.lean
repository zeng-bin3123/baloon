/-!
# MODULE: native_flash_attn_short_step
SOURCES: src/kernels/cuda/native_flash_attn.cu
The pinned llama.cpp `fattn-vec` port for short contexts (≤ 256 cells, the identity-selection regime):
24 query heads × 256 dims over 2 KV heads, one block per head of 4 warps × 32 lanes, processing the padded
256-cell context in 128-cell tiles with an online softmax.  This module proves the step-validity contract,
the thread → (cell, dim) tilings, the mask's exactness, the online-softmax and cross-warp rescaling
invariants, the shared-tile bounds and the host span checks.

## Source semantics
* Host: only `n_head = 24, n_head_kv = 2, head_dim = 256, idx_block = 4, idx_top_k ≥ 256, capacity ≥ 256,
  1 ≤ max_context ≤ 256` on an explicit stream; buffers must be non-null, aligned and pairwise disjoint.
* Device: the step is accepted iff `1 ≤ width ≤ max_context`, `n_kv = width`, `pos = width - 1`,
  `n_bid = width / 4` — exactly the steps `qsa_step_fill` produces below the selection bound; otherwise status
  is "unsupported" and the output is NaN.
* Head `h` uses KV head `h / 12`.
* Cell of (warp, lane, row) in a tile: `base + 32 warp + (lane & ~7) + row`; lanes `8k .. 8k+7` share a cell
  and split its dims; dim of (i0, lane, j): `2 (i0 + 4 (lane % 8) + j)` (+1 for the odd partner).
* Cells `≥ width` get `-inf` added (weight 0), so the padded sum equals the sum over the real cells.
* Online softmax: `rescale = e^{max - next}`, `sum = sum * rescale + e^{score - next}` keeps
  `sum = Σ e^{s - max}`; the cross-warp combine rescales each warp by `e^{max_w - global}`.

## Form template identifiers
step validity → `stepValid`, qsa_step_fill → `stepFill`, cell offset → `cellOff`, dim of a lane → `dimOf`,
tile index → `tileIdx`, masked weight → `masked`, online state update → `onlineSum`, exponential → `E`,
span overlap → `overlaps`.
-/

namespace Strata.NativeFlash

set_option linter.unusedSimpArgs false

-- § the step contract

/-- `[pos, n_kv, n_bid, width]`. -/
structure Step where
  pos : Nat
  nkv : Nat
  nbid : Nat
  width : Nat

/-- `qsa_step_fill` with `r = 4`. -/
def stepFill (topk pos : Nat) : Step := ⟨pos, pos + 1, (pos + 1) / 4, min (pos + 1) (topk + 3)⟩

/-- The device-side acceptance test. -/
def stepValid (maxCtx : Nat) (s : Step) : Prop :=
  1 ≤ s.width ∧ s.width ≤ maxCtx ∧ s.nkv = s.width ∧ s.pos = s.width - 1 ∧ s.nbid = s.width / 4

/-- EVERY STEP THE LAYER PRODUCES IN THE SHORT REGIME IS ACCEPTED: with `top_k ≥ 256` and
`pos + 1 ≤ max_context ≤ 256`, `qsa_step_fill` is valid (the selection is the identity). -/
theorem stepFill_valid (topk pos maxCtx : Nat) (ht : 256 ≤ topk) (hp : pos + 1 ≤ maxCtx) (hm : maxCtx ≤ 256) :
    stepValid maxCtx (stepFill topk pos) := by
  unfold stepValid stepFill; simp only
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  rw [show min (pos + 1) (topk + 3) = pos + 1 by omega]

/-- Conversely, an accepted step is the filled step of its own position. -/
theorem stepValid_is_fill (topk maxCtx : Nat) (s : Step) (ht : 256 ≤ topk) (hm : maxCtx ≤ 256)
    (h : stepValid maxCtx s) : s.pos = (stepFill topk s.pos).pos ∧ s.nkv = (stepFill topk s.pos).nkv ∧
      s.nbid = (stepFill topk s.pos).nbid ∧ s.width = (stepFill topk s.pos).width := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  show s.pos = s.pos ∧ s.nkv = s.pos + 1 ∧ s.nbid = (s.pos + 1) / 4 ∧ s.width = min (s.pos + 1) (topk + 3)
  refine ⟨rfl, by omega, ?_, by omega⟩
  rw [h5, show s.pos + 1 = s.width by omega]

/-- The host geometry check. -/
def hostOk (nHead nKv hd idxBlock topk cap maxCtx : Nat) : Prop :=
  nHead = 24 ∧ nKv = 2 ∧ hd = 256 ∧ idxBlock = 4 ∧ 256 ≤ topk ∧ 256 ≤ cap ∧ 1 ≤ maxCtx ∧ maxCtx ≤ 256

/-- Head `h < 24` reads KV head `h / 12 < 2`. -/
theorem kv_head (h : Nat) (hh : h < 24) : h / 12 < 2 := by omega

/-- The KV buffers hold `capacity` cells × 2 heads × 256 dims × 2 bytes = `capacity * 1024` bytes. -/
theorem kv_bytes (cap : Nat) : cap * 2 * 256 * 2 = cap * 1024 := by omega

/-- Element `(cell * 2 + kv) * 256 + d` of a KV buffer is inside it for a real cell. -/
theorem kv_elem_in_range (cap cell kv d : Nat) (hc : cell < cap) (hk : kv < 2) (hd : d < 256) :
    (cell * 2 + kv) * 256 + d < cap * 512 := by
  have : (cell + 1) * 512 ≤ cap * 512 := Nat.mul_le_mul_right _ hc
  rw [Nat.add_mul, Nat.one_mul] at this
  rw [Nat.add_mul, Nat.mul_assoc]; omega

-- § thread tilings

/-- `lane & ~7` for a lane `< 32` is `lane & 24`, i.e. `(lane / 8) * 8`. -/
theorem lane_mask : ∀ l : Fin 32, l.val &&& 24 = l.val / 8 * 8 := by decide

/-- Cell offset of (warp, lane, row) inside a 128-cell tile. -/
def cellOff (warp lane row : Nat) : Nat := warp * 32 + lane / 8 * 8 + row

/-- Every offset lies in the 128-cell tile. -/
theorem cellOff_lt (warp lane row : Nat) (hw : warp < 4) (hl : lane < 32) (hr : row < 8) :
    cellOff warp lane row < 128 := by unfold cellOff; omega

/-- The offset determines (warp, lane group, row): each cell of a tile is scored by exactly one group of 8
lanes, row `row`. -/
theorem cellOff_injective (w1 l1 r1 w2 l2 r2 : Nat) (hw1 : w1 < 4) (hl1 : l1 < 32) (hr1 : r1 < 8)
    (hw2 : w2 < 4) (hl2 : l2 < 32) (hr2 : r2 < 8) (e : cellOff w1 l1 r1 = cellOff w2 l2 r2) :
    w1 = w2 ∧ l1 / 8 = l2 / 8 ∧ r1 = r2 := by unfold cellOff at e; omega

/-- Two tiles (`base = 0, 128`) cover the padded 256-cell context. -/
theorem tiles_cover (c : Nat) (hc : c < 256) : (c < 128 ∧ c / 128 = 0) ∨ (128 ≤ c ∧ c / 128 = 1) := by omega

/-- Dim (even member) of (i0 ∈ {0,32,64,96}, lane, j). -/
def dimOf (i0 lane j : Nat) : Nat := 2 * (i0 + lane % 8 * 4 + j)

/-- The eight lanes of a cell group, four `i0` steps and four `j` give every even dim `< 256` exactly once
(the odd partner is `+1`): the score dot covers all 256 dims of the head. -/
theorem dimOf_cover (a l j : Nat) (ha : a < 4) (hj : j < 4) :
    dimOf (32 * a) l j < 256 ∧ dimOf (32 * a) l j % 2 = 0 ∧
    dimOf (32 * a) l j / 2 / 32 = a ∧ dimOf (32 * a) l j / 2 % 32 / 4 = l % 8 ∧ dimOf (32 * a) l j / 2 % 4 = j := by
  unfold dimOf; have := Nat.mod_lt l (show 0 < 8 by decide); omega

/-- The `qreg` slot `i0/8 + j` of a lane is `< 16`. -/
theorem qreg_slot (a j : Nat) (ha : a < 4) (hj : j < 4) : 32 * a / 8 + j < 16 := by omega

/-- Partial-accumulator tile index written at the end of a warp. -/
def tileIdx (warp lane i0 j : Nat) : Nat := warp * 4 * 256 + lane / 8 * 256 + 2 * (i0 + lane % 8 * 4) + 2 * j

/-- Every write into the 4096-float tile is in bounds (even and odd member). -/
theorem tileIdx_lt (warp lane a j : Nat) (hw : warp < 4) (hl : lane < 32) (ha : a < 4) (hj : j < 4) :
    tileIdx warp lane (32 * a) j + 1 < 4 * 4 * 256 := by
  unfold tileIdx; have := Nat.mod_lt lane (show 0 < 8 by decide); omega

/-- The final read `w*1024 + group*256 + i0 + tid` (i0 ∈ {0,128}, tid < 128) is in bounds. -/
theorem final_read_lt (w g a tid : Nat) (hw : w < 4) (hg : g < 4) (ha : a < 2) (ht : tid < 128) :
    w * 4 * 256 + g * 256 + 128 * a + tid < 4 * 4 * 256 := by omega

-- § the mask

/-- `Σ_{c < n} f c`. -/
def rsum (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => rsum f n + f n

/-- Cells `≥ width` contribute weight 0 (`exp(-inf)`). -/
def masked (width : Nat) (f : Nat → Int) (c : Nat) : Int := if c < width then f c else 0

/-- THE MASK IS EXACT: the padded sum over 256 cells equals the sum over the `width` real cells. -/
theorem masked_sum (width n : Nat) (f : Nat → Int) (h : width ≤ n) : rsum (masked width f) n = rsum f width := by
  induction n with
  | zero => have : width = 0 := by omega
            subst this; rfl
  | succ n ih =>
    rcases Nat.lt_or_ge n width with hn | hn
    · have : width = n + 1 := by omega
      subst this
      simp only [rsum, masked, if_pos hn]
      congr 1
      have e : ∀ m, m ≤ n → rsum (masked (n + 1) f) m = rsum f m := by
        intro m hm
        induction m with
        | zero => rfl
        | succ m ihm => simp only [rsum, ihm (by omega), masked, if_pos (show m < n + 1 by omega)]
      exact e n (Nat.le_refl _)
    · simp only [rsum, ih hn, masked, if_neg (show ¬ n < width by omega), Int.add_zero]

-- § online softmax

variable (E : Int → Int) (hE : ∀ a b, E (a + b) = E a * E b)

/-- `Σ_{s ∈ l} e^{s - m}`. -/
def expSum (m : Int) : List Int → Int
  | [] => 0
  | s :: l => E (s - m) + expSum m l

include hE in
/-- Rescaling a running sum to a new max: `e^{m - n} Σ e^{s - m} = Σ e^{s - n}`. -/
theorem expSum_rescale (m n : Int) (l : List Int) : E (m - n) * expSum E m l = expSum E n l := by
  induction l with
  | nil => simp [expSum]
  | cons s l ih =>
    simp only [expSum, Int.mul_add, ih]
    have : s - n = (s - m) + (m - n) := by omega
    rw [this, hE, Int.mul_comm]

include hE in
/-- THE ONLINE UPDATE KEEPS ITS INVARIANT: if `sum = Σ e^{s - max}` over the cells seen so far, then
`sum * e^{max - next} + e^{score - next} = Σ e^{s - next}` over the cells including the new one. -/
theorem online_update (mx nx score : Int) (seen : List Int) :
    expSum E mx seen * E (mx - nx) + E (score - nx) = expSum E nx (seen ++ [score]) := by
  rw [Int.mul_comm, expSum_rescale E hE]
  induction seen with
  | nil => simp [expSum]
  | cons s l ih => simp only [List.cons_append, expSum, ← ih]; omega

include hE in
/-- The cross-warp combine: each warp's sum rescaled by `e^{max_w - global}` adds up to the global sum. -/
theorem warp_combine (g m1 m2 : Int) (l1 l2 : List Int) :
    E (m1 - g) * expSum E m1 l1 + E (m2 - g) * expSum E m2 l2 = expSum E g (l1 ++ l2) := by
  rw [expSum_rescale E hE, expSum_rescale E hE]
  induction l1 with
  | nil => simp [expSum]
  | cons s l ih => simp only [List.cons_append, expSum, ← ih]; omega

/-- The running max only grows (`next = max(maximum, ...)`), so every rescale exponent is `≤ 0`. -/
theorem rescale_exponent_nonpos (mx cand : Int) : mx - max mx cand ≤ 0 := by omega

-- § host span checks

/-- Two byte spans overlap. -/
def overlaps (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Overlap is symmetric, so checking `j < i` pairs suffices. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn ↔ overlaps b bn a an := by
  unfold overlaps; omega

/-- Back-to-back spans do not overlap. -/
theorem adjacent_disjoint (a an b bn : Nat) (h : a + an ≤ b) : ¬ overlaps a an b bn := by
  unfold overlaps; omega

/-- A span contained in another overlaps it (when non-empty): aliasing is caught. -/
theorem contained_overlaps (a an b bn : Nat) (h1 : a ≤ b) (h2 : b + bn ≤ a + an) (hb : 0 < bn) :
    overlaps a an b bn := by unfold overlaps; omega

/-- The 1/sqrt(256) scale is 0.0625 = 1/16. -/
theorem scale_is_sixteenth : (16 : Nat) * 16 = 256 := by decide

end Strata.NativeFlash

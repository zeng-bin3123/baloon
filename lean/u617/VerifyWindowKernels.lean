/-!
VerifyWindowKernels: conv-window history, step records, gather helpers, grid geometry.
Sources: src/kernels/cuda/verify_kernels.cu
conv_history=hist; accepted_count=n_keep; step_records=steps; window_cells=window_ids; max_window=kVerifyMaxT; head_dim=S.
-/
namespace VerifyWindowKernels

-- § conv-window history (conv_history in device code)

/-- Read position src from [conv_history | xs], history depth 3. -/
def ext {α : Type} (hist xs : Nat → α) (src : Nat) : α :=
  if 3 ≤ src then xs (src - 3) else hist src

theorem ext_lt {α : Type} (hist xs : Nat → α) {s : Nat} (h : s < 3) : ext hist xs s = hist s := by
  simp only [ext]; rw [if_neg (by omega)]

theorem ext_ge {α : Type} (hist xs : Nat → α) {s : Nat} (h : 3 ≤ s) : ext hist xs s = xs (s - 3) := by
  simp only [ext]; rw [if_pos h]

theorem ext_new {α : Type} (hist xs : Nat → α) (t : Nat) : ext hist xs (t + 3) = xs t := by
  rw [ext_ge hist xs (by omega)]; congr 1 <;> omega

/-- Conv tap j of token t. -/
def tap {α : Type} (hist xs : Nat → α) (t j : Nat) : α := ext hist xs (j + t)

/-- History state after accepting n tokens: entry j is tap j of token n. -/
def commitHist {α : Type} (hist xs : Nat → α) (n j : Nat) : α := ext hist xs (j + n)

theorem commit_is_next_window {α : Type} (hist xs : Nat → α) (n j : Nat) :
    commitHist hist xs n j = tap hist xs n j := by
  simp only [commitHist, tap]

theorem commit_zero {α : Type} (hist xs : Nat → α) (j : Nat) (hj : j < 3) :
    commitHist hist xs 0 j = hist j := by
  simp only [commitHist, Nat.add_zero]
  exact ext_lt hist xs hj

theorem commit_one_last {α : Type} (hist xs : Nat → α) : commitHist hist xs 1 2 = xs 0 := by
  simp only [commitHist]
  rw [ext_ge hist xs (show 3 ≤ 2 + 1 by omega)]

theorem commit_big {α : Type} (hist xs : Nat → α) (n j : Nat) (hn : 3 ≤ n) :
    commitHist hist xs n j = xs (n + j - 3) := by
  simp only [commitHist]
  rw [ext_ge hist xs (show 3 ≤ j + n by omega)]
  congr 1; omega

theorem commit_compose {α : Type} (hist xs : Nat → α) (n s : Nat) :
    ext (fun j => ext hist xs (n + j)) (fun i => xs (n + i)) s = ext hist xs (n + s) := by
  by_cases h : s < 3
  · rw [ext_lt _ _ h]
  · rw [ext_ge _ _ (show 3 ≤ s by omega)]
    rw [ext_ge hist xs (show 3 ≤ n + s by omega)]
    congr 1; omega

-- § step records (step_records) and window cells (window_cells)

/-- Four-entry record dense_steps writes for cache cell c. -/
def denseStep (c : Nat) : List Nat := [c, c.succ, c.succ / 4, c.succ]

theorem denseStep_length (c : Nat) : (denseStep c).length = 4 := by rfl

theorem denseStep_blocks (c : Nat) : (c + 1) / 4 * 4 ≤ c + 1 ∧ c + 1 < (c + 1) / 4 * 4 + 4 :=
  ⟨by omega, by omega⟩

/-- First cell of the attention window. -/
def wStart (nKv window : Nat) : Nat := if window < nKv then nKv - window else 0

theorem window_width (nKv window : Nat) : nKv - wStart nKv window = min nKv window := by
  simp only [wStart]; split <;> omega

/-- `window_ids_kernel` slot j (j < window): `j < width ? start + j : -1`, width = n_kv - start. -/
def windowId (nKv window j : Nat) : Int :=
  if j < nKv - wStart nKv window then (wStart nKv window + j : Nat) else -1

/-- Every id `window_ids` writes is either the -1 pad or a live KV cell `0 ≤ id < n_kv`. -/
theorem windowId_valid (nKv window j : Nat) :
    windowId nKv window j = -1 ∨ (0 ≤ windowId nKv window j ∧ windowId nKv window j < nKv) := by
  simp only [windowId]; split
  · right; omega
  · left; rfl

/-- The live ids are the last `width` cells, in order, ending at n_kv - 1. -/
theorem windowId_last (nKv window : Nat) (h : 0 < nKv) (hw : 0 < window) :
    windowId nKv window (nKv - wStart nKv window - 1) = (nKv - 1 : Nat) := by
  simp only [windowId, wStart]; split <;> split <;> first | omega | (congr 1; omega)

-- § flat-index splitting (fetch_blobs / gather_rows)

theorem offset_is_mod (i per : Nat) : i - (i / per) * per = i % per := by
  have h := Nat.div_add_mod i per
  rw [Nat.mul_comm] at h
  omega

theorem offset_lt (i per : Nat) (hp : 0 < per) : i - (i / per) * per < per := by
  rw [offset_is_mod]; exact Nat.mod_lt i hp

theorem blob_index_lt (i n per : Nat) (h : i < n * per) : i / per < n := by
  rw [Nat.mul_comm] at h
  exact Nat.div_lt_of_lt_mul h

theorem rebase_step (base k bytes : Nat) :
    base + (k + 1) * bytes = (base + k * bytes) + bytes := by
  rw [Nat.add_mul, Nat.one_mul]; omega

-- § grid geometry

/-- `blocks_of(n, per) = (n + per - 1) / per`: the launch helper every 1-D grid uses. -/
def blocksOf (n per : Nat) : Nat := (n + per - 1) / per

/-- A `blocks_of` grid reaches every element, and its last block is not empty. -/
theorem blocksOf_covers (n per i : Nat) (hp : 0 < per) (hi : i < n) :
    i / per < blocksOf n per ∧ (blocksOf n per - 1) * per < n := by
  simp only [blocksOf]
  refine ⟨?_, ?_⟩
  · apply (Nat.div_lt_iff_lt_mul hp).mpr
    have := Nat.lt_div_mul_add (a := n + per - 1) hp
    omega
  · have h := Nat.div_mul_le_self (n + per - 1) per
    generalize (n + per - 1) / per = q at h ⊢
    cases q with
    | zero => simp only [Nat.zero_sub, Nat.zero_mul]; omega
    | succ q => rw [Nat.add_sub_cancel]; rw [Nat.succ_mul] at h; omega

/-- `gdn_conv_l2_multi` launches grid (C/S, T) with S = 128 threads over C = (2·hk + hv)·S channels:
one block per head, and channel bx·S + tid stays inside C. -/
theorem conv_grid_heads (hk hv bx tid : Nat) (hb : bx < (2 * hk + hv) * 128 / 128) (ht : tid < 128) :
    (2 * hk + hv) * 128 / 128 = 2 * hk + hv ∧ bx * 128 + tid < (2 * hk + hv) * 128 := by
  have hd : (2 * hk + hv) * 128 / 128 = 2 * hk + hv := Nat.mul_div_cancel _ (by decide)
  rw [hd] at hb; exact ⟨hd, by omega⟩

/-- `gdn_ab_multi` launches `blocks_of(2*hv, 8)` blocks of 256 threads; warp `seg = tid >> 5` takes
row `bx*8 + seg`, so every one of the 2·hv alpha/beta rows has a warp. -/
theorem ab_rows_have_warp (hv r : Nat) (hr : r < 2 * hv) :
    r / 8 < blocksOf (2 * hv) 8 ∧ r % 8 * 32 < 256 ∧ r / 8 * 8 + (r % 8 * 32) / 32 = r := by
  refine ⟨(blocksOf_covers (2 * hv) 8 r (by decide) hr).1, by omega, by omega⟩

/-- The clamp `rc = live ? row : 2*hv - 1` keeps idle warps of the last block on a real row. -/
theorem ab_clamp_in_range (hv row : Nat) (h : 0 < hv) :
    (if row < 2 * hv then row else 2 * hv - 1) < 2 * hv := by
  split <;> omega

theorem row_group_cover (i : Nat) (h : i < 128) :
    i / 32 < 4 ∧ i % 32 < 32 ∧ (i / 32) * 32 + i % 32 = i := by
  refine ⟨by omega, by omega, ?_⟩; omega

-- § packed-code extraction (embedding_gather_dev)

/-- `bits_ok`: the code widths `embedding_gather_dev` accepts. -/
def bitsOk (bits : Nat) : Prop := bits = 1 ∨ bits = 2 ∨ bits = 4 ∨ bits = 8

/-- Code kk of a row reads byte `kk / cpb` (cpb = 8 / bits) inside the row's `rb = (dim*bits + 7) / 8`
bytes, and its bit field `[(kk % cpb)·bits, +bits)` stays inside that byte. -/
theorem code_in_row (bits dim kk : Nat) (hb : bitsOk bits) (hk : kk < dim) :
    kk / (8 / bits) < (dim * bits + 7) / 8 ∧ kk % (8 / bits) * bits + bits ≤ 8 := by
  rcases hb with rfl | rfl | rfl | rfl <;> omega

/-- `(byte >> shift) & mask` with `mask = (1 << bits) - 1` is a `bits`-wide code. -/
theorem code_lt (byte shift bits : Nat) :
    (byte >>> shift) &&& ((1 <<< bits) - 1) < 2 ^ bits := by
  rw [Nat.shiftLeft_eq, Nat.one_mul]
  exact Nat.and_lt_two_pow _ (by have := Nat.two_pow_pos bits; omega)

end VerifyWindowKernels

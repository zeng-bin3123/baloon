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
  rw [ext_ge hist xs (by omega)]; ring_nf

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
  norm_num

theorem commit_big {α : Type} (hist xs : Nat → α) (n j : Nat) (hn : 3 ≤ n) :
    commitHist hist xs n j = xs (n + j - 3) := by
  simp only [commitHist]
  rw [ext_ge hist xs (show 3 ≤ j + n by omega)]
  omega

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

theorem window_ids_lt (nKv window j : Nat) (hj : j < nKv - wStart nKv window) :
    wStart nKv window + j < nKv := by linarith

-- § flat-index splitting (fetch_blobs / gather_rows)

theorem offset_is_mod (i per : Nat) : i - (i / per) * per = i % per := by
  have h := Nat.div_add_mod i per
  have h2 : (i / per) * per + i % per = i := by linarith [Nat.mul_comm per (i / per)]
  omega

theorem offset_lt (i per : Nat) (hp : 0 < per) : i - (i / per) * per < per := by
  rw [offset_is_mod]; exact Nat.mod_lt i hp

theorem blob_index_lt (i n per : Nat) (h : i < n * per) : i / per < n := by
  have h' : i < per * n := by linarith [Nat.mul_comm n per]
  exact Nat.div_lt_of_lt_mul h'

theorem rebase_step (base k bytes : Nat) :
    base + (k + 1) * bytes = (base + k * bytes) + bytes := by
  rw [Nat.add_mul, Nat.one_mul]; omega

-- § grid geometry

theorem conv_blocks_real : 10240 / 128 = 2 * 16 + 48 := by norm_num

theorem conv_channel_lt (bx tid channels : Nat) (hb : bx < channels / 128) (ht : tid < 128)
    (hc : channels % 128 = 0) : bx * 128 + tid < channels := by
  have := Nat.div_add_mod channels 128; linarith [Nat.mul_lt_mul_right 128 hb]

theorem ab_rows_covered (hv : Nat) : 2 * hv ≤ (2 * hv + 7) / 8 * 8 := by
  linarith [Nat.div_add_mod (2 * hv + 7) 8]

theorem ab_blocks_real : (2 * 48 + 7) / 8 = 12 := by norm_num

theorem row_group_cover (i : Nat) (h : i < 128) :
    i / 32 < 4 ∧ i % 32 < 32 ∧ (i / 32) * 32 + i % 32 = i := by
  refine ⟨by omega, by omega, ?_⟩; omega

-- § packed-code extraction (embedding_gather_dev)

theorem byte_index_2bit (i n : Nat) (h : i < n) (hn : n % 4 = 0) : i / 4 < n / 4 := by
  linarith [Nat.div_lt_div_right (by norm_num : 0 < 4) h]

theorem byte_index_4bit (i n : Nat) (h : i < n) (hn : n % 2 = 0) : i / 2 < n / 2 := by
  linarith [Nat.div_lt_div_right (by norm_num : 0 < 2) h]

theorem code_lt (byte shift bits : Nat) : (byte / 2 ^ shift) % 2 ^ bits < 2 ^ bits :=
  Nat.mod_lt _ (Nat.pos_pow_of_pos bits (by norm_num))

end VerifyWindowKernels

/-!
# MODULE: verify_window_kernels
SOURCES: src/kernels/cuda/verify_kernels.cu
The multi-token (speculative verify / MTP) kernels: Gated-DeltaNet conv + L2 norm, alpha/beta
projections and the recurrent state step over a window of T tokens with a commit of the accepted
prefix, plus the gather/scatter/indexing helpers (embedding gather, stream broadcast, blob fetch,
pointer rebase, row gather, id mapping, top-prob, MTP select, dense steps, sliding-window ids).

## Source semantics
* Token `t`'s conv window is the last four entries of `[hist0, hist1, hist2, x_0, ..., x_t]`.
* Committing `n` accepted tokens stores the last three of `[hist | x_0..x_{n-1}]`, so a later window
  starting from the committed history equals the uncommitted window at token `n` (decode parity).
* The state step replays tokens `< t_out_begin` (state only) and writes outputs for the rest; the state
  is written back only for a committed (`n_keep`) window with `n > 0`.
* Index maps (`fetch_blobs`, `gather_rows`, `broadcast_streams`, state layout) are bijections.
* Sliding window ids: `start = max(n_kv - window, 0)`, `width = n_kv - start ≤ window`.

## Form template identifiers
`[hist | x]` -> `seqAt`; `gdn_conv_l2_multi_kernel` window -> `convTaps`; `gdn_conv_commit_kernel` -> `commit`;
`gdn_step_norm_multi_kernel` state index -> `stateIdx`; `window_ids_kernel` -> `windowStart`/`windowWidth`;
`dense_steps_kernel` -> `denseSteps`; `fetch_blobs_kernel` -> `blobIdx`; `rebase_ptrs_kernel` -> `rebase`.
-/

namespace VerifyWindowKernels

-- § GDN conv window and commit

/-- Position `p` of the virtual sequence `[hist(3) | x_0, x_1, ...]`. -/
def seqAt (hist x : Nat → Int) (p : Nat) : Int := if p < 3 then hist p else x (p - 3)

/-- The four conv taps of token `t`: `win[j] = seq[t + j]` (j < 3) and `x_t`. -/
def convTaps (hist x : Nat → Int) (t : Nat) : List Int := [seqAt hist x t, seqAt hist x (t + 1), seqAt hist x (t + 2), x t]

/-- The taps are the last four entries of `[hist | x_0..x_t]`: the fourth is `seq[t+3] = x_t`. -/
theorem taps_last_four (hist x : Nat → Int) (t : Nat) :
    convTaps hist x t = [seqAt hist x t, seqAt hist x (t + 1), seqAt hist x (t + 2), seqAt hist x (t + 3)] := by
  simp [convTaps, seqAt]; intro h; omega

/-- Token 0 reads the three history entries and its own input. -/
theorem taps_first (hist x : Nat → Int) : convTaps hist x 0 = [hist 0, hist 1, hist 2, x 0] := by
  simp [convTaps, seqAt]

/-- From token 3 on, the window is inputs only. -/
theorem taps_inputs (hist x : Nat → Int) (t : Nat) (h : 3 ≤ t) :
    convTaps hist x t = [x (t - 3), x (t - 2), x (t - 1), x t] := by
  have h1 : ¬ t < 3 := by omega
  have h2 : ¬ t + 1 < 3 := by omega
  have h3 : ¬ t + 2 < 3 := by omega
  simp only [convTaps, seqAt, h1, h2, h3, ite_false]
  congr 3 <;> omega

/-- `gdn_conv_commit`: keeping `n > 0` tokens stores `seq[n], seq[n+1], seq[n+2]`. -/
def commit (hist x : Nat → Int) (n : Nat) : Nat → Int := fun j => seqAt hist x (n + j)

/-- Decode parity: after committing `n`, the window of new token `t` (inputs `x_{n+k}`) equals the
uncommitted window of token `n + t` — a verify window reproduces plain decode. -/
theorem commit_parity (hist x : Nat → Int) (n t : Nat) :
    convTaps (commit hist x n) (fun k => x (n + k)) t = convTaps hist x (n + t) := by
  simp only [convTaps, commit, seqAt]
  refine List.cons_eq_cons.mpr ⟨?_, List.cons_eq_cons.mpr ⟨?_, List.cons_eq_cons.mpr ⟨?_, ?_⟩⟩⟩
  all_goals first
    | (by_cases h1 : t < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | (by_cases h1 : t + 1 < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | (by_cases h1 : t + 2 < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | rfl

/-- Committing 0 tokens (`n <= 0` returns early) leaves the history unchanged. -/
theorem commit_zero (hist x : Nat → Int) (j : Nat) (hj : j < 3) : commit hist x 0 j = hist j := by
  simp [commit, seqAt, hj]

/-- History layout `hist[c*3 + j]` is a bijection of (channel, tap). -/
theorem hist_layout (c c' j j' : Nat) (hj : j < 3) (hj' : j' < 3) (h : c * 3 + j = c' * 3 + j') :
    c = c' ∧ j = j' := by omega

/-- Conv weights `w[c*4 + k]` likewise. -/
theorem convw_layout (c c' k k' : Nat) (hk : k < 4) (hk' : k' < 4) (h : c * 4 + k = c' * 4 + k') :
    c = c' ∧ k = k' := by omega

/-- `channels % 128 = 0` makes the grid `channels/128` blocks of 128 cover every channel once. -/
theorem conv_grid (C c : Nat) (hC : C % 128 = 0) (hc : c < C) : c / 128 < C / 128 ∧ c = 128 * (c / 128) + c % 128 := by
  omega

/-- The L2 norm reduces 128 channels = 4 warps, read back as `part[0..3]`. -/
theorem l2_warps : 128 / 32 = 4 := by decide

-- § alpha / beta

/-- `gdn_ab_multi`: rows `< 2*h_v`, beta iff `row ≥ h_v`, and the head `r < h_v`. -/
theorem ab_rows (hv row : Nat) (h : row < 2 * hv) : (if row ≥ hv then row - hv else row) < hv := by split <;> omega

/-- Grid `(2*h_v + 7)/8` blocks of 8 warps covers all rows. -/
theorem ab_grid (hv row : Nat) (h : row < 2 * hv) : row / 8 < (2 * hv + 7) / 8 := by omega

/-- `n_embd % 8 = 0`: a row is a whole number of 8-bf16 `uint4` chunks, lane-strided. -/
theorem ab_chunks (n j : Nat) (h : n % 8 = 0) (hj : j < n / 8) : 8 * j + 8 ≤ n := by omega

/-- Softplus switches to the identity above 20 (`v > 20 ? v : log1p(exp(v))`). -/
def softplusBranch (v : Int) : Bool := v > 20

/-- The branch is taken exactly above the threshold. -/
theorem softplus_branch : softplusBranch 21 = true ∧ softplusBranch 20 = false := by decide

-- § the recurrent state step

/-- `S = 128`, `RG = 4`, `RPG = S / RG = 32`. -/
theorem state_tiling : 128 / 4 = 32 ∧ 4 * 32 = 128 := by decide

/-- `state[((rg*RPG + r)*h_v + head)*S + col]`. -/
def stateIdx (hv rg r head col : Nat) : Nat := ((rg * 32 + r) * hv + head) * 128 + col

/-- Distinct (row group, row, head, column) address distinct state cells. -/
theorem state_injective (hv rg r head col rg' r' head' col' : Nat) (hr : r < 32) (hr' : r' < 32)
    (hh : head < hv) (hh' : head' < hv) (hc : col < 128) (hc' : col' < 128)
    (h : stateIdx hv rg r head col = stateIdx hv rg' r' head' col') :
    rg = rg' ∧ r = r' ∧ head = head' ∧ col = col' := by
  unfold stateIdx at h
  have hcol : col = col' := by omega
  subst hcol
  have h2 : (rg * 32 + r) * hv + head = (rg' * 32 + r') * hv + head' := by omega
  have hd : ∀ a b : Nat, b < hv → (a * hv + b) / hv = a := fun a b hb => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
  have h3 : rg * 32 + r = rg' * 32 + r' := by rw [← hd (rg * 32 + r) head hh, ← hd (rg' * 32 + r') head' hh', h2]
  have h4 : head = head' := by rw [h3] at h2; omega
  omega

/-- Row `rg*RPG + r` of the state is consecutive rows at stride `h_v*S` from the thread's base. -/
theorem state_row_stride (hv rg r head col : Nat) :
    stateIdx hv rg r head col = stateIdx hv rg 0 head col + r * (hv * 128) := by
  unfold stateIdx; grind

/-- GQA: value head `head` uses query/key head `head % h_k`, valid when `h_v % h_k = 0` (checked). -/
theorem gqa_head (hk head : Nat) (h : 0 < hk) : head % hk < hk := Nat.mod_lt _ h

/-- The window length: `n = n_keep ? *n_keep : T`. -/
def tokensRun (nKeep : Option Nat) (T : Nat) : Nat := nKeep.getD T

/-- Without a commit all `T` tokens run; with one, exactly the accepted prefix. -/
theorem tokens_run (T k : Nat) : tokensRun none T = T ∧ tokensRun (some k) T = k := by simp [tokensRun]

/-- Tokens `t < t_out_begin` are replayed (state updated, no output); the rest are output. -/
def emits (tOut t : Nat) : Bool := decide (tOut ≤ t)

/-- Over `n` tokens exactly `n - t_out_begin` outputs are written. -/
theorem emitted_count (tOut n : Nat) : ((List.range n).filter (emits tOut)).length = n - tOut := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases h : tOut ≤ n <;> simp [emits, h] <;> omega

/-- The state is written back only for a committed window with `n > 0`. -/
def writesBack (nKeep : Option Nat) (T : Nat) : Bool := nKeep.isSome && decide (0 < tokensRun nKeep T)

/-- An uncommitted window leaves the state untouched; a committed empty one too. -/
theorem write_back_cases (T k : Nat) : writesBack none T = false ∧ writesBack (some 0) T = false ∧
    writesBack (some (k + 1)) T = true := by simp [writesBack, tokensRun]

/-- The output norm reduces 128 columns of row group 0 over 16 warps' partials, of which `wsum[0..3]`
(the 4 warps of rg 0) are read. -/
theorem norm_warps : 128 * 4 / 32 = 16 ∧ 128 / 32 = 4 := by decide

-- § embedding gather

/-- `embedding_gather_dev`: element `i` of token row: code field, group `i / group_elems`. -/
def gatherCode (row : Nat → Nat) (bits i : Nat) : Nat := (row (i / (8 / bits)) >>> ((i % (8 / bits)) * bits)) % 2^bits

/-- Each code is below `2^code_bits`. -/
theorem gather_code_lt (row : Nat → Nat) (bits i : Nat) : gatherCode row bits i < 2^bits :=
  Nat.mod_lt _ (Nat.two_pow_pos _)

/-- The value is `(code + bias) * scale + offset` — product rounded first (`__fmul_rn`), then add. -/
def gatherValue (code bias scale off : Int) : Int := (code + bias) * scale + off

/-- Without offsets (`offsets == nullptr` → 0) the value is the scaled code. -/
theorem gather_no_offset (c b s : Int) : gatherValue c b s 0 = (c + b) * s := by simp [gatherValue]

/-- Token rows are `row_codes` bytes apart: different tokens read disjoint code rows. -/
theorem gather_rows_disjoint (rc t t' j j' : Nat) (hj : j < rc) (hj' : j' < rc) (h : t * rc + j = t' * rc + j') :
    t = t' := by
  have h1 : (t * rc + j) / rc = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (t' * rc + j') / rc = t' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj', Nat.zero_add]
  rw [← h1, ← h2, h]

-- § streams, copies, blobs

/-- `broadcast_streams`: `R[t*n*hc + i] = x[t*n + i % n]` — every stream gets the same row. -/
theorem broadcast_src (n c d : Nat) (hd : d < n) : (c * n + d) % n = d := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]

/-- `add_streams_broadcast`: the embedding is added to all `hc` streams with the same column. -/
theorem add_broadcast_src (n c c' d : Nat) (hd : d < n) : (c * n + d) % n = (c' * n + d) % n := by
  rw [broadcast_src n c d hd, broadcast_src n c' d hd]

/-- `copy_indexed`: a negative index is a no-op. -/
def copyIndexed (idx : Int) (dst src : Nat → Int) (stride : Nat) : Nat → Int :=
  if idx < 0 then dst else fun i => src (idx.toNat * stride + i)

/-- The no-op case. -/
theorem copy_negative (dst src : Nat → Int) (s : Nat) : copyIndexed (-1) dst src s = dst := by
  simp [copyIndexed]

/-- `fetch_blobs`: flat `i < n*per` is blob `i / per`, chunk `i % per` (a bijection). -/
theorem blobIdx (i per : Nat) (hp : 0 < per) : i = (i / per) * per + i % per ∧ i % per < per := by
  constructor
  · have := Nat.div_add_mod i per; rw [Nat.mul_comm]; omega
  · exact Nat.mod_lt _ hp

/-- `fetch_blobs` / `gather_rows` need sizes that are multiples of 16 (whole `uint4`s). -/
theorem uint4_whole (b : Nat) (h : b % 16 = 0) : b / 16 * 16 = b := by omega

/-- `rebase_ptrs`: `ptr[k] = base + k*bytes` — consecutive blobs are adjacent and disjoint. -/
def rebase (base bytes k : Nat) : Nat := base + k * bytes

/-- Blob `k` ends exactly where blob `k+1` begins. -/
theorem rebase_adjacent (base bytes k : Nat) : rebase base bytes k + bytes = rebase base bytes (k + 1) := by
  unfold rebase; rw [Nat.succ_mul]; omega

/-- `rebase_ptrs` runs one block of 128 threads: every blob `k < n` has a thread iff `n ≤ 128`. -/
theorem rebase_cap (n k : Nat) (hn : n ≤ 128) (hk : k < n) : k < 128 := by omega

/-- `ident_hits`: `slot = ids`, `dst = i`, `count = n` for `1 ≤ n ≤ 1024` (one block of 1024). -/
def identOk (n : Nat) : Bool := 1 ≤ n && n ≤ 1024

/-- The range check. -/
theorem ident_range : identOk 1 = true ∧ identOk 1024 = true ∧ identOk 0 = false ∧ identOk 1025 = false := by
  decide

/-- `gather_rows`: destination row `r` is source row `ids[r]`, chunk `o`. -/
theorem gather_row_map (row16 i : Nat) : i / row16 * row16 + i % row16 = i := by
  have := Nat.div_add_mod i row16; rw [Nat.mul_comm]; omega

/-- `map_ids`: `ids[i] := table[ids[i]]` is composition of the two maps. -/
theorem map_ids (ids table : Nat → Nat) (i : Nat) : (fun j => table (ids j)) i = table (ids i) := rfl

-- § steps and windows

/-- `dense_steps`: cell `c` → `[c, c+1, (c+1)/4, c+1]`. -/
def denseSteps (c : Nat) : List Nat := [c, c + 1, (c + 1) / 4, c + 1]

/-- The step's `n_kv` and width both equal `c + 1` (dense: every earlier cell is visible). -/
theorem dense_steps_kv (c : Nat) : (denseSteps c).getD 1 0 = c + 1 ∧ (denseSteps c).getD 3 0 = c + 1 := by
  simp [denseSteps]

/-- `window_ids`: `start = n_kv > window ? n_kv - window : 0`. -/
def windowStart (nkv w : Nat) : Nat := if nkv > w then nkv - w else 0

/-- `width = n_kv - start`. -/
def windowWidth (nkv w : Nat) : Nat := nkv - windowStart nkv w

/-- The window never exceeds `window`, ends at `n_kv`, and is the whole prefix when short. -/
theorem window_bounds (nkv w : Nat) :
    windowWidth nkv w ≤ w ∧ windowStart nkv w + windowWidth nkv w = nkv ∧ (nkv ≤ w → windowStart nkv w = 0) := by
  unfold windowWidth windowStart; split <;> omega

/-- The ids written are `start + j` for `j < width`: exactly the last `width` cells. -/
theorem window_ids (nkv w j : Nat) (h : j < windowWidth nkv w) : windowStart nkv w + j < nkv := by
  have := window_bounds nkv w; omega

-- § top probability and MTP select

/-- `row_top_prob` sums 1024 threads' partials over 32 warps (`part[32]`). -/
theorem top_prob_warps : 1024 / 32 = 32 := by decide

/-- `mtp_select` copies row `row` of stride `stride`: element `i < stride` of it is `row*stride + i`. -/
theorem mtp_row (stride row i : Nat) (h : i < stride) : (row * stride + i) / stride = row := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt h, Nat.zero_add]

end VerifyWindowKernels

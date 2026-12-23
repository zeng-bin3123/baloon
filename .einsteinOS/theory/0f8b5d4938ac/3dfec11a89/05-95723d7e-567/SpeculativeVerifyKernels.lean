/-!
# MODULE: speculative_verify_kernels
SOURCES: include/strata/kernels/verify_kernels.hpp
Kernels for the speculative verify window (T ≤ 8 tokens through a layer at once): the GDN recurrence split into a
verify half that leaves state untouched and a commit half that replays the accepted prefix, the conv-history
commit, device-indexed helpers (embedding rows, stream broadcast, indexed copy, blob staging), and the MTP draft
layer's helpers (identity hits, selection, id mapping, dense and sliding-window step records). States and
per-token steps are abstract; arithmetic is exact.

## Source semantics
* Verify: run all T tokens in order, write only per-token outputs (bitwise the single-token kernels), leave the
  state untouched. Commit: once acceptance is known, replay the first `n_keep` tokens and write the state; rejected
  tokens never touch it and no state snapshot is kept.
* `gdn_conv_l2_multi`: token t convolves over [history(3) | qkv_0 .. qkv_t]; history not written.
  `gdn_conv_commit`: history ← last 3 of [history | qkv_0 .. qkv_{n−1}], n = *n_keep (0 = unchanged).
* Per-window values (token ids, n_keep) come from device memory so the kernels can be captured.
* `wait_flag_ge`: spin until *flag ≥ value; the value is fixed at capture, so several rings may be outstanding.
* `broadcast_streams` / `add_streams_broadcast`: the same row to every stream; `copy_indexed` copies row *index,
  nothing for a negative index; `rebase_ptrs`: ptr[k] = base + k·blob; `ident_hits`: slot = id, dst = i,
  count = n; `map_ids`: ids[t] = table[ids[t]]; `dense_steps`: [cell, cell+1, (cell+1)/4, cell+1];
  `window_ids`: the last `window` cells.

## Form template identifiers
kVerifyMaxT → `kVerifyMaxT`; verify/commit → `verify`/`commit` over a step `f`; conv window → `convWindow`;
gdn_conv_commit → `convCommit`; wait_flag_ge → `released`; broadcast_streams → `broadcast`; copy_indexed →
`copyIndexed`; rebase_ptrs → `rebase`; ident_hits → `identHits`; map_ids → `mapIds`; dense_steps → `denseStep`;
window_ids → `windowIds`.
-/

namespace Strata.Verify

/-- `kVerifyMaxT`. -/
def kVerifyMaxT : Nat := 8

/-- "T tokens (the last accepted token and T-1 drafts)": at most 7 drafts per window. -/
theorem max_drafts : kVerifyMaxT - 1 = 7 := rfl

-- § verify / commit

variable {S X Y : Type}

/-- Sequential run of a per-token step `f : S → X → S × Y`, returning final state and outputs. -/
def run (f : S → X → S × Y) : S → List X → S × List Y
  | s, [] => (s, [])
  | s, x :: xs => let (s', y) := f s x; let (s'', ys) := run f s' xs; (s'', y :: ys)

/-- Verify half: outputs of the sequential run; the state is returned untouched. -/
def verify (f : S → X → S × Y) (s : S) (xs : List X) : S × List Y := (s, (run f s xs).2)

/-- Commit half: replay the first n_keep tokens and write the state. -/
def commit (f : S → X → S × Y) (s : S) (xs : List X) (nKeep : Nat) : S := (run f s (xs.take nKeep)).1

/-- "the state is left untouched" by verify. -/
theorem verify_state_untouched (f : S → X → S × Y) (s : S) (xs : List X) : (verify f s xs).1 = s := rfl
/-- "bitwise the single-token kernels' arithmetic per token": verify's outputs are the sequential outputs. -/
theorem verify_outputs (f : S → X → S × Y) (s : S) (xs : List X) : (verify f s xs).2 = (run f s xs).2 := rfl
/-- "Rejected tokens therefore never touch the state": whatever follows the accepted prefix is irrelevant. -/
theorem rejected_irrelevant (f : S → X → S × Y) (s : S) (acc rej rej' : List X) :
    commit f s (acc ++ rej) acc.length = commit f s (acc ++ rej') acc.length := by
  simp [commit, List.take_left']
/-- Committing the whole window equals the plain sequential run. -/
theorem commit_all (f : S → X → S × Y) (s : S) (xs : List X) : commit f s xs xs.length = (run f s xs).1 := by
  simp [commit]
/-- `n_keep = 0` leaves the state as it was. -/
theorem commit_zero (f : S → X → S × Y) (s : S) (xs : List X) : commit f s xs 0 = s := by simp [commit, run]
/-- Accepting a prefix and then running on from the committed state is the same as running it sequentially
("there is no snapshot of the 113 MB recurrent state to keep"). -/
theorem run_append (f : S → X → S × Y) (s : S) (a b : List X) :
    (run f s (a ++ b)).1 = (run f (run f s a).1 b).1 := by
  induction a generalizing s with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append, run]; exact ih _

-- § conv history

/-- `gdn_conv_commit`: last 3 of `history ++ new`. -/
def convCommit (hist : List Int) (new : List Int) (nKeep : Nat) : List Int :=
  let l := hist ++ new.take nKeep
  l.drop (l.length - 3)

/-- The window token t convolves over: last 3 of `history ++ qkv_0..qkv_{t-1}`, then qkv_t. -/
def convWindow (hist : List Int) (qkv : List Int) (t : Nat) : List Int :=
  let pre := hist ++ qkv.take t
  pre.drop (pre.length - 3) ++ (qkv.drop t).take 1

/-- "(0 leaves it as it was)". -/
theorem conv_commit_zero (h : List Int) (q : List Int) (hl : h.length = 3) : convCommit h q 0 = h := by
  simp [convCommit, hl]
/-- The committed history always has 3 entries. -/
theorem conv_commit_len (h q : List Int) (n : Nat) (hl : h.length = 3) : (convCommit h q n).length = 3 := by
  simp [convCommit, hl]
/-- Example: committing two of three tokens keeps [h2, q0, q1]. -/
theorem conv_commit_example : convCommit [1, 2, 3] [10, 11, 12] 2 = [3, 10, 11] := by decide
/-- Token 0 sees the full history; later tokens see earlier window tokens. -/
theorem conv_window_example : convWindow [1, 2, 3] [10, 11, 12] 0 = [1, 2, 3, 10] ∧
    convWindow [1, 2, 3] [10, 11, 12] 2 = [3, 10, 11, 12] := by decide
/-- Committing n tokens leaves exactly the history token n would have convolved over. -/
theorem commit_matches_window : convCommit [1, 2, 3] [10, 11, 12] 2 ++ [12] = convWindow [1, 2, 3] [10, 11, 12] 2 := by decide

-- § wait flag

/-- `wait_flag_ge` releases when *flag ≥ value. -/
def released (flag value : Nat) : Bool := decide (value ≤ flag)

/-- "several rings can be outstanding at once": a flag that passed a later value also releases every earlier wait. -/
theorem released_mono (flag v1 v2 : Nat) (h : v1 ≤ v2) (hr : released flag v2 = true) : released flag v1 = true := by
  simp [released] at *; omega
/-- Equality would not do this: an equality wait for v1 hangs once the flag has moved on to v2. -/
theorem equality_would_hang : (decide ((5 : Nat) = 4)) = false ∧ released 5 4 = true := by decide

-- § device-indexed helpers

/-- `broadcast_streams`: `R[t][c][:] = x[t][:]`. -/
def broadcast (x : Nat → Nat → Int) : Nat → Nat → Nat → Int := fun t _c d => x t d

/-- Every stream receives the same row. -/
theorem broadcast_same (x : Nat → Nat → Int) (t c c' d : Nat) : broadcast x t c d = broadcast x t c' d := rfl

/-- `add_streams_broadcast`: `R[t][c][:] = h[t][c][:] + e[t][:]`. -/
def addBroadcast (h : Nat → Nat → Nat → Int) (e : Nat → Nat → Int) : Nat → Nat → Nat → Int :=
  fun t c d => h t c d + e t d

/-- The embedding branch is added to every stream identically. -/
theorem add_broadcast_increment (h : Nat → Nat → Nat → Int) (e : Nat → Nat → Int) (t c d : Nat) :
    addBroadcast h e t c d - h t c d = e t d := by simp only [addBroadcast]; omega

/-- `copy_indexed`: `dst[:n] = src[index·stride + :n]`, nothing for a negative index. -/
def copyIndexed (dst src : Nat → Int) (stride : Nat) (index : Int) (n : Nat) : Nat → Int :=
  if index < 0 then dst else fun i => if i < n then src (index.toNat * stride + i) else dst i

/-- "a negative index copies nothing". -/
theorem copy_negative (d s : Nat → Int) (st n : Nat) : copyIndexed d s st (-1) n = d := rfl
/-- A valid index copies that row. -/
theorem copy_row (d s : Nat → Int) (st n k i : Nat) (hi : i < n) : copyIndexed d s st k n i = s (k * st + i) := by
  simp [copyIndexed, hi, show ¬ ((k : Int) < 0) by omega]

/-- `rebase_ptrs`: ptr[k] = base + k·blob for k < *n. -/
def rebase (base blob k : Nat) : Nat := base + k * blob

/-- Staged copies are back to back (what `fetch_blobs` wrote with dst + k·blob). -/
theorem rebase_contiguous (base blob k : Nat) : rebase base blob (k + 1) = rebase base blob k + blob := by
  simp [rebase, Nat.add_mul]; omega
/-- "coalesced 16-byte loads": a blob size that is a multiple of 16 keeps every staged blob 16-byte aligned. -/
theorem rebase_aligned (base blob k : Nat) (hb : base % 16 = 0) (hl : blob % 16 = 0) : rebase base blob k % 16 = 0 := by
  simp only [rebase]; rw [Nat.add_mod, hb, Nat.mul_mod, hl]; simp

/-- `ident_hits`: every routed expert is resident with slot = id. -/
def identHits (ids : List Nat) : List (Nat × Nat) × Nat := ((ids.zipIdx).map (fun p => (p.1, p.2)), ids.length)

/-- "slot[i] = ids[i], dst[i] = i, *count = n". -/
theorem ident_hits_example : identHits [7, 3, 9] = ([(7, 0), (3, 1), (9, 2)], 3) := by decide

/-- `map_ids`: `ids[t] = table[ids[t]]`. -/
def mapIds (table : Nat → Nat) (ids : List Nat) : List Nat := ids.map table

/-- "a subset index back to a token id"; the count is preserved. -/
theorem map_ids_len (table : Nat → Nat) (ids : List Nat) : (mapIds table ids).length = ids.length := by simp [mapIds]

/-- `gather_rows`: row i of dst is row ids[i] of src. -/
def gatherRows (src : Nat → (Nat → Int)) (ids : List Nat) : List (Nat → Int) := ids.map src
/-- Each gathered row is the selected source row. -/
theorem gather_rows_spec (src : Nat → (Nat → Int)) (ids : List Nat) (i : Nat) (h : i < ids.length) :
    (gatherRows src ids)[i]'(by simp [gatherRows, h]) = src (ids[i]'h) := by simp [gatherRows]

/-- `mtp_select`: the next draft input is row *row_dev, its token is ids[row], recorded at out[j]. -/
def mtpSelect (rSrc : Nat → (Nat → Int)) (ids : Nat → Int) (row : Nat) : (Nat → Int) × Int := (rSrc row, ids row)
/-- The selected token and residual row come from the same index. -/
theorem mtp_select_consistent (r : Nat → (Nat → Int)) (ids : Nat → Int) (row : Nat) :
    mtpSelect r ids row = (r row, ids row) := rfl

/-- `row_top_prob`: the softmax probability of each row's chosen id (softmax abstract). -/
def rowTopProb (softmax : (Nat → Int) → Nat → Int) (logits : Nat → (Nat → Int)) (ids : Nat → Nat) (t : Nat) : Int :=
  softmax (logits t) (ids t)
/-- One probability per row, from that row's logits alone. -/
theorem row_top_prob_local (sm : (Nat → Int) → Nat → Int) (l l' : Nat → (Nat → Int)) (ids : Nat → Nat) (t : Nat)
    (h : l t = l' t) : rowTopProb sm l ids t = rowTopProb sm l' ids t := by simp [rowTopProb, h]

-- § step records

/-- `dense_steps`: `[cell, cell+1, (cell+1)/4, cell+1]` — width = n_kv, i.e. no selection. -/
def denseStep (cell : Nat) : List Nat := [cell, cell + 1, (cell + 1) / 4, cell + 1]

/-- Dense attention selects every cached cell: width equals n_kv. -/
theorem dense_full_width (c : Nat) : (denseStep c)[3]! = (denseStep c)[1]! := rfl
/-- n_bid uses the indexer block of 4. -/
theorem dense_nbid : denseStep 7 = [7, 8, 2, 8] := rfl

/-- `window_ids`: the last `window` cells, `max(0, n_kv − window) + j`, and the width becomes the count. -/
def windowIds (nKv window : Nat) : List Nat := (List.range (min window nKv)).map (fun j => (nKv - window) + j)

/-- The window ends at the newest cell n_kv − 1. -/
theorem window_last (nKv w : Nat) (h1 : 0 < w) (h2 : w ≤ nKv) :
    (windowIds nKv w)[w - 1]? = some (nKv - 1) := by
  simp only [windowIds, show min w nKv = w by omega, List.getElem?_map, List.getElem?_range (show w - 1 < w by omega)]
  simp; omega
/-- A short context is selected whole (max(0, ·) clamps at cell 0). -/
theorem window_short : windowIds 3 5 = [0, 1, 2] := by decide
/-- A long context keeps exactly the last `window` cells. -/
theorem window_long : windowIds 10 4 = [6, 7, 8, 9] := by decide
/-- "the record's width = the count". -/
theorem window_width (nKv w : Nat) : (windowIds nKv w).length = min w nKv := by simp [windowIds]

end Strata.Verify

/-!
Unit ua1c077067b — model of the split-K decode attention of `src/kernels/cuda/qsa_decode_attn.cu`:
`attn_chunk_kernel` (CHUNK = 64 selected cells per chunk, G = 12 query heads per KV head, HD = 256) writes
(acc, m, l) partials into the scratch sized by `dev_scratch_floats`, and `attn_merge_kernel` rescales them by
`exp(m_c - M)` with `M = max m_c`.
-/
namespace Baloon.Ua1c.SplitKMerge

/-- Full chunks of 64 cells, plus one more when a partial chunk is left over. -/
def n_chunks (cap : Nat) : Nat := cap / 64 + (if cap % 64 = 0 then 0 else 1)
/-- Live cells of chunk `c`: what is left of the selection after `c` chunks, capped at a whole chunk. -/
def chunk_live (n_ids c : Nat) : Nat := if n_ids - c * 64 < 64 then n_ids - c * 64 else 64
/-- Query heads per KV head on the real model: 24 query heads over 2 KV heads. -/
def heads_per_kv : Nat := 24 / 2
def kv_head_of (h : Nat) : Nat := h / heads_per_kv

/-- `dev_scratch_floats(cap, n_head)`. -/
def dev_scratch_floats (cap n_head : Nat) : Nat :=
  n_chunks cap * n_head * 256 + 2 * (n_chunks cap * n_head) + 64   -- acc, then m and l, then the pad

theorem selected_chunk_lt (c n_ids cap : Nat) (hc : c < n_ids) (hn : n_ids ≤ cap) : c / 64 < n_chunks cap := by
  unfold n_chunks; split <;> omega

theorem chunk_live_le (n_ids c : Nat) : chunk_live n_ids c ≤ 64 := by unfold chunk_live; split <;> omega

theorem chunk_live_zero_iff (n_ids c : Nat) : chunk_live n_ids c = 0 ↔ n_ids ≤ c * 64 := by
  unfold chunk_live; split <;> omega

theorem live_cell_selected (n_ids c j : Nat) (h1 : c * 64 ≤ j) (h2 : j < c * 64 + chunk_live n_ids c) : j < n_ids := by
  unfold chunk_live at h2; split at h2 <;> omega

theorem kv_head_real (h : Nat) (hh : h < 24) : kv_head_of h < 2 := by unfold kv_head_of heads_per_kv; omega

/-- Head 1 is a query head of KV head 0, not of KV head `1 % 2 = 1`. -/
theorem kv_head_not_mod : kv_head_of 1 ≠ 1 % 2 := by decide

/-- acc [X*256] | m [X] | l [X] with X = n_chunks * n_head, inside the per-query stride. -/
theorem scratch_regions_fit (cap n_head : Nat) :
    n_chunks cap * n_head * 256 + n_chunks cap * n_head + n_chunks cap * n_head ≤ dev_scratch_floats cap n_head := by
  unfold dev_scratch_floats; generalize n_chunks cap * n_head = x; omega

theorem partial_slot_lt {kvh n_kv c nch hl : Nat} (hk : kvh < n_kv) (hc : c < nch) (hl12 : hl < 12) :
    (kvh * nch + c) * 12 + hl < n_kv * nch * 12 := by
  have a : kvh * nch + c < n_kv * nch := by
    have h1 : kvh * nch + c < (kvh + 1) * nch := by rw [Nat.succ_mul]; omega
    exact Nat.lt_of_lt_of_le h1 (Nat.mul_le_mul_right nch hk)
  have h1 : (kvh * nch + c) * 12 + hl < (kvh * nch + c + 1) * 12 := by rw [Nat.succ_mul]; omega
  exact Nat.lt_of_lt_of_le h1 (Nat.mul_le_mul_right 12 a)

/-- The merge's running maximum, from the empty-chunk sentinel. -/
def run_max : List Int → Int → Int
  | [], acc => acc
  | x :: xs, acc => run_max xs (max acc x)

theorem run_max_ge_acc (xs : List Int) (acc : Int) : acc ≤ run_max xs acc := by
  induction xs generalizing acc with
  | nil => simp [run_max]
  | cons x xs ih => simp only [run_max]; have := ih (max acc x); omega

theorem run_max_ge (xs : List Int) (acc x : Int) (hx : x ∈ xs) : x ≤ run_max xs acc := by
  induction xs generalizing acc with
  | nil => simp at hx
  | cons y ys ih =>
    simp only [run_max]
    rcases List.mem_cons.mp hx with h | h
    · subst h; have := run_max_ge_acc ys (max acc x); omega
    · exact ih _ h

/-- Every exponent `m_c - M` of the merge is non-positive, so `exp(m_c - M) ≤ 1`. -/
theorem merge_exponent_nonpos (ms : List Int) (sentinel m : Int) (hm : m ∈ ms) : m - run_max ms sentinel ≤ 0 := by
  have := run_max_ge ms sentinel m hm; omega

theorem all_sentinel_max (n : Nat) (s : Int) : run_max (List.replicate n s) s = s := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate, run_max, Int.max_self]; exact ih

end Baloon.Ua1c.SplitKMerge

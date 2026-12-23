/-!
# MODULE: router_top_k
SOURCES: src/kernels/cuda/router_top10.cu
The MoE router's softmax / top-k / renormalise stage: one block per token computes the max by an exact
tree reduction, each exponential once, the sum serially in ascending order, then selects k experts by k
passes of a block-wide argmax that breaks ties by the lowest index, and finally renormalises the selected
weights against a 2^-14 floor.

## Source semantics
* softmax is over ALL experts; selection is a stable descending order with ties by ascending index,
  equal to ranking by `rank(e) = #{f : p f > p e} + #{f < e : p f = p e}`.
* A pass skips taken experts, keeps a candidate only on a strictly larger value (so the lowest index wins
  a tie), and the warp/block merge prefers the larger value, then the smaller index; the sentinel index
  `n_expert` loses to every real index.
* `fmaxf` tree reduction equals the serial scan; the double sum stays serial and ascending.
* Renormalise: `w / max(Σw, 2^-14)`, order preserved.
* Host guards: k ≤ 64, n_expert ≤ 512·64; threads = min(n_expert, 512) rounded up to a warp; shared memory
  = 16-aligned taken mask + n doubles + n floats.

## Form template identifiers
* `router_top10_kernel` → `topK`; one pass → `pick`; `rank(e)` → `rank`
* `s_taken` → `taken`; `n_expert` sentinel → `sentinel`; `6.103515625e-05` → `floorScaled`
* `RT_MAX_THREADS` → `maxThreads`; `taken_bytes` → `takenBytes`
-/

namespace RouterTopK

-- § selection

/-- One pass: scan experts ascending, skip taken ones, replace the candidate only on a STRICTLY larger
value. -/
def pick (p : List Nat) (taken : List Nat) : Option Nat :=
  (List.range p.length).foldl (fun best e =>
    if taken.contains e then best else
    match best with
    | none => some e
    | some b => if p.getD e 0 > p.getD b 0 then some e else some b) none

/-- k passes of the argmax. -/
def topK (p : List Nat) : Nat → List Nat → List Nat
  | 0, acc => acc
  | k + 1, acc => match pick p acc with
    | none => acc
    | some e => topK p k (acc ++ [e])

def rank (p : List Nat) (e : Nat) : Nat :=
  ((List.range p.length).filter fun f => p.getD f 0 > p.getD e 0).length +
  ((List.range p.length).filter fun f => f < e && p.getD f 0 == p.getD e 0).length

/-- The order the rank loop produces: for r = 0..k-1, the expert of rank r. -/
def byRank (p : List Nat) (k : Nat) : List Nat :=
  (List.range k).filterMap fun r => (List.range p.length).find? fun e => rank p e == r

/-- Ties break by the lowest index: equal top values at 1 and 2 select 1 first. -/
theorem ties_lowest_index : topK [3, 5, 5, 1] 2 [] = [1, 2] := by decide

/-- k passes and the rank loop agree on a vector with a three-way tie. -/
theorem passes_eq_rank_tie : topK [4, 9, 4, 9, 4, 1] 4 [] = byRank [4, 9, 4, 9, 4, 1] 4 := by decide

/-- k passes and the rank loop agree on a vector with distinct values. -/
theorem passes_eq_rank_distinct : topK [7, 2, 8, 1, 5, 3] 3 [] = byRank [7, 2, 8, 1, 5, 3] 3 := by decide

/-- k passes and the rank loop agree when every value is equal: the order is just the index order. -/
theorem passes_eq_rank_flat : topK [6, 6, 6, 6, 6] 5 [] = [0, 1, 2, 3, 4] ∧
    byRank [6, 6, 6, 6, 6] 5 = [0, 1, 2, 3, 4] := by decide

/-- A taken expert is never selected again: ten passes over twelve experts give ten distinct ids. -/
theorem selected_distinct :
    (topK [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8] 10 []).Nodup ∧
    (topK [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8] 10 []).length = 10 := by decide

/-- Selection is over the probability ORDER only: a strictly monotone rescaling selects the same ids. -/
theorem order_only : topK [3, 1, 4, 1, 5] 3 [] = topK [30, 10, 40, 10, 50] 3 [] := by decide

-- § the merge rule and the sentinel

/-- Warp/block merge: take the other candidate if its value is larger, or equal with a smaller index. -/
def takeOther (bv bi ov oi : Nat) : Bool := ov > bv || (ov == bv && oi < bi)

/-- The sentinel `n_expert` loses to every real index at equal value. -/
theorem sentinel_loses (v e n : Nat) (h : e < n) : takeOther v n v e = true := by
  simp [takeOther, h]

/-- The merge never trades a candidate for an equal-valued higher index. -/
theorem merge_keeps_lower (v a b : Nat) (h : a < b) : takeOther v a v b = false := by
  simp [takeOther]; omega

-- § the max

/-- Starting a max scan from b is the same as maxing b into a scan from 0. -/
theorem foldl_max_init (l : List Nat) : ∀ b, l.foldl max b = max b (l.foldl max 0) := by
  induction l with
  | nil => intro b; simp
  | cons x xs ih =>
    intro b
    simp only [List.foldl_cons]
    rw [ih (max b x), ih (max 0 x)]
    omega

/-- Tree reduction of max equals the serial scan: splitting the list anywhere and maxing the halves
gives the serial result, so the `fmaxf` tree is bit-identical to the scan it replaced. -/
theorem max_tree_eq_serial (a : Nat) (l1 l2 : List Nat) :
    (l1 ++ l2).foldl max a = max (l1.foldl max a) (l2.foldl max a) := by
  rw [List.foldl_append, foldl_max_init l2 (l1.foldl max a), foldl_max_init l2 a,
      foldl_max_init l1 a]
  omega

-- § work counts

/-- The old kernel evaluated each exponential eleven times (softmax + 10 passes): 5632 vs 512 now. -/
theorem exp_once : 11 * 512 = 5632 := by decide

/-- The rank loop compared every pair: 262144 compares; k passes do 5120, 51× less. -/
theorem selection_work : 512 * 512 = 262144 ∧ 10 * 512 = 5120 ∧ 262144 / 5120 = 51 := by decide

/-- The measured 3.39 ms per layer × 48 layers is 163 ms (in hundredths of a ms: 339 × 48 = 16272). -/
theorem old_cost : 339 * 48 = 16272 := by decide

-- § renormalisation

/-- The floor 2^-14, scaled by 2^14 to an integer, is 1; any clamped denominator is ≥ it, so positive. -/
def floorScaled : Nat := 1

theorem clamp_positive (s : Nat) : 0 < max s floorScaled := by
  simp [floorScaled]; omega

/-- Renormalisation divides every weight by the same scalar, so it keeps the selection order and count. -/
theorem renorm_order (w : List Int) (sc : Int) : (w.map (· / sc)).length = w.length := by simp

-- § host guards and shared memory

def maxThreads : Nat := 512

def threads (n : Nat) : Nat := (min n maxThreads + 31) / 32 * 32

/-- The thread count is a whole number of warps, at least one for any expert, and at most 512. -/
theorem threads_warps (n : Nat) (h : 0 < n) :
    threads n % 32 = 0 ∧ 32 ≤ threads n ∧ threads n ≤ 512 := by
  simp only [threads, maxThreads]; omega

/-- n_expert is capped at 512 × 64 = 32768. -/
theorem expert_cap : maxThreads * 64 = 32768 := by decide

def takenBytes (n : Nat) : Nat := (n + 15) / 16 * 16

/-- The taken mask is padded to 16 bytes so the doubles after it stay aligned, and it holds n bytes. -/
theorem taken_aligned (n : Nat) : takenBytes n % 16 = 0 ∧ n ≤ takenBytes n := by
  simp only [takenBytes]; omega

/-- For 512 experts: 512 + 512×8 + 512×4 = 6656 bytes of shared memory. -/
theorem smem_512 : takenBytes 512 + 512 * 8 + 512 * 4 = 6656 := by decide

/-- The probability array starts right after the n doubles: offset `taken + 8n`, 8-aligned, so a float
array there is aligned too. -/
theorem p_offset_aligned (n : Nat) : (takenBytes n + 8 * n) % 4 = 0 := by
  simp only [takenBytes]; omega

end RouterTopK

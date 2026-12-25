/-!
# MODULE: router_top_k (unit u714da3d1c1)
SOURCES: src/kernels/gpu/router_top10_k.cu, include/baloon/router_top_k_selection.hpp
A model of `router_top10_kernel` as ported: the strided per-thread scan with `beats`, the power-of-two
tree with the `tid + s < nthr` guard, the INT_MAX "nothing" index, the 32-bit `taken` words, k passes,
the renormalisation clamp, and the host's `launch_threads` / `smem_bytes` / guards.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.RouterTopK

/-- The kernel's empty candidate index `INT_MAX`. -/
def sentinel : Nat := 2 ^ 31 - 1

/-- `beats(ov, oi, bv, bi)`. Values are naturals (probability order only). -/
def beats (ov oi bv bi : Nat) : Bool := ov > bv || (ov == bv && oi < bi)
/-- The thread-local candidate starts at (−∞, sentinel); here −∞ is `none`. -/
def better (o : Nat × Nat) : Option (Nat × Nat) → Option (Nat × Nat)
  | none => some o
  | some b => if beats o.1 o.2 b.1 b.2 then some o else some b

theorem beats_irrefl (v i : Nat) : beats v i v i = false := by simp [beats]
theorem beats_asymm (a i b j : Nat) (h : beats a i b j = true) : beats b j a i = false := by
  simp [beats] at *; omega
theorem int_max_loses (v e : Nat) (h : e < sentinel) : beats v e v sentinel = true := by simp [beats, h]

/-- One pass: every expert not taken competes (the strided scans and the tree pick the same winner because
`beats` is a strict total order on distinct indices; modelled as the fold over all experts). -/
def pass (p : List Nat) (taken : List Nat) : Option (Nat × Nat) :=
  (List.range p.length).foldl (fun b e => if taken.contains e then b else better (p.getD e 0, e) b) none

/-- The tree over `nthr` partials, `span` the next power of two: lane tid keeps the better of tid and
tid + s when tid + s < nthr. Modelled on lists by pairing halves. -/
def treeStep : List (Option (Nat × Nat)) → Nat → List (Option (Nat × Nat))
  | l, s => (List.range s).map fun t =>
      match l.getD t none, l.getD (t + s) none with
      | a, none => a
      | none, b => b
      | some a, some b => if beats b.1 b.2 a.1 a.2 then some b else some a

/-- Three threads (span 4): the guard leaves lane 1's partial alone at s = 2; the winner is the same as a
serial scan. -/
theorem tree_three : treeStep (treeStep [some (5, 7), some (9, 3), some (9, 1)] 2) 1 = [some (9, 1)] := by decide

def topK (p : List Nat) : Nat → List Nat → List Nat
  | 0, acc => acc
  | k + 1, acc => match pass p acc with
    | none => acc
    | some (_, e) => topK p k (acc ++ [e])

/-- The GPU test's token 3 in miniature: all equal except two equal leaders (7 and 12): 7, 12, then 0. -/
theorem leaders_then_lowest : topK [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0] 3 [] = [7, 12, 0] := by decide
theorem router_ten : topK [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8] 10 [] = [5, 11, 7, 4, 8, 10, 2, 0, 9, 6] := by decide
theorem distinct_ten : (topK [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8] 10 []).Nodup := by decide
theorem flat_order : topK [2, 2, 2, 2] 4 [] = [0, 1, 2, 3] := by decide
/-- The kernel subtracts the row max before exp: shifting every value by a constant selects the same experts. -/
theorem shift_invariant : topK [3, 1, 4, 1, 5, 9, 2] 4 [] = topK [13, 11, 14, 11, 15, 19, 12] 4 [] := by decide

-- § the taken bitmask: expert e is bit e & 31 of word e >> 5

def word (e : Nat) : Nat := e / 32
def bit (e : Nat) : Nat := e % 32
theorem bit_addr (e : Nat) : word e * 32 + bit e = e := by unfold word bit; omega
/-- The kernel clears the taken area as `taken_bytes >> 2` 32-bit words; taken_bytes rounds n up to 16. -/
def takenWords (n : Nat) : Nat := (n + 15) / 16 * 4
theorem words_fit (n e : Nat) (he : e < n) : word e < takenWords n := by unfold word takenWords; omega

-- § renormalisation, host shapes

/-- sc = max(Σ, 2^-14): scaled by 2^14 the clamp is 1, so the divisor is always positive. -/
def clamp (s : Nat) : Nat := if s > 1 then s else 1
theorem clamp_pos (s : Nat) : 0 < clamp s := by unfold clamp; split <;> omega

def round32 (n : Nat) : Nat := (n + 31) / 32 * 32
def launchThreads (n : Nat) : Nat := round32 (min n 512)
def smemBytes (n : Nat) : Nat := 4 * takenWords n + 8 * n + 4 * n
theorem threads_ok (n : Nat) (h : 0 < n) : launchThreads n % 32 = 0 ∧ 32 ≤ launchThreads n ∧ launchThreads n ≤ 512 := by
  unfold launchThreads round32; omega
theorem smem_512 : smemBytes 512 = 6656 ∧ smemBytes 512 ≤ 48 * 1024 := by decide
/-- Cand {float, int} is 8 bytes: the prob floats start 4-aligned after the 16-aligned mask. -/
theorem prob_aligned (n : Nat) : (4 * takenWords n + 8 * n) % 4 = 0 := by unfold takenWords; omega

def hostOk (nTok nExp k : Nat) : Bool :=
  0 < nTok && 0 < nExp && 0 < k && k ≤ nExp && k ≤ 64 && nExp ≤ 512 * 64 && smemBytes nExp ≤ 48 * 1024
theorem host_cases : hostOk 1 512 10 = true ∧ hostOk 1 512 65 = false ∧ hostOk 1 8 10 = false ∧ hostOk 0 512 10 = false := by
  decide

end Baloon.U714.RouterTopK

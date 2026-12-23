/-!
# MODULE: router_top10_softmax
SOURCES: src/kernels/cuda/router_top10.cu
The MoE router's softmax / top-k / renormalize: one block per token computes the max by a tree of `fmaxf`,
the exponentials once each, the double sum serially in ascending order, the probabilities once, then `k`
passes of a block-wide argmax over the untaken experts (ties to the lowest index), and finally renormalizes
with ggml's `2^-14` lower clamp.  This module proves that the argmax reduction implements the stable
descending order (lex order on (prob desc, index asc)), that the rank characterization it replaced is a strict
injective ranking, that successive passes pick strictly worse experts, the clamp facts, the shared-memory
layout and launch geometry, and the cost arithmetic quoted in the comments.

## Source semantics
* `p = softmax(logits)` over ALL experts; `ids = stable argsort(-p)[:k]`; `w = p[ids]`;
  `s = max(Σ w, 2^-14)`; return `ids, w / s`.
* Max: a tree of `fmaxf` is exact and order-independent.
* Selection: a candidate `(v, i)` replaces `(bv, bi)` iff `v > bv ∨ (v = bv ∧ i < bi)`; the sentinel
  `(-inf, n_expert)` loses to every real expert; the serial strict-`>` ascending scan keeps the lowest index.
* `rank(e) = #{f : p f > p e} + #{f < e : p f = p e}` is the same order.
* Shared memory: taken mask (rounded up to 16 bytes), then `n` doubles, then `n` floats.
* Launch: `min(n, 512)` threads rounded up to a whole warp.

## Form template identifiers
candidate → `(val, idx)`, comparison → `better`, reduction step → `combine`, rank → `rank`,
best-of-set → `IsBest`, clamp → `clampLow`, taken bytes → `takenBytes`, thread count → `threadsFor`.
-/

namespace Strata.Router

set_option linter.unusedSimpArgs false

-- § the order

/-- A candidate: probability key and expert index. -/
structure Cand where
  val : Int
  idx : Nat
deriving DecidableEq

/-- Stable descending order: larger value first, ties by smaller index. -/
def better (a b : Cand) : Prop := a.val > b.val ∨ (a.val = b.val ∧ a.idx < b.idx)

instance (a b : Cand) : Decidable (better a b) := by unfold better; infer_instance

/-- The order is irreflexive. -/
theorem better_irrefl (a : Cand) : ¬ better a a := by unfold better; omega

/-- The order is transitive. -/
theorem better_trans (a b c : Cand) (h1 : better a b) (h2 : better b c) : better a c := by
  unfold better at *; omega

/-- Distinct experts are always comparable: the order is total on distinct indices. -/
theorem better_total (a b : Cand) (h : a.idx ≠ b.idx) : better a b ∨ better b a := by
  unfold better; omega

/-- The warp/block reduction step: take the other candidate iff it is better. -/
def combine (b o : Cand) : Cand := if o.val > b.val ∨ (o.val = b.val ∧ o.idx < b.idx) then o else b

/-- The step returns one of its inputs. -/
theorem combine_mem (b o : Cand) : combine b o = b ∨ combine b o = o := by
  unfold combine; split <;> simp

/-- The step's result is at least as good as both inputs. -/
theorem combine_best (b o : Cand) : (combine b o = b ∨ better (combine b o) b) ∧
    (combine b o = o ∨ better (combine b o) o) := by
  unfold combine
  by_cases hc : o.val > b.val ∨ (o.val = b.val ∧ o.idx < b.idx)
  · rw [if_pos hc]; exact ⟨Or.inr hc, Or.inl rfl⟩
  · rw [if_neg hc]; refine ⟨Or.inl rfl, ?_⟩
    unfold better
    rcases b with ⟨bv, bi⟩; rcases o with ⟨ov, oi⟩
    simp only [Cand.mk.injEq] at *
    omega

/-- For distinct experts the step is commutative, so the shuffle pattern does not matter. -/
theorem combine_comm (a b : Cand) (h : a.idx ≠ b.idx) : combine a b = combine b a := by
  unfold combine; split <;> split <;> first | rfl | (cases a; cases b; simp_all; omega)

/-- The step is associative on distinct experts, so any reduction tree yields the same winner. -/
theorem combine_assoc (a b c : Cand) (hab : a.idx ≠ b.idx) (hbc : b.idx ≠ c.idx) (hac : a.idx ≠ c.idx) :
    combine (combine a b) c = combine a (combine b c) := by
  unfold combine
  by_cases h1 : b.val > a.val ∨ (b.val = a.val ∧ b.idx < a.idx) <;>
  by_cases h2 : c.val > b.val ∨ (c.val = b.val ∧ c.idx < b.idx) <;>
  simp only [h1, h2, if_true, if_false] <;>
  (repeat' split) <;> first | rfl | (exfalso; omega) | (cases a; cases b; cases c; simp_all; omega)

/-- The sentinel `(-inf, n_expert)` loses to every real expert (`idx < n_expert`, `val ≥ -inf`). -/
theorem sentinel_loses (bot : Int) (n : Nat) (e : Cand) (hv : bot ≤ e.val) (hi : e.idx < n) :
    better e ⟨bot, n⟩ := by unfold better; simp; omega

/-- The serial scan keeps the incumbent on ties (`if (pe > bv)`); when the incoming index is larger than the
incumbent's (ascending scan) this is exactly the reduction step: the LOWEST index wins a tie. -/
theorem scan_step_eq_combine (b o : Cand) (hasc : b.idx < o.idx) :
    (if o.val > b.val then o else b) = combine b o := by
  unfold combine; split <;> split <;> first | rfl | omega

-- § rank

/-- `#{ j < n | p j }`. -/
def cnt (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => cnt p n + (if p n then 1 else 0)

/-- A pointwise weaker predicate counts no more. -/
theorem cnt_le_of_imp (p q : Nat → Bool) (h : ∀ j, p j = true → q j = true) (n : Nat) : cnt p n ≤ cnt q n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    simp only [cnt]
    have := h n
    cases hp : p n <;> cases hq : q n <;> simp_all <;> omega

/-- ...and strictly less if some `j < n` satisfies `q` but not `p`. -/
theorem cnt_lt_of_imp (p q : Nat → Bool) (h : ∀ j, p j = true → q j = true) (j n : Nat) (hj : j < n)
    (hq : q j = true) (hp : p j = false) : cnt p n < cnt q n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [cnt]
    rcases Nat.lt_or_ge j n with h' | h'
    · have := ih h'
      have := h n
      cases hpn : p n <;> cases hqn : q n <;> simp_all <;> omega
    · have : j = n := by omega
      subst this
      have := cnt_le_of_imp p q h j
      simp [hq, hp]; omega

/-- The always-true predicate counts every index. -/
theorem cnt_true (n : Nat) : cnt (fun _ => true) n = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [cnt, ih]

variable (prob : Nat → Int) (n : Nat)

/-- The candidate of expert `e`. -/
def cand (e : Nat) : Cand := ⟨prob e, e⟩

/-- `rank(e) = #{f : p f > p e} + #{f < e : p f = p e}`, i.e. the number of experts better than `e`. -/
def rank (e : Nat) : Nat := cnt (fun f => decide (better (cand prob f) (cand prob e))) n

/-- A better expert has a strictly smaller rank. -/
theorem rank_lt_of_better (e f : Nat) (hf : f < n) (h : better (cand prob f) (cand prob e)) :
    rank prob n f < rank prob n e := by
  unfold rank
  exact cnt_lt_of_imp _ _ (fun g hg => by simp at hg ⊢; exact better_trans _ _ _ hg h) f n hf
    (by simpa using h) (by simpa using better_irrefl (cand prob f))

/-- THE RANK IS INJECTIVE: distinct experts get distinct ranks, so "rank < k" is a stable top-k. -/
theorem rank_injective (e f : Nat) (he : e < n) (hf : f < n) (hne : e ≠ f) : rank prob n e ≠ rank prob n f := by
  rcases better_total (cand prob e) (cand prob f) (by simpa [cand] using hne) with h | h
  · have := rank_lt_of_better prob n f e he h; omega
  · have := rank_lt_of_better prob n e f hf h; omega

/-- Ranks are below `n`. -/
theorem rank_lt (e : Nat) (he : e < n) : rank prob n e < n := by
  unfold rank
  have : cnt (fun f => decide (better (cand prob f) (cand prob e))) n < cnt (fun _ => true) n :=
    cnt_lt_of_imp _ _ (fun _ _ => rfl) e n he rfl (by simpa using better_irrefl (cand prob e))
  rw [cnt_true] at this; exact this

-- § the k passes

/-- `m` is the winner of a pass over the untaken set `S`. -/
def IsBest (S : Nat → Prop) (m : Nat) : Prop :=
  S m ∧ ∀ x, S x → x ≠ m → better (cand prob m) (cand prob x)

/-- SUCCESSIVE PASSES PICK STRICTLY WORSE EXPERTS: the next pass runs over `S \ {m}`, and its winner is
beaten by `m`.  So the emitted ids are in stable descending order. -/
theorem next_pass_worse (S : Nat → Prop) (m m' : Nat) (h : IsBest prob S m)
    (h' : IsBest prob (fun x => S x ∧ x ≠ m) m') : better (cand prob m) (cand prob m') :=
  h.2 m' h'.1.1 h'.1.2

/-- A pass never re-picks a taken expert. -/
theorem pass_untaken (S : Nat → Prop) (m m' : Nat) (h' : IsBest prob (fun x => S x ∧ x ≠ m) m') : m' ≠ m :=
  h'.1.2

/-- The winner of a pass is unique. -/
theorem best_unique (S : Nat → Prop) (m1 m2 : Nat) (h1 : IsBest prob S m1) (h2 : IsBest prob S m2) : m1 = m2 := by
  apply Classical.byContradiction; intro hne
  have a := h1.2 m2 h2.1 (Ne.symm hne)
  have b := h2.2 m1 h1.1 hne
  exact better_irrefl _ (better_trans _ _ _ a b)

-- § max and renormalization

/-- `fmaxf` is associative: a tree of maxima equals the serial scan. -/
theorem max_tree (a b c : Int) : max (max a b) c = max a (max b c) := Int.max_assoc a b c

/-- `fmaxf` is commutative: lane order does not matter. -/
theorem max_comm (a b : Int) : max a b = max b a := Int.max_comm a b

/-- ggml's lower clamp `max(s, 2^-14)` (in fixed point with floor `fl`). -/
def clampLow (fl s : Int) : Int := max s fl

/-- The clamped sum is at least the floor, so the division is safe. -/
theorem clampLow_ge (fl s : Int) : fl ≤ clampLow fl s := by unfold clampLow; omega

/-- The clamp is inactive for any ordinary sum. -/
theorem clampLow_id (fl s : Int) (h : fl ≤ s) : clampLow fl s = s := by unfold clampLow; omega

/-- The renormalized weights sum to at most 1: `Σ w ≤ max(Σ w, floor)`. -/
theorem renorm_le_one (fl s : Int) : s ≤ clampLow fl s := by unfold clampLow; omega

/-- `2^-14 = 6.103515625e-05`: `2^14 = 16384` and `16384 × 6103515625 = 10^14`. -/
theorem clamp_constant : 2 ^ 14 * 6103515625 = 10 ^ 14 := by decide

-- § shared memory and launch

/-- The taken mask rounded up to 16 bytes. -/
def takenBytes (n : Nat) : Nat := (n + 15) / 16 * 16

/-- The mask fits, is 16-aligned, and wastes less than 16 bytes, so the doubles after it are aligned. -/
theorem takenBytes_spec (n : Nat) : n ≤ takenBytes n ∧ takenBytes n % 16 = 0 ∧ takenBytes n < n + 16 := by
  unfold takenBytes; omega

/-- The float array after `n` doubles is 4-aligned. -/
theorem float_array_aligned (n : Nat) : (takenBytes n + n * 8) % 4 = 0 := by unfold takenBytes; omega

/-- The block size: `min(n, 512)` rounded up to a whole warp. -/
def threadsFor (n : Nat) : Nat := (min n 512 + 31) / 32 * 32

/-- At least one full warp for the reductions, at most 512, always whole warps. -/
theorem threadsFor_spec (n : Nat) (hn : 1 ≤ n) :
    32 ≤ threadsFor n ∧ threadsFor n ≤ 512 ∧ threadsFor n % 32 = 0 := by unfold threadsFor; omega

/-- The strided loop `e = tid + j*nt` visits each expert once: `e = e % nt + (e / nt) * nt`. -/
theorem strided_cover (e nt : Nat) (h : 0 < nt) : e % nt < nt ∧ e % nt + e / nt * nt = e := by
  refine ⟨Nat.mod_lt _ h, ?_⟩; have := Nat.div_add_mod e nt; rw [Nat.mul_comm] at this; omega

/-- Host limits: `k ≤ 64` and `n_expert ≤ 512 × 64`. -/
theorem host_limit_value : 512 * 64 = 32768 := by decide

-- § the cost arithmetic in the comments

/-- 3.387 ms × 48 layers = 162.576 ms, which is 56% of a 289 ms token. -/
theorem cost_share : 3387 * 48 = 162576 ∧ 162576 * 100 / 289000 = 56 := by decide

/-- The rank loop did `512 × 512 = 262,144` compares; `10` passes do `5,120`, 51× less. -/
theorem compare_counts : 512 * 512 = 262144 ∧ 10 * 512 = 5120 ∧ 262144 / 5120 = 51 := by decide

/-- The old kernel computed the exponentials eleven times: `11 × 512 = 5,632` serial calls. -/
theorem exp_calls : 11 * 512 = 5632 := by decide

end Strata.Router

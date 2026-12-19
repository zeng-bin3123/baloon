/-!
# MODULE: bf16_gemv_dispatch
SOURCES: src/kernels/cuda/bf16_gemv.cu
BF16 GEMV: naive/warp/split kernels, host dispatchers, dispatch correctness.
-/

-- Unit ub7edb4cd1f: Bf16GemvDispatch formal model
namespace Ref.Bf16GemvDispatch

-- § exact sums

def rsum (f : Nat → Int) (n : Nat) : Int :=
  match n with
  | 0 => 0
  | n + 1 => rsum f n + f n

@[simp] theorem rsum_zero (f : Nat → Int) : rsum f 0 = 0 := by rfl

theorem rsum_succ (f : Nat → Int) (n : Nat) : rsum f (n + 1) = rsum f n + f n := by rfl

theorem rsum_congr {f g : Nat → Int} {n : Nat} (h : ∀ i, i < n → f i = g i) :
    rsum f n = rsum g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [rsum_succ]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem rsum_zero_fn (n : Nat) : rsum (fun _ => (0 : Int)) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [rsum_succ, ih]; ring

theorem rsum_add (f g : Nat → Int) (n : Nat) :
    rsum (fun i => f i + g i) n = rsum f n + rsum g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [rsum_succ, ih]; ring

theorem rsum_split (f : Nat → Int) (m n : Nat) :
    rsum f (m + n) = rsum f m + rsum (fun i => f (m + i)) n := by
  induction n with
  | zero => simp [rsum_succ]
  | succ n ih => rw [← Nat.add_assoc, rsum_succ, ih, rsum_succ]; ring

theorem rsum_indicator (c : Nat) (a : Int) (k : Nat) :
    rsum (fun s => if c = s then a else 0) k = if c < k then a else 0 := by
  induction k with
  | zero => simp [rsum]
  | succ k ih =>
    rw [rsum_succ, ih]
    by_cases h1 : c < k
    · have hlt : c < k + 1 := Nat.lt_succ_of_lt h1
      have hne : c ≠ k := Nat.ne_of_lt h1
      simp [h1, hlt, hne]
    · by_cases h3 : c = k
      · subst h3; simp
      · have hlt : ¬ c < k + 1 := by omega
        simp [h1, h3, hlt]

-- § strided lanes

/-- Lane partial sum: indices i < n with i % k = s. -/
def ssum (f : Nat → Int) (s k n : Nat) : Int :=
  let g : Nat → Int := fun i => if i % k = s then f i else 0
  rsum g n

theorem ssum_succ (f : Nat → Int) (s k n : Nat) :
    ssum f s k (n + 1) = ssum f s k n + (if n % k = s then f n else 0) := by rfl

theorem strided_partition (f : Nat → Int) (k n : Nat) (hk : 0 < k) :
    rsum (fun s => ssum f s k n) k = rsum f n := by
  induction n with
  | zero => exact rsum_zero_fn k
  | succ n ih =>
    conv_lhs => arg 1; ext s; rw [ssum_succ]
    rw [rsum_add, ih, rsum_indicator, rsum_succ]
    simp [Nat.mod_lt n hk]

-- § shared-memory tree

/-- One tree step: threads t < off add their partner. -/
def treeStep (a : Nat → Int) (off : Nat) : Nat → Int :=
  let step := fun t => if t < off then a t + a (t + off) else a t
  step

def treeReduce (k : Nat) (a : Nat → Int) : Int :=
  match k with
  | 0 => a 0
  | k + 1 => treeReduce k (treeStep a (2 ^ k))

theorem treeStep_sum (a : Nat → Int) (off : Nat) :
    rsum (treeStep a off) off = rsum a (off + off) := by
  conv_rhs => rw [rsum_split]
  rw [← rsum_add]
  apply rsum_congr
  intro t ht
  simp [treeStep, ht, Nat.add_comm t off]

theorem treeReduce_eq (k : Nat) : ∀ a, treeReduce k a = rsum a (2 ^ k) := by
  induction k with
  | zero => intro a; show a 0 = 0 + a 0; linarith
  | succ k ih =>
    intro a
    simp only [treeReduce, ih, treeStep_sum, Nat.pow_succ, Nat.mul_two]

theorem tree_read_in_bounds (t off tpr : Nat) (ht : t < off) (hoff : 2 * off ≤ tpr) :
    t + off < tpr := by linarith

theorem split_kernel_exact (f : Nat → Int) (K n : Nat) :
    treeReduce K (fun s => ssum f s (2 ^ K) n) = rsum f n := by
  rw [treeReduce_eq]
  apply strided_partition
  exact Nat.two_pow_pos K

-- § dispatch

inductive Kernel where
  | naive
  | warp
  | split
  deriving DecidableEq, Repr

/-- bf16_gemv dispatch: warp for n_out ≥ 64, naive otherwise, none for empty. -/
def dispatch (nIn nOut : Int) : Option Kernel :=
  let empty := nIn ≤ 0 ∨ nOut ≤ 0
  if empty then none else if 64 ≤ nOut then some .warp else some .naive

/-- bf16_gemv_split dispatch: warp for tpr=32, error for invalid tpr, split otherwise. -/
def dispatchSplit (nIn nOut : Int) (tpr : Nat) : Option (Except String Kernel) :=
  if nIn ≤ 0 ∨ nOut ≤ 0 then none
  else if 32 = tpr then some (.ok .warp)
  else if tpr = 0 ∨ tpr &&& (tpr - 1) ≠ 0 then some (.error "threads_per_row must be a power of two")
  else some (.ok .split)

theorem dispatch_empty (nIn nOut : Int) (h : nIn ≤ 0 ∨ nOut ≤ 0) :
    dispatch nIn nOut = none := by
  simp only [dispatch, h, or_self, ite_true]

theorem dispatch_warp_iff (nIn nOut : Int) (hi : 0 < nIn) (ho : 0 < nOut) :
    dispatch nIn nOut = some .warp ↔ 64 ≤ nOut := by
  simp only [dispatch]
  have hne : ¬ (nIn ≤ 0 ∨ nOut ≤ 0) := by omega
  simp only [hne, ↓reduceIte]
  by_cases h : 64 ≤ nOut <;> simp [h]

theorem dispatch_naive_small (nIn nOut : Int) (hi : 0 < nIn) (ho : 0 < nOut) (hs : nOut < 64) :
    dispatch nIn nOut = some .naive := by
  simp only [dispatch]
  have hne : ¬ (nIn ≤ 0 ∨ nOut ≤ 0) := by omega
  simp [hne, show ¬ (64 ≤ nOut) by omega]

theorem pow2_passes (k : Nat) : (2 ^ k) &&& (2 ^ k - 1) = 0 := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  exact Nat.mod_self _

theorem dispatchSplit_examples :
    dispatchSplit 640 48 32 = some (.ok .warp) ∧
    (∃ m, dispatchSplit 640 48 48 = some (.error m)) ∧
    (∃ m, dispatchSplit 640 48 0 = some (.error m)) ∧
    dispatchSplit 640 48 64 = some (.ok .split) := by
  exact ⟨by rfl, ⟨_, by rfl⟩, ⟨_, by rfl⟩, by rfl⟩

theorem dispatchSplit_accepts_2048 : dispatchSplit 640 48 2048 = some (.ok .split) := by rfl

-- § grids and index maps

@[inline] def warpGrid (nOut : Nat) : Nat := (nOut + 7) / 8
@[inline] def naiveGrid (nOut : Nat) : Nat := (nOut + 255) / 256
@[inline] def warpRow (blk tid : Nat) : Nat := blk * 8 + tid / 32

theorem warpGrid_covers (nOut : Nat) : nOut ≤ warpGrid nOut * 8 := by
  simp only [warpGrid]; omega

theorem naiveGrid_covers (nOut : Nat) : nOut ≤ naiveGrid nOut * 256 := by
  simp only [naiveGrid]; omega

theorem warpRow_surj (nOut o : Nat) (ho : o < nOut) :
    ∃ blk tid, blk < warpGrid nOut ∧ tid < 256 ∧ tid % 32 = 0 ∧ warpRow blk tid = o := by
  use o / 8, (o % 8) * 32
  exact ⟨by simp only [warpGrid]; omega, by omega, by omega, by simp only [warpRow]; omega⟩

theorem warpRow_inj (b1 t1 b2 t2 : Nat) (h1 : t1 < 256) (h2 : t2 < 256)
    (h : warpRow b1 t1 = warpRow b2 t2) : b1 = b2 ∧ t1 / 32 = t2 / 32 := by
  simp only [warpRow] at h; omega

theorem warpGrid_threshold : warpGrid 64 = 8 ∧ warpGrid 128 = 16 :=
  ⟨rfl, rfl⟩

theorem warp_lanes_consecutive (rowBase it lane : Nat) :
    (rowBase + it * 32 + (lane + 1)) = (rowBase + it * 32 + lane) + 1 :=
  (Nat.add_assoc (rowBase + it * 32) lane 1).symm

end Ref.Bf16GemvDispatch

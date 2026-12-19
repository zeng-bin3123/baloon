/-!
# ElementwiseGlueKernels — safety invariants of the CUDA elementwise glue layer
-/
namespace Baloon.ElemGlue

-- § launch geometry

/-- Number of blocks for n elements at 256 threads per block. -/
def launchBlocks (n : Nat) : Nat := (n + 256 - 1) / 256

/-- The launch covers all elements. -/
theorem launch_covers (n : Nat) : n ≤ launchBlocks n * 256 ∧ launchBlocks n * 256 < n + 256 := by
  unfold launchBlocks; omega

-- § embedding code extraction

/-- Extract a code of width bw bits at position pos. -/
def extractCode (byteVal bw pos : Nat) : Nat :=
  (byteVal / (2 ^ (pos * bw))) % (2 ^ bw)

/-- Codes fit in bw bits. -/
theorem extractCode_range (v bw p : Nat) : extractCode v bw p < 2 ^ bw :=
  Nat.mod_lt _ (Nat.two_pow_pos _)

/-- Affine dequantization. -/
def affine (code bias scale off : Int) : Int := (code + bias) * scale + off

/-- Zero offset simplifies. -/
theorem affine_zero (c b s : Int) : affine c b s 0 = (c + b) * s := by simp [affine]

-- § warp-per-row RMS norm

/-- Row index for block b, warp w (4 warps per block). -/
def normRow (b w : Nat) : Nat := b * 4 + w

/-- Norm grid size. -/
def normBlocks (rows : Nat) : Nat := (rows + 4 - 1) / 4

/-- Every row has a covering warp. -/
theorem norm_coverage {r rows : Nat} (h : r < rows) :
    ∃ b w, b < normBlocks rows ∧ w < 4 ∧ normRow b w = r := by
  refine ⟨r / 4, r % 4, ?_, Nat.mod_lt _ (by omega), ?_⟩
  · unfold normBlocks; omega
  · unfold normRow; omega

/-- Guarded writes stay in bounds. -/
theorem norm_write_safe {r c rows cols : Nat} (hr : r < rows) (hc : c < cols) :
    r * cols + c < rows * cols := by nlinarith

/-- QSA bug: warp 3 on a 2-row call exceeds the buffer. -/
theorem qsa_bug (cols : Nat) (hc : 0 < cols) : 3 * cols ≥ 2 * cols := by omega

-- § grid-stride copy

/-- Copy caps at 64 blocks. -/
theorem copy_cap (nf : Nat) : min ((nf + 255) / 256) 64 ≤ 64 := Nat.min_le_right _ _

/-- A float4 view requires element count divisible by 4. -/
theorem float4_div {n : Nat} (h4 : 4 ∣ n) : n / 4 * 4 = n := Nat.div_mul_cancel h4

-- § doorbell protocol

/-- The correct ring: increment mod 2^32. -/
def ringOp (s : Nat) : Nat := s.succ % (2 ^ 32)

/-- A frozen literal captured at graph time. -/
def frozenOp (captured : Nat) (_ : Nat) : Nat := captured

/-- Iterated state transition. -/
def iterF (f : Nat → Nat) : Nat → Nat → Nat
  | 0, s => s
  | n + 1, s => f (iterF f n s)

/-- After k correct rings, counter is (s+k) mod 2^32. -/
theorem ring_iter (k s : Nat) (hs : s < 2 ^ 32) :
    iterF ringOp k s = (s + k) % 2 ^ 32 := by
  induction k with
  | zero => simp [iterF]; omega
  | succ n ih => simp only [iterF, ih, ringOp, Nat.succ_eq_add_one]; omega

/-- A frozen ring gets stuck. -/
theorem frozen_stuck (c k s : Nat) : iterF (frozenOp c) (k + 1) s = c := by
  simp [iterF, frozenOp]

/-- Wait releases iff flag equals seq. -/
theorem wait_iff (flag seq : Nat) : (flag == seq) = true ↔ flag = seq := by simp [beq_iff_eq]

/-- Add then scale distributes. -/
theorem distrib (x y s : Int) : (x + y) * s = x * s + y * s := by ring

end Baloon.ElemGlue

/-! S2 canonical dequant model — src/kernels/cuda/dequant_s2.cu. -/

namespace Baloon.S2CanonicalDequant

-- § the plane convention: 2-bit codes packed four per byte, LSB-first.

/-- Global element `idx`: byte `idx/4`, bits `(idx%4)*2`, two bits wide. -/
def planeCode (mem : Nat → Nat) (idx : Nat) : Nat :=
  (mem (idx / 4) >>> (idx % 4 * 2)) &&& 3

/-- Kernel thread for block `blk`, element `elem` reads codes at byte `blk*16 + elem/4`. -/
def kernelCode (mem : Nat → Nat) (blk elem : Nat) : Nat :=
  (mem (blk * 16 + elem / 4) >>> (elem % 4 * 2)) &&& 3

theorem extract2 (x s : Nat) : (x >>> s) &&& 3 = x / 2 ^ s % 4 := by
  rw [Nat.shiftRight_eq_div_pow, show (3:Nat) = 2^2 - 1 from by norm_num,
      Nat.and_two_pow_sub_one_eq_mod, show (2:Nat)^2 = 4 from by norm_num]

theorem planeCode_lt (mem : Nat → Nat) (idx : Nat) : planeCode mem idx < 4 := by
  unfold planeCode; rw [extract2]; exact Nat.mod_lt _ (by norm_num)

/-- Block `blk`, element `elem` reads global element `blk*64 + elem`. -/
theorem kernel_reads_plane (mem : Nat → Nat) (blk elem : Nat) :
    kernelCode mem blk elem = planeCode mem (blk * 64 + elem) := by
  unfold kernelCode planeCode
  have h1 : (blk * 64 + elem) / 4 = blk * 16 + elem / 4 := by omega
  have h2 : (blk * 64 + elem) % 4 = elem % 4 := by omega
  rw [h1, h2]

theorem out_index_inj (b1 j1 b2 j2 : Nat) (h1 : j1 < 64) (h2 : j2 < 64)
    (h : b1 * 64 + j1 = b2 * 64 + j2) : b1 = b2 ∧ j1 = j2 :=
  ⟨by omega, by omega⟩

theorem block_bytes (b j : Nat) (hj : j < 64) :
    b * 16 ≤ b * 16 + j / 4 ∧ b * 16 + j / 4 < (b + 1) * 16 :=
  ⟨by omega, by omega⟩

-- § decoding: (code - 1) * scale, bias applied in the integer domain.

/-- Decoded value: scale multiplied by (code − 1). -/
def decode (code : Nat) (scale : Int) : Int := scale * ((code : Int) - 1)

theorem multiplier_values (code : Nat) (h : code < 4) :
    (code : Int) - 1 = -1 ∨ (code : Int) - 1 = 0 ∨ (code : Int) - 1 = 1 ∨ (code : Int) - 1 = 2 := by
  have h4 : code = 0 ∨ code = 1 ∨ code = 2 ∨ code = 3 := by omega
  rcases h4 with rfl | rfl | rfl | rfl <;> norm_num

theorem decode_one_zero (scale : Int) : decode 1 scale = 0 := by
  unfold decode; ring

theorem decode_linear (code : Nat) (s t : Int) : decode code (s + t) = decode code s + decode code t := by
  unfold decode; ring

-- § launch geometry

/-- Grid size: ceiling division of block count by 256. -/
def grid (nBlocks : Nat) : Nat := (nBlocks + 0xFF) >>> 8

theorem grid_tight (nBlocks : Nat) (h : 0 < nBlocks) :
    nBlocks ≤ grid nBlocks * 256 ∧ (grid nBlocks - 1) * 256 < nBlocks := by
  unfold grid
  rw [Nat.shiftRight_eq_div_pow]
  norm_num
  omega

end Baloon.S2CanonicalDequant

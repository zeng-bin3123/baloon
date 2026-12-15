/-!
# NativeQsaIndexerAppend — facts about baloon's own indexer key append
Code: `src/kernels/gpu/qsa_indexer_native.cu` (`append` kernel, `native_qsa_indexer_append`, `validate`, `overlaps`).
The kernel works with bit operations (`pos & 3`, `pos >> 2`, `d & 31`, `d >> 5`); the first section proves they are the
modular/division forms the rest of the file uses.
-/

namespace Baloon.Ucc7.IndexerAppend

def dims : Nat := 128      -- D = kD
def nThreads : Nat := 256  -- NT
def ratio : Nat := 4       -- kR

-- § bit forms used in the kernel
theorem slot_bits (pos : Nat) : pos &&& 3 = pos % 4 := by
  have : (3 : Nat) = 2 ^ 2 - 1 := rfl
  rw [this, Nat.and_two_pow_sub_one_eq_mod]

theorem block_bits (pos : Nat) : pos >>> 2 = pos / 4 := by
  rw [Nat.shiftRight_eq_div_pow]

theorem pair_bits (d : Nat) : d &&& 31 = d % 32 := by
  have : (31 : Nat) = 2 ^ 5 - 1 := rfl
  rw [this, Nat.and_two_pow_sub_one_eq_mod]

theorem warp_bits (d : Nat) : d >>> 5 = d / 32 := by
  rw [Nat.shiftRight_eq_div_pow]

-- § kernel expressions in arithmetic form
def slotOf (pos : Nat) : Nat := pos % ratio
def blockOf (pos : Nat) : Nat := pos / ratio
/-- `rpos = pos == 0 ? 0 : pos_base + 4 * (pos >> 2)` -/
def ropePos (posBase pos : Nat) : Nat := if pos = 0 then 0 else posBase + ratio * blockOf pos
/-- `pair = d & 31` -/
def pairOf (d : Nat) : Nat := d &&& 31
def pooledRows (maxCells : Nat) : Nat := maxCells / ratio + 1

-- § raw-key tail (`tail[slot * D + d]`, slots 0..2)
theorem tail_addr_lt (pos d : Nat) (hs : slotOf pos < 3) (hd : d < dims) :
    slotOf pos * dims + d < (ratio - 1) * dims := by
  simp only [slotOf, ratio, dims] at *; omega

theorem tail_addr_inj (s d s' d' : Nat) (hd : d < dims) (hd' : d' < dims)
    (h : s * dims + d = s' * dims + d') : s = s' ∧ d = d' := by
  simp only [dims] at *; omega

/-- only slot 3 pools (besides `pos == 0`), and it is the last cell of block `pos >> 2` -/
theorem completes_block (pos : Nat) (h : slotOf pos = 3) : blockOf pos * ratio + 3 = pos := by
  simp only [slotOf, blockOf, ratio] at *; omega

-- § pooled rows (`pooled[b * D + d]`, spare at `b + 1`)
/-- the row a completion writes exists in a buffer of `max_cells / 4 + 1` rows -/
theorem row_exists (pos maxCells : Nat) (hp : pos < maxCells) : blockOf pos < pooledRows maxCells := by
  simp only [blockOf, pooledRows, ratio]; omega

/-- so does the spare row moved to `b + 1` on a completion -/
theorem spare_row_exists (pos maxCells : Nat) (hp : pos < maxCells) (h : slotOf pos = 3) :
    blockOf pos + 1 < pooledRows maxCells := by
  simp only [slotOf, blockOf, pooledRows, ratio] at *; omega

theorem pooled_addr_lt (b d rows : Nat) (hb : b < rows) (hd : d < dims) : b * dims + d < rows * dims := by
  simp only [dims] at *
  have : (b + 1) * 128 ≤ rows * 128 := Nat.mul_le_mul_right _ hb
  rw [Nat.add_mul] at this; omega

-- § rotation (NEOX pairs `(d & 31, (d & 31) + 32)` on dims `d < 64`)
/-- both members of a NEOX pair lie in the rotated first 64 of the 128 stored dims -/
theorem rot_span_in_row (d : Nat) (h : d < 64) : pairOf d < 32 ∧ pairOf d + 32 < 64 ∧ 64 ≤ dims ∧ d < dims := by
  simp only [pairOf, pair_bits, dims]; omega

theorem pair_lo (d : Nat) (h : d < 32) : pairOf d = d := by simp only [pairOf, pair_bits]; omega
theorem pair_hi (d : Nat) (h1 : 32 ≤ d) (h2 : d < 64) : pairOf d + 32 = d := by simp only [pairOf, pair_bits]; omega

/-- the rope position is the block's first cell (`pos - 3` on a completion) shifted by `pos_base` -/
theorem rope_first_cell (posBase pos : Nat) (hp : pos ≠ 0) (h : slotOf pos = 3) :
    ropePos posBase pos = posBase + (pos - 3) := by
  simp only [ropePos, slotOf, blockOf, ratio, hp, ite_false] at *; omega

/-- with `pos_base % 4 = 0` every rope position is a multiple of 4 -/
theorem rope_aligned (posBase pos : Nat) (h : posBase % 4 = 0) : ropePos posBase pos % 4 = 0 := by
  unfold ropePos; split
  · rfl
  · simp only [ratio]; omega

/-- the host guard `pos_base + max_cells <= INT32_MAX` keeps every rope position in int32 -/
theorem rope_fits (posBase pos maxCells : Nat) (hp : pos < maxCells) (hg : posBase + maxCells ≤ 2147483647) :
    ropePos posBase pos ≤ 2147483647 := by
  unfold ropePos; split
  · omega
  · simp only [blockOf, ratio]; omega

-- § block reduction (`wsum[d >> 5]`, 8 warps of 32)
/-- the 256 threads form 8 warps, each warp slot `d >> 5` is in `wsum[NT / 32]` -/
theorem threads_cover_dims (d : Nat) (h : d < nThreads) : d / 32 < nThreads / 32 := by
  simp only [nThreads] at *; omega

theorem sum_partials : nThreads / 32 = 8 ∧ dims ≤ nThreads := by decide

/-- `pos == 0` pools four copies of cell zero: `(x+x+x+x)/4 = x` -/
theorem mean_of_four_equal (x : Nat) : (x + x + x + x) / ratio = x ∧ slotOf 0 = 0 ∧ blockOf 0 = 0 := by
  refine ⟨?_, rfl, rfl⟩
  simp only [ratio]; omega

-- § host guards
/-- the kernel's early return `pos >= max_cells` excludes every out-of-range position -/
theorem guard_excludes (pos maxCells : Nat) (h : maxCells ≤ pos) : ¬ pos < maxCells := by omega

/-- `validate`: non-null, non-empty, 4-aligned, no wrap past 2^64 -/
def valid (addr bytes : Nat) : Bool :=
  decide (addr ≠ 0) && decide (bytes ≠ 0) && decide (addr % 4 = 0) && decide (addr + bytes < 2 ^ 64)

/-- `overlaps(a, b)` -/
def overlaps (a ab b bb : Nat) : Bool := decide (a < b + bb) && decide (b < a + ab)

theorem overlaps_symm (a ab b bb : Nat) : overlaps a ab b bb = overlaps b bb a ab := by
  simp [overlaps, Bool.and_comm]

/-- the four spans the host checks are key `D*4`, tail `(R-1)*D*4`, pooled `rows*D*4`, dead `D*4` bytes -/
theorem span_bytes (maxCells : Nat) :
    dims * 4 = 512 ∧ (ratio - 1) * dims * 4 = 1536 ∧ pooledRows maxCells * dims * 4 = (maxCells / 4 + 1) * 512 := by
  refine ⟨by decide, by decide, ?_⟩
  simp only [dims, pooledRows, ratio, Nat.mul_assoc]

end Baloon.Ucc7.IndexerAppend

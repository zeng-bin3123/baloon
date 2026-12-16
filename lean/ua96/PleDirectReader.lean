/-!
PLE direct reader: page-aligned SSD reads for 90-byte n-gram table rows,
ticket lifecycle, and set-associative row cache.
-/

namespace Ref.Ngram

def rowBytes : Nat := 90
def pageBytes : Nat := 4096
def ways : Nat := 8

def firstOf (off : Nat) : Nat := (off / 4096) * 4096

def lengthOf (off : Nat) : Nat := ((off + 89) / 4096) * 4096 - firstOf off + 4096

@[inline] def inPage (off : Nat) : Nat := off - firstOf off

theorem firstOf_le (off : Nat) : firstOf off ≤ off := by
  simp only [firstOf]; omega

theorem firstOf_aligned (off : Nat) : firstOf off % 4096 = 0 := by
  simp only [firstOf]; omega

theorem lengthOf_cases (off : Nat) : lengthOf off = 4096 ∨ lengthOf off = 8192 := by
  simp only [lengthOf, firstOf]; omega

theorem lengthOf_aligned (off : Nat) : lengthOf off % 4096 = 0 := by
  obtain h | h := lengthOf_cases off <;> rw [h] <;> decide

theorem lengthOf_le_slot (off : Nat) : lengthOf off ≤ 2 * 4096 := by
  obtain h | h := lengthOf_cases off <;> omega

theorem row_covered (off : Nat) : off + 90 ≤ firstOf off + lengthOf off := by
  simp only [lengthOf, firstOf]; omega

theorem inPage_lt_page (off : Nat) : inPage off < 4096 := by
  simp only [inPage, firstOf]; omega

theorem inPage_row_fits (off : Nat) : inPage off + 90 ≤ lengthOf off := by
  simp only [inPage, lengthOf, firstOf]; omega

theorem same_page_same_first (a b : Nat) (h : a / 4096 = b / 4096) : firstOf a = firstOf b := by
  unfold firstOf; exact congrArg (· * 4096) h

theorem merged_length_le (a b : Nat) : max (lengthOf a) (lengthOf b) ≤ 2 * 4096 := by
  simp only [Nat.max_def]
  split <;> [exact lengthOf_le_slot b; exact lengthOf_le_slot a]

theorem row_in_file (tableOffset nRows size row : Nat) (h : tableOffset + nRows * 90 ≤ size)
    (hr : row < nRows) : tableOffset + row * 90 + 90 ≤ size := by
  have := hr; omega

def nextTicket (t : Nat) : Nat :=
  match (t + 1) % 4294967296 with
  | 0 => 1
  | n => n

theorem nextTicket_ne_zero (t : Nat) : nextTicket t ≠ 0 := by
  simp only [nextTicket]; split <;> omega

theorem nextTicket_lt (t : Nat) : nextTicket t < 4294967296 := by
  simp only [nextTicket]; split <;> omega

/-- Set index via modular hashing. -/
def setIndex : Nat → Nat → Nat := fun mixed sets => mixed % sets

theorem setIndex_lt (mixed sets : Nat) (h : 0 < sets) : setIndex mixed sets < sets := by
  exact Nat.mod_lt mixed h

/-- Round-robin next way within the 8-way set. -/
def nextWay : Nat → Nat := fun w => (w + 1) % ways

theorem nextWay_lt (w : Nat) : nextWay w < 8 := by
  unfold nextWay ways; omega

theorem cache_capacity_le (rows : Nat) : rows / 8 * 8 ≤ rows :=
  Nat.div_mul_le_self _ _

theorem slot_index_lt (s w sets : Nat) (hs : s < sets) (hw : w < 8) : s * 8 + w < sets * 8 := by
  nlinarith

/-- Overwrite position in the latency ring. -/
def ringSlot : Nat → Nat := fun pos => pos % 65536

theorem ringSlot_lt (pos : Nat) : ringSlot pos < 65536 := by
  unfold ringSlot; omega

/-- Percentile index, clamped to the last sample. -/
def pctIndex : Nat → Nat → Nat := fun n rounded => min (n - 1) rounded

theorem pctIndex_lt (n rounded : Nat) (h : 0 < n) : pctIndex n rounded < n := by
  unfold pctIndex; omega

end Ref.Ngram

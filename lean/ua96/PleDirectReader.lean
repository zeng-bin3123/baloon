/-!
PLE direct reader: page-aligned SSD reads for 90-byte n-gram table rows,
ticket lifecycle, and set-associative row cache.
-/

namespace Ref.Ngram

-- Fixed sizes

def rowBytes : Nat := 90
def pageBytes : Nat := 4096
def ways : Nat := 8

-- Page-aligned read arithmetic

def firstOf (off : Nat) : Nat := (off / 4096) * 4096

def lengthOf (off : Nat) : Nat := ((off + 89) / 4096) * 4096 - firstOf off + 4096

def inPage (off : Nat) : Nat := Nat.sub off (firstOf off)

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
  simp only [firstOf]; congr 1; linarith

theorem merged_length_le (a b : Nat) : max (lengthOf a) (lengthOf b) ≤ 2 * 4096 := by
  simp only [Nat.max_def]
  split <;> [exact lengthOf_le_slot b; exact lengthOf_le_slot a]

-- File bounds

theorem row_in_file (tableOffset nRows size row : Nat) (h : tableOffset + nRows * 90 ≤ size)
    (hr : row < nRows) : tableOffset + row * 90 + 90 ≤ size := by
  have := hr; omega

-- Ticket ids (32-bit, skip 0)

def nextTicket (t : Nat) : Nat :=
  match (t + 1) % 4294967296 with
  | 0 => 1
  | n => n

theorem nextTicket_ne_zero (t : Nat) : nextTicket t ≠ 0 := by
  simp only [nextTicket]; split <;> omega

theorem nextTicket_lt (t : Nat) : nextTicket t < 4294967296 := by
  simp only [nextTicket]; split <;> omega

-- Set-associative cache

def setIndex (mixed sets : Nat) : Nat := mixed % sets

theorem setIndex_lt (mixed sets : Nat) (h : 0 < sets) : setIndex mixed sets < sets :=
  Nat.mod_lt mixed h

def nextWay (w : Nat) : Nat := (w + 1) % 8

theorem nextWay_lt (w : Nat) : nextWay w < 8 := by
  simp only [nextWay]; omega

theorem cache_capacity_le (rows : Nat) : rows / 8 * 8 ≤ rows :=
  Nat.div_mul_le_self _ _

theorem slot_index_lt (s w sets : Nat) (hs : s < sets) (hw : w < 8) : s * 8 + w < sets * 8 := by
  nlinarith

-- Latency ring

def ringSlot (pos : Nat) : Nat := pos % 65536

theorem ringSlot_lt (pos : Nat) : ringSlot pos < 65536 :=
  Nat.mod_lt _ (by omega)

def pctIndex (n rounded : Nat) : Nat := min (n - 1) rounded

theorem pctIndex_lt (n rounded : Nat) (h : 0 < n) : pctIndex n rounded < n := by
  simp only [pctIndex]; omega

end Ref.Ngram

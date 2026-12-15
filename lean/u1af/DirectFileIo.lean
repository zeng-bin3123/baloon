/-!
# MODULE: direct_file_io
SOURCES: src/platform/direct_file.cpp
Unbuffered file reads: alignment, short-read, drain, offset split.
-/
namespace Ref.DirectFileIo

@[reducible] def aligned (A x : Nat) : Prop := A ∣ x

theorem end_aligned (A off len : Nat) (h1 : aligned A off) (h2 : aligned A len) : aligned A (off + len) :=
  dvd_add h1 h2

theorem len_ge_align (A len : Nat) (hA : 0 < A) (h : aligned A len) (hl : len ≠ 0) : A ≤ len := by
  exact Nat.le_of_dvd (by omega) h

theorem no_partial_sector (A len : Nat) (hA : 0 < A) (h : aligned A len) (hl : len ≠ 0) :
    ¬ len < A := by
  intro hlt; exact absurd (len_ge_align A len hA h hl) (by omega)

@[simp] def readLen (size off len : Nat) : Nat := if off < size then min len (size - off) else 0

theorem readLen_le_len (size off len : Nat) : readLen size off len ≤ len := by
  simp only [readLen]; split <;> omega

theorem readLen_in_file (size off len : Nat) (h : off < size) : off + readLen size off len ≤ size := by
  simp only [readLen]; rw [if_pos h]; omega

theorem readLen_past_eof (size off len : Nat) (h : size ≤ off) : readLen size off len = 0 := by
  simp only [readLen]; rw [if_neg (by omega)]

theorem readLen_full (size off len : Nat) (h : off + len ≤ size) (hl : 0 < len) :
    readLen size off len = len := by
  simp only [readLen]; rw [if_pos (by omega)]; omega

@[inline] def drain {α : Type} (max : Nat) (q : List α) : List α × List α := (q.take max, q.drop max)

theorem drain_preserves {α : Type} (max : Nat) (q : List α) :
    (drain max q).1 ++ (drain max q).2 = q := by
  simp [drain, List.take_append_drop]

theorem drain_count {α : Type} (max : Nat) (q : List α) :
    (drain max q).1.length = min max q.length := by
  simp [drain]

theorem drain_le_max {α : Type} (max : Nat) (q : List α) : (drain max q).1.length ≤ max := by
  simp [drain_count]

theorem port_request_fits (max n : Nat) (h : n ≤ max) :
    n + min (max - n) 64 ≤ max ∧ min (max - n) 64 ≤ 64 := by
  constructor <;> omega

theorem offset_split (off : Nat) : off / 4294967296 * 4294967296 + off % 4294967296 = off := by
  have := Nat.div_add_mod off 4294967296; linarith

theorem offset_low_lt (off : Nat) : off % 4294967296 < 4294967296 :=
  Nat.mod_lt _ (by decide)

end Ref.DirectFileIo

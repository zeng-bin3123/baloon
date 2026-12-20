/-! S2 grouped GPU expert (s2_expert_grouped.cu). -/
namespace Baloon.S2Expert
def kH : Nat := 2560
def kFF : Nat := 640
def kRowGU : Nat := kH / 4
def kRowD : Nat := kFF / 4
def kScGU : Nat := kH / 64
def kScD : Nat := kFF / 64
def kCodesDOffset : Nat := 2 * kFF * kRowGU
def kScalesGUOffset : Nat := kCodesDOffset + kH * kRowD
def kScalesDOffset : Nat := kScalesGUOffset + 2 * kFF * kScGU * 2
def kBlobSize : Nat := kScalesDOffset + kH * kScD * 2
theorem blob_geometry_values :
    kRowGU = 640 ∧ kRowD = 160 ∧ kScGU = 40 ∧ kScD = 10 ∧
    kCodesDOffset = 819200 ∧ kScalesGUOffset = 1228800 ∧
    kScalesDOffset = 1331200 ∧ kBlobSize = 1382400 := by decide
theorem gu_in_bounds (i : Nat) (h : i < 2 * kFF) :
    i * kRowGU + kRowGU ≤ kCodesDOffset := by
  simp only [kCodesDOffset, kRowGU, kH, kFF] at *; omega
def idot : List Int → List Int → Int
  | a :: as, b :: bs => a * b + idot as bs
  | _, _ => 0
def isum : List Int → Int
  | [] => 0
  | a :: as => a + isum as
theorem offset_identity : ∀ (c x : List Int), c.length = x.length →
    idot (c.map (· - 1)) x = idot c x - isum x
  | [], [], _ => by simp [idot, isum]
  | a :: as, b :: bs, h => by
    have ih := offset_identity as bs (by simpa using h)
    simp only [List.map, idot, isum]; rw [ih, Int.sub_mul, Int.one_mul]; omega
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
def outputIdx (nHits hitIdx rowSlot : Nat) : Nat :=
  if rowSlot % 2 = 1 then nHits * kFF + hitIdx * kFF + rowSlot / 2
  else hitIdx * kFF + rowSlot / 2
theorem outputIdx_in_range (n h s : Nat) (hh : h < n) (hs : s < 2 * kFF) :
    outputIdx n h s < 2 * n * kFF := by
  unfold outputIdx; simp only [kFF] at *; split <;> omega
theorem outputIdx_injective (n h1 h2 s1 s2 : Nat) (hh1 : h1 < n) (hh2 : h2 < n)
    (hs1 : s1 < 2 * kFF) (hs2 : s2 < 2 * kFF) (e : outputIdx n h1 s1 = outputIdx n h2 s2) :
    h1 = h2 ∧ s1 = s2 := by
  unfold outputIdx at e; simp only [kFF] at *; split at e <;> split at e <;> omega
def hitSlot (resident : List Bool) (i : Nat) : Nat := (resident.take i).count true
theorem hitSlot_monotone (r : List Bool) {i j : Nat} (h : i ≤ j) :
    hitSlot r i ≤ hitSlot r j := by
  unfold hitSlot
  have : r.take i = (r.take j).take i := by rw [List.take_take, Nat.min_eq_left h]
  rw [this]; exact (List.take_sublist i _).count_le true
def reduce8 {α : Type} [Add α] (v : Fin 8 → α) : α :=
  ((v 0 + v 4) + (v 1 + v 5)) + ((v 2 + v 6) + (v 3 + v 7))
/-- 16-byte alignment via remainder arithmetic. -/
def align16 (x : Nat) : Nat := x + (16 - x % 16) % 16
theorem align16_rounds_up (x : Nat) : x ≤ align16 x ∧ align16 x % 16 = 0 := by
  unfold align16; constructor <;> omega
def scratchNeeded (nTok nFF : Nat) : Nat :=
  align16 (nTok * (2 * nFF) * 4) + align16 (nTok * (nFF / 32) * 34) +
  2 * align16 (nTok * (nFF / 32) * 4)
end Baloon.S2Expert

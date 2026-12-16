/-!
# MODULE: ref_pack_builder
Pack builder and verifier: LSB-first code packing/unpacking, 64-byte plane alignment,
expert arena addressing, and scale plane sizing.
-/

namespace Baloon.PackCodec

def encodeLSB (bits : Nat) : List Nat → Nat
  | [] => 0
  | c :: cs => c + 2 ^ bits * encodeLSB bits cs

def decodeLSB (bits : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, v => (v % 2 ^ bits) :: decodeLSB bits n (v / 2 ^ bits)

theorem decodeInverts (bits : Nat) :
    ∀ cs : List Nat, (∀ c ∈ cs, c < 2 ^ bits) → decodeLSB bits cs.length (encodeLSB bits cs) = cs := by
  intro cs; induction cs with
  | nil => intro _; rfl
  | cons c cs ih =>
    intro h
    have hc : c < 2 ^ bits := h c (by simp)
    have hr : ∀ x ∈ cs, x < 2 ^ bits := fun x hx => h x (by simp [hx])
    have hpos : 0 < 2 ^ bits := Nat.two_pow_pos bits
    simp only [List.length_cons, decodeLSB, encodeLSB,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc,
      Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hc, Nat.zero_add, ih hr]

-- canonical form widths via lookup table
private def widthTable : List (String × Nat) := [("S2", 2), ("S4", 4), ("S8", 8)]

def formWidth (s : String) : Nat :=
  match widthTable.find? (fun p => p.1 == s) with
  | some p => p.2
  | none => 0

theorem formWidthFills :
    formWidth "S2" * (8 / formWidth "S2") = 8 ∧ formWidth "S4" * (8 / formWidth "S4") = 8 ∧
    formWidth "S8" * (8 / formWidth "S8") = 8 := by decide

-- 64-byte plane alignment using ceiling formula
def padToAlign (n : Nat) : Nat := ((n + 63) / 64) * 64 - n

theorem padAligns (n : Nat) : (n + padToAlign n) % 64 = 0 := by
  unfold padToAlign
  have hd : (n + 63) / 64 * 64 + (n + 63) % 64 = n + 63 := by
    have := Nat.div_add_mod (n + 63) 64; rw [Nat.mul_comm] at this; exact this
  have hm : (n + 63) % 64 < 64 := Nat.mod_lt _ (by omega)
  omega

theorem padSmall (n : Nat) : padToAlign n < 64 := by
  unfold padToAlign
  have hd : (n + 63) / 64 * 64 + (n + 63) % 64 = n + 63 := by
    have := Nat.div_add_mod (n + 63) 64; rw [Nat.mul_comm] at this; exact this
  have hm : (n + 63) % 64 < 64 := Nat.mod_lt _ (by omega)
  omega

theorem absoluteAligned (base len : Nat) (h : base % 64 = 0) :
    (base + (len + padToAlign len)) % 64 = 0 := by
  unfold padToAlign
  have hd : (len + 63) / 64 * 64 + (len + 63) % 64 = len + 63 := by
    have := Nat.div_add_mod (len + 63) 64; rw [Nat.mul_comm] at this; exact this
  have hm : (len + 63) % 64 < 64 := Nat.mod_lt _ (by omega)
  omega

-- misaligned blob: 10 is not a multiple of 64
theorem unalignedBreaks : 10 % 64 = 10 := by decide

def expertSlot (l e : Nat) : Nat := l * 512 + e

theorem expertSlotInj (l1 l2 e1 e2 : Nat) (h1 : e1 < 512) (h2 : e2 < 512)
    (eq : expertSlot l1 e1 = expertSlot l2 e2) : l1 = l2 ∧ e1 = e2 := by
  unfold expertSlot at eq; omega

theorem sampledCount : 512 / 32 = 16 := by decide

theorem sampledInRange (k : Nat) (hk : k < 16) : k * 32 < 512 := by omega

-- scale plane bytes: inline conditional for fp16/fp32
def scalePlane (n : Nat) (fp16 : Bool) : Nat :=
  n * (if fp16 then 2 else 4)

theorem fp16HalfSize (n : Nat) : 2 * scalePlane n true = scalePlane n false := by
  simp [scalePlane]; omega

theorem codesPerByte (n per : Nat) (h : 0 < per) : (n * per) / per = n :=
  Nat.mul_div_cancel n h

end Baloon.PackCodec

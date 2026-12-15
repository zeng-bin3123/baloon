/-!
# MODULE: layer_composition
SOURCES: src/core/layer.cpp
Per-token layer: arena carving, canonical planes, activation dispatch, RoPE, verify-compat, dump stride.
-/
namespace Ref.LayerComposition

@[inline] def align16 (n : Nat) : Nat := (n + 15) / 16 * 16

theorem align16_ge (n : Nat) : n ≤ align16 n := by simp only [align16]; omega

theorem align16_mod (n : Nat) : align16 n % 16 = 0 := by simp only [align16]; omega

theorem align16_lt (n : Nat) : align16 n < n + 16 := by simp only [align16]; omega

theorem align16_idem (n : Nat) : align16 (align16 n) = align16 n := by simp only [align16]; omega

@[simp] def carve : List Nat → Nat → Nat
  | [], s => s
  | p :: ps, s => carve ps (s + align16 p)

theorem carve_eq : ∀ (parts : List Nat) (s : Nat), carve parts s = s + (parts.map align16).sum
  | [], s => by simp [carve]
  | p :: ps, s => by simp [carve, carve_eq ps]; omega

theorem carve_aligned : ∀ (parts : List Nat) (s : Nat), s % 16 = 0 → carve parts s % 16 = 0
  | [], _, h => by simpa [carve]
  | p :: ps, s, h => by rw [carve]; exact carve_aligned ps _ (by have := align16_mod p; omega)

theorem carve_ge : ∀ (parts : List Nat) (s : Nat), s ≤ carve parts s
  | [], s => le_refl s
  | p :: ps, s => by rw [carve]; have := carve_ge ps (s + align16 p); omega

theorem carve_append : ∀ (xs ys : List Nat) (s : Nat), carve (xs ++ ys) s = carve ys (carve xs s)
  | [], _, _ => by simp [carve]
  | x :: xs, ys, s => by simp only [List.cons_append, carve]; exact carve_append xs ys _

theorem row_fits (pre post : List Nat) (x : Nat) :
    carve pre 0 + align16 x ≤ carve (pre ++ x :: post) 0 := by
  rw [carve_append]; simp only [carve]; exact carve_ge post _

@[inline] def q8kBytes (n : Nat) : Nat := n / 256 * 292

theorem q8kBytes_mul (b : Nat) : q8kBytes (256 * b) = b * 292 := by
  simp only [q8kBytes]; omega

theorem q8kBytes_embd : q8kBytes 2560 = 2920 := by norm_num [q8kBytes]

structure WeightRef where
  codeBits : Nat
  codesBytes : Nat
  scalesBytes : Nat
  offsetBytes : Nat
  bytes : Nat
  hasOffset : Bool
  deriving Repr

@[reducible] def planesValid (r : WeightRef) : Prop :=
  (r.codeBits = 2 ∨ r.codeBits = 4 ∨ r.codeBits = 8) ∧ r.codesBytes ≠ 0 ∧ r.scalesBytes ≠ 0 ∧
  r.codesBytes + r.scalesBytes + r.offsetBytes = r.bytes ∧ (r.hasOffset = true ↔ r.offsetBytes ≠ 0)

@[inline] def scalesOff (r : WeightRef) : Nat := r.codesBytes

@[inline] def offsetOff (r : WeightRef) : Nat := r.codesBytes + r.scalesBytes

theorem planes_tile (r : WeightRef) (h : planesValid r) :
    scalesOff r = r.codesBytes ∧ offsetOff r + r.offsetBytes = r.bytes := by
  exact ⟨rfl, h.2.2.2.1⟩

theorem no_offset_empty (r : WeightRef) (h : planesValid r) (hh : r.hasOffset = false) :
    r.offsetBytes = 0 := by
  by_contra hne; exact absurd (h.2.2.2.2.2 hne) (by simp [hh])

theorem fp16_src_double (s : Nat) (h : s % 4 = 0) : s / 2 * 2 = s := by
  have h2 : 2 ∣ s := Nat.dvd_of_mod_eq_zero (by omega)
  exact Nat.div_mul_cancel h2

theorem old_derivation_doubles (elems actual derived : Nat)
    (ha : actual = 2 * elems) (hd : derived = 4 * elems) : derived = 2 * actual := by
  subst ha; subst hd; ring

inductive Act | q8_0 | q8k deriving DecidableEq, Repr

@[simp] def actFor (codeBits : Nat) (wantsQ8k : Bool) : Act :=
  if codeBits = 2 then Act.q8_0 else if wantsQ8k then Act.q8k else Act.q8_0

theorem actFor_two (w : Bool) : actFor 2 w = Act.q8_0 := by
  cases w <;> rfl

theorem actFor_legacy (b : Nat) : actFor b false = Act.q8_0 := by
  simp only [actFor]; split <;> rfl

theorem actFor_q8k (b : Nat) (w : Bool) (h : actFor b w = Act.q8k) : b ≠ 2 ∧ w = true := by
  simp only [actFor] at h
  split at h <;> [exact absurd h (by decide); split at h]
  · exact ⟨by assumption, by assumption⟩
  · exact absurd h (by decide)

theorem qkv_split (qk v C : Nat) (hC : C = 2 * qk + v) : 2 * qk + v = C := by linarith

theorem qkv_real : 2 * (128 * 16) + 48 * 128 = 10240 := by norm_num

@[reducible] def ropeRowOk (posBase pos maxCells : Int) : Prop := 0 ≤ posBase ∧ posBase + pos < maxCells

theorem ropeRowOk_row (posBase pos maxCells : Int) (h : ropeRowOk posBase pos maxCells) (hp : 0 ≤ pos) :
    0 ≤ posBase + pos ∧ posBase + pos < maxCells := by
  exact ⟨by omega, h.2⟩

theorem blocks_within_capacity (pos maxCells blk : Nat) (h : pos < maxCells) :
    (pos + 1) / blk ≤ maxCells / blk + 2 := by
  calc (pos + 1) / blk ≤ maxCells / blk := Nat.div_le_div_right (by omega)
    _ ≤ maxCells / blk + 2 := by omega

theorem pages_cover (m ps : Nat) (hps : 0 < ps) : m ≤ (m + ps - 1) / ps * ps := by
  have h1 := Nat.div_add_mod (m + ps - 1) ps
  have h2 := Nat.mod_lt (m + ps - 1) hps
  rw [Nat.mul_comm] at h1; omega

@[inline] def dumpStride (n hc ah nvk : Nat) : Nat := 2 * n + 2 * hc + ah + 5 * nvk + 8

theorem dump_last_slot_end (n hc ah nvk : Nat) :
    (2 * n + 2 * hc + ah + 2 * nvk + 8) + 2 * nvk + nvk = dumpStride n hc ah nvk := by
  simp only [dumpStride]; omega

structure Flags where
  nativeBf16 : Bool
  fusedGr : Bool
  fusedGdn : Bool
  nativeGdn : Bool
  fastAttn : Bool
  nativeFlashShort : Bool
  fastSelect : Bool
  nativeIndexer : Bool
  deriving Inhabited

@[simp] def verifyCompatible (f : Flags) : Bool :=
  f.nativeBf16 && f.fusedGr && (f.fusedGdn && f.nativeGdn) && (f.fastAttn && !f.nativeFlashShort) &&
    f.fastSelect && f.nativeIndexer

theorem compat_fusedGr (f : Flags) (h : verifyCompatible f = true) : f.fusedGr = true := by
  revert h; cases f; simp [verifyCompatible, Bool.and_eq_true]; tauto

theorem compat_no_flash_short (f : Flags) (h : verifyCompatible f = true) :
    f.nativeFlashShort = false := by
  revert h; cases f; simp [verifyCompatible, Bool.and_eq_true, Bool.not_eq_eq_eq_not]; tauto

theorem compat_indexer (f : Flags) (h : verifyCompatible f = true) : f.nativeIndexer = true := by
  revert h; cases f; simp_all [verifyCompatible]

end Ref.LayerComposition

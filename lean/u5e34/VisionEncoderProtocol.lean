/-!
# MODULE: vision_encoder_protocol
SVE1 wire format and ENC command parsing. The `lastSplit` function is built
from an index-scanning helper (`scanLast`) plus `Option.map` and
`List.take`/`List.drop`, rather than the theory's direct structural recursion.
-/

namespace VisionEncoderProtocol

-- § command parsing — scan-then-slice using Option.map

/-- Scan for the index of the last 32 in `l`, counting from `base`. -/
private def scanLast (sep : Nat) : List Nat → Nat → Option Nat
  | [], _ => none
  | x :: xs, i =>
    match scanLast sep xs (i + 1) with
    | some j => some j
    | none   => if x = sep then some i else none

private theorem scanLast_no_hit (l : List Nat) (i : Nat) (h : ∀ y ∈ l, y ≠ 32) :
    scanLast 32 l i = none := by
  induction l generalizing i with
  | nil => rfl
  | cons x xs ih =>
    have hx  : x ≠ 32           := h x (List.mem_cons_self x xs)
    have hxs : ∀ y ∈ xs, y ≠ 32 := fun y hy => h y (List.mem_cons_of_mem x hy)
    simp [scanLast, ih (i + 1) hxs, hx]

/-- General version: `scanLast` returns `some (base + img.length)` for any base. -/
private theorem scanLast_hit_gen (out : List Nat) (ho : ∀ y ∈ out, y ≠ 32)
    (img : List Nat) (base : Nat) :
    scanLast 32 (img ++ 32 :: out) base = some (base + img.length) := by
  induction img generalizing base with
  | nil      => simp [scanLast, scanLast_no_hit out (base + 1) ho]
  | cons x xs ih => simp [scanLast, ih (base + 1)]; omega

/-- Specialized: at base 0 the result is exactly `some img.length`. -/
private theorem scanLast_hit (out : List Nat) (ho : ∀ y ∈ out, y ≠ 32)
    (img : List Nat) :
    scanLast 32 (img ++ 32 :: out) 0 = some img.length := by
  simpa using scanLast_hit_gen out ho img 0

-- Self-contained take / drop helpers (avoid dependency on specific Mathlib names)

private theorem take_prefix (l₁ l₂ : List Nat) :
    (l₁ ++ l₂).take l₁.length = l₁ := by
  induction l₁ with
  | nil => rfl
  | cons _ _ ih => simp [List.take, ih]

private theorem drop_past_sep (l₁ : List Nat) (s : Nat) (l₂ : List Nat) :
    (l₁ ++ s :: l₂).drop (l₁.length + 1) = l₂ := by
  induction l₁ with
  | nil => rfl
  | cons _ _ ih => exact ih

/-- Split a list at its LAST space (32): uses `Option.map` over the scan index,
    not direct structural recursion. -/
def lastSplit (l : List Nat) : Option (List Nat × List Nat) :=
  (scanLast 32 l 0).map fun i => (l.take i, l.drop (i + 1))

theorem lastSplit_none (l : List Nat) (h : ∀ y ∈ l, y ≠ 32) :
    lastSplit l = none := by
  simp [lastSplit, scanLast_no_hit l 0 h]

theorem lastSplit_append (out : List Nat) (h : ∀ y ∈ out, y ≠ 32) :
    ∀ img : List Nat, lastSplit (img ++ 32 :: out) = some (img, out) := by
  intro img
  simp [lastSplit, scanLast_hit out h img,
        take_prefix img (32 :: out), drop_past_sep img 32 out]

/-- parse_enc via `Option.bind` with `Prop`-equality tests on the two halves. -/
def parseEnc (l : List Nat) : Option (List Nat × List Nat) :=
  (lastSplit l).bind fun p =>
    if p.1 = [] ∨ p.2 = [] then none else some p

theorem parseEnc_roundtrip (x : Nat) (xs : List Nat) (y : Nat) (ys : List Nat)
    (h : ∀ z ∈ y :: ys, z ≠ 32) :
    parseEnc ((x :: xs) ++ 32 :: (y :: ys)) = some (x :: xs, y :: ys) := by
  unfold parseEnc
  rw [lastSplit_append (y :: ys) h (x :: xs)]
  simp

theorem parseEnc_empty_image (out : List Nat) (h : ∀ y ∈ out, y ≠ 32) :
    parseEnc (32 :: out) = none := by
  unfold parseEnc
  rw [show (32 :: out) = [] ++ 32 :: out from rfl, lastSplit_append out h []]
  simp

-- § SVE1 file format

def sveMagic : Nat := 0x31455653

theorem sve_magic_bytes :
    sveMagic % 256 = 83 ∧ sveMagic / 256 % 256 = 86 ∧ sveMagic / 65536 % 256 = 69 ∧
      sveMagic / 16777216 = 49 := by
  unfold sveMagic; omega

def headerBytes : Nat := 20

/-- File size; `n * nEmbd * 4` ordering (not `4 * n * nEmbd`). -/
def fileBytes (n nEmbd : Nat) : Nat := 20 + n * nEmbd * 4

theorem header_is_20 : headerBytes = 20 := rfl

theorem fileBytes_succ (n nEmbd : Nat) :
    fileBytes (n + 1) nEmbd = fileBytes n nEmbd + 4 * nEmbd := by
  unfold fileBytes; ring

-- § grid

/-- Grid position using `Prod.mk`. -/
def gridPos (nx i : Nat) : Nat × Nat := Prod.mk (i % nx) (i / nx)

theorem gridPos_in_bounds (nx ny i : Nat) (hnx : 0 < nx) (hi : i < nx * ny) :
    (gridPos nx i).1 < nx ∧ (gridPos nx i).2 < ny ∧
    (gridPos nx i).2 * nx + (gridPos nx i).1 = i := by
  unfold gridPos
  refine ⟨Nat.mod_lt _ hnx, Nat.div_lt_of_lt_mul hi, ?_⟩
  have h := Nat.div_add_mod i nx
  rw [Nat.mul_comm] at h
  exact h

theorem last_token_grid (j k : Nat) :
    ((j + 1) * (k + 1) - 1) % (j + 1) = j ∧
    ((j + 1) * (k + 1) - 1) / (j + 1) = k := by
  have key : (j + 1) * (k + 1) - 1 = j + (j + 1) * k := by
    have := Nat.mul_add (j + 1) k 1
    omega
  have hp : 0 < j + 1 := Nat.succ_pos j
  rw [key]
  constructor
  · rw [Nat.add_mul_mod_self_left]
    exact Nat.mod_eq_of_lt (Nat.lt_succ_self j)
  · rw [Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt (Nat.lt_succ_self j)]
    omega

end VisionEncoderProtocol

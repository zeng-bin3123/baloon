/-!
# MODULE: vision_encoder_protocol
Wire protocol and SVE1 file format of the resident image encoder.
Covers parse_enc's rfind-based split, the 20-byte header, file sizing,
and the grid recovered from the last decoder position.
-/

namespace VisionEncoderProtocol

-- § command parsing

/-- Split a byte list at its LAST occurrence of separator 32.
    Uses let-binding and reversed match arms vs the theory's equation compiler. -/
def lastSplit (l : List Nat) : Option (List Nat × List Nat) :=
  match l with
  | [] => none
  | x :: xs =>
    let sub := lastSplit xs
    match sub with
    | none => if x = 32 then some ([], xs) else none
    | some (b, a) => some (x :: b, a)

/-- A byte list with no space character has no split point. -/
theorem lastSplit_none (l : List Nat) (h : ∀ y ∈ l, y ≠ 32) :
    lastSplit l = none := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    have hx : x ≠ 32 := h x (by simp)
    have hxs : ∀ y ∈ xs, y ≠ 32 := by intro y hy; exact h y (by simp [hy])
    simp [lastSplit, ih hxs, hx]

/-- When the suffix has no space, appending `32 :: suffix` to any prefix splits correctly. -/
theorem lastSplit_append (out : List Nat) (h : ∀ y ∈ out, y ≠ 32)
    (img : List Nat) :
    lastSplit (img ++ 32 :: out) = some (img, out) := by
  induction img with
  | nil => simp [lastSplit, lastSplit_none out h]
  | cons x xs ih => simp [lastSplit, ih]

/-- parse_enc: split at last space, reject if either side is empty.
    Uses length check instead of isEmpty. -/
def parseEnc (l : List Nat) : Option (List Nat × List Nat) :=
  match lastSplit l with
  | some (b, a) =>
    if 0 < b.length ∧ 0 < a.length then some (b, a) else none
  | none => none

/-- Well-formed `image <space> output` lines parse back. -/
theorem parseEnc_roundtrip (x : Nat) (xs : List Nat) (y : Nat) (ys : List Nat)
    (h : ∀ z ∈ y :: ys, z ≠ 32) :
    parseEnc ((x :: xs) ++ 32 :: (y :: ys)) = some (x :: xs, y :: ys) := by
  unfold parseEnc; rw [lastSplit_append _ h]; simp

/-- A leading space (empty image path) is rejected. -/
theorem parseEnc_empty_image (out : List Nat) (h : ∀ y ∈ out, y ≠ 32) :
    parseEnc (32 :: out) = none := by
  unfold parseEnc; simp [lastSplit, lastSplit_none out h]

-- § SVE1 file format

/-- Header magic 0x31455653 ("SVE1" little-endian). -/
def sveMagic : Nat := 0x31455653

/-- LE bytes of the magic: S=83, V=86, E=69, 1=49. -/
theorem sve_magic_bytes :
    sveMagic % 256 = 83 ∧ (sveMagic / 256) % 256 = 86 ∧
    (sveMagic / 65536) % 256 = 69 ∧ sveMagic / 16777216 = 49 := by
  unfold sveMagic; decide

/-- Header: five int32 values = 20 bytes. -/
def headerBytes : Nat := 20

/-- File size for n tokens of width nEmbd: header plus n*nEmbd float32 values. -/
def fileBytes (n nEmbd : Nat) : Nat := 20 + 4 * n * nEmbd

/-- Adding one token adds exactly 4 * nEmbd bytes. -/
theorem fileBytes_succ (n nEmbd : Nat) :
    fileBytes (n + 1) nEmbd = fileBytes n nEmbd + 4 * nEmbd := by
  unfold fileBytes; ring

/-- Header is 20 bytes. -/
theorem header_is_20 : headerBytes = 20 := by rfl

-- § grid

/-- Position of token i in a grid of width nx: returns (column, row). -/
def gridPos (nx i : Nat) : Nat × Nat := Prod.mk (i % nx) (i / nx)

/-- Every token of an nx × ny grid sits inside it and recombines. -/
theorem gridPos_in_bounds (nx ny i : Nat) (hnx : 0 < nx) (hi : i < nx * ny) :
    (gridPos nx i).1 < nx ∧ (gridPos nx i).2 < ny ∧
    (gridPos nx i).2 * nx + (gridPos nx i).1 = i := by
  refine ⟨Nat.mod_lt _ hnx, Nat.div_lt_of_lt_mul hi, ?_⟩
  simp only [gridPos]
  rw [Nat.mul_comm]; exact Nat.div_add_mod i nx

/-- The last token of a (j+1) × (k+1) grid is at (j, k). -/
theorem last_token_grid (j k : Nat) :
    ((j + 1) * (k + 1) - 1) % (j + 1) = j ∧
    ((j + 1) * (k + 1) - 1) / (j + 1) = k := by
  have expand : (j + 1) * (k + 1) = (j + 1) * k + (j + 1) := by ring
  have rewrite : (j + 1) * (k + 1) - 1 = j + (j + 1) * k := by omega
  rw [rewrite]; refine ⟨?_, ?_⟩
  · rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt (by omega)
  · rw [Nat.add_mul_div_left _ _ (by omega : 0 < j + 1),
        Nat.div_eq_of_lt (by omega : j < j + 1)]; simp

end VisionEncoderProtocol

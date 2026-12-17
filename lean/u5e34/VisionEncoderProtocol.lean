/-!
# MODULE: vision_encoder_protocol
Port-side model of the resident image encoder's line protocol and SVE1 file format,
matching `baloon::vision_enc::parse_enc`, `Command`, `MAGIC`, `HEADER_BYTES`, `file_bytes`.
-/

namespace Baloon.VisionEnc

-- § command parsing (rfind-based split)

/-- Reverse-find split: locate the LAST occurrence of separator 32 in a byte list. -/
def rfindSplit : List Nat → Option (List Nat × List Nat)
  | [] => none
  | x :: xs =>
    match rfindSplit xs with
    | some (b, a) => some (x :: b, a)
    | none => if x = 32 then some ([], xs) else none

/-- A byte list with no space character yields no split. -/
theorem rfindSplit_no_sep : ∀ l : List Nat, (∀ c ∈ l, c ≠ 32) → rfindSplit l = none := by
  intro l
  induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro h
    have hx : x ≠ 32 := h x (by simp)
    have hxs : ∀ c ∈ xs, c ≠ 32 := fun c hc => h c (by simp [hc])
    simp [rfindSplit, ih hxs, hx]

/-- When the suffix has no space, appending `sep :: suffix` to any prefix recovers both parts. -/
theorem rfindSplit_recovers (sfx : List Nat) (hsfx : ∀ c ∈ sfx, c ≠ 32) :
    ∀ pfx : List Nat, rfindSplit (pfx ++ 32 :: sfx) = some (pfx, sfx) := by
  intro pfx
  induction pfx with
  | nil => simp [rfindSplit, rfindSplit_no_sep sfx hsfx]
  | cons x xs ih => simp [rfindSplit, ih]

/-- Parse an `ENC` argument: split at the last space; reject if either part is empty. -/
def parseCommand (l : List Nat) : Option (List Nat × List Nat) :=
  match rfindSplit l with
  | none => none
  | some (b, a) => if b.isEmpty || a.isEmpty then none else some (b, a)

/-- A well-formed `image <sp> output` line round-trips through `parseCommand`. -/
theorem parseCommand_ok (x : Nat) (xs : List Nat) (y : Nat) (ys : List Nat)
    (h : ∀ c ∈ y :: ys, c ≠ 32) :
    parseCommand ((x :: xs) ++ 32 :: (y :: ys)) = some (x :: xs, y :: ys) := by
  have hs : rfindSplit (x :: (xs ++ 32 :: y :: ys)) = some (x :: xs, y :: ys) :=
    rfindSplit_recovers (y :: ys) h (x :: xs)
  simp [parseCommand, hs]

/-- A line starting with space (empty image path) is rejected. -/
theorem parseCommand_rejects_empty_img (out : List Nat) (h : ∀ c ∈ out, c ≠ 32) :
    parseCommand (32 :: out) = none := by
  simp [parseCommand, rfindSplit, rfindSplit_no_sep out h]

-- § SVE1 wire format

/-- The file magic constant `0x31455653`. -/
def headerMagic : Nat := 0x31455653

/-- The magic decomposes to the ASCII bytes S, V, E, 1 in little-endian order. -/
theorem headerMagic_le_bytes :
    headerMagic % 256 = 83 ∧ headerMagic / 256 % 256 = 86 ∧
      headerMagic / 65536 % 256 = 69 ∧ headerMagic / 16777216 = 49 := by
  decide

/-- Five int32 header fields occupy this many bytes. -/
def hdrSize : Nat := 5 * 4

/-- Total on-disk size of the embeddings file for `n` tokens of dimension `dim`. -/
def totalBytes (n dim : Nat) : Nat := hdrSize + 4 * n * dim

/-- The header occupies exactly 20 bytes. -/
theorem hdrSize_eq : hdrSize = 20 := by decide

/-- Adding one token to the file grows it by exactly `4 * dim` bytes. -/
theorem totalBytes_step (n dim : Nat) :
    totalBytes (n + 1) dim = totalBytes n dim + 4 * dim := by
  unfold totalBytes hdrSize
  rw [Nat.mul_add 4 n 1, Nat.add_mul]
  omega

-- § grid geometry

/-- Token `i` maps to row `i / nx` and column `i % nx` in the rectangular grid (row-major). -/
def tokenGrid (nx i : Nat) : Nat × Nat := (i / nx, i % nx)

/-- Every token of an `nx × ny` grid lies inside it, and (row, col) recombines to the flat index. -/
theorem tokenGrid_valid (nx ny i : Nat) (hnx : 0 < nx) (hi : i < nx * ny) :
    (tokenGrid nx i).2 < nx ∧ (tokenGrid nx i).1 < ny ∧
      (tokenGrid nx i).1 * nx + (tokenGrid nx i).2 = i := by
  unfold tokenGrid
  refine ⟨Nat.mod_lt _ hnx, Nat.div_lt_of_lt_mul hi, ?_⟩
  have := Nat.div_add_mod i nx
  rw [Nat.mul_comm] at this; exact this

/-- The last token of a `(j+1) × (k+1)` grid sits at row `k` and column `j`,
so `nx = x+1` and `ny = y+1` recover the grid dimensions from the decoder output. -/
theorem last_token_recovers_grid (j k : Nat) :
    ((j + 1) * (k + 1) - 1) / (j + 1) = k ∧
      ((j + 1) * (k + 1) - 1) % (j + 1) = j := by
  have heq : (j + 1) * (k + 1) - 1 = j + (j + 1) * k := by
    have := Nat.mul_add (j + 1) k 1; omega
  have hpos : 0 < j + 1 := Nat.succ_pos j
  rw [heq]
  constructor
  · rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt (Nat.lt_succ_self j)]
    omega
  · rw [Nat.add_mul_mod_self_left]
    exact Nat.mod_eq_of_lt (Nat.lt_succ_self j)

end Baloon.VisionEnc

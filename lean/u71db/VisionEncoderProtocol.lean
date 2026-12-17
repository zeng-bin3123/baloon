/-!
# MODULE: vision_encoder_protocol
SOURCES: tools/vision/ref_vision.cpp
Resident image encoder wire format: `ENC <image> <out>` -> `OK n nx ny ms` / `ERR msg`, SVE1 binary.

## Form template identifiers
- parse_enc (rfind ' ')          → `lastSplit` / `parseEnc`
- hdr[5] = {magic,n,nx,ny,n_embd} → `headerBytes`
- row i at (i % nx, i / nx)      → `gridPos`
- last decoder pos + 1           → `last_token_grid`
-/

namespace Ref.VisionEncoder

-- § line parsing

/-- Find the rightmost space (code 32) and split there; returns none when no space exists. -/
def lastSplit : List Nat → Option (List Nat × List Nat)
  | []      => none
  | c :: cs =>
    match lastSplit cs with
    | some (lhs, rhs) => some (c :: lhs, rhs)
    | none             => if c == 32 then some ([], cs) else none

/-- A space-free list yields no split. -/
theorem lastSplit_none :
    ∀ l : List Nat, (∀ y ∈ l, y ≠ 32) → lastSplit l = none := by
  intro l; induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro hall
    have hx : x ≠ 32 := hall x (List.mem_cons_self ..)
    have hxs : ∀ y ∈ xs, y ≠ 32 := fun y hy => hall y (List.mem_cons_of_mem x hy)
    simp only [lastSplit, ih hxs]
    simp [beq_iff_eq, hx]

/-- Splitting `img ++ [32] ++ out` recovers both halves when `out` has no spaces. -/
theorem lastSplit_append (out : List Nat) (h : ∀ y ∈ out, y ≠ 32) :
    ∀ img : List Nat, lastSplit (img ++ 32 :: out) = some (img, out) := by
  intro img; induction img with
  | nil =>
    simp only [List.nil_append, lastSplit, lastSplit_none _ h]
    simp [beq_iff_eq]
  | cons c cs ih => simp only [List.cons_append, lastSplit, ih]

/-- Parse the `ENC` remainder: split at the last space, reject when either half is empty.
    Uses List.length checks instead of isEmpty for a distinct implementation. -/
def parseEnc (l : List Nat) : Option (List Nat × List Nat) :=
  match lastSplit l with
  | none        => none
  | some (b, a) => if b.length == 0 || a.length == 0 then none else some (b, a)

/-- A well-formed `image<sp>output` line round-trips through parseEnc. -/
theorem parseEnc_roundtrip (x : Nat) (xs : List Nat) (y : Nat) (ys : List Nat)
    (h : ∀ z ∈ y :: ys, z ≠ 32) :
    parseEnc ((x :: xs) ++ 32 :: (y :: ys)) = some (x :: xs, y :: ys) := by
  unfold parseEnc
  rw [show (x :: xs) ++ 32 :: (y :: ys) = x :: (xs ++ 32 :: y :: ys) from rfl]
  rw [show lastSplit (x :: (xs ++ 32 :: y :: ys)) = some (x :: xs, y :: ys) from
        lastSplit_append (y :: ys) h (x :: xs)]
  simp [List.length]

/-- A leading space (empty image path) is rejected. -/
theorem parseEnc_empty_image (out : List Nat) (h : ∀ y ∈ out, y ≠ 32) :
    parseEnc (32 :: out) = none := by
  unfold parseEnc
  rw [show lastSplit (32 :: out) = some ([], out) from lastSplit_append out h []]
  simp [List.length]

-- § SVE1 file format

/-- The four-byte magic identifying an SVE1 embeddings file. -/
def sveMagic : Nat := 0x31455653

/-- The magic decomposes into the ASCII bytes S (83), V (86), E (69), 1 (49). -/
theorem sve_magic_bytes :
    sveMagic % 256 = 83 ∧ sveMagic / 256 % 256 = 86 ∧
    sveMagic / 65536 % 256 = 69 ∧ sveMagic / 16777216 = 49 := by
  unfold sveMagic; omega

/-- Five int32 fields: magic, n_tokens, nx, ny, n_embd. -/
def headerBytes : Nat := 20

/-- Byte count of a complete SVE1 file: header plus the embedding matrix in row-major float32. -/
def fileBytes (n nEmbd : Nat) : Nat := 20 + n * nEmbd * 4

/-- The header occupies exactly 20 bytes. -/
theorem header_is_20 : headerBytes = 20 := rfl

/-- Adding one token extends the file by one embedding row. -/
theorem fileBytes_succ (n nEmbd : Nat) :
    fileBytes (n + 1) nEmbd = fileBytes n nEmbd + 4 * nEmbd := by
  simp only [fileBytes]; ring

-- § grid

/-- Column-major position of token `i` on a grid of width `nx`: the pair (x, y). -/
def gridPos (nx i : Nat) : Nat × Nat := Prod.mk (i % nx) (i / nx)

/-- Token `i` of an `nx × ny` grid has in-bounds coordinates that reconstruct `i`. -/
theorem gridPos_in_bounds (nx ny i : Nat) (hnx : 0 < nx) (hi : i < nx * ny) :
    (gridPos nx i).1 < nx ∧ (gridPos nx i).2 < ny ∧
    (gridPos nx i).2 * nx + (gridPos nx i).1 = i := by
  simp only [gridPos]
  refine ⟨Nat.mod_lt i hnx, Nat.div_lt_of_lt_mul hi, ?_⟩
  have key := Nat.div_add_mod i nx
  linarith [Nat.mul_comm nx (i / nx)]

/-- The last token of a `(j+1) × (k+1)` grid sits at corner `(j, k)`,
    so `nx = x+1` and `ny = y+1` recover the grid dimensions. -/
theorem last_token_grid (j k : Nat) :
    ((j + 1) * (k + 1) - 1) % (j + 1) = j ∧
    ((j + 1) * (k + 1) - 1) / (j + 1) = k := by
  have hpos : 0 < j + 1 := Nat.succ_pos j
  have key : (j + 1) * (k + 1) - 1 = j + (j + 1) * k := by
    have : (j + 1) * (k + 1) = (j + 1) * k + (j + 1) := by ring
    omega
  rw [key]
  exact ⟨by rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt (Nat.lt_succ_self j),
         by rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt (Nat.lt_succ_self j)]; omega⟩

end Ref.VisionEncoder

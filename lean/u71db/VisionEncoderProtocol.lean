/-!
# MODULE: vision_encoder_protocol
SOURCES: tools/vision/ref_vision.cpp
Wire format and command handling of the resident image encoder.
-/

namespace Baloon.VisionEnc

-- § command parsing: split at the rightmost separator

/-- Scan for the rightmost occurrence of sentinel `sep` in a byte list. -/
def rfindSplit (sep : Nat) : List Nat → Option (List Nat × List Nat)
  | [] => none
  | c :: cs =>
    match rfindSplit sep cs with
    | some (pfx, sfx) => some (c :: pfx, sfx)
    | none => if c = sep then some ([], cs) else none

/-- Without any separator the scan yields nothing. -/
theorem rfindSplit_none_of_absent (sep : Nat) :
    ∀ l : List Nat, (∀ c ∈ l, c ≠ sep) → rfindSplit sep l = none := by
  intro l; induction l with
  | nil => intro _; rfl
  | cons c cs ih =>
    intro h
    have hc : c ≠ sep := h c (by simp)
    have hcs : ∀ x ∈ cs, x ≠ sep := fun x hx => h x (by simp [hx])
    simp [rfindSplit, ih hcs, hc]

/-- A suffix free of `sep` makes the scan recover the two parts exactly. -/
theorem rfindSplit_recovers (sep : Nat) (sfx : List Nat) (hsfx : ∀ c ∈ sfx, c ≠ sep) :
    ∀ pfx : List Nat, rfindSplit sep (pfx ++ sep :: sfx) = some (pfx, sfx) := by
  intro pfx; induction pfx with
  | nil => simp [rfindSplit, rfindSplit_none_of_absent sep sfx hsfx]
  | cons x xs ih => simp [rfindSplit, ih]

/-- Parse an ENC argument: both image path and output path must be nonempty. -/
def parseCommand (arg : List Nat) : Option (List Nat × List Nat) :=
  match rfindSplit 32 arg with
  | none => none
  | some (img, out) => if img.isEmpty || out.isEmpty then none else some (img, out)

/-- Well-formed arguments round-trip through the parser. -/
theorem parseCommand_ok (a : Nat) (as_ : List Nat) (b : Nat) (bs : List Nat)
    (hsep : ∀ c ∈ b :: bs, c ≠ 32) :
    parseCommand ((a :: as_) ++ 32 :: (b :: bs)) = some (a :: as_, b :: bs) := by
  have hr := rfindSplit_recovers 32 (b :: bs) hsep (a :: as_)
  simp only [List.cons_append] at hr
  simp [parseCommand, hr]

/-- An empty image path is rejected (separator at position 0). -/
theorem parseCommand_rejects_empty_img (out : List Nat) (h : ∀ c ∈ out, c ≠ 32) :
    parseCommand (32 :: out) = none := by
  simp [parseCommand, rfindSplit, rfindSplit_none_of_absent 32 out h]

-- § SVE1 binary container

/-- The four-byte magic identifying an SVE1 file. -/
def sveHeaderMagic : Nat := 0x31455653

/-- The magic decomposes to ASCII bytes S(83), V(86), E(69), 1(49) in little-endian order. -/
theorem sveHeaderMagic_le_bytes :
    sveHeaderMagic % 256 = 83 ∧ sveHeaderMagic / 256 % 256 = 86 ∧
    sveHeaderMagic / 65536 % 256 = 69 ∧ sveHeaderMagic / 16777216 = 49 := by decide

/-- Five int32 fields precede the embedding data. -/
def headerSize : Nat := 5 * 4

/-- Byte count of a complete SVE1 file with `nTok` tokens of width `dim`. -/
def totalFileSize (nTok dim : Nat) : Nat := headerSize + 4 * nTok * dim

/-- The header occupies exactly 20 bytes. -/
theorem headerSize_value : headerSize = 20 := by decide

/-- Adding one token grows the file by exactly one row. -/
theorem totalFileSize_step (n d : Nat) :
    totalFileSize (n + 1) d = totalFileSize n d + 4 * d := by
  unfold totalFileSize headerSize
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one]
  omega

-- § rectangular grid indexing

/-- Map a linear token index to its (column, row) cell in a grid of width `w`. -/
def tokenCell (w idx : Nat) : Nat × Nat := (idx % w, idx / w)

/-- Every cell sits inside the grid and its coordinates reconstruct the original index. -/
theorem tokenCell_valid (w h idx : Nat) (hw : 0 < w) (hi : idx < w * h) :
    (tokenCell w idx).1 < w ∧ (tokenCell w idx).2 < h ∧
    (tokenCell w idx).2 * w + (tokenCell w idx).1 = idx := by
  unfold tokenCell
  refine ⟨Nat.mod_lt _ hw, Nat.div_lt_of_lt_mul hi, ?_⟩
  have h := Nat.div_add_mod idx w
  rw [Nat.mul_comm] at h
  exact h

/-- The bottom-right corner of a `(c+1) × (r+1)` grid sits at `(c, r)`,
    so `nx = col+1` and `ny = row+1` recover the grid dimensions. -/
theorem gridFromLast (c r : Nat) :
    ((c + 1) * (r + 1) - 1) % (c + 1) = c ∧
    ((c + 1) * (r + 1) - 1) / (c + 1) = r := by
  have key : (c + 1) * (r + 1) - 1 = c + (c + 1) * r := by
    have := Nat.mul_add (c + 1) r 1; omega
  rw [key]
  exact ⟨by rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt (Nat.lt_succ_self c),
         by rw [Nat.add_mul_div_left _ _ (Nat.succ_pos c), Nat.div_eq_of_lt (Nat.lt_succ_self c)]; omega⟩

end Baloon.VisionEnc

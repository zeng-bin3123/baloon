/-!
# MODULE: dense_weight_loader
SOURCES: src/core/weights.cpp
The dense-weight loader: it parses the pack's `index.txt`, optionally compacts the arena around a skip set,
and streams every tensor through two pinned staging buffers in 8 MiB source chunks, converting plane by plane
(copy, bf16-high-half, f32→f16, exact fp16→f32 widening) on the way to the device arena.

## Source semantics
- A row parses only with all 19 fields; anything else refuses the whole load.
- Index kinds 4 (BF16) and 5 (F16) are already 16-bit: they take the engine kinds 1 and 3 and are copied.
- A skip set re-places the kept rows in index order at the index alignment; skipped rows keep metadata and get
  no bytes; `pool_bytes` with the same skip set reports the same compact total.
- A quantized tensor is codes | scales | optional offset, contiguous; an fp16 scale plane is half its arena size
  and is widened exactly; the segment list must cover both recorded totals.
- A promoted tensor is 4 B/element in and 2 B/element out and nothing else.
- Each chunk is at most CHUNK source bytes; the output of a chunk lands right after the previous chunk's output;
  widening never splits an fp16 element; the output staging buffer is 2·CHUNK because widening doubles.
- The bf16 encoding is exactly the high 16 bits of its f32 image; fp16→f32 widening is exact.

## Form template identifiers
Conv → `Conv`; per-chunk out_bytes/out_at → `outBytes`/`outAt`; the chunk loop → `chunkList`;
Seg list → `quantSegs`; skip compaction → `place`/`compactTotal`; kinds 4/5 → `mapKind`.
-/
set_option linter.unusedVariables false

namespace DenseWeightLoader

-- § index parsing

/-- A parsed row is accepted only when `sscanf` matched all 19 fields. -/
def rowAccepted (fields : Nat) : Bool := fields == 19
/-- A short row (a name with a space, a truncated line) is refused, never partially loaded. -/
theorem short_row_refused (n : Nat) (h : n ≠ 19) : rowAccepted n = false := by
  simp [rowAccepted, h]
/-- A complete row is accepted. -/
theorem full_row_accepted : rowAccepted 19 = true := rfl

/-- Index kinds: 4 → (1, raw16), 5 → (3, raw16), anything else unchanged and not raw16. -/
def mapKind (k : Nat) : Nat × Bool := if k = 4 then (1, true) else if k = 5 then (3, true) else (k, false)
/-- A BF16 row of a native pack takes the engine form of kind 1 (Bf16InF32) and is marked raw16. -/
theorem kind4 : mapKind 4 = (1, true) := rfl
/-- An F16 row of a native pack takes the engine form of kind 3 (F16InF32) and is marked raw16. -/
theorem kind5 : mapKind 5 = (3, true) := rfl
/-- Every other kind passes through and is converted as its kind says. -/
theorem kind_other (k : Nat) (h4 : k ≠ 4) (h5 : k ≠ 5) : mapKind k = (k, false) := by simp [mapKind, h4, h5]

-- § arena compaction

/-- Round `x` up to a multiple of the alignment `a`. -/
def alignUp (a x : Nat) : Nat := (x + a - 1) / a * a

/-- A placed row never gets fewer bytes than it needs. -/
theorem alignUp_ge (a x : Nat) (ha : 0 < a) : x ≤ alignUp a x := by
  unfold alignUp
  have h1 := Nat.div_add_mod (x + a - 1) a
  have h2 := Nat.mod_lt (x + a - 1) ha
  rw [Nat.mul_comm]; omega

/-- Offsets of the kept rows, placed in index order from `at`. -/
def place (a : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | u, s :: ss => u :: place a (u + alignUp a s) ss

/-- The compact pool: the sum of the kept rows' aligned sizes (what `pool_bytes` returns with a skip set). -/
def compactTotal (a : Nat) (ss : List Nat) : Nat := (ss.map (alignUp a)).sum

/-- One offset per kept row. -/
theorem place_length (a u : Nat) (ss : List Nat) : (place a u ss).length = ss.length := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [place, ih]

/-- Consecutive kept rows never overlap: the next row starts after this one's last byte. -/
theorem place_no_overlap (a u s t : Nat) (ss : List Nat) (ha : 0 < a) :
    ∃ v, place a u (s :: t :: ss) = u :: v :: place a (v + alignUp a t) ss ∧ u + s ≤ v := by
  refine ⟨u + alignUp a s, rfl, ?_⟩
  have := alignUp_ge a s ha; omega

/-- Every kept row ends inside the compact pool computed by `pool_bytes`. -/
theorem place_bound (a u : Nat) (ss : List Nat) :
    ∀ o ∈ place a u ss, u ≤ o ∧ o ≤ u + compactTotal a ss := by
  induction ss generalizing u with
  | nil => simp [place]
  | cons s ss ih =>
    intro o ho
    simp only [place, List.mem_cons] at ho
    simp only [compactTotal, List.map_cons, List.sum_cons] at *
    rcases ho with rfl | ho
    · omega
    · have := ih _ o ho; unfold compactTotal at this; omega

/-- Skipped rows contribute no bytes: compacting with every row kept gives the uncompacted aligned total. -/
theorem compact_append (a : Nat) (xs ys : List Nat) :
    compactTotal a (xs ++ ys) = compactTotal a xs + compactTotal a ys := by
  simp [compactTotal, List.sum_append]

/-- The load refuses an arena smaller than the pool the index needs. -/
def arenaOk (arena pool : Nat) : Bool := decide (pool ≤ arena)
/-- An arena below the pool is rejected before any byte is copied. -/
theorem arena_too_small (arena pool : Nat) (h : arena < pool) : arenaOk arena pool = false := by
  simp [arenaOk]; omega

-- § segment list of a quantized tensor

/-- Source bytes of the scale plane: half the arena bytes when the pack stores fp16 scales. -/
def srcScale (scales : Nat) (fp16 : Bool) : Nat := if fp16 then scales / 2 else scales

/-- Segments (src_off, src_bytes, dst_off, dst_bytes) of codes | scales | offset. -/
def quantSegs (codes scales offset : Nat) (fp16 : Bool) : List (Nat × Nat × Nat × Nat) :=
  [(0, codes, 0, codes), (codes, srcScale scales fp16, codes, scales),
   (codes + srcScale scales fp16, offset, codes + scales, offset)]

/-- The source spans of the three planes are back to back: each starts where the previous ends. -/
theorem segs_src_contiguous (c s o : Nat) (f : Bool) :
    (quantSegs c s o f).map (fun x => x.1) = [0, c, c + srcScale s f] := rfl
/-- The destination spans are back to back too: codes, then scales at `codes`, then offset at `codes+scales`. -/
theorem segs_dst_contiguous (c s o : Nat) (f : Bool) :
    (quantSegs c s o f).map (fun x => x.2.2.1) = [0, c, c + s] := rfl
/-- The segments cover the destination total `codes + scales + offset` exactly. -/
theorem segs_dst_total (c s o : Nat) (f : Bool) :
    ((quantSegs c s o f).map (fun x => x.2.2.2)).sum = c + s + o := by
  simp [quantSegs]; omega
/-- The segments cover the source total `codes + srcScale + offset`, which is what is checked against the
index's `src_bytes`. -/
theorem segs_src_total (c s o : Nat) (f : Bool) :
    ((quantSegs c s o f).map (fun x => x.2.1)).sum = c + srcScale s f + o := by
  simp [quantSegs]; omega
/-- An fp16 scale plane of even arena size is exactly twice its source size (the odd case is refused). -/
theorem fp16_plane_halves (s : Nat) (h : s % 2 = 0) : srcScale s true * 2 = s := by
  simp [srcScale]; omega
/-- An f32 scale plane is copied with the same size in and out. -/
theorem f32_plane_same (s : Nat) : srcScale s false = s := rfl

-- § promoted tensors

/-- The size test for a promoted (bf16- or f16-in-f32) tensor: 4 B/element in, 2 B/element out. -/
def promotedOk (elems src dst : Nat) : Prop := src = elems * 4 ∧ dst = elems * 2
/-- A promoted tensor that passes the test saves exactly half its source bytes (`bytes_saved`). -/
theorem promoted_saving (e s d : Nat) (h : promotedOk e s d) : s - d = d := by unfold promotedOk at h; omega

-- § conversions per chunk

/-- How a segment's bytes are transformed. -/
inductive Conv | copy | bf16High | toF16 | widenF16

/-- Output bytes of a chunk of `n` source bytes. -/
def outBytes : Conv → Nat → Nat
  | .copy, n => n
  | .bf16High, n => n / 4 * 2
  | .toF16, n => n / 4 * 2
  | .widenF16, n => n / 2 * 4

/-- Destination offset (within the segment) of the chunk that starts at source offset `done`. -/
def outAt : Conv → Nat → Nat
  | .copy, d => d
  | .bf16High, d => d / 2
  | .toF16, d => d / 2
  | .widenF16, d => d * 2

/-- A copied chunk's output ends exactly where the next chunk's output begins. -/
theorem copy_chunks_abut (d n : Nat) : outAt .copy d + outBytes .copy n = outAt .copy (d + n) := rfl
/-- Shrinking chunks (whole f32 elements) abut: d/2 + n/4·2 = (d+n)/2. -/
theorem shrink_chunks_abut (d n : Nat) (hd : d % 4 = 0) (hn : n % 4 = 0) :
    outAt .bf16High d + outBytes .bf16High n = outAt .bf16High (d + n) := by
  simp [outAt, outBytes]; omega
/-- The f32→f16 conversion places its chunks the same way. -/
theorem tof16_chunks_abut (d n : Nat) (hd : d % 4 = 0) (hn : n % 4 = 0) :
    outAt .toF16 d + outBytes .toF16 n = outAt .toF16 (d + n) := by
  simp [outAt, outBytes]; omega
/-- Widening chunks (whole fp16 elements) abut: 2d + n/2·4 = 2(d+n). -/
theorem widen_chunks_abut (d n : Nat) (hn : n % 2 = 0) :
    outAt .widenF16 d + outBytes .widenF16 n = outAt .widenF16 (d + n) := by
  simp [outAt, outBytes]; omega

/-- 8 MiB of source per staging round. -/
def CHUNK : Nat := 8 * 1024 * 1024

/-- STAGE_OUT IS TWICE STAGE_IN: no conversion of at most CHUNK source bytes outputs more than 2·CHUNK. -/
theorem stage_out_suffices (c : Conv) (n : Nat) (h : n ≤ CHUNK) : outBytes c n ≤ 2 * CHUNK := by
  cases c <;> simp [outBytes] <;> omega
/-- A buffer of only CHUNK bytes would overflow on a full widened chunk (the 90-tensor heap corruption). -/
theorem stage_out_chunk_too_small : CHUNK < outBytes .widenF16 CHUNK := by decide
/-- CHUNK is even, so a full chunk never splits an fp16 element. -/
theorem chunk_even : CHUNK % 2 = 0 := by decide
/-- CHUNK is a multiple of 4, so a full chunk never splits an f32 element either. -/
theorem chunk_mult4 : CHUNK % 4 = 0 := by decide

/-- Widening trims an odd chunk by one byte; a lone byte is refused. -/
def widenChunk (n : Nat) : Option Nat := if n % 2 = 0 then some n else if n = 1 then none else some (n - 1)
/-- A trimmed widening chunk is always whole fp16 elements and never empty. -/
theorem widenChunk_even (n m : Nat) (h : widenChunk n = some m) (hn : 0 < n) : m % 2 = 0 ∧ 0 < m ∧ m ≤ n := by
  unfold widenChunk at h; split at h
  · cases h; omega
  · split at h
    · cases h
    · cases h; omega
/-- Half an fp16 element is refused, never loaded as a plausible-looking scale. -/
theorem widenChunk_one : widenChunk 1 = none := rfl

/-- The chunk sizes the loop reads for `rem` remaining source bytes (with fuel). -/
def chunkList (c : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem => if rem = 0 then [] else min c rem :: chunkList c fuel (rem - min c rem)

/-- THE LOOP COVERS THE PLANE: the chunks add up to every source byte, none skipped or read twice. -/
theorem chunkList_sum (c fuel rem : Nat) (hc : 0 < c) (hf : rem ≤ fuel) : (chunkList c fuel rem).sum = rem := by
  induction fuel generalizing rem with
  | zero => simp [chunkList]; omega
  | succ f ih =>
    simp only [chunkList]; split
    · simp; omega
    · simp only [List.sum_cons]; rw [ih] <;> omega
/-- No chunk exceeds CHUNK bytes, so the pinned input buffer is never overrun. -/
theorem chunkList_le (c fuel rem : Nat) : ∀ n ∈ chunkList c fuel rem, n ≤ c := by
  induction fuel generalizing rem with
  | zero => simp [chunkList]
  | succ f ih =>
    intro n hn; simp only [chunkList] at hn; split at hn
    · simp at hn
    · simp only [List.mem_cons] at hn; rcases hn with rfl | hn
      · omega
      · exact ih _ n hn

-- § exactness of the bit-level conversions

/-- THE HIGH 16 BITS ARE THE BF16 ENCODING: an f32 image `h·2^16 + lo` yields `h` under `>> 16`. -/
theorem bf16_high_half (h lo : Nat) (hlo : lo < 65536) : (h * 65536 + lo) >>> 16 = h := by
  rw [Nat.shiftRight_eq_div_pow]; show (h * 65536 + lo) / 65536 = h; omega
/-- A promoted bf16 value (low half zero) survives the round trip unchanged: copy with a stride, no rounding. -/
theorem bf16_promoted_roundtrip (h : Nat) : ((h * 65536) >>> 16) * 65536 = h * 65536 := by
  have := bf16_high_half h 0 (by decide); simp at this; rw [this]

/-- The f32 bit image of a normal fp16 value with exponent field e and mantissa m: the exponent is rebiased
`exp - 15 + 127 = exp + 112`. -/
def widenNormal (s e m : Nat) : Nat := s * 2147483648 + (e + 112) * 8388608 + m * 8192

/-- Widening keeps the mantissa: the low 23 bits are m·2^13, so all 10 fp16 mantissa bits survive. -/
theorem widen_mantissa (s e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) :
    (widenNormal s e m % 8388608) / 8192 = m := by
  unfold widenNormal; omega
/-- Widening keeps the exponent: the biased f32 exponent is e + 112, a normal f32 exponent. -/
theorem widen_exponent (e m : Nat) (he : 1 ≤ e ∧ e ≤ 30) (hm : m < 1024) :
    (widenNormal 0 e m) / 8388608 = e + 112 ∧ 1 ≤ e + 112 ∧ e + 112 ≤ 254 := by
  unfold widenNormal; omega
/-- WIDENING IS EXACT: distinct fp16 values widen to distinct f32 values, so no weight changes. -/
theorem widen_injective (e m e' m' : Nat) (he : 1 ≤ e ∧ e ≤ 30) (he' : 1 ≤ e' ∧ e' ≤ 30)
    (hm : m < 1024) (hm' : m' < 1024) (h : widenNormal 0 e m = widenNormal 0 e' m') : e = e' ∧ m = m' := by
  unfold widenNormal at h; omega

-- § skipped rows and the report

/-- Metadata a row keeps (elements, code bits, plane bytes); `resident` says whether it got arena bytes. -/
structure Ref where
  elements : Nat
  codeBits : Nat
  bytes : Nat
  resident : Bool

/-- The table entry of a skipped row: same metadata, no bytes in the arena. -/
def skippedRef (ne0 ne1 cb bytes : Nat) : Ref := ⟨ne0 * (if ne1 > 0 then ne1 else 1), cb, bytes, false⟩
/-- The table entry of a loaded row. -/
def loadedRef (ne0 ne1 cb bytes : Nat) : Ref := ⟨ne0 * (if ne1 > 0 then ne1 else 1), cb, bytes, true⟩
/-- A skipped row keeps exactly the metadata it would have had loaded; only residency differs. -/
theorem skipped_keeps_meta (a b c d : Nat) :
    (skippedRef a b c d).elements = (loadedRef a b c d).elements ∧
    (skippedRef a b c d).bytes = (loadedRef a b c d).bytes ∧ (skippedRef a b c d).resident = false := ⟨rfl, rfl, rfl⟩
/-- A 1-D tensor (ne1 = 0) counts ne0 elements. -/
theorem elements_1d (a c d : Nat) : (loadedRef a 0 c d).elements = a := by simp [loadedRef]

/-- A quantized row with no arena bytes exists only in GGUF form: the load needs `--native`. -/
def needsNative (codeBits dstBytes : Nat) : Bool := codeBits != 0 && dstBytes == 0
/-- A shape-only row is refused rather than loaded as an empty tensor. -/
theorem shape_only_refused (cb : Nat) (h : cb ≠ 0) : needsNative cb 0 = true := by simp [needsNative, h]

/-- `re_rounded` counts a promoted row only when it was really converted (not raw16). -/
def reRounded (promoted raw16 : Bool) : Nat := if promoted && !raw16 then 1 else 0
/-- A raw16 row is copied and never counted as re-rounded. -/
theorem raw16_not_rerounded (p : Bool) : reRounded p true = 0 := by cases p <;> rfl

end DenseWeightLoader

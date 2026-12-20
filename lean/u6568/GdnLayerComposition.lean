/-!
# GdnLayerComposition — the unit's model of src/core/layer.cpp

Each definition below mirrors one C++ routine of this unit as written in layer.cpp (the cursor walk
`Cursor::take`, `plane_ptrs`, `sform_of` / `s2_accept` / `gemv_quantized`, `stage_runs`,
`rope_row_ok`, `dump_vs_off` / `dump_kpool_off`, `doorbell_bytes`, `moe_k_ok`), and each theorem
shows that the code meets the corresponding statement of the GdnLayerComposition theory.
-/
namespace Baloon.GdnCompose

-- § Cursor::take — `next = align_up16(used + count * size)`

/-- `align_up16` as the mask `(n + 15) & ~15`: clear the low four bits of `n + 15`. -/
def roundUp16 (n : Nat) : Nat := n + 15 - (n + 15) % 16

theorem roundUp16_props (n : Nat) :
    n ≤ roundUp16 n ∧ roundUp16 n % 16 = 0 ∧ roundUp16 n < n + 16 := by
  unfold roundUp16; omega

theorem roundUp16_fix (n : Nat) (h : n % 16 = 0) : roundUp16 n = n := by
  unfold roundUp16; omega

/-- From an aligned cursor, rounding `used + p` equals `used + round(p)`: the code's moving cursor
and the theory's sum of rounded parts agree. -/
theorem roundUp16_shift (u p : Nat) (hu : u % 16 = 0) : roundUp16 (u + p) = u + roundUp16 p := by
  unfold roundUp16; omega

/-- The cursor end after `take`-ing every part in order (`total_of` / `*_bytes`). -/
def cursorEnd : List Nat → Nat → Nat
  | [], u => u
  | p :: ps, u => cursorEnd ps (roundUp16 (u + p))

/-- The offsets `take` returns (`carve` stores them in `Regions::off`). -/
def cursorOffs : List Nat → Nat → List Nat
  | [], _ => []
  | p :: ps, u => u :: cursorOffs ps (roundUp16 (u + p))

def roundedSum : List Nat → Nat
  | [] => 0
  | p :: ps => roundUp16 p + roundedSum ps

theorem cursorEnd_eq (ps : List Nat) (u : Nat) (hu : u % 16 = 0) :
    cursorEnd ps u = u + roundedSum ps := by
  induction ps generalizing u with
  | nil => simp [cursorEnd, roundedSum]
  | cons p ps ih =>
    have h1 := roundUp16_shift u p hu
    have h2 := (roundUp16_props (u + p)).2.1
    simp only [cursorEnd, roundedSum]
    rw [ih _ h2, h1]; omega

theorem cursorEnd_ge (ps : List Nat) (u : Nat) : u ≤ cursorEnd ps u := by
  induction ps generalizing u with
  | nil => simp [cursorEnd]
  | cons p ps ih =>
    have := (roundUp16_props (u + p)).1
    have := ih (roundUp16 (u + p))
    simp only [cursorEnd]; omega

theorem cursorOffs_len (ps : List Nat) (u : Nat) : (cursorOffs ps u).length = ps.length := by
  induction ps generalizing u with
  | nil => simp [cursorOffs]
  | cons p ps ih => simp [cursorOffs, ih]

theorem cursorOffs_ge (ps : List Nat) (u : Nat) : ∀ o ∈ cursorOffs ps u, u ≤ o := by
  induction ps generalizing u with
  | nil => simp [cursorOffs]
  | cons p ps ih =>
    intro o ho
    simp only [cursorOffs, List.mem_cons] at ho
    cases ho with
    | inl h => omega
    | inr h =>
      have := ih _ o h
      have := (roundUp16_props (u + p)).1
      omega

theorem cursorOffs_aligned (ps : List Nat) (u : Nat) (hu : u % 16 = 0) :
    ∀ o ∈ cursorOffs ps u, o % 16 = 0 := by
  induction ps generalizing u with
  | nil => simp [cursorOffs]
  | cons p ps ih =>
    intro o ho
    simp only [cursorOffs, List.mem_cons] at ho
    cases ho with
    | inl h => rw [h]; exact hu
    | inr h => exact ih _ (roundUp16_props (u + p)).2.1 o h

/-- Every carved region ends at or before the cursor end (the arena `*_bytes`). -/
theorem cursor_regions_fit (ps : List Nat) (u : Nat) :
    ∀ x ∈ (cursorOffs ps u).zip ps, x.1 + x.2 ≤ cursorEnd ps u := by
  induction ps generalizing u with
  | nil => simp [cursorOffs]
  | cons p ps ih =>
    intro x hx
    simp only [cursorOffs, List.zip_cons_cons, List.mem_cons] at hx
    have hr := (roundUp16_props (u + p)).1
    have he := cursorEnd_ge ps (roundUp16 (u + p))
    cases hx with
    | inl h => rw [h]; simp only [cursorEnd]; omega
    | inr h => have := ih _ x h; simp only [cursorEnd]; exact this

/-- Carved regions never overlap: each ends before any later one starts. -/
theorem cursor_regions_disjoint (ps : List Nat) (u : Nat) :
    List.Pairwise (fun a b : Nat × Nat => a.1 + a.2 ≤ b.1) ((cursorOffs ps u).zip ps) := by
  induction ps generalizing u with
  | nil => simp [cursorOffs]
  | cons p ps ih =>
    simp only [cursorOffs, List.zip_cons_cons, List.pairwise_cons]
    refine ⟨fun b hb => ?_, ih _⟩
    have := cursorOffs_ge ps (roundUp16 (u + p)) b.1 (List.of_mem_zip hb).1
    have := (roundUp16_props (u + p)).1
    omega

/-- `q8k_bytes`: 292-byte blocks of 256 elements. -/
def q8kElemsPerBlock : Nat := 256   -- Q8K_ELEMS_PER_BLOCK
def q8kBytesPerBlock : Nat := 292   -- Q8K_BYTES_PER_BLOCK: f32 d + 256 int8 + 16 int16 sums
def q8kSize (n : Nat) : Nat := n / q8kElemsPerBlock * q8kBytesPerBlock

theorem q8kSize_whole (m : Nat) : q8kSize (256 * m) = 292 * m := by
  unfold q8kSize q8kElemsPerBlock q8kBytesPerBlock; omega

/-- `gdn_arena_sizes`, in carve order (16 parts; `d_conv = 0` guarded as in the code). -/
def gdnArena (e cc vd vh ss dc : Nat) : List Nat :=
  [q8kSize e, e / 32 * 34, e * 2, cc * 4, cc * 4, cc * 4, vh * 4, vh * 4, vh * 4, vh * ss * 4,
   vd * 4, vd * 4, q8kSize vd, vd / 32 * 34, ss * vh * ss * 4, cc * (dc - 1) * 4]

theorem gdnArena_sound (e cc vd vh ss dc : Nat) :
    (cursorOffs (gdnArena e cc vd vh ss dc) 0).length = 16 ∧
    cursorEnd (gdnArena e cc vd vh ss dc) 0 = roundedSum (gdnArena e cc vd vh ss dc) ∧
    (∀ o ∈ cursorOffs (gdnArena e cc vd vh ss dc) 0, o % 16 = 0) := by
  refine ⟨?_, ?_, cursorOffs_aligned _ 0 rfl⟩
  · rw [cursorOffs_len]; rfl
  · have := cursorEnd_eq (gdnArena e cc vd vh ss dc) 0 rfl; omega

-- § plane_ptrs

structure Tensor where
  bits : Nat
  codes : Nat
  scales : Nat
  offset : Nat
  bytes : Nat
  hasOffset : Bool
  groupElems : Nat
  codeBias : Int
  native : Bool
  wantsQ8k : Bool

/-- `plane_ptrs`: the three starts, or refusal. -/
def planeStarts (t : Tensor) : Option (Nat × Nat × Nat) :=
  if (t.bits = 2 ∨ t.bits = 4 ∨ t.bits = 8) ∧ t.codes ≠ 0 ∧ t.scales ≠ 0 ∧
     t.codes + t.scales + t.offset = t.bytes ∧ t.hasOffset = decide (t.offset ≠ 0)
  then some (0, t.codes, t.codes + t.scales) else none

theorem planeStarts_tile (t : Tensor) (a b c : Nat) (h : planeStarts t = some (a, b, c)) :
    a = 0 ∧ b = t.codes ∧ c = b + t.scales ∧ c + t.offset = t.bytes ∧
    (t.hasOffset = false ↔ t.offset = 0) := by
  unfold planeStarts at h
  split at h
  · rename_i hc
    obtain ⟨_, _, _, hs, ho⟩ := hc
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    refine ⟨rfl, rfl, rfl, by omega, ?_⟩
    rw [ho]; simp
  · exact absurd h (by simp)

/-- The width bug: doubling a nonempty fp16 scale plane makes `plane_ptrs` refuse. -/
theorem planeStarts_width_bug (t : Tensor) (hs : t.scales ≠ 0) (h : planeStarts t ≠ none) :
    planeStarts { t with scales := 2 * t.scales } = none := by
  unfold planeStarts at h ⊢
  split at h
  · rename_i hc
    obtain ⟨_, _, _, hsum, _⟩ := hc
    rw [if_neg]
    intro hc'
    obtain ⟨_, _, _, hsum', _⟩ := hc'
    simp only at hsum'
    omega
  · exact absurd rfl h

-- § sform_of, s2_accept, gemv_quantized

inductive Path where
  | native
  | s2q80
  | legacyQ80
  | q8k
  deriving DecidableEq, Repr

def sform (t : Tensor) : Path :=
  if t.native then .native else if t.bits = 2 then .s2q80 else if t.wantsQ8k then .q8k else .legacyQ80

/-- `s2_accept` as coded. -/
def s2Ok (t : Tensor) : Bool := !t.hasOffset && t.groupElems == 64 && t.codeBias == -1

/-- `gemv_quantized`: planes first, then the path, then the S2 guard. -/
def gemvPath (t : Tensor) : Option Path :=
  match planeStarts t with
  | none => none
  | some _ => if sform t = .s2q80 ∧ s2Ok t = false then none else some (sform t)

theorem gemvPath_s2_guard (t : Tensor) (h : gemvPath t = some .s2q80) :
    t.hasOffset = false ∧ t.groupElems = 64 ∧ t.codeBias = -1 := by
  unfold gemvPath at h
  split at h
  · simp at h
  · split at h
    · simp at h
    · rename_i hn
      simp only [Option.some.injEq] at h
      have hok : s2Ok t = true := by
        cases hb : s2Ok t
        · exact absurd ⟨h, hb⟩ hn
        · rfl
      unfold s2Ok at hok
      simp at hok
      exact ⟨hok.1.1, hok.1.2, hok.2⟩

theorem gemvPath_needs_planes (t : Tensor) (h : planeStarts t = none) : gemvPath t = none := by
  unfold gemvPath; rw [h]

theorem sform_bits2_not_q8k (t : Tensor) (h : t.bits = 2) : sform t ≠ .q8k := by
  unfold sform; cases t.native <;> simp [h]

theorem sform_legacy (t : Tensor) (hn : t.native = false) (hk : t.wantsQ8k = false) :
    sform t = .legacyQ80 ∨ sform t = .s2q80 := by
  unfold sform
  by_cases h2 : t.bits = 2 <;> simp [hn, hk, h2]

theorem sform_kquant (t : Tensor) (hn : t.native = false) (h2 : t.bits ≠ 2) (hk : t.wantsQ8k = true) :
    sform t = .q8k := by
  unfold sform; simp [hn, h2, hk]

theorem sform_native (t : Tensor) : sform t = .native ↔ t.native = true := by
  unfold sform
  cases t.native <;> simp
  split <;> (try split) <;> simp

theorem sform_needs_manifest (t : Tensor) (hn : t.native = false) (h8 : t.bits = 8) :
    sform { t with wantsQ8k := true } ≠ sform { t with wantsQ8k := false } := by
  unfold sform; simp [hn, h8]

-- § stage_runs / block_layer_pre stage_mask

def stageRuns (pfx half i : Nat) : Bool :=
  if pfx > 0 then decide (i < pfx) else if i ≤ 2 then (half == 0 || half == 1) else (half == 0 || half == 2)

def stageMask (pfx half : Nat) : Nat :=
  (List.range 5).foldl (fun m i => if stageRuns pfx half i then m + 2 ^ i else m) 0

theorem stageRuns_prefix (pfx half i : Nat) (hp : 0 < pfx) : stageRuns pfx half i = true ↔ i < pfx := by
  unfold stageRuns; simp [hp]

theorem stageMask_halves :
    stageMask 0 0 = 31 ∧ stageMask 0 1 = 7 ∧ stageMask 0 2 = 24 := by decide

theorem stage_halves_split : ∀ i, i < 5 → (stageRuns 0 1 i = true ↔ ¬ stageRuns 0 2 i = true) := by decide

-- § rope_row_ok (overflow-free form used by qsa_layer)

def ropeOk (pb p m : Int) : Bool := decide (0 ≤ pb) && decide (0 ≤ p) && decide (pb < m) && decide (p < m - pb)

theorem ropeOk_iff (pb p m : Int) : ropeOk pb p m = true ↔ 0 ≤ pb ∧ 0 ≤ p ∧ pb + p < m := by
  unfold ropeOk; simp; omega

-- § dump_vs_off, dump_kpool_off, dump_stride_floats

/-- The `dump_slot` length table: n, n, hc, hc, a, nvk, nvk, 8 (ids/step), nvk, nvk, nvk. -/
def slotLens (n hc a nvk : Nat) : List Nat := [n, n, hc, hc, a, nvk, nvk, 8, nvk, nvk, nvk]

def lsum : List Nat → Nat
  | [] => 0
  | x :: xs => x + lsum xs

/-- `dump_stride_floats`: where the last slot ends. -/
def strideF (n hc a nvk : Nat) : Nat := lsum (slotLens n hc a nvk)
/-- `dump_vs_off`: the start of slot 7. -/
def vsAt (n hc a nvk : Nat) : Nat := lsum ((slotLens n hc a nvk).take 7)
/-- `dump_kpool_off`: the end of slot 7. -/
def kpoolAt (n hc a nvk : Nat) : Nat := lsum ((slotLens n hc a nvk).take 8)

theorem dump_kpool_dead (n hc a nvk : Nat) :
    vsAt n hc a nvk ≤ kpoolAt n hc a nvk ∧
    kpoolAt n hc a nvk + nvk / 2 = vsAt n hc a nvk + nvk / 2 + 8 ∧
    kpoolAt n hc a nvk + 3 * nvk ≤ strideF n hc a nvk ∧
    vsAt n hc a nvk + nvk / 2 + 8 ≤ strideF n hc a nvk := by
  simp only [kpoolAt, vsAt, strideF, slotLens, List.take, lsum]; omega

-- § doorbell_bytes, moe_k_ok

/-- The doorbell's fields, in order: x_f (e floats), ids (k), weights (k), seq, flag. -/
def bellFields (e k : Nat) : List Nat := [4 * e, 4 * k, 4 * k, 4, 4]
def bellBytes (e k : Nat) : Nat := lsum (bellFields e k)

theorem bellBytes_lower (e k : Nat) : e * 4 + 8 * k ≤ bellBytes e k ∧ bellBytes e k = 4 * e + 8 * k + 8 := by
  simp only [bellBytes, bellFields, lsum]; omega

def kRangeOk (k : Int) : Bool := decide (1 ≤ k) && decide (k ≤ 64)

theorem kRangeOk_iff (k : Int) : kRangeOk k = true ↔ 1 ≤ k ∧ k ≤ 64 := by
  unfold kRangeOk; simp

theorem kRangeOk_router : kRangeOk 10 = true := by decide

end Baloon.GdnCompose


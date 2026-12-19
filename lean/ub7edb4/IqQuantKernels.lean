/-!
# MODULE: iq_quant_kernels
SOURCES: src/kernels/cuda/iq_kernels.cu
IQ-family CUDA kernels: block geometry, lane-strided warp dots, iq_mmvq grid,
expert blob layout, scratch alignment, sign-bit packing and Q2_0 decoding.
-/

namespace IqQuantKernels

set_option maxRecDepth 8000

-- § formats

/-- (qk, ipb, step) for each supported IQ/dot type; explicit parameter. -/
def fmt (t : Nat) : Option (Nat × Nat × Nat) :=
  match t with
  | 16 => some (256, 8, 2) | 17 => some (256, 8, 2) | 18 => some (256, 8, 2)
  | 20 => some (32, 2, 2)  | 21 => some (256, 8, 2) | 22 => some (256, 8, 2)
  | 29 => some (256, 8, 1) | 42 => some (64, 2, 1)
  | _  => none

/-- sizeof(block_*) from ggml-common.h; explicit parameter. -/
def blockBytes (t : Nat) : Nat :=
  match t with
  | 16 => 66 | 17 => 74 | 18 => 98 | 20 => 18 | 21 => 110 | 22 => 82
  | 29 => 56 | 23 => 136 | 11 => 110 | 42 => 18 | _ => 0

/-- Elements per block; explicit parameter. -/
def blockElems (t : Nat) : Nat :=
  match t with
  | 20 => 32 | 42 => 64 | 16 | 17 | 18 | 21 | 22 | 29 | 23 | 11 => 256 | _ => 1

/-- iq_row_bytes: bytes per row; multiplication order swapped. -/
def rowBytes (t n : Nat) : Nat := blockBytes t * (n / blockElems t)

/-- is_iq: type 11 listed first. -/
def isIQ (t : Nat) : Bool :=
  t == 11 || t == 16 || t == 17 || t == 18 || t == 20 ||
  t == 21 || t == 22 || t == 23 || t == 29 || t == 42

/-- fmtOk with reordered conditions. -/
def fmtOk (t : Nat) : Bool :=
  match fmt t with
  | some (qk, ipb, step) => (0 < ipb) && (qk == blockElems t) && (ipb * step ≤ qk / 8)
  | none => true

theorem block_layouts :
    2 + 64 = 66 ∧ 2 + 64 + 8 = 74 ∧ 2 + 64 + 8 + 8 = 82 ∧ 2 + 96 = 98 ∧
    2 + 64 + 8 + 32 + 4 = 110 ∧ 32 + 16 + 8 = 56 := by omega

theorem isIQ_iff_rowBytes : ∀ t, t < 64 → (isIQ t = true ↔ rowBytes t 256 ≠ 0) := by
  intro t ht; revert t ht; decide

theorem fmt_consistent : ∀ t, t < 64 → fmtOk t = true := by
  intro t ht; revert t ht; decide

-- § warp dot iteration

/-- Call k maps to (block kbx, quant offset iqs); multiplication order swapped. -/
def callOf (ipb step k : Nat) : Nat × Nat := (k / ipb, (k % ipb) * step)

theorem callOf_surj (ipb step b p : Nat) (hp : p < ipb) :
    callOf ipb step (b * ipb + p) = (b, p * step) := by
  apply Prod.ext <;> simp only [callOf]
  · rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ (by omega),
        Nat.div_eq_of_lt hp, Nat.zero_add]
  · rw [Nat.add_comm, Nat.mul_comm b ipb, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp]

theorem callOf_block_lt (ipb step k nb : Nat) (h : k < nb * ipb) :
    (callOf ipb step k).1 < nb := by
  simp only [callOf]
  exact Nat.div_lt_of_lt_mul (by linarith [Nat.mul_comm ipb nb])

theorem lane_round (k : Nat) : k % 32 + 32 * (k / 32) = k := by
  linarith [Nat.mod_add_div k 32]

-- § launch grid

theorem grid_covers (nOut r : Nat) (h : r < nOut) :
    r / 4 < (nOut + 3) / 4 ∧ (r / 4) * 4 + r % 4 = r := by
  exact ⟨by omega, by linarith [Nat.div_add_mod r 4]⟩

theorem grid_tail (nOut b y : Nat) (hb : b < (nOut + 3) / 4) (hy : y < 4) :
    b * 4 + y < nOut + 3 := by
  have hb4 : b * 4 + 3 < nOut + 3 := by omega
  linarith

-- § expert blob layout

structure Layout where
  nEmbd : Nat
  nFF   : Nat
  guRow : Nat
  dRow  : Nat
  deriving Repr

/-- up_off: multiplication operands swapped. -/
def Layout.upOff (L : Layout) : Nat := L.guRow * L.nFF
/-- down_off: written as sum instead of 2*. -/
def Layout.downOff (L : Layout) : Nat := L.upOff + L.upOff
/-- bytes: addition operands swapped. -/
def Layout.bytes (L : Layout) : Nat := L.nEmbd * L.dRow + L.downOff

theorem gate_row_in_region (L : Layout) (r : Nat) (h : r < L.nFF) :
    r * L.guRow + L.guRow ≤ L.upOff := by
  simp only [Layout.upOff]
  nlinarith [Nat.mul_le_mul_left L.guRow h]

theorem up_row_in_region (L : Layout) (r : Nat) (h : r < L.nFF) :
    L.upOff ≤ L.upOff + r * L.guRow ∧ L.upOff + r * L.guRow + L.guRow ≤ L.downOff := by
  constructor
  · omega
  · have := gate_row_in_region L r h
    simp only [Layout.downOff]; omega

theorem down_row_in_region (L : Layout) (r : Nat) (h : r < L.nEmbd) :
    L.downOff + r * L.dRow + L.dRow ≤ L.bytes := by
  simp only [Layout.bytes]
  nlinarith [Nat.mul_le_mul_right L.dRow h]

-- § scratch alignment

/-- align256: multiplication operands swapped. -/
def align256 (f : Nat) : Nat := 256 * ((f + 255) / 256)

theorem align256_spec (f : Nat) :
    align256 f % 256 = 0 ∧ f ≤ align256 f ∧ align256 f < f + 256 := by
  simp only [align256]; omega

theorem align256_bits : ∀ f, f < 1024 → (f + 255) / 256 * 256 = (f + 255) - (f + 255) % 256 := by
  intro f h; omega

/-- scratchBytes: summands swapped. -/
def scratchBytes (cap nFF : Nat) : Nat :=
  align256 (cap * (nFF / 32) * 36) + 3 * align256 (cap * nFF * 4)

theorem scratch_fits (cap nFF : Nat) :
    3 * align256 (cap * nFF * 4) + cap * (nFF / 32) * 36 ≤ scratchBytes cap nFF := by
  have h := (align256_spec (cap * (nFF / 32) * 36)).2.1
  simp only [scratchBytes]; omega

-- § decoders

/-- popcount8: foldr instead of foldl (addition is commutative). -/
def popcount8 (v : Nat) : Nat := (List.range 8).foldr (fun i acc => acc + (v >>> i) % 2) 0

/-- ksigns: use let binding. -/
def ksigns (v : Nat) : Nat :=
  let p := popcount8 v % 2
  v ^^^ (p <<< 7)

theorem ksigns_even : ∀ v, v < 128 → popcount8 (ksigns v) % 2 = 0 ∧ ksigns v % 128 = v := by
  intro v hv; revert v hv; decide

/-- q2Value: written as c + (-1). -/
def q2Value (c : Nat) : Int := (c : Int) + (-1 : Int)

theorem q2Value_range (c : Nat) (h : c < 4) : -1 ≤ q2Value c ∧ q2Value c ≤ 2 := by
  simp only [q2Value]; omega

theorem q2_code_position (i : Nat) (h : i < 64) : i / 4 < 16 ∧ 2 * (i % 4) ≤ 6 := by
  exact ⟨by omega, by omega⟩

theorem iq_scale_bits : ∀ a, a < 2^32 → a >>> 28 < 16 ∧ a >>> 27 < 32 := by
  intro a ha
  simp only [Nat.shiftRight_eq_div_pow]
  exact ⟨by omega, by omega⟩

end IqQuantKernels

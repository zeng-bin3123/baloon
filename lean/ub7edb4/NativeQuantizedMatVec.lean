/-!
# MODULE: native_quantized_mat_vec
SOURCES: src/kernels/cuda/native_mmvq.cu
Pinned llama.cpp MMVQ: block geometry, Q8_1 activations, DP4A dots, K-loop map.
-/

namespace NativeQuantizedMatVec

set_option maxRecDepth 8000

-- § integer dot products

/-- Exact integer dot product; tail-first accumulation. -/
def dot : List Int → List Int → Int
  | a :: as, b :: bs => dot as bs + a * b
  | _, _ => 0

/-- Sum of a list; tail-first. -/
def lsum : List Int → Int
  | [] => 0
  | a :: as => lsum as + a

/-- dp4a: accumulator added after dot. -/
def dp4a (a b : List Int) (c : Int) : Int := dot a b + c

theorem dp4a_chain (a b a' b' : List Int) (c : Int) :
    dp4a a b (dp4a a' b' c) = dp4a a' b' (dp4a a b c) := by
  simp only [dp4a]; ring

theorem dot_ones (x : List Int) : dot (x.map fun _ => 1) x = lsum x := by
  induction x with
  | nil => rfl
  | cons a as ih =>
    simp only [List.map, dot, lsum, ih]
    ring

theorem dot_offset (k : Int) : ∀ (c x : List Int), c.length = x.length →
    dot (c.map (· - k)) x = dot c x - k * lsum x
  | [], [], _ => by simp [dot, lsum]
  | a :: as, b :: bs, h => by
    have ih := dot_offset k as bs (by simpa using h)
    simp only [List.map, dot, lsum, ih]
    ring
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

-- § block geometry

/-- Block geometry with explicit parameter. -/
def blockSpec (t : Nat) : Option (Nat × Nat) :=
  match t with
  | 2  => some (32, 18)   | 6  => some (32, 22)   | 8  => some (32, 34)
  | 20 => some (32, 18)   | 11 => some (256, 110)  | 12 => some (256, 144)
  | 13 => some (256, 176) | 14 => some (256, 210)  | 23 => some (256, 136)
  | 42 => some (64, 18)   | _  => none

theorem block_field_sums :
    (4 + 12 + 32 + 128 = 176) ∧ (4 + 12 + 128 = 144) ∧ (128 + 64 + 16 + 2 = 210) ∧
    (32 + 64 + 12 + 2 = 110) ∧ (2 + 2 + 4 + 128 = 136) ∧ (2 + 16 = 18) ∧
    (2 + 4 + 16 = 22) ∧ (2 + 32 = 34) ∧ (4 + 32 = 36) := by omega

/-- specDensityOk with explicit parameter. -/
def specDensityOk (t : Nat) : Bool :=
  match blockSpec t with
  | some (e, b) => (8 * b ≤ 9 * e) && (2 * e ≤ 8 * b)
  | none => true

theorem bits_per_element_bounds : ∀ t, t < 64 → specDensityOk t = true := by
  intro t ht; revert t ht; decide

/-- supported with explicit parameter. -/
def supported (t : Nat) : Bool :=
  t == 2 || t == 6 || t == 8 || t == 11 || t == 12 || t == 13 || t == 14 ||
  t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 ||
  t == 29 || t == 42

/-- delegatedIQ with explicit parameter. -/
def delegatedIQ (t : Nat) : Bool :=
  t == 16 || t == 17 || t == 18 || t == 21 || t == 29 || t == 22

theorem supported_iff : ∀ t, t < 64 →
    (supported t = true ↔ ((blockSpec t).isSome = true ∨ delegatedIQ t = true)) := by
  intro t ht; revert t ht; decide

/-- validShape: use nIn > 0 form. -/
def validShape (nIn ncols elems : Nat) : Prop :=
  nIn > 0 ∧ nIn % elems = 0 ∧ 1 ≤ ncols ∧ ncols ≤ 8

theorem validShape_has_block {nIn ncols elems : Nat} (he : 0 < elems)
    (h : validShape nIn ncols elems) : 1 ≤ nIn / elems := by
  obtain ⟨hpos, hdiv, _, _⟩ := h
  apply (Nat.le_div_iff_mul_le he).mpr
  simpa using Nat.le_of_dvd hpos (Nat.dvd_of_mod_eq_zero hdiv)

/-- weightBytes: reordered multiplication. -/
def weightBytes (elems bytes nIn nOut : Nat) : Nat := nOut * ((nIn / elems) * bytes)

theorem weightBytes_blocks (elems bytes k nOut : Nat) (he : 0 < elems) :
    weightBytes elems bytes (k * elems) nOut = k * nOut * bytes := by
  simp only [weightBytes, Nat.mul_div_cancel _ he]; ring

/-- q81Bytes: reordered factors. -/
def q81Bytes (nIn ncols : Nat) : Nat := 36 * (ncols * (nIn / 32))

theorem q81_flat_blocks (k ncols : Nat) : (ncols * (k * 32)) / 32 = ncols * ((k * 32) / 32) := by
  rw [Nat.mul_div_cancel _ (by norm_num), ← Nat.mul_assoc,
      Nat.mul_div_cancel _ (by norm_num)]

-- § iteration geometry

/-- bpi: simplified 4*32 = 128. -/
def bpi (vdr qi : Nat) : Nat := vdr * 128 / qi

theorem bpi_table :
    bpi 2 32 = 8 ∧ bpi 1 2 = 64 ∧ bpi 1 16 = 8 ∧ bpi 4 32 = 16 ∧ bpi 1 32 = 4 ∧
    bpi 2 4 = 64 ∧ bpi 2 8 = 32 := by
  norm_num [bpi]

theorem smallK_thresholds (nIn : Nat) :
    (nIn / 32 < bpi 2 4 ↔ nIn < 2048) ∧ (nIn / 32 < bpi 2 8 ↔ nIn < 1024) := by
  simp only [bpi]; omega

theorem smallK_k_formats (nIn : Nat) : nIn / 256 < bpi 2 32 ↔ nIn < 2048 := by
  unfold bpi; omega

theorem kmap_injective (t1 t2 : Nat) (_h1 : t1 < 128) (_h2 : t2 < 128)
    (h : t1 / 16 = t2 / 16 ∧ 2 * (t1 % 16) = 2 * (t2 % 16)) : t1 = t2 := by
  obtain ⟨h1, h2⟩ := h; omega

theorem kmap_range (t : Nat) (h : t < 128) : t / 16 < 8 ∧ 2 * (t % 16) < 32 := by
  exact ⟨by omega, by omega⟩

theorem strided_cover (b p : Nat) : b % p + p * (b / p) = b := by
  linarith [Nat.mod_add_div b p]

theorem strided_unique (p s1 s2 i1 i2 : Nat) (h1 : s1 < p) (h2 : s2 < p)
    (h : s1 + p * i1 = s2 + p * i2) : s1 = s2 ∧ i1 = i2 := by
  have hp : 0 < p := by omega
  have e1 : (s1 + p * i1) % p = s1 := by
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h1]
  have e2 : (s2 + p * i2) % p = s2 := by
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h2]
  have hs : s1 = s2 := by linarith [e1, e2, h.symm ▸ e1]
  exact ⟨hs, Nat.eq_of_mul_eq_mul_left hp (by linarith [hs ▸ h])⟩

theorem output_index_injective {n j1 j2 r1 r2 : Nat} (h1 : r1 < n) (h2 : r2 < n)
    (h : j1 * n + r1 = j2 * n + r2) : j1 = j2 ∧ r1 = r2 := by
  have h' : r1 + n * j1 = r2 + n * j2 := by linarith [Nat.mul_comm n j1, Nat.mul_comm n j2]
  obtain ⟨hr, hj⟩ := strided_unique n r1 r2 j1 j2 h1 h2 h'
  exact ⟨hj, hr⟩

theorem smallK_grid_covers (nOut r : Nat) (h : r < nOut) : r / 4 < (nOut + 3) / 4 := by
  have : r + 1 ≤ nOut := h; omega

-- § code decoding

/-- byteOf: shift operands swapped. -/
def byteOf (x i : Nat) : Nat := (x >>> (i * 8)) % 256

/-- toInt8: negated condition. -/
def toInt8 (b : Nat) : Int := if b < 128 then (b : Int) else (b : Int) - 256

theorem q2Decode : ∀ c, c < 4 → toInt8 (byteOf 0x020100ff c) = (c : Int) - 1 := by
  intro c hc; revert c hc; decide

/-- iq4nl codebook with explicit Int cast on first element. -/
def iq4nl : List Int := [(-127 : Int), -104, -83, -65, -49, -35, -22, -10,
                         1, 13, 25, 38, 53, 69, 89, 113]

theorem iq4nl_sorted_int8 :
    iq4nl.length = 16 ∧ (∀ i, i < 15 → iq4nl[i]! < iq4nl[i+1]!) ∧
    (∀ i, i < 16 → (-127 : Int) ≤ iq4nl[i]! ∧ iq4nl[i]! ≤ (127 : Int)) :=
  ⟨by decide, by decide, by decide⟩

/-- k4Scale: negated condition. -/
def k4Scale (j s0 s4 : Nat) : Nat :=
  if 2 ≤ j then s4 % 16 + (s0 / 64) * 16 else s0 % 64

theorem k4Scale_lt (j s0 s4 : Nat) (h0 : s0 < 256) : k4Scale j s0 s4 < 64 := by
  simp only [k4Scale]; split <;> omega

theorem k4Scale_bits : ∀ s, s < 256 → (s &&& 0xc0) >>> 2 = (s / 64) * 16 := by
  intro s hs; revert s hs; decide

theorem hi_mask (b : Bool) :
    ((-(if b then (1 : Int) else 0)) % 2^32) = (if b then 0xFFFFFFFF else 0) := by
  rcases b with _ | _ <;> decide

theorem iq4xs_scale_range (lo hi : Nat) :
    (-32 : Int) ≤ ((lo % 16 + (hi % 4) * 16 : Nat) : Int) - 32 ∧
    ((lo % 16 + (hi % 4) * 16 : Nat) : Int) - 32 ≤ 31 :=
  ⟨by omega, by omega⟩

theorem q3_q6_signed6 (lo hi : Nat) (hl : lo < 16) (hh : hi < 4) :
    (-32 : Int) ≤ ((lo + hi * 16 : Nat) : Int) - 32 ∧
    ((lo + hi * 16 : Nat) : Int) - 32 ≤ 31 :=
  ⟨by omega, by omega⟩

-- § affine corrections

theorem small_threads_per_block : 4 / 2 = 2 ∧ 8 / 2 = 4 := by omega
theorem small_affine_totals : 2 * 4 = 8 ∧ 2 * 8 = 16 := by omega

theorem q4_0_block (c x : List Int) (h : c.length = x.length) :
    dot (c.map (· - 8)) x = dot c x - 8 * lsum x := by exact dot_offset 8 c x h

end NativeQuantizedMatVec

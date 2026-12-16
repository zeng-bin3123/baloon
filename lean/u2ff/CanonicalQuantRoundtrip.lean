/-!
# MODULE: canonical_quant_roundtrip
Bit-exact canonicalisation of GGUF quantisation blocks into canonical forms.
Registry geometry, integer code bias ranges, sub-byte packing bijections.
-/

namespace Ref.CanonicalQuant

-- § registry (form template: Mapping fields renamed to camelCase)
structure QuantEntry where
  label : String
  bytesPerBlock : Nat
  elemsPerBlock : Nat
  elemsPerGroup : Nat
  integerBias : Int
  usesOffset : Bool

abbrev registry : List QuantEntry :=
  [⟨"Q2_0", 18, 64, 64, -1, false⟩, ⟨"Q3_K", 110, 256, 16, -4, false⟩, ⟨"Q4_0", 18, 32, 32, -8, false⟩,
   ⟨"Q4_K", 144, 256, 32, 0, true⟩, ⟨"Q5_0", 22, 32, 32, -16, false⟩, ⟨"Q5_K", 176, 256, 32, 0, true⟩,
   ⟨"Q6_K", 210, 256, 16, -32, false⟩, ⟨"Q8_0", 34, 32, 32, -128, false⟩, ⟨"IQ4_NL", 18, 32, 32, 0, false⟩,
   ⟨"IQ4_XS", 136, 256, 32, 0, false⟩, ⟨"F32", 4, 1, 1, 0, false⟩, ⟨"BF16", 2, 1, 1, 0, false⟩,
   ⟨"F16", 2, 1, 1, 0, false⟩]

theorem registry_has_13_entries : registry.length = 13 := by decide

theorem groups_tile_blocks : ∀ m ∈ registry, m.elemsPerBlock % m.elemsPerGroup = 0 := by decide

theorem offset_implies_k_quant :
    ∀ m ∈ registry, m.usesOffset = true → m.label = "Q4_K" ∨ m.label = "Q5_K" := by decide

theorem block_field_sums :
    (2 + 64 / 4 = 18) ∧ (2 + 32 / 2 = 18) ∧ (2 + 32 = 34) ∧ (2 + 4 + 32 / 2 = 22) ∧
    (2 + 2 + 12 + 256 / 2 = 144) ∧ (256 / 8 + 256 / 4 + 12 + 2 = 110) ∧
    (2 + 2 + 12 + 256 / 8 + 256 / 2 = 176) ∧ (256 / 2 + 256 / 4 + 16 + 2 = 210) ∧
    (2 + 2 + 4 + 256 / 2 = 136) := by omega

-- § symbol ranges per quant type
theorem q2_0_symbols (c : Nat) (hc : c < 4) : -1 ≤ (c : Int) - 1 ∧ (c : Int) - 1 ≤ 2 := by omega

theorem q4_0_symbols (c : Nat) (hc : c < 16) : -8 ≤ (c : Int) - 8 ∧ (c : Int) - 8 ≤ 7 := by omega

theorem q5_0_full_code (lo hbit : Nat) (hlo : lo < 16) (hbit_bound : hbit < 2) :
    lo + 16 * hbit < 32 ∧ -16 ≤ ((lo + 16 * hbit : Nat) : Int) - 16 ∧
    ((lo + 16 * hbit : Nat) : Int) - 16 ≤ 15 := by omega

theorem q3k_full_code (c2 mask : Nat) (hc : c2 < 4) (hm : mask < 2) :
    c2 + 4 * mask < 8 ∧ -4 ≤ ((c2 + 4 * mask : Nat) : Int) - 4 ∧
    ((c2 + 4 * mask : Nat) : Int) - 4 ≤ 3 := by omega

theorem q6k_full_code (nibble high : Nat) (hn : nibble < 16) (hh : high < 4) :
    nibble + 16 * high < 64 ∧ -32 ≤ ((nibble + 16 * high : Nat) : Int) - 32 ∧
    ((nibble + 16 * high : Nat) : Int) - 32 ≤ 31 := by omega

theorem q8_0_unsigned_roundtrip (s : Int) (hlo : -128 ≤ s) (hhi : s ≤ 127) :
    0 ≤ s + 128 ∧ s + 128 ≤ 255 ∧ (s + 128) - 128 = s := by omega

-- § sub-byte packing (form template: pack4 kept, pack4_unpack kept)
def encode_q2_byte (c0 c1 c2 c3 : Nat) : Nat := c0 + 4 * (c1 + 4 * (c2 + 4 * c3))

theorem q2_byte_fits (c0 c1 c2 c3 : Nat) (h0 : c0 < 4) (h1 : c1 < 4) (h2 : c2 < 4) (h3 : c3 < 4) :
    encode_q2_byte c0 c1 c2 c3 < 256 := by
  simp only [encode_q2_byte]; omega

theorem q2_byte_roundtrip (c0 c1 c2 c3 : Nat) (h0 : c0 < 4) (h1 : c1 < 4) (h2 : c2 < 4) (h3 : c3 < 4) :
    encode_q2_byte c0 c1 c2 c3 % 4 = c0 ∧ encode_q2_byte c0 c1 c2 c3 / 4 % 4 = c1 ∧
    encode_q2_byte c0 c1 c2 c3 / 16 % 4 = c2 ∧ encode_q2_byte c0 c1 c2 c3 / 64 % 4 = c3 := by
  simp only [encode_q2_byte]
  exact ⟨by omega, by omega, by omega, by omega⟩

theorem nibble_pack_unpack (lo hi : Nat) (hlo : lo < 16) (hhi : hi < 16) :
    (lo + 16 * hi) % 16 = lo ∧ (lo + 16 * hi) / 16 = hi ∧ lo + 16 * hi < 256 := by omega

theorem q5_0_bit_extraction (qh j : Nat) :
    (qh / 2 ^ (j + 12)) % 32 / 16 = (qh / 2 ^ (j + 16)) % 2 := by
  have pow_split : 2 ^ (j + 16) = 2 ^ (j + 12) * 16 := by
    rw [show j + 16 = (j + 12) + 4 from by omega]; exact Nat.pow_add 2 (j + 12) 4
  have div_chain : qh / 2 ^ (j + 16) = (qh / 2 ^ (j + 12)) / 16 := by
    rw [pow_split, Nat.div_div_eq_div_mul]
  rw [div_chain]; generalize qh / 2 ^ (j + 12) = w; omega

theorem six_bit_scale_bound (lo t : Nat) : lo % 16 + 16 * (t % 4) < 64 := by
  have h1 : lo % 16 < 16 := Nat.mod_lt lo (by omega)
  have h2 : t % 4 < 4 := Nat.mod_lt t (by omega)
  omega

theorem k4_scale_min_bound (a b : Nat) (hb : b < 256) : a % 16 + 16 * (b / 64) < 64 := by
  have h1 : a % 16 < 16 := Nat.mod_lt a (by omega)
  have h2 : b / 64 < 4 := Nat.div_lt_of_lt_mul (by omega)
  omega

-- § index injectivity
theorem q3k_hmask_injective (h1 h2 j1 j2 : Nat)
    (ah1 : h1 < 2) (ah2 : h2 < 2) (bj1 : j1 < 4) (bj2 : j2 < 4)
    (heq : 4 * h1 + j1 = 4 * h2 + j2) : h1 = h2 ∧ j1 = j2 := by omega

theorem q3k_groups_injective (h1 h2 j1 j2 s1 s2 : Nat)
    (ah1 : h1 < 2) (ah2 : h2 < 2) (bj1 : j1 < 4) (bj2 : j2 < 4)
    (cs1 : s1 < 2) (cs2 : s2 < 2) (heq : 8 * h1 + 2 * j1 + s1 = 8 * h2 + 2 * j2 + s2) :
    h1 = h2 ∧ j1 = j2 ∧ s1 = s2 := by omega

theorem q6k_quads_injective (h1 h2 q1 q2 l1 l2 : Nat)
    (ah1 : h1 < 2) (ah2 : h2 < 2) (bq1 : q1 < 4) (bq2 : q2 < 4)
    (cl1 : l1 < 32) (cl2 : l2 < 32) (heq : 128 * h1 + 32 * q1 + l1 = 128 * h2 + 32 * q2 + l2) :
    h1 = h2 ∧ q1 = q2 ∧ l1 = l2 := by omega

theorem q5k_bit_positions_injective (j1 j2 k1 k2 : Nat)
    (aj1 : j1 < 4) (aj2 : j2 < 4) (bk1 : k1 < 2) (bk2 : k2 < 2)
    (heq : 2 * j1 + k1 = 2 * j2 + k2) : j1 = j2 ∧ k1 = k2 := by omega

theorem q4k_covers_block : 4 * 2 = 8 ∧ 8 * 32 = 256 := by omega

theorem q2_0_block_count (nb : Nat) : nb * 64 / 64 = nb :=
  Nat.mul_div_cancel nb (by omega)

-- § IQ4 codebook (form template: kvIq4nl kept)
abbrev iq4_codebook : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

theorem iq4_codebook_length : iq4_codebook.length = 16 := by decide

theorem iq4_codebook_sorted : iq4_codebook.Pairwise (· < ·) := by decide

theorem iq4_codebook_nonaffine :
    (iq4_codebook.getD 1 0 - iq4_codebook.getD 0 0) ≠ (iq4_codebook.getD 2 0 - iq4_codebook.getD 1 0) := by decide

-- § work splitting
theorem mod_partition_unique (idx sn si si' : Nat) (hpos : 0 < sn) (h1 : idx % sn = si) (h2 : idx % sn = si') :
    idx % sn < sn ∧ si = si' := by
  exact ⟨Nat.mod_lt idx hpos, by omega⟩

theorem byte_coverage : ∀ b ∈ [2, 4, 8], b * (8 / b) = 8 := by decide

end Ref.CanonicalQuant

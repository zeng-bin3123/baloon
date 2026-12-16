/-!
# MODULE: canonical_quant_roundtrip
Bit-exact canonicalization of GGUF quantization blocks into S2/S4/S8/P16/P32 canonical forms.
Covers block geometry, integer code bias ranges, sub-byte packing bijections, and the IQ4 codebook.
-/

namespace Baloon.QuantCanon

structure TypeDesc where
  label : String
  bytesPerBlock : Nat
  elemsPerBlock : Nat
  elemsPerGroup : Nat
  intBias : Int
  carriesOffset : Bool

def typeRegistry : List TypeDesc :=
  [⟨"Q2_0", 18, 64, 64, -1, false⟩, ⟨"Q3_K", 110, 256, 16, -4, false⟩,
   ⟨"Q4_0", 18, 32, 32, -8, false⟩, ⟨"Q4_K", 144, 256, 32, 0, true⟩,
   ⟨"Q5_0", 22, 32, 32, -16, false⟩, ⟨"Q5_K", 176, 256, 32, 0, true⟩,
   ⟨"Q6_K", 210, 256, 16, -32, false⟩, ⟨"Q8_0", 34, 32, 32, -128, false⟩,
   ⟨"IQ4_NL", 18, 32, 32, 0, false⟩, ⟨"IQ4_XS", 136, 256, 32, 0, false⟩,
   ⟨"F32", 4, 1, 1, 0, false⟩, ⟨"BF16", 2, 1, 1, 0, false⟩, ⟨"F16", 2, 1, 1, 0, false⟩]

theorem registrySize : typeRegistry.length = 13 := by decide
theorem groupDividesBlock : ∀ t ∈ typeRegistry, t.elemsPerBlock % t.elemsPerGroup = 0 := by decide
theorem offsetOnlyKQuants :
    ∀ t ∈ typeRegistry, t.carriesOffset = true → t.label = "Q4_K" ∨ t.label = "Q5_K" := by decide

theorem blockByteSizes :
    2 + 64 / 4 = 18 ∧ 2 + 32 / 2 = 18 ∧ 2 + 32 = 34 ∧ 2 + 4 + 32 / 2 = 22 ∧
    256 / 8 + 256 / 4 + 12 + 2 = 110 ∧ 2 + 2 + 12 + 256 / 2 = 144 ∧
    2 + 2 + 12 + 256 / 8 + 256 / 2 = 176 ∧ 256 / 2 + 256 / 4 + 16 + 2 = 210 ∧
    2 + 2 + 4 + 256 / 2 = 136 := by constructor <;> decide

-- code bias: symbol = code + bias lies in [lo, hi]
theorem q2Range (c : Nat) (hc : c < 4) :
    -1 ≤ (c : Int) - 1 ∧ (c : Int) - 1 ≤ 2 := ⟨by omega, by omega⟩

theorem q4Range (c : Nat) (hc : c < 16) :
    -8 ≤ (c : Int) - 8 ∧ (c : Int) - 8 ≤ 7 := ⟨by omega, by omega⟩

theorem q5Range (lo hb : Nat) (hl : lo < 16) (hh : hb < 2) :
    lo + 16 * hb < 32 ∧ -16 ≤ ((lo + 16 * hb : Nat) : Int) - 16 ∧
    ((lo + 16 * hb : Nat) : Int) - 16 ≤ 15 := ⟨by omega, by omega, by omega⟩

theorem q3kRange (c2 m : Nat) (h2 : c2 < 4) (hm : m < 2) :
    c2 + 4 * m < 8 ∧ -4 ≤ ((c2 + 4 * m : Nat) : Int) - 4 ∧
    ((c2 + 4 * m : Nat) : Int) - 4 ≤ 3 := ⟨by omega, by omega, by omega⟩

theorem q6kRange (nib hi : Nat) (hn : nib < 16) (hh : hi < 4) :
    nib + 16 * hi < 64 ∧ -32 ≤ ((nib + 16 * hi : Nat) : Int) - 32 ∧
    ((nib + 16 * hi : Nat) : Int) - 32 ≤ 31 := ⟨by omega, by omega, by omega⟩

theorem q8BiasTrip (s : Int) (hlo : -128 ≤ s) (hhi : s ≤ 127) :
    0 ≤ s + 128 ∧ s + 128 ≤ 255 ∧ (s + 128) - 128 = s := ⟨by omega, by omega, by omega⟩

-- sub-byte packing
def twoBitPack (a b c d : Nat) : Nat := a + 4 * b + 16 * c + 64 * d
theorem twoBitPackByte (a b c d : Nat) (ha : a < 4) (hb : b < 4) (hc : c < 4) (hd : d < 4) :
    twoBitPack a b c d < 256 := by unfold twoBitPack; omega
theorem twoBitRoundtrip (a b c d : Nat) (ha : a < 4) (hb : b < 4) (hc : c < 4) (hd : d < 4) :
    twoBitPack a b c d % 4 = a ∧ twoBitPack a b c d / 4 % 4 = b ∧
    twoBitPack a b c d / 16 % 4 = c ∧ twoBitPack a b c d / 64 % 4 = d := by
  unfold twoBitPack; omega

theorem nibbleTrip (lo hi : Nat) (hl : lo < 16) (hh : hi < 16) :
    (lo + 16 * hi) % 16 = lo ∧ (lo + 16 * hi) / 16 = hi ∧ lo + 16 * hi < 256 :=
  ⟨by omega, by omega, by omega⟩

theorem q5HighBitEquiv (qh j : Nat) :
    (qh / 2 ^ (j + 12)) % 32 / 16 = (qh / 2 ^ (j + 16)) % 2 := by
  have h1 : 2 ^ (j + 16) = 2 ^ (j + 12) * 16 := by
    rw [show j + 16 = (j + 12) + 4 by omega, Nat.pow_add]
  rw [show qh / 2 ^ (j + 16) = (qh / 2 ^ (j + 12)) / 16 by rw [h1, Nat.div_div_eq_div_mul]]
  generalize qh / 2 ^ (j + 12) = x; omega

theorem scale6Bound (lo t : Nat) : lo % 16 + 16 * (t % 4) < 64 := by
  have : lo % 16 < 16 := Nat.mod_lt _ (by omega)
  have : t % 4 < 4 := Nat.mod_lt _ (by omega)
  omega

theorem scaleMinK4Bound (a b : Nat) (hb : b < 256) : a % 16 + 16 * (b / 64) < 64 := by
  have : a % 16 < 16 := Nat.mod_lt _ (by omega)
  have : b / 64 < 4 := by omega
  omega

theorem q3kMaskInj (h1 h2 j1 j2 : Nat) (a1 : h1 < 2) (a2 : h2 < 2) (b1 : j1 < 4) (b2 : j2 < 4)
    (eq : 4 * h1 + j1 = 4 * h2 + j2) : h1 = h2 ∧ j1 = j2 := by omega
theorem q3kGroupInj (h1 h2 j1 j2 s1 s2 : Nat) (a1 : h1 < 2) (a2 : h2 < 2) (b1 : j1 < 4)
    (b2 : j2 < 4) (c1 : s1 < 2) (c2 : s2 < 2) (eq : 8 * h1 + 2 * j1 + s1 = 8 * h2 + 2 * j2 + s2) :
    h1 = h2 ∧ j1 = j2 ∧ s1 = s2 := by omega
theorem q6kQuadInj (h1 h2 q1 q2 l1 l2 : Nat) (a1 : h1 < 2) (a2 : h2 < 2) (b1 : q1 < 4)
    (b2 : q2 < 4) (c1 : l1 < 32) (c2 : l2 < 32) (eq : 128 * h1 + 32 * q1 + l1 = 128 * h2 + 32 * q2 + l2) :
    h1 = h2 ∧ q1 = q2 ∧ l1 = l2 := by omega
theorem q5kMaskInj (j1 j2 k1 k2 : Nat) (a1 : j1 < 4) (a2 : j2 < 4) (b1 : k1 < 2) (b2 : k2 < 2)
    (eq : 2 * j1 + k1 = 2 * j2 + k2) : j1 = j2 ∧ k1 = k2 := by omega

theorem q4kGroupLayout : 4 * 2 = 8 ∧ 8 * 32 = 256 := ⟨rfl, rfl⟩

theorem q2CodesPerBlock (nb : Nat) : nb * 64 / 64 = nb :=
  Nat.mul_div_cancel nb (by omega)

-- IQ4 codebook split into two halves
def iq4Table : List Int :=
  let neg := [-127, -104, -83, -65, -49, -35, -22, -10]
  let pos := [1, 13, 25, 38, 53, 69, 89, 113]
  neg ++ pos

theorem iq4Entries : iq4Table.length = 16 := by decide
theorem iq4Sorted : iq4Table.Pairwise (· < ·) := by decide
theorem iq4NonAffine :
    (iq4Table.getD 1 0 - iq4Table.getD 0 0) ≠ (iq4Table.getD 2 0 - iq4Table.getD 1 0) := by decide

theorem splitAssignment (idx sn si si' : Nat) (hs : 0 < sn) (h1 : idx % sn = si) (h2 : idx % sn = si') :
    idx % sn < sn ∧ si = si' :=
  ⟨Nat.mod_lt idx hs, by omega⟩
theorem codeBitsFillByte : ∀ b ∈ [2, 4, 8], b * (8 / b) = 8 := by decide

end Baloon.QuantCanon

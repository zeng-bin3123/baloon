/-!
PLE n-gram hash and IQ4_NL dequantization layout for the per-layer token table.
Covers ngram.hpp constants, row hashing, EOS cut propagation, and nibble layout.
-/

namespace Ref.Kernels

-- Geometry

def pleHeadDim : Nat := 160
def ngramSize : Nat := 3
def headsPerNgram : Nat := 8
def pleNHeads : Nat := (ngramSize - 1) * (headsPerNgram : Nat)
def pleRowBytes : Nat := (pleHeadDim / 32) * (18 : Nat)
def pleTableRows : Nat := 320001536

theorem n_heads_sixteen : pleNHeads = 16 := by decide

theorem row_bytes_ninety : pleRowBytes = 90 := by decide

theorem gather_is_n_embd : pleNHeads * pleHeadDim = 2560 := by decide

theorem hist_is_nine : (4 - 1) * ngramSize = 9 := by decide

-- Head index

def headIndex (n g : Nat) : Nat := (n - 2) * 8 + g

theorem headIndex_lt (n g : Nat) (h1 : 2 ≤ n) (h2 : n ≤ 3) (hg : g < 8) : headIndex n g < 16 := by
  simp only [headIndex]; omega

theorem headIndex_inj (n m g k : Nat) (h1 : 2 ≤ n) (h2 : n ≤ 3) (h3 : 2 ≤ m) (h4 : m ≤ 3)
    (hg : g < 8) (hk : k < 8) (h : headIndex n g = headIndex m k) : n = m ∧ g = k := by
  simp only [headIndex] at h; omega

-- Artifact hash tables

def vocabs : List Nat := (
  [20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
   20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
   20000153, 20000159, 20000161, 20000171] : List Nat)

def offsets : List Nat :=
  [0, 20000003, 40000026, 60000059, 80000106, 100000165,
   120000228, 140000297, 160000374, 180000455, 200000548,
   220000655, 240000802, 260000955, 280001114, 300001275]

def prefixSums : Nat → List Nat → List Nat
  | _, [] => List.nil
  | acc, v :: vs => acc :: prefixSums (acc + v) vs

theorem offsets_are_prefix_sums : offsets = prefixSums 0 vocabs := by decide

theorem consts_length : vocabs.length = 16 ∧ offsets.length = 16 := by decide

theorem vocab_sum_fits : vocabs.foldl (· + ·) 0 ≤ pleTableRows := by decide

theorem last_head_end : 300001275 + 20000171 = 320001446 ∧ 320001446 ≤ pleTableRows := by decide

theorem hashed_row_lt (mixed vocab offset : Nat) (h : 0 < vocab) :
    mixed % vocab + offset < vocab + offset :=
  by exact Nat.add_lt_add_right (Nat.mod_lt mixed h) offset

theorem hashed_row_in_table (mixed vocab offset : Nat) (h : 0 < vocab)
    (hend : vocab + offset ≤ pleTableRows) : mixed % vocab + offset < pleTableRows := by
  calc mixed % vocab + offset < vocab + offset := hashed_row_lt mixed vocab offset h
    _ ≤ pleTableRows := hend

-- XOR hash combiner

def mixed2 (c0 c1 m0 m1 : Nat) : Nat := (c0 * m0) ^^^ (c1 * m1)

theorem xor_equal_terms_cancel (c m : Nat) : mixed2 c c m m = 0 :=
  Nat.xor_self _

theorem mixed2_comm (c0 c1 m0 m1 : Nat) : mixed2 c0 c1 m0 m1 = mixed2 c1 c0 m1 m0 :=
  Nat.xor_comm _ _

-- EOS propagation

def eosId : Int := 248044

def ctxStep (cut : Bool) (t : Int) : Bool × Int :=
  let isMissing := decide (t < 0)
  let isEos := decide (t = eosId)
  let cut' := cut || isMissing || isEos
  (cut', if cut' then eosId else t)

theorem ctxStep_cut_propagates (t : Int) : ctxStep true t = (true, eosId) := by
  simp only [ctxStep, Bool.true_or]

theorem ctxStep_keeps_real (t : Int) (h0 : 0 ≤ t) (hne : t ≠ eosId) :
    ctxStep false t = (false, t) := by
  simp only [ctxStep, Bool.false_or]
  constructor
  · constructor <;> [exact decide_eq_false (by omega); exact decide_eq_false hne]
  · simp [show ¬ decide (t < 0) = true from decide_eq_false (by omega),
          show ¬ decide (t = eosId) = true from decide_eq_false hne]

theorem ctxStep_missing_cuts : ctxStep false (-1) = (true, eosId) := by decide

theorem ctxStep_eos_cuts : ctxStep false eosId = (true, eosId) := by exact Decidable.decide

theorem prev_index_in_window (s : Nat) (h1 : 1 ≤ s) (h2 : s ≤ 2) : 2 - s < 2 ∧ (s = 1 → 2 - s = 1) := by
  constructor <;> omega

-- IQ4_NL codebook

def iq4nl : List Int := [-127, -104, -83, -65, -49, -35, -22, -10,
  1, 13, 25, 38, 53, 69, 89, 113]

theorem iq4nl_length : iq4nl.length = 16 := by decide

theorem iq4nl_sorted : List.Pairwise (· < ·) iq4nl := by decide

theorem iq4nl_int8 : ∀ v ∈ iq4nl, -128 ≤ v ∧ v ≤ 127 := by decide

-- Nibble packing

def byteOf (e : Nat) : Nat := Nat.mod e 16

def hiHalf (e : Nat) : Nat := Nat.div e 16

theorem split_half_roundtrip (e : Nat) : byteOf e + 16 * hiHalf e = e := by
  simp only [byteOf, hiHalf]; omega

theorem split_half_in_range (e : Nat) (h : e < 32) : byteOf e < 16 ∧ hiHalf e < 2 := by
  simp only [byteOf, hiHalf]; omega

theorem split_half_injective (a b : Nat) (ha : a < 32) (hb : b < 32)
    (h1 : byteOf a = byteOf b) (h2 : hiHalf a = hiHalf b) : a = b := by
  simp only [byteOf, hiHalf] at h1 h2; omega

end Ref.Kernels

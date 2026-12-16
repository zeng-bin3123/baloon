/-!
PLE n-gram hash and IQ4_NL dequantization layout for the per-layer token table.
Covers ngram.hpp constants, row hashing, EOS cut propagation, and nibble layout.
-/

namespace Ref.Kernels

def pleHeadDim : Nat := 160
def ngramSize : Nat := 3
def headsPerNgram : Nat := 8
def pleNHeads : Nat := (ngramSize - 1) * (headsPerNgram : Nat)
def pleRowBytes : Nat := (pleHeadDim / 32) * (18 : Nat)
def pleTableRows : Nat := 320001536

theorem n_heads_sixteen : pleNHeads = 16 := by
  unfold pleNHeads ngramSize headsPerNgram; norm_num

theorem row_bytes_ninety : pleRowBytes = 90 := by
  unfold pleRowBytes pleHeadDim; norm_num

theorem gather_is_n_embd : pleNHeads * pleHeadDim = 2560 := by
  unfold pleNHeads ngramSize headsPerNgram pleHeadDim; norm_num

theorem hist_is_nine : (4 - 1) * ngramSize = 9 := by
  unfold ngramSize; norm_num

/-- Head index of bigram/trigram `n` and sub-head `g`. -/
def headIndex : Nat → Nat → Nat := fun n g => (n - 2) * headsPerNgram + g

theorem headIndex_lt (n g : Nat) (h1 : 2 ≤ n) (h2 : n ≤ 3) (hg : g < 8) : headIndex n g < 16 := by
  simp only [headIndex, headsPerNgram]; omega

theorem headIndex_inj (n m g k : Nat) (h1 : 2 ≤ n) (h2 : n ≤ 3) (h3 : 2 ≤ m) (h4 : m ≤ 3)
    (hg : g < 8) (hk : k < 8) (h : headIndex n g = headIndex m k) : n = m ∧ g = k := by
  simp only [headIndex, headsPerNgram] at h; omega

@[inline] def vocabs : List Nat :=
  [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
   20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]

def prefixSums : Nat → List Nat → List Nat
  | _, [] => List.nil
  | acc, v :: vs => acc :: prefixSums (acc + v) vs

@[inline] def offsets : List Nat :=
  [0, 20000003, 40000026, 60000059, 80000106, 100000165,
   120000228, 140000297, 160000374, 180000455, 200000548,
   220000655, 240000802, 260000955, 280001114, 300001275]

theorem offsets_are_prefix_sums : offsets = prefixSums 0 vocabs := by
  show offsets = prefixSums 0 vocabs; decide

theorem consts_length : vocabs.length = 16 ∧ offsets.length = 16 := by
  unfold vocabs offsets; exact ⟨by norm_num, by norm_num⟩

theorem vocab_sum_fits : vocabs.foldl (· + ·) 0 ≤ pleTableRows := by
  unfold vocabs pleTableRows; norm_num

theorem last_head_end : 300001275 + 20000171 = 320001446 ∧ 320001446 ≤ pleTableRows := by
  unfold pleTableRows; exact ⟨by norm_num, by norm_num⟩

theorem hashed_row_lt (mixed vocab offset : Nat) (h : 0 < vocab) :
    mixed % vocab + offset < vocab + offset :=
  by exact Nat.add_lt_add_right (Nat.mod_lt mixed h) offset

theorem hashed_row_in_table (mixed vocab offset : Nat) (h : 0 < vocab)
    (hend : vocab + offset ≤ pleTableRows) : mixed % vocab + offset < pleTableRows := by
  calc mixed % vocab + offset < vocab + offset := hashed_row_lt mixed vocab offset h
    _ ≤ pleTableRows := hend

/-- XOR hash combiner. -/
def mixed2 : Nat → Nat → Nat → Nat → Nat := fun c0 c1 m0 m1 => (c0 * m0) ^^^ (c1 * m1)

theorem xor_equal_terms_cancel (c m : Nat) : mixed2 c c m m = 0 := by
  unfold mixed2; exact Nat.xor_self _

theorem mixed2_comm (c0 c1 m0 m1 : Nat) : mixed2 c0 c1 m0 m1 = mixed2 c1 c0 m1 m0 := by
  unfold mixed2; exact Nat.xor_comm _ _

def eosId : Int := 248044

def ctxStep (cut : Bool) (t : Int) : Bool × Int :=
  let isMissing := decide (t < 0)
  let isEos := decide (t = eosId)
  let cut' := cut || isMissing || isEos
  (cut', if cut' then eosId else t)

theorem ctxStep_cut_propagates (t : Int) : ctxStep true t = (true, eosId) := by
  unfold ctxStep; simp

theorem ctxStep_keeps_real (t : Int) (h0 : 0 ≤ t) (hne : t ≠ eosId) :
    ctxStep false t = (false, t) := by
  have h1 : ¬ (t < 0) := by omega
  simp [ctxStep, h1, hne]

theorem ctxStep_missing_cuts : ctxStep false (-1) = (true, eosId) := by
  unfold ctxStep eosId; decide

theorem ctxStep_eos_cuts : ctxStep false eosId = (true, eosId) := by
  unfold ctxStep; decide

theorem prev_index_in_window (s : Nat) (h1 : 1 ≤ s) (h2 : s ≤ 2) : 2 - s < 2 ∧ (s = 1 → 2 - s = 1) := by
  constructor <;> omega

/-- The IQ4_NL codebook (16 entries, int8 range). -/
def iq4nl : List Int :=
  [(-127 : Int), -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

theorem iq4nl_length : iq4nl.length = 16 := by
  unfold iq4nl; norm_num

theorem iq4nl_sorted : List.Pairwise (· < ·) iq4nl := by
  unfold iq4nl; decide

theorem iq4nl_int8 : ∀ v ∈ iq4nl, -128 ≤ v ∧ v ≤ 127 := by
  unfold iq4nl; decide

@[inline] def byteOf (e : Nat) : Nat := e % 16

@[inline] def hiHalf (e : Nat) : Nat := e / 16

theorem split_half_roundtrip (e : Nat) : byteOf e + 16 * hiHalf e = e := by
  simp only [byteOf, hiHalf]; omega

theorem split_half_in_range (e : Nat) (h : e < 32) : byteOf e < 16 ∧ hiHalf e < 2 := by
  simp only [byteOf, hiHalf]; omega

theorem split_half_injective (a b : Nat) (ha : a < 32) (hb : b < 32)
    (h1 : byteOf a = byteOf b) (h2 : hiHalf a = hiHalf b) : a = b := by
  simp only [byteOf, hiHalf] at h1 h2; omega

end Ref.Kernels

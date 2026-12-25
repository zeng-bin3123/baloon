/-!
# MODULE: q2_avx2_fallback (unit u714da3d1c1)
SOURCES: src/kernels/cpu/q2_avx2.cpp
A model of the AVX2 Q2_0 path as ported: `unpack64_v` (16-bit shifts + `& 3`, byte then word interleaves,
`_mm256_set_m128i(hi, lo)`), `dot32` (maddubs + madd), the block step `acc += wd·xd·(dot − hx)` of
`row_multi`, the MAX_GROUP = 4 token loop of `q2_0_gguf_rows_multi_avx2`, `hsum_i32` and `cvt_rha_epi32`
of `act_quant_q8_1_avx2`.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.Q2Avx2Fallback

-- § the 16-bit shift: `_mm_srli_epi16(x, 2k) & 3` per byte equals the byte's own plane

/-- A 16-bit lane holds byte `lo` (even) and byte `hi` (odd). Shifting the word by 2 and masking each byte with 3
gives plane 1 of each byte: no bit of `hi` reaches `lo`'s low two bits. -/
theorem srli2 (lo hi : Nat) (hl : lo < 256) :
    ((lo + 256 * hi) / 4) % 256 % 4 = (lo / 4) % 4 ∧ ((lo + 256 * hi) / 4) / 256 % 4 = (hi / 4) % 4 := by omega
theorem srli4 (lo hi : Nat) (hl : lo < 256) :
    ((lo + 256 * hi) / 16) % 256 % 4 = (lo / 16) % 4 ∧ ((lo + 256 * hi) / 16) / 256 % 4 = (hi / 16) % 4 := by omega
theorem srli6 (lo hi : Nat) (hl : lo < 256) :
    ((lo + 256 * hi) / 64) % 256 % 4 = (lo / 64) % 4 ∧ ((lo + 256 * hi) / 64) / 256 % 4 = (hi / 64) % 4 := by omega

-- § the interleave network on (plane, byte) tags

def v (k : Nat) : List (Nat × Nat) := (List.range 16).map ((k, ·))
def inter {α} : List α → List α → List α
  | x :: xs, y :: ys => x :: y :: inter xs ys
  | _, _ => []
def lo8 {α} (a b : List α) := inter (a.take 8) (b.take 8)
def hi8 {α} (a b : List α) := inter (a.drop 8) (b.drop 8)
def pairs {α} : List α → List (List α)
  | x :: y :: r => [x, y] :: pairs r
  | _ => []
def lo16 {α} (a b : List α) := (inter ((pairs a).take 4) ((pairs b).take 4)).flatten
def hi16 {α} (a b : List α) := (inter ((pairs a).drop 4) ((pairs b).drop 4)).flatten
/-- `_mm256_set_m128i(high, low)` stores `low` first. -/
def setM128 {α} (high low : List α) : List α := low ++ high

def unpackLo : List (Nat × Nat) :=
  let abL := lo8 (v 0) (v 1); let cdL := lo8 (v 2) (v 3)
  setM128 (hi16 abL cdL) (lo16 abL cdL)
def unpackHi : List (Nat × Nat) :=
  let abH := hi8 (v 0) (v 1); let cdH := hi8 (v 2) (v 3)
  setM128 (hi16 abH cdH) (lo16 abH cdH)

/-- `lo` holds values 0..31 and `hi` values 32..63: output i is plane i%4 of byte i/4. -/
theorem lo_order : unpackLo = (List.range 32).map fun i => (i % 4, i / 4) := by decide
theorem hi_order : unpackHi = (List.range' 32 32).map fun i => (i % 4, i / 4) := by decide
/-- Swapping the arguments of `_mm256_set_m128i` would put values 16..31 first: the order is observable. -/
theorem set_order_matters : (lo16 (lo8 (v 0) (v 1)) (lo8 (v 2) (v 3))).head? = some (0, 0) ∧
    (hi16 (lo8 (v 0) (v 1)) (lo8 (v 2) (v 3))).head? = some (0, 4) := by decide

-- § dot32 and the block step

/-- maddubs multiplies an unsigned code (≤ 3) by a signed int8 and adds pairs into s16. -/
theorem maddubs_exact (c0 c1 : Nat) (q0 q1 : Int) (h0 : c0 ≤ 3) (h1 : c1 ≤ 3)
    (hq0 : -128 ≤ q0 ∧ q0 ≤ 127) (hq1 : -128 ≤ q1 ∧ q1 ≤ 127) :
    -32768 ≤ (c0 : Int) * q0 + c1 * q1 ∧ (c0 : Int) * q0 + c1 * q1 ≤ 32767 := by
  constructor
  · have a : -384 ≤ (c0 : Int) * q0 := by
      rcases hq0 with ⟨l, u⟩
      have : (0 : Int) ≤ c0 := Int.natCast_nonneg _
      have hc : (c0 : Int) ≤ 3 := by omega
      by_cases hneg : q0 < 0
      · have := Int.mul_le_mul_of_nonpos_right hc (by omega : q0 ≤ 0); omega
      · have := Int.mul_nonneg this (by omega : (0:Int) ≤ q0); omega
    have b : -384 ≤ (c1 : Int) * q1 := by
      rcases hq1 with ⟨l, u⟩
      have : (0 : Int) ≤ c1 := Int.natCast_nonneg _
      have hc : (c1 : Int) ≤ 3 := by omega
      by_cases hneg : q1 < 0
      · have := Int.mul_le_mul_of_nonpos_right hc (by omega : q1 ≤ 0); omega
      · have := Int.mul_nonneg this (by omega : (0:Int) ≤ q1); omega
    omega
  · have a : (c0 : Int) * q0 ≤ 381 := by
      rcases hq0 with ⟨l, u⟩
      have : (0 : Int) ≤ c0 := Int.natCast_nonneg _
      by_cases hneg : q0 < 0
      · have := Int.mul_nonpos_of_nonneg_of_nonpos this (by omega : q0 ≤ 0); omega
      · have := Int.mul_le_mul (by omega : (c0 : Int) ≤ 3) u (by omega) (by omega); omega
    have b : (c1 : Int) * q1 ≤ 381 := by
      rcases hq1 with ⟨l, u⟩
      have : (0 : Int) ≤ c1 := Int.natCast_nonneg _
      by_cases hneg : q1 < 0
      · have := Int.mul_nonpos_of_nonneg_of_nonpos this (by omega : q1 ≤ 0); omega
      · have := Int.mul_le_mul (by omega : (c1 : Int) ≤ 3) u (by omega) (by omega); omega
    omega

/-- (code, q) lanes of one 32-value chunk; `dot32` sums code·q over them (maddubs then madd with ones). -/
def dot32 : List (Int × Int) → Int
  | [] => 0
  | (c, q) :: r => c * q + dot32 r
/-- hx: the chunk's sum of q, as `act_quant_q8_1_avx2` stores it. -/
def hxOf : List (Int × Int) → Int
  | [] => 0
  | (_, q) :: r => q + hxOf r

/-- `dot32 − hx` is the dot with the decoded Q2_0 values code − 1. -/
theorem dot32_minus_hx (l : List (Int × Int)) : dot32 l - hxOf l = dot32 (l.map fun p => (p.1 - 1, p.2)) := by
  induction l with
  | nil => rfl
  | cons p r ih =>
    obtain ⟨c, q⟩ := p
    simp only [dot32, hxOf, List.map_cons]
    rw [Int.sub_mul, Int.one_mul]; omega

/-- One block's two chunks: `acc += wd·xd0·s0; acc += wd·xd1·s1` (two fused multiply-adds, chunk 0 first). -/
def blockStep (acc wd xd0 xd1 s0 s1 : Int) : Int := (acc + wd * xd0 * s0) + wd * xd1 * s1
theorem blockStep_val (acc wd xd0 xd1 s0 s1 : Int) :
    blockStep acc wd xd0 xd1 s0 s1 = acc + wd * (xd0 * s0 + xd1 * s1) := by
  unfold blockStep; rw [Int.mul_add, Int.mul_assoc wd xd0, Int.mul_assoc wd xd1]; omega

-- § token groups (MAX_GROUP = 4)

/-- The `for (t0 = 0; t0 < nt; t0 += 4)` loop: (t0, n) with n = min(4, nt − t0). -/
def groups (nt : Nat) : List (Nat × Nat) :=
  ((List.range ((nt + 3) / 4)).map fun g => (4 * g, min 4 (nt - 4 * g)))

theorem groups_eight : groups 8 = [(0, 4), (4, 4)] := by decide
theorem groups_six : groups 6 = [(0, 4), (4, 2)] := by decide
theorem groups_one : groups 1 = [(0, 1)] := by decide
/-- The tokens the groups cover are exactly 0..nt−1, each once (checked for every window size 0..16). -/
theorem groups_cover : (List.range 17).all (fun nt =>
    ((groups nt).flatMap fun p => List.range' p.1 p.2) == List.range nt) = true := by decide

-- § hsum_i32

/-- An __m128i viewed as four epi32 lanes. -/
structure Lanes where
  l0 : Int
  l1 : Int
  l2 : Int
  l3 : Int
def Lanes.plus (a b : Lanes) : Lanes := ⟨a.l0 + b.l0, a.l1 + b.l1, a.l2 + b.l2, a.l3 + b.l3⟩
/-- `_mm_shuffle_epi32(s, 0x4E)`: lanes (2, 3, 0, 1). `0xB1`: lanes (1, 0, 3, 2). -/
def Lanes.sh4E (a : Lanes) : Lanes := ⟨a.l2, a.l3, a.l0, a.l1⟩
def Lanes.shB1 (a : Lanes) : Lanes := ⟨a.l1, a.l0, a.l3, a.l2⟩
/-- hsum_i32: low 128 + high 128, then the two shuffle-adds, then `_mm_cvtsi128_si32` (lane 0). -/
def hsumI32 (lo hi : Lanes) : Int :=
  let s := lo.plus hi
  let s := s.plus s.sh4E
  (s.plus s.shB1).l0
theorem hsumI32_total (lo hi : Lanes) : hsumI32 lo hi = lo.l0 + lo.l1 + lo.l2 + lo.l3 + hi.l0 + hi.l1 + hi.l2 + hi.l3 := by
  obtain ⟨a, b, c, d⟩ := lo; obtain ⟨e, f, g, k⟩ := hi
  simp [hsumI32, Lanes.plus, Lanes.sh4E, Lanes.shB1]; omega

-- § cvt_rha_epi32 and the clamp

/-- `cvt_rha_epi32` on t = num/den: truncate toward zero, then add ±1 when |t − trunc t| ≥ 1/2. -/
def rha (num den : Int) : Int :=
  let tr := num.tdiv den
  tr + (if 2 * (num - tr * den).natAbs ≥ den.natAbs then (if num < 0 then -1 else 1) else 0)
/-- The scalar rule: sign(t)·⌊|t| + 1/2⌋. -/
def scalar (num den : Int) : Int :=
  if num < 0 then -((2 * -num + den) / (2 * den)) else (2 * num + den) / (2 * den)
/-- The AVX2 rounding is the scalar rule (num in −64..64, den in 1..8). -/
theorem rha_is_scalar : (List.range 129).all (fun i => (List.range 8).all fun j =>
    rha ((i : Int) - 64) ((j : Int) + 1) == scalar ((i : Int) - 64) ((j : Int) + 1)) = true := by decide
theorem rha_ties : rha 5 2 = 3 ∧ rha (-5) 2 = -3 ∧ rha 3 2 = 2 ∧ rha (-1) 2 = -1 := by decide
def clamp127 (x : Int) : Int := max (-127) (min x 127)
theorem clamp_range (x : Int) : -127 ≤ clamp127 x ∧ clamp127 x ≤ 127 := by unfold clamp127; omega

end Baloon.U714.Q2Avx2Fallback

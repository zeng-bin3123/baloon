/-!
# Q2ExpertCpuKernel — the S2 / GGUF Q2_0 CPU expert kernel as built in src/cpu/expert_q2.cpp
Models the arithmetic the repo's kernel performs, named after the C++: `row_dot` accumulates per 32-value chunk
`wd·xd[ch]·(s − hx[ch])` where `s = Σ c·q` over the unsigned codes and `hx[ch]` is the chunk's integer activation sum;
`unpack_q2_0` reads code j at byte j/4, bits 2·(j%4); `cvt_rha_epi32` rounds half away from zero; the multi kernel
`row_dot_multi` gives each token the single-token sum; `CpuFeatures::usable` needs all five AVX-512 bits.
-/
namespace U2120.Q2ExpertCpuKernel

/-- `s − hx`: the integer the kernel scales for one chunk (codes c ∈ 0..3, activations q). -/
def chunkInt (cq : List (Nat × Int)) : Int := (cq.map (fun p => (p.1 : Int) * p.2)).sum - (cq.map Prod.snd).sum

/-- The ggml meaning of the same chunk: Σ (c − 1)·q. -/
def signedChunk (cq : List (Nat × Int)) : Int := (cq.map (fun p => ((p.1 : Int) - 1) * p.2)).sum

/-- Subtracting the chunk's integer sum once is the −1 code offset: the kernel's `s − hx[ch]` is exact. -/
theorem chunkInt_eq_signed (cq : List (Nat × Int)) : chunkInt cq = signedChunk cq := by
  induction cq with
  | nil => simp [chunkInt, signedChunk]
  | cons p r ih =>
    simp only [chunkInt, signedChunk, List.map_cons, List.sum_cons] at *
    all_goals rw [Int.sub_mul, Int.one_mul] <;> omega

/-- `unpack_q2_0`: code j of a 16-byte block. -/
def unpackCode (byte j : Nat) : Nat := (byte >>> (2 * (j % 4))) % 4

/-- The byte index of code j: j/4, inside the 16 code bytes for every j < 64. -/
theorem unpack_byte_in_block (j : Nat) (h : j < 64) : j / 4 < 16 := by omega

/-- Every unpacked code is 0..3, so `c − 1` ∈ {−1, 0, 1, 2}. -/
theorem unpack_lt (b j : Nat) : unpackCode b j < 4 := Nat.mod_lt _ (by decide)

/-- `unpack64_q2_0`'s control, built from the formula in its comment: output byte p (p < 8) of a qword takes the
window at bit 8·(p/4) + 2·(p%4) (qword Q holds code bytes 2Q, 2Q+1). -/
def ctrlFromFormula : Nat := (List.range 8).foldr (fun p acc => acc + (8 * (p / 4) + 2 * (p % 4)) * 256 ^ p) 0
/-- The formula gives exactly the immediate the C++ loads with `_mm512_set1_epi64`. -/
theorem ctrl_matches_immediate : ctrlFromFormula = 0x0E0C0A0806040200 := by decide
/-- Window p never crosses the 16-bit pair of code bytes it reads: its two code bits end by bit 16. -/
theorem window_in_pair : ∀ p, p < 8 → 8 * (p / 4) + 2 * (p % 4) + 2 ≤ 16 := by decide

/-- `cvt_rha_epi32` on a value num/den (den > 0): truncate, then add ±1 when the fraction is ≥ 1/2. -/
def roundHalfAway (num : Int) (den : Nat) : Int :=
  let t := num.natAbs / den
  let fracTwice := 2 * (num.natAbs % den)
  let m : Int := if fracTwice ≥ den then t + 1 else t
  if num ≥ 0 then m else -m

theorem rha_tie_pos : roundHalfAway 5 2 = 3 := by decide
theorem rha_tie_neg : roundHalfAway (-5) 2 = -3 := by decide
theorem rha_below_half : roundHalfAway 7 5 = 1 := by decide
/-- Odd symmetry: the quantizer treats ±x alike (what the test's ±2.5 check exercises). -/
theorem rha_odd (n : Nat) (d : Nat) (h : 0 < n) : roundHalfAway (-(n : Int)) d = -roundHalfAway n d := by
  simp [roundHalfAway] <;> omega

/-- The clamp guard `[-127, 127]` of the quantizer, as min/max. -/
def clampQ (v : Int) : Int := max (-127) (min 127 v)
/-- Applying the guard twice changes nothing (the AVX2 and scalar forms may both clamp). -/
theorem clampQ_idem (v : Int) : clampQ (clampQ v) = clampQ v := by simp [clampQ] <;> omega
/-- The guard is monotone: it never reorders two activations. -/
theorem clampQ_mono (a b : Int) (h : a ≤ b) : clampQ a ≤ clampQ b := by simp [clampQ] <;> omega

/-- `row_dot_multi`: token t's accumulator after the blocks is the single-token fold for t. -/
def tokenFold (f : Nat → Nat → Int) (blocks : List Nat) (t : Nat) : Int := blocks.foldl (fun a b => a + f b t) 0
def tokensFold (f : Nat → Nat → Int) (blocks : List Nat) (ts : List Nat) : List Int :=
  ts.map (fun t => blocks.foldl (fun a b => a + f b t) 0)
theorem multi_is_single (f : Nat → Nat → Int) (bs ts : List Nat) : tokensFold f bs ts = ts.map (tokenFold f bs) := rfl

/-- `s2_expert_vnni_multi` instantiates its templated body for min(nt, MAXT) tokens. -/
def instantiation (nt : Nat) : Nat := min nt 8
theorem instantiation_window : (List.range 10).map instantiation = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8] := by decide

/-- `CpuFeatures::usable`. -/
structure CpuFeat where (f bw vl vnni vbmi : Bool)
def featUsable (c : CpuFeat) : Bool := c.f && c.bw && c.vl && c.vnni && c.vbmi
theorem usable_needs_vnni (c : CpuFeat) (h : c.vnni = false) : featUsable c = false := by simp [featUsable, h]
theorem usable_needs_vbmi (c : CpuFeat) (h : c.vbmi = false) : featUsable c = false := by simp [featUsable, h]

/-- kern_geometry.hpp's plane offsets chain: down codes after 2·FF gate/up code rows of ROW_GU bytes, gate/up scales
after H down code rows of ROW_D, down scales after 2·FF·SC_GU fp16, and the blob ends after H·SC_D fp16. -/
theorem plane_chain :
    2 * 640 * 640 = 819200 ∧ 819200 + 2560 * 160 = 1228800 ∧ 1228800 + 2 * 640 * 40 * 2 = 1331200 ∧ 1331200 + 2560 * 10 * 2 = 1382400 := by
  decide

end U2120.Q2ExpertCpuKernel

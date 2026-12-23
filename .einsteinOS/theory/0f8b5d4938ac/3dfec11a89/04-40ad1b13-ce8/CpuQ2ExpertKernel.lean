/-!
# MODULE: cpu_q2_expert_kernel
SOURCES: include/strata/kernels/cpu/expert.hpp
The CPU Q2_0 routed-expert kernel: the artifact's fixed geometry and blob layout, the two-scale contract between
64-weight weight blocks and 32-element activation chunks, the Q2_0 identity that lets the activation correction
be precomputed once per layer, 2-bit code unpacking, row-range splitting, and the runtime feature gate.

## Source semantics
* `H 2560, FF 640, NE 512, QK 64, QKA 32, BB 18`; `MAXC = H/QKA = 80`, `ROW_GU = 640`, `ROW_D = 160`,
  `SC_GU = 40`, `SC_D = 10`, `BLOB = 3 * (H*FF*BB/QK) = 1,382,400`.
* The blob is gate/up codes, then down codes, then gate/up scales, then down scales, back to back, ending
  exactly at `BLOB`.
* One weight block (64 weights) spans two activation chunks (32 each) with two different scales.
* `Σ (c-1)·d_w·x̂·d_x = d_w·(d_x·Σ c·x̂ − d_x·Σ x̂)`; `hx = scale · sum` is computed once per layer.
* A layer runs ten experts on one activation: quantizing inside each expert would be 480 conversions per token.
* A byte holds four 2-bit codes, least significant first.
* `s2_expert_gu_rows` over `[r0, r1)` and over `[r1, r2)` together are `[r0, r2)`; split rows reproduce the
  whole expert row for row.
* `act_quant_q8_1` needs `n` a multiple of 32 and at most `H`; the multi-token kernels take up to `MAXT = 8`.
* The VNNI path needs AVX512 F, BW, VL, VNNI and VBMI; any missing feature refuses the kernel.

## Form template identifiers
H/FF/NE/QK/QKA/BB/BLOB → constants, O_* → blob offsets, ActQ → chunkOf / hx, Q2_0 identity → q2Identity,
2-bit unpack → code2, s2_expert_gu_rows / down_rows → rows / rowsSplit, CpuFeatures::usable → usable,
act_quant_q8_1 precondition → actQuantOk, MAXT → maxT
-/

namespace Strata.CpuQ2ExpertKernel

-- § geometry

def H : Nat := 2560
def FF : Nat := 640
def NE : Nat := 512
def QK : Nat := 64
def QKA : Nat := 32
def BB : Nat := 18
def MAXC : Nat := H / QKA
def ROW_GU : Nat := H * 2 / 8
def ROW_D : Nat := FF * 2 / 8
def SC_GU : Nat := H / QK
def SC_D : Nat := FF / QK
def BLOB : Nat := 3 * (H * FF * BB / QK)

/-- 80 activation chunks span the widest reduction. -/
theorem maxc : MAXC = 80 := rfl

/-- A gate/up row has 640 B of 2-bit codes; a down row 160 B. -/
theorem row_bytes : ROW_GU = 640 ∧ ROW_D = 160 := ⟨rfl, rfl⟩

/-- A gate/up row has 40 weight blocks; a down row 10. -/
theorem row_blocks : SC_GU = 40 ∧ SC_D = 10 := ⟨rfl, rfl⟩

/-- An 18-byte block is a 2-byte fp16 scale plus 16 bytes of 64 two-bit codes. -/
theorem block_bytes : BB = 2 + 64 * 2 / 8 := rfl

/-- One expert is 1,382,400 B. -/
theorem blob : BLOB = 1382400 := by decide

-- § the blob layout

def O_GU_CODES : Nat := 0
def O_D_CODES : Nat := 2 * FF * ROW_GU
def O_GU_SCALES : Nat := O_D_CODES + 1 * H * ROW_D
def O_D_SCALES : Nat := O_GU_SCALES + 2 * FF * SC_GU * 2

/-- The section offsets: 0, 819,200, 1,228,800, 1,331,200. -/
theorem offsets : O_GU_CODES = 0 ∧ O_D_CODES = 819200 ∧ O_GU_SCALES = 1228800 ∧ O_D_SCALES = 1331200 := by
  decide

/-- The down scales (H rows × 10 blocks × 2 B) end exactly at `BLOB`: the layout tiles the blob. -/
theorem layout_tiles : O_D_SCALES + H * SC_D * 2 = BLOB := by decide

/-- Every section is non-empty and they appear in order. -/
theorem sections_ordered : O_GU_CODES < O_D_CODES ∧ O_D_CODES < O_GU_SCALES ∧ O_GU_SCALES < O_D_SCALES ∧
    O_D_SCALES < BLOB := by decide

-- § weight blocks versus activation chunks

/-- The activation chunk that element `k` falls in. -/
def chunkOf (k : Nat) : Nat := k / 32

/-- A 64-weight block is two 32-element chunks. -/
theorem block_is_two_chunks : QK = 2 * QKA := rfl

/-- Element `i` of weight block `j` lies in chunk `2j` or `2j+1` — two different scales per block. -/
theorem block_spans_two_chunks (j i : Nat) (hi : i < 64) :
    chunkOf (64 * j + i) = 2 * j ∨ chunkOf (64 * j + i) = 2 * j + 1 := by
  unfold chunkOf; omega

/-- The first and second halves of a block really use different chunks. -/
theorem halves_differ (j : Nat) : chunkOf (64 * j) ≠ chunkOf (64 * j + 32) := by
  unfold chunkOf; omega

-- § the Q2_0 identity

/-- A dot product. -/
def dot : List Int → List Int → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- A sum. -/
def sumL : List Int → Int
  | [] => 0
  | a :: as => a + sumL as

/-- `Σ (c−1)·x̂ = Σ c·x̂ − Σ x̂`: the weight-independent correction separates out. -/
theorem q2Identity (c x : List Int) (h : c.length = x.length) :
    dot (c.map (· - 1)) x = dot c x - sumL x := by
  induction c generalizing x with
  | nil =>
    cases x with
    | nil => rfl
    | cons _ _ => simp at h
  | cons a c ih =>
    cases x with
    | nil => simp at h
    | cons b x =>
      simp only [List.map_cons, dot, sumL, List.length_cons] at *
      rw [ih x (by omega), Int.sub_mul, Int.one_mul]
      omega

/-- With the two scales: `d_w·(d_x·Σ(c−1)x̂) = d_w·(d_x·Σ c x̂ − d_x·Σ x̂)`. -/
theorem q2Identity_scaled (dw dx : Int) (c x : List Int) (h : c.length = x.length) :
    dw * (dx * dot (c.map (· - 1)) x) = dw * (dx * dot c x - dx * sumL x) := by
  rw [q2Identity c x h, Int.mul_sub]

/-- `hx[k]` is computed once per layer: 640 rows would otherwise recompute 80 values each. -/
theorem hx_saving : 640 * 80 - 80 = 51120 := by decide

/-- Quantizing inside each expert would convert 10 × 48 = 480 times per token instead of 48. -/
theorem conversions_saved : 10 * 48 = 480 ∧ 480 - 48 = 432 := by decide

-- § 2-bit codes

/-- Code `j` (0..3) of a byte, least significant first. -/
def code2 (b j : Nat) : Nat := (b / 4 ^ j) % 4

/-- Every code is 0..3. -/
theorem code2_lt (b j : Nat) : code2 b j < 4 := Nat.mod_lt _ (by decide)

/-- The four codes reassemble every byte exactly: no code is lost or misplaced. -/
theorem code2_reassemble (b : Nat) (hb : b < 256) :
    code2 b 0 + 4 * code2 b 1 + 16 * code2 b 2 + 64 * code2 b 3 = b := by
  simp only [code2, show (4 : Nat) ^ 0 = 1 from rfl, show (4 : Nat) ^ 1 = 4 from rfl,
    show (4 : Nat) ^ 2 = 16 from rfl, show (4 : Nat) ^ 3 = 64 from rfl, Nat.div_one]
  omega

/-- A gate/up row's 2560 codes fill its 640 bytes at four per byte. -/
theorem codes_per_row : H / 4 = ROW_GU := rfl

-- § row ranges

/-- Rows `[r0, r1)`. -/
def rows (r0 r1 : Nat) : List Nat := List.range' r0 (r1 - r0)

/-- Two adjacent row ranges are one range: splitting an expert across threads loses and repeats no row. -/
theorem rowsSplit (r0 r1 r2 : Nat) (h1 : r0 ≤ r1) (h2 : r1 ≤ r2) :
    rows r0 r1 ++ rows r1 r2 = rows r0 r2 := by
  unfold rows
  have e : r2 - r0 = (r1 - r0) + (r2 - r1) := by omega
  have hc := List.range'_append_1 r0 (r1 - r0) (r2 - r1)
  rw [show r0 + (r1 - r0) = r1 by omega] at hc
  rw [hc]; congr 1; omega

/-- The full gate/up range is `FF` rows and the full down range `H` rows. -/
theorem full_ranges : (rows 0 FF).length = 640 ∧ (rows 0 H).length = 2560 := by simp [rows, FF, H]

-- § preconditions and features

/-- `act_quant_q8_1`: `n` a multiple of `QKA` and at most `H`. -/
def actQuantOk (n : Nat) : Prop := n % 32 = 0 ∧ n ≤ 2560

/-- A valid length never needs more than `MAXC` chunk scales. -/
theorem actQuant_chunks (n : Nat) (h : actQuantOk n) : n / 32 ≤ 80 := by
  unfold actQuantOk at h; omega

/-- Both quantization boundaries are valid: the input (H) and the intermediate (FF). -/
theorem both_boundaries : actQuantOk 2560 ∧ actQuantOk 640 := by unfold actQuantOk; decide

/-- The multi-token kernels serve up to eight tokens per expert. -/
def maxT : Nat := 8

/-- A verify window's ~1.5 tokens per expert fit easily. -/
theorem maxT_covers : 2 ≤ maxT := by decide

/-- The required CPU features. -/
structure CpuFeatures where
  avx512f : Bool
  avx512bw : Bool
  avx512vl : Bool
  avx512vnni : Bool
  avx512vbmi : Bool

/-- `usable()`: all five. -/
def usable (f : CpuFeatures) : Bool := f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni && f.avx512vbmi

/-- A CPU without VNNI is refused at startup (not an illegal instruction at token 4000). -/
theorem no_vnni_refused (f : CpuFeatures) (h : f.avx512vnni = false) : usable f = false := by
  simp [usable, h]

/-- A CPU without VBMI is refused. -/
theorem no_vbmi_refused (f : CpuFeatures) (h : f.avx512vbmi = false) : usable f = false := by
  simp [usable, h]

/-- A CPU with all five runs the VNNI path. -/
theorem all_features_ok : usable ⟨true, true, true, true, true⟩ = true := rfl

/-- `vpdpbusd` on a 512-bit register does 16 lanes × 4 int8 MACs = 64 MACs per instruction. -/
theorem vnni_macs : (512 / 32) * 4 = 64 := by decide

/-- VNNI took one core's 9.89 GB/s to 42.55 GB/s on six cores: more than 4×. -/
theorem vnni_speedup : 4 * 989 < 4255 := by decide

end Strata.CpuQ2ExpertKernel

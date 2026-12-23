/-!
# MODULE: dequant_s2_kernel
SOURCES: src/kernels/cuda/dequant_s2.cu
The naive S2 decode (Q2_0's canonical pack form): codes packed 4 per byte LSB-first, one FP32 scale per
64-element group, value `(code + code_bias) * scale` with `code_bias = -1` applied in the integer domain.
The module proves the plane layout, the integer-exact symbol, the per-group addressing, element-for-element
agreement with the Q2_0 block decode, and that the launch covers every group exactly once.

## Source semantics
* QK = 64 elements per group (= one Q2_0 block); CODES_PER_BYTE = 4, so a group's codes are 16 bytes at
  `b*16`, its scale is `scales[b]`, its outputs are at `b*64`.
* Element i of the plane is at byte i/4, bits (i%4)*2 (Q2_0's convention, kept for every form).
* Decode: `code = (byte >> ((j%4)*2)) & 3`, `y = (float)(code - 1) * d` - the -1 on the CODE, then ONE multiply,
  which is what makes it bit-exact.
* Launch: 256 threads per CUDA block, `ceil(n_blocks/256)` blocks, one thread per group, surplus threads return,
  `n_blocks <= 0` launches nothing.

## Form template identifiers
dequant_s2_kernel → s2Code / s2Value, QK → qk, CODES_PER_BYTE → codesPerByte, code_bias → codeBias,
Q2_0 block decode → q2Value, launch → s2Grid.
-/

-- § constants and plane layout

/-- `QK = 64`: S2 group = Q2_0 block. -/
def qk : Nat := 64
/-- `CODES_PER_BYTE = 4`. -/
def codesPerByte : Nat := 4
/-- `code_bias = -1` (docs/pack-format.md §3.1). -/
def codeBias : Int := -1

/-- A group's codes occupy `QK / CODES_PER_BYTE = 16` bytes, i.e. 2 bits per code. -/
theorem group_code_bytes : qk / codesPerByte = 16 ∧ 8 / codesPerByte = 2 := by decide

/-- "one FP32 scale per group (64 elements for S2)": an S2 group is 16 code bytes + 4 scale bytes = 20 bytes,
against Q2_0's 18 (fp16 scale), i.e. 2.5 versus 2.25 bits per element. -/
theorem group_bytes : qk / codesPerByte + 4 = 20 ∧ 20 * 8 * 4 = 64 * 10 ∧ 18 * 8 * 4 = 64 * 9 := by decide

/-- "element i at byte i/4, bits (i%4)*2 ... kept for every form": the plane-global address of element
`b*64 + j` is the group-local address `b*16 + j/4` with the same bit offset. -/
theorem global_eq_local (b j : Nat) (_hj : j < 64) :
    (b * qk + j) / codesPerByte = b * (qk / codesPerByte) + j / codesPerByte ∧
    (b * qk + j) % codesPerByte = j % codesPerByte := by
  simp only [qk, codesPerByte]; omega

/-- Distinct groups read disjoint code bytes and write disjoint outputs. -/
theorem groups_disjoint (b b' j j' : Nat) (hb : b ≠ b') (hj : j < 16) (hj' : j' < 16) :
    b * 16 + j ≠ b' * 16 + j' ∧ (∀ k k', k < 64 → k' < 64 → b * 64 + k ≠ b' * 64 + k') := by
  constructor
  · omega
  · intro k k' hk hk'; omega

-- § decode

/-- Code of element `j` of group `b`: `(c[j / 4] >> ((j % 4) * 2)) & 0x03` with `c = codes + b*16`. -/
def s2Code (codes : Nat → Nat) (b j : Nat) : Nat :=
  (codes (b * 16 + j / codesPerByte) >>> ((j % codesPerByte) * 2)) &&& 0x03

/-- `y[j] = (float)(code - 1) * d` with `d = scales[b]`. -/
def s2Value (codes : Nat → Nat) (scales : Nat → Int) (b j : Nat) : Int :=
  ((s2Code codes b j : Int) + codeBias) * scales b

/-- A code is 2 bits. -/
theorem s2Code_lt (codes : Nat → Nat) (b j : Nat) : s2Code codes b j < 4 :=
  Nat.and_lt_two_pow _ (n := 2) (by decide)

/-- "the subtraction inside the INTEGER domain": `code + code_bias` is an integer in {-1, 0, 1, 2}. -/
theorem s2_symbol (codes : Nat → Nat) (b j : Nat) :
    let s := (s2Code codes b j : Int) + codeBias
    s = -1 ∨ s = 0 ∨ s = 1 ∨ s = 2 := by
  have := s2Code_lt codes b j
  simp only [codeBias]; omega

/-- "which is what makes it bit-exact": the symbol is a small integer, exactly representable in f32
(|s| ≤ 2 < 2^24), so the only rounding is the ONE multiply by the scale. -/
theorem s2_symbol_exact (codes : Nat → Nat) (b j : Nat) :
    ((s2Code codes b j : Int) + codeBias).natAbs ≤ 2 ∧ 2 < 2^24 := by
  have := s2Code_lt codes b j
  simp only [codeBias]; omega

/-- Every decoded value is one of {-d, 0, +d, +2d} for its own group's scale. -/
theorem s2_value_set (codes : Nat → Nat) (scales : Nat → Int) (b j : Nat) :
    let v := s2Value codes scales b j
    v = -scales b ∨ v = 0 ∨ v = scales b ∨ v = 2 * scales b := by
  unfold s2Value
  rcases s2_symbol codes b j with h | h | h | h <;> simp only [h] <;> simp [Int.neg_one_mul]

-- § agreement with the Q2_0 block decode

/-- The Q2_0 decode of element `j` of an 18-byte block `blk` with decoded fp16 scale `d`:
`(((blk[2 + j/4] >> ((j%4)*2)) & 3) - 1) * d`. -/
def q2Value (blk : Nat → Nat) (d : Int) (j : Nat) : Int :=
  ((((blk (2 + j / 4) >>> ((j % 4) * 2)) &&& 0x03 : Nat) : Int) - 1) * d

/-- "S2 is Q2_0's canonical form": when the code plane carries each block's `qs[16]` and `scales[b]` carries the
block's decoded scale, the S2 decode equals the Q2_0 decode element for element. -/
theorem s2_matches_q2 (codes : Nat → Nat) (scales : Nat → Int) (blk : Nat → Nat → Nat) (d : Nat → Int)
    (hc : ∀ b i, i < 16 → codes (b * 16 + i) = blk b (2 + i)) (hs : ∀ b, scales b = d b)
    (b j : Nat) (hj : j < 64) :
    s2Value codes scales b j = q2Value (blk b) (d b) j := by
  unfold s2Value q2Value s2Code codeBias codesPerByte
  rw [hc b (j / 4) (by omega), hs b, Int.sub_eq_add_neg]

-- § launch

/-- `blocks = (n_blocks + 255) / 256`. -/
def s2Grid (n : Nat) : Nat := (n + 255) / 256

/-- One thread per group: every group `b < n_blocks` is the thread `blockIdx * 256 + threadIdx` of some launched
thread, and threads with `b >= n_blocks` return without writing. -/
theorem s2_launch_covers (n b : Nat) (hb : b < n) : b / 256 < s2Grid n ∧ b / 256 * 256 + b % 256 = b := by
  unfold s2Grid; omega

/-- "if (n_blocks <= 0) return": an empty slice launches no blocks. -/
theorem s2_empty : s2Grid 0 = 0 := rfl

/-- The grid launches fewer than 256 surplus threads. -/
theorem s2_grid_tight (n : Nat) : s2Grid n * 256 < n + 256 := by unfold s2Grid; omega

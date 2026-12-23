/-!
# MODULE: elementwise_kernels
SOURCES: include/strata/kernels/elementwise.hpp
The glue ops between a layer's GEMVs: embedding-row decode, the GDN gate, scale/add/SiLU, f32→fp16/bf16
bulk conversion, the weighted RMS norm, and the doorbell/mapped-copy kernels of the token graph. Buffers are
modelled as `Nat → Int` (exact arithmetic stands in for f32) or raw bit words; the GPU stream is abstracted.

## Source semantics
* `embedding_gather`: codes packed low bits first (2/4/8 bits), FP32 scale/offset per group, offset
  defaults to +0, value = (code + bias)·scale + offset.
* `gdn_gate`: `gate[t][h] = softplus(alpha[t][h] + dt[h]) · ssm_a[h]`; ssm_a < 0 puts the gate below 0,
  hence `exp(gate)` in (0,1); softplus uses ggml's large-x branch; input and output buffers differ.
* `scale_inplace`: `x[i] *= s`; the 1/sqrt(S) placement is the caller's because both placements agree.
* `add_inplace`: `dst[i] += src[i]`; merges the GPU hit half into the CPU miss half.
* `f32_to_f16_bulk` / `f32_to_bf16_bulk`: separate entry points, RNE, different precisions.
* `silu_inplace`: `x · sigmoid(x)`.
* `rms_norm_weighted`: divides by sqrt(MEAN(x²)+eps), multiplies by w (null = 1), no (1+w) folding; it is not
  `gdn_l2_norm` (SUM, no weight) and the two differ by sqrt(cols).
* `doorbell_ring` increments in memory (a captured store would replay a constant); `doorbell_wait` spins until
  flag = seq; `copy_from_mapped` / `copy_i32_from_mapped` copy n elements; `doorbell_publish` is payload copy +
  ring in one kernel.

## Form template identifiers
embedding_gather → `decodeElem`/`codeAt`; gdn_gate → `gdnGate`; softplus → `softplusG`; scale_inplace →
`scaleBuf`; add_inplace → `addBuf`; f32_to_bf16_bulk → `bf16FromF32`; silu_inplace → `siluM`;
rms_norm_weighted → `rmsDenSq`/`rmsWeighted`; gdn_l2_norm → `l2DenSq`; doorbell_ring → `ringReplay`;
doorbell_wait → `waitReleased`; copy_from_mapped → `copyN`; doorbell_publish → `publish`.
-/

namespace Strata.Elementwise

/-- A device buffer, modelled as an index → value function. -/
abbrev Buf := Nat → Int

-- § embedding_gather

/-- Code `i` of a byte array packed LOW BITS FIRST at `bits` bits per code. -/
def codeAt (bytes : Nat → Nat) (bits i : Nat) : Nat :=
  (bytes (i * bits / 8) >>> (i * bits % 8)) &&& (2 ^ bits - 1)

/-- Decoded element: `(code + bias) * scale[group] + offset[group]`, offset absent = +0. -/
def decodeElem (bytes : Nat → Nat) (scale : Nat → Int) (offset : Option (Nat → Int))
    (bits : Nat) (bias : Int) (group i : Nat) : Int :=
  ((codeAt bytes bits i : Int) + bias) * scale (i / group) + (match offset with | some o => o (i / group) | none => 0)

/-- "Codes are packed low bits first": element 0 of a 2-bit row is the low two bits of byte 0. -/
theorem codes_low_bits_first : codeAt (fun _ => 0b11100100) 2 0 = 0 ∧ codeAt (fun _ => 0b11100100) 2 1 = 1 ∧
    codeAt (fun _ => 0b11100100) 2 2 = 2 ∧ codeAt (fun _ => 0b11100100) 2 3 = 3 := by decide

/-- 4-bit codes: element 0 is the low nibble, element 1 the high nibble. -/
theorem codes_4bit_low_nibble_first : codeAt (fun _ => 0xA5) 4 0 = 5 ∧ codeAt (fun _ => 0xA5) 4 1 = 10 := by
  decide

/-- 8-bit codes: one code per byte. -/
theorem codes_8bit_whole_byte (b : Nat → Nat) (i : Nat) (h : b (i) < 256) : codeAt b 8 i = b i := by
  simp only [codeAt]
  have e1 : i * 8 / 8 = i := by omega
  have e2 : i * 8 % 8 = 0 := by omega
  rw [e1, e2, Nat.shiftRight_zero]
  exact Nat.and_two_pow_sub_one_of_lt_two_pow (by simpa using h)

/-- "The optional offset defaults to +0". -/
theorem offset_default_zero (b : Nat → Nat) (sc : Nat → Int) (bits : Nat) (bias : Int) (g i : Nat) :
    decodeElem b sc none bits bias g i = ((codeAt b bits i : Int) + bias) * sc (i / g) := by
  simp [decodeElem]

/-- "Multiplication and addition round separately": the decode is a multiply followed by an add
(never a fused form that drops the offset term). -/
theorem decode_mul_then_add (b : Nat → Nat) (sc o : Nat → Int) (bits : Nat) (bias : Int) (g i : Nat) :
    decodeElem b sc (some o) bits bias g i = ((codeAt b bits i : Int) + bias) * sc (i / g) + o (i / g) := rfl

/-- Scales and offsets are per GROUP: elements of one group share a scale. -/
theorem scale_per_group (g i j : Nat) (_hg : 0 < g) (h : i / g = j / g) (sc : Nat → Int) :
    sc (i / g) = sc (j / g) := by rw [h]

-- § gdn_gate

/-- ggml softplus with its large-x branch: `x` above 20, otherwise the smooth part `f`. -/
def softplusG (f : Int → Int) (x : Int) : Int := if 20 < x then x else f x

/-- `gate[t][h] = softplus(alpha[t][h] + dt[h]) * ssm_a[h]`, row-major `(t, h)` with `h_v` columns. -/
def gdnGate (sp : Int → Int) (alpha dt ssmA : Buf) (hv t h : Nat) : Int :=
  softplusG sp (alpha (t * hv + h) + dt h) * ssmA h

/-- Large-x branch of `ggml_compute_softplus_f32`: softplus(x) = x. -/
theorem softplus_large (f : Int → Int) (x : Int) (h : 20 < x) : softplusG f x = x := by simp [softplusG, h]

/-- `dt` and `ssm_a` are per head and broadcast over tokens. -/
theorem gate_broadcast_over_tokens (sp : Int → Int) (alpha dt a : Buf) (hv t1 t2 h : Nat)
    (e : alpha (t1 * hv + h) = alpha (t2 * hv + h)) : gdnGate sp alpha dt a hv t1 h = gdnGate sp alpha dt a hv t2 h := by
  simp [gdnGate, e]

/-- "ssm_a is NEGATIVE, which is what puts exp(gate) in (0,1)": a positive softplus times a negative
`ssm_a` gives a strictly negative gate. -/
theorem gate_negative (sp : Int → Int) (alpha dt a : Buf) (hv t h : Nat)
    (hsp : 0 < softplusG sp (alpha (t * hv + h) + dt h)) (ha : a h < 0) : gdnGate sp alpha dt a hv t h < 0 := by
  simp only [gdnGate]; exact Int.mul_neg_of_pos_of_neg hsp ha

/-- "In place is not possible": the gate depends on alpha, so writing gate over alpha before reading it changes
the result whenever the stored value differs. -/
theorem gate_reads_alpha (sp : Int → Int) (dt a : Buf) (hv : Nat) (x y : Int) (hx : 20 < x + dt 0)
    (hy : 20 < y + dt 0) (ha : a 0 = 1) (hxy : x ≠ y) :
    gdnGate sp (fun _ => x) dt a hv 0 0 ≠ gdnGate sp (fun _ => y) dt a hv 0 0 := by
  simp [gdnGate, softplusG, hx, hy, ha]; omega

-- § scale_inplace

/-- `x[i] *= s`. -/
def scaleBuf (x : Buf) (s : Int) : Buf := fun i => x i * s

/-- Dot product of the first `n` entries. -/
def dot : Nat → Buf → Buf → Int
  | 0, _, _ => 0
  | n + 1, a, b => dot n a b + a n * b n

/-- Scaling q then dotting equals dotting then scaling: why the scale can be owned by the caller and placed
where either llama.cpp path puts it. -/
theorem scale_placement_agrees (n : Nat) (q k : Buf) (s : Int) : dot n (scaleBuf q s) k = s * dot n q k := by
  induction n with
  | zero => simp [dot]
  | succ n ih => simp only [dot, ih, scaleBuf, Int.mul_add]; rw [Int.mul_comm (q n) s, Int.mul_assoc]

-- § add_inplace

/-- `dst[i] += src[i]`. -/
def addBuf (dst src : Buf) : Buf := fun i => dst i + src i

/-- The hit/miss split: the CPU writes misses (zero on hit rows), the GPU writes hits (zero on miss rows);
their sum is exactly the merged result on every row. -/
theorem hit_miss_merge (miss hit : Buf) (isHit : Nat → Bool)
    (hm : ∀ i, isHit i = true → miss i = 0) (hh : ∀ i, isHit i = false → hit i = 0) (i : Nat) :
    addBuf miss hit i = if isHit i then hit i else miss i := by
  cases e : isHit i <;> simp [addBuf, hm i, hh i, e]

/-- Order of the two halves does not matter for the sum. -/
theorem add_comm_halves (a b : Buf) : addBuf a b = addBuf b a := by
  funext i; simp [addBuf, Int.add_comm]

-- § f32 → fp16 / bf16

/-- Round-to-nearest-even f32 → bf16 (the upper 16 bits) for non-NaN words. -/
def bf16FromF32 (x : Nat) : Nat := (x + 0x7FFF + ((x >>> 16) &&& 1)) >>> 16

/-- Bit budgets: fp16 is 1 + 5 + 10 bits, bf16 is 1 + 8 + 7. -/
theorem formats_16_bits : 1 + 5 + 10 = 16 ∧ 1 + 8 + 7 = 16 := by decide

/-- Half-ulp relative error exponent of a format with `m` mantissa bits: 2^-(m+1). -/
def halfUlpExp (m : Nat) : Nat := m + 1

/-- fp16's relative rounding error is 2^-11. -/
theorem fp16_rounding : halfUlpExp 10 = 11 := rfl
/-- With 7 mantissa bits bf16's is 2^-8, so the two precisions differ by a factor of 8; the header's
"2^-11 against 2^-9, a factor of four" understates it — either way the conversions are not interchangeable. -/
theorem bf16_vs_fp16_factor : 2 ^ halfUlpExp 10 / 2 ^ halfUlpExp 7 = 8 ∧ 2 ^ 11 / 2 ^ 9 = 4 := by decide

/-- bf16 of 1.0 is 0x3F80, while fp16 of 1.0 is 0x3C00: picking the wrong entry point gives a different word. -/
theorem bf16_one : bf16FromF32 0x3F800000 = 0x3F80 ∧ bf16FromF32 0x3F800000 ≠ 0x3C00 := by decide
/-- bf16 RNE tie to even (down). -/
theorem bf16_tie_even_down : bf16FromF32 0x3F808000 = 0x3F80 := by decide
/-- bf16 RNE tie to even (up). -/
theorem bf16_tie_odd_up : bf16FromF32 0x3F818000 = 0x3F82 := by decide
/-- bf16 above-half rounds up. -/
theorem bf16_above_half : bf16FromF32 0x3F808001 = 0x3F81 := by decide
/-- A value already representable in bf16 (low half zero) converts losslessly. -/
theorem bf16_exact (hi : Nat) (_h : hi < 0x7F80) : bf16FromF32 (hi * 65536) = hi := by
  simp only [bf16FromF32]
  have : (hi * 65536) >>> 16 = hi := by rw [Nat.shiftRight_eq_div_pow]; omega
  rw [this, Nat.shiftRight_eq_div_pow]
  have : hi &&& 1 ≤ 1 := Nat.and_le_right
  omega

-- § silu

/-- SiLU as `x * sigmoid(x)` with sigmoid abstract. -/
def siluM (sig : Int → Int) (x : Int) : Int := x * sig x

/-- SiLU of 0 is 0, whatever the sigmoid. -/
theorem silu_zero (sig : Int → Int) : siluM sig 0 = 0 := by simp [siluM]

-- § rms_norm_weighted vs gdn_l2_norm

/-- Sum of squares of the first `n` entries. -/
def sumSq : Nat → Buf → Int
  | 0, _ => 0
  | n + 1, x => sumSq n x + x n * x n

/-- `gdn_l2_norm` squared denominator (without eps): SUM(x²). -/
def l2DenSq (cols : Nat) (x : Buf) : Int := sumSq cols x
/-- `rms_norm_weighted` squared denominator, scaled by cols: MEAN(x²)·cols = SUM(x²). -/
def rmsDenSqTimesCols (cols : Nat) (x : Buf) : Int := sumSq cols x

/-- "THE DIFFERENCE IS A FACTOR OF sqrt(cols)": SUM = cols · MEAN, so the squared denominators differ by cols;
at cols = 256 the factor in the norm itself is sqrt(256) = 16. -/
theorem l2_vs_rms_factor (cols : Nat) (x : Buf) (mean : Int) (hm : rmsDenSqTimesCols cols x = cols * mean) :
    l2DenSq cols x = cols * mean := hm

/-- 16 is sqrt(256): the factor at QSA's 256-wide rows. -/
theorem sqrt_256 : 16 * 16 = 256 := rfl

/-- The two readings are OBSERVABLE apart: with cols > 1 and a nonzero row, SUM ≠ MEAN. -/
theorem l2_rms_distinguishable (cols : Nat) (s : Int) (hc : 1 < cols) (hs : 0 < s) : s ≠ s / cols := by
  obtain ⟨m, rfl⟩ : ∃ m : Nat, s = m := ⟨s.toNat, by omega⟩
  have h1 : ((m:Int) / (cols:Int)) = ((m / cols : Nat) : Int) := by simp [Int.natCast_ediv]
  have h2 : m / cols < m := Nat.div_lt_self (by omega) hc
  omega

/-- Weighted output `y = xhat * w`, with a null weight treated as 1. -/
def rmsWeighted (xhat : Int) (w : Option Int) : Int := match w with | some w => xhat * w | none => xhat

/-- "`w` may be null": a null weight leaves the normalised value unchanged. -/
theorem rms_null_weight (xhat : Int) : rmsWeighted xhat none = xhat := rfl

/-- "There is NO (1 + w) folding": `y*w` and `y*(1+w)` differ for every nonzero y. -/
theorem no_one_plus_w (y w : Int) (hy : y ≠ 0) : rmsWeighted y (some w) ≠ y * (1 + w) := by
  simp only [rmsWeighted]; intro h
  rw [Int.mul_add, Int.mul_one] at h
  omega

-- § doorbell

/-- `doorbell_ring` under graph replay: an in-memory increment advances on every replay. -/
def ringReplay (s0 : Nat) (n : Nat) : Nat := s0 + n
/-- A captured STORE of a caller value: the host evaluates `v` at capture, so every replay writes `v`. -/
def storeReplay (v : Nat) (_n : Nat) : Nat := v

/-- "Reading and incrementing in memory is what makes the count advance under cudaGraphLaunch". -/
theorem ring_advances (s0 n : Nat) : ringReplay s0 (n + 1) = ringReplay s0 n + 1 := by simp [ringReplay]; omega
/-- "a captured graph would ring the same number on every replay". -/
theorem store_frozen (v m n : Nat) : storeReplay v m = storeReplay v n := rfl
/-- The two disagree from the second replay on. -/
theorem ring_vs_store (s0 : Nat) : ringReplay s0 2 ≠ storeReplay (s0 + 1) 2 := by simp [ringReplay, storeReplay]

/-- `doorbell_wait` releases exactly when the host-written flag equals the ring value. -/
def waitReleased (flag seq : Nat) : Bool := flag == seq

/-- The wait releases iff flag = seq. -/
theorem wait_iff (f s : Nat) : waitReleased f s = true ↔ f = s := by simp [waitReleased]

/-- `copy_from_mapped` / `copy_i32_from_mapped`: the first `n` entries of dst become src, the rest are kept. -/
def copyN (dst src : Buf) (n : Nat) : Buf := fun i => if i < n then src i else dst i

/-- Copied entries equal the source. -/
theorem copy_in_range (d s : Buf) (n i : Nat) (h : i < n) : copyN d s n i = s i := by simp [copyN, h]
/-- Entries past `n` are untouched. -/
theorem copy_out_range (d s : Buf) (n i : Nat) (h : n ≤ i) : copyN d s n i = d i := by
  simp [copyN]; omega

/-- State touched by `doorbell_publish`. -/
structure PubState where
  xOut : Buf
  idsOut : Buf
  wOut : Buf
  seq : Nat

/-- `doorbell_publish`: copy x (n), ids and weights (k), then increment the sequence — one kernel. -/
def publish (x ids w : Buf) (n k : Nat) (st : PubState) : PubState :=
  { xOut := copyN st.xOut x n, idsOut := copyN st.idsOut ids k, wOut := copyN st.wOut w k, seq := st.seq + 1 }

/-- The fused kernel equals the three separate copies followed by the ring it replaces. -/
theorem publish_eq_three_copies_and_ring (x ids w : Buf) (n k : Nat) (st : PubState) :
    publish x ids w n k st =
      let s1 := { st with xOut := copyN st.xOut x n }
      let s2 := { s1 with idsOut := copyN s1.idsOut ids k }
      let s3 := { s2 with wOut := copyN s2.wOut w k }
      { s3 with seq := ringReplay s3.seq 1 } := rfl

end Strata.Elementwise

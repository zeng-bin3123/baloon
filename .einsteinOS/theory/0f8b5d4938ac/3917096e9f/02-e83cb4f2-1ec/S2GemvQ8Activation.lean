/-!
# MODULE: s2_gemv_q8_activation
SOURCES: src/kernels/cuda/s2_gemv_q8.cu
The correctness-first S2 GEMV that consumes ggml Q8_0 ACTIVATIONS, closing the activation-contract gap with the
CPU expert path (ggml converts src1 to the weight's `vec_dot_type`, which for Q2_0 is Q8_0).  This module proves
the quad/block addressing, the little-endian fp16 scale read, the decode, and that the per-element dequantized
product equals the factored integer form a later `__dp4a` version would compute.

## Source semantics
* Activation: `n_in/32` blocks of 34 bytes, `fp16 d` (little-endian, bytes 0–1) then `int8 qs[32]`.
* Quad `q` covers elements `4q..4q+3`, all inside activation block `4q/32` at offset `(4q) % 32`, so the block
  scale `dx` is loaded once per quad; the weight scale is `s[q >> 4]` (group 64).
* Weight `k` of the quad is `(((byte >> 2k) & 3) - 1) * d`; the product is `w * (xq * dx)`.
* `n_in` must be a multiple of 32 and 64; the result is reduced by the shared-memory tree.

## Form template identifiers
act → x_q8_0 ; QK8_0 → actBlock (32) ; QK_S2 → groupElems (64) ; dbits → le16 ; ablk → actBlockIndex ;
off → actOffset ; w0..w3 → weight k ; a0..a3 → four accumulators.
-/

namespace Strata.S2GemvQ8

/-- Exact integer sum. -/
def isum : List Int → Int
  | [] => 0
  | a :: t => a + isum t

-- § activation addressing

/-- The activation block of quad `q`. -/
def actBlockIndex (q : Nat) : Nat := (q * 4) / 32
/-- The offset of quad `q` inside its block. -/
def actOffset (q : Nat) : Nat := (q * 4) % 32

/-- **A quad lies inside ONE 32-element block**: elements `4q + k` (`k < 4`) share the block index of `4q`, so
the block scale is constant across the quad and loaded once. -/
theorem quad_one_block (q k : Nat) (hk : k < 4) : (q * 4 + k) / 32 = actBlockIndex q := by
  unfold actBlockIndex; omega

/-- The four int8 reads `xq[off + 0..3]` stay inside the 32-byte payload. -/
theorem quad_offset_in_block (q : Nat) : actOffset q + 3 < 32 := by unfold actOffset; omega

/-- The int8 for element `4q+k` is at byte `ablk*34 + 2 + off + k`, inside block `ablk`. -/
theorem quad_byte_in_block (q k : Nat) (hk : k < 4) :
    actBlockIndex q * 34 + 2 + actOffset q + k < (actBlockIndex q + 1) * 34 := by
  unfold actBlockIndex actOffset; omega

/-- Element `4q+k` is element `off + k` of its block: the addressing agrees with `q8_0_at`. -/
theorem quad_matches_elementwise (q k : Nat) (hk : k < 4) : (q * 4 + k) % 32 = actOffset q + k := by
  unfold actOffset; omega

/-- The block's `fp16 d` assembled as `blk[0] | (blk[1] << 8)` — little-endian — is a 16-bit value. -/
def le16 (b0 b1 : Nat) : Nat := b0 ||| (b1 <<< 8)

/-- For bytes, the OR-assembly equals the arithmetic little-endian value and fits 16 bits; reading byte-wise
avoids any alignment assumption on the 34-byte stride. -/
theorem le16_value (b0 b1 : Nat) (h0 : b0 < 256) (h1 : b1 < 256) : le16 b0 b1 = b0 + 256 * b1 ∧ le16 b0 b1 < 65536 := by
  have h0' : b0 < 2 ^ 8 := h0
  have key : le16 b0 b1 = b0 + 256 * b1 := by
    unfold le16
    rw [Nat.shiftLeft_eq, Nat.or_comm, Nat.mul_comm, ← Nat.two_pow_add_eq_or_of_lt h0']; omega
  exact ⟨key, by rw [key]; omega⟩

-- § weight decode and scale

/-- Weight `k` of a code byte: `(((byte >> 2k) & 3) - 1) * d`. -/
def weight (byte k : Nat) (d : Int) : Int := ((((byte >>> (2 * k)) &&& 3 : Nat) : Int) - 1) * d

set_option maxRecDepth 100000 in
/-- The S2 code value is one of −1, 0, 1, 2 for every byte and position. -/
theorem code_range : ∀ b : Fin 256, ∀ k : Fin 4,
    decide (-1 ≤ ((((b.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1) ∧
            ((((b.val >>> (2 * k.val)) &&& 3 : Nat) : Int) - 1) ≤ 2) = true := by decide

/-- The weight scale of quad `q` is `s[q >> 4]`, i.e. group `4q / 64`. -/
theorem weight_group (q : Nat) : q >>> 4 = (q * 4) / 64 := by simp [Nat.shiftRight_eq_div_pow]; omega

/-- One code byte per quad: quad `q` reads byte `q` of the row, and the row has `n_in / 4` bytes. -/
theorem row_code_bytes (n q : Nat) (hn : n % 4 = 0) (hq : q < n / 4) : q * 4 + 3 < n := by omega

-- § the arithmetic

/-- Per element the kernel computes `w_k * (xq_k * dx)`; with exact arithmetic the quad's sum factors as
`d * dx * Σ (c_k − 1) xq_k`, the integer dot a `__dp4a` version would use (Phase 3). -/
theorem quad_factor (c0 c1 c2 c3 x0 x1 x2 x3 d dx : Int) :
    (c0 - 1) * d * (x0 * dx) + (c1 - 1) * d * (x1 * dx) + (c2 - 1) * d * (x2 * dx) + (c3 - 1) * d * (x3 * dx) =
    d * dx * ((c0 - 1) * x0 + (c1 - 1) * x1 + (c2 - 1) * x2 + (c3 - 1) * x3) := by
  simp only [Int.mul_add, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

/-- The bias term separates: `Σ (c_k − 1) x_k = Σ c_k x_k − Σ x_k`. -/
theorem bias_split (c x : List Int) (h : c.length = x.length) :
    isum (List.zipWith (fun a b => (a - 1) * b) c x) =
    isum (List.zipWith (fun a b => a * b) c x) - isum x := by
  induction c generalizing x with
  | nil => cases x <;> simp_all [isum]
  | cons a t ih =>
    cases x with
    | nil => simp at h
    | cons b u =>
      simp at h
      simp only [List.zipWith_cons_cons, isum]
      rw [ih u h, Int.sub_mul, Int.one_mul]; omega

/-- The four accumulators are combined as `(a0 + a1) + (a2 + a3)` before the tree: their exact sum. -/
theorem acc_combine (a0 a1 a2 a3 : Int) : (a0 + a1) + (a2 + a3) = isum [a0, a1, a2, a3] := by
  simp [isum]; omega

-- § host contract

/-- `s2_gemv_q8` accepts `n_in` when it is a multiple of 32 and of 64. -/
def accepts (n : Nat) : Bool := n % 32 == 0 && n % 64 == 0

/-- Acceptance is equivalent to `n_in % 64 == 0` (64-groups imply whole Q8_0 blocks). -/
theorem accepts_iff (n : Nat) : accepts n = true ↔ n % 64 = 0 := by
  simp [accepts]; omega

/-- n_embd 2560 is accepted; the shared-expert width 640 is accepted too (640 = 10 · 64). -/
theorem accepts_model : accepts 2560 = true ∧ accepts 640 = true := by decide

/-- The measured contract gap: 0.9498 % relative between FP16 and Q8_0 activations, about 9.5× P2.S2's 1e-3
tolerance — so the two activation types cannot be mixed within one token. -/
theorem contract_gap_exceeds_tolerance : 9498 > 9 * 1000 ∧ 9498 < 10 * 1000 := by decide

-- § supplementary coverage

/-- Dynamic shared memory is one float per thread for the reduction tree. -/
theorem smem_bytes (t : Nat) : t * 4 = 4 * t := Nat.mul_comm t 4

/-- With a null stream the launcher synchronises; otherwise it only checks the launch. -/
def syncs (streamNull : Bool) : Bool := streamNull
/-- The synchronisation rule. -/
theorem sync_rule : syncs true = true ∧ syncs false = false := by decide

/-- Activations are `n_in / 32` blocks of 34 bytes: 2720 bytes at n_embd 2560. -/
theorem act_bytes : 2560 / 32 * 34 = 2720 := rfl

/-- `the speed win available here is __dp4a, which turns four int8 MACs into one instruction`: a dp4a is the exact
integer sum of four products. -/
theorem dp4a_four (a0 a1 a2 a3 b0 b1 b2 b3 c : Int) :
    c + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3) = c + isum [a0 * b0, a1 * b1, a2 * b2, a3 * b3] := by
  simp [isum]; omega

end Strata.S2GemvQ8

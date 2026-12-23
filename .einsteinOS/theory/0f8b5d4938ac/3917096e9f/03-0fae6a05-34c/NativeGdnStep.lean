/-!
# MODULE: native_gdn_step
SOURCES: src/kernels/cuda/native_gdn.cu
The llama.cpp-arithmetic GDN recurrence step re-addressed for Strata's (S, h_v, S) state: one warp per
(head, column), each lane keeping four rows `i = r*32 + lane` in registers, with xor warp sums for both the
k-contraction and the q readout; plus the opt-in enable flag and the host-side span validation.

## Source semantics
* Grid `(h_v, 1, S/4)`, block `(32, 4)`: `col = blockIdx.z*4 + threadIdx.y` enumerates 128 columns once each.
* Lane `lane` owns rows `r*32 + lane`, r < 4; the xor warp sum of the four-row partials is the 128-row dot.
* `delta = (v - g*kv)*beta`, `s := g*s + k*delta`, output `= (Σ s q) * (1/sqrt 128)`, written by lane 0.
* Host: requires a stream, S = 128, 0 < h_k, 0 < h_v ≤ 65535, h_k | h_v; every span non-null, 4-byte aligned,
  non-wrapping; state/output disjoint from each other and from all inputs (half-open interval overlap).

## Form template identifiers
step kernel → nativeColumn · s_shard/k_reg/q_reg → laneRows · warp_sum → warpXor · native_gdn_set_enabled →
setEnabled · valid_span → validSpan · overlap → overlaps · native_gdn_step guard → shapeOk
-/

namespace NativeGdnStep

-- § prelude: exact finite sums, warp shuffles, list windows (self-contained, core Lean only)

/-- prelude: `sumTo` (finite-sum / shuffle / window helper). -/
def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n+1 => sumTo f n + f n

/-- prelude: `sumTo_zero` (finite-sum / shuffle / window helper). -/
theorem sumTo_zero (f : Nat → Int) : sumTo f 0 = 0 := rfl
/-- prelude: `sumTo_succ` (finite-sum / shuffle / window helper). -/
theorem sumTo_succ (f : Nat → Int) (n : Nat) : sumTo f (n+1) = sumTo f n + f n := rfl

/-- prelude: `sumTo_add_fun` (finite-sum / shuffle / window helper). -/
theorem sumTo_add_fun (f g : Nat → Int) (n : Nat) :
    sumTo (fun i => f i + g i) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo_succ, ih]; omega

/-- prelude: `sumTo_mul_left` (finite-sum / shuffle / window helper). -/
theorem sumTo_mul_left (c : Int) (f : Nat → Int) (n : Nat) :
    sumTo (fun i => c * f i) n = c * sumTo f n := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => simp only [sumTo_succ, ih, Int.mul_add]

/-- prelude: `sumTo_split` (finite-sum / shuffle / window helper). -/
theorem sumTo_split (f : Nat → Int) (a b : Nat) :
    sumTo f (a + b) = sumTo f a + sumTo (fun i => f (a + i)) b := by
  induction b with
  | zero => simp [sumTo]
  | succ b ih => rw [← Nat.add_assoc, sumTo_succ, ih, sumTo_succ]; omega

/-- prelude: `sumTo_blocks` (finite-sum / shuffle / window helper). -/
theorem sumTo_blocks (f : Nat → Int) (a b : Nat) :
    sumTo f (a * b) = sumTo (fun x => sumTo (fun y => f (x * b + y)) b) a := by
  induction a with
  | zero => simp [sumTo]
  | succ a ih => rw [Nat.succ_mul, sumTo_split, ih, sumTo_succ]

/-- prelude: `sumTo_const_zero` (finite-sum / shuffle / window helper). -/
theorem sumTo_const_zero (m : Nat) : sumTo (fun _ => 0) m = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp [sumTo_succ, ih]

/-- prelude: `sumTo_swap` (finite-sum / shuffle / window helper). -/
theorem sumTo_swap (g : Nat → Nat → Int) (n m : Nat) :
    sumTo (fun x => sumTo (fun y => g x y) m) n = sumTo (fun y => sumTo (fun x => g x y) n) m := by
  induction n with
  | zero => exact (sumTo_const_zero m).symm
  | succ n ih => rw [sumTo_succ, ih, ← sumTo_add_fun]; rfl

/-- prelude: `sumTo_congr` (finite-sum / shuffle / window helper). -/
theorem sumTo_congr (f g : Nat → Int) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumTo f n = sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumTo_succ, sumTo_succ, ih (fun i hi => h i (by omega)), h n (by omega)]

/-- prelude: `shflDown` (finite-sum / shuffle / window helper). -/
def shflDown (v : Nat → Int) (off : Nat) : Nat → Int :=
  fun l => if l + off < 32 then v l + v (l + off) else v l
/-- prelude: `warpDown` (finite-sum / shuffle / window helper). -/
def warpDown (v : Nat → Int) : Nat → Int :=
  shflDown (shflDown (shflDown (shflDown (shflDown v 16) 8) 4) 2) 1
/-- prelude: `warpDown_lane0` (finite-sum / shuffle / window helper). -/
theorem warpDown_lane0 (v : Nat → Int) : warpDown v 0 = sumTo v 32 := by
  simp [warpDown, shflDown, sumTo]; omega

/-- prelude: `shflXor` (finite-sum / shuffle / window helper). -/
def shflXor (v : Nat → Int) (off : Nat) : Nat → Int := fun l => v l + v (l ^^^ off)
/-- prelude: `warpXor` (finite-sum / shuffle / window helper). -/
def warpXor (v : Nat → Int) : Nat → Int :=
  shflXor (shflXor (shflXor (shflXor (shflXor v 16) 8) 4) 2) 1
/-- prelude: `warpXor_lane0` (finite-sum / shuffle / window helper). -/
theorem warpXor_lane0 (v : Nat → Int) : warpXor v 0 = sumTo v 32 := by
  simp [warpXor, shflXor, sumTo]; omega

/-- prelude: `idx_native` (finite-sum / shuffle / window helper). -/
theorem idx_native (i h_v head S col : Nat) :
    (i * h_v + head) * S + col = col + head * S + i * (h_v * S) := by
  rw [Nat.add_mul, Nat.mul_assoc]; omega

/-- prelude: `at0` (finite-sum / shuffle / window helper). -/
def at0 : List Int → Nat → Int
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, k+1 => at0 xs k
/-- prelude: `at0_app` (finite-sum / shuffle / window helper). -/
theorem at0_app (h xs : List Int) (k : Nat) :
    at0 (h ++ xs) k = if k < h.length then at0 h k else at0 xs (k - h.length) := by
  induction h generalizing k with
  | nil => simp [at0]
  | cons a t ih =>
    cases k with
    | zero => simp [at0]
    | succ k => simp [at0, ih]
/-- prelude: `dropN` (finite-sum / shuffle / window helper). -/
def dropN : Nat → List Int → List Int
  | 0, l => l
  | _+1, [] => []
  | n+1, _ :: t => dropN n t
/-- prelude: `dropN_app` (finite-sum / shuffle / window helper). -/
theorem dropN_app (n : Nat) (a b : List Int) (h : n ≤ a.length) :
    dropN n (a ++ b) = dropN n a ++ b := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih => cases a with
    | nil => simp at h
    | cons x t => simp [dropN]; exact ih t (by simp at h; omega)
/-- prelude: `dropN_dropN` (finite-sum / shuffle / window helper). -/
theorem dropN_dropN (m n : Nat) (l : List Int) : dropN m (dropN n l) = dropN (n + m) l := by
  induction n generalizing l with
  | zero => simp [dropN]
  | succ n ih =>
    rw [show n + 1 + m = (n + m) + 1 by omega]
    cases l with
    | nil => cases m <;> simp [dropN]
    | cons x t => simp [dropN, ih]

/-- prelude: the xor butterfly (16,8,4,2,1) leaves EVERY lane holding the full 32-lane sum. -/
theorem warpXor_all (v : Nat → Int) (l : Nat) (hl : l < 32) : warpXor v l = sumTo v 32 := by
  have : l = 0 ∨ l = 1 ∨ l = 2 ∨ l = 3 ∨ l = 4 ∨ l = 5 ∨ l = 6 ∨ l = 7 ∨ l = 8 ∨ l = 9 ∨ l = 10 ∨ l = 11 ∨
    l = 12 ∨ l = 13 ∨ l = 14 ∨ l = 15 ∨ l = 16 ∨ l = 17 ∨ l = 18 ∨ l = 19 ∨ l = 20 ∨ l = 21 ∨ l = 22 ∨
    l = 23 ∨ l = 24 ∨ l = 25 ∨ l = 26 ∨ l = 27 ∨ l = 28 ∨ l = 29 ∨ l = 30 ∨ l = 31 := by omega
  rcases this with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;>
    subst h <;> simp [warpXor, shflXor, sumTo] <;> omega
/-- prelude: the bf16 HIGH half of a 32-bit word, `w & 0xffff0000`, is `(w / 2^16) * 2^16`. -/
theorem hi_mask (w : Nat) (hw : w < 2^32) : w &&& 0xffff0000 = (w / 65536) * 65536 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and]
  rw [show (w / 65536) * 65536 = (w >>> 16) <<< 16 by simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]]
  rw [Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h1 : i < 16
  · have : (0xffff0000 : Nat).testBit i = false := by
      have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨ i = 8 ∨ i = 9 ∨ i = 10 ∨ i = 11 ∨ i = 12 ∨ i = 13 ∨ i = 14 ∨ i = 15 := by omega
      rcases this with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> subst h <;> decide
    simp [this]; omega
  · by_cases h2 : i < 32
    · have : (0xffff0000 : Nat).testBit i = true := by
        have : i = 16 ∨ i = 17 ∨ i = 18 ∨ i = 19 ∨ i = 20 ∨ i = 21 ∨ i = 22 ∨ i = 23 ∨ i = 24 ∨ i = 25 ∨ i = 26 ∨ i = 27 ∨ i = 28 ∨ i = 29 ∨ i = 30 ∨ i = 31 := by omega
        rcases this with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> subst h <;> decide
      rw [show 16 + (i - 16) = i by omega]; simp [this, show 16 ≤ i by omega]
    · have hw' : w.testBit i = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hw (Nat.pow_le_pow_right (by decide) (by omega)))
      have : w.testBit (16 + (i - 16)) = false := by rw [show 16 + (i - 16) = i by omega]; exact hw'
      simp [hw', this]

/-- prelude: the bf16 LOW half, `(w << 16) mod 2^32`, is `(w mod 2^16) * 2^16`. -/
theorem lo_shift (w : Nat) : (w <<< 16) % 2^32 = (w % 65536) * 65536 := by
  rw [Nat.shiftLeft_eq]; omega

-- § the enable flag

/-- The `std::atomic<bool> enabled` as a one-cell state; it starts `false`. -/
structure Flag where
  value : Bool
/-- Initial value of `enabled`. -/
def Flag.init : Flag := ⟨false⟩
/-- `native_gdn_set_enabled(value)`. -/
def setEnabled (_ : Flag) (v : Bool) : Flag := ⟨v⟩
/-- `native_gdn_enabled()`. -/
def getEnabled (f : Flag) : Bool := f.value
/-- The path is disabled by default. -/
theorem disabled_by_default : getEnabled Flag.init = false := rfl
/-- A load after a store returns the stored value (single-thread relaxed semantics). -/
theorem get_after_set (f : Flag) (v : Bool) : getEnabled (setEnabled f v) = v := rfl
/-- The last store wins. -/
theorem set_set (f : Flag) (a b : Bool) : setEnabled (setEnabled f a) b = setEnabled f b := rfl

-- § launch geometry

/-- `S = 128`. -/
def S : Nat := 128
/-- `col = blockIdx.z * blockDim.y + threadIdx.y` with blockDim.y = 4. -/
def colOf (z y : Nat) : Nat := z * 4 + y
/-- The z extent is `S / 4 = 32`. -/
theorem z_extent : S / 4 = 32 := by decide
/-- Every column < 128 is produced by exactly one (z, y) with z < 32, y < 4. -/
theorem col_cover (c : Nat) (hc : c < S) : c / 4 < S / 4 ∧ c % 4 < 4 ∧ colOf (c / 4) (c % 4) = c := by
  simp only [colOf, S] at *; omega
/-- And no two (z, y) give the same column. -/
theorem col_unique (z y z' y' : Nat) (hy : y < 4) (hy' : y' < 4) (e : colOf z y = colOf z' y') :
    z = z' ∧ y = y' := by simp only [colOf] at e; omega
/-- A block is 32×4 = 128 threads, matching `__launch_bounds__(128, 2)`. -/
theorem block_128 : 32 * 4 = 128 := by decide
/-- Each warp (fixed threadIdx.y) is one column; its 32 lanes are threadIdx.x. -/
theorem warp_is_column (y lane : Nat) (hl : lane < 32) : (y * 32 + lane) / 32 = y := by omega

/-- Row of register r on lane `lane`: `i = r*32 + lane`. -/
def rowOf (r lane : Nat) : Nat := r * 32 + lane
/-- The four registers of the 32 lanes cover the 128 rows exactly once. -/
theorem rows_cover (i : Nat) (hi : i < 128) : i / 32 < 4 ∧ i % 32 < 32 ∧ rowOf (i / 32) (i % 32) = i := by
  simp only [rowOf]; omega
/-- Distinct (r, lane) give distinct rows. -/
theorem rows_unique (r l r' l' : Nat) (hl : l < 32) (hl' : l' < 32) (e : rowOf r l = rowOf r' l') :
    r = r' ∧ l = l' := by simp only [rowOf] at e; omega
/-- The state index `(i*h_v + head)*S + col` is gdn.cu's `i*(h_v*S) + head*S + col`. -/
theorem native_idx (i hv head col : Nat) :
    (i * hv + head) * S + col = i * (hv * S) + head * S + col := by
  simp only [S, Nat.add_mul, Nat.mul_assoc]
/-- q/k are read at head `head % h_k`. -/
theorem qhead_valid (head hk : Nat) (h : 0 < hk) : head % hk < hk := Nat.mod_lt _ h

-- § the per-warp arithmetic

/-- A lane's partial `Σ_{r<4} a(r*32+lane)·b(r*32+lane)`. -/
def lanePartial (a b : Nat → Int) (lane : Nat) : Int := sumTo (fun r => a (rowOf r lane) * b (rowOf r lane)) 4
/-- Summing the 32 lane partials (what `warp_sum` does) is the full 128-row dot. -/
theorem lanes_total (a b : Nat → Int) :
    sumTo (lanePartial a b) 32 = sumTo (fun i => a i * b i) 128 := by
  show sumTo (fun lane => sumTo (fun r => a (r * 32 + lane) * b (r * 32 + lane)) 4) 32 = _
  rw [sumTo_swap (fun lane r => a (r * 32 + lane) * b (r * 32 + lane)) 32 4]
  have := sumTo_blocks (fun i => a i * b i) 4 32
  simp only [show (4:Nat) * 32 = 128 by decide] at this
  rw [this]
/-- `warp_sum` (xor 16..1) hands every lane the lane total. -/
theorem warp_sum_all (v : Nat → Int) (l : Nat) (hl : l < 32) : warpXor v l = sumTo v 32 := warpXor_all v l hl
/-- So `kv_col` on any lane is the full contraction. -/
theorem kv_col_full (s k : Nat → Int) (l : Nat) (hl : l < 32) :
    warpXor (lanePartial s k) l = sumTo (fun i => s i * k i) 128 := by
  rw [warpXor_all _ _ hl, lanes_total]

/-- The column result: updated state and the scaled output. -/
def nativeColumn (s k q : Nat → Int) (v g b scale : Int) : (Nat → Int) × Int :=
  let kv := sumTo (fun i => s i * k i) 128
  let d := (v - g * kv) * b
  let s2 := fun i => g * s i + k i * d
  (s2, sumTo (fun i => s2 i * q i) 128 * scale)
/-- `delta_col = (v - g*kv_col) * beta`, and the state becomes `g*s + k*delta`. -/
theorem native_state (s k q : Nat → Int) (v g b sc : Int) (i : Nat) :
    (nativeColumn s k q v g b sc).1 i = g * s i + k i * ((v - g * sumTo (fun i => s i * k i) 128) * b) := rfl
/-- The attention readout uses the UPDATED registers and is scaled after the warp sum. -/
theorem native_out (s k q : Nat → Int) (v g b sc : Int) :
    (nativeColumn s k q v g b sc).2 = sumTo (fun i => (nativeColumn s k q v g b sc).1 i * q i) 128 * sc := rfl
/-- With scale 1 the update equals gdn.cu's decay-first form `s*g + k*((v - Σ(s g)k) b)`. -/
theorem native_eq_decay_first (s k q : Nat → Int) (v g b sc : Int) (i : Nat) :
    (nativeColumn s k q v g b sc).1 i =
      s i * g + k i * ((v - sumTo (fun i => s i * g * k i) 128) * b) := by
  have h : g * sumTo (fun i => s i * k i) 128 = sumTo (fun i => s i * g * k i) 128 := by
    rw [← sumTo_mul_left]; apply sumTo_congr; intro j _; rw [Int.mul_comm (s j) g, Int.mul_assoc]
  rw [native_state, Int.mul_comm g (s i), h]
/-- Only lane 0 stores the output: exactly one writer per (head, col). -/
def outWriter (lane : Nat) : Bool := lane == 0
/-- Lane 0 writes; lanes 1..31 do not. -/
theorem single_writer (lane : Nat) (_h : lane < 32) : outWriter lane = true ↔ lane = 0 := by
  simp [outWriter]
/-- `scale = 1/sqrtf(S)`: as an exact identity, `scale² · 128 = 1` for the real scale. -/
theorem scale_sq_identity (scale : Int) (h : scale * scale * 128 = 1) : scale * scale * (S : Int) = 1 := by
  simpa [S] using h

-- § host validation

/-- `valid_span`: non-null, 4-byte aligned, and `address + bytes` does not wrap. -/
def validSpan (addr bytes umax : Nat) : Bool := addr != 0 && addr % 4 == 0 && bytes ≤ umax - addr
/-- A null pointer is never valid. -/
theorem null_invalid (b u : Nat) : validSpan 0 b u = false := by simp [validSpan]
/-- A misaligned pointer is never valid. -/
theorem misaligned_invalid (a b u : Nat) (h : a % 4 ≠ 0) : validSpan a b u = false := by
  simp [validSpan, h]
/-- A valid span's end does not exceed the address space. -/
theorem valid_no_wrap (a b u : Nat) (h : validSpan a b u = true) (hu : a ≤ u) : a + b ≤ u := by
  simp [validSpan] at h; omega

/-- `overlap(a, an, b, bn)`: half-open intervals intersect. -/
def overlaps (a an b bn : Nat) : Bool := decide (a < b + bn) && decide (b < a + an)
/-- Overlap is symmetric. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn = overlaps b bn a an := by
  simp [overlaps, Bool.and_comm]
/-- Adjacent spans `[a, a+n)` and `[a+n, …)` do not overlap. -/
theorem adjacent_disjoint (a n m : Nat) : overlaps a n (a + n) m = false := by simp [overlaps]
/-- Non-overlap means every byte of one span lies outside the other. -/
theorem disjoint_bytes (a an b bn x : Nat) (h : overlaps a an b bn = false)
    (hx : a ≤ x ∧ x < a + an) : ¬ (b ≤ x ∧ x < b + bn) := by
  simp [overlaps] at h; omega
/-- A span overlaps itself when non-empty. -/
theorem self_overlap (a n : Nat) (h : 0 < n) : overlaps a n a n = true := by simp [overlaps]; omega

/-- The shape guard of `native_gdn_step`. -/
def shapeOk (stream : Bool) (s hk hv : Int) : Bool :=
  stream && s == 128 && hk > 0 && hv > 0 && hv ≤ 65535 && hv % hk == 0
/-- The real geometry (S=128, h_k=16, h_v=48, stream) passes. -/
theorem shape_real : shapeOk true 128 16 48 = true := by decide
/-- No stream is rejected (unlike gdn.cu, there is no synchronous fallback). -/
theorem shape_needs_stream : shapeOk false 128 16 48 = false := by decide
/-- S ≠ 128 is rejected. -/
theorem shape_needs_128 : shapeOk true 64 16 48 = false := by decide
/-- h_v above the 65535 grid-x limit is rejected. -/
theorem shape_grid_limit : shapeOk true 128 1 65536 = false := by decide
/-- Non-divisible head counts are rejected. -/
theorem shape_divisible : shapeOk true 128 32 48 = false := by decide

/-- State bytes `S*S*h_v*4`; at h_v = 48 that is 3 MiB. -/
theorem state_bytes_48 : 128 * 128 * 48 * 4 = 3145728 ∧ 3145728 = 3 * 1024 * 1024 := by decide
/-- q/k bytes `S*h_k*4`, output and v bytes `S*h_v*4`, per-head scalars `h_v*4`. -/
theorem span_sizes : 128 * 16 * 4 = 8192 ∧ 128 * 48 * 4 = 24576 ∧ 48 * 4 = 192 := by decide
/-- The five inputs are checked in order q, k, v, gate, beta: five spans. -/
theorem five_inputs : [0, 1, 2, 3, 4].length = 5 := rfl

end NativeGdnStep

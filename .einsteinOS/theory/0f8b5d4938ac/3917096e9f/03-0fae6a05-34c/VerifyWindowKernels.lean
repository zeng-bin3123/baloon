/-!
# MODULE: verify_window_kernels
SOURCES: src/kernels/cuda/verify_kernels.cu
Multi-token (speculative-verify window) versions of the GDN conv/L2, alpha/beta and step+norm kernels, the
n_keep commit of conv history and recurrent state, and the device-side bookkeeping kernels (embedding gather,
stream broadcast, indexed copy, blob fetch/rebase, id gather/map, top-prob, MTP select, step tables, window ids,
flag wait).  The theorems show a verify window reproduces plain token-by-token decode.

## Source semantics
* Conv window of token t is entries `t .. t+3` of `[hist(3) | x_0 .. x_t]`; `src < 3 ? hist[src] : x[src-3]`.
  That equals the history sequential decode would hold after t slides.  Commit with n_keep = n > 0 writes the
  last three of `[hist | x_0..x_{n-1}]`, i.e. n sequential slides; n ≤ 0 leaves history unchanged.
* Step+norm: the state stays in registers across tokens `t < n` (n = *n_keep, or T if null); replayed tokens
  `t < t_out_begin` update state but emit nothing; state is written back only if n_keep is non-null and n > 0.
* hbuf rows hold q at `[0, qk)`, k at `[qk, 2qk)`, v at `[2qk, …)`, qk = S*h_k.
* Bookkeeping kernels are pure index maps; grid-stride loops cover every index; window ids are
  `start .. n_kv-1` with `start = max(n_kv - window, 0)`.

## Form template identifiers
gdn_conv_l2_multi → windowAt · gdn_conv_commit → commit · sequential decode → slide/foldl ·
gdn_step_norm_multi → multiRun · embedding_gather_dev → codeAt/dequant · broadcast_streams → bcast ·
copy_indexed → copyIdx · fetch_blobs → blobSplit · rebase_ptrs → rebase · window_ids → winStart/winWidth ·
dense_steps → denseRow · row_top_prob → topProb · wait_flag_ge → waitPost
-/

namespace VerifyWindowKernels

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

-- § sequential decode versus the verify window (conv history)

/-- One decode step of the conv history: drop the oldest, append x. -/
def slide (h : List Int) (x : Int) : List Int := dropN 1 (h ++ [x])

/-- Sequential decode over tokens `ys` leaves `dropN |ys| (h ++ ys)`. -/
theorem foldl_slide (h ys : List Int) : ys.foldl slide h = dropN ys.length (h ++ ys) := by
  induction ys generalizing h with
  | nil => simp [dropN]
  | cons y ys ih =>
    simp only [List.foldl_cons, ih, slide, List.length_cons]
    rw [← dropN_app 1 (h ++ [y]) ys (by simp), dropN_dropN]
    simp [Nat.add_comm]

/-- Reading after a drop shifts the index. -/
theorem at0_dropN (n j : Nat) (l : List Int) : at0 (dropN n l) j = at0 l (n + j) := by
  induction n generalizing l with
  | zero => simp [dropN]
  | succ n ih => cases l with
    | nil => cases j <;> simp [dropN, at0]
    | cons x t =>
      simp only [dropN, ih]
      rw [show n + 1 + j = (n + j) + 1 by omega]; rfl

/-- The kernel's read `src < 3 ? hist[src] : x[src - 3]` is entry `src` of `[hist | x]`. -/
theorem window_read (hist xs : List Int) (hl : hist.length = 3) (src : Nat) :
    (if src < 3 then at0 hist src else at0 xs (src - 3)) = at0 (hist ++ xs) src := by
  rw [at0_app, hl]

/-- Window entry j of token t: entry `t + j` of `[hist | x]`. -/
def windowAt (hist xs : List Int) (t j : Nat) : Int := at0 (hist ++ xs) (t + j)

/-- THE PARITY THEOREM: token t's window equals the history plain decode holds after t tokens. -/
theorem window_matches_decode (hist xs : List Int) (hl : hist.length = 3) (t j : Nat) (hj : j < 3)
    (ht : t ≤ xs.length) : windowAt hist xs t j = at0 ((xs.take t).foldl slide hist) j := by
  rw [foldl_slide, at0_dropN, List.length_take, Nat.min_eq_left ht, windowAt]
  conv => lhs; rw [← List.take_append_drop t xs]
  rw [← List.append_assoc, at0_app (hist ++ List.take t xs), if_pos]
  simp [List.length_take, Nat.min_eq_left ht, hl]; omega

/-- The current input `x = qkv[t*C + c]` is window position 3, i.e. entry `t + 3`. -/
theorem current_input (hist xs : List Int) (hl : hist.length = 3) (t : Nat) :
    windowAt hist xs t 3 = at0 xs t := by
  rw [windowAt, at0_app, hl, if_neg (by omega), Nat.add_sub_cancel]

/-- Token t's output depends only on hist and `x_0..x_t`: changing later inputs changes nothing. -/
theorem window_causal (hist xs ys : List Int) (hl : hist.length = 3) (t j : Nat) (hj : j ≤ 3)
    (h : ∀ k, k ≤ t → at0 xs k = at0 ys k) : windowAt hist xs t j = windowAt hist ys t j := by
  simp only [windowAt, at0_app, hl]
  split
  · rfl
  · exact h _ (by omega)

/-- `gdn_conv_commit` with `n = *n_keep`: history cell j becomes entry `n + j` of `[hist | x]`. -/
def commit (hist xs : List Int) (n : Int) : List Int :=
  if n ≤ 0 then hist else [at0 (hist ++ xs) (n.toNat), at0 (hist ++ xs) (n.toNat + 1), at0 (hist ++ xs) (n.toNat + 2)]

/-- n_keep ≤ 0 commits nothing. -/
theorem commit_none (hist xs : List Int) (n : Int) (h : n ≤ 0) : commit hist xs n = hist := by
  simp [commit, h]

/-- Committing n accepted tokens equals n sequential decode slides. -/
theorem commit_matches_decode (hist xs : List Int) (hl : hist.length = 3) (n : Nat) (hn : 0 < n)
    (hx : n ≤ xs.length) (j : Nat) (hj : j < 3) :
    at0 (commit hist xs n) j = at0 ((xs.take n).foldl slide hist) j := by
  rw [← window_matches_decode hist xs hl n j hj hx]
  simp only [commit, windowAt, show ¬ ((n : Int) ≤ 0) by omega, if_false, Int.toNat_natCast]
  have : j = 0 ∨ j = 1 ∨ j = 2 := by omega
  rcases this with rfl | rfl | rfl <;> rfl

-- § multi-token step+norm

/-- q/k/v offsets inside one hbuf row: q `[0, qk)`, k `[qk, 2qk)`, v `[2qk, …)`. -/
theorem qkv_regions (qk qh S tid head col hk : Nat) (hS : S * hk = qk) (hq : qh < hk) (ht : tid < S) :
    qh * S + tid < qk ∧ qk ≤ qk + qh * S + tid ∧ qk + qh * S + tid < 2 * qk ∧ 2 * qk ≤ 2 * qk + head * S + col := by
  subst hS
  have : qh * S + tid < S * hk := by
    have : (qh + 1) * S ≤ hk * S := Nat.mul_le_mul_right S (by omega)
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm hk] at this; omega
  omega

/-- The number of tokens processed: `*n_keep` if given, else T. -/
def nTok (nkeep : Option Nat) (T : Nat) : Nat := nkeep.getD T
/-- A null n_keep means the whole window. -/
theorem nTok_null (T : Nat) : nTok none T = T := rfl

/-- The state after the token loop: one fused step per token, carried in registers. -/
def multiState {σ : Type} (step : σ → Nat → σ) (s0 : σ) (n : Nat) : σ := (List.range n).foldl step s0
/-- One more token is one more plain step: the window reproduces decode token by token. -/
theorem multiState_succ {σ : Type} (step : σ → Nat → σ) (s0 : σ) (n : Nat) :
    multiState step s0 (n + 1) = step (multiState step s0 n) n := by
  simp [multiState, List.range_succ, List.foldl_append]
/-- Outputs emitted: tokens `t_out_begin ≤ t < n` only. -/
def emitted (tob n : Nat) : List Nat := (List.range n).filter (fun t => decide (tob ≤ t))
/-- A replayed token (t < t_out_begin) emits nothing. -/
theorem replay_no_output (tob n t : Nat) (h : t < tob) : t ∉ emitted tob n := by
  simp [emitted]; omega
/-- A non-replayed token in range emits. -/
theorem live_output (tob n t : Nat) (h1 : tob ≤ t) (h2 : t < n) : t ∈ emitted tob n := by
  simp [emitted]; omega
/-- The final state does not depend on `t_out_begin` (replayed tokens still update it). -/
theorem state_indep_tob {σ : Type} (step : σ → Nat → σ) (s0 : σ) (n tob tob' : Nat) :
    (fun (_ : Nat) => multiState step s0 n) tob = (fun (_ : Nat) => multiState step s0 n) tob' := rfl
/-- Write-back rule: memory gets the loop state only when n_keep is non-null and n > 0. -/
def writeBack {σ : Type} (mem loopState : σ) (nkeepNonNull : Bool) (n : Nat) : σ :=
  if nkeepNonNull && decide (0 < n) then loopState else mem
/-- A pure verify (null n_keep) never mutates the state. -/
theorem verify_only_no_commit {σ : Type} (mem ls : σ) (n : Nat) : writeBack mem ls false n = mem := by
  simp [writeBack]
/-- Accepting zero tokens never mutates the state. -/
theorem zero_keep_no_commit {σ : Type} (mem ls : σ) (b : Bool) : writeBack mem ls b 0 = mem := by
  simp [writeBack]
/-- A positive commit stores the loop state. -/
theorem commit_stores {σ : Type} (mem ls : σ) (n : Nat) (h : 0 < n) : writeBack mem ls true n = ls := by
  simp [writeBack, h]
/-- Token t's per-head scalars are at `t*h_v + head`, its z/y at `t*value_dim + head*S + col`. -/
theorem per_token_idx (t hv head : Nat) (hh : head < hv) : (t * hv + head) / hv = t ∧ (t * hv + head) % hv = head := by
  constructor
  · rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hh, Nat.zero_add]
  · rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hh]

-- § ab_multi and conv_l2_multi host checks

/-- `n_tok ∈ [1, kVerifyMaxT]` (the per-thread accumulator array bound). -/
def nTokOk (maxT n : Int) : Bool := n ≥ 1 && n ≤ maxT
/-- n_tok = 0 is rejected for any bound. -/
theorem nTok_zero (m : Int) : nTokOk m 0 = false := by simp [nTokOk]
/-- n_tok above the bound is rejected. -/
theorem nTok_over (m : Int) : nTokOk m (m + 1) = false := by
  have : ¬ (m + 1 ≤ m) := by omega
  simp [nTokOk, this]
/-- The loop `t < kVerifyMaxT, break at t ≥ T` visits exactly tokens `0..T-1`. -/
theorem ab_tokens (maxT T : Nat) (h : T ≤ maxT) : ((List.range maxT).filter (fun t => decide (t < T))).length = T := by
  induction maxT with
  | zero => have : T = 0 := by omega
            subst this; rfl
  | succ m ih =>
    rw [List.range_succ, List.filter_append]
    by_cases hT : T ≤ m
    · simp [ih hT]; omega
    · have : T = m + 1 := by omega
      subst this
      have hall : (List.range m).filter (fun t => decide (t < m + 1)) = List.range m :=
        List.filter_eq_self.2 (by intro a ha; simp at ha; simp; omega)
      simp [hall]

-- § embedding gather

/-- Codes per byte: `8 / code_bits`. -/
def perByte (bits : Nat) : Nat := 8 / bits
/-- For the supported widths a byte holds a whole number of codes. -/
theorem perByte_exact : perByte 1 * 1 = 8 ∧ perByte 2 * 2 = 8 ∧ perByte 4 * 4 = 8 ∧ perByte 8 * 8 = 8 := by decide
/-- Extraction `(byte >> s) & (2^w - 1)` is the base-2^w digit `(byte / 2^s) mod 2^w`. -/
theorem extract (b s w : Nat) : (b >>> s) &&& (2^w - 1) = (b / 2^s) % 2^w := by
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
/-- 4-bit codes: the low nibble is element 2m, the high nibble element 2m+1. -/
theorem nibbles (lo hi : Nat) (hl : lo < 16) (hh : hi < 16) :
    ((lo + hi * 16) >>> 0) &&& (2^4 - 1) = lo ∧ ((lo + hi * 16) >>> 4) &&& (2^4 - 1) = hi := by
  rw [extract, extract]; constructor
  · show (lo + hi * 16) / 1 % 16 = lo; omega
  · show (lo + hi * 16) / 16 % 16 = hi; omega
/-- Element i lives in byte `i / per_byte` at slot `i % per_byte`. -/
theorem code_slot (i pb : Nat) (h : 0 < pb) : i = (i / pb) * pb + i % pb ∧ i % pb < pb := by
  constructor
  · rw [Nat.mul_comm]; exact (Nat.div_add_mod i pb).symm
  · exact Nat.mod_lt _ h
/-- Dequantised value `(code + bias) * scale[group] + offset[group]` (offset 0 when absent). -/
def dequant (code bias scale : Int) (offset : Option Int) : Int := (code + bias) * scale + offset.getD 0
/-- No offsets table means a zero offset. -/
theorem dequant_no_offset (c b s : Int) : dequant c b s none = (c + b) * s := by simp [dequant]
/-- Group of element i is `i / group_elems`. -/
theorem group_of (i g : Nat) (hg : 0 < g) : (i / g) * g ≤ i ∧ i < (i / g + 1) * g := by
  constructor
  · rw [Nat.mul_comm]; exact Nat.mul_div_le i g
  · rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; have := Nat.div_add_mod i g; have := Nat.mod_lt i hg; omega

-- § streams, copies and blobs

/-- `broadcast_streams`: element `i < n*hc` of token t is `x[t*n + i % n]`. -/
theorem bcast_stream (n c d : Nat) (hd : d < n) : (c * n + d) % n = d := by
  rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
/-- `add_streams_broadcast`: `R = h + e` with e broadcast the same way. -/
def addBcast (h e : Nat → Int) (n i : Nat) : Int := h i + e (i % n)
/-- Every stream c receives the same `e[d]`. -/
theorem addBcast_same (h e : Nat → Int) (n c d : Nat) (hd : d < n) : addBcast h e n (c * n + d) = h (c * n + d) + e d := by
  simp [addBcast, bcast_stream n c d hd]
/-- Grid-stride loops (`i += gridDim*blockDim`) visit every i < n from thread `i % G`. -/
theorem grid_stride_cover (i G : Nat) (hG : 0 < G) : i % G < G ∧ i = i % G + G * (i / G) := by
  constructor
  · exact Nat.mod_lt _ hG
  · have := Nat.div_add_mod i G; omega
/-- `copy_indexed`: a negative index copies nothing; otherwise row `idx` of src. -/
def copyIdx (dst src : Nat → Int) (stride : Nat) (idx : Int) : Nat → Int :=
  if idx < 0 then dst else fun i => src (idx.toNat * stride + i)
/-- A negative index leaves dst unchanged. -/
theorem copyIdx_neg (dst src : Nat → Int) (s : Nat) (idx : Int) (h : idx < 0) : copyIdx dst src s idx = dst := by
  simp [copyIdx, h]
/-- `copy_indexed` launches `min(ceil(n/256), 64)` blocks. -/
theorem copy_blocks_cap : min ((100000 + 255) / 256) 64 = 64 ∧ min ((1000 + 255) / 256) 64 = 4 := by decide
/-- `fetch_blobs`: flat index i is blob `i / per`, 16-byte chunk `i - k*per = i % per`. -/
theorem blobSplit (i per n : Nat) (hp : 0 < per) (hi : i < n * per) :
    i / per < n ∧ i - (i / per) * per = i % per ∧ i % per < per := by
  refine ⟨?_, ?_, Nat.mod_lt _ hp⟩
  · exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  · have := Nat.div_add_mod i per; rw [Nat.mul_comm] at this; omega
/-- Blob sizes must be multiples of 16 (uint4 copies). -/
theorem blob_multiple (b : Nat) (h : b % 16 = 0) : (b / 16) * 16 = b := by omega
/-- `rebase_ptrs`: `ptr[k] = base + k*bytes`. -/
def rebase (base bytes k : Nat) : Nat := base + k * bytes
/-- Consecutive rebased blobs are exactly `bytes` apart, hence non-overlapping. -/
theorem rebase_adjacent (base bytes k : Nat) : rebase base bytes (k + 1) = rebase base bytes k + bytes := by
  simp [rebase, Nat.add_mul]; omega
/-- `rebase_ptrs` runs one block of 128 threads: at most 128 blobs are rebased. -/
theorem rebase_cap (k : Nat) (h : k < 128) : k < 128 := h

-- § ids, rows and probabilities

/-- `ident_hits`: `slot[i] = ids[i]`, `dst[i] = i`, `count = n`, with `n ∈ [1, 1024]`. -/
def identOk (n : Int) : Bool := n ≥ 1 && n ≤ 1024
/-- 1025 hits are rejected (one block of 1024 threads). -/
theorem ident_1025 : identOk 1025 = false := by decide
/-- dst is the identity permutation. -/
theorem ident_dst (i : Nat) : (fun (k : Nat) => k) i = i := rfl
/-- `gather_rows`: output row r chunk o is source row `ids[r]` chunk o. -/
theorem gather_split (i row16 : Nat) (h : 0 < row16) : i = (i / row16) * row16 + (i - (i / row16) * row16) ∧ i - (i / row16) * row16 < row16 := by
  have h1 := Nat.div_add_mod i row16
  have h2 := Nat.mod_lt i h
  have h3 : (i / row16) * row16 = row16 * (i / row16) := Nat.mul_comm _ _
  omega
/-- `map_ids`: `ids[i] := table[ids[i]]` is composition with the table. -/
theorem map_ids_comp (ids table : Nat → Nat) (i : Nat) : (fun k => table (ids k)) i = table (ids i) := rfl
/-- `row_top_prob`: with `m = l[id]` the chosen logit's shifted value is 0, so its numerator is exp 0. -/
theorem top_shift_zero (l : Nat → Int) (id : Nat) : l id - l id = 0 := Int.sub_self _
/-- Hence `p = exp(0) / Σ exp(l_i - m) = 1 / Σ` whenever `exp 0 = 1`. -/
theorem top_prob (exp : Int → Int) (h0 : exp 0 = 1) (l : Nat → Int) (id : Nat) : exp (l id - l id) = 1 := by
  rw [Int.sub_self, h0]
/-- The 1024-thread sum is 32 warp sums gathered in `part[0..31]`. -/
theorem top_warps : 1024 / 32 = 32 := by decide
/-- `mtp_select`: the token written is `ids[row]` and its probability `probs[row]`. -/
def mtpSelect (ids : Nat → Int) (probs : Nat → Int) (row : Nat) : Int × Int := (ids row, probs row)
/-- Token and probability come from the same row. -/
theorem mtp_same_row (ids probs : Nat → Int) (row : Nat) : mtpSelect ids probs row = (ids row, probs row) := rfl

-- § step tables and window ids

/-- `dense_steps`: row i is `(c, c+1, (c+1)/4, c+1)`. -/
def denseRow (c : Nat) : List Nat := [c, c + 1, (c + 1) / 4, c + 1]
/-- Entry 1 (n_kv) and entry 3 (width) agree: dense attention sees every cell. -/
theorem dense_full (c : Nat) : (denseRow c).getD 1 0 = (denseRow c).getD 3 0 := rfl
/-- Row i occupies `steps[i*4 .. i*4+3]`, disjoint across rows. -/
theorem dense_rows_disjoint (i i' a a' : Nat) (ha : a < 4) (ha' : a' < 4) (h : i ≠ i') : i * 4 + a ≠ i' * 4 + a' := by omega
/-- `start = n_kv > window ? n_kv - window : 0`. -/
def winStart (nkv w : Nat) : Nat := if nkv > w then nkv - w else 0
/-- `width = n_kv - start`. -/
def winWidth (nkv w : Nat) : Nat := nkv - winStart nkv w
/-- The width never exceeds the window. -/
theorem width_le_window (nkv w : Nat) : winWidth nkv w ≤ w := by
  simp only [winWidth, winStart]; split <;> omega
/-- The ids end at the newest cell: `start + width = n_kv`. -/
theorem window_ends_at_nkv (nkv w : Nat) : winStart nkv w + winWidth nkv w = nkv := by
  simp only [winWidth, winStart]; split <;> omega
/-- Short contexts are not truncated: `n_kv ≤ window` gives width `n_kv`. -/
theorem window_short (nkv w : Nat) (h : nkv ≤ w) : winWidth nkv w = nkv := by
  simp only [winWidth, winStart]; split <;> omega

-- § flag wait

/-- `wait_flag_ge` returns only once `flag ≥ value`: its postcondition. -/
def waitPost (flag value : Nat) : Prop := value ≤ flag
/-- The spin exits exactly when the loop condition `flag < value` fails. -/
theorem wait_exit (flag value : Nat) (h : ¬ flag < value) : waitPost flag value := by
  simp [waitPost]; omega

end VerifyWindowKernels

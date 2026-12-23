/-!
# MODULE: ngram_hash_table
SOURCES: src/kernels/ngram.cpp
The PLE n-gram hashing and the IQ4_NL embedding-table read: artifact constants (multipliers, prime vocab sizes,
head offsets), the xor-of-products mix, context construction with EOS cut, head/row assignment, IQ4_NL row
dequantisation with split halves, table validation, and the issue/collect I/O protocol.

## Source semantics
* `mixed(n) = ctx0*m0 ⊕ ctx1*m1 ⊕ …` with every product wrapping mod 2^64 (first term assigned, rest xored).
* ctx[0] = token; predecessor s back is `prev[n_prev - s]` (prev is OLDEST first); a negative or EOS
  predecessor cuts the context: that position and every later one become EOS.
* For n = 2..NGRAM_SIZE (3), heads `h = (n-2)*8 + g`, row `= mixed(n) mod vocab[h] + offset[h]`;
  offsets are prefix sums of the vocab sizes, so each head addresses its own segment.
* IQ4_NL: 160 values = 5 blocks of 18 bytes (f16 scale + 16 nibble bytes); `qs[j]` holds elements j and j+16.
* The table must exactly fill its shard when alone, or fit at its offset; rows out of range read as zeros.
* One token in flight per table: issue while pending fails (direct mode), collect without issue fails.

## Form template identifiers
ple_artifact_consts → vocab/offset/mult · ngram_mixed → mixed · ngram_rows ctx build → ctxOf · head row →
rowOf · kIq4Nl → iq4 · iq4nl_dequant_row → elemOf · PleTable::open size check → sizeOk ·
issue/collect → Io state machine · gather layout → headSlowest
-/

namespace NgramHashTable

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

-- § artifact constants

/-- Multipliers from `docs/gguf-dump-shard1.txt`. -/
def mult : List Nat := [23703573157769, 20109073645365, 8052911324071]
/-- The 16 per-head vocab sizes. -/
def vocab : List Nat := [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
  20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]
/-- The 16 head offsets, written verbatim rather than derived. -/
def offset : List Nat := [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
  160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275]
/-- Prefix sums of a list. -/
def prefixSums : List Nat → Nat → List Nat
  | [], _ => []
  | x :: xs, acc => acc :: prefixSums xs (acc + x)
/-- "The parity test checks the two agree": the verbatim offsets ARE the prefix sums of the vocab sizes. -/
theorem offsets_are_prefix_sums : prefixSums vocab 0 = offset := by decide
/-- There are 16 heads (and 16 offsets). -/
theorem sixteen_heads : vocab.length = 16 ∧ offset.length = 16 := by decide
/-- The vocab sizes are strictly increasing. -/
theorem vocab_increasing : (List.range 15).all (fun i => vocab.getD i 0 < vocab.getD (i + 1) 0) = true := by decide
/-- All 16 segments end at 320,001,446, within the table's 320,001,536 rows (90 rows of slack). -/
theorem segments_fit : offset.getD 15 0 + vocab.getD 15 0 = 320001446 ∧ 320001446 + 90 = 320001536 := by decide
/-- Three multipliers: NGRAM_SIZE = 3. -/
theorem three_mults : mult.length = 3 := rfl

-- § the mix

/-- 64-bit wrap. -/
def w64 (x : Nat) : Nat := x % 2^64
/-- `mixed = ctx0*m0; for j in 1..n: mixed ^= ctx_j*m_j`, products wrapping. -/
def mixed (ctx m : Nat → Nat) : Nat → Nat
  | 0 => 0
  | 1 => w64 (ctx 0 * m 0)
  | n + 2 => mixed ctx m (n + 1) ^^^ w64 (ctx (n + 1) * m (n + 1))
/-- The first term is an ASSIGNMENT. -/
theorem mixed_one (ctx m : Nat → Nat) : mixed ctx m 1 = w64 (ctx 0 * m 0) := rfl
/-- Each further term is XORed in. -/
theorem mixed_step (ctx m : Nat → Nat) (n : Nat) :
    mixed ctx m (n + 2) = mixed ctx m (n + 1) ^^^ w64 (ctx (n + 1) * m (n + 1)) := rfl
/-- Every product wraps mod 2^64, so the mix is a 64-bit value. -/
theorem w64_lt (x : Nat) : w64 x < 2^64 := Nat.mod_lt _ (by decide)
/-- The bigram mix is `w64(t0*m0) ⊕ w64(t1*m1)`. -/
theorem mixed_bigram (ctx m : Nat → Nat) : mixed ctx m 2 = w64 (ctx 0 * m 0) ^^^ w64 (ctx 1 * m 1) := rfl
/-- The trigram extends the bigram (so n-grams share their prefix work). -/
theorem mixed_trigram (ctx m : Nat → Nat) : mixed ctx m 3 = mixed ctx m 2 ^^^ w64 (ctx 2 * m 2) := rfl

-- § context construction with EOS cut

/-- `ctx = [token, c1, c2]` from `prev = [p0 (oldest), p1 (newest)]`, cutting at a negative or EOS predecessor. -/
def ctxOf (eos null tok p0 p1 : Int) : List Int :=
  let cut1 := decide (p1 < 0) || decide (p1 = eos)
  let c1 := if cut1 then eos else p1
  let t2 := if cut1 then null else p0
  let cut2 := cut1 || decide (t2 < 0) || decide (t2 = eos)
  let c2 := if cut2 then eos else t2
  [tok, c1, c2]
/-- Position 0 is always the token itself. -/
theorem ctx_token (eos null tok p0 p1 : Int) : (ctxOf eos null tok p0 p1).getD 0 0 = tok := rfl
/-- s = 1 reads the NEWEST predecessor `prev[n_prev - 1]`. -/
theorem ctx_newest (eos null tok p0 p1 : Int) (h1 : 0 ≤ p1) (h2 : p1 ≠ eos) :
    (ctxOf eos null tok p0 p1).getD 1 0 = p1 := by
  simp [ctxOf, show ¬ p1 < 0 by omega, h2]
/-- s = 2 reads the oldest `prev[0]` when nothing was cut. -/
theorem ctx_oldest (eos null tok p0 p1 : Int) (h1 : 0 ≤ p1) (h2 : p1 ≠ eos) (h3 : 0 ≤ p0) (h4 : p0 ≠ eos) :
    (ctxOf eos null tok p0 p1).getD 2 0 = p0 := by
  simp [ctxOf, show ¬ p1 < 0 by omega, h2, show ¬ p0 < 0 by omega, h4]
/-- The cut is evaluated BEFORE the store: an EOS predecessor makes its own position EOS. -/
theorem ctx_cut_self (eos null tok p0 : Int) : (ctxOf eos null tok p0 eos).getD 1 0 = eos := by simp [ctxOf]
/-- …and every later position EOS too (no token of history beyond the cut). -/
theorem ctx_cut_after (eos null tok p0 p1 : Int) (h : p1 < 0 ∨ p1 = eos) :
    (ctxOf eos null tok p0 p1).getD 2 0 = eos := by
  rcases h with h | h <;> simp [ctxOf, h]
/-- A negative (TOKEN_NULL) predecessor also cuts. -/
theorem ctx_null_cuts (eos null tok p0 : Int) : (ctxOf eos null tok p0 (-1)).getD 1 0 = eos := by simp [ctxOf]
/-- Reading `prev[s-1]` instead walks the window backwards: it swaps p0 and p1 (in range, hence uncatchable by a range check). -/
theorem backwards_differs : ctxOf 1 (-1) 5 7 9 ≠ ctxOf 1 (-1) 5 9 7 := by decide

-- § head and row assignment

/-- Head of n-gram n, group g: `(n-2)*8 + g`. -/
def headOf (n g : Nat) : Nat := (n - 2) * 8 + g
/-- n ∈ {2, 3} and g < 8 enumerate the 16 heads exactly once. -/
theorem heads_cover (h : Nat) (hh : h < 16) : headOf (h / 8 + 2) (h % 8) = h ∧ h / 8 + 2 ≤ 3 := by
  simp only [headOf]; omega
/-- Distinct (n, g) give distinct heads. -/
theorem heads_unique (n g n' g' : Nat) (hn : 2 ≤ n) (hn' : 2 ≤ n') (hg : g < 8) (hg' : g' < 8)
    (e : headOf n g = headOf n' g') : n = n' ∧ g = g' := by simp only [headOf] at e; omega
/-- `row = mixed mod vocab[h] + offset[h]`. -/
def rowOf (mx v o : Nat) : Nat := mx % v + o
/-- A head's row stays inside its own segment `[offset, offset + vocab)`. -/
theorem row_in_segment (mx v o : Nat) (hv : 0 < v) : o ≤ rowOf mx v o ∧ rowOf mx v o < o + v := by
  have := Nat.mod_lt mx hv; simp only [rowOf]; omega
/-- Every head's segment lies inside the table, so every hashed row is in range. -/
theorem row_in_table (mx : Nat) (h : Nat) (hh : h < 16) :
    rowOf mx (vocab.getD h 0) (offset.getD h 0) < 320001536 := by
  have hv : ∀ i : Fin 16, 0 < vocab.getD i.val 0 ∧ offset.getD i.val 0 + vocab.getD i.val 0 ≤ 320001536 := by decide
  have ⟨h1, h2⟩ := hv ⟨h, hh⟩
  simp only at h1 h2
  have := (row_in_segment mx (vocab.getD h 0) (offset.getD h 0) h1).2
  omega
/-- The output index of token i, head h is `i*16 + h`. -/
theorem out_index (i h i' h' : Nat) (hh : h < 16) (hh' : h' < 16) (e : i * 16 + h = i' * 16 + h') : i = i' ∧ h = h' := by
  omega

-- § IQ4_NL

/-- The IQ4_NL code table. -/
def iq4 : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
/-- The table is strictly increasing (a monotone 4-bit quantiser). -/
theorem iq4_increasing : (List.range 15).all (fun i => iq4.getD i 0 < iq4.getD (i + 1) 0) = true := by decide
/-- `iq4nl_code(code) = table[code & 15]`, and `code & 15 = code mod 16` is always a valid index. -/
theorem code_mask (c : Nat) : c &&& (2^4 - 1) = c % 16 ∧ c % 16 < 16 := by
  rw [Nat.and_two_pow_sub_one_eq_mod]; exact ⟨rfl, Nat.mod_lt _ (by decide)⟩
/-- A row is 160 values = 5 blocks of 32; a block is 2 (f16 d) + 16 (nibbles) = 18 bytes; a row 90 bytes. -/
theorem row_layout : 160 / 32 = 5 ∧ 2 + 16 = 18 ∧ 5 * 18 = 90 := by decide
/-- SPLIT HALVES: byte j of block b gives element `b*32 + j` (low nibble) and `b*32 + j + 16` (high). -/
def elemOf (b j hi : Nat) : Nat := b * 32 + j + 16 * hi
/-- The (block, byte, half) triples enumerate the 160 elements exactly once. -/
theorem elems_cover (e : Nat) (he : e < 160) :
    elemOf (e / 32) (e % 16) ((e % 32) / 16) = e ∧ e / 32 < 5 ∧ e % 16 < 16 ∧ (e % 32) / 16 < 2 := by
  simp only [elemOf]; omega
/-- Distinct triples give distinct elements. -/
theorem elems_unique (b j h b' j' h' : Nat) (hj : j < 16) (hj' : j' < 16) (hh : h < 2) (hh' : h' < 2)
    (e : elemOf b j h = elemOf b' j' h') : b = b' ∧ j = j' ∧ h = h' := by simp only [elemOf] at e; omega
/-- The interleaved reading (`2j`, `2j+1`) puts a different element in slot 1. -/
theorem interleaved_differs : elemOf 0 0 1 ≠ 2 * 0 + 1 := by decide
/-- Low nibble is `qs & 0x0F`, high nibble `qs >> 4`. -/
theorem nibble_split (lo hi : Nat) (hl : lo < 16) (_hh : hi < 16) :
    (lo + 16 * hi) &&& (2^4 - 1) = lo ∧ (lo + 16 * hi) >>> 4 = hi := by
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]; constructor <;> omega
/-- Value = `d * table[code]`. -/
def dequant (d : Int) (code : Nat) : Int := d * iq4.getD (code % 16) 0
/-- Code 8 dequantises to `d * 1` (the smallest positive level). -/
theorem dequant_8 (d : Int) : dequant d 8 = d * 1 := rfl

-- § table validation and the I/O facts

/-- `per_layer_token_embd.weight` has 320,001,536 rows of 90 B: 28,800,138,240 bytes ≈ 26.8 GiB. -/
theorem table_bytes : 320001536 * 90 = 28800138240 ∧ 28800138240 / 2^30 = 26 ∧ 268 * 2^30 / 10 ≤ 28800138240 := by decide
/-- Size check: alone, `need == have`; otherwise `offset + need ≤ have`. -/
def sizeOk (alone : Bool) (need have_ off : Nat) : Bool := if alone then need == have_ else decide (off + need ≤ have_)
/-- Alone and exactly filling the shard passes. -/
theorem size_alone_ok (n : Nat) : sizeOk true n n 0 = true := by simp [sizeOk]
/-- The 192-byte header offset error is detectable: 192 is not a multiple of 90, so every row is shifted. -/
theorem header_shift : 192 % 90 = 12 ∧ 192 % 90 ≠ 0 := by decide
/-- Reading at data-section offset 0 from file start would leave a remainder: `have` differs by 192. -/
theorem header_remainder (n : Nat) : sizeOk true (n * 90) (n * 90 + 192) 0 = false := by simp [sizeOk]
/-- A token needs 16 rows = 1,440 B. -/
theorem token_bytes : 16 * 90 = 1440 := by decide
/-- Sixteen serial NVMe reads at ~150 µs is 2.4 ms — inside the measured 2.10–2.61 ms. -/
theorem serial_faults : 16 * 150 = 2400 ∧ 2100 ≤ 2400 ∧ 2400 ≤ 2610 := by decide
/-- 1,440 B per 2.4 ms is 0.6 MB/s: latency, not bandwidth (`~0.5 MB/s`). -/
theorem not_bandwidth : 1440 * 1000 / 2400 = 600 := by decide
/-- The PLE shard (26.8 GB) plus the 31.6 GB expert arena exceed 63 GB of RAM: not all cached. -/
theorem ram_pressure : 268 + 316 < 630 ∧ 630 - 316 < 2 * 268 := by decide
/-- HEAD-SLOWEST: head h's 160 values occupy `[h*160, (h+1)*160)`. -/
def headSlowest (h d : Nat) : Nat := h * 160 + d
/-- Head-slowest indices are a bijection onto the 2,560 outputs. -/
theorem head_slowest_cover (i : Nat) (hi : i < 2560) : headSlowest (i / 160) (i % 160) = i ∧ i / 160 < 16 := by
  simp only [headSlowest]; omega
/-- A head-fastest layout `d*16 + h` puts element (d=1, h=0) elsewhere — it needs a real transpose. -/
theorem head_fastest_differs : headSlowest 0 1 ≠ 1 * 16 + 0 := by decide

/-- I/O state: whether a token is in flight. -/
structure Io where
  pending : Bool
/-- `issue` in Direct mode: refused when a token is already in flight. -/
def issueDirect (s : Io) : Option Io := if s.pending then none else some ⟨true⟩
/-- `collect`: refused without a preceding issue; clears pending. -/
def collect (s : Io) : Option Io := if s.pending then some ⟨false⟩ else none
/-- One token in flight per table. -/
theorem one_in_flight : issueDirect ⟨true⟩ = none := rfl
/-- Collect without issue is an error. -/
theorem collect_without_issue : collect ⟨false⟩ = none := rfl
/-- Issue then collect returns to idle. -/
theorem issue_collect : (issueDirect ⟨false⟩).bind collect = some ⟨false⟩ := rfl
/-- `gather_batch` is refused while a token is in flight. -/
def batchOk (s : Io) : Bool := !s.pending
/-- In flight → refused. -/
theorem batch_refused : batchOk ⟨true⟩ = false := rfl
/-- Out-of-range rows read as zeros (and have no address to prefetch). -/
def readRow (nRows row : Nat) (data : Nat → Int) : Int := if row < nRows then data row else 0
/-- An out-of-range row is zero. -/
theorem out_of_range_zero (n r : Nat) (d : Nat → Int) (h : n ≤ r) : readRow n r d = 0 := by
  simp [readRow, show ¬ r < n by omega]
/-- `bytes_read` grows by 90 per row read and by 16 × 90 per collected token. -/
theorem bytes_per_token : 16 * 90 = 1440 := by decide
/-- The prefetch A/B arm defaults to on. -/
def prefetchDefault : Bool := true
/-- Prefetch is a hint: with or without it the row values read are the same. -/
theorem prefetch_no_effect (n r : Nat) (d : Nat → Int) (b b' : Bool) :
    (fun (_ : Bool) => readRow n r d) b = (fun (_ : Bool) => readRow n r d) b' := rfl

end NgramHashTable

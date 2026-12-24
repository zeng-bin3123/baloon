/-!
# MODULE: ple_hash_table_block_parity
SOURCES: src/kernels/ple_parity.cpp
The P2.S4 test of the PLE path: the n-gram hash against `ref/ngram.py`, the IQ4_NL table read against numpy
reading the original GGUF, and the PLE block against ggml's captured graph, stage by stage.

## Source semantics
Every tolerance check is NaN-safe (`le`/`gt` require a finite value first) and any non-finite entry turns a
normalised L1 into NaN.  The hash is XOR-mixed, reduced with `%` (not `&`), read oldest-first, and an EOS/NULL
cut propagates forward through the window; each rival reading yields a valid in-range index, so each is
asserted observable.  The table is 90-byte IQ4_NL rows starting at `data_start`, decoded split-half, gathered
head-slowest.  The block's conv reads rows `t + 0, 3, 6, 9` of `[hist(9) | normalized]`, its history slides by
one normalized row per token, its state is row-fastest, its weight is `w[k + kern*c]`.

## Form template identifiers
`le`/`gt` → finite_le/finite_gt; `rel_l1` → rel_l1_or_nan; `read_at` → read_slice; `ple_history_advance` →
history_slide; `ngram_mixed` → hash_mix; `C.offset`/`C.vocab` → head_offset/head_vocab; `table.gather` →
gather_head_slowest; `load_capture` → capture_validate; `PleOut` fields → stage_outputs.
-/

namespace Strata.PleParity

-- § NaN-safe tolerance checks

/-- A compared quantity: a finite value (scaled to an integer) or a non-finite one (NaN/inf). -/
inductive Val where
  | fin (x : Int)
  | nan
  deriving DecidableEq, Repr

/-- IEEE `x <= t`: false whenever `x` is NaN. -/
def rawLe : Val → Int → Bool
  | .fin x, t => decide (x ≤ t)
  | .nan, _ => false

/-- IEEE `x > t`: also false whenever `x` is NaN. -/
def rawGt : Val → Int → Bool
  | .fin x, t => decide (x > t)
  | .nan, _ => false

/-- `le(x, t) = isfinite(x) && x <= t`. -/
def le (v : Val) (t : Int) : Bool := match v with
  | .fin x => decide (x ≤ t)
  | .nan => false

/-- `gt(x, t) = isfinite(x) && x > t`. -/
def gt (v : Val) (t : Int) : Bool := match v with
  | .fin x => decide (x > t)
  | .nan => false

/-- "`x <= t` AND `x > t` are BOTH false for NaN, so a check written either way can silently pass." -/
theorem raw_both_false_on_nan (t : Int) : rawLe .nan t = false ∧ rawGt .nan t = false := ⟨rfl, rfl⟩

/-- A pass/fail check written as `if (!(x <= t)) ++bad` counts NaN as a failure, but `if (x > t) ++bad`
    counts it as a pass: the two spellings disagree exactly on NaN. -/
theorem spellings_disagree_on_nan (t : Int) : (!rawLe .nan t) ≠ rawGt .nan t := by simp [rawLe, rawGt]

/-- "`le`/`gt` ... require the value to be FINITE first." -/
theorem le_true_imp_finite (v : Val) (t : Int) (h : le v t = true) : ∃ x, v = .fin x ∧ x ≤ t := by
  cases v with
  | fin x => exact ⟨x, rfl, by simpa [le] using h⟩
  | nan => simp [le] at h

/-- The same for `gt`. -/
theorem gt_true_imp_finite (v : Val) (t : Int) (h : gt v t = true) : ∃ x, v = .fin x ∧ x > t := by
  cases v with
  | fin x => exact ⟨x, rfl, by simpa [gt] using h⟩
  | nan => simp [gt] at h

/-- "A NaN fixture is then a loud failure rather than a green line": neither `le` nor `gt` passes NaN. -/
theorem nan_never_passes (t : Int) : le .nan t = false ∧ gt .nan t = false := ⟨rfl, rfl⟩

/-- The round-197 accumulator `if (rel > worst) worst = rel;`. -/
def accumGt (worst rel : Val) : Val :=
  if rawGt rel (match worst with | .fin w => w | .nan => 0) then rel else worst

/-- "printing a perfect score for an entirely-NaN fixture because ... NaN is never greater": folding the
    `>`-accumulator over any all-NaN list leaves `worst` at its initial 0. -/
theorem accumGt_all_nan (n : Nat) : (List.replicate n Val.nan).foldl accumGt (.fin 0) = .fin 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, List.foldl_cons, accumGt, rawGt, ih]

/-- `nonfinite`: how many entries are not finite. -/
def nonfinite : List Val → Nat
  | [] => 0
  | .nan :: xs => nonfinite xs + 1
  | .fin _ :: xs => nonfinite xs

/-- The non-finite count is positive exactly when some entry is NaN. -/
theorem nonfinite_pos_iff (xs : List Val) : 0 < nonfinite xs ↔ Val.nan ∈ xs := by
  induction xs with
  | nil => simp [nonfinite]
  | cons x xs ih =>
    cases x with
    | nan => simp [nonfinite]
    | fin a => simp [nonfinite, ih]

/-- `rel_l1` as a (numerator, denominator) pair, or `none` (NaN) when either side has a non-finite entry. -/
def relL1 (a b : List Val) : Option (Nat × Nat) :=
  if nonfinite a + nonfinite b > 0 then none
  else some (((a.zip b).map fun p => match p with
      | (.fin x, .fin y) => (x - y).natAbs | _ => 0).foldl (· + ·) 0,
    (a.map fun v => match v with | .fin x => x.natAbs | .nan => 0).foldl (· + ·) 0)

/-- "Returns NaN if EITHER side has a non-finite entry". -/
theorem relL1_nan_left (a b : List Val) (h : Val.nan ∈ a) : relL1 a b = none := by
  have := (nonfinite_pos_iff a).2 h
  simp [relL1]; omega

/-- The same for the right-hand side. -/
theorem relL1_nan_right (a b : List Val) (h : Val.nan ∈ b) : relL1 a b = none := by
  have := (nonfinite_pos_iff b).2 h
  simp [relL1]; omega

/-- A `rel <= tol` judgement over an optional ratio, NaN-safe: `num * q <= p * den`. -/
def relLe (r : Option (Nat × Nat)) (p q : Nat) : Bool :=
  match r with
  | some (num, den) => decide (num * q ≤ p * den)
  | none => false

/-- "a caller that forgets `le`/`gt` still cannot read a finite-looking number out of a broken fixture":
    a NaN entry makes every tolerance judgement fail. -/
theorem broken_fixture_fails (a b : List Val) (h : Val.nan ∈ a) (p q : Nat) : relLe (relL1 a b) p q = false := by
  simp [relL1_nan_left a b h, relLe]

-- § Reading only the compared bytes

/-- `read_at(path, off, n)`: `n` bytes at `off`, or empty on a short file. -/
def readAt (file : List UInt8) (off n : Nat) : List UInt8 :=
  if off + n ≤ file.length then (file.drop off).take n else []

/-- A successful read returns exactly the `n` bytes asked for, not the whole file. -/
theorem readAt_length (file : List UInt8) (off n : Nat) (h : off + n ≤ file.length) :
    (readAt file off n).length = n := by
  simp [readAt, h, List.length_take, List.length_drop]; omega

/-- "`n` bytes at `off`, or an empty vector": a read past the end is empty, never partial. -/
theorem readAt_short (file : List UInt8) (off n : Nat) (h : file.length < off + n) : readAt file off n = [] := by
  simp [readAt]; omega

/-- The GGUF of the comment is 28,800,138,432 bytes: between 26 and 27 GiB, so three whole-file reads are
    "27 GB of RSS" while a probe reads one 90-byte row. -/
theorem gguf_size_gib : 26 * 2^30 ≤ 28800138432 ∧ 28800138432 < 27 * 2^30 := by decide

-- § The IQ4_NL table geometry

/-- PLE head dimension. -/
def PLE_HEAD_DIM : Nat := 160
/-- PLE heads. -/
def PLE_N_HEADS : Nat := 16
/-- Bytes of one IQ4_NL block: fp16 scale + 16 nibble bytes for 32 elements. -/
def IQ4_BLOCK_BYTES : Nat := 18
/-- Bytes of one table row. -/
def PLE_ROW_BYTES : Nat := 90

/-- A 160-element row is five 32-element IQ4_NL blocks of 18 bytes: 90 bytes. -/
theorem row_bytes : (PLE_HEAD_DIM / 32) * IQ4_BLOCK_BYTES = PLE_ROW_BYTES ∧ PLE_HEAD_DIM % 32 = 0 := by decide

/-- "The size identity is what makes the data offset FALSIFIABLE": with data_start 192, the file size fixes
    the row count uniquely. -/
theorem size_identity_pins_rows (rows : Nat) : 192 + rows * PLE_ROW_BYTES = 28800138432 ↔ rows = 320001536 := by
  simp [PLE_ROW_BYTES]; omega

/-- "Deriving the row count from the file size instead gives 320001538 rows and data_start 12, which is
    self-consistent and wrong": both readings satisfy the size identity, so only the known row count separates them. -/
theorem both_readings_fill_file :
    192 + 320001536 * PLE_ROW_BYTES = 28800138432 ∧ 12 + 320001538 * PLE_ROW_BYTES = 28800138432 := by decide

/-- Split-half order: element `j` of a block is the low nibble of byte `j`, element `j + 16` the high nibble. -/
def splitIdx (j : Nat) (hi : Bool) : Nat := j + (if hi then 16 else 0)
/-- The rival INTERLEAVED order of `deq_interleaved`: low nibble → `2j`, high nibble → `2j+1`. -/
def interIdx (j : Nat) (hi : Bool) : Nat := 2 * j + (if hi then 1 else 0)

/-- Both orders place every nibble of a 16-byte block inside its 32 elements. -/
theorem nibble_orders_in_block (j : Nat) (hj : j < 16) (hi : Bool) : splitIdx j hi < 32 ∧ interIdx j hi < 32 := by
  cases hi <;> simp [splitIdx, interIdx] <;> omega

/-- The split-half order is injective on (byte, half). -/
theorem splitIdx_injective (j k : Nat) (hj : j < 16) (hk : k < 16) (a b : Bool)
    (h : splitIdx j a = splitIdx k b) : j = k ∧ a = b := by
  cases a <;> cases b <;> simp [splitIdx] at h ⊢ <;> omega

/-- "to show the correct split-half order is observable": the two orders put byte 1's low nibble at
    different elements (1 vs 2), so they are different permutations. -/
theorem split_vs_interleaved_differ : splitIdx 1 false ≠ interIdx 1 false := by decide

/-- Head-slowest gather: head `h`, dim `d` sits at `h*160 + d`. -/
def slowIdx (h d : Nat) : Nat := h * PLE_HEAD_DIM + d
/-- The rival head-fastest flatten: `d*16 + h`. -/
def fastIdx (h d : Nat) : Nat := d * PLE_N_HEADS + h

/-- "head h occupies [h*160,(h+1)*160)", and the whole gather is 2560 = NG_N_EMBD elements. -/
theorem slowIdx_block (h d : Nat) (hd : d < PLE_HEAD_DIM) :
    h * PLE_HEAD_DIM ≤ slowIdx h d ∧ slowIdx h d < (h + 1) * PLE_HEAD_DIM := by
  simp only [slowIdx, PLE_HEAD_DIM] at *; constructor <;> omega

/-- The gather covers exactly the embedding width. -/
theorem gather_width : PLE_N_HEADS * PLE_HEAD_DIM = 2560 := by decide

/-- Head-slowest indices decode back to (head, dim). -/
theorem slowIdx_decode (h d : Nat) (hd : d < PLE_HEAD_DIM) :
    slowIdx h d / PLE_HEAD_DIM = h ∧ slowIdx h d % PLE_HEAD_DIM = d := by
  simp only [slowIdx, PLE_HEAD_DIM] at *; constructor <;> omega

/-- "head-fastest would differ ... a real transpose, not a reshape": element (h=0, d=1) moves. -/
theorem fast_ne_slow : fastIdx 0 1 ≠ slowIdx 0 1 := by decide

-- § The n-gram hash

/-- `ngram_mixed`: XOR of `ctx[j] * mult[j]` over the first `n` positions. -/
def hashMix (ctx mult : List Nat) (n : Nat) : Nat :=
  ((ctx.zip mult).take n).foldl (fun acc p => acc ^^^ (p.1 * p.2)) 0

/-- The rival SUM mixing. -/
def sumMix (ctx mult : List Nat) (n : Nat) : Nat :=
  ((ctx.zip mult).take n).foldl (fun acc p => acc + p.1 * p.2) 0

/-- A head's row: `mixed % vocab[h] + offset[h]`. -/
def headRow (mixed vocab off : Nat) : Nat := mixed % vocab + off

/-- "each rival reading produces a perfectly valid index in range": the row always lands in the head's slice. -/
theorem headRow_in_slice (m vocab off : Nat) (hv : 0 < vocab) :
    off ≤ headRow m vocab off ∧ headRow m vocab off < off + vocab := by
  simp only [headRow]; have := Nat.mod_lt m hv; constructor <;> omega

/-- "XOR vs SUM": the mixings differ on a two-token context. -/
theorem xor_ne_sum : hashMix [3, 1] [1, 1] 2 ≠ sumMix [3, 1] [1, 1] 2 := by decide

/-- "% vs & (vocab sizes are not powers of two)": with vocab 3, `x & (v-1)` is not `x % v`. -/
theorem mask_ne_mod : (3 &&& (3 - 1)) ≠ 3 % 3 := by decide

/-- ...whereas for a power of two the two agree (so the rival is only visible on non-power-of-two vocabs). -/
theorem mask_eq_mod_pow2 : (∀ x : Fin 64, (x.val &&& (8 - 1)) = x.val % 8) := by decide

/-- `head_offsets` as the running sum of `vocab_sizes`. -/
def runningOffsets : List Nat → Nat → List Nat
  | [], _ => []
  | v :: vs, acc => acc :: runningOffsets vs (acc + v)

/-- One offset per head. -/
theorem runningOffsets_length (vs : List Nat) (acc : Nat) : (runningOffsets vs acc).length = vs.length := by
  induction vs generalizing acc with
  | nil => rfl
  | cons v vs ih => simp [runningOffsets, ih]

/-- Consecutive heads' slices are disjoint and adjacent when `offset[h+1] = offset[h] + vocab[h]`. -/
theorem heads_disjoint (off v r r' : Nat) (hr : off ≤ r ∧ r < off + v) (hr' : off + v ≤ r') : r < r' := by omega

/-- "sum <= rows": a total within the table keeps every head row inside the table. -/
theorem rows_fit (off v m rows : Nat) (hv : 0 < v) (htot : off + v ≤ rows) : headRow m v off < rows := by
  have := (headRow_in_slice m v off hv).2; omega

/-- NGRAM_SIZE. -/
def NGRAM_SIZE : Nat := 3

/-- Oldest-first window read: `ctx[s] = prev[np - s]` with `np = 2`. -/
def ctxOldest (prev : List Int) (s : Nat) : Int := prev.getD (NGRAM_SIZE - 1 - s) 0
/-- The rival newest-first read: `ctx[s] = prev[s - 1]`. -/
def ctxNewest (prev : List Int) (s : Nat) : Int := prev.getD (s - 1) 0

/-- "window read newest-first, not oldest-first": the two readings swap the two history slots. -/
theorem window_reversed (a b : Int) :
    ctxOldest [a, b] 1 = b ∧ ctxOldest [a, b] 2 = a ∧ ctxNewest [a, b] 1 = a ∧ ctxNewest [a, b] 2 = b := by
  simp [ctxOldest, ctxNewest, NGRAM_SIZE]

/-- NULL sentinel. -/
def TOKEN_NULL : Int := -1

/-- The source's missing-token mapping: only NULL becomes EOS. -/
def mapNull (eos x : Int) : Int := if x = TOKEN_NULL then eos else x
/-- The rival: token 0 also treated as missing. -/
def mapNullZero (eos x : Int) : Int := if x = TOKEN_NULL ∨ x = 0 then eos else x

/-- "token id 0 treated as the NULL sentinel" is a different reading whenever EOS is not 0. -/
theorem zero_not_null (eos : Int) (h : eos ≠ 0) : mapNull eos 0 ≠ mapNullZero eos 0 := by
  simp [mapNull, mapNullZero, TOKEN_NULL]; exact fun e => h e.symm

/-- The FORWARD cut: once NULL/EOS is read, every older slot is EOS too. -/
def cutForward (eos : Int) : Bool → List Int → List Int
  | _, [] => []
  | c, v :: vs =>
    let c' := c || decide (v < 0) || decide (v = eos)
    (if c' then eos else v) :: cutForward eos c' vs

/-- The rival BACKWARD reading: only the position that IS EOS becomes EOS. -/
def cutBackward (eos : Int) (vs : List Int) : List Int :=
  vs.map fun v => if v < 0 ∨ v = eos then eos else v

/-- "cut propagates FORWARD vs only at the EOS position": on the fixture's `[7, EOS]` history (read
    newest-first: EOS, then 7) the two readings disagree. -/
theorem cut_direction_observable (eos : Int) (h7 : (7 : Int) ≠ eos) (_hpos : 0 ≤ eos) :
    cutForward eos false [eos, 7] ≠ cutBackward eos [eos, 7] := by
  simp [cutForward, cutBackward]
  exact ⟨h7, fun e => h7 e.symm⟩

-- § The block capture format

/-- n_embd. -/
def N : Nat := 2560
/-- hyper-connection streams. -/
def HC : Nat := 4
/-- hc_dim = hc * n_embd. -/
def HCD : Nat := HC * N
/-- conv kernel. -/
def KERN : Nat := 4
/-- conv dilation = NGRAM_SIZE. -/
def DIL : Nat := 3
/-- history rows = (kern-1)*dil. -/
def NG_HIST : Nat := (KERN - 1) * DIL

/-- History holds nine rows. -/
theorem ng_hist_nine : NG_HIST = 9 := by decide

/-- `ple_in.bin`'s size for `nt` tokens. -/
def inBytes (nt : Nat) : Nat :=
  24 + 4 * (nt * N + nt * HCD + HCD * N + N * N + 3 * HCD + HCD * KERN + NG_HIST * HCD)
/-- `ple_out.bin`'s size for `nt` tokens. -/
def outBytes (nt : Nat) : Nat := 12 + 4 * nt * (5 * HCD + N + HC)

/-- "That file records EVERY intermediate (key, value, gate, gated, normalized, conv_out, result)": the per-token
    output width is exactly the seven stages' widths. -/
theorem out_is_seven_stages : HCD + N + HC + HCD + HCD + HCD + HCD = 5 * HCD + N + HC := by omega

/-- The two-token capture's sizes. -/
theorem capture_sizes_two_tokens : inBytes 2 = 131829784 ∧ outBytes 2 = 430124 := by decide

/-- "Validate before deriving sizes": the accepted token counts are 1..64. -/
def ntValid (nt : Nat) : Bool := decide (0 < nt ∧ nt ≤ 64)

/-- Zero and 65 tokens are refused; 1 and 64 accepted. -/
theorem nt_bounds : ntValid 0 = false ∧ ntValid 65 = false ∧ ntValid 1 = true ∧ ntValid 64 = true := by decide

/-- The input size strictly grows with the token count, so a file of the wrong size is refused. -/
theorem inBytes_strict (a b : Nat) (h : a < b) : inBytes a < inBytes b := by
  simp only [inBytes]; have : a * N + a * HCD < b * N + b * HCD := by
    simp [N, HCD, HC]; omega
  omega

-- § The history slide

/-- `ple_history_advance` on one channel's row-fastest state: drop the oldest row, append the newest. -/
def advance (row : List Int) (x : Int) : List Int := (row ++ [x]).drop 1

/-- The slide keeps the state's size. -/
theorem advance_length (row : List Int) (x : Int) (h : row ≠ []) : (advance row x).length = row.length := by
  cases row with
  | nil => exact absurd rfl h
  | cons a r => simp [advance]

/-- "the state slides by one NORMALIZED row per token": the newest row is the token's normalized value. -/
theorem advance_last (row : List Int) (x : Int) (h : row ≠ []) : (advance row x).getLast? = some x := by
  cases row with
  | nil => exact absurd rfl h
  | cons a r => simp [advance]

/-- Row `r` of the new state is row `r+1` of the old one. -/
theorem advance_shift (row : List Int) (x : Int) (r : Nat) (hr : r + 1 < row.length) :
    (advance row x)[r]? = row[r + 1]? := by
  simp [advance, List.getElem?_append_left (show r + 1 < row.length from hr)]

/-- Advancing repeatedly. -/
def advanceMany (row : List Int) : List Int → List Int
  | [] => row
  | x :: xs => advanceMany (advance row x) xs

/-- After `k` tokens the state is the last `|row|` rows of `row ++ inserted`. -/
theorem advanceMany_eq (row xs : List Int) : advanceMany row xs = (row ++ xs).drop xs.length := by
  induction xs generalizing row with
  | nil => simp [advanceMany]
  | cons x xs ih =>
    simp only [advanceMany, ih, advance, List.length_cons]
    rw [← List.drop_append_of_le_length (by simp), List.append_assoc, List.drop_drop]
    simp [Nat.add_comm]

/-- Row-fastest flat index of the history: `flat = row + NG_HIST * channel`. -/
def histFlat (r c : Nat) : Nat := r + NG_HIST * c

/-- "ggml layout for the state is `ne=(hist, hc_dim)`: flat = row + NG_HIST*channel" decodes uniquely. -/
theorem histFlat_decode (r c : Nat) (hr : r < NG_HIST) :
    histFlat r c % NG_HIST = r ∧ histFlat r c / NG_HIST = c := by
  simp only [histFlat, NG_HIST, KERN, DIL] at *; constructor <;> omega

/-- A device region written over `[start, start + len)` and nothing else. -/
def writeRange {α : Type} (s : Nat → α) (start : Nat) (v : List α) (d : α) : Nat → α :=
  fun i => if start ≤ i ∧ i < start + v.length then v.getD (i - start) d else s i

/-- "row-fastest state and guards": the guard bytes before the payload are unchanged. -/
theorem guard_prefix {α : Type} (s : Nat → α) (start : Nat) (v : List α) (d : α) (i : Nat) (h : i < start) :
    writeRange s start v d i = s i := by
  simp only [writeRange]; rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega))]

/-- ...and so are the guard bytes after it. -/
theorem guard_suffix {α : Type} (s : Nat → α) (start : Nat) (v : List α) (d : α) (i : Nat)
    (h : start + v.length ≤ i) : writeRange s start v d i = s i := by
  simp only [writeRange]; rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega))]

/-- Two device ranges overlap. -/
def overlaps (a la b lb : Nat) : Prop := a < b + lb ∧ b < a + la

/-- "`ple_history_advance(history, history + 1)`" is refused: the normalized row overlaps the history. -/
theorem shifted_alias_overlaps (h count channels : Nat) (hc : 2 ≤ count) (hch : 1 ≤ channels) :
    overlaps h count (h + 1) channels := by
  simp [overlaps]; omega

-- § The conv taps

/-- The source's tap row: `NG_HIST - (K-1-k)*DIL`. -/
def tapRow (k : Nat) : Nat := NG_HIST - (KERN - 1 - k) * DIL
/-- The first, measuring-nothing rival: `k * DIL`. -/
def tapNaive (k : Nat) : Nat := k * DIL
/-- The real rival: the reversed order `(K-1-k)*DIL`. -/
def tapReversed (k : Nat) : Nat := (KERN - 1 - k) * DIL

/-- "tap 0 reads the FURTHEST back": the rows are 0, 3, 6, 9, and row 9 is the current normalized row. -/
theorem tap_rows : (List.range 4).map tapRow = [0, 3, 6, 9] := by decide

/-- "ALGEBRAICALLY THE SAME ... `9-(3-kk)*3 == 3kk` identically": the naive rival measured nothing. -/
theorem naive_rival_is_identity : ∀ k : Fin 4, tapRow k.val = tapNaive k.val := by decide

/-- "`(K-1-kk)*dil` gives 9,6,3,0 against the correct 0,3,6,9". -/
theorem reversed_rows : (List.range 4).map tapReversed = [9, 6, 3, 0] := by decide

/-- Token `t`'s window in the padded `[hist | normalized]` is rows `t+0, t+3, t+6, t+9`. -/
theorem window_rows (t : Nat) : (List.range 4).map (fun k => t + tapRow k) = [t, t + 3, t + 6, t + 9] := by
  simp [tapRow, NG_HIST, KERN, DIL, List.range_succ]

/-- "GGML-NATIVE: `w_conv[k + kern*c]`": the index decodes to (tap, channel). -/
theorem conv_weight_decode (k c : Nat) (hk : k < KERN) : (k + KERN * c) % KERN = k ∧ (k + KERN * c) / KERN = c := by
  simp only [KERN] at *; constructor <;> omega

/-- "`w_conv[kk*hc_dim + c]` is the TRANSPOSE": the two layouts disagree on (tap 1, channel 0). -/
theorem conv_transpose_differs : (1 + KERN * 0) ≠ 1 * HCD + 0 := by decide

-- § Block stages

/-- "gated (value broadcast * gate)": element `i` reads value `i % N` and stream gate `i / N`. -/
theorem gated_indices (i : Nat) (hi : i < HCD) : i % N < N ∧ i / N < HC := by
  simp only [HCD, HC, N] at *; constructor <;> omega

/-- Sign of the gate score. -/
def sgn (s : Int) : Int := if s > 0 then 1 else if s < 0 then -1 else 0

/-- "signed sqrt": the sign factor is in {-1, 0, 1} and recovers `s` from `|s|`. -/
theorem sgn_props (s : Int) : (sgn s = 1 ∨ sgn s = -1 ∨ sgn s = 0) ∧ sgn s * s.natAbs = s := by
  unfold sgn; split <;> (try split) <;> omega

/-- The Q2_0 key code: `(byte >> ((d%4)*2)) & 3`. -/
def q2Code (byte d : Nat) : Nat := (byte >>> ((d % 4) * 2)) &&& 3

/-- Every code is in 0..3, so `(code - 1)` is in {-1, 0, 1, 2}. -/
theorem q2Code_range (byte d : Nat) : q2Code byte d < 4 := by
  have := @Nat.and_le_right (byte >>> ((d % 4) * 2)) 3; unfold q2Code; omega

/-- Element `d` of a 2560-wide row reads byte `d/4` and scale `d/64`. -/
theorem q2_row_indices (d : Nat) (hd : d < 2560) : d / 4 < 640 ∧ d / 64 < 40 := by omega

/-- "ple_value is BF16 promoted to 32 bits in the pack; take the high half, which is exact". -/
theorem bf16_high_half (b : Nat) : (b <<< 16) >>> 16 = b := by
  simp [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]

/-- The scratch offsets the old caller layout used for the seven outputs. -/
def aliasOffsets : List Nat :=
  [0, HCD, HCD + N, HCD + N + HC, 2 * HCD + N + HC, 3 * HCD + N + HC, 0]

/-- "old caller output offsets rejected": seven cases, all inside a workspace of the old layout's size. -/
theorem alias_offsets_inside (ws : Nat) (h : 4 * HCD + N + HC ≤ ws) :
    aliasOffsets.length = 7 ∧ ∀ o ∈ aliasOffsets, o < ws := by
  refine ⟨rfl, ?_⟩
  intro o ho; simp [aliasOffsets] at ho; simp [HCD, HC, N] at *; omega

/-- A native key descriptor. -/
structure NativeKey where
  ty : Nat
  q8 : Option Nat
  data : Nat
  stream : Bool

/-- The prelaunch acceptance rule: Q2_0 type 42, a q8 scratch, a stream, alignment, and no aliasing with the
    workspace, the embedding, the key output or the weight data. -/
def nativeOk (ws emb outKey : Nat) (k : NativeKey) : Bool :=
  match k.q8 with
  | none => false
  | some q => k.ty == 42 && k.stream && q % 16 == 0 && k.data % 16 == 0 &&
      q != ws && q != emb && q != outKey && q != k.data

/-- The valid descriptor used by the test. -/
def goodKey : NativeKey := ⟨42, some 4096, 8192, true⟩

/-- "native PLE key prelaunch guards: ... 9/9": the valid descriptor passes and each of the nine edits fails. -/
theorem nine_guards :
    nativeOk 0 1024 2048 goodKey = true ∧
    nativeOk 0 1024 2048 { goodKey with ty := 11 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := none } = false ∧
    nativeOk 0 1024 2048 { goodKey with stream := false } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 0 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 1024 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 2048 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 4097 } = false ∧
    nativeOk 0 1024 2048 { goodKey with data := 8193 } = false ∧
    nativeOk 0 1024 2048 { goodKey with q8 := some 8192 } = false := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl

-- § Tolerances

/-- "1e-2 is five times the contract's per-element size" (2^-9 for BF16): 5·2^-9 ≤ 1e-2 < 6·2^-9. -/
theorem result_tolerance : 5 * 100 ≤ 512 ∧ 512 < 6 * 100 := by decide

/-- "~n*eps = 2560*6e-8 = 1.5e-4 worst case": 2560 · 6 = 15360 (×1e-8). -/
theorem host_order_bound : 2560 * 6 = 15360 := by decide

/-- "`normalized` has mean |.| around 0.70 and the result's is around 0.009, a factor of ~77". -/
theorem conv_cancellation : 77 * 9 ≤ 700 ∧ 700 < 78 * 9 := by decide

/-- Rival readings are required to differ by more than 5% (a ratio `num/den > 1/20`). -/
def observable (num den : Nat) : Bool := decide (20 * num > den)

/-- Equal vectors are never "observable": the 5% floor cannot be passed by noise-free agreement. -/
theorem identical_not_observable (den : Nat) : observable 0 den = false := by simp [observable]

end Strata.PleParity

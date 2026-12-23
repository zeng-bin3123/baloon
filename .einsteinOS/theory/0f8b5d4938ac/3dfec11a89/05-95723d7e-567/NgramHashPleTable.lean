/-!
# MODULE: ngram_hash_ple_table
SOURCES: include/strata/kernels/ngram.hpp
The PLE n-gram hash (host side, 64-bit multiply/xor, sixteen row indices per token from the last three token
ids) and the per-layer token table gather (IQ4_NL rows read straight from the second GGUF shard), with the
artifact's constants, the IQ4_NL codebook and split-half nibble order, the head-slowest flatten and the I/O options.

## Source semantics
* Geometry: n_embd 2560, per-layer head dim 160, ngram 3, 8 heads per ngram ⇒ 16 heads, conv kernel 4,
  EOS 248044, hc 4 ⇒ hc_dim 10240, history (4−1)·3 = 9, TOKEN_NULL −1; table [160, 320001536] IQ4_NL, a row is
  5 blocks of 18 bytes = 90 bytes, 16 rows flatten to exactly 2560.
* Hash: `mixed_n = XOR_i (ctx[i]·m[i])` in uint64; row = offset[h] + mixed % vocab[h] (`%`, not a mask —
  the vocab sizes are not powers of two); offsets are the running sum of the vocab sizes, which are not an
  arithmetic sequence.
* EOS cut propagates forward (an EOS predecessor replaces itself and every older one); a missing predecessor is
  −1, tested `t < 0`, token 0 is real; the token's own EOS does not cut its context; bigram heads use a prefix
  of the trigram window.
* IQ4_NL codebook `{-127,…,113}` with no −8; dequant `value = cb[code]·d`, byte j carries elements j and j+16.
* Gather flattens head-slowest; the tensor's data starts at the data section (192-byte header), not file 0.
* I/O: Direct by default, 64 in flight, a 2^20-row cache, a worker thread; never keep the shard mapped while
  reading direct.

## Form template identifiers
PleConsts → `PleConsts`/`artifact`; ngram_mixed → `mixed`; ngram_rows → `rowIndex`/`window`/`eosCut`;
iq4nl_code → `iq4nl`; iq4nl_dequant_row → `nibbleSrc`; PleTable::gather → `gatherIdx`; table offset →
`tensorStart`; PleIoOptions → `PleIoOptions`.
-/

namespace Strata.Ngram

-- § geometry

def NG_N_EMBD : Nat := 2560
def PLE_HEAD_DIM : Nat := 160
def NGRAM_SIZE : Nat := 3
def HEADS_PER_NGRAM : Nat := 8
def PLE_N_HEADS : Nat := (NGRAM_SIZE - 1) * HEADS_PER_NGRAM
def PLE_CONV_KERNEL : Nat := 4
def NG_HC : Nat := 4
def NG_HC_DIM : Nat := NG_HC * NG_N_EMBD
def NG_HIST : Nat := (PLE_CONV_KERNEL - 1) * NGRAM_SIZE
def TOKEN_NULL : Int := -1
def PLE_EOS_TOKEN_ID : Int := 248044
def PLE_TABLE_ROWS : Nat := 320001536
def PLE_ROW_BYTES : Nat := (PLE_HEAD_DIM / 32) * 18

/-- "(NGRAM_SIZE - 1) * HEADS_PER_NGRAM = 16". -/
theorem n_heads_16 : PLE_N_HEADS = 16 := rfl
/-- "NG_HC * NG_N_EMBD = 10240". -/
theorem hc_dim_10240 : NG_HC_DIM = 10240 := rfl
/-- "(PLE_CONV_KERNEL - 1) * NGRAM_SIZE = 9". -/
theorem hist_9 : NG_HIST = 9 := rfl
/-- "one row is 160 contiguous elements = 5 blocks of 32 at 18 bytes = 90 bytes". -/
theorem row_bytes_90 : PLE_ROW_BYTES = 90 ∧ PLE_HEAD_DIM / 32 = 5 ∧ PLE_HEAD_DIM % 32 = 0 := by decide
/-- "16 rows exactly n_embd = 2560". -/
theorem sixteen_rows_n_embd : PLE_N_HEADS * PLE_HEAD_DIM = NG_N_EMBD := rfl
/-- "51.2e9 elements (28.8 GB)": 320001536·160 elements and ·90 bytes. -/
theorem table_size : PLE_TABLE_ROWS * PLE_HEAD_DIM = 51200245760 ∧ PLE_TABLE_ROWS * PLE_ROW_BYTES = 28800138240 := by decide

-- § constants

/-- The hash constants (first three vocab sizes as transcribed; the remaining entries follow the dump). -/
structure PleConsts where
  mult : List Nat
  vocab : List Nat
  offset : List Nat

/-- Running sum: offset[0] = 0, offset[i+1] = offset[i] + vocab[i]. -/
def runningSum : Nat → List Nat → List Nat
  | _, [] => []
  | acc, v :: vs => acc :: runningSum (acc + v) vs

/-- The artifact's multipliers. -/
def artMult : List Nat := [23703573157769, 20109073645365, 8052911324071]
/-- The artifact's first vocab sizes. -/
def artVocab3 : List Nat := [20000003, 20000023, 20000033]

/-- "head_offsets = [0, 20000003, 40000026, ...] the running sum of head_vocab_sizes". -/
theorem offsets_running_sum : runningSum 0 artVocab3 = [0, 20000003, 40000026] := rfl
/-- "NOT an arithmetic sequence": the differences are 20 then 10. -/
theorem vocab_not_arithmetic : 20000023 - 20000003 = 20 ∧ 20000033 - 20000023 = 10 := by decide
/-- The selftest's `20000003 + 10*i` disagrees with the artifact at i = 1. -/
theorem selftest_differs : 20000003 + 10 * 1 ≠ 20000023 := by decide
/-- There are three multipliers, one per n-gram position. -/
theorem mult_len : artMult.length = NGRAM_SIZE := rfl

-- § hash

/-- uint64 image of an int64 token value (two's complement). -/
def u64 (x : Int) : Nat := (x % (2 ^ 64 : Int)).toNat

/-- `mixed_n = (ctx[0]*m[0]) ^ … ^ (ctx[n-1]*m[n-1])` in uint64. -/
def mixed : List Int → List Nat → Nat
  | c :: cs, m :: ms => ((u64 c * m) % 2 ^ 64) ^^^ mixed cs ms
  | _, _ => 0

/-- The rival SUM reading. -/
def mixedSum : List Int → List Nat → Nat
  | c :: cs, m :: ms => ((u64 c * m) + mixedSum cs ms) % 2 ^ 64
  | _, _ => 0

/-- "Two equal tokens with equal multipliers cancel to zero under XOR". -/
theorem xor_cancels (t : Int) (m : Nat) : mixed [t, t] [m, m] = 0 := by
  simp [mixed, Nat.xor_self]
/-- "… and double under sum". -/
theorem sum_doubles : mixedSum [5, 5] [3, 3] = 30 := by decide

/-- Row index of head h: `offset[h] + mixed % vocab[h]`. -/
def rowIndex (off vocab mixedv : Nat) : Nat := off + mixedv % vocab

/-- The rival mask reading `& (vocab-1)`. -/
def rowIndexMask (off vocab mixedv : Nat) : Nat := off + (mixedv &&& (vocab - 1))

/-- "`%` vocab_size, not `& (vocab_size-1)`": they disagree for the artifact's first head. -/
theorem mod_not_mask : rowIndex 0 20000003 20000003 ≠ rowIndexMask 0 20000003 20000003 := by decide
/-- The vocab sizes are odd, so not powers of two (> 1). -/
theorem vocab_odd : artVocab3.all (fun v => v % 2 == 1) = true := by decide
/-- A row index lands inside its head's slice [offset, offset + vocab). -/
theorem row_in_slice (off vocab m : Nat) (h : 0 < vocab) : off ≤ rowIndex off vocab m ∧ rowIndex off vocab m < off + vocab := by
  simp only [rowIndex]; have := Nat.mod_lt m h; omega

-- § context window

/-- A predecessor is missing iff it is negative (`t < 0`). -/
def isMissing (t : Int) : Bool := decide (t < 0)

/-- "a missing predecessor is LLAMA_TOKEN_NULL = -1, tested as t < 0". -/
theorem null_missing : isMissing TOKEN_NULL = true := rfl
/-- "Token id 0 is a REAL token". -/
theorem zero_is_real : isMissing 0 = false := rfl

/-- EOS cut over predecessors listed NEWEST first: once an EOS is met, it and every older one become NULL. -/
def eosCut : List Int → List Int
  | [] => []
  | t :: ts => if t = PLE_EOS_TOKEN_ID then TOKEN_NULL :: ts.map (fun _ => TOKEN_NULL) else t :: eosCut ts

/-- "an EOS at any position replaces that position AND every older one": an EOS as the newest predecessor
nulls both. -/
theorem eos_newest_cuts_all (o : Int) : eosCut [PLE_EOS_TOKEN_ID, o] = [TOKEN_NULL, TOKEN_NULL] := by
  simp [eosCut]
/-- An EOS as the oldest predecessor nulls only itself; newer ones survive. -/
theorem eos_oldest_cuts_self : eosCut [7, PLE_EOS_TOKEN_ID] = [7, TOKEN_NULL] := by decide
/-- The cut never changes the window length. -/
theorem eos_cut_length (ts : List Int) : (eosCut ts).length = ts.length := by
  induction ts with
  | nil => rfl
  | cons t ts ih => by_cases h : t = PLE_EOS_TOKEN_ID <;> simp [eosCut, h, ih]

/-- The window of a token: `[token] ++ eosCut(predecessors newest first)` — the token itself is never cut. -/
def window (tok : Int) (prevNewestFirst : List Int) : List Int := tok :: eosCut prevNewestFirst

/-- "the token's OWN eos does not cut its own context". -/
theorem own_eos_no_cut (p q : Int) (hp : p ≠ PLE_EOS_TOKEN_ID) (hq : q ≠ PLE_EOS_TOKEN_ID) :
    window PLE_EOS_TOKEN_ID [p, q] = [PLE_EOS_TOKEN_ID, p, q] := by
  show PLE_EOS_TOKEN_ID :: eosCut [p, q] = _
  simp only [eosCut, hp, hq, ite_false]

/-- "The window is built once per token and then only its PREFIXES are used": bigram heads use the first two
entries, trigram heads the first three, so they agree on the shared history. -/
theorem prefixes_agree (w : List Int) : (w.take 3).take 2 = w.take 2 := by rw [List.take_take]; rfl

/-- Head h uses an n-gram of length 2 for heads 0..7 and 3 for heads 8..15. -/
def ngramLen (h : Nat) : Nat := if h < HEADS_PER_NGRAM then 2 else 3

/-- "the bigram heads (0..7) and the trigram heads (8..15)". -/
theorem heads_split : (List.range 16).map ngramLen = [2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3] := by decide

-- § IQ4_NL

/-- `kvalues_iq4nl`. -/
def iq4nlTable : List Int := [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
/-- `iq4nl_code`. -/
def iq4nl (code : Nat) : Int := iq4nlTable.getD code 0

/-- The codebook has 16 entries and is strictly increasing. -/
theorem codebook_shape : iq4nlTable.length = 16 ∧ iq4nlTable.Pairwise (· < ·) := by decide
/-- "There is NO -8 in this version of ggml": code 8 decodes to 1, not 1 − 8. -/
theorem no_minus_8 : iq4nl 8 = 1 ∧ iq4nl 0 = -127 ∧ iq4nl 15 = 113 := by decide

/-- Source of element e of a row: (block, byte within qs, high nibble?) under the split-half order. -/
def nibbleSrc (e : Nat) : Nat × Nat × Bool := (e / 32, e % 32 % 16, decide (16 ≤ e % 32))
/-- The rival interleaved order: byte j carries elements 2j and 2j+1. -/
def nibbleSrcInterleaved (e : Nat) : Nat × Nat × Bool := (e / 32, e % 32 / 2, decide (e % 2 = 1))

/-- "byte j carries elements j and j+16": element j is its low nibble, element j+16 its high nibble. -/
theorem split_half (b j : Nat) (hj : j < 16) :
    nibbleSrc (32 * b + j) = (b, j, false) ∧ nibbleSrc (32 * b + j + 16) = (b, j, true) := by
  simp only [nibbleSrc]; refine ⟨?_, ?_⟩ <;> simp only [Prod.mk.injEq] <;> refine ⟨by omega, by omega, ?_⟩ <;> simp <;> omega
/-- "NOT 2j and 2j+1": the interleaved reading puts element 1 in a different nibble. -/
theorem not_interleaved : nibbleSrc 1 ≠ nibbleSrcInterleaved 1 := by decide

/-- Dequant: `value = cb[code] * d + 0` (IQ4_NL has no offset). -/
def dequant (d : Int) (code : Nat) : Int := iq4nl code * d + 0
/-- "with offset 0, because IQ4_NL has no min term". -/
theorem dequant_no_offset (d : Int) (c : Nat) : dequant d c = iq4nl c * d := by simp [dequant]

-- § gather and table location

/-- Flattened position of element e of head h: head-slowest. -/
def gatherIdx (h e : Nat) : Nat := h * PLE_HEAD_DIM + e

/-- "row h's 160 values occupy out[h*160, (h+1)*160)". -/
theorem gather_head_slowest (h e : Nat) (he : e < PLE_HEAD_DIM) :
    h * 160 ≤ gatherIdx h e ∧ gatherIdx h e < (h + 1) * 160 := by
  simp only [gatherIdx, PLE_HEAD_DIM] at *; constructor <;> omega
/-- The last element of the last head is 2559. -/
theorem gather_last : gatherIdx 15 159 = 2559 := rfl

/-- File offset of the tensor: the data section start plus the manifest's relative offset. -/
def tensorStart (dataSection relOffset : Nat) : Nat := dataSection + relOffset

/-- "the header before it is 192 bytes": reading at 0 would be 192 bytes off. -/
theorem not_at_zero : tensorStart 192 0 = 192 ∧ tensorStart 192 0 ≠ 0 := by decide
/-- "checks that the tensor exactly fills the rest of the file". -/
def fillsFile (fileSize dataSection rel : Nat) : Bool := tensorStart dataSection rel + PLE_TABLE_ROWS * PLE_ROW_BYTES == fileSize
/-- A file one byte longer is rejected. -/
theorem fills_exact (ds rel : Nat) : fillsFile (ds + rel + PLE_TABLE_ROWS * PLE_ROW_BYTES + 1) ds rel = false := by
  simp [fillsFile, tensorStart]

-- § I/O options

inductive PleIo | direct | mmap deriving DecidableEq

/-- `PleIoOptions` defaults. -/
structure PleIoOptions where
  mode : PleIo := .direct
  max_inflight : Nat := 64
  cache_rows : Nat := 2 ^ 20
  io_thread : Bool := true

/-- "Direct is the default", 64 reads in flight, a worker thread. -/
theorem io_defaults : ({} : PleIoOptions).mode = .direct ∧ ({} : PleIoOptions).max_inflight = 64 ∧ ({} : PleIoOptions).io_thread = true := by
  decide
/-- "decode needs 16": the default queue depth covers one token's 16 rows. -/
theorem inflight_covers_decode : PLE_N_HEADS ≤ ({} : PleIoOptions).max_inflight := by decide
/-- "1,048,576 rows x 90 B ~ 95 MB". -/
theorem cache_size : ({} : PleIoOptions).cache_rows = 1048576 ∧ 1048576 * PLE_ROW_BYTES = 94371840 := by decide
/-- "sixteen rows are 1,440 B". -/
theorem token_bytes : PLE_N_HEADS * PLE_ROW_BYTES = 1440 := rfl
/-- "a live section on the same file serializes the unbuffered reads (311 -> 1,575 us per token)": more than 5×. -/
theorem mapped_slowdown : 5 * 311 < 1575 := by decide

/-- Direct mode may proceed only when no mapping of the shard is live. -/
def directAllowed (mode : PleIo) (mappingLive : Bool) : Bool := mode != .direct || !mappingLive
/-- "NEVER KEEP THE SHARD MAPPED WHILE READING IT DIRECT". -/
theorem direct_requires_unmapped : directAllowed .direct true = false := rfl

/-- Whether read-ahead suppression advice is applied: only where the platform has MADV_RANDOM. -/
def madviseApplied (hasMadvRandom : Bool) : Bool := hasMadvRandom
/-- "THERE IS NO LINUX, SO THERE IS NO MADV_RANDOM HERE": the Windows build gets default read-ahead. -/
theorem windows_no_madvise : madviseApplied false = false := rfl

end Strata.Ngram

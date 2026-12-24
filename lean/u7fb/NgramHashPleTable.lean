/-!
# MODULE: ngram_hash_ple_table (unit u7fb2c42158)
SOURCES: include/baloon/ple_ngram_kernels.hpp, include/baloon/ple_ngram_hash.hpp, src/kernels/ngram.cpp
Model of the PLE n-gram path as implemented: the constants, `ctx3`'s forward cut (a negative or EOS predecessor and
everything older become EOS, as `ref/ngram.py` does), the XOR mix and `%` row index, the IQ4_NL split-half decode,
the head-slowest gather, the exact-fill open check, and the table's I/O options with their lanes and row cache.
-/
namespace U7fb.NgramHashPleTable

def NG_N_EMBD : Nat := 2560
def PLE_HEAD_DIM : Nat := 160
def NGRAM_SIZE : Nat := 3
def HEADS_PER_NGRAM : Nat := 8
-- 16 heads: 8 for bigrams (order-2) + 8 for trigrams (order-3).
def PLE_N_HEADS : Nat := 16
def PLE_ROW_BYTES : Nat := PLE_HEAD_DIM / 32 * 18
def PLE_TABLE_ROWS : Nat := 320001536
def EOS : Int := 248044
theorem geometry : PLE_N_HEADS = 16 ∧ PLE_ROW_BYTES = 90 ∧ PLE_N_HEADS * PLE_HEAD_DIM = NG_N_EMBD := by decide

/-- `ctx3(eos, tok, p_new, p_old)`. -/
def ctx3 (eos tok pNew pOld : Int) : Int × Int × Int :=
  let cut1 := decide (pNew < 0) || decide (pNew = eos)
  let c1 := if cut1 then eos else pNew
  let cut2 := cut1 || decide (pOld < 0) || decide (pOld = eos)
  let c2 := if cut2 then eos else pOld
  (tok, c1, c2)
/-- An EOS as the newer predecessor cuts the older one too (forward cut). -/
theorem eos_newer_cuts_older : ctx3 EOS 11 EOS 7 = (11, EOS, EOS) := by decide
/-- An EOS as the older predecessor leaves the newer one. -/
theorem eos_older_only : ctx3 EOS 11 7 EOS = (11, 7, EOS) := by decide
/-- A missing predecessor is negative; token 0 is a real token. -/
theorem missing_is_negative : ctx3 EOS 11 (-1) 5 = (11, EOS, EOS) ∧ ctx3 EOS 11 0 0 = (11, 0, 0) := by decide
/-- The token's own EOS does not cut its context. -/
theorem own_eos_keeps_context : ctx3 EOS EOS 7 5 = (EOS, 7, 5) := by decide

/-- 64-bit XOR mix of n context entries. -/
def mix : List Nat → List Nat → Nat
  | c :: cs, m :: ms => ((c * m) % 2 ^ 64) ^^^ mix cs ms
  | _, _ => 0
theorem xor_cancels (t m : Nat) : mix [t, t] [m, m] = 0 := by simp [mix, Nat.xor_self]
-- `head_row = offset + (mixed_hash % vocab_size)`;  the slot is computed first then added.
def headRow (mixed vocab off : Nat) : Nat :=
  let slot := mixed % vocab
  off + slot
theorem row_in_slice (m v o : Nat) (h : 0 < v) : o ≤ headRow m v o ∧ headRow m v o < o + v := by
  simp only [headRow]; have := Nat.mod_lt m h; omega
theorem mod_not_mask : headRow 20000003 20000003 0 ≠ (20000003 &&& (20000003 - 1)) + 0 := by decide
/-- Offsets are the running sum of the vocab sizes. -/
theorem offsets_running_sum : (0 + 20000003, 20000003 + 20000023, 40000026 + 20000033) = (20000003, 40000026, 60000059) := by decide
-- ngram order for head h: 2 for bigram heads 0–7, then +1 for trigram heads 8–15.
def order (h : Nat) : Nat := 2 + (if 8 ≤ h then 1 else 0)
theorem orders : (List.range 16).map order = [2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3] := by decide

-- IQ4_NL codebook: 16 entries, stored as an Array for O(1) random access.
def iq4 : Array Int := #[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
theorem codebook : iq4.size = 16 ∧ iq4.getD 8 0 = 1 ∧ iq4.toList.Pairwise (· < ·) := by decide
/-- `out[b*32 + j]` from the low nibble of byte j, `out[b*32 + j + 16]` from its high nibble. -/
def lowSrc (b j : Nat) : Nat := b * 32 + j
def highSrc (b j : Nat) : Nat := b * 32 + j + 16
theorem split_half_disjoint (b j j' : Nat) (hj : j < 16) (hj' : j' < 16) : lowSrc b j ≠ highSrc b j' := by
  unfold lowSrc highSrc; omega

/-- Head h's 90 bytes land at `out + h*90`. -/
def gatherOff (h : Nat) : Nat := h * PLE_ROW_BYTES
theorem gather_head_slowest (h : Nat) : gatherOff (h + 1) = gatherOff h + 90 := by unfold gatherOff PLE_ROW_BYTES PLE_HEAD_DIM; omega
theorem gather_fills_token : gatherOff 16 = 1440 := by decide

/-- `size_check`: rows exactly fill the file after data_start. -/
def fills (rows fileSize start : Nat) : Bool := decide (start ≤ fileSize) && decide (rows * PLE_ROW_BYTES = fileSize - start)
theorem one_byte_longer_refused (rows s : Nat) : fills rows (s + rows * PLE_ROW_BYTES + 1) s = false := by
  have h : s + rows * PLE_ROW_BYTES + 1 - s = rows * PLE_ROW_BYTES + 1 := by omega
  simp [fills, h]

/-- `PleIoOptions` defaults. -/
structure IoOptions where
  direct : Bool := true
  prefetch : Bool := false
  maxInflight : Nat := 64
  cacheRows : Nat := 2 ^ 20
  ioThread : Bool := true
theorem io_defaults : ({} : IoOptions).direct = true ∧ ({} : IoOptions).maxInflight = 64 ∧
    ({} : IoOptions).cacheRows = 1048576 ∧ ({} : IoOptions).ioThread = true := by decide
theorem inflight_covers_token : PLE_N_HEADS ≤ ({} : IoOptions).maxInflight := by decide

/-- `gather_impl`: `lanes = min(n, max_inflight)`, row i read by lane i % lanes into slot i. -/
def lanes (n inflight : Nat) : Nat := min n (max inflight 1)
theorem lane_in_range (n inflight i : Nat) (hi : i < n) : i % lanes n inflight < lanes n inflight := by
  apply Nat.mod_lt; unfold lanes; omega
theorem token_in_one_wave : lanes 16 64 = 16 := by decide

/-- Cache slot `row % cache_rows` holds tag `row + 1` (0 = empty), so a stored row is never mistaken for empty. -/
def slot (row cacheRows : Nat) : Nat := row % cacheRows
theorem slot_in_range (row c : Nat) (h : 0 < c) : slot row c < c := Nat.mod_lt _ h
theorem tag_nonzero (row : Nat) : row + 1 ≠ 0 := by omega
theorem cache_bytes : 1048576 * PLE_ROW_BYTES = 94371840 := by decide

end U7fb.NgramHashPleTable

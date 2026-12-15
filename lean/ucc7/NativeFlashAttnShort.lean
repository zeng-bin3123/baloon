/-!
# NativeFlashAttnShort — facts about baloon's own short flash-attention step
Code: `src/native_flash_attn.cu` (`flash_kernel`, `native_flash_attn_step`),
`src/kernels/gpu/flash_short.cu` (`validate_spans`, `native_flash_attn_short_step`),
constants from `include/baloon/decode_attn_kernels.hpp`.
Each definition below is the expression the kernel evaluates; each theorem is a property that kernel relies on.
-/

namespace Baloon.Ucc7.FlashShort

-- § constants (decode_attn_kernels.hpp:12)
def nHeads : Nat := 24
def nKvHeads : Nat := 2
def maxCtx : Nat := 256
def nThreads : Nat := 128
def headDim : Nat := 256

-- § kernel index expressions (native_flash_attn.cu)
/-- `kvh = head / (kFlashHeads / kFlashKvHeads)` -/
def kvHead (head : Nat) : Nat := head / (nHeads / nKvHeads)
/-- `cell = pass * 128 + tid` -/
def cellOf (pass tid : Nat) : Nat := pass * nThreads + tid
/-- `k + ((size_t)cell * 2 + kvh) * 256 + i` (same row form for `v`) -/
def kvIdx (cell kvh i : Nat) : Nat := (cell * 2 + kvh) * headDim + i
/-- `out[head * 256 + tid + 128 * half]`, `half ∈ {0,1}` -/
def outIdx (head tid half : Nat) : Nat := head * headDim + tid + nThreads * half
/-- the device validity test in `flash_kernel` -/
def devValid (width nkv pos nbid maxc : Nat) : Bool :=
  decide (1 ≤ width) && decide (width ≤ maxc) && decide (width ≤ maxCtx) &&
  decide (nkv = width) && decide (pos + 1 = width) && decide (nbid = width / 4)
/-- `*status` as written by thread 0 of block 0 -/
def statusOf (width nkv pos nbid maxc : Nat) : Nat := if devValid width nkv pos nbid maxc then 0 else 1
/-- a cell takes part in the softmax iff `cell < width`; otherwise `s = -inf`, `e = 0` -/
def live (cell width : Nat) : Bool := decide (cell < width)

-- § GQA
/-- every query head reads one of the two KV heads -/
theorem kv_lt (head : Nat) (h : head < nHeads) : kvHead head < nKvHeads := by
  simp only [kvHead, nHeads, nKvHeads] at *; omega

/-- heads 0..11 share KV head 0, heads 12..23 share KV head 1 -/
theorem kv_groups (head : Nat) (h : head < nHeads) : kvHead head = if head < 12 then 0 else 1 := by
  simp only [kvHead, nHeads, nKvHeads] at *; split <;> omega

-- § the two 128-cell passes
/-- every cell of the padded context is visited by some `(pass, tid)` -/
theorem cell_cover (cell : Nat) (h : cell < maxCtx) :
    ∃ pass tid, pass < 2 ∧ tid < nThreads ∧ cellOf pass tid = cell :=
  ⟨cell / 128, cell % 128, by simp [maxCtx] at h; omega, by simp [nThreads]; omega,
   by simp [cellOf, nThreads]; omega⟩

/-- and by only one, so no score is counted twice -/
theorem cell_unique (p t p' t' : Nat) (ht : t < nThreads) (ht' : t' < nThreads)
    (h : cellOf p t = cellOf p' t') : p = p' ∧ t = t' := by
  simp only [cellOf, nThreads] at *; omega

/-- the passes stay inside `maxCtx` -/
theorem cell_lt (pass tid : Nat) (hp : pass < 2) (ht : tid < nThreads) : cellOf pass tid < maxCtx := by
  simp only [cellOf, nThreads, maxCtx] at *; omega

-- § K/V addressing
/-- a K/V read of a live cell stays inside a buffer of `capacity` cells (`capacity * 512` halves) -/
theorem kv_addr_lt (cell kvh i capacity : Nat) (hc : cell < capacity) (hk : kvh < nKvHeads) (hi : i < headDim) :
    kvIdx cell kvh i < capacity * 512 := by
  simp only [kvIdx, nKvHeads, headDim] at *; omega

/-- distinct (cell, kv head, dim) never share a half -/
theorem kv_addr_inj (c k i c' k' i' : Nat) (hk : k < 2) (hk' : k' < 2) (hi : i < headDim) (hi' : i' < headDim)
    (h : kvIdx c k i = kvIdx c' k' i') : c = c' ∧ k = k' ∧ i = i' := by
  simp only [kvIdx, headDim] at *; omega

/-- host span size `width * kFlashKvHeads * kHD * 2` bytes is 1024 bytes per cell -/
theorem cell_bytes : nKvHeads * headDim * 2 = 1024 := by decide

/-- the span size for any accepted width fits easily in 64 bits -/
theorem kv_bytes_no_overflow (width : Nat) (h : width ≤ maxCtx) : width * 1024 ≤ 262144 := by
  simp only [maxCtx] at h; omega

-- § V accumulation (`for c < 128; break at width`)
/-- the V loop of pass `p` touches exactly the live cells of that pass -/
theorem v_local_cover (cell width : Nat) (hc : cell < width) (hw : width ≤ maxCtx) :
    ∃ pass c, pass < 2 ∧ c < 128 ∧ pass * 128 + c = cell ∧ pass * 128 + c < width :=
  ⟨cell / 128, cell % 128, by simp [maxCtx] at hw; omega, by omega, by omega, by omega⟩

-- § shared memory: sq[256], red[128], es[128]
/-- the kernel's static shared memory is 2 KB, far below the 48 KB block limit -/
theorem tile_size : (256 + 128 + 128) * 4 = 2048 ∧ 2048 ≤ 49152 := by decide

/-- query staging `sq[tid]`, `sq[tid + 128]` stays in `sq[256]` -/
theorem tile_write_lt (tid half : Nat) (ht : tid < nThreads) (hh : half < 2) : tid + 128 * half < 256 := by
  simp only [nThreads] at ht; omega

/-- the tree reductions read `red[tid + off]` only for `tid < off ≤ 64`, inside `red[128]` -/
theorem tile_read_lt (tid off : Nat) (ho : off ≤ 64) (ht : tid < off) : tid + off < 128 := by omega

/-- offsets 64,32,...,1 halve the live range each step: after them only `red[0]` remains -/
def treeLeft : Nat → Nat
  | 0 => 128
  | n + 1 => treeLeft n / 2

theorem tree_reduces : treeLeft 7 = 1 := by decide

-- § output
/-- columns `tid` and `tid + 128` cover every head dim -/
theorem out_cover (d : Nat) (h : d < headDim) : ∃ tid half, tid < nThreads ∧ half < 2 ∧ tid + nThreads * half = d :=
  ⟨d % 128, d / 128, by simp [nThreads]; omega, by simp [headDim] at h; omega, by simp [nThreads]; omega⟩

/-- different (head, tid, half) never write the same output float -/
theorem out_rows_disjoint (h t s h' t' s' : Nat) (ht : t < nThreads) (ht' : t' < nThreads) (hs : s < 2) (hs' : s' < 2)
    (e : outIdx h t s = outIdx h' t' s') : h = h' ∧ t = t' ∧ s = s' := by
  simp only [outIdx, nThreads, headDim] at *; omega

/-- every query read and output write lies in the `24 * 256` floats of the host span `kFlashHeads * kHD * 4` -/
theorem q_addr_lt (head tid half : Nat) (hh : head < nHeads) (ht : tid < nThreads) (hs : half < 2) :
    outIdx head tid half < nHeads * headDim := by
  simp only [outIdx, nHeads, nThreads, headDim] at *; omega

/-- the score scale `0.0625` is `1/sqrt(256)` -/
theorem scale_is_inv_sqrt : 16 * 16 = headDim := by decide

-- § masking and status
/-- a cell at or past `width` is not live, so it contributes `e = 0` and no V row -/
theorem masked_cell (cell width : Nat) (h : width ≤ cell) : live cell width = false := by
  simp [live]; omega

/-- the status word is 0 exactly for valid steps -/
theorem status_valid (w n p b m : Nat) (h : devValid w n p b m = true) : statusOf w n p b m = 0 := by
  simp [statusOf, h]

theorem status_invalid (w n p b m : Nat) (h : devValid w n p b m = false) : statusOf w n p b m = 1 := by
  simp [statusOf, h]

-- § host short step (flash_short.cu)
/-- `native_flash_attn_short_step` only launches steps the device test accepts, so the
short step never sees the NaN / status-1 path. -/
theorem host_implies_device (width nkv pos nbid maxc : Nat)
    (h1 : 1 ≤ width) (h2 : width ≤ maxc) (h3 : width ≤ maxCtx) (h4 : nkv = width) (h5 : pos = width - 1)
    (h6 : nbid = width / 4) : devValid width nkv pos nbid maxc = true := by
  simp only [devValid, Bool.and_eq_true, decide_eq_true_eq]; omega

/-- `span_overlap(a, b) := a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes` -/
def overlap (a ab b bb : Nat) : Bool := decide (a < b + bb) && decide (b < a + ab)

theorem overlap_symm (a ab b bb : Nat) : overlap a ab b bb = overlap b bb a ab := by
  simp [overlap, Bool.and_comm]

/-- spans laid end to end do not overlap, so an output placed after its inputs passes `validate_spans` -/
theorem adjacent_disjoint (a ab bb : Nat) : overlap a ab (a + ab) bb = false := by
  simp [overlap]

end Baloon.Ucc7.FlashShort

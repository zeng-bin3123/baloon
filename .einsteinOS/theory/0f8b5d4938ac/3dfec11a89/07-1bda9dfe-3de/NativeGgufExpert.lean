/-!
# MODULE: native_gguf_expert
SOURCES: src/kernels/cpu/native_expert.cpp
Native (GGUF-form) experts on the CPU through ggml-cpu: `native_fmt` derives an expert blob's layout from the
layer's gate/up and down ggml types and refuses anything ggml-cpu cannot compute; the activation quantizers and
row dot products are ggml-cpu's, except that two or more tokens on a supported i-quant gate/up use the
AVX-512 multi-token kernel.

## Source semantics
- ggml-cpu is initialized exactly once (std::call_once), however many layers ask.
- Both types need a vec_dot and their activation (vec_dot) types need from_float; the error names the type
  that lacks a dot product.
- n_embd and n_ff must be whole blocks of the weight types and of their activation types.
- The blob is gate (n_ff rows of gu_row) | up (n_ff rows) | down (n_embd rows of d_row):
  up_off = gu_row·n_ff, down_off = 2·up_off, bytes = down_off + d_row·n_embd.
- A quantized activation must fit the pool's buffers (kNativeActBytes, kNativeHBytes).
- Gate/up rows: the AVX-512 kernel when AVX-512 is usable, not disabled, nt ≥ 2 and the type is supported;
  otherwise ggml's vec_dot per (row, token) and ff = SiLU(g)·u. Down rows: ggml's vec_dot per (row, token).

## Form template identifiers
NativeFmt → `Fmt`/`mkFmt`; ggml_row_size → `rowSize`; native_gu_rows path choice → `useIq512`;
init_once → `initRuns`; the per-(row, token) loop → `rowLoop`.
-/
set_option linter.unusedVariables false

namespace NativeGgufExpert

-- § init once

/-- How many times ggml_cpu_init actually runs after `n` calls of init_once. -/
def initRuns (n : Nat) : Nat := min n 1
/-- However many layers call it, ggml-cpu is initialized exactly once (and not before the first call). -/
theorem init_exactly_once (n : Nat) (h : 0 < n) : initRuns n = 1 := by unfold initRuns; omega
/-- With no call nothing is initialized. -/
theorem init_none : initRuns 0 = 0 := rfl

-- § refusals

/-- `native_fmt`'s capability test: dot products for both types, quantizers for both activation types. -/
def capable (gDot dDot gFrom dFrom : Bool) : Bool := gDot && dDot && gFrom && dFrom
/-- A type without a ggml-cpu dot product is refused. -/
theorem no_dot_refused (d gf df : Bool) : capable false d gf df = false := rfl
/-- An activation type without from_float is refused (the activation cannot be quantized). -/
theorem no_quantizer_refused (g d gf : Bool) : capable g d gf false = false := by simp [capable]
/-- The error names gu_type when it lacks the dot, else d_type. -/
def blamed (guHasDot : Bool) (gu d : Nat) : Nat := if guHasDot then d else gu
/-- A gate/up type without a dot product is the one named. -/
theorem blame_gu (gu d : Nat) : blamed false gu d = gu := rfl
/-- With a working gate/up, the down type is named. -/
theorem blame_d (gu d : Nat) : blamed true gu d = d := rfl

/-- Whole-block geometry: n_embd divides into gate/up blocks and their activation blocks, n_ff into down and
its activation blocks. -/
def wholeBlocks (nEmbd nFF bGu bD bGa bDa : Nat) : Bool :=
  nEmbd % bGu == 0 && nFF % bD == 0 && nEmbd % bGa == 0 && nFF % bDa == 0
/-- An n_embd of 2560 with 256-value i-quant gate/up blocks, and an n_ff that is a multiple of 64 with Q2_0 down
blocks (here 512 as an example), is whole. -/
theorem model_whole : wholeBlocks 2560 512 256 64 256 32 = true := by decide
/-- A ragged geometry is refused, never computed over a partial block. -/
theorem ragged_refused : wholeBlocks 2560 500 256 64 256 32 = false := by decide

/-- Activation sizes must fit the pool's per-token buffers. -/
def actFits (actBytes hBytes capA capH : Nat) : Bool := decide (actBytes ≤ capA ∧ hBytes ≤ capH)
/-- An activation larger than the buffer is refused before any expert runs. -/
theorem act_too_big (a h c d : Nat) (ha : c < a) : actFits a h c d = false := by simp [actFits]; omega

-- § the blob layout

/-- `ggml_row_size` for a whole number of blocks: blocks · type size. -/
def rowSize (n blck tsize : Nat) : Nat := n / blck * tsize
/-- A row of whole blocks is exactly (n/blck) blocks of the type's size. -/
theorem rowSize_whole (k blck tsize : Nat) (hb : 0 < blck) : rowSize (k * blck) blck tsize = k * tsize := by
  unfold rowSize; rw [Nat.mul_div_cancel _ hb]

/-- The derived layout of one expert blob. -/
structure Fmt where
  guRow : Nat
  dRow : Nat
  nEmbd : Nat
  nFF : Nat

/-- Offset of the up block. -/
def Fmt.upOff (f : Fmt) : Nat := f.guRow * f.nFF
/-- Offset of the down block. -/
def Fmt.downOff (f : Fmt) : Nat := 2 * f.upOff
/-- Bytes of the whole blob. -/
def Fmt.bytes (f : Fmt) : Nat := f.downOff + f.dRow * f.nEmbd

/-- The down block starts after gate and up: down_off = 2 · up_off, up and gate the same size. -/
theorem up_then_down (f : Fmt) : f.upOff + f.upOff = f.downOff := by unfold Fmt.downOff; omega
/-- Gate row r (r < n_ff) lies inside the gate block. -/
theorem gate_row_in (f : Fmt) (r : Nat) (hr : r < f.nFF) : r * f.guRow + f.guRow ≤ f.upOff := by
  unfold Fmt.upOff
  have := Nat.mul_le_mul_right f.guRow hr; rw [Nat.succ_mul] at this; rw [Nat.mul_comm f.guRow]; exact this
/-- Up row r lies inside the up block [up_off, down_off). -/
theorem up_row_in (f : Fmt) (r : Nat) (hr : r < f.nFF) :
    f.upOff ≤ f.upOff + r * f.guRow ∧ f.upOff + r * f.guRow + f.guRow ≤ f.downOff := by
  have := gate_row_in f r hr; have := up_then_down f; omega
/-- Down row r (r < n_embd) lies inside the down block, which ends at the blob's last byte. -/
theorem down_row_in (f : Fmt) (r : Nat) (hr : r < f.nEmbd) :
    f.downOff + r * f.dRow + f.dRow ≤ f.bytes := by
  unfold Fmt.bytes
  have := Nat.mul_le_mul_right f.dRow hr; rw [Nat.succ_mul] at this; rw [Nat.mul_comm f.dRow]; omega
/-- The blob size the table's `blob` column must equal is exactly gate + up + down. -/
theorem bytes_parts (f : Fmt) : f.bytes = f.guRow * f.nFF + f.guRow * f.nFF + f.dRow * f.nEmbd := by
  unfold Fmt.bytes Fmt.downOff Fmt.upOff; omega

-- § which kernel

/-- The AVX-512 multi-token kernel is used for gate/up iff AVX-512 is usable and not disabled
(STRATA_NO_IQ512), there are at least two tokens, and the type is supported. -/
def useIq512 (avx512 disabled : Bool) (nt : Nat) (supported : Bool) : Bool :=
  avx512 && !disabled && decide (2 ≤ nt) && supported
/-- One token always takes ggml-cpu, which is as fast or faster there. -/
theorem one_token_ggml (a d s : Bool) : useIq512 a d 1 s = false := by simp [useIq512]
/-- STRATA_NO_IQ512 forces ggml-cpu. -/
theorem disabled_ggml (a s : Bool) (nt : Nat) : useIq512 a true nt s = false := by simp [useIq512]
/-- An unsupported type (IQ1_M) stays on ggml-cpu. -/
theorem unsupported_ggml (a d : Bool) (nt : Nat) : useIq512 a d nt false = false := by simp [useIq512]
/-- Three tokens of a supported type on an AVX-512 CPU take the multi-token kernel. -/
theorem three_tokens_iq512 : useIq512 true false 3 true = true := rfl

/-- The ggml path: an output per (row in [r0, r1), token), each from that row and that token only. -/
def rowLoop {α β : Type} (F : Nat → α → β) (rows : List Nat) (acts : List α) : List (List β) :=
  rows.map (fun r => acts.map (F r))
/-- Every (row, token) output depends only on its row and its token: tokens do not interact. -/
theorem rowLoop_entry {α β : Type} (F : Nat → α → β) (rows : List Nat) (acts : List α) (i j : Nat)
    (hi : i < rows.length) (hj : j < acts.length) :
    ((rowLoop F rows acts)[i]'(by simp [rowLoop, hi]))[j]'(by simp [rowLoop, hj]) = F rows[i] acts[j] := by
  simp [rowLoop]
/-- Splitting the row range [r0, r1) at any point and running both halves gives the same rows (the pool's
row ranges are independent). -/
theorem rowLoop_split {α β : Type} (F : Nat → α → β) (a b : List Nat) (acts : List α) :
    rowLoop F (a ++ b) acts = rowLoop F a acts ++ rowLoop F b acts := by simp [rowLoop]

end NativeGgufExpert

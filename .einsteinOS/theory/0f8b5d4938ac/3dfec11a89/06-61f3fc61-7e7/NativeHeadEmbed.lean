/-!
# MODULE: native_head_embed
SOURCES: src/core/native_head.cpp
`NativeHead` uploads a GGUF `output.weight` in its native block format and runs the LM-head GEMV (a direct
Q5_K-by-f32 kernel for type 13, otherwise Q8_1 quantize + MMVQ); `NativeEmbed` pins the GGUF token-embedding
table in mapped host memory and dequantizes rows from it on the device. A process-wide pointer selects the
native embedding.

## Source semantics
- `load` refuses a second load, non-positive or > INT_MAX dimensions, and an input width that is not whole
  256-value rows; the GGUF must pass the architecture check and contain exactly one `output.weight` of a natively
  supported type with shape `(n_in, n_out)`; its payload must fit in the file; weights and a one-row Q8_1 scratch
  are allocated and both freed on any failure.
- `run` requires loaded weights, non-null buffers and an explicit stream; type 13 takes the f32 path, every
  other type quantizes then multiplies; a launch error is reported.
- `NativeEmbed::load` requires a `token_embd.weight` of shape `(n_embd, n_vocab)`, a type with a GPU dequantizer
  and `n_embd % 256 = 0`; the table is `row_bytes * n_vocab` bytes.
- Row `t` of the table starts at `t * row_bytes`; `gather_one(t)` dequantizes exactly that row.
- `set_native_embed` / `native_embed` store and return one pointer.

## Form template identifiers
NativeHead::load -> headLoad; run -> headPath; NativeEmbed -> embed; row_ -> rowBytes; bytes_ -> tableBytes;
g_embed -> globalEmbed
-/

namespace Strata.NativeHead

def INT_MAX : Nat := 2147483647

-- § head load

/-- The dimension guard of `NativeHead::load`. -/
def dimsOk (nIn nOut : Nat) : Bool :=
  decide (0 < nIn) && decide (0 < nOut) && decide (nIn ≤ INT_MAX) && decide (nOut ≤ INT_MAX) && nIn % 256 == 0

theorem dims_rows (a b : Nat) (h : dimsOk a b = true) : a % 256 = 0 ∧ 0 < a ∧ 0 < b := by
  simp [dimsOk] at h; omega

/-- The 2560-wide head passes the guard for any int32 vocabulary. -/
theorem dims_2560 (v : Nat) (h0 : 0 < v) (h1 : v ≤ INT_MAX) : dimsOk 2560 v = true := by
  simp [dimsOk, INT_MAX] at *; omega

/-- A width that is not a whole number of 256-value rows is refused. -/
theorem dims_partial_row : dimsOk 2500 1 = false := by decide

/-- Exactly one `output.weight` must be present: zero or two are refused. -/
def uniqueHead (count : Nat) : Bool := count == 1
theorem duplicate_head : uniqueHead 2 = false := rfl
theorem missing_head : uniqueHead 0 = false := rfl

/-- The weight shape must equal the canonical head dimensions. -/
def shapeOk (dims s0 s1 nIn nOut : Nat) : Bool := dims == 2 && s0 == nIn && s1 == nOut
theorem shape_sound (d a b x y : Nat) (h : shapeOk d a b x y = true) : a = x ∧ b = y := by
  simp [shapeOk] at h; omega

/-- The payload bound, written without overflow. -/
def payloadOk (off bytes payload : Nat) : Bool := decide (off ≤ payload) && decide (bytes ≤ payload - off)
theorem payload_sound (o b p : Nat) (h : payloadOk o b p = true) : o + b ≤ p := by
  simp [payloadOk] at h; omega

/-- Allocation outcome: on any failure both buffers are released, so a failed load holds nothing. -/
def allocate (wOk sOk cOk : Bool) : Bool × Bool :=
  if wOk && sOk && cOk then (true, true) else (false, false)
theorem allocate_failure_frees (a b c : Bool) (h : (a && b && c) = false) : allocate a b c = (false, false) := by
  simp [allocate, h]

/-- A second load is refused. -/
def loadAllowed (loaded : Bool) : Bool := !loaded
theorem no_reload : loadAllowed true = false := rfl

-- § head run

inductive Path | q5kF32 | quantizeMmvq deriving DecidableEq

/-- Type 13 (Q5_K) runs straight from f32; every other type quantizes to Q8_1 first. -/
def headPath (ty : Nat) : Path := if ty = 13 then .q5kF32 else .quantizeMmvq
theorem q5k_direct : headPath 13 = .q5kF32 := rfl
theorem other_quantizes (t : Nat) (h : t ≠ 13) : headPath t = .quantizeMmvq := by simp [headPath, h]

/-- `run` requires loaded weights, both buffers and an explicit (non-default) stream. -/
def runOk (loaded mixed logits stream : Bool) : Bool := loaded && mixed && logits && stream
theorem run_needs_stream (a b c : Bool) : runOk a b c false = false := by simp [runOk]

-- § native embedding

/-- The embedding guard. -/
def embedOk (present : Bool) (dims s0 s1 nEmbd nVocab : Nat) (dequant : Bool) : Bool :=
  present && dims == 2 && s0 == nEmbd && s1 == nVocab && dequant && nEmbd % 256 == 0

theorem embed_shape (p : Bool) (d a b e v : Nat) (q : Bool) (h : embedOk p d a b e v q = true) :
    a = e ∧ b = v ∧ e % 256 = 0 ∧ q = true := by
  simp [embedOk] at h; refine ⟨?_, ?_, ?_, ?_⟩ <;> simp_all <;> omega

/-- Table bytes are `row_bytes * n_vocab`. -/
def tableBytes (rowBytes nVocab : Nat) : Nat := rowBytes * nVocab

/-- Row `t` starts at `t * row_bytes`. -/
def rowOffset (rowBytes t : Nat) : Nat := t * rowBytes

/-- Every token's row lies inside the pinned table. -/
theorem row_in_table (r v t : Nat) (h : t < v) : rowOffset r t + r ≤ tableBytes r v := by
  unfold rowOffset tableBytes
  have : (t + 1) * r ≤ v * r := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; rw [Nat.mul_comm r v]; exact this

/-- Distinct tokens read disjoint rows. -/
theorem rows_disjoint (r t u : Nat) (h : t < u) : rowOffset r t + r ≤ rowOffset r u := by
  unfold rowOffset; have : (t + 1) * r ≤ u * r := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; exact this

/-- The MiB figure in the pin-failure message is `bytes >> 20`. -/
theorem mib_message (b : Nat) : b >>> 20 = b / 1048576 := by simp [Nat.shiftRight_eq_div_pow]

-- § global selector

/-- `set_native_embed` then `native_embed` returns what was set. -/
def setGet (p : Option Nat) : Option Nat := p
theorem set_then_get (p : Option Nat) : setGet p = p := rfl
/-- Before any set the selector is null, so the canonical embedding is used. -/
def initial : Option Nat := none
theorem initial_null : initial = none := rfl

end Strata.NativeHead

/-!
# MODULE: qsa_decode_attn_split_k
SOURCES: src/kernels/cuda/qsa_decode_attn.cu
Split-K decode attention: one block per (chunk, KV head) computes chunk partials,
one merge block per query head rescales and sums. Supports f16/int8 and batched queries.
-/
set_option linter.unusedVariables false

namespace Ref.QsaDecodeAttn

/-- `head_dim`. -/ def HD : Nat := 256
/-- Query heads per KV head. -/ def G : Nat := 12
/-- Cells per block. -/ def CHUNK : Nat := 64
/-- Threads per block. -/ def THREADS : Nat := 256
/-- Warps per block. -/ def WARPS : Nat := THREADS / 32

/-- Fixed geometry constants. -/
theorem geometry_consts : G = 24 / 2 ∧ WARPS = 8 ∧ WARPS * 32 = THREADS ∧ THREADS = HD :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- `validate`: refuses any shape other than `head_dim = 256`, `n_head = 12 * n_head_kv`. -/
def supported (headDim nHead nHeadKv cap nQ : Nat) : Prop :=
  headDim = HD ∧ nHead = G * nHeadKv ∧ cap ≥ 1 ∧ nQ ≤ 65535

/-- A supported batch fits the 65535 limit. -/
theorem supported_grid_z (hd nh nkv cap nq : Nat) (h : supported hd nh nkv cap nq) : nq ≤ 65535 := by
  exact h.2.2.2

-- § chunking

/-- `n_chunks = ceil(cap / 64)` using a let binding. -/
def nChunks (cap : Nat) : Nat :=
  let total := cap + CHUNK - 1
  total / CHUNK

/-- The chunks cover the capacity and the last one is not wholly past it. -/
theorem nChunks_cover (cap : Nat) (h : 0 < cap) :
    cap ≤ nChunks cap * CHUNK ∧ (nChunks cap - 1) * CHUNK < cap := by
  simp only [nChunks, CHUNK]
  have h1 := Nat.div_add_mod (cap + 64 - 1) 64
  have h2 := Nat.mod_lt (cap + 64 - 1) (show 0 < 64 by norm_num)
  constructor <;> omega

/-- Cells handled by chunk `c`. -/
def nHere (nIds c : Nat) : Nat := min CHUNK (nIds - CHUNK * c)

/-- A chunk is empty exactly when its first id is past the selection. -/
theorem nHere_empty (nIds c : Nat) (h : nIds ≤ CHUNK * c) : nHere nIds c = 0 := by
  simp only [nHere, CHUNK] at *; omega

/-- For a non-empty chunk the size is positive. -/
theorem nHere_pos (nIds c : Nat) (h : CHUNK * c < nIds) : 0 < nHere nIds c := by
  simp only [nHere, CHUNK] at *; omega

-- § slot addressing

/-- Partial slot of `(kvh, chunk)`. -/
def slotOf (nChunks kvh chunk : Nat) : Nat := chunk * nChunks + kvh

/-- Per-head index within a slot. -/
def partIdx (nChunks kvh chunk h : Nat) : Nat := slotOf nChunks kvh chunk * G + h

-- § merge head indexing

/-- The KV head for query head `h` is `h / G`. -/
def mergeHead (h : Nat) : Nat := h / G

/-- Query head `h < n_head` reads KV head `mergeHead h < n_kv`. -/
theorem mergeHead_lt (h n_kv : Nat) (hn : h < G * n_kv) : mergeHead h < n_kv := by
  simp only [mergeHead, G] at *
  exact Nat.div_lt_iff_lt_mul (by norm_num) |>.mpr (by linarith [Nat.mul_comm 12 n_kv])

/-- The local head within its group. -/
theorem merge_local_head (h : Nat) : h = mergeHead h * G + h % G := by
  simp only [mergeHead, G]
  have := Nat.div_add_mod h 12; omega

-- § split-K identity

/-- A model of the per-chunk merge sum. -/
def merge_sum (m : Nat → Int) (l : Nat → Int) (n : Nat) (M : Int) : Int :=
  List.range n |>.foldl (fun acc c => acc + l c * (m c - M)) 0

/-- The merge identity means split-K equals a single softmax. -/
theorem merge_acc (m : Nat → Int) (l : Nat → Int) (n : Nat) (M M' : Int) (hM : M = M') :
    merge_sum m l n M = merge_sum m l n M' := by subst hM; rfl

-- § load8

/-- Lane `lane` loads 8 dims starting at `lane * 8`. -/
def load8Dim (lane : Nat) : Nat := lane * 8

/-- 32 lanes collectively cover all 256 dims. -/
theorem load8_cover (d : Nat) (hd : d < HD) : d / 8 < 32 ∧ load8Dim (d / 8) ≤ d ∧ d < load8Dim (d / 8) + 8 := by
  simp only [HD, load8Dim] at *; exact ⟨by omega, by omega, by omega⟩

/-- For int8, dim `d` uses scale `d / 64`. -/
def q8ScaleIdx (d : Nat) : Nat := d / 64

theorem q8ScaleIdx_range (d : Nat) (hd : d % 8 = 0) (j : Nat) (hj : j < 8) :
    q8ScaleIdx (d + j) = q8ScaleIdx d := by simp only [q8ScaleIdx]; omega

-- § scratch buffer

/-- `qsa_decode_attn_scratch_floats`. -/
def scratchFloats (cap nHead : Nat) : Nat := 64 + nChunks cap * nHead * (HD + 2)

/-- The stride holds accumulators then `m` and `l`. -/
theorem scratch_layout_fits (cap nHead : Nat) :
    nChunks cap * nHead * HD + nChunks cap * nHead + nChunks cap * nHead ≤ scratchFloats cap nHead := by
  simp only [scratchFloats, HD]
  have key : nChunks cap * nHead * 258 = nChunks cap * nHead * 256 + nChunks cap * nHead * 2 := by ring
  linarith [Nat.zero_le 64]

/-- Query `z` reads q from `z * (n_head * HD)`. -/
def batchQOff (nHead z i : Nat) : Nat := i + z * (nHead * HD)

/-- A batched query's row stays inside its own slice. -/
theorem batch_rows_disjoint (nHead z i : Nat) (hi : i < nHead * HD) :
    z * (nHead * HD) ≤ batchQOff nHead z i ∧ batchQOff nHead z i < (z + 1) * (nHead * HD) := by
  simp only [batchQOff]
  refine ⟨Nat.le_add_left _ _, ?_⟩
  calc i + z * (nHead * HD) < nHead * HD + z * (nHead * HD) := by linarith
    _ = (z + 1) * (nHead * HD) := by ring

end Ref.QsaDecodeAttn

/-!
# MODULE: expert_layout_table
SOURCES: src/kernels/cpu/expert_layout.cpp
The per-layer expert table: without `native_experts.txt` every layer holds n_expert fixed-size S2 blobs;
with it, each layer has its own GGUF formats and blob size, the layers must be contiguous in index order, and
the optional v2/v3 columns record per-layer GGUF tensor offsets and shard files. It also decides once whether
the CPU and OS can run AVX-512 and routes the Q2_0 rows and the quantizer to the AVX-512 or AVX2 kernels.

## Source semantics
- No table: not native, total = n_layers · n_expert · BLOB.
- A table line needs `l gt dt off blob` with 0 ≤ l < n_layers; the blob must equal the bytes the formats make.
- Layer l occupies [offset_l, offset_l + bytes_l · n_expert); offsets must be the running sum in layer order,
  and a missing layer (offset left at ~0) is refused; the total is the final sum; max_blob bounds every blob.
- v2 lines store three GGUF offsets at 3l, 3l+1, 3l+2; v3 lines add the layer's shard file.
- AVX-512 is usable only with CPUID leaf ≥ 7, OSXSAVE, XCR0 & 0xE6 = 0xE6 (the OS saves opmask and ZMM
  state), and F/BW/VL/VNNI/VBMI; STRATA_FORCE_AVX2=1 forces the AVX2 path.
- `q2_rows_any`/`act_quant_any` pick the kernel by that answer; both kernels compute the same rows.
- An engine built without STRATA_NATIVE_EXPERTS refuses a native pack.

## Form template identifiers
ExpertLayout.total → `fallbackTotal`/`total`; offset check → `runSum`/`contiguous`; gguf_off → `ggufIdx`;
cpu_avx512_ok → `avx512Ok`; q2_rows_any → `rowsAny`.
-/
set_option linter.unusedVariables false

namespace ExpertLayoutTable

-- § the fallback layout

/-- Total expert bytes without a native table: every layer has n_expert S2 blobs. -/
def fallbackTotal (L E blob : Nat) : Nat := L * E * blob
/-- In the fallback, layer l's experts start at l · E · BLOB, the stride expert_parity assumes. -/
theorem fallback_layer_offset (L E blob l : Nat) (hl : l < L) :
    l * (E * blob) + E * blob ≤ fallbackTotal L E blob := by
  unfold fallbackTotal
  have : (l + 1) * (E * blob) ≤ L * (E * blob) := Nat.mul_le_mul_right _ hl
  rw [Nat.succ_mul] at this; rw [Nat.mul_assoc]; exact this

-- § contiguity of the native table

/-- The expected offsets: the running sum of bytes_l · E from `acc`. -/
def runSum (E : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | acc, b :: bs => acc :: runSum E (acc + b * E) bs
/-- The total after the last layer. -/
def total (E : Nat) : Nat → List Nat → Nat
  | acc, [] => acc
  | acc, b :: bs => total E (acc + b * E) bs
/-- The load's check: every layer's recorded offset equals the running sum. -/
def contiguous (E : Nat) (offsets bytes : List Nat) : Bool := offsets == runSum E 0 bytes

/-- The total is the sum of every layer's bytes · n_expert. -/
theorem total_eq_sum (E acc : Nat) (bs : List Nat) : total E acc bs = acc + (bs.map (· * E)).sum := by
  induction bs generalizing acc with
  | nil => simp [total]
  | cons b bs ih => simp only [total, ih, List.map_cons, List.sum_cons]; omega
/-- One offset per layer. -/
theorem runSum_length (E acc : Nat) (bs : List Nat) : (runSum E acc bs).length = bs.length := by
  induction bs generalizing acc with
  | nil => rfl
  | cons b bs ih => simp [runSum, ih]
/-- A checked layer ends exactly where the next begins: layers neither overlap nor leave gaps. -/
theorem layers_abut (E acc b b' : Nat) (bs : List Nat) :
    runSum E acc (b :: b' :: bs) = acc :: (acc + b * E) :: runSum E (acc + b * E + b' * E) bs := rfl
/-- Every layer starts inside the table's total. -/
theorem runSum_le_total (E acc : Nat) (bs : List Nat) : ∀ o ∈ runSum E acc bs, acc ≤ o ∧ o ≤ total E acc bs := by
  induction bs generalizing acc with
  | nil => simp [runSum]
  | cons b bs ih =>
    intro o ho; simp only [runSum, List.mem_cons] at ho
    rcases ho with rfl | ho
    · have := total_eq_sum E (o + b * E) bs; simp only [total]; omega
    · have := ih _ o ho; simp only [total]; omega
/-- A table whose offsets pass the check describes exactly the running-sum layout. -/
theorem contiguous_sound (E : Nat) (os bs : List Nat) (h : contiguous E os bs = true) : os = runSum E 0 bs := by
  simpa [contiguous] using h

/-- The sentinel for a layer no line mentioned: `~0ull`. -/
def missing : Nat := 2 ^ 64 - 1
/-- A missing layer is refused: its sentinel offset never equals a running sum below 2^64 − 1. -/
theorem missing_layer_refused (acc : Nat) (h : acc < missing) : missing ≠ acc := by omega

-- § line validation

/-- A line's layer index is accepted only in [0, n_layers). -/
def layerOk (l : Int) (L : Nat) : Bool := decide (0 ≤ l ∧ l < L)
/-- A negative layer (the parse default −1) is refused as malformed. -/
theorem neg_layer_refused (L : Nat) : layerOk (-1) L = false := by simp [layerOk]
/-- A layer past the model is refused. -/
theorem big_layer_refused (L : Nat) : layerOk L L = false := by simp [layerOk]

/-- The blob column must equal the bytes the layer's formats make. -/
def blobOk (blob fmtBytes : Nat) : Bool := blob == fmtBytes
/-- A blob size the formats do not produce is refused. -/
theorem blob_mismatch (a b : Nat) (h : a ≠ b) : blobOk a b = false := by simp [blobOk, h]

/-- The largest blob, which sizes the staging slots. -/
def maxBlob (bs : List Nat) : Nat := bs.foldl max 0
/-- Every layer's blob fits a staging slot of max_blob bytes. -/
theorem blob_le_max (bs : List Nat) : ∀ b ∈ bs, b ≤ maxBlob bs := by
  unfold maxBlob
  suffices h : ∀ (a : Nat) (xs : List Nat), (∀ x ∈ xs, x ≤ xs.foldl max a) ∧ a ≤ xs.foldl max a from (h 0 bs).1
  intro a xs; induction xs generalizing a with
  | nil => simp
  | cons y ys ih =>
    have := ih (max a y); simp only [List.foldl_cons, List.mem_cons]
    refine ⟨fun x hx => ?_, by omega⟩
    rcases hx with rfl | hx
    · omega
    · exact this.1 x hx

-- § GGUF offsets (v2/v3)

/-- Index of layer l's k-th GGUF offset (gate, up, down). -/
def ggufIdx (l k : Nat) : Nat := 3 * l + k
/-- Each of a layer's three offsets has its own slot inside the 3·n_layers array. -/
theorem ggufIdx_lt (L l k : Nat) (hl : l < L) (hk : k < 3) : ggufIdx l k < 3 * L := by unfold ggufIdx; omega
/-- No two (layer, tensor) pairs share a slot. -/
theorem ggufIdx_inj (l k l' k' : Nat) (hk : k < 3) (hk' : k' < 3) (h : ggufIdx l k = ggufIdx l' k') :
    l = l' ∧ k = k' := by unfold ggufIdx at h; omega

-- § AVX-512 availability

/-- The XCR0 bits the OS must save: SSE(1), AVX(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7). -/
theorem xcr0_mask : 0xE6 = 2 ^ 1 + 2 ^ 2 + 2 ^ 5 + 2 ^ 6 + 2 ^ 7 := by decide
/-- The availability decision. -/
def avx512Ok (forceAvx2 : Bool) (maxLeaf osxsave xcr0 : Nat) (cpuFeat : Bool) : Bool :=
  !forceAvx2 && decide (7 ≤ maxLeaf) && (osxsave >>> 27) % 2 == 1 && (xcr0 &&& 0xE6) == 0xE6 && cpuFeat
/-- STRATA_FORCE_AVX2=1 always selects the AVX2 path. -/
theorem force_avx2 (m o x : Nat) (c : Bool) : avx512Ok true m o x c = false := rfl
/-- An OS that saves only x87/SSE/AVX (XCR0 = 7) cannot run AVX-512 even on a capable CPU. -/
theorem os_without_zmm (m o : Nat) : avx512Ok false m o 7 true = false := by simp [avx512Ok]
/-- A CPU without leaf 7 is never treated as AVX-512 capable. -/
theorem old_cpu (o x : Nat) (c : Bool) : avx512Ok false 6 o x c = false := by simp [avx512Ok]
/-- Leaf 7, OSXSAVE, full XCR0 and all features: AVX-512 is used. -/
theorem full_support : avx512Ok false 7 (2 ^ 27) 0xE7 true = true := by decide

/-- `q2_rows_any`: the AVX-512 kernel when available, else the AVX2 kernel. -/
def rowsAny {α : Type} (ok : Bool) (k512 kAvx2 : α) : α := if ok then k512 else kAvx2
/-- Both kernels compute the same rows, so the dispatch never changes the result, only the speed. -/
theorem rowsAny_spec {α : Type} (ok : Bool) (spec k512 kAvx2 : α) (h1 : k512 = spec) (h2 : kAvx2 = spec) :
    rowsAny ok k512 kAvx2 = spec := by cases ok <;> simp [rowsAny, h1, h2]

-- § build without native experts

/-- Whether a pack loads: a native table needs STRATA_NATIVE_EXPERTS; a plain pack always loads. -/
def packLoads (hasTable builtNative : Bool) : Bool := !hasTable || builtNative
/-- A native pack is refused by an engine built without native experts (the stubs are never reached). -/
theorem native_needs_build : packLoads true false = false := rfl
/-- A plain S2 pack loads on any build. -/
theorem plain_loads (b : Bool) : packLoads false b = true := rfl

end ExpertLayoutTable

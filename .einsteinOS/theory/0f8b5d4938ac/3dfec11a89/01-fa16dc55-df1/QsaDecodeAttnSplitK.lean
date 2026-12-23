/-!
# MODULE: qsa_decode_attn_split_k
SOURCES: src/kernels/cuda/qsa_decode_attn.cu
Split-K decode attention over the QSA selection: one block per (64-cell chunk, KV head), each computing
the 12 grouped query heads' chunk max, exp-sum and value accumulator, then one merge block per query head
that rescales every chunk by `exp(m_c - M)` and divides by the merged sum.  Supports f16 and int8 pools
and a batched form with one query per `blockIdx.z`.

## Source semantics
* Geometry is fixed: `head_dim = 256`, 12 query heads per KV head, 64 cells per chunk, 256 threads.
* `n_chunks = ceil(cap / 64)`; chunk `c` covers selected ids `[64c, 64c + n_here)`, `n_here = min(64, n_ids - 64c)`;
  an empty chunk writes `m = -FLT_MAX`, `l = 0`, and the merge skips it.
* Partials live at `slot = kvh * n_chunks + chunk`, per head `slot * 12 + h`; the merge reads query head
  `h` from KV head `h / 12`, local head `h % 12`.
* Each lane loads 8 consecutive dims at `lane * 8`, so 32 lanes cover the 256 dims; int8 values use one
  scale per `KV_Q8_GROUP` dims.
* The merge identity `Σ_c l_c · e^{m_c - M} = Σ_i e^{s_i - M}` (and likewise for the value accumulators)
  makes split-K equal to a single softmax.
* The per-query scratch stride is `chunks * n_head * (HD + 2) + 64` floats.

## Form template identifiers
attn_chunk_kernel → `nChunks`/`nHere`/`slotOf`/`partIdx`; attn_merge_kernel → `mergeHead`/`merge_sum`/
`merge_acc`; load8 → `load8Dim`/`q8ScaleIdx`; qsa_decode_attn_scratch_floats → `scratchFloats`;
qsa_decode_attn_batch → `batchQOff`.
-/
set_option linter.unusedVariables false

namespace Strata.QsaDecodeAttn

-- § geometry constants

/-- `head_dim`. -/ def HD : Nat := 256
/-- Query heads per KV head. -/ def G : Nat := 12
/-- Cells per block. -/ def CHUNK : Nat := 64
/-- Threads per block. -/ def THREADS : Nat := 256
/-- Warps per block. -/ def WARPS : Nat := THREADS / 32

/-- The fixed group size is the target model's 24 query heads over 2 KV heads, and 8 warps make 256 threads. -/
theorem geometry_consts : G = 24 / 2 ∧ WARPS = 8 ∧ WARPS * 32 = THREADS ∧ THREADS = HD := by decide

/-- `validate`: the kernel refuses any shape other than `head_dim = 256`, `n_head = 12 * n_head_kv`. -/
def supported (headDim nHead nHeadKv cap nQ : Nat) : Prop :=
  headDim = HD ∧ nHead = G * nHeadKv ∧ 0 < cap ∧ nQ ≤ 65535

/-- A supported batch fits the 65535 limit of `gridDim.z`. -/
theorem supported_grid_z (hd nh nkv cap nq : Nat) (h : supported hd nh nkv cap nq) : nq ≤ 65535 := h.2.2.2

-- § chunking

/-- `n_chunks = ceil(cap / 64)`. -/
def nChunks (cap : Nat) : Nat := (cap + CHUNK - 1) / CHUNK

/-- The chunks cover the capacity and the last one is not wholly past it. -/
theorem nChunks_cover (cap : Nat) (h : 0 < cap) :
    cap ≤ nChunks cap * CHUNK ∧ (nChunks cap - 1) * CHUNK < cap := by
  simp only [nChunks, CHUNK]; omega

/-- Cells handled by chunk `c` (`n_here`, clamped at 0 for an empty chunk). -/
def nHere (nIds c : Nat) : Nat := min CHUNK (nIds - c * CHUNK)

/-- A chunk is empty exactly when its first id is past the selection. -/
theorem nHere_empty_iff (nIds c : Nat) : nHere nIds c = 0 ↔ nIds ≤ c * CHUNK := by
  simp only [nHere, CHUNK]; omega

/-- Every selected id `j < n_ids ≤ cap` lies in chunk `j / 64 < n_chunks` at an offset below that chunk's `n_here`. -/
theorem id_in_chunk (nIds cap j : Nat) (hc : nIds ≤ cap) (hj : j < nIds) :
    j / CHUNK < nChunks cap ∧ j = j / CHUNK * CHUNK + j % CHUNK ∧ j % CHUNK < nHere nIds (j / CHUNK) := by
  simp only [nChunks, nHere, CHUNK]; omega

/-- The chunk owning an id is unique: chunk ranges are disjoint. -/
theorem chunk_unique (nIds c j : Nat) (hlo : c * CHUNK ≤ j) (hhi : j < c * CHUNK + nHere nIds c) : c = j / CHUNK := by
  simp only [nHere, CHUNK] at *; omega

-- § partial-result slots

/-- The partial slot of `(kv head, chunk)`. -/
def slotOf (nCh kvh chunk : Nat) : Nat := kvh * nCh + chunk

/-- The partial index of `(slot, local head)`. -/
def partIdx (slot h : Nat) : Nat := slot * G + h

/-- Distinct `(kv head, chunk, local head)` triples write distinct partials. -/
theorem partIdx_injective (nCh k1 c1 h1 k2 c2 h2 : Nat) (hc1 : c1 < nCh) (hc2 : c2 < nCh) (hh1 : h1 < G) (hh2 : h2 < G)
    (he : partIdx (slotOf nCh k1 c1) h1 = partIdx (slotOf nCh k2 c2) h2) : k1 = k2 ∧ c1 = c2 ∧ h1 = h2 := by
  simp only [partIdx, slotOf, G] at *
  have a : h1 = h2 := by omega
  have b : k1 * nCh + c1 = k2 * nCh + c2 := by omega
  subst a
  rcases Nat.lt_trichotomy k1 k2 with h | h | h
  · have : (k1 + 1) * nCh ≤ k2 * nCh := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega, rfl⟩
  · have : (k2 + 1) * nCh ≤ k1 * nCh := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The merge's query head `h` reads exactly the partial that chunk block `(h/12, c)` wrote for local head `h % 12`. -/
theorem mergeHead (h : Nat) : h = h / G * G + h % G ∧ h % G < G := by simp only [G]; omega

/-- The chunk block loads query heads `kvh*12 .. kvh*12 + 11`, the same heads the merge assigns to `kvh`. -/
theorem chunk_heads_match_merge (kvh hl : Nat) (hl12 : hl < G) : (kvh * G + hl) / G = kvh ∧ (kvh * G + hl) % G = hl := by
  simp only [G] at *; omega

-- § thread mapping inside a chunk

/-- A lane's dims are `lane*8 .. lane*8 + 7`; 32 lanes cover the 256 dims exactly once. -/
def load8Dim (lane j : Nat) : Nat := lane * 8 + j

/-- Every dim `< 256` is loaded by exactly one `(lane < 32, j < 8)`. -/
theorem load8_cover (d : Nat) (hd : d < HD) : d / 8 < 32 ∧ d % 8 < 8 ∧ load8Dim (d / 8) (d % 8) = d := by
  simp only [load8Dim, HD] at *; omega

/-- Two loads hit the same dim only from the same lane and offset. -/
theorem load8_injective (l1 j1 l2 j2 : Nat) (hj1 : j1 < 8) (hj2 : j2 < 8) (he : load8Dim l1 j1 = load8Dim l2 j2) :
    l1 = l2 ∧ j1 = j2 := by simp only [load8Dim] at he; omega

/-- The int8 scale index `row*(HD/group) + d/group`. -/
def q8ScaleIdx (group row d : Nat) : Nat := row * (HD / group) + d / group

/-- With `group` a multiple of 8, all 8 values one lane loads share one scale (the kernel reads it once). -/
theorem q8_one_scale_per_load (k row lane j : Nat) (hk : 0 < k) (hj : j < 8) :
    q8ScaleIdx (8 * k) row (lane * 8 + j) = q8ScaleIdx (8 * k) row (lane * 8) := by
  have e : (lane * 8 + j) / (8 * k) = lane * 8 / (8 * k) := by
    rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]; congr 1; omega
  simp only [q8ScaleIdx, e]

/-- Score loop: warp `w` takes cells `w, w+8, …`; the 8 warps cover the 64 cells once. -/
theorem score_cells_cover (c : Nat) (hc : c < CHUNK) : c % WARPS < WARPS ∧ c = c % WARPS + WARPS * (c / WARPS) ∧ c / WARPS < 8 := by
  simp only [CHUNK, WARPS, THREADS] at *; omega

/-- Softmax loop: warp `w` takes heads `w` and `w + 8`; together they cover the 12 heads once. -/
theorem softmax_heads_cover (h : Nat) (hh : h < G) : (h < WARPS ∧ h % WARPS = h) ∨ (WARPS ≤ h ∧ h - WARPS < WARPS) := by
  simp only [G, WARPS, THREADS] at *; omega

/-- Each lane holds cells `lane` and `lane + 32`: the 64 cells of a chunk, once each. -/
theorem lane_pair_cover (c : Nat) (hc : c < CHUNK) : c < 32 ∨ (32 ≤ c ∧ c - 32 < 32) := by
  simp only [CHUNK] at *; omega

/-- The value loop gives thread `t` dim `t`: 256 threads, 256 dims. -/
theorem value_thread_dim (t : Nat) (ht : t < THREADS) : t < HD := by simp only [THREADS, HD] at *; omega

-- § the merge identity

/-- A finite sum over `i < n`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Multiplying a sum by a scale multiplies each term. -/
theorem sumN_mul (f : Nat → Nat) (w n : Nat) : sumN f n * w = sumN (fun i => f i * w) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, Nat.add_mul, ih]

/-- Sums of equal terms are equal. -/
theorem sumN_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- The exponential as a two-argument weight `E a b ≈ e^{a-b}`, with the cocycle law `e^{a-b}·e^{b-c} = e^{a-c}`. -/
structure ExpW where
  E : Int → Int → Nat
  cocycle : ∀ a b c, E a b * E b c = E a c

/-- The chunk's exp-sum `l_c = Σ_i e^{s_i - m_c}`. -/
def chunkL (W : ExpW) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  sumN (fun i => W.E (s c i) (m c)) (n c)

/-- The chunk's value accumulator `acc_c = Σ_i e^{s_i - m_c} v_i`. -/
def chunkAcc (W : ExpW) (s : Nat → Nat → Int) (v : Nat → Nat → Nat) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  sumN (fun i => W.E (s c i) (m c) * v c i) (n c)

/-- Merged sum: `L = Σ_c l_c · e^{m_c - M}` equals the single-pass `Σ_c Σ_i e^{s_i - M}`. -/
theorem merge_sum (W : ExpW) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    sumN (fun c => chunkL W s m n c * W.E (m c) M) C = sumN (fun c => sumN (fun i => W.E (s c i) M) (n c)) C := by
  apply sumN_congr; intro c _
  simp only [chunkL]; rw [sumN_mul]
  apply sumN_congr; intro i _; exact W.cocycle _ _ _

/-- Merged accumulator: `Σ_c acc_c · e^{m_c - M}` equals the single-pass `Σ_c Σ_i e^{s_i - M} v_i`. -/
theorem merge_acc (W : ExpW) (s : Nat → Nat → Int) (v : Nat → Nat → Nat) (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    sumN (fun c => chunkAcc W s v m n c * W.E (m c) M) C =
    sumN (fun c => sumN (fun i => W.E (s c i) M * v c i) (n c)) C := by
  apply sumN_congr; intro c _
  simp only [chunkAcc]; rw [sumN_mul]
  apply sumN_congr; intro i _
  rw [Nat.mul_assoc, Nat.mul_comm (v c i), ← Nat.mul_assoc, W.cocycle]

/-- An empty chunk (`l = 0`, `acc = 0`) contributes nothing, so skipping it (`m == -FLT_MAX`) changes nothing. -/
theorem empty_chunk_contributes_nothing (w : Nat) : 0 * w = 0 := Nat.zero_mul w

/-- The merge's `M` is the max of the chunk maxima. -/
def maxN (m : Nat → Int) : Nat → Int
  | 0 => m 0
  | n + 1 => max (maxN m n) (m n)

/-- Every chunk max is at most `M`, so each rescale `e^{m_c - M}` has a non-positive exponent. -/
theorem chunk_max_le_M (m : Nat → Int) (C c : Nat) (hc : c < C) : m c ≤ maxN m C := by
  induction C with
  | zero => omega
  | succ C ih =>
    simp only [maxN]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with h | h
    · have := ih h; omega
    · subst h; omega

/-- The output is `acc / L` when `L > 0`, and 0 when every chunk was empty. -/
def mergeOut (acc L : Nat) : Nat := if 0 < L then acc / L else 0

/-- With no contributing chunk the merged output is exactly zero. -/
theorem mergeOut_empty (acc : Nat) : mergeOut acc 0 = 0 := by simp [mergeOut]

-- § scratch and batching

/-- `qsa_decode_attn_scratch_floats`. -/
def scratchFloats (cap nHead : Nat) : Nat := nChunks cap * nHead * (HD + 2) + 64

/-- The stride holds the accumulators (`chunks*n_head*HD`) then `m` and `l` (`chunks*n_head` each). -/
theorem scratch_layout_fits (cap nHead : Nat) :
    nChunks cap * nHead * HD + nChunks cap * nHead + nChunks cap * nHead ≤ scratchFloats cap nHead := by
  simp only [scratchFloats]; rw [Nat.mul_add]; omega

/-- Query `z` of a batch reads q from `z * (n_head * HD)`; distinct queries' rows never overlap. -/
def batchQOff (nHead z i : Nat) : Nat := z * (nHead * HD) + i

/-- A batched query's row stays inside its own `n_head * HD` slice. -/
theorem batch_rows_disjoint (nHead z i : Nat) (hi : i < nHead * HD) :
    z * (nHead * HD) ≤ batchQOff nHead z i ∧ batchQOff nHead z i < (z + 1) * (nHead * HD) := by
  simp only [batchQOff]; rw [Nat.add_mul, Nat.one_mul]; omega

end Strata.QsaDecodeAttn

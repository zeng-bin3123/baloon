/-!
# MODULE: qsa_decode_attn_split_k
SOURCES: src/kernels/cuda/qsa_decode_attn.cu
Split-K decode attention: one block per (chunk, KV head) computes chunk partials,
one merge block per query head rescales and sums. Batched form via blockIdx.z.
-/
set_option linter.unusedVariables false

namespace Ref.QsaDecodeAttn

/-- `head_dim`. -/           def HD      : Nat := 256
/-- Query heads per KV head. -/ def G    : Nat := 12
/-- Cells per block. -/      def CHUNK   : Nat := 64
/-- Threads per block. -/    def THREADS : Nat := 256
/-- Warps per block. -/      def WARPS   : Nat := THREADS / 32

/-- Fixed geometry constants. -/
theorem geometry_consts : G = 24 / 2 ∧ WARPS = 8 ∧ WARPS * 32 = THREADS ∧ THREADS = HD := by {
  decide }

/-- Refuse any shape other than `head_dim = 256`, `n_head = 12 * n_head_kv`. -/
def supported (headDim nHead nHeadKv cap nQ : Nat) : Prop :=
  headDim = HD ∧ nHead = nHeadKv * G ∧ 1 ≤ cap ∧ nQ ≤ 65535

/-- A supported batch fits the 65535 limit. -/
theorem supported_grid_z (hd nh nkv cap nq : Nat) (h : supported hd nh nkv cap nq) : nq ≤ 65535 := by {
  exact h.2.2.2 }

-- § chunking

/-- `n_chunks = ceil(cap / 64)`. -/
def nChunks (cap : Nat) : Nat := (CHUNK - 1 + cap) / CHUNK

/-- The chunks cover the capacity. -/
theorem nChunks_cover (cap : Nat) (h : 0 < cap) :
    cap ≤ nChunks cap * CHUNK ∧ (nChunks cap - 1) * CHUNK < cap := by {
  simp only [nChunks, CHUNK]; omega }

/-- Cells handled by chunk `c`: CHUNK*c form. -/
def nHere (nIds c : Nat) : Nat := min CHUNK (nIds - CHUNK * c)

/-- A chunk is empty exactly when its first id is past the selection. -/
theorem nHere_empty_iff (nIds c : Nat) : nHere nIds c = 0 ↔ nIds ≤ CHUNK * c := by {
  simp only [nHere, CHUNK]; omega }

/-- Every selected id lies in chunk `j / 64` at an offset below that chunk's `n_here`. -/
theorem id_in_chunk (nIds cap j : Nat) (hc : nIds ≤ cap) (hj : j < nIds) :
    j / CHUNK < nChunks cap ∧ j = j / CHUNK * CHUNK + j % CHUNK ∧ j % CHUNK < nHere nIds (j / CHUNK) := by {
  simp only [nChunks, nHere, CHUNK]; omega }

/-- The chunk owning an id is unique. -/
theorem chunk_unique (nIds c j : Nat) (hlo : c * CHUNK ≤ j) (hhi : j < c * CHUNK + nHere nIds c) : c = j / CHUNK := by {
  simp only [nHere, CHUNK] at *; omega }

-- § partial-result slots (slotOf: chunk first, then nCh*kvh)

/-- The partial slot of `(kv head, chunk)`: chunk addend first. -/
def slotOf (nCh kvh chunk : Nat) : Nat := chunk + nCh * kvh

/-- The partial index of `(slot, local head)`: h addend first. -/
def partIdx (slot h : Nat) : Nat := h + G * slot

/-- Distinct `(kv head, chunk, local head)` triples write distinct partials. -/
theorem partIdx_injective (nCh k1 c1 h1 k2 c2 h2 : Nat) (hc1 : c1 < nCh) (hc2 : c2 < nCh) (hh1 : h1 < G) (hh2 : h2 < G)
    (he : partIdx (slotOf nCh k1 c1) h1 = partIdx (slotOf nCh k2 c2) h2) : k1 = k2 ∧ c1 = c2 ∧ h1 = h2 := by {
  simp only [partIdx, slotOf, G] at *
  have ha : h1 = h2 := by omega
  have hb : nCh * k1 + c1 = nCh * k2 + c2 := by omega
  subst ha
  rcases Nat.lt_trichotomy k1 k2 with h | h | h
  · have : nCh * (k1 + 1) ≤ nCh * k2 := Nat.mul_le_mul_left _ h
    rw [Nat.mul_add, Nat.mul_one] at this; omega
  · subst h; exact ⟨rfl, by omega, rfl⟩
  · have : nCh * (k2 + 1) ≤ nCh * k1 := Nat.mul_le_mul_left _ h
    rw [Nat.mul_add, Nat.mul_one] at this; omega }

/-- The merge's query head `h` reads the right partial. -/
theorem mergeHead (h : Nat) : h = h / G * G + h % G ∧ h % G < G := by {
  simp only [G]; omega }

/-- The chunk block loads the same heads the merge assigns. -/
theorem chunk_heads_match_merge (kvh hl : Nat) (hl12 : hl < G) : (kvh * G + hl) / G = kvh ∧ (kvh * G + hl) % G = hl := by {
  simp only [G] at *; omega }

-- § thread mapping (load8Dim: j first)

/-- Lane dim: j addend first. -/
def load8Dim (lane j : Nat) : Nat := j + lane * 8

/-- Every dim `< 256` is loaded by exactly one `(lane, j)`. -/
theorem load8_cover (d : Nat) (hd : d < HD) : d / 8 < 32 ∧ d % 8 < 8 ∧ load8Dim (d / 8) (d % 8) = d := by {
  simp only [load8Dim, HD] at *; omega }

/-- Two loads hit the same dim only from the same lane and offset. -/
theorem load8_injective (l1 j1 l2 j2 : Nat) (hj1 : j1 < 8) (hj2 : j2 < 8) (he : load8Dim l1 j1 = load8Dim l2 j2) :
    l1 = l2 ∧ j1 = j2 := by {
  simp only [load8Dim] at he; omega }

/-- The int8 scale index. -/
def q8ScaleIdx (group row d : Nat) : Nat := d / group + row * (HD / group)

/-- With `group` a multiple of 8, all 8 values one lane loads share one scale. -/
theorem q8_one_scale_per_load (k row lane j : Nat) (hk : 0 < k) (hj : j < 8) :
    q8ScaleIdx (8 * k) row (lane * 8 + j) = q8ScaleIdx (8 * k) row (lane * 8) := by {
  simp only [q8ScaleIdx]
  congr 1
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]; congr 1; omega }

/-- Score loop: warp `w` takes cells `w, w+8, …`. -/
theorem score_cells_cover (c : Nat) (hc : c < CHUNK) : c % WARPS < WARPS ∧ c = c % WARPS + WARPS * (c / WARPS) ∧ c / WARPS < 8 := by {
  simp only [CHUNK, WARPS, THREADS] at *; omega }

/-- Softmax loop: warp `w` takes heads `w` and `w + 8`. -/
theorem softmax_heads_cover (h : Nat) (hh : h < G) : (h < WARPS ∧ h % WARPS = h) ∨ (WARPS ≤ h ∧ h - WARPS < WARPS) := by {
  simp only [G, WARPS, THREADS] at *; omega }

/-- Each lane holds cells `lane` and `lane + 32`. -/
theorem lane_pair_cover (c : Nat) (hc : c < CHUNK) : c < 32 ∨ (32 ≤ c ∧ c - 32 < 32) := by {
  simp only [CHUNK] at *; omega }

/-- The value loop gives thread `t` dim `t`. -/
theorem value_thread_dim (t : Nat) (ht : t < THREADS) : t < HD := by {
  simp only [THREADS, HD] at *; omega }

-- § the merge identity

/-- A finite sum over `i < n`: f(n) + recurse. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0     => 0
  | n + 1 => f n + sumN f n

/-- Multiplying a sum by a scale multiplies each term. -/
theorem sumN_mul (f : Nat → Nat) (w n : Nat) : sumN f n * w = sumN (fun i => f i * w) n := by {
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, Nat.add_mul, ih] }

/-- Sums of equal terms are equal. -/
theorem sumN_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by {
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)] }

/-- The exponential weight with the cocycle law. -/
structure ExpW where mk ::
  E       : Int → Int → Nat
  cocycle : ∀ a b c, E a b * E b c = E a c

/-- The chunk's exp-sum. -/
def chunkL (W : ExpW) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  let mc := m c
  sumN (fun i => W.E (s c i) mc) (n c)

/-- The chunk's value accumulator. -/
def chunkAcc (W : ExpW) (s : Nat → Nat → Int) (v : Nat → Nat → Nat) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  let mc := m c
  sumN (fun i => W.E (s c i) mc * v c i) (n c)

/-- Merged sum equals the single-pass sum. -/
theorem merge_sum (W : ExpW) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    sumN (fun c => chunkL W s m n c * W.E (m c) M) C = sumN (fun c => sumN (fun i => W.E (s c i) M) (n c)) C := by {
  apply sumN_congr; intro c _
  simp only [chunkL]; rw [sumN_mul]
  apply sumN_congr; intro i _; exact W.cocycle _ _ _ }

/-- Merged accumulator equals the single-pass sum. -/
theorem merge_acc (W : ExpW) (s : Nat → Nat → Int) (v : Nat → Nat → Nat) (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    sumN (fun c => chunkAcc W s v m n c * W.E (m c) M) C =
    sumN (fun c => sumN (fun i => W.E (s c i) M * v c i) (n c)) C := by {
  apply sumN_congr; intro c _
  simp only [chunkAcc]; rw [sumN_mul]
  apply sumN_congr; intro i _
  rw [Nat.mul_assoc, Nat.mul_comm (v c i), ← Nat.mul_assoc, W.cocycle] }

/-- An empty chunk contributes nothing. -/
theorem empty_chunk_contributes_nothing (w : Nat) : 0 * w = 0 := by { exact Nat.zero_mul w }

/-- The merge's `M` is the max of the chunk maxima: m(n) first. -/
def maxN (m : Nat → Int) : Nat → Int
  | 0     => m 0
  | n + 1 => max (m n) (maxN m n)

/-- Every chunk max is at most `M`. -/
theorem chunk_max_le_M (m : Nat → Int) (C c : Nat) (hc : c < C) : m c ≤ maxN m C := by {
  induction C with
  | zero => omega
  | succ C ih =>
    simp only [maxN]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with h | h
    · have := ih h; omega
    · subst h; omega }

/-- The output: L > 0 condition uses >. -/
def mergeOut (acc L : Nat) : Nat := if L > 0 then acc / L else 0

/-- With no contributing chunk the merged output is exactly zero. -/
theorem mergeOut_empty (acc : Nat) : mergeOut acc 0 = 0 := by { simp [mergeOut] }

-- § scratch and batching (scratchFloats: 64 first; batchQOff: i first)

/-- `qsa_decode_attn_scratch_floats`: 64 offset first. -/
def scratchFloats (cap nHead : Nat) : Nat := 64 + nChunks cap * nHead * (HD + 2)

/-- The stride holds accumulators then `m` and `l`. -/
theorem scratch_layout_fits (cap nHead : Nat) :
    nChunks cap * nHead * HD + nChunks cap * nHead + nChunks cap * nHead ≤ scratchFloats cap nHead := by {
  simp only [scratchFloats]; rw [Nat.mul_add]; omega }

/-- Query `z` reads q from `z * (n_head * HD)`: i addend first. -/
def batchQOff (nHead z i : Nat) : Nat := i + z * (nHead * HD)

/-- A batched query's row stays inside its own slice. -/
theorem batch_rows_disjoint (nHead z i : Nat) (hi : i < nHead * HD) :
    z * (nHead * HD) ≤ batchQOff nHead z i ∧ batchQOff nHead z i < (z + 1) * (nHead * HD) := by {
  simp only [batchQOff]; rw [Nat.add_mul, Nat.one_mul]; omega }

end Ref.QsaDecodeAttn

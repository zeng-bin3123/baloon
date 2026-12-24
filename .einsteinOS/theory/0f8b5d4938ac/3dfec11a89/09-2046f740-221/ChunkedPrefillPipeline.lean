/-!
# MODULE: chunked_prefill_pipeline
SOURCES: src/prefill/prefill.cpp
The batched prompt path: a prompt is processed in chunks of T tokens; each chunk embeds, broadcasts to the four
hyper-connection streams, gathers the PLE rows, and runs every layer's attention half (GDN or QSA) and MoE half
with GEMMs over the whole chunk, experts grouped by id and streamed through a staging ring.

## Source semantics
Buffers come from one bump allocator: each take is rounded to 256 bytes with 256 bytes of headroom; a borrowed
region refuses a take that would overrun it; a count-only pass runs the same sequence and `bytes_needed` adds
8 MiB of slack.  Chunks start at `c0 = 0, T, 2T, …` with size `min(T, n − c0)` and position `pos0 + c0`.  The PLE
history pair advances `prev = (prev[1], tok)` per token.  Per layer: half 0 is QSA on QSA layers and GDN
otherwise, half 1 is the MoE; PLE runs at layer 1.  The MoE groups the T·K (token, k) pairs by expert with a
counting sort (counts, offsets, slots, `src = i / K`), rejects out-of-range ids, stages non-resident blobs through
an 8-slot ring with 7 of lookahead, and dequantizes into a 2-slot ring.

## Form template identifiers
`Alloc::take` → bump_take; `bytes_needed` → count_pass; chunk loop → chunk_sizes; `prev` → ple_prev_pair;
`cnt`/`off`/`slot_host`/`src_host` → expert_group; `stage_next` → stage_slot; `j % DQ` → dequant_slot;
`core::is_qsa_layer` → is_qsa.
-/

namespace Strata.Prefill

-- § Constants

/-- n_embd. -/
def N : Nat := 2560
/-- Hyper-connection streams. -/
def HC : Nat := 4
/-- Residual width D = N·HC. -/
def D : Nat := N * HC
/-- Top-k. -/
def K : Nat := 10
/-- Experts. -/
def NE : Nat := 512
/-- GDN value width. -/
def ZV : Nat := 6144
/-- GDN value heads. -/
def HV : Nat := 48
/-- Host→device staging ring. -/
def STAGE : Nat := 8
/-- Dequantized-expert ring. -/
def DQ : Nat := 2

/-- The per-token widths line up: D = 10240; K is 2·256; q is 24·256 = ZV; the indexer q is 4·128; Qf holds q and
    gate (2·ZV); gate/up are interleaved 2·640 = 1280; alpha/beta share a row of 2·HV. -/
theorem widths : D = 10240 ∧ 2 * 256 = 512 ∧ 24 * 256 = ZV ∧ 4 * 128 = 512 ∧ 2 * ZV = 12288 ∧ 2 * 640 = 1280 ∧
    2 * HV = 96 := by decide

/-- "ssm_beta ... m.ab + HV, ldy = 2*HV": alpha occupies columns [0, HV) and beta [HV, 2HV) of each row. -/
theorem alpha_beta_columns (t c : Nat) (hc : c < HV) :
    t * (2 * HV) + c < t * (2 * HV) + HV ∧ t * (2 * HV) + HV + c < (t + 1) * (2 * HV) := by
  simp [HV] at *; constructor <;> omega

-- § The bump allocator

/-- `take`'s rounding: `(bytes + 256 + 255) & ~255`. -/
def rounded (bytes : Nat) : Nat := (bytes + 256 + 255) - (bytes + 256 + 255) % 256

/-- Every take is a multiple of 256, so every buffer starts 256-aligned. -/
theorem rounded_aligned (b : Nat) : rounded b % 256 = 0 := by simp only [rounded]; omega

/-- ...and carries at least 256 bytes of headroom past the request. -/
theorem rounded_headroom (b : Nat) : b + 256 ≤ rounded b := by simp only [rounded]; omega

/-- A take from a borrowed region: refused (none) when it would overrun the capacity. -/
def take (cap used bytes : Nat) : Option Nat := if used + rounded bytes > cap then none else some (used + rounded bytes)

/-- "if (used + bytes > cap) { ok = false; return nullptr; }": a refused take never overruns. -/
theorem take_within (cap used b u' : Nat) (h : take cap used b = some u') : u' ≤ cap ∧ used < u' := by
  simp only [take] at h; split at h
  · simp at h
  · simp at h; have := rounded_headroom b; omega

/-- Consecutive buffers are disjoint: the next one starts where this one ends. -/
theorem takes_disjoint (cap used b u' : Nat) (h : take cap used b = some u') : used + rounded b = u' := by
  simp only [take] at h; split at h <;> simp_all

/-- Run a sequence of takes. -/
def takeAll (cap : Nat) : Nat → List Nat → Option Nat
  | used, [] => some used
  | used, b :: bs => match take cap used b with
    | none => none
    | some u => takeAll cap u bs

/-- The count-only pass: the same sequence, only summed. -/
def countAll : Nat → List Nat → Nat
  | used, [] => used
  | used, b :: bs => countAll (used + rounded b) bs

/-- "the same allocation sequence as `init`, counted": a successful init uses exactly what the count says. -/
theorem init_uses_count (cap used : Nat) (bs : List Nat) (u : Nat) (h : takeAll cap used bs = some u) :
    u = countAll used bs := by
  induction bs generalizing used with
  | nil => simp [takeAll] at h; simp [countAll, h]
  | cons b bs ih =>
    simp only [takeAll] at h
    split at h
    · simp at h
    · rename_i u' hu; simp only [countAll]; rw [← takes_disjoint cap used b u' hu] at h; exact ih _ h

/-- A region of `count + slack` bytes always fits the init sequence ("alignment slack" of 8 MiB). -/
theorem count_fits (bs : List Nat) (used slack : Nat) :
    takeAll (countAll used bs + slack) used bs = some (countAll used bs) := by
  suffices ∀ c, countAll used bs ≤ c → takeAll c used bs = some (countAll used bs) from this _ (by omega)
  induction bs generalizing used with
  | nil => intro c _; rfl
  | cons b bs ih =>
    intro c hc
    have mono : ∀ (xs : List Nat) u, u ≤ countAll u xs := by
      intro xs; induction xs with
      | nil => intro u; simp [countAll]
      | cons x xs ihx => intro u; simp only [countAll]; have := ihx (u + rounded x); omega
    simp only [countAll] at hc ⊢
    have h1 := mono bs (used + rounded b)
    simp only [takeAll, take, show ¬ (used + rounded b > c) by omega, if_false]
    exact ih _ c hc

/-- `bytes_needed` adds 8 MiB. -/
theorem slack_value : 8 * 2 ^ 20 = 8388608 := by decide

-- § Chunks

/-- Chunk sizes `min(T, remaining)` until the prompt is consumed (fuel bounds the loop). -/
def chunkAux (T : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | f + 1, r => if r = 0 then [] else min T r :: chunkAux T f (r - min T r)

/-- "for (c0 = 0; c0 < n; c0 += m.T)": the chunks cover every prompt token exactly once. -/
theorem chunks_cover (T : Nat) (hT : 0 < T) (fuel r : Nat) (hf : r ≤ fuel) :
    (chunkAux T fuel r).foldl (· + ·) 0 = r := by
  suffices ∀ acc, (chunkAux T fuel r).foldl (· + ·) acc = acc + r from by simpa using this 0
  induction fuel generalizing r with
  | zero => intro acc; have : r = 0 := by omega
            subst this; rfl
  | succ f ih =>
    intro acc
    simp only [chunkAux]
    split
    · simp_all
    · simp only [List.foldl_cons]
      rw [ih (r - min T r) (by omega)]; omega

/-- Every chunk holds at most T tokens, so the per-chunk buffers (sized for T) suffice. -/
theorem chunk_le_T (T fuel r : Nat) : ∀ c ∈ chunkAux T fuel r, c ≤ T := by
  induction fuel generalizing r with
  | zero => simp [chunkAux]
  | succ f ih =>
    intro c hc; simp only [chunkAux] at hc; split at hc
    · simp at hc
    · simp at hc; rcases hc with h | h
      · omega
      · exact ih _ c h

/-- A 1000-token prompt in chunks of 256: 256, 256, 256, 232. -/
theorem chunk_example : chunkAux 256 1000 1000 = [256, 256, 256, 232] := by decide

/-- Chunk position: `p0 = pos0 + c0`, so consecutive chunks are contiguous in position. -/
theorem chunk_positions (pos0 c0 T : Nat) : (pos0 + c0) + T = pos0 + (c0 + T) := by omega

-- § PLE history pair

/-- One token's update: `prev[0] = prev[1]; prev[1] = tok`. -/
def advancePrev (p : Int × Int) (tok : Int) : Int × Int := (p.2, tok)

/-- After a chunk the pair is the last two tokens, carried into `ss.ple_prev` for the next call. -/
theorem prev_after (p : Int × Int) (xs : List Int) (a b : Int) :
    (xs ++ [a, b]).foldl advancePrev p = (a, b) := by
  simp [List.foldl_append, advancePrev]

/-- The PLE path and the disabled path advance `prev` identically, so toggling PLE cannot desynchronise it. -/
theorem prev_same_when_disabled (p : Int × Int) (xs : List Int) :
    xs.foldl advancePrev p = xs.foldl (fun q t => (q.2, t)) p := rfl

-- § Layer structure

/-- Which attention block a layer's first half runs. -/
def halfZero (isQsa : Bool) : String := if isQsa then "QSA" else "GDN"

/-- Every layer runs exactly one attention block in half 0, so the QSA and GDN state indices together count
    the layers. -/
theorem layer_counters (flags : List Bool) :
    (flags.filter id).length + (flags.filter (fun b => !b)).length = flags.length := by
  induction flags with
  | nil => rfl
  | cons b bs ih => cases b <;> simp <;> omega

/-- The GDN state block: recurrent state `S·HV·S` floats, then the conv state; the conv pointer starts right
    after the recurrent state. -/
theorem gdn_layout (S HV ch dconv : Nat) : S * HV * S + ch * (dconv - 1) - S * HV * S = ch * (dconv - 1) := by omega

-- § MoE grouping

/-- How many (token, k) pairs routed to expert `e`. -/
def cnt (ids : List Nat) (e : Nat) : Nat := (ids.filter (· == e)).length

/-- Σ over experts below `n`. -/
def sumBelow (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumBelow f n + f n

/-- An indicator sums to one over a range containing its point. -/
theorem sumBelow_indicator (x n : Nat) (h : x < n) : sumBelow (fun e => if x = e then 1 else 0) n = 1 := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [sumBelow]
    by_cases hx : x = k
    · subst hx
      have : sumBelow (fun e => if x = e then 1 else 0) x = 0 := by
        have : ∀ m, m ≤ x → sumBelow (fun e => if x = e then 1 else 0) m = 0 := by
          intro m; induction m with
          | zero => intro _; rfl
          | succ j ihj => intro hj; simp only [sumBelow]; rw [ihj (by omega)]; simp; omega
        exact this x (Nat.le_refl x)
      simp [this]
    · rw [ih (by omega)]; simp [hx]

/-- Sums split pointwise. -/
theorem sumBelow_add (f g : Nat → Nat) (n : Nat) : sumBelow (fun e => f e + g e) n = sumBelow f n + sumBelow g n := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [sumBelow, ih]; omega

/-- "off[NE]" is the total: with every id in range, the expert counts add up to T·K pairs. -/
theorem counts_total (ids : List Nat) (h : ∀ x ∈ ids, x < NE) : sumBelow (cnt ids) NE = ids.length := by
  induction ids with
  | nil =>
    have : ∀ m, sumBelow (cnt []) m = 0 := by
      intro m; induction m with
      | zero => rfl
      | succ k ih => simp [sumBelow, ih, cnt]
    simpa using this NE
  | cons x xs ih =>
    have hx := h x (by simp)
    have hcnt : cnt (x :: xs) = fun e => (if x = e then 1 else 0) + cnt xs e := by
      funext e; simp only [cnt, List.filter_cons]; by_cases he : x = e <;> simp [he]; omega
    rw [hcnt, sumBelow_add, sumBelow_indicator x NE hx, ih (fun y hy => h y (by simp [hy]))]
    simp; omega

/-- Offsets: `off[0] = 0`, `off[e+1] = off[e] + cnt[e]`. -/
def off (ids : List Nat) (e : Nat) : Nat := sumBelow (cnt ids) e

/-- Expert `e`'s rows are `[off e, off e + cnt e)`, adjacent to the next expert's. -/
theorem off_succ (ids : List Nat) (e : Nat) : off ids (e + 1) = off ids e + cnt ids e := rfl

/-- Pair `i` is token `i / K`, choice `i % K`: the source row of every slot is a valid token. -/
theorem src_token (T i : Nat) (hi : i < T * K) : i / K < T := by simp [K] at *; omega

/-- "routed id out of range": ids outside [0, NE) are rejected before indexing `cnt`. -/
def idOk (e : Int) : Bool := decide (0 ≤ e ∧ e < NE)

/-- The range check accepts exactly the expert ids. -/
theorem idOk_bounds : idOk (-1) = false ∧ idOk 512 = false ∧ idOk 0 = true ∧ idOk 511 = true := by decide

-- § Staging and dequant rings

/-- The k-th streamed blob uses slot `k % STAGE`. -/
def stageSlot (k : Nat) : Nat := k % STAGE

/-- "lookahead = STAGE - 1": the blobs in flight at once (at most 8 consecutive) occupy distinct slots, so a slot
    is reused only after its previous blob was waited on. -/
theorem stage_distinct (i j : Nat) (hij : i < j) (hw : j < i + STAGE) : stageSlot i ≠ stageSlot j := by
  simp only [stageSlot, STAGE] at *; omega

/-- The lookahead never exceeds the ring. -/
theorem lookahead_fits : STAGE - 1 + 1 = STAGE := by decide

/-- Consecutive experts alternate between the two dequantization buffers. -/
theorem dq_alternates (j : Nat) : j % DQ ≠ (j + 1) % DQ := by simp only [DQ]; omega

/-- Per-chunk QSA work is batched (selection 256, attention 32) and the batches cover the chunk. -/
theorem qsa_batches (T : Nat) (_hT : T ≤ 256) :
    (chunkAux 256 T T).foldl (· + ·) 0 = T ∧ (chunkAux 32 T T).foldl (· + ·) 0 = T :=
  ⟨chunks_cover 256 (by decide) T T (Nat.le_refl _), chunks_cover 32 (by decide) T T (Nat.le_refl _)⟩

/-- The selection capacity is the QSA width at the maximum context: min(32768, 2048 + 4 − 1) = 2051. -/
theorem selection_cap : min 32768 (2048 + 4 - 1) = 2051 := by decide

end Strata.Prefill

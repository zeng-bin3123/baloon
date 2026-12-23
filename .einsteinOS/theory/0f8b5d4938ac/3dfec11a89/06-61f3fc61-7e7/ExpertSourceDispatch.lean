/-!
# MODULE: expert_source_dispatch
SOURCES: src/core/expert_source.cpp
The expert sources (a memory-mapped `experts.bin`, or a pinned resident arena loaded from it or straight from a
GGUF) and the dispatch adapter that splits each layer's routed experts between the CPU pool, VRAM-resident hits
and PCIe reads, then recombines them.

## Source semantics
- `blob(layer, expert)` refuses negative axes, `expert >= n_expert` (checked separately, because the flat index of
  `(0, 512)` equals that of `(1, 0)`), and a flat index past the end; blob `i` is at `i * BLOB`.
- `FileExpertSource::open` requires the file size to equal `layers * experts * BLOB` exactly.
- Single-token dispatch refuses `n_embd != 2560`, a native pack, and an out-of-range id; a hit's output row is
  zeroed and gets no job; every miss gets one job whose slot is its output index; `njobs + hits = k`.
- Multi-token dispatch: `1 <= n_tok <= MAXT`; duplicate ids collapse to the first occurrence; the GPU takes the
  resident experts and the last `(nmiss * pcie_num) >> 8` misses; entry `i` belongs to token `i / k`.
- `expert_hit_run` Launch decides once per layer: resident -> hit, admitted+filled -> hit, refused -> miss;
  Combine adds `hit_out` only when a launch is pending and clears the flag.
- GGUF load: per expert the gate, up and down slices land at `0`, `up_off`, `down_off` of its blob, read 16 experts
  per chunk.
- Arena: one blob longer than the file; `pinned(l,e)` iff the whole blob lies inside the registered bytes.

## Form template identifiers
FileExpertSource/ArenaExpertSource -> ExpertSource; blob -> blobIndex; expert_pool_dispatch -> dispatchSingle;
expert_pool_dispatch_multi -> dispatchMulti; first_of -> firstOf; pcie_num -> pcieShare; expert_hit_run -> hitRun;
load_experts_gguf -> ggufScatter
-/

namespace Strata.ExpertSource

-- § blob addressing

def BLOB : Nat := 1382400
def H : Nat := 2560

/-- The flat blob index, or none when an axis is out of range. -/
def blobIndex (nExpert blobs layer expert : Nat) : Option Nat :=
  if expert ≥ nExpert then none
  else if layer * nExpert + expert ≥ blobs then none
  else some (layer * nExpert + expert)

/-- The expert axis is validated on its own: `(0, 512)` is refused even though its flat index is in range. -/
theorem expert_axis_checked : blobIndex 512 (48 * 512) 0 512 = none := by decide

/-- ... and that flat index is exactly `(1, 0)`'s, which IS a valid blob - the aliasing the separate check stops. -/
theorem flat_alias : blobIndex 512 (48 * 512) 1 0 = some 512 := by decide

/-- A returned blob index is in range and decodes back to the same (layer, expert). -/
theorem blobIndex_sound (ne bl l e i : Nat) (h : blobIndex ne bl l e = some i) :
    i < bl ∧ i / ne = l ∧ i % ne = e := by
  unfold blobIndex at h
  split at h; · cases h
  split at h; · cases h
  cases h
  rename_i h1 h2
  refine ⟨by omega, ?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega)]; rw [Nat.div_eq_of_lt (by omega)]; simp
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right]; exact Nat.mod_eq_of_lt (by omega)

/-- Byte offset of blob `i` in the mapping. -/
def blobOffset (i : Nat) : Nat := i * BLOB

/-- Every valid blob lies wholly inside the file of `blobs * BLOB` bytes. -/
theorem blob_in_file (bl i : Nat) (h : i < bl) : blobOffset i + BLOB ≤ bl * BLOB := by
  unfold blobOffset; have : (i + 1) * BLOB ≤ bl * BLOB := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

/-- The file must be exactly `layers * experts * BLOB` bytes: a different size names a different pack. -/
def sizeOk (fileSize layers experts : Nat) : Bool := fileSize == layers * experts * BLOB

theorem sizeOk_iff (f l e : Nat) : sizeOk f l e = true ↔ f = l * e * BLOB := by simp [sizeOk]

-- § single-token dispatch

inductive Fail | width | native | idRange | noBlob deriving DecidableEq

/-- The guards of `expert_pool_dispatch`, in the source's order. -/
def guard (nEmbd : Nat) (native : Bool) (ids : List Nat) (nExpert : Nat) : Option Fail :=
  if nEmbd ≠ H then some .width
  else if native then some .native
  else if ids.any (fun e => decide (e ≥ nExpert)) then some .idRange
  else none

/-- The expert kernel is compiled for 2560 wide activations; any other width is refused, never walked. -/
theorem guard_width (n : Nat) (nat : Bool) (ids : List Nat) (ne : Nat) (h : n ≠ H) :
    guard n nat ids ne = some .width := by simp [guard, h]

/-- A native (IQ) pack is refused by the single-token path. -/
theorem guard_native (ids : List Nat) (ne : Nat) : guard H true ids ne = some .native := by simp [guard]

/-- An accepted call has every routed id in range. -/
theorem guard_ok_ids (n : Nat) (nat : Bool) (ids : List Nat) (ne : Nat) (h : guard n nat ids ne = none) :
    ∀ e ∈ ids, e < ne := by
  unfold guard at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  rename_i h3; simp at h3; intro e he; have := h3 e he; omega

/-- The job slots from output index `i` on: one per miss, carrying its output index (`j.slot = i`). -/
def jobSlotsFrom : Nat → List Bool → List Nat
  | _, [] => []
  | i, b :: bs => if b then jobSlotsFrom (i + 1) bs else i :: jobSlotsFrom (i + 1) bs

/-- The job slots of one layer: the output indices of the misses, in routing order. -/
def jobSlots (hit : List Bool) : List Nat := jobSlotsFrom 0 hit

/-- Number of hits. -/
def nHits (hit : List Bool) : Nat := (hit.filter id).length

theorem jobsFrom_count (i : Nat) (hit : List Bool) :
    (jobSlotsFrom i hit).length + nHits hit = hit.length := by
  induction hit generalizing i with
  | nil => rfl
  | cons b bs ih =>
    have := ih (i + 1)
    cases b <;> simp [jobSlotsFrom, nHits, List.filter_cons] at * <;> omega

/-- `njobs` and the hit count partition the `k` routed experts: each miss is one job, each hit none. -/
theorem jobs_plus_hits (hit : List Bool) : (jobSlots hit).length + nHits hit = hit.length :=
  jobsFrom_count 0 hit

theorem jobsFrom_range (i : Nat) (hit : List Bool) : ∀ s ∈ jobSlotsFrom i hit, i ≤ s ∧ s < i + hit.length := by
  induction hit generalizing i with
  | nil => simp [jobSlotsFrom]
  | cons b bs ih =>
    intro s hs
    cases b <;> simp [jobSlotsFrom] at hs
    · rcases hs with rfl | hs
      · simp
      · have := ih (i + 1) s hs; simp; omega
    · have := ih (i + 1) s hs; simp; omega

/-- Every job's slot is a valid output index (so `j.out = out + slot * n_embd` is one of the k rows). -/
theorem job_slot_lt (hit : List Bool) : ∀ s ∈ jobSlots hit, s < hit.length := by
  intro s hs; have := jobsFrom_range 0 hit s hs; omega

theorem jobsFrom_not_hit (i : Nat) (hit : List Bool) : ∀ s ∈ jobSlotsFrom i hit, hit[s - i]? = some false := by
  induction hit generalizing i with
  | nil => simp [jobSlotsFrom]
  | cons b bs ih =>
    intro s hs
    cases b <;> simp [jobSlotsFrom] at hs
    · rcases hs with rfl | hs
      · simp
      · have h1 := ih (i + 1) s hs; have h2 := jobsFrom_range (i + 1) bs s hs
        have : s - i = (s - (i + 1)) + 1 := by omega
        rw [this]; simpa using h1
    · have h1 := ih (i + 1) s hs; have h2 := jobsFrom_range (i + 1) bs s hs
      have : s - i = (s - (i + 1)) + 1 := by omega
      rw [this]; simpa using h1

/-- A job slot is never a hit's row: the pool does not touch rows the GPU owns (those are zeroed instead). -/
theorem job_slot_not_hit (hit : List Bool) : ∀ s ∈ jobSlots hit, hit[s]? = some false := by
  intro s hs; simpa using jobsFrom_not_hit 0 hit s hs

theorem jobsFrom_sorted (i : Nat) (hit : List Bool) : (jobSlotsFrom i hit).Pairwise (· < ·) := by
  induction hit generalizing i with
  | nil => simp [jobSlotsFrom]
  | cons b bs ih =>
    cases b <;> simp [jobSlotsFrom]
    · refine ⟨fun s hs => ?_, ih (i + 1)⟩
      have := jobsFrom_range (i + 1) bs s hs; omega
    · exact ih (i + 1)

/-- Distinct jobs write distinct rows: no row gets two experts summed into it. -/
theorem job_slots_nodup (hit : List Bool) : (jobSlots hit).Nodup :=
  (jobsFrom_sorted 0 hit).imp (fun h => Nat.ne_of_lt h)

theorem jobsFrom_replicate (i n : Nat) : jobSlotsFrom i (List.replicate n false) = List.range' i n := by
  induction n generalizing i with
  | zero => rfl
  | succ m ih => simp [List.replicate_succ, jobSlotsFrom, List.range'_succ, ih]

/-- With no hits, the job array and the output index coincide (`njobs` equals `i`). -/
theorem no_hits_identity (n : Nat) : jobSlots (List.replicate n false) = List.range n := by
  rw [jobSlots, jobsFrom_replicate, List.range_eq_range']

/-- The weight a job carries is the diagnostic constant 1, never the router weight (`moe_combine` applies that). -/
def jobWeight (_routerWeight : Nat) : Nat := 1
theorem job_weight_const (a b : Nat) : jobWeight a = jobWeight b := rfl

-- § multi-token dispatch

def MAXT : Nat := 8

/-- A verify window must hold between 1 and MAXT tokens. -/
def windowOk (nTok : Nat) : Bool := 1 ≤ nTok && nTok ≤ MAXT
theorem window_zero_refused : windowOk 0 = false := rfl
theorem window_over_refused (n : Nat) (h : MAXT < n) : windowOk n = false := by
  simp [windowOk]; omega

/-- `first_of[i]`: the first index `j ≤ i` with the same id. -/
def firstOf (ids : List Nat) (i : Nat) : Nat :=
  ((List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?)).getD i

theorem firstOf_le (ids : List Nat) (i : Nat) : firstOf ids i ≤ i := by
  unfold firstOf
  cases h : (List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?) with
  | none => simp
  | some j => have := List.mem_of_find?_eq_some h; simp at this; simp; omega

/-- A duplicate collapses to an entry with the same expert id, so one job serves all of its tokens. -/
theorem firstOf_same_id (ids : List Nat) (i : Nat) : ids[firstOf ids i]? = ids[i]? := by
  unfold firstOf
  cases h : (List.range (i + 1)).find? (fun j => ids[j]? == ids[i]?) with
  | none => simp
  | some j => have := List.find?_some h; simp at this; simpa using this

/-- An entry is its own first occurrence when nothing before it shares its id (e.g. index 0). -/
theorem firstOf_zero (ids : List Nat) : firstOf ids 0 = 0 := by
  have := firstOf_le ids 0; omega

/-- The PCIe share of the misses: `(nmiss * pcie_num) >> 8`, `pcie_num` in 256ths. -/
def pcieShare (nmiss pcieNum : Nat) : Nat := (nmiss * pcieNum) >>> 8

/-- The GPU never takes more misses than there are, for `pcie_num ≤ 256`. -/
theorem pcie_le_miss (m p : Nat) (h : p ≤ 256) : pcieShare m p ≤ m := by
  simp [pcieShare, Nat.shiftRight_eq_div_pow]
  have : m * p ≤ m * 256 := Nat.mul_le_mul_left _ h
  omega

/-- `pcie_num = 0` keeps every miss on the CPU. -/
theorem pcie_zero (m : Nat) : pcieShare m 0 = 0 := by simp [pcieShare]

/-- The misses that go to PCIe are the last `m`: rank `r` is fetched iff `r ≥ nmiss - m`. -/
def fetched (nmiss m r : Nat) : Bool := decide (nmiss - m ≤ r)

/-- Exactly `m` of the `nmiss` miss ranks are fetched (before the staging cap applies). -/
theorem fetched_count (nmiss m : Nat) (h : m ≤ nmiss) :
    ((List.range nmiss).filter (fetched nmiss m)).length = m := by
  induction nmiss generalizing m with
  | zero => simp at h; subst h; rfl
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    cases m with
    | zero =>
      have : (List.range n).filter (fetched (n + 1) 0) = [] := by
        apply List.filter_eq_nil_iff.mpr; intro x hx; simp at hx; simp [fetched]; omega
      simp [this, fetched]
    | succ m' =>
      have e : (List.range n).filter (fetched (n + 1) (m' + 1)) = (List.range n).filter (fetched n m') := by
        apply List.filter_congr; intro x _; simp [fetched]
      rw [e, ih m' (by omega)]; simp [fetched]

/-- Entry `i` of an `n_tok x k` window belongs to token `i / k`, which is a real token. -/
theorem entry_token (i k nTok : Nat) (h : i < nTok * k) : i / k < nTok := by
  have hk : 0 < k := by
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · simp at h
    · exact hk
  exact (Nat.div_lt_iff_lt_mul hk).mpr h

/-- Entry kinds: -1 CPU, 0 VRAM, 1 PCIe. -/
inductive Kind | cpu | vram | pcie deriving DecidableEq

/-- A GPU-owned entry (VRAM or PCIe) has its CPU row zeroed and is not counted as a CPU job. -/
def cpuJob : Kind → Bool | .cpu => true | _ => false
theorem gpu_entries_no_job : cpuJob .vram = false ∧ cpuJob .pcie = false := ⟨rfl, rfl⟩

/-- The stage times accumulate: plan + actq + jobs + run equals the whole dispatch interval. -/
theorem stage_sum (c0 c1 c2 c3 c4 : Nat) (h : c0 ≤ c1 ∧ c1 ≤ c2 ∧ c2 ≤ c3 ∧ c3 ≤ c4) :
    (c1 - c0) + (c2 - c1) + (c3 - c2) + (c4 - c3) = c4 - c0 := by omega

-- § hit decision (Launch / Combine)

inductive Res | resident | admitted | refused deriving DecidableEq

/-- Launch: resident and newly admitted experts become GPU hits; a refused admission stays a CPU miss. -/
def isHit : Res → Bool | .refused => false | _ => true

theorem refused_is_miss : isHit .refused = false := rfl
theorem admitted_is_hit : isHit .admitted = true := rfl

/-- The hit list never holds more entries than routed experts. -/
theorem hits_le_k (rs : List Res) : (rs.filter isHit).length ≤ rs.length := List.length_filter_le _ _

/-- Combine adds `hit_out` only when a Launch left work pending, and always clears the flag. -/
def combine (pending : Bool) : Bool × Bool := (pending, false)
theorem combine_clears (p : Bool) : (combine p).2 = false := rfl
theorem combine_only_pending : (combine false).1 = false := rfl

/-- Launch resets `decided` and `hit_pending` first, so a stale decision is never consumed. -/
def launchReset (_decided _pending : Bool) : Bool × Bool := (false, false)
theorem launch_resets (a b : Bool) : launchReset a b = (false, false) := rfl

-- § GGUF scatter into blobs

/-- Bytes of the gate, up and down slices of one expert, given the blob layout offsets. -/
def per (upOff downOff blob : Nat) : List Nat := [upOff, upOff, blob - downOff]
/-- Where each slice lands inside the blob. -/
def at3 (upOff downOff : Nat) : List Nat := [0, upOff, downOff]

/-- With the canonical layout (`down_off = 2 * up_off ≤ blob`) the three slices tile the blob exactly. -/
theorem slices_tile (u b : Nat) (h : 2 * u ≤ b) :
    (at3 u (2 * u))[0]! + (per u (2 * u) b)[0]! = (at3 u (2 * u))[1]! ∧
    (at3 u (2 * u))[1]! + (per u (2 * u) b)[1]! = (at3 u (2 * u))[2]! ∧
    (at3 u (2 * u))[2]! + (per u (2 * u) b)[2]! = b := by
  simp [at3, per]; omega

/-- A 16-expert chunk read at `done` holds experts `done / per + k` for `k < n / per`. -/
theorem chunk_expert (done p kk : Nat) (hp : 0 < p) :
    (done + kk * p) / p = done / p + kk := by
  rw [Nat.add_mul_div_right _ _ hp]

/-- The chunk is 16 experts. -/
def chunk (p : Nat) : Nat := p * 16
theorem chunk_experts (p : Nat) (hp : 0 < p) : chunk p / p = 16 := by
  unfold chunk; rw [Nat.mul_comm]; exact Nat.mul_div_cancel _ hp

-- § resident arena

/-- The arena is one (largest) blob longer than the file, so a whole-slot copy may start at any expert. -/
def arenaSize (total maxBlob : Nat) : Nat := total + maxBlob

theorem arena_slack (total maxBlob off : Nat) (h : off ≤ total) : off + maxBlob ≤ arenaSize total maxBlob := by
  unfold arenaSize; omega

/-- `pinned(l, e)`: the whole blob lies inside the registered bytes. -/
def pinned (off bytes registered : Nat) : Bool := decide (off + bytes ≤ registered)

theorem pinned_sound (o b r : Nat) (h : pinned o b r = true) : o + b ≤ r := by simpa [pinned] using h

/-- A device alias inside a per-layer registration slice is `expert * blob_bytes` from the slice start. -/
def sliceAlias (sliceBase expert blobBytes : Nat) : Nat := sliceBase + expert * blobBytes
theorem alias_disjoint (s e₁ e₂ b : Nat) (h : e₁ < e₂) : sliceAlias s e₁ b + b ≤ sliceAlias s e₂ b := by
  unfold sliceAlias; have : (e₁ + 1) * b ≤ e₂ * b := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; omega

end Strata.ExpertSource

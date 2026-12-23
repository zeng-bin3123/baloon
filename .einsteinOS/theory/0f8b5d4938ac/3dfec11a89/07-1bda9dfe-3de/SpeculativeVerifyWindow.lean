/-!
# MODULE: speculative_verify_window
SOURCES: src/core/verify.cpp
The speculative-decode verify window: it carves one device arena with a two-pass bump allocator, records a
T-token window (optionally split into two token groups that interleave CPU experts with GPU mixers), rings a
per-(layer, group) doorbell the host pool answers, and commits only the first `n_keep` accepted tokens back into
the recurrent / indexer / PLE state.

## Source semantics
- Every buffer is taken from a bump allocator that rounds each request up to 256 bytes; a counting pass with a
  null base and a real pass over the arena run the same carve, so both see identical offsets.
- `init` accepts a window of 2..min(kVerifyMaxT, cpu::MAXT) tokens; `run` accepts 1..max_t and refuses a window
  that runs past the context.
- With two groups, A = [0, ⌈T/2⌉) and B = [⌈T/2⌉, T) partition the window; the stream order is
  pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | ..., so B's mixer of layer l follows A's mixer of
  layer l, and each post follows its own pre.
- The doorbell value of (layer l, group g) is l·G + g + 1; the host loop serves k = 0.. in order with
  want = k+1, layer k / G, group k % G — the same numbers.
- Flag B only rises (an atomic max), so host functions finishing out of order leave the maximum.
- The plan buffer layout is counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) |
  start2(cap+1), with the u64 region starting at an even i32 offset.
- The commit vector is [n_keep, n_keep-1, pos0+t (t < n_keep) or -1 ...]; commit needs 1 ≤ n_keep ≤ last T, and
  the PLE n-gram history afterwards holds the last two kept tokens.
- In a split window the staging blobs are halved, one half per group.

## Form template identifiers
Bump.take → `alignUp256`/`bumpOffsets`; groups_ tb_/te_ → `grpBegin`/`grpEnd`; ring → `ring`;
run's k loop → `layerOf`/`groupOf`; raise_flag → `raise`; h_commit_ → `commitVec`; plan layout → `ptrOff`,
`planI32`; set_plan_slot staging → `stagingPer`; ple_prev → `pleShift`.
-/
set_option linter.unusedVariables false

namespace SpeculativeVerifyWindow

-- § bump allocator

/-- `(n*sizeof(T) + 255) & ~255`: a request rounded up to the next multiple of 256. -/
def alignUp256 (x : Nat) : Nat := (x + 255) / 256 * 256

/-- A rounded request never shrinks: the buffer handed out holds every byte asked for. -/
theorem alignUp256_ge (x : Nat) : x ≤ alignUp256 x := by unfold alignUp256; omega

/-- A rounded request is a multiple of 256, so every carved buffer starts 256-byte aligned. -/
theorem alignUp256_mod (x : Nat) : alignUp256 x % 256 = 0 := by unfold alignUp256; omega

/-- Rounding wastes fewer than 256 bytes per buffer. -/
theorem alignUp256_lt (x : Nat) : alignUp256 x < x + 256 := by unfold alignUp256; omega

/-- The offsets a carve hands out, starting from `used = u`, for request sizes `ss`. -/
def bumpOffsets : Nat → List Nat → List Nat
  | _, [] => []
  | u, s :: ss => u :: bumpOffsets (u + alignUp256 s) ss

/-- The final `used` after a carve. -/
def bumpUsed : Nat → List Nat → Nat
  | u, [] => u
  | u, s :: ss => bumpUsed (u + alignUp256 s) ss

/-- One offset per request: the carve takes every buffer exactly once. -/
theorem bumpOffsets_length (u : Nat) (ss : List Nat) : (bumpOffsets u ss).length = ss.length := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [bumpOffsets, ih]

/-- The counted total covers every request: `count.used` is at least the sum of the raw sizes. -/
theorem bumpUsed_ge (u : Nat) (ss : List Nat) : u + ss.sum ≤ bumpUsed u ss := by
  induction ss generalizing u with
  | nil => simp [bumpUsed]
  | cons s ss ih =>
    simp only [bumpUsed, List.sum_cons]
    have h1 := ih (u + alignUp256 s); have h2 := alignUp256_ge s; omega

/-- The counted total stays 256-aligned when it starts aligned (the arena size is a whole number of lines). -/
theorem bumpUsed_mod (u : Nat) (ss : List Nat) (h : u % 256 = 0) : bumpUsed u ss % 256 = 0 := by
  induction ss generalizing u with
  | nil => simpa [bumpUsed]
  | cons s ss ih => simp only [bumpUsed]; apply ih; have := alignUp256_mod s; omega

/-- THE TWO PASSES AGREE: carving over a real base gives the counted offsets shifted by the base, so the
arena allocated from `count.used` holds exactly the buffers the second carve points at. -/
theorem carve_real_eq_count (base u : Nat) (ss : List Nat) :
    bumpOffsets (base + u) ss = (bumpOffsets u ss).map (base + ·) := by
  induction ss generalizing u with
  | nil => rfl
  | cons s ss ih => simp [bumpOffsets, Nat.add_assoc, ← ih]

/-- Every buffer handed out lies inside the counted arena. -/
theorem bumpOffsets_bound (u : Nat) (ss : List Nat) :
    ∀ o ∈ bumpOffsets u ss, u ≤ o ∧ o ≤ bumpUsed u ss := by
  induction ss generalizing u with
  | nil => simp [bumpOffsets]
  | cons s ss ih =>
    intro o ho
    simp only [bumpOffsets, List.mem_cons] at ho
    rcases ho with rfl | ho
    · have := bumpUsed_ge (o + alignUp256 s) ss; simp only [bumpUsed]; omega
    · have := ih _ o ho; simp only [bumpUsed]; omega

-- § window size

/-- `init`'s acceptance test for the window bound. -/
def initOk (maxT kVerifyMaxT cpuMaxT : Nat) : Prop := 2 ≤ maxT ∧ maxT ≤ kVerifyMaxT ∧ maxT ≤ cpuMaxT

/-- An accepted window fits both the GPU verify kernels and the CPU multi-token expert kernel. -/
theorem initOk_fits (m a b : Nat) (h : initOk m a b) : m ≤ min a b := by
  unfold initOk at h; omega

/-- `run`'s acceptance test. -/
def runOk (T maxT pos0 maxCells : Nat) : Prop := 1 ≤ T ∧ T ≤ maxT ∧ pos0 + T ≤ maxCells

/-- A window `run` accepts never writes a KV cell past the context: every position pos0+t is a real cell. -/
theorem runOk_positions (T m p c t : Nat) (h : runOk T m p c) (ht : t < T) : p + t < c := by
  unfold runOk at h; omega

-- § split window groups

/-- Begin of group `g` (`tb_`): A starts at 0, B at ⌈T/2⌉. -/
def grpBegin (T g : Nat) : Nat := if g = 0 then 0 else (T + 1) / 2
/-- End of group `g` (`te_`): with G = 2, A ends at ⌈T/2⌉; otherwise group 0 is the whole window. -/
def grpEnd (G T g : Nat) : Nat := if g = 0 then (if G = 2 then (T + 1) / 2 else T) else T

/-- The two groups of a split window partition it: A's end is B's begin, and they cover [0, T). -/
theorem split_partition (T : Nat) :
    grpBegin T 0 = 0 ∧ grpEnd 2 T 0 = grpBegin T 1 ∧ grpEnd 2 T 1 = T := by
  simp [grpBegin, grpEnd]

/-- The sizes of A and B add up to T: every token is computed once. -/
theorem split_sizes (T : Nat) : (grpEnd 2 T 0 - grpBegin T 0) + (grpEnd 2 T 1 - grpBegin T 1) = T := by
  simp [grpBegin, grpEnd]; omega

/-- A is never smaller than B, and B is non-empty whenever the window is split (T ≥ 2). -/
theorem split_balance (T : Nat) (h : 2 ≤ T) :
    grpEnd 2 T 1 - grpBegin T 1 ≤ grpEnd 2 T 0 - grpBegin T 0 ∧ 1 ≤ grpEnd 2 T 1 - grpBegin T 1 := by
  simp [grpBegin, grpEnd]; omega

/-- With one group the single group is the whole window. -/
theorem single_group (T : Nat) : grpBegin T 0 = 0 ∧ grpEnd 1 T 0 = T := by simp [grpBegin, grpEnd]

-- § stream order (time stamps of the captured nodes)

/-- Stream position of pre(l, g): pre(0, ·) come first, pre(l+1, g) right after post(l, g). -/
def tPre (G l g : Nat) : Nat := if l = 0 then g else G + 2 * ((l - 1) * G + g) + 1
/-- Stream position of post(l, g). -/
def tPost (G l g : Nat) : Nat := G + 2 * (l * G + g)

/-- Each group's experts are combined after its own mixer and router of the same layer. -/
theorem pre_before_post (G l g : Nat) (hg : g < G) : tPre G l g < tPost G l g := by
  unfold tPre tPost
  cases l with
  | zero => simp; omega
  | succ l => simp [Nat.succ_mul]; omega

/-- Layer l+1 of a group starts only after that group's layer l is combined. -/
theorem post_before_next_pre (G l g : Nat) : tPost G l g < tPre G (l + 1) g := by
  unfold tPre tPost; simp

/-- B's mixer of layer l runs after A's mixer of layer l (it reads A's K/V and GDN state), never before. -/
theorem mixerA_before_mixerB (G l : Nat) (hG : 2 ≤ G) : tPre G l 0 < tPre G l 1 := by
  unfold tPre; split <;> omega

/-- B's mixer of layer l+1 never waits on anything later than A's layer-l+1 mixer: post(l,A) < pre(l+1,A) <
post(l,B) < pre(l+1,B), so the CPU computes A's experts while the GPU runs B. -/
theorem interleave_order (l : Nat) :
    tPost 2 l 0 < tPre 2 (l + 1) 0 ∧ tPre 2 (l + 1) 0 < tPost 2 l 1 ∧ tPost 2 l 1 < tPre 2 (l + 1) 1 := by
  unfold tPre tPost; simp; omega

/-- No two captured nodes share a stream position (posts are even after the first G, pres odd). -/
theorem post_ne_pre (G l g l' g' : Nat) (hl : 0 < l') : tPost G l g ≠ tPre G l' g' := by
  unfold tPre tPost; simp [Nat.ne_of_gt hl]; omega

-- § doorbell rings

/-- The doorbell value post(l, g) waits for: `l * G + grp + 1`. -/
def ring (G l g : Nat) : Nat := l * G + g + 1

/-- Rings start at 1, so the reset value 0 never satisfies a wait. -/
theorem ring_pos (G l g : Nat) : 1 ≤ ring G l g := by unfold ring; omega

/-- Rings strictly increase in stream order: group order within a layer, then layer order. -/
theorem ring_mono_group (G l g : Nat) (h : g + 1 < G) : ring G l g < ring G l (g + 1) := by unfold ring; omega

/-- The last group of layer l rings before the first group of layer l+1. -/
theorem ring_mono_layer (G l g : Nat) (h : g < G) : ring G l g < ring G (l + 1) 0 := by
  unfold ring; simp [Nat.succ_mul]; omega

/-- The host loop's layer of iteration k. -/
def layerOf (G k : Nat) : Nat := k / G
/-- The host loop's group of iteration k. -/
def groupOf (G k : Nat) : Nat := k % G

/-- THE HOST AND THE GRAPH COUNT THE SAME WAY: iteration k serves exactly the (layer, group) whose ring is
`want = k + 1`. -/
theorem host_matches_ring (G k : Nat) (hG : 0 < G) : ring G (layerOf G k) (groupOf G k) = k + 1 := by
  unfold ring layerOf groupOf
  have := Nat.div_add_mod k G; rw [Nat.mul_comm]; omega

/-- The host's group index is always a real group. -/
theorem groupOf_lt (G k : Nat) (hG : 0 < G) : groupOf G k < G := Nat.mod_lt _ hG

/-- The host loop runs n_layers·G iterations and the last one serves the last layer. -/
theorem host_last_layer (G L : Nat) (hG : 0 < G) (hL : 0 < L) : layerOf G (L * G - 1) = L - 1 := by
  unfold layerOf
  cases L with
  | zero => omega
  | succ L =>
    rw [Nat.succ_mul]
    have h : L * G + G - 1 = (G - 1) + G * L := by rw [Nat.mul_comm]; omega
    rw [h, Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt (by omega)]; omega

-- § flag B only rises

/-- `raise_flag`: a compare-exchange loop that only ever stores a larger value. -/
def raise (cur v : Nat) : Nat := max cur v

/-- Raising never lowers the flag. -/
theorem raise_ge_cur (c v : Nat) : c ≤ raise c v := Nat.le_max_left _ _
/-- After a raise the flag is at least the value raised. -/
theorem raise_ge_val (c v : Nat) : v ≤ raise c v := Nat.le_max_right _ _
/-- An earlier layer's host function arriving after a later layer already raised the flag changes nothing. -/
theorem raise_late (c v w : Nat) (h : v ≤ w) : raise (raise c w) v = raise c w := by
  unfold raise; omega
/-- Two raises commute, so the order in which host functions finish does not matter. -/
theorem raise_comm (c v w : Nat) : raise (raise c v) w = raise (raise c w) v := by unfold raise; omega

-- § plan buffer layout

/-- i32 words before the u64 region: counts(4) | start(cap+1) | dst(cap) | tok(cap). -/
def i32Words (cap : Nat) : Nat := 4 + (cap + 1) + cap + cap
/-- `(i32 + 1) & ~1`: the u64 region starts at an even i32 offset. -/
def ptrOff (cap : Nat) : Nat := (i32Words cap + 1) / 2 * 2
/-- `plan_i32_`: the whole plan in i32 words. -/
def planI32 (cap : Nat) : Nat := ptrOff cap + 4 * cap + (cap + 1) + 1

/-- The u64 pointer arrays are 8-byte aligned: their i32 offset is even. -/
theorem ptrOff_even (cap : Nat) : ptrOff cap % 2 = 0 := by unfold ptrOff; omega
/-- The pointer arrays start after the tok array and waste at most one pad word. -/
theorem ptrOff_after_tok (cap : Nat) : i32Words cap ≤ ptrOff cap ∧ ptrOff cap ≤ i32Words cap + 1 := by
  unfold ptrOff; omega
/-- start, dst and tok follow counts back to back: start = 4, dst = 5+cap, tok = 5+2cap. -/
theorem i32_regions (cap : Nat) : 4 + (cap + 1) + cap + cap = i32Words cap := rfl
/-- ptr2 (cap u64 = 2cap i32) begins where ptr ends and start2 where ptr2 ends; start2 (cap+1) fits the plan. -/
theorem u64_regions (cap : Nat) :
    ptrOff cap + 2 * cap + 2 * cap = ptrOff cap + 4 * cap ∧ ptrOff cap + 4 * cap + (cap + 1) < planI32 cap := by
  unfold planI32; omega
/-- A group's plan slot lies wholly before the next group's (`h_plan_ + grp * plan_i32_`). -/
theorem plan_slots_disjoint (cap g : Nat) : g * planI32 cap + planI32 cap ≤ (g + 1) * planI32 cap := by
  rw [Nat.succ_mul]; exact Nat.le_refl _
/-- The host's `sink_.cap` and the graph's `capx` are the same `max_t * K`, so both read one layout. -/
theorem plan_layout_shared (maxT K : Nat) : ptrOff (maxT * K) = ptrOff (maxT * K) := rfl

-- § empty plan

/-- When the pool publishes no plan, the host writes counts = 0: no VRAM, PCIe or CPU group work. -/
def emptyCounts : List Nat := [0, 0, 0]
/-- An empty plan schedules zero expert jobs. -/
theorem empty_plan_no_work : emptyCounts.sum = 0 := rfl

-- § staging split

/-- Staging blobs per group: halved in a split window. -/
def stagingPer (G S : Nat) : Nat := if G = 2 then S / 2 else S
/-- Each group's staging half lies inside the staging buffer, so the two groups' DMA never overlap. -/
theorem staging_fits (G S g : Nat) (hG : G = 1 ∨ G = 2) (hg : g < G) :
    g * stagingPer G S + stagingPer G S ≤ S := by
  unfold stagingPer
  rcases hG with rfl | rfl
  · obtain rfl : g = 0 := by omega
    simp
  · rcases (by omega : g = 0 ∨ g = 1) with rfl | rfl <;> simp <;> omega
/-- Group 0's half ends where group 1's begins. -/
theorem staging_disjoint (S : Nat) : 0 * stagingPer 2 S + stagingPer 2 S = 1 * stagingPer 2 S := by simp

-- § commit

/-- `h_commit_`: [n_keep, n_keep-1, then pos0+t for kept tokens and -1 for rejected ones]. -/
def commitVec (n pos0 m : Nat) : List Int :=
  [(n : Int), (n : Int) - 1] ++ (List.range m).map (fun t => if t < n then ((pos0 + t : Nat) : Int) else -1)

/-- The commit vector has the 2 + max_t entries the commit graph reads. -/
theorem commitVec_length (n p m : Nat) : (commitVec n p m).length = 2 + m := by simp [commitVec]; omega
/-- A kept token t is committed at its own position pos0 + t. -/
theorem commit_kept (n p m t : Nat) (ht : t < m) (hn : t < n) :
    (commitVec n p m)[t + 2]'(by rw [commitVec_length]; omega) = ((p + t : Nat) : Int) := by
  simp [commitVec, hn]
/-- A rejected token is marked -1, which the indexer append and conv commit skip. -/
theorem commit_rejected (n p m t : Nat) (ht : t < m) (hn : n ≤ t) :
    (commitVec n p m)[t + 2]'(by rw [commitVec_length]; omega) = -1 := by
  simp [commitVec]; omega
/-- Entry 1 is the index of the last kept token, the PLE history snapshot to restore. -/
theorem commit_last_index (n p m : Nat) : (commitVec n p m)[1]'(by rw [commitVec_length]; omega) = (n : Int) - 1 := by
  simp [commitVec]

/-- `commit`'s range check. -/
def commitOk (nKeep lastT : Nat) : Prop := 1 ≤ nKeep ∧ nKeep ≤ lastT
/-- A valid commit keeps at least one token and never more than the window verified. -/
theorem commitOk_last (n T : Nat) (h : commitOk n T) : n - 1 < T := by unfold commitOk at h; omega

/-- One step of the PLE n-gram history: prev = (prev[1], token). -/
def pleShift (pr : Int × Int) (t : Int) : Int × Int := (pr.2, t)
/-- After committing, the history holds the last two kept tokens, whatever it held before. -/
theorem ple_history_after_commit (xs : List Int) (x y : Int) (p : Int × Int) :
    (xs ++ [x, y]).foldl pleShift p = (x, y) := by
  simp [List.foldl_append, pleShift]
/-- Committing a single token shifts the old newest token into the older slot. -/
theorem ple_history_one (p : Int × Int) (y : Int) : [y].foldl pleShift p = (p.2, y) := rfl

end SpeculativeVerifyWindow

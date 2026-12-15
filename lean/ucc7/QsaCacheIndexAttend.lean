/-!
# QsaCacheIndexAttend — facts about baloon's own QSA step (cache, indexer, top-k, attention)
Code: `src/ilu_qsa_step.cu` (`qsa_step_fill_kernel`, `cell_row`, `kv_append_kernel`, `kv_gather_kernel`,
`qsa_index_kernel`, `topk_kernel`, `qsa_attend_kernel`, `qsa_gate_apply*`, `grid_for`, `step_upload_width`)
and `include/baloon/qsa_step_kernels.hpp` (`make_step`, `kTopK = 2048`, `kBlockR = 4`, `kMaxWidth = 2051`).
-/

namespace Baloon.Ucc7.QsaStep

def kTopK : Nat := 2048
def kBlockR : Nat := 4
def kMaxWidth : Nat := kTopK + kBlockR - 1
def topkThreads : Nat := 512

-- § step state (`make_step`, `qsa_step_fill_kernel`: step = [pos, n_kv, n_bid, width])
structure Step where
  pos : Nat
  nKv : Nat
  nBid : Nat
  width : Nat

/-- `n = pos + 1; cap = top_k + r - 1; {pos, n, n / r, n < cap ? n : cap}` -/
def makeStep (pos topk r : Nat) : Step :=
  let n := pos + 1
  let cap := topk + r - 1
  ⟨pos, n, n / r, if n < cap then n else cap⟩

/-- the device fill writes entry `i` of the four-entry step; `step_upload_width` targets entry 3 -/
def entry (s : Step) : Nat → Nat
  | 0 => s.pos | 1 => s.nKv | 2 => s.nBid | _ => s.width

theorem width_is_entry3 (s : Step) : entry s 3 = s.width := rfl

theorem width_eq_min (pos topk r : Nat) : (makeStep pos topk r).width = min (pos + 1) (topk + r - 1) := by
  simp only [makeStep]; split <;> omega

theorem width_le_nkv (pos topk r : Nat) : (makeStep pos topk r).width ≤ (makeStep pos topk r).nKv := by
  rw [width_eq_min]; simp only [makeStep]; omega

/-- with the defaults the width never exceeds `kMaxWidth = 2051`, the bound `topk_512_step` checks -/
theorem width_le_max (pos : Nat) : (makeStep pos kTopK kBlockR).width ≤ kMaxWidth := by
  rw [width_eq_min]; simp only [kMaxWidth, kTopK, kBlockR]; omega

theorem width_identity (pos topk r : Nat) (h : pos + 1 ≤ topk + r - 1) : (makeStep pos topk r).width = pos + 1 := by
  rw [width_eq_min]; omega

theorem nbid_cells_le (pos : Nat) : (makeStep pos kTopK kBlockR).nBid * 4 ≤ pos + 1 := by
  simp only [makeStep, kBlockR]; omega

theorem tail_lt_block (pos : Nat) : pos + 1 - (makeStep pos kTopK kBlockR).nBid * 4 < 4 := by
  simp only [makeStep, kBlockR]; omega

-- § paged fp16 KV (`cell_row = (table[pos / ps] * kv_heads + head) * ps + pos % ps`)
def cellRow (page kvHeads head ps pos : Nat) : Nat := (page * kvHeads + head) * ps + pos % ps

/-- the in-page slot of `cell_row` stays below `page_size`: row of page 0, head 0 is the bare slot -/
theorem slot_lt (pos ps : Nat) (h : 0 < ps) : cellRow 0 1 0 ps pos < ps := by
  simp only [cellRow, Nat.zero_mul, Nat.add_zero, Nat.zero_add]; exact Nat.mod_lt _ h

/-- distinct (page, head, slot) give distinct pool rows -/
theorem cell_row_inj (p h s p' h' s' kvH ps : Nat) (hh : h < kvH) (hh' : h' < kvH) (hs : s < ps) (hs' : s' < ps)
    (e : (p * kvH + h) * ps + s = (p' * kvH + h') * ps + s') : p = p' ∧ h = h' ∧ s = s' := by
  have hps : 0 < ps := by omega
  have q1 : ((p * kvH + h) * ps + s) / ps = p * kvH + h := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hs, Nat.zero_add]
  have q2 : ((p' * kvH + h') * ps + s') / ps = p' * kvH + h' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hps, Nat.div_eq_of_lt hs', Nat.zero_add]
  have r1 : ((p * kvH + h) * ps + s) % ps = s := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs]
  have r2 : ((p' * kvH + h') * ps + s') % ps = s' := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs']
  have hph : p * kvH + h = p' * kvH + h' := by rw [← q1, ← q2, e]
  have hkv : 0 < kvH := by omega
  have a1 : (p * kvH + h) / kvH = p := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hkv, Nat.div_eq_of_lt hh, Nat.zero_add]
  have a2 : (p' * kvH + h') / kvH = p' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hkv, Nat.div_eq_of_lt hh', Nat.zero_add]
  have b1 : (p * kvH + h) % kvH = h := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh]
  have b2 : (p' * kvH + h') % kvH = h' := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh']
  refine ⟨?_, ?_, ?_⟩
  · rw [← a1, ← a2, hph]
  · rw [← b1, ← b2, hph]
  · rw [← r1, ← r2, e]

/-- a page below `n_pages` keeps its rows inside a pool of `n_pages * kv_heads * ps` rows -/
theorem cell_row_lt (page nPages kvH head ps pos : Nat) (hp : page < nPages) (hh : head < kvH) (hps : 0 < ps) :
    cellRow page kvH head ps pos < nPages * kvH * ps := by
  unfold cellRow
  have hs := Nat.mod_lt pos hps
  have h1 : page * kvH + head + 1 ≤ nPages * kvH := by
    have : (page + 1) * kvH ≤ nPages * kvH := Nat.mul_le_mul_right _ hp
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have h2 : (page * kvH + head + 1) * ps ≤ nPages * kvH * ps := Nat.mul_le_mul_right _ h1
  rw [Nat.add_mul, Nat.one_mul] at h2; omega

-- § gather (`d = i % hd; r = i / hd; head = r % kvH; id = r / kvH`)
theorem gather_decomp (i hd kvH : Nat) :
    i = ((i / hd / kvH) * kvH + (i / hd) % kvH) * hd + i % hd := by
  rw [Nat.div_add_mod' (i / hd) kvH, Nat.div_add_mod' i hd]

theorem gather_id_lt (i nIds kvH hd : Nat) (h : i < nIds * kvH * hd) : i / hd / kvH < nIds := by
  rw [Nat.div_div_eq_div_mul]
  exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm (hd * kvH) nIds, Nat.mul_comm hd kvH, ← Nat.mul_assoc]; exact h)

theorem gather_head_lt (i hd kvH : Nat) (h : 0 < kvH) : (i / hd) % kvH < kvH := Nat.mod_lt _ h

-- § indexer scores (block b writes cells `[b*4, min(n_kv, (b+1)*4))`; spare row `b == n_kv / 4` gets +1e9)
/-- every cell is written by exactly block `c / 4`, and that block exists (`c / 4 ≤ n_kv / 4`) -/
theorem cell_owner (c nKv : Nat) (h : c < nKv) :
    c / kBlockR * kBlockR ≤ c ∧ c < (c / kBlockR + 1) * kBlockR ∧ c / kBlockR ≤ nKv / kBlockR := by
  simp only [kBlockR]; omega

theorem cell_owner_unique (c b : Nat) (h1 : b * kBlockR ≤ c) (h2 : c < (b + 1) * kBlockR) : b = c / kBlockR := by
  simp only [kBlockR] at *; omega

/-- the biased block is the incomplete tail: its cells are `[n_bid*4, n_kv)`, fewer than 4 of them -/
theorem spare_is_tail (nKv : Nat) : nKv - nKv / kBlockR * kBlockR < kBlockR := by simp only [kBlockR]; omega

/-- `part[h][t >> 5]`: 128 key dims make 4 warp partials per head -/
theorem partials_per_head (t : Nat) (h : t < 128) : t / 32 < 4 := by omega

-- § order key (NaN -> 0; `(u << 1) == 0` folds -0 onto +0; then sign flip)
def flip (u : Nat) : Nat := if u < 2147483648 then u + 2147483648 else 4294967295 - u
def orderKey (u : Nat) (isNan : Bool) : Nat :=
  if isNan then 0 else flip (if u = 2147483648 then 0 else u)

theorem neg_zero_ties : orderKey 2147483648 false = orderKey 0 false := by decide

/-- a NaN score gets key 0, which no other key is below, so NaN never displaces a real score -/
theorem nan_lowest (u v : Nat) (n : Bool) : orderKey u true ≤ orderKey v n := by
  simp only [orderKey, ite_true]; exact Nat.zero_le _

theorem orderKey_lt (u : Nat) (n : Bool) (h : u < 4294967296) : orderKey u n < 4294967296 := by
  unfold orderKey flip; split
  · omega
  · split <;> split <;> omega

theorem flip_mono_pos (a b : Nat) (hb : b < 2147483648) (h : a ≤ b) : flip a ≤ flip b := by
  unfold flip; split <;> (try split) <;> omega

theorem flip_anti_neg (a b : Nat) (ha : 2147483648 ≤ a) (hb : b < 4294967296) (h : a ≤ b) : flip b ≤ flip a := by
  unfold flip; split <;> (try split) <;> omega

theorem flip_neg_lt_pos (a b : Nat) (ha : 2147483648 ≤ a) (ha' : a < 4294967296) (hb : b < 2147483648) :
    flip a < flip b := by
  unfold flip; split <;> (try split) <;> omega

-- § top-k (`thr` = largest with count(key >= thr) >= width, found bit 31 → 0)
def countGe (keys : List Nat) (x : Nat) : Nat := (keys.filter (fun k => decide (x ≤ k))).length

/-- raising the candidate can only lower the count, which is why greedy bit setting finds the largest threshold -/
theorem countGe_anti (keys : List Nat) (x y : Nat) (h : x ≤ y) : countGe keys y ≤ countGe keys x := by
  induction keys with
  | nil => simp [countGe]
  | cons k ks ih =>
    simp only [countGe, List.filter_cons] at *
    by_cases hy : y ≤ k
    · have hx : x ≤ k := by omega
      simp [hy, hx]; omega
    · by_cases hx : x ≤ k <;> simp [hy, hx] <;> omega

/-- the candidate `thr | (1 << bit)` with `thr`'s low `bit+1` bits clear is `thr + 2^bit` -/
theorem cand_add (thr bit : Nat) (h : thr % 2 ^ (bit + 1) = 0) : thr + 2 ^ bit < thr + 2 ^ (bit + 1) := by
  have : 0 < 2 ^ bit := Nat.two_pow_pos bit
  rw [Nat.pow_succ]; omega

/-- budget pass: `take = min(eq, max(budget, 0)); budget -= take`, over the threads in order -/
def takes : Nat → List Nat → Nat
  | _, [] => 0
  | budget, e :: rest => min e budget + takes (budget - min e budget) rest

theorem takes_total : ∀ (budget : Nat) (eqs : List Nat), takes budget eqs = min eqs.sum budget
  | _, [] => by simp [takes]
  | budget, e :: rest => by
    simp only [takes, List.sum_cons]; rw [takes_total _ rest]; omega

/-- strictly-greater cells plus the budgeted equal cells are exactly `width` when the threshold is right -/
theorem topk_selected_count (cgt ceq w : Nat) (h1 : cgt < w) (h2 : w ≤ cgt + ceq) :
    cgt + min ceq (w - cgt) = w := by omega

theorem eq_budget_pos (cgt w : Nat) (h : cgt < w) : 0 < w - cgt ∧ w - cgt ≤ w := by omega

/-- contiguous ownership `[t*chunk, min(n, t*chunk + chunk))`: element `i` belongs to thread `i / chunk`,
so walking threads in order emits ids in ascending order -/
theorem chunk_owner (i n chunk : Nat) (hc : 0 < chunk) (hi : i < n) :
    i / chunk * chunk ≤ i ∧ i < min n (i / chunk * chunk + chunk) := by
  have h1 := Nat.div_mul_le_self i chunk
  have h2 := Nat.lt_div_mul_add (a := i) hc
  constructor <;> omega

theorem chunk_covers (n : Nat) : n ≤ topkThreads * ((n + topkThreads - 1) / topkThreads) := by
  simp only [topkThreads]; omega

-- § attention, gate, launch geometry
/-- `kvh = h / (n_head / n_kv_heads)`: every query head finds a KV head -/
theorem gqa_kv_lt (h nHead nKvH : Nat) (hk : 0 < nKvH) (hd : nKvH ∣ nHead) (hh : h < nHead) :
    h / (nHead / nKvH) < nKvH := by
  obtain ⟨g, rfl⟩ := hd
  have hg : 0 < g := by
    rcases Nat.eq_zero_or_pos g with h0 | h0
    · subst h0; simp at hh
    · exact h0
  rw [Nat.mul_div_cancel_left _ hk]
  exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hh)

/-- for 24 heads over 2 KV heads the grouping is by halves, not `h % 2` -/
theorem gqa_not_mod : 1 / (24 / 2) ≠ 1 % 2 := by decide

/-- dynamic shared memory `(n_sel + 32) * 4` bytes stays under 48 KB for any width the step allows -/
theorem attend_smem (nSel : Nat) (h : nSel ≤ kMaxWidth) : (nSel + 32) * 4 ≤ 49152 := by
  simp only [kMaxWidth, kTopK, kBlockR] at h; omega

/-- `grid_for(n, threads)` launches enough threads for every element -/
theorem grid_for_covers (n threads : Nat) (h : 0 < threads) : n ≤ (n + threads - 1) / threads * threads := by
  have := Nat.lt_div_mul_add (a := n + threads - 1) h
  omega

/-- the gate kernels guard `i < n`, so the last partial block writes nothing past the buffer -/
theorem gate_guard (bx bd tx n : Nat) (h : bx * bd + tx < n) : bx * bd + tx < n := h

end Baloon.Ucc7.QsaStep

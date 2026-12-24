/-!
# MODULE: verify_window_kernels
SOURCES: src/kernels/cuda/verify_kernels.cu
Multi-token (speculative verify / MTP) kernels with conv, state stepping, and helpers.
-/

namespace VerifyWindowKernels

-- § GDN conv window and commit

def seqAt (hist x : Nat → Int) (pos : Nat) : Int := if pos < 3 then hist pos else x (pos - 3)

def convTaps (hist x : Nat → Int) (tok : Nat) : List Int := [seqAt hist x tok, seqAt hist x (tok + 1), seqAt hist x (tok + 2), x tok]

theorem taps_last_four (hist x : Nat → Int) (t : Nat) :
    convTaps hist x t = [seqAt hist x t, seqAt hist x (t + 1), seqAt hist x (t + 2), seqAt hist x (t + 3)] := by
  unfold convTaps; simp [seqAt]

theorem taps_first (hist x : Nat → Int) : convTaps hist x 0 = [hist 0, hist 1, hist 2, x 0] := by
  simp only [convTaps, seqAt, Nat.lt_irrefl, ite_true, ite_false, show 0 < 3 from by decide,
    show 1 < 3 from by decide, show 2 < 3 from by decide]

theorem taps_inputs (hist x : Nat → Int) (t : Nat) (h : 3 ≤ t) :
    convTaps hist x t = [x (t - 3), x (t - 2), x (t - 1), x t] := by
  have h1 : ¬ t < 3 := by omega
  have h2 : ¬ t + 1 < 3 := by omega
  have h3 : ¬ t + 2 < 3 := by omega
  simp only [convTaps, seqAt, h1, h2, h3, ite_false]; congr 3 <;> omega

def commit (hist x : Nat → Int) (accepted : Nat) : Nat → Int := fun j => seqAt hist x (accepted + j)

theorem commit_parity (hist x : Nat → Int) (n t : Nat) :
    convTaps (commit hist x n) (fun k => x (n + k)) t = convTaps hist x (n + t) := by
  simp only [convTaps, commit, seqAt]
  refine List.cons_eq_cons.mpr ⟨?_, List.cons_eq_cons.mpr ⟨?_, List.cons_eq_cons.mpr ⟨?_, ?_⟩⟩⟩
  all_goals (first
    | (by_cases h1 : t < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | (by_cases h1 : t + 1 < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | (by_cases h1 : t + 2 < 3 <;> simp_all <;> (try split) <;> (try split) <;> (try congr 1) <;> omega)
    | rfl)

theorem commit_zero (hist x : Nat → Int) (j : Nat) (hj : j < 3) : commit hist x 0 j = hist j := by
  simp [commit]; simp [seqAt, hj]

theorem hist_layout (c c' j j' : Nat) (hj : j < 3) (hj' : j' < 3) (h : c * 3 + j = c' * 3 + j') :
    c = c' ∧ j = j' := by constructor <;> omega

theorem convw_layout (c c' k k' : Nat) (hk : k < 4) (hk' : k' < 4) (h : c * 4 + k = c' * 4 + k') :
    c = c' ∧ k = k' := by constructor <;> omega

theorem conv_grid (C c : Nat) (hC : C % 128 = 0) (hc : c < C) : c / 128 < C / 128 ∧ c = 128 * (c / 128) + c % 128 := by
  constructor <;> omega

theorem l2_warps : 128 / 32 = 4 := by norm_num

-- § alpha / beta projections

theorem ab_rows (hv row : Nat) (h : row < 2 * hv) : (if row ≥ hv then row - hv else row) < hv := by
  split
  · omega
  · omega

theorem ab_grid (hv row : Nat) (h : row < 2 * hv) : row / 8 < (2 * hv + 7) / 8 := by
  exact Nat.div_lt_of_lt_mul (by omega)

theorem ab_chunks (n j : Nat) (h : n % 8 = 0) (hj : j < n / 8) : 8 * j + 8 ≤ n := by
  have := Nat.div_add_mod n 8; omega

def softplusBranch (v : Int) : Bool := v ≥ 21

theorem softplus_branch : softplusBranch 21 = true ∧ softplusBranch 20 = false := by
  constructor <;> rfl

-- § recurrent state

theorem state_tiling : 128 / 4 = 32 ∧ 4 * 32 = 128 := by constructor <;> norm_num

def stateIdx (hv rg row head col : Nat) : Nat := ((rg * 32 + row) * hv + head) * 128 + col

theorem state_injective (hv rg r head col rg' r' head' col' : Nat) (hr : r < 32) (hr' : r' < 32)
    (hh : head < hv) (hh' : head' < hv) (hc : col < 128) (hc' : col' < 128)
    (h : stateIdx hv rg r head col = stateIdx hv rg' r' head' col') :
    rg = rg' ∧ r = r' ∧ head = head' ∧ col = col' := by
  simp only [stateIdx] at h
  have hcol : col = col' := by omega
  subst hcol
  have h2 : (rg * 32 + r) * hv + head = (rg' * 32 + r') * hv + head' := by omega
  have hd : ∀ a b : Nat, b < hv → (a * hv + b) / hv = a := fun a b hb => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
  have h3 : rg * 32 + r = rg' * 32 + r' := by rw [← hd (rg * 32 + r) head hh, ← hd (rg' * 32 + r') head' hh', h2]
  have h4 : head = head' := by rw [h3] at h2; omega
  exact ⟨by omega, by omega, h4, rfl⟩

theorem state_row_stride (hv rg r head col : Nat) :
    stateIdx hv rg r head col = stateIdx hv rg 0 head col + r * (hv * 128) := by
  simp only [stateIdx]; ring

theorem gqa_head (hk head : Nat) (h : 0 < hk) : head % hk < hk := by exact Nat.mod_lt _ h

def tokensRun (nKeep : Option Nat) (total : Nat) : Nat := nKeep.getD total

theorem tokens_run (T k : Nat) : tokensRun none T = T ∧ tokensRun (some k) T = k := by
  constructor <;> rfl

def emits (tOut tok : Nat) : Bool := decide (tOut ≤ tok)

theorem emitted_count (tOut n : Nat) : ((List.range n).filter (emits tOut)).length = n - tOut := by
  induction n with
  | zero => simp only [List.range_zero, List.filter_nil, List.length_nil, Nat.zero_sub]
  | succ k ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases h : tOut ≤ k <;> simp [emits, h] <;> omega

def writesBack (nKeep : Option Nat) (total : Nat) : Bool := nKeep.isSome && decide (0 < tokensRun nKeep total)

theorem write_back_cases (T k : Nat) : writesBack none T = false ∧ writesBack (some 0) T = false ∧
    writesBack (some (k + 1)) T = true := by
  simp [writesBack]; simp [tokensRun]

theorem norm_warps : 128 * 4 / 32 = 16 ∧ 128 / 32 = 4 := by constructor <;> norm_num

-- § embedding gather

def gatherCode (row : Nat → Nat) (bits elem : Nat) : Nat := (row (elem / (8 / bits)) >>> ((elem % (8 / bits)) * bits)) % 2^bits

theorem gather_code_lt (row : Nat → Nat) (bits i : Nat) : gatherCode row bits i < 2^bits := by
  exact Nat.mod_lt _ (Nat.two_pow_pos _)

def gatherValue (code bias scale offset : Int) : Int := (code + bias) * scale + offset

theorem gather_no_offset (c b s : Int) : gatherValue c b s 0 = (c + b) * s := by
  simp only [gatherValue, Int.add_zero]

theorem gather_rows_disjoint (rc t t' j j' : Nat) (hj : j < rc) (hj' : j' < rc) (h : t * rc + j = t' * rc + j') :
    t = t' := by
  have hrc : 0 < rc := by omega
  have h1 : (t * rc + j) / rc = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hrc, Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (t' * rc + j') / rc = t' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hrc, Nat.div_eq_of_lt hj', Nat.zero_add]
  rw [← h1, ← h2, h]

-- § streams and copies

theorem broadcast_src (n c d : Nat) (hd : d < n) : (c * n + d) % n = d := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right]
  exact Nat.mod_eq_of_lt hd

theorem add_broadcast_src (n c c' d : Nat) (hd : d < n) : (c * n + d) % n = (c' * n + d) % n := by
  simp only [broadcast_src n _ d hd]

def copyIndexed (idx : Int) (dst src : Nat → Int) (s : Nat) : Nat → Int := if idx < 0 then dst else fun i => src (idx.toNat * s + i)

theorem copy_negative (dst src : Nat → Int) (s : Nat) : copyIndexed (-1) dst src s = dst := by
  simp only [copyIndexed, show (-1 : Int) < 0 from by decide, ite_true]

theorem blobIdx (i per : Nat) (hp : 0 < per) : i = (i / per) * per + i % per ∧ i % per < per := by
  refine ⟨?_, Nat.mod_lt _ hp⟩
  have h := Nat.div_add_mod i per
  linarith [Nat.mul_comm (i / per) per]

theorem uint4_whole (b : Nat) (h : b % 16 = 0) : b / 16 * 16 = b := by
  have := Nat.div_add_mod b 16; omega

def rebase (baseAddr bytes k : Nat) : Nat := baseAddr + k * bytes

theorem rebase_adjacent (base bytes k : Nat) : rebase base bytes k + bytes = rebase base bytes (k + 1) := by
  simp only [rebase]; ring

theorem rebase_cap (n k : Nat) (hn : n ≤ 128) (hk : k < n) : k < 128 := by
  exact Nat.lt_of_lt_of_le hk hn

def identOk (count : Nat) : Bool := 1 ≤ count && count ≤ 1024

theorem ident_range : identOk 1 = true ∧ identOk 1024 = true ∧ identOk 0 = false ∧ identOk 1025 = false := by
  simp only [identOk]; decide

theorem gather_row_map (row16 i : Nat) : i / row16 * row16 + i % row16 = i := by
  have h := Nat.div_add_mod i row16
  linarith [Nat.mul_comm (i / row16) row16]

theorem map_ids (ids table : Nat → Nat) (i : Nat) : (fun j => table (ids j)) i = table (ids i) := by rfl

-- § dense steps and sliding window

def denseSteps (idx : Nat) : List Nat := [idx, idx + 1, (idx + 1) / 4, idx + 1]

theorem dense_steps_kv (c : Nat) : (denseSteps c).getD 1 0 = c + 1 ∧ (denseSteps c).getD 3 0 = c + 1 := by
  exact ⟨rfl, rfl⟩

def windowStart (nkv win : Nat) : Nat := if nkv > win then nkv - win else 0

def windowWidth (nkv win : Nat) : Nat := nkv - windowStart nkv win

theorem window_bounds (nkv w : Nat) :
    windowWidth nkv w ≤ w ∧ windowStart nkv w + windowWidth nkv w = nkv ∧ (nkv ≤ w → windowStart nkv w = 0) := by
  simp only [windowWidth, windowStart]; split <;> omega

theorem window_ids (nkv w j : Nat) (h : j < windowWidth nkv w) : windowStart nkv w + j < nkv := by
  have hb := window_bounds nkv w; omega

-- § top-prob and MTP select

theorem top_prob_warps : 1024 / 32 = 32 := by norm_num

theorem mtp_row (stride row i : Nat) (h : i < stride) : (row * stride + i) / stride = row := by
  have hs : 0 < stride := by omega
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hs, Nat.div_eq_of_lt h, Nat.zero_add]

end VerifyWindowKernels

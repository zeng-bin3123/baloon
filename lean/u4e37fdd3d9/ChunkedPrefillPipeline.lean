/-! # MODULE: chunked_prefill_pipeline — SOURCES: src/prefill/prefill.cpp -/
namespace Ref.Prefill
def N : Nat := 2560
def HC : Nat := 4
def D : Nat := N * HC
def K : Nat := 10
def NE : Nat := 512
def ZV : Nat := 6144
def HV : Nat := 48
def STAGE : Nat := 8
def DQ : Nat := 2
theorem widths : D = 10240 ∧ 2 * 256 = 512 ∧ 24 * 256 = ZV ∧ 4 * 128 = 512 ∧ 2 * ZV = 12288 ∧ 2 * 640 = 1280 ∧ 2 * HV = 96 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
theorem alpha_beta_columns (t c : Nat) (hc : c < HV) :
    t * (2 * HV) + c < t * (2 * HV) + HV ∧ t * (2 * HV) + HV + c < (t + 1) * (2 * HV) := by
  constructor <;> (simp only [HV] at *; omega)
def rounded (b : Nat) : Nat := 256 * ((b + 511) / 256)
theorem rounded_aligned (b : Nat) : rounded b % 256 = 0 := by
  simp only [rounded, Nat.mul_mod_right]
theorem rounded_headroom (b : Nat) : b + 256 ≤ rounded b := by
  simp only [rounded]
  have h1 := Nat.div_add_mod (b + 511) 256
  have h2 := Nat.mod_lt (b + 511) (show 0 < 256 by norm_num)
  omega
def take (cap used bytes : Nat) : Option Nat :=
  if used + rounded bytes ≤ cap then some (used + rounded bytes) else none
theorem take_within (cap used b u' : Nat) (h : take cap used b = some u') : u' ≤ cap ∧ used < u' := by
  simp only [take] at h
  split_ifs at h with hcond
  · cases Option.some.inj h
    exact ⟨hcond, by have := rounded_headroom b; omega⟩
theorem takes_disjoint (cap used b u' : Nat) (h : take cap used b = some u') : used + rounded b = u' := by
  simp only [take] at h
  split_ifs at h with hcond
  · exact Option.some.inj h
def takeAll (cap : Nat) : Nat → List Nat → Option Nat
  | used, [] => some used
  | used, b :: bs => match take cap used b with
    | some u => takeAll cap u bs
    | none => none
def countAll : Nat → List Nat → Nat
  | used, [] => used
  | used, b :: bs => let next := used + rounded b; countAll next bs
theorem init_uses_count (cap used : Nat) (bs : List Nat) (u : Nat) (h : takeAll cap used bs = some u) :
    u = countAll used bs := by
  induction bs generalizing used with
  | nil =>
    simp only [takeAll] at h; simp [countAll]
    exact (Option.some.inj h).symm
  | cons b bs ih =>
    simp only [takeAll] at h; split at h
    · rename_i u' hu; simp only [countAll]; rw [← takes_disjoint cap used b u' hu] at h; exact ih _ h
    · exact absurd h (by simp)
theorem count_fits (bs : List Nat) (used slack : Nat) :
    takeAll (countAll used bs + slack) used bs = some (countAll used bs) := by
  suffices ∀ c, countAll used bs ≤ c → takeAll c used bs = some (countAll used bs) from
    this _ (by omega)
  induction bs generalizing used with
  | nil => intro c _; rfl
  | cons b bs ih =>
    intro c hc
    have mono : ∀ (xs : List Nat) u, u ≤ countAll u xs := by
      intro xs; induction xs with
      | nil => intro u; simp [countAll]
      | cons x xs ihx => intro u; simp only [countAll]; have := ihx (u + rounded x); omega
    simp only [countAll] at hc
    have hle : used + rounded b ≤ c := by have := mono bs (used + rounded b); omega
    simp only [takeAll, take, if_pos hle]; exact ih _ c hc
theorem slack_value : 8 * 2 ^ 20 = 8388608 := by norm_num
def chunkAux (T : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | f + 1, r => if 0 = r then [] else min T r :: chunkAux T f (r - min T r)
theorem chunks_cover (T : Nat) (hT : 0 < T) (fuel r : Nat) (hf : r ≤ fuel) :
    (chunkAux T fuel r).foldl (· + ·) 0 = r := by
  suffices ∀ acc, (chunkAux T fuel r).foldl (· + ·) acc = acc + r from by simpa using this 0
  induction fuel generalizing r with
  | zero =>
    intro acc
    have : r = 0 := by omega
    subst this; simp [chunkAux]
  | succ f ih =>
    intro acc; simp only [chunkAux]
    by_cases hr : r = 0
    · simp [hr]
    · rw [if_neg (Ne.symm hr), List.foldl_cons, ih (r - min T r) (by omega)]; omega
theorem chunk_le_T (T fuel r : Nat) : ∀ c ∈ chunkAux T fuel r, c ≤ T := by
  induction fuel generalizing r with
  | zero => simp [chunkAux]
  | succ f ih =>
    intro c hc; simp only [chunkAux] at hc
    by_cases hr : r = 0
    · simp [hr] at hc
    · rw [if_neg (Ne.symm hr)] at hc
      simp only [List.mem_cons] at hc
      rcases hc with rfl | h
      · exact Nat.min_le_left T r
      · exact ih _ c h
theorem chunk_example : chunkAux 256 1000 1000 = [256, 256, 256, 232] := by { decide }
theorem chunk_positions (pos0 c0 T : Nat) : (pos0 + c0) + T = pos0 + (c0 + T) := Nat.add_assoc pos0 c0 T
def advancePrev (p : Int × Int) (tok : Int) : Int × Int := Prod.mk p.2 tok
/-- Folding advancePrev over a single element just shifts the pair. -/
private theorem advancePrev_step (p : Int × Int) (t : Int) :
    advancePrev p t = (p.2, t) := rfl
/-- After folding a list ending in [a, b], the carried pair is exactly (a, b),
    regardless of the prefix or the initial pair. -/
theorem ple_pair_last_two (init : Int × Int) (prefix_ : List Int) (a b : Int) :
    (prefix_ ++ [a, b]).foldl advancePrev init = (a, b) := by
  induction prefix_ generalizing init with
  | nil => simp [advancePrev_step]
  | cons hd tl ih => simp only [List.cons_append, List.foldl_cons]; exact ih _
theorem prev_same_when_disabled (p : Int × Int) (xs : List Int) :
    xs.foldl advancePrev p = xs.foldl (fun q t => (q.2, t)) p := by rfl
def halfZero (isQsa : Bool) : String := if !isQsa then "GDN" else "QSA"
theorem layer_counters (flags : List Bool) :
    (flags.filter id).length + (flags.filter (fun b => !b)).length = flags.length := by
  induction flags with
  | nil => rfl
  | cons b bs ih =>
    cases b
    · simp [List.filter_cons, id]; linarith
    · simp [List.filter_cons, id]; linarith
theorem gdn_layout (S HV ch dconv : Nat) : S * HV * S + ch * (dconv - 1) - S * HV * S = ch * (dconv - 1) := Nat.add_sub_cancel_left _ _
def cnt (ids : List Nat) (e : Nat) : Nat := List.length (ids.filter (· == e))
def sumBelow (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => f n + sumBelow f n
theorem sumBelow_indicator (x n : Nat) (h : x < n) : sumBelow (fun e => if x = e then 1 else 0) n = 1 := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [sumBelow]
    by_cases hx : x = k
    · subst hx
      have : sumBelow (fun e => if x = e then 1 else 0) x = 0 := by
        have zero : ∀ m, m ≤ x → sumBelow (fun e => if x = e then 1 else 0) m = 0 := by
          intro m; induction m with
          | zero => intro _; rfl
          | succ j ihj =>
            intro hj; simp only [sumBelow]
            have hne : x ≠ j := by omega
            simp only [if_neg hne, ihj (by omega), Nat.add_zero]
        exact zero x le_rfl
      simp [this]
    · simp only [if_neg hx]; rw [ih (by omega)]
theorem sumBelow_add (f g : Nat → Nat) (n : Nat) :
    sumBelow (fun e => f e + g e) n = sumBelow f n + sumBelow g n := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [sumBelow]; linarith
theorem counts_total (ids : List Nat) (h : ∀ x ∈ ids, x < NE) :
    sumBelow (cnt ids) NE = ids.length := by
  induction ids with
  | nil =>
    have zero : ∀ m, sumBelow (cnt []) m = 0 := by
      intro m; induction m with
      | zero => rfl
      | succ k ih => simp [sumBelow, ih, cnt]
    simp [zero NE]
  | cons x xs ih =>
    have hx : x < NE := h x (by simp)
    have hcnt : cnt (x :: xs) = fun e => (if x = e then 1 else 0) + cnt xs e := by
      funext e; simp only [cnt, List.filter_cons]
      by_cases he : x = e <;> simp [he]; omega
    rw [hcnt, sumBelow_add, sumBelow_indicator x NE hx,
        ih (fun y hy => h y (by simp [hy]))]
    simp [List.length_cons]; omega
def off (ids : List Nat) (e : Nat) : Nat := (sumBelow (cnt ids)) e
theorem off_succ (ids : List Nat) (e : Nat) : off ids (e + 1) = off ids e + cnt ids e := by
  simp only [off, sumBelow]; omega
theorem src_token (T i : Nat) (hi : i < T * K) : i / K < T := by
  simp only [K] at *; omega
def idOk (e : Int) : Bool := decide (e ≥ 0 ∧ e < NE)
theorem idOk_bounds : idOk (-1) = false ∧ idOk 512 = false ∧ idOk 0 = true ∧ idOk 511 = true := by
  simp only [idOk, NE]; decide
def stageSlot (k : Nat) : Nat := Nat.mod k STAGE
theorem stage_distinct (i j : Nat) (hij : i < j) (hw : j < i + STAGE) : stageSlot i ≠ stageSlot j := by
  have hS : STAGE = 8 := rfl
  simp only [stageSlot, hS]
  intro h
  have hpos : 0 < j - i := by omega
  have hlt : j - i < 8 := by omega
  have hj : j = i + (j - i) := (Nat.add_sub_cancel' (Nat.le_of_lt hij)).symm
  have hmod : (j - i) % 8 = 0 := by
    have key := Nat.add_mod i (j - i) 8
    rw [← hj] at key
    have h8 : i % 8 = j % 8 := h
    omega
  exact absurd (Nat.le_of_dvd hpos (Nat.dvd_of_mod_eq_zero hmod)) (by omega)
theorem lookahead_fits : STAGE - 1 + 1 = STAGE := by norm_num [STAGE]
theorem dq_alternates (j : Nat) : j % DQ ≠ (j + 1) % DQ := by simp [DQ]; omega
theorem qsa_batches (T : Nat) (_hT : T ≤ 256) :
    (chunkAux 256 T T).foldl (· + ·) 0 = T ∧ (chunkAux 32 T T).foldl (· + ·) 0 = T :=
  ⟨chunks_cover 256 (by norm_num) T T le_rfl, chunks_cover 32 (by norm_num) T T le_rfl⟩
theorem selection_cap : min 32768 (2048 + 4 - 1) = 2051 := by norm_num
end Ref.Prefill

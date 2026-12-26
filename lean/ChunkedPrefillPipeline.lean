/-!
# MODULE: chunked_prefill_pipeline
SOURCES: src/prefill/prefill.cpp
Batched prompt processing: chunks of T tokens, bump allocation with 256-byte rounding,
MoE grouping by counting sort, staging/dequant rings, PLE history pair advance.
-/
set_option linter.unusedVariables false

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

theorem widths : D = 10240 ∧ 2 * 256 = 512 ∧ 24 * 256 = ZV ∧ 4 * 128 = 512 ∧ 2 * ZV = 12288 ∧ 2 * 640 = 1280 ∧
    2 * HV = 96 := by
  constructor <;> first | rfl | (constructor <;> first | rfl | (constructor <;> first | rfl | (constructor <;> first | rfl | (constructor <;> first | rfl | (constructor <;> rfl)))))

theorem alpha_beta_columns (t c : Nat) (hc : c < HV) :
    t * (2 * HV) + c < t * (2 * HV) + HV ∧ t * (2 * HV) + HV + c < (t + 1) * (2 * HV) := by
  unfold HV at *; constructor <;> omega

-- § The bump allocator

/-- Round up to next multiple of 256 with 256 bytes headroom. -/
def rounded (bytes : Nat) : Nat := (bytes + 511) / 256 * 256

theorem rounded_aligned (b : Nat) : rounded b % 256 = 0 := by
  unfold rounded; omega

theorem rounded_headroom (b : Nat) : b + 256 ≤ rounded b := by
  unfold rounded; omega

/-- Bump-allocate: returns new cursor or none on overflow. -/
def take (cap cur bytes : Nat) : Option Nat := if cur + rounded bytes > cap then none else some (cur + rounded bytes)

theorem take_within (cap used b u' : Nat) (h : take cap used b = some u') : u' ≤ cap ∧ used < u' := by
  simp only [take] at h
  split at h
  · cases h
  · have hr := rounded_headroom b; simp at h; subst h; omega

theorem takes_disjoint (cap used b u' : Nat) (h : take cap used b = some u') : used + rounded b = u' := by
  unfold take at h; split at h <;> simp_all

/-- Sequentially allocate from a list of buffer sizes. -/
def takeAll (cap : Nat) : Nat → List Nat → Option Nat
  | cur, [] => some cur
  | cur, b :: bs => match take cap cur b with
    | none => none
    | some u => takeAll cap u bs

/-- Count-only replay: sum rounded sizes, no overflow check. -/
def countAll : Nat → List Nat → Nat
  | acc, [] => acc
  | acc, b :: bs => countAll (acc + rounded b) bs

theorem init_uses_count (cap used : Nat) (bs : List Nat) (u : Nat) (h : takeAll cap used bs = some u) :
    u = countAll used bs := by
  induction bs generalizing used with
  | nil => simp only [takeAll, countAll] at h ⊢; injection h with h; exact h.symm
  | cons b bs ih =>
    simp only [takeAll] at h
    split at h
    · exact absurd h (by simp)
    · rename_i u' hu
      simp only [countAll]
      have hd := takes_disjoint cap used b u' hu
      rw [← hd] at h
      exact ih _ h

theorem count_fits (bs : List Nat) (used slack : Nat) :
    takeAll (countAll used bs + slack) used bs = some (countAll used bs) := by
  suffices ∀ c, countAll used bs ≤ c → takeAll c used bs = some (countAll used bs) from this _ (by omega)
  induction bs generalizing used with
  | nil => intro c _; rfl
  | cons b bs ih =>
    intro c hc
    have mono : ∀ (xs : List Nat) u, u ≤ countAll u xs := by
      intro xs; induction xs with
      | nil => intro u; exact Nat.le_refl _
      | cons x xs ihx => intro u; exact Nat.le_trans (by omega) (ihx _)
    simp only [countAll] at hc ⊢
    have h1 := mono bs (used + rounded b)
    simp only [takeAll, take]
    have : ¬ (used + rounded b > c) := by omega
    simp [this]
    exact ih _ c hc

theorem slack_value : 8 * 2 ^ 20 = 8388608 := by native_decide

-- § Chunks

/-- Build chunk sizes: each chunk takes min(T, remaining) tokens. -/
def chunkAux (T : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem =>
    match rem with
    | 0 => []
    | _ + 1 => min T (rem) :: chunkAux T fuel (rem - min T rem)

theorem chunks_cover (T : Nat) (hT : 0 < T) (fuel r : Nat) (hf : r ≤ fuel) :
    (chunkAux T fuel r).foldl (· + ·) 0 = r := by
  suffices ∀ acc, (chunkAux T fuel r).foldl (· + ·) acc = acc + r from by
    have := this 0; simp at this; exact this
  induction fuel generalizing r with
  | zero => intro acc; have : r = 0 := Nat.eq_zero_of_le_zero hf; subst this; rfl
  | succ f ih =>
    intro acc; simp only [chunkAux]
    match r with
    | 0 => simp
    | r + 1 =>
      simp only [List.foldl_cons]
      rw [ih (r + 1 - min T (r + 1)) (by omega)]
      omega

theorem chunk_le_T (T fuel r : Nat) : ∀ c ∈ chunkAux T fuel r, c ≤ T := by
  induction fuel generalizing r with
  | zero => simp [chunkAux]
  | succ f ih =>
    intro c hc; unfold chunkAux at hc
    match r with
    | 0 => simp at hc
    | r + 1 =>
      simp only [List.mem_cons] at hc
      rcases hc with rfl | hc
      · exact Nat.min_le_left T (r + 1)
      · exact ih _ c hc

theorem chunk_example : chunkAux 256 1000 1000 = [256, 256, 256, 232] := by native_decide

theorem chunk_positions (pos0 c0 T : Nat) : (pos0 + c0) + T = pos0 + (c0 + T) := Nat.add_assoc pos0 c0 T

-- § PLE history pair

/-- Shift the two-token predecessor window by one token. -/
def advancePrev (p : Int × Int) (tok : Int) : Int × Int := (Prod.snd p, tok)

theorem prev_after (p : Int × Int) (xs : List Int) (a b : Int) :
    (xs ++ [a, b]).foldl advancePrev p = (a, b) := by
  induction xs generalizing p with
  | nil => simp [advancePrev]
  | cons x xs ih => simp only [List.cons_append, List.foldl_cons]; exact ih _

theorem prev_same_when_disabled (p : Int × Int) (xs : List Int) :
    xs.foldl advancePrev p = xs.foldl (fun q t => (q.2, t)) p := by rfl

-- § Layer structure

/-- Name of the attention block for a layer's first half. -/
def halfZero : Bool → String
  | true => "QSA"
  | false => "GDN"

theorem layer_counters (flags : List Bool) :
    (flags.filter id).length + (flags.filter (fun b => !b)).length = flags.length := by
  induction flags with
  | nil => rfl
  | cons b bs ih =>
    cases b <;> simp [List.filter_cons, List.length_cons] <;> omega

theorem gdn_layout (S HV ch dconv : Nat) : S * HV * S + ch * (dconv - 1) - S * HV * S = ch * (dconv - 1) := by
  rw [Nat.add_comm (S * HV * S)]; exact Nat.add_sub_cancel _ _

-- § MoE grouping

/-- Count pairs routed to expert e (using qualified List.filter). -/
def cnt (ids : List Nat) (e : Nat) : Nat := (List.filter (· == e) ids).length

/-- Sum f(i) for i in 0..n-1 (Nat.succ pattern). -/
def sumBelow (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | Nat.succ n => sumBelow f n + f n

theorem sumBelow_indicator (x n : Nat) (h : x < n) : sumBelow (fun e => if x = e then 1 else 0) n = 1 := by
  induction n with
  | zero => exact absurd h (Nat.not_lt_zero _)
  | succ k ih =>
    unfold sumBelow
    by_cases hxk : x = k
    · subst hxk
      suffices sumBelow (fun e => if x = e then 1 else 0) x = 0 by simp [this]
      have aux : ∀ m, m ≤ x → sumBelow (fun e => if x = e then 1 else 0) m = 0 := by
        intro m hm; induction m with
        | zero => rfl
        | succ j ihj => unfold sumBelow; simp [show ¬(x = j) by omega, ihj (by omega)]
      exact aux x (Nat.le_refl x)
    · simp [hxk]; exact ih (by omega)

theorem sumBelow_add (f g : Nat → Nat) (n : Nat) : sumBelow (fun e => f e + g e) n = sumBelow f n + sumBelow g n := by
  induction n with
  | zero => simp [sumBelow]
  | succ k ih => simp only [sumBelow]; rw [ih]; omega

theorem counts_total (ids : List Nat) (h : ∀ x ∈ ids, x < NE) : sumBelow (cnt ids) NE = ids.length := by
  induction ids with
  | nil =>
    suffices ∀ m, sumBelow (cnt []) m = 0 from by simpa using this NE
    intro m; induction m with
    | zero => rfl
    | succ k ih => unfold sumBelow; rw [ih]; simp [cnt]
  | cons x xs ih =>
    have hx := h x (by simp)
    have hcnt : cnt (x :: xs) = fun e => (if x = e then 1 else 0) + cnt xs e := by
      funext e; simp only [cnt, List.filter_cons]
      by_cases he : x = e <;> simp [he, beq_iff_eq] <;> omega
    rw [hcnt, sumBelow_add, sumBelow_indicator x NE hx]
    rw [ih (fun y hy => h y (by simp [hy]))]
    simp; omega

/-- Offset of expert e's band (point-free application). -/
def off (ids : List Nat) : Nat → Nat := sumBelow (cnt ids)

theorem off_succ (ids : List Nat) (e : Nat) : off ids (e + 1) = off ids e + cnt ids e := by
  simp only [off, sumBelow]

theorem src_token (T i : Nat) (hi : i < T * K) : i / K < T := by
  unfold K at *; exact Nat.div_lt_of_lt_mul (by linarith)

/-- Range check for expert ids (split decides). -/
def idOk (e : Int) : Bool := decide (0 ≤ e) && decide (e < (NE : Int))

theorem idOk_bounds : idOk (-1) = false ∧ idOk 512 = false ∧ idOk 0 = true ∧ idOk 511 = true := by
  simp only [idOk, NE]; native_decide

-- § Staging and dequant rings

/-- Staging slot: round-robin via Nat.mod. -/
def stageSlot : Nat → Nat := (· % STAGE)

theorem stage_distinct (i j : Nat) (hij : i < j) (hw : j < i + STAGE) : stageSlot i ≠ stageSlot j := by
  unfold stageSlot at *; simp only [STAGE] at *; omega

theorem lookahead_fits : STAGE - 1 + 1 = STAGE := by unfold STAGE; rfl

theorem dq_alternates (j : Nat) : j % DQ ≠ (j + 1) % DQ := by unfold DQ; omega

theorem qsa_batches (T : Nat) (_hT : T ≤ 256) :
    (chunkAux 256 T T).foldl (· + ·) 0 = T ∧ (chunkAux 32 T T).foldl (· + ·) 0 = T := by
  exact ⟨chunks_cover 256 (by omega) T T (Nat.le_refl _), chunks_cover 32 (by omega) T T (Nat.le_refl _)⟩

theorem selection_cap : min 32768 (2048 + 4 - 1) = 2051 := by native_decide

end Ref.Prefill

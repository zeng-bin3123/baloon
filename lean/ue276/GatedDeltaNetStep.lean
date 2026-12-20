/-! gated_delta_net_step: GDN decode step recurrence, conv, norms, gates. -/
namespace Ref.GdnStep

/-- Inner product truncated to the shorter list. -/
def dot (xs ys : List Int) : Int := match xs, ys with
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

theorem lin_bound {a b A B : Nat} (ha : a < A) (hb : b < B) : a * B + b < A * B := by
  have h1 : (a + 1) * B ≤ A * B := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul] at h1; omega

theorem dot_scale_left (g : Int) (s k : List Int) :
    dot (s.map (· * g)) k = g * dot s k := by
  induction s generalizing k with
  | nil => simp [dot]
  | cons a s ih =>
    cases k with
    | nil => simp [dot]
    | cons b k => simp only [List.map, dot, ih]; ring

/-- Linearised address in the (S, h_v, S) state tensor. -/
def stateIdx (sz hv i h j : Nat) : Nat := (i * hv + h) * sz + j

theorem col_addr_eq (S hv i h j : Nat) :
    h * S + j + i * (hv * S) = stateIdx S hv i h j := by
  unfold stateIdx; ring_nf

theorem stateIdx_lt {S hv i h j : Nat} (hi : i < S) (hh : h < hv) (hj : j < S) :
    stateIdx S hv i h j < S * hv * S := by
  unfold stateIdx
  have h1 : i * hv + h < S * hv := lin_bound hi hh
  exact lin_bound h1 hj

theorem stateIdx_inj {S hv i h j i' h' j' : Nat} (hh : h < hv) (hh' : h' < hv)
    (hj : j < S) (hj' : j' < S)
    (heq : stateIdx S hv i h j = stateIdx S hv i' h' j') : i = i' ∧ h = h' ∧ j = j' := by
  unfold stateIdx at heq
  have hS : 0 < S := by omega
  have hV : 0 < hv := by omega
  have m1 : ((i * hv + h) * S + j) % S = j := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
  have m2 : ((i' * hv + h') * S + j') % S = j' := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj']
  have hjj : j = j' := by rw [← m1, ← m2, heq]
  subst hjj
  have e2 : i * hv + h = i' * hv + h' := Nat.eq_of_mul_eq_mul_right hS (by omega)
  have n1 : (h + i * hv) % hv = h := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh]
  have n2 : (h' + i' * hv) % hv = h' := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh']
  have hhh : h = h' := by rw [← n1, ← n2, Nat.add_comm h, Nat.add_comm h', e2]
  subst hhh
  exact ⟨Nat.eq_of_mul_eq_mul_right hV (by omega), rfl, rfl⟩

/-- Threads per block along the j axis. -/
abbrev JTHREADS : Nat := 32
/-- Value heads per block (kept at 1). -/
abbrev MAX_H : Nat := 1

/-- Blocks in x: ceil(S / JTHREADS). -/
def gridX (n : Nat) : Nat := (n + JTHREADS - 1) / JTHREADS
/-- Blocks in y: ceil(hv / MAX_H). -/
def gridY (n : Nat) : Nat := (n + MAX_H - 1) / MAX_H

theorem grid_covers_columns {S j : Nat} (hj : j < S) :
    ∃ bx tx, bx < gridX S ∧ tx < JTHREADS ∧ bx * JTHREADS + tx = j := by
  refine ⟨j / 32, j % 32, ?_, ?_, ?_⟩
  · unfold gridX; omega
  · omega
  · omega

theorem gridY_eq_heads (hv : Nat) : gridY hv = hv := by unfold gridY MAX_H; omega
theorem gridX_threads_ge (S : Nat) : S ≤ gridX S * JTHREADS := by unfold gridX JTHREADS; omega
theorem real_geometry_blocks : gridX 128 = 4 ∧ gridY 48 = 48 ∧ gridX 128 * gridY 48 = 192 := by
  unfold gridX gridY JTHREADS MAX_H; omega

/-- Modulo pairing of value head h to q/k head. -/
def srcHead (h hk : Nat) : Nat := Nat.mod h hk
theorem srcHead_lt {h hk : Nat} (hk0 : 0 < hk) : srcHead h hk < hk := by
  exact Nat.mod_lt h hk0

/-- Element-wise scaling. -/
def decay (dec : Int) (s : List Int) : List Int := s.map (fun x => x * dec)
/-- Rank-1 state update s_i + k_i * d. -/
def rank1 (s k : List Int) (d : Int) : List Int :=
  List.zipWith (fun si ki => si + ki * d) s k

/-- Full column step: decay → contract → rank-1 update → readout. -/
def colUpdate (dec beta v : Int) (s k q : List Int) : List Int × Int :=
  let sd := decay dec s
  let sk := dot sd k
  let d := (v - sk) * beta
  let s' := rank1 sd k d
  (s', dot s' q)

theorem decay_before_contract (dec : Int) (s k : List Int) :
    dot (decay dec s) k = dec * dot s k := by exact dot_scale_left dec s k

theorem decay_length (dec : Int) (s : List Int) : (decay dec s).length = s.length :=
  List.length_map ..

theorem rank1_length (s k : List Int) (d : Int) (h : s.length = k.length) :
    (rank1 s k d).length = s.length := by unfold rank1; simp [h]

theorem readout_uses_updated (dec beta v : Int) (s k q : List Int) :
    (colUpdate dec beta v s k q).2 = dot (colUpdate dec beta v s k q).1 q := by rfl

theorem zipWith_fst (t k : List Int) (h : t.length = k.length) :
    List.zipWith (fun a _ => a) t k = t := by
  induction t generalizing k with
  | nil => rfl
  | cons a t ih =>
    match k, h with
    | _ :: k, h => simp only [List.zipWith]; exact congrArg _ (ih k (by simpa using h))

theorem zero_beta_is_decay (dec v : Int) (s k q : List Int) (h : s.length = k.length) :
    (colUpdate dec 0 v s k q).1 = decay dec s := by
  simp only [colUpdate, rank1, Int.mul_zero, Int.add_zero]
  exact zipWith_fst _ _ (by rw [decay_length]; exact h)

/-- Conv output: dot of (state ++ [newest], weights). -/
def convOut (st w : List Int) (x : Int) : Int :=
  let window := st ++ [x]
  dot window w

/-- Conv state slide: drop oldest, append newest. -/
def convSlide (st : List Int) (x : Int) : List Int :=
  List.tail st ++ [x]

theorem convSlide_length {st : List Int} (h : st ≠ []) (x : Int) :
    (convSlide st x).length = st.length := by
  match st, h with
  | _ :: t, _ => simp [convSlide]

theorem convSlide_last (st : List Int) (x : Int) :
    (convSlide st x).getLast? = some x := by unfold convSlide; simp

theorem convOut_four (a b c x w0 w1 w2 w3 : Int) :
    convOut [a, b, c] [w0, w1, w2, w3] x = a * w0 + (b * w1 + (c * w2 + (x * w3 + 0))) := by
  simp [convOut, dot]

/-- Softplus with overflow guard. -/
def softplusBranch (f : Int → Int) (x : Int) : Int :=
  if 20 < x then x else f x

theorem softplus_large {f : Int → Int} {x : Int} (h : x > 20) : softplusBranch f x = x := by
  unfold softplusBranch; split <;> omega

/-- Host launch guard for gdn_step. -/
def stepLaunches (sz hk hv : Int) : Bool :=
  sz > 0 && hk > 0 && hv > 0 && sz ≤ 128

theorem stepLaunches_bounds {S hk hv : Int} (h : stepLaunches S hk hv = true) :
    0 < S ∧ S ≤ 128 ∧ 0 < hk ∧ 0 < hv := by
  unfold stepLaunches at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; omega

/-- Host launch guard for gdn_l2_norm. -/
def l2Launches (r c : Int) : Bool :=
  r > 0 && c > 0 && c ≤ 1024

theorem l2Launches_bounds {r c : Int} (h : l2Launches r c = true) : 0 < c ∧ c ≤ 1024 := by
  unfold l2Launches at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; omega

theorem beta_gate_covers (n : Nat) : n ≤ (n + 127) / 128 * 128 := Nat.le_of_lt_succ (by omega)

end Ref.GdnStep

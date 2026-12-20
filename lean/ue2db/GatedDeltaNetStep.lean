/-! GDN recurrence, conv, norms, sigmoid, launch geometry. -/
namespace Ref.GdnStep

def dot (xs ys : List Int) : Int :=
  match xs, ys with
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

theorem lin_bound {a b A B : Nat} (ha : a < A) (hb : b < B) : a * B + b < A * B := by
  nlinarith

theorem dot_scale_left (g : Int) (s k : List Int) :
    dot (s.map (· * g)) k = g * dot s k := by
  induction s generalizing k with
  | nil => simp [dot]
  | cons a s ih => match k with | [] => simp [dot] | b :: k => simp only [List.map, dot, ih]; ring

def stateIdx (S hv i h j : Nat) : Nat :=
  let row := i * hv + h
  row * S + j

theorem col_addr_eq (S hv i h j : Nat) :
    h * S + j + i * (hv * S) = stateIdx S hv i h j := by
  simp only [stateIdx]; ring

theorem stateIdx_lt {S hv i h j : Nat} (hi : i < S) (hh : h < hv) (hj : j < S) :
    stateIdx S hv i h j < S * hv * S := by
  simp only [stateIdx]
  have h1 : i * hv + h < S * hv := by
    calc i * hv + h < i * hv + hv := by omega
    _ = (i + 1) * hv := by ring
    _ ≤ S * hv := by exact Nat.mul_le_mul_right _ (by omega)
  calc (i * hv + h) * S + j < (i * hv + h) * S + S := by omega
  _ = (i * hv + h + 1) * S := by ring
  _ ≤ S * hv * S := by exact Nat.mul_le_mul_right _ (by omega)

theorem stateIdx_inj {S hv i h j i' h' j' : Nat} (hh : h < hv) (hh' : h' < hv)
    (hj : j < S) (hj' : j' < S)
    (heq : stateIdx S hv i h j = stateIdx S hv i' h' j') : i = i' ∧ h = h' ∧ j = j' := by
  simp only [stateIdx] at heq
  have hS : 0 < S := by omega
  have hv0 : 0 < hv := by omega
  have hmod_j : ((i * hv + h) * S + j) % S = j := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
  have hmod_j' : ((i' * hv + h') * S + j') % S = j' := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj']
  have hjj : j = j' := by rw [← hmod_j, ← hmod_j', heq]
  subst hjj
  have e1 : i * hv + h = i' * hv + h' := by nlinarith
  have hmod_h : (h + i * hv) % hv = h := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh]
  have hmod_h' : (h' + i' * hv) % hv = h' := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh']
  have hhh : h = h' := by
    rw [← hmod_h, ← hmod_h']; congr 1; omega
  subst hhh
  exact ⟨by nlinarith, rfl, rfl⟩

def JTHREADS : Nat := 32
def MAX_H : Nat := 1

def gridX (sz : Nat) : Nat := (sz + JTHREADS - 1) / JTHREADS
def gridY (hv : Nat) : Nat := hv / MAX_H + if hv % MAX_H > 0 then 1 else 0

theorem grid_covers_columns {S j : Nat} (hj : j < S) :
    ∃ bx tx, bx < gridX S ∧ tx < JTHREADS ∧ bx * JTHREADS + tx = j := by
  refine ⟨j / 32, j % 32, ?_, ?_, ?_⟩
  · simp only [gridX, JTHREADS]; omega
  · simp only [JTHREADS]; exact Nat.mod_lt _ (by omega)
  · simp only [JTHREADS]; omega

theorem gridY_eq_heads (hv : Nat) : gridY hv = hv := by
  simp only [gridY, MAX_H, Nat.div_one, Nat.mod_one]; rfl

theorem gridX_threads_ge (S : Nat) : S ≤ gridX S * JTHREADS := by
  simp only [gridX, JTHREADS]; omega

theorem real_geometry_blocks : gridX 128 = 4 ∧ gridY 48 = 48 ∧ gridX 128 * gridY 48 = 192 := by
  simp [gridX, gridY, JTHREADS, MAX_H]

def srcHead (h hk : Nat) : Nat := Nat.mod h hk

theorem srcHead_lt {h hk : Nat} (hk0 : 0 < hk) : srcHead h hk < hk := by
  exact Nat.mod_lt h hk0

def decay (dec : Int) (s : List Int) : List Int := s.map (fun x => x * dec)

def rank1 (s k : List Int) (d : Int) : List Int :=
  List.zipWith (fun si ki => si + ki * d) s k

def colUpdate (dec beta v : Int) (s k q : List Int) : List Int × Int :=
  let sd := decay dec s
  let sk := dot sd k
  let d := (v - sk) * beta
  let s' := rank1 sd k d
  (s', dot s' q)

theorem decay_before_contract (dec : Int) (s k : List Int) :
    dot (decay dec s) k = dec * dot s k := by exact dot_scale_left dec s k

theorem decay_length (dec : Int) (s : List Int) : (decay dec s).length = s.length := by
  unfold decay; simp

theorem rank1_length (s k : List Int) (d : Int) (h : s.length = k.length) :
    (rank1 s k d).length = s.length := by unfold rank1; simp [h]

theorem readout_uses_updated (dec beta v : Int) (s k q : List Int) :
    (colUpdate dec beta v s k q).2 = dot (colUpdate dec beta v s k q).1 q := by rfl

theorem zipWith_fst (t k : List Int) (h : t.length = k.length) :
    List.zipWith (fun a _ => a) t k = t := by
  induction t generalizing k with
  | nil => rfl
  | cons a t ih =>
    match k with
    | [] => simp at h
    | b :: k =>
      simp [List.zipWith]
      exact ih k (by simpa using h)

theorem zero_beta_is_decay (dec v : Int) (s k q : List Int) (h : s.length = k.length) :
    (colUpdate dec 0 v s k q).1 = decay dec s := by
  simp only [colUpdate, rank1, Int.mul_zero, Int.add_zero]
  exact zipWith_fst _ _ (by rw [decay_length]; exact h)

def convOut (st w : List Int) (x : Int) : Int := dot (List.append st [x]) w

def convSlide (st : List Int) (x : Int) : List Int := List.append st.tail [x]

theorem convSlide_length {st : List Int} (h : st ≠ []) (x : Int) :
    (convSlide st x).length = st.length := by
  match st with | [] => exact absurd rfl h | _ :: t => simp [convSlide, List.tail]

theorem convSlide_last (st : List Int) (x : Int) :
    (convSlide st x).getLast? = some x := by unfold convSlide; simp

theorem convOut_four (a b c x w0 w1 w2 w3 : Int) :
    convOut [a, b, c] [w0, w1, w2, w3] x = a * w0 + (b * w1 + (c * w2 + (x * w3 + 0))) := by rfl

def softplusBranch (f : Int → Int) (x : Int) : Int :=
  if x ≤ 20 then f x else x

theorem softplus_large {f : Int → Int} {x : Int} (h : x > 20) : softplusBranch f x = x := by
  simp only [softplusBranch]; split <;> omega

def stepLaunches (sz hk hv : Int) : Bool := sz ≤ 128 && 0 < sz && 0 < hk && 0 < hv

theorem stepLaunches_bounds {S hk hv : Int} (h : stepLaunches S hk hv = true) :
    0 < S ∧ S ≤ 128 ∧ 0 < hk ∧ 0 < hv := by
  simp only [stepLaunches, Bool.and_eq_true, decide_eq_true_eq] at h; omega

def l2Launches (rows cols : Int) : Bool := cols ≤ 1024 && 0 < cols && 0 < rows

theorem l2Launches_bounds {r c : Int} (h : l2Launches r c = true) : 0 < c ∧ c ≤ 1024 := by
  simp only [l2Launches, Bool.and_eq_true, decide_eq_true_eq] at h; omega

theorem beta_gate_covers (n : Nat) : n ≤ (n + 127) / 128 * 128 := by
  suffices h : n ≤ (n + 127) / 128 * 128 from h; omega

end Ref.GdnStep

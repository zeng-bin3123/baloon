/-! Warp-per-(head,column) GDN step: register sharding, validation. -/
namespace Ref.NativeGdn

def laneRow (r l : Nat) : Nat := 32 * r + l

theorem laneRow_cover {i : Nat} (hi : i < 128) : ∃ r l, r < 4 ∧ l < 32 ∧ laneRow r l = i := by
  exact ⟨i / 32, i % 32, by omega, by exact Nat.mod_lt _ (by omega), by simp [laneRow]; omega⟩

theorem laneRow_unique {r l r' l' : Nat} (hl : l < 32) (hl' : l' < 32)
    (h : laneRow r l = laneRow r' l') : r = r' ∧ l = l' := by
  simp only [laneRow] at h; constructor <;> omega

theorem laneRow_lt {r l : Nat} (hr : r < 4) (hl : l < 32) : laneRow r l < 128 := by
  simp only [laneRow]; omega

def colOf (z y : Nat) : Nat := 4 * z + y

theorem colOf_cover {c : Nat} (hc : c < 128) : ∃ z y, z < 128 / 4 ∧ y < 4 ∧ colOf z y = c := by
  exact ⟨c / 4, c % 4, by omega, by exact Nat.mod_lt _ (by omega), by simp [colOf]; omega⟩

theorem colOf_unique {z y z' y' : Nat} (hy : y < 4) (hy' : y' < 4)
    (h : colOf z y = colOf z' y') : z = z' ∧ y = y' := by
  simp only [colOf] at h; constructor <;> omega

theorem state_addr_lt {i head col hv : Nat} (hi : i < 128) (hh : head < hv) (hc : col < 128) :
    (i * hv + head) * 128 + col < 128 * hv * 128 := by nlinarith

def dot (xs ys : List Int) : Int :=
  match xs, ys with
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

def sum (xs : List Int) : Int :=
  match xs with
  | [] => 0
  | a :: rest => a + sum rest

theorem dot_append (a b c d : List Int) (h : a.length = c.length) :
    dot (a ++ b) (c ++ d) = dot a c + dot b d := by
  induction a generalizing c with
  | nil => match c with | [] => simp [dot] | _ :: _ => simp at h
  | cons x a ih =>
    match c with
    | [] => simp at h
    | y :: c =>
      simp only [List.cons_append, dot]
      have : a.length = c.length := by simpa using h
      rw [ih c this]; ring

theorem sum_partials (parts : List (List Int × List Int))
    (h : ∀ p ∈ parts, p.1.length = p.2.length) :
    sum (parts.map (fun p => dot p.1 p.2)) =
      dot (parts.flatMap (·.1)) (parts.flatMap (·.2)) := by
  induction parts with
  | nil => simp [sum, dot]
  | cons p ps ih =>
    simp only [List.map, sum, List.flatMap_cons]
    rw [ih (fun q hq => h q (List.mem_cons.mpr (Or.inr hq)))]
    rw [dot_append _ _ _ _ (h p (List.mem_cons.mpr (Or.inl rfl)))]

def shardUpdate (g delta : Int) (s k : List Int) : List Int :=
  List.zipWith (fun si ki => g * si + ki * delta) s k

theorem shardUpdate_append (g d : Int) (s1 s2 k1 k2 : List Int) (h : s1.length = k1.length) :
    shardUpdate g d (s1 ++ s2) (k1 ++ k2) = shardUpdate g d s1 k1 ++ shardUpdate g d s2 k2 := by
  simp only [shardUpdate]; exact List.zipWith_append h

def validSpan (umax p n : Nat) : Bool := p ≠ 0 && p % 4 == 0 && n ≤ umax - p

theorem validSpan_no_overflow {umax p n : Nat} (hp : p ≤ umax) (h : validSpan umax p n = true) :
    p + n ≤ umax := by
  simp only [validSpan, Bool.and_eq_true, bne_iff_ne, beq_iff_eq, decide_eq_true_eq] at h; omega

def overlap (a an b bn : Nat) : Bool :=
  decide (a < b + bn) && decide (b < a + an)

theorem overlap_symm (a an b bn : Nat) : overlap a an b bn = overlap b bn a an := by
  simp only [overlap, Bool.and_comm]

theorem overlap_adjacent (a an bn : Nat) : overlap a an (a + an) bn = false := by
  simp only [overlap]
  rw [show decide (a + an < a + an) = false from by simp]
  simp

theorem disjoint_no_common {a an b bn x : Nat} (h : overlap a an b bn = false)
    (hxa : a ≤ x ∧ x < a + an) (hxb : b ≤ x ∧ x < b + bn) : False := by
  simp only [overlap, Bool.and_eq_false_iff, decide_eq_false_iff_not, not_lt] at h
  rcases h with h | h <;> omega

def shapeOk (sz hk hv : Nat) : Bool := sz == 128 && hk > 0 && hv > 0 && hv ≤ 65535 && hv % hk == 0

theorem shapeOk_heads {S hk hv h : Nat} (hs : shapeOk S hk hv = true) :
    hv ≤ 65535 ∧ h % hk < hk := by
  simp only [shapeOk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hs
  obtain ⟨⟨⟨⟨_, hk0⟩, _⟩, hvle⟩, _⟩ := hs
  exact ⟨hvle, Nat.mod_lt _ hk0⟩

theorem state_bytes_real : 128 * 128 * 48 * 4 = 3145728 := by norm_num

end Ref.NativeGdn

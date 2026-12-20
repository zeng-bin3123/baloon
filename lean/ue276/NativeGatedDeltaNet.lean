/-! native_gated_delta_net: warp-per-(head,column) GDN step, host validation. -/
namespace Ref.NativeGdn

/-- Row in register slot r of lane l. -/
def laneRow (r l : Nat) : Nat := l + r * 32

theorem laneRow_cover {i : Nat} (hi : i < 128) : ∃ r l, r < 4 ∧ l < 32 ∧ laneRow r l = i := by
  refine ⟨i / 32, i % 32, ?_, ?_, ?_⟩
  · omega
  · omega
  · unfold laneRow; omega

theorem laneRow_unique {r l r' l' : Nat} (hl : l < 32) (hl' : l' < 32)
    (h : laneRow r l = laneRow r' l') : r = r' ∧ l = l' := by
  unfold laneRow at h; constructor <;> omega

theorem laneRow_lt {r l : Nat} (hr : r < 4) (hl : l < 32) : laneRow r l < 128 := by
  unfold laneRow; omega

/-- Column owned by block z, warp y. -/
def colOf (z y : Nat) : Nat := y + z * 4

theorem colOf_cover {c : Nat} (hc : c < 128) : ∃ z y, z < 128 / 4 ∧ y < 4 ∧ colOf z y = c := by
  refine ⟨c / 4, c % 4, ?_, ?_, ?_⟩
  · omega
  · omega
  · unfold colOf; omega

theorem colOf_unique {z y z' y' : Nat} (hy : y < 4) (hy' : y' < 4)
    (h : colOf z y = colOf z' y') : z = z' ∧ y = y' := by
  unfold colOf at h; constructor <;> omega

theorem state_addr_lt {i head col hv : Nat} (hi : i < 128) (hh : head < hv) (hc : col < 128) :
    (i * hv + head) * 128 + col < 128 * hv * 128 := by
  have h1 : i * hv + head < 128 * hv := by
    have : (i + 1) * hv ≤ 128 * hv := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.add_mul] at this; omega
  have h2 : (i * hv + head + 1) * 128 ≤ 128 * hv * 128 := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul] at h2; omega

/-- Truncating inner product. -/
def dot (as_ bs_ : List Int) : Int :=
  match as_, bs_ with
  | a :: at_, b :: bt_ => a * b + dot at_ bt_
  | _, _ => 0

/-- Plain list sum (models warp_sum). -/
def sum : List Int → Int
  | [] => 0
  | x :: xs => x + sum xs

theorem dot_append (a b c d : List Int) (h : a.length = c.length) :
    dot (a ++ b) (c ++ d) = dot a c + dot b d := by
  induction a generalizing c with
  | nil =>
    cases c with
    | nil => simp [dot]
    | cons _ _ => simp at h
  | cons x a ih =>
    cases c with
    | nil => simp at h
    | cons y c => simp only [List.cons_append, dot]; linarith [ih c (by simpa using h)]

theorem sum_partials (parts : List (List Int × List Int))
    (h : ∀ p ∈ parts, p.1.length = p.2.length) :
    sum (parts.map (fun p => dot p.1 p.2)) =
      dot (parts.flatMap (·.1)) (parts.flatMap (·.2)) := by
  induction parts with
  | nil => simp [sum, dot]
  | cons p ps ih =>
    have hp : p.1.length = p.2.length := h p (List.mem_cons_self ..)
    have hps : ∀ q ∈ ps, q.1.length = q.2.length := fun q hq => h q (List.mem_cons_of_mem _ hq)
    simp only [List.map, sum, List.flatMap_cons]
    rw [ih hps, dot_append _ _ _ _ hp]

/-- Per-shard update: g*s_i + k_i*delta. -/
def shardUpdate (g delta : Int) (s k : List Int) : List Int :=
  s.zipWith (fun si ki => g * si + ki * delta) k

theorem shardUpdate_append (g d : Int) (s1 s2 k1 k2 : List Int) (h : s1.length = k1.length) :
    shardUpdate g d (s1 ++ s2) (k1 ++ k2) = shardUpdate g d s1 k1 ++ shardUpdate g d s2 k2 := by
  unfold shardUpdate; exact List.zipWith_append h ..

/-- Span validity: non-null, 4-aligned, no overflow. -/
def validSpan (umax p n : Nat) : Bool :=
  p != 0 && p % 4 == 0 && p + n ≤ umax

theorem validSpan_no_overflow {umax p n : Nat} (hp : p ≤ umax) (h : validSpan umax p n = true) :
    p + n ≤ umax := by
  unfold validSpan at h; simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq, decide_eq_true_eq] at h; omega

/-- Half-open interval overlap. -/
def overlap (a an b bn : Nat) : Bool :=
  (a < b + bn) && (b < a + an)

theorem overlap_symm (a an b bn : Nat) : overlap a an b bn = overlap b bn a an := by
  unfold overlap; simp [Bool.and_comm]

theorem overlap_adjacent (a an bn : Nat) : overlap a an (a + an) bn = false := by
  unfold overlap; simp [Nat.lt_irrefl]

theorem disjoint_no_common {a an b bn x : Nat} (h : overlap a an b bn = false)
    (hxa : a ≤ x ∧ x < a + an) (hxb : b ≤ x ∧ x < b + bn) : False := by
  unfold overlap at h; simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not, not_lt] at h
  rcases h with h1 | h1 <;> omega

/-- Launch precondition: S=128, positive heads, divisibility. -/
def shapeOk (sz hk hv : Nat) : Bool :=
  sz == 128 && hk > 0 && hv > 0 && hv ≤ 65535 && hv % hk == 0

theorem shapeOk_heads {S hk hv h : Nat} (hs : shapeOk S hk hv = true) :
    hv ≤ 65535 ∧ h % hk < hk := by
  unfold shapeOk at hs; simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hs
  exact ⟨hs.1.2, Nat.mod_lt h hs.1.1.1.2⟩

theorem state_bytes_real : 128 * 128 * 48 * 4 = 3145728 := by norm_num

end Ref.NativeGdn

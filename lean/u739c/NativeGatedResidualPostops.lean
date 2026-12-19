/-!
# NativeGatedResidualPostops — correctness of the native GR postops
-/
namespace Baloon.NativeGrOps

def vsumFold (xs : List Int) : Int := xs.foldl (· + ·) 0

theorem foldl_shift (xs : List Int) (a : Int) :
    xs.foldl (· + ·) a = a + xs.foldl (· + ·) 0 := by
  induction xs generalizing a with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl]; rw [ih, ih (0 + x)]; omega

def unfusedAcc (xs : List Int) : Int :=
  match xs with
  | [] => 0
  | p :: ps => List.foldl (· + ·) p ps

theorem fused_unfused (ps : List Int) : unfusedAcc ps = vsumFold ps := by
  cases ps with
  | nil => rfl
  | cons p ps =>
    simp only [unfusedAcc, vsumFold, List.foldl]
    rw [foldl_shift ps p, foldl_shift ps (0 + p)]; omega

theorem fma_zero (s x : Int) : s * x + 0 = s * x := by omega

-- § post kernel flat index

theorem post_mod {n c d : Nat} (_hn : 0 < n) (hd : d < n) :
    (c * n + d) % n = d := by
  have : c * n + d = d + n * c := by ring
  rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]

theorem post_div {n c d : Nat} (hn : 0 < n) (hd : d < n) :
    (c * n + d) / n = c := by
  have : c * n + d = d + c * n := by ring
  rw [this, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hd, Nat.zero_add]

theorem post_unique {n s1 c1 s2 c2 : Nat} (hn : 0 < n) (hc1 : c1 < n) (hc2 : c2 < n)
    (h : s1 * n + c1 = s2 * n + c2) : s1 = s2 ∧ c1 = c2 := by
  have hm1 := @post_mod n s1 c1 hn hc1
  have hm2 := @post_mod n s2 c2 hn hc2
  have hd1 := @post_div n s1 c1 hn hc1
  have hd2 := @post_div n s2 c2 hn hc2
  have heqm : (s1 * n + c1) % n = (s2 * n + c2) % n := by rw [h]
  have heqd : (s1 * n + c1) / n = (s2 * n + c2) / n := by rw [h]
  rw [hm1, hm2] at heqm
  rw [hd1, hd2] at heqd
  exact ⟨heqd, heqm⟩

def validShape (n hc : Nat) : Prop := 0 < n ∧ 0 < hc ∧ n * hc ≤ 2147483647

theorem validShape_pos {n hc : Nat} (h : validShape n hc) : 0 < n * hc :=
  Nat.mul_pos h.1 h.2.1

theorem post_grid (m : Nat) : m ≤ ((m + 255) / 256) * 256 := by omega
theorem prod_blocks : (10240 + 255) / 256 = 40 := by decide

end Baloon.NativeGrOps

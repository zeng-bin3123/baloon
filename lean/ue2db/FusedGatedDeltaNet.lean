/-! Fused GDN kernels: step+norm, conv+L2, alpha/beta. -/
namespace Ref.FusedGdn

def dot (xs ys : List Int) : Int :=
  match xs, ys with
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

theorem dot_scale_left (g : Int) (s k : List Int) :
    dot (s.map (· * g)) k = g * dot s k := by
  induction s generalizing k with
  | nil => simp [dot]
  | cons a s ih => match k with | [] => simp [dot] | b :: k => simp only [List.map, dot, ih]; ring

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

def S : Nat := 128
def RG : Nat := 4
def RPG : Nat := 32

def rowOf (rg r : Nat) : Nat := RPG * rg + r

theorem geometry_consistent : RG * RPG = S ∧ S * RG = 512 := by
  constructor <;> rfl

theorem rowOf_cover {i : Nat} (hi : i < S) :
    ∃ rg r, rg < RG ∧ r < RPG ∧ rowOf rg r = i := by
  exact ⟨i / 32, i % 32, by simp [S, RG] at *; omega, by simp [RPG]; omega,
         by simp only [rowOf, RPG]; omega⟩

theorem rowOf_unique {rg r rg' r' : Nat} (hr : r < RPG) (hr' : r' < RPG)
    (h : rowOf rg r = rowOf rg' r') : rg = rg' ∧ r = r' := by
  simp only [rowOf, RPG] at *; constructor <;> omega

theorem rowOf_lt {rg r : Nat} (hrg : rg < RG) (hr : r < RPG) : rowOf rg r < S := by
  simp only [rowOf, RG, RPG, S] at *; omega

theorem four_partials (s0 s1 s2 s3 k0 k1 k2 k3 : List Int)
    (h0 : s0.length = k0.length) (h1 : s1.length = k1.length) (h2 : s2.length = k2.length) :
    dot (s0 ++ s1 ++ s2 ++ s3) (k0 ++ k1 ++ k2 ++ k3) =
      dot s0 k0 + dot s1 k1 + dot s2 k2 + dot s3 k3 := by
  rw [dot_append _ _ _ _ (by simp [h0, h1, h2])]
  rw [dot_append _ _ _ _ (by simp [h0, h1])]
  rw [dot_append _ _ _ _ h0]

def twoPassCol (g beta v : Int) (s k : List Int) : List Int :=
  let sd := s.map (· * g)
  let sk := dot sd k
  let d := (v - sk) * beta
  List.zipWith (fun a b => a + b * d) sd k

def fusedCol (g beta v : Int) (s k : List Int) : List Int :=
  let sk := dot s k
  let delta := (v - g * sk) * beta
  List.zipWith (fun a b => g * a + b * delta) s k

theorem zipWith_map_left (f : Int → Int) (F : Int → Int → Int) (s k : List Int) :
    List.zipWith F (s.map f) k = List.zipWith (fun a b => F (f a) b) s k := by
  induction s generalizing k with
  | nil => rfl
  | cons a s ih => match k with | [] => rfl | b :: k => simp [List.zipWith]; exact ih k

theorem fused_eq_twoPass (g beta v : Int) (s k : List Int) :
    fusedCol g beta v s k = twoPassCol g beta v s k := by
  simp only [twoPassCol, fusedCol, dot_scale_left]
  rw [zipWith_map_left]; congr 1; funext a b; ring

theorem fused_readout_eq (g beta v : Int) (s k q : List Int) :
    dot (fusedCol g beta v s k) q = dot (twoPassCol g beta v s k) q := by
  congr 1; exact fused_eq_twoPass g beta v s k

def histShift (h : Int × Int × Int) (x : Int) : Int × Int × Int :=
  Prod.mk h.2.1 (Prod.mk h.2.2 x)

def convSum (h : Int × Int × Int) (x w0 w1 w2 w3 : Int) : Int :=
  w0 * h.1 + w1 * h.2.1 + w2 * h.2.2 + w3 * x

theorem histShift_three (h : Int × Int × Int) (a b c : Int) :
    histShift (histShift (histShift h a) b) c = (a, b, c) := by rfl

def isQkChannel (qkHeads c : Nat) : Bool :=
  decide (c / 128 < qkHeads)

theorem qk_by_block {qkHeads b t : Nat} (ht : t < 128) :
    isQkChannel qkHeads (b * 128 + t) = decide (b < qkHeads) := by
  simp only [isQkChannel]
  congr 1
  rw [Nat.mul_comm]
  rw [Nat.mul_add_div (by omega : 0 < 128)]
  rw [Nat.div_eq_of_lt ht]; simp

def convL2Valid (channels qkHeads : Int) : Bool :=
  channels % 128 == 0 && 0 ≤ qkHeads && qkHeads ≤ channels / 128

theorem convL2Valid_heads {c q : Int} (h : convL2Valid c q = true) : 0 ≤ q ∧ q ≤ c / 128 := by
  simp only [convL2Valid, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h; omega

def abRow (hv row : Nat) : Bool × Nat :=
  if hv ≤ row then (true, row - hv) else (false, row)

theorem abRow_lt {hv row : Nat} (h : row < 2 * hv) : (abRow hv row).2 < hv := by
  simp only [abRow]; split <;> omega

theorem abRow_pair (hv r : Nat) (hr : r < hv) :
    abRow hv r = (false, r) ∧ abRow hv (hv + r) = (true, r) := by
  constructor <;> simp only [abRow] <;> split <;> simp_all <;> omega

theorem ab_grid_covers (hv : Nat) : 2 * hv ≤ (2 * hv + 7) / 8 * 8 := by
  suffices h : 2 * hv ≤ (2 * hv + 7) / 8 * 8 from h; omega

def lowHalf (w : Nat) : Nat := w % (2 ^ 16) * (2 ^ 16)
def highHalf (w : Nat) : Nat := w / (2 ^ 16) * (2 ^ 16)

theorem halves_aligned (w : Nat) : lowHalf w % 2 ^ 16 = 0 ∧ highHalf w % 2 ^ 16 = 0 :=
  ⟨Nat.mul_mod_left _ _, Nat.mul_mod_left _ _⟩

theorem halves_reconstruct (w : Nat) : highHalf w + lowHalf w / 2 ^ 16 = w := by
  simp only [lowHalf, highHalf, Nat.mul_div_cancel _ (by norm_num : (0:Nat) < 2^16)]
  omega

theorem step_norm_heads_valid {hk h : Nat} (hk0 : 0 < hk) :
    h % hk < hk := by exact Nat.mod_lt h hk0

end Ref.FusedGdn

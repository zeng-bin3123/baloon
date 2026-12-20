/-! fused_gated_delta_net: fused GDN kernels at S=128 geometry. -/
namespace Ref.FusedGdn

/-- Truncating inner product. -/
def dot : List Int → List Int → Int
  | x :: xs, y :: ys => x * y + dot xs ys
  | [], _ => 0
  | _, [] => 0

theorem dot_scale_left (g : Int) (s k : List Int) :
    dot (s.map (· * g)) k = g * dot s k := by
  induction s generalizing k with
  | nil => simp [dot]
  | cons a s ih =>
    cases k with
    | nil => simp [dot]
    | cons b k => simp only [List.map, dot, ih]; ring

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

/-- State dimension. -/
def S : Nat := 128
/-- Number of row groups. -/
def RG : Nat := 4
/-- Rows owned by each group. -/
def RPG : Nat := 32

/-- Global row from (group, offset). -/
def rowOf (rg r : Nat) : Nat := rg * 32 + r

theorem geometry_consistent : RG * RPG = S ∧ S * RG = 512 := ⟨by decide, by decide⟩

theorem rowOf_cover {i : Nat} (hi : i < S) :
    ∃ rg r, rg < RG ∧ r < RPG ∧ rowOf rg r = i := by
  exact ⟨i / 32, i % 32, by simp [RG, S] at *; omega, by simp [RPG]; omega, by simp [rowOf]; omega⟩

theorem rowOf_unique {rg r rg' r' : Nat} (hr : r < RPG) (hr' : r' < RPG)
    (h : rowOf rg r = rowOf rg' r') : rg = rg' ∧ r = r' := by
  unfold rowOf RPG at *; constructor <;> omega

theorem rowOf_lt {rg r : Nat} (hrg : rg < RG) (hr : r < RPG) : rowOf rg r < S := by
  unfold rowOf RG RPG S at *; omega

theorem four_partials (s0 s1 s2 s3 k0 k1 k2 k3 : List Int)
    (h0 : s0.length = k0.length) (h1 : s1.length = k1.length) (h2 : s2.length = k2.length) :
    dot (s0 ++ s1 ++ s2 ++ s3) (k0 ++ k1 ++ k2 ++ k3) =
      dot s0 k0 + dot s1 k1 + dot s2 k2 + dot s3 k3 := by
  rw [dot_append _ _ _ _ (by simp [h0, h1, h2]),
      dot_append _ _ _ _ (by simp [h0, h1]),
      dot_append _ _ _ _ h0]

/-- Two-pass column step (decay, contract, update). -/
def twoPassCol (g beta v : Int) (s k : List Int) : List Int :=
  let sd := s.map (· * g)
  let sk := dot sd k
  let d := (v - sk) * beta
  sd.zipWith (fun si ki => si + ki * d) k

/-- Fused single-pass column step. -/
def fusedCol (g beta v : Int) (s k : List Int) : List Int :=
  let sk := dot s k
  let delta := (v - g * sk) * beta
  s.zipWith (fun si ki => g * si + ki * delta) k

theorem zipWith_map_left (f : Int → Int) (F : Int → Int → Int) (s k : List Int) :
    List.zipWith F (s.map f) k = List.zipWith (fun a b => F (f a) b) s k := by
  induction s generalizing k with
  | nil => cases k <;> rfl
  | cons a s ih =>
    cases k with
    | nil => rfl
    | cons b k => simp only [List.map, List.zipWith, ih]

theorem fused_eq_twoPass (g beta v : Int) (s k : List Int) :
    fusedCol g beta v s k = twoPassCol g beta v s k := by
  simp only [twoPassCol, fusedCol, dot_scale_left, zipWith_map_left]
  congr 1; funext a b; ring

theorem fused_readout_eq (g beta v : Int) (s k q : List Int) :
    dot (fusedCol g beta v s k) q = dot (twoPassCol g beta v s k) q :=
  congrArg (dot · q) (fused_eq_twoPass g beta v s k)

/-- Conv history: shift (a,b,c) by x to (b,c,x). -/
def histShift (h : Int × Int × Int) (x : Int) : Int × Int × Int :=
  let (_, (b, c)) := h; (b, c, x)

/-- Conv sum across the 4-tap window. -/
def convSum (h : Int × Int × Int) (x w0 w1 w2 w3 : Int) : Int :=
  let (a, b, c) := h
  a * w0 + b * w1 + c * w2 + x * w3

theorem histShift_three (h : Int × Int × Int) (a b c : Int) :
    histShift (histShift (histShift h a) b) c = (a, b, c) := by
  simp [histShift]

/-- Whether channel c belongs to a q/k head. -/
def isQkChannel (qkHeads c : Nat) : Bool :=
  Nat.blt (c / 128) qkHeads

theorem qk_by_block {qkHeads b t : Nat} (ht : t < 128) :
    isQkChannel qkHeads (b * 128 + t) = decide (b < qkHeads) := by
  simp [isQkChannel, Nat.blt]
  congr 1; omega

/-- Host validation of fused conv+L2 arguments. -/
def convL2Valid (ch qk : Int) : Bool :=
  ch % 128 == 0 && qk ≥ 0 && qk ≤ ch / 128

theorem convL2Valid_heads {c q : Int} (h : convL2Valid c q = true) : 0 ≤ q ∧ q ≤ c / 128 := by
  unfold convL2Valid at h; simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h; omega

/-- Alpha/beta row dispatch: (is_beta, head_index). -/
def abRow (hv row : Nat) : Bool × Nat :=
  if hv ≤ row then (true, row - hv) else (false, row)

theorem abRow_lt {hv row : Nat} (h : row < 2 * hv) : (abRow hv row).2 < hv := by
  unfold abRow; split <;> omega

theorem abRow_pair (hv r : Nat) (hr : r < hv) :
    abRow hv r = (false, r) ∧ abRow hv (hv + r) = (true, r) := by
  constructor <;> (unfold abRow; simp <;> omega)

theorem ab_grid_covers (hv : Nat) : 2 * hv ≤ (2 * hv + 7) / 8 * 8 := by
  have h := Nat.div_add_mod (2 * hv + 7) 8; omega

/-- Low bf16 half widened to f32 bit position. -/
def lowHalf (w : Nat) : Nat := w % 65536 * 65536
/-- High bf16 half already at f32 position. -/
def highHalf (w : Nat) : Nat := w / 65536 * 65536

theorem halves_aligned (w : Nat) : lowHalf w % 2 ^ 16 = 0 ∧ highHalf w % 2 ^ 16 = 0 := by
  constructor <;> simp [lowHalf, highHalf, Nat.mul_mod_left]

theorem halves_reconstruct (w : Nat) : highHalf w + lowHalf w / 2 ^ 16 = w := by
  unfold highHalf lowHalf; omega

theorem step_norm_heads_valid {hk h : Nat} (hk0 : 0 < hk) : h % hk < hk :=
  Nat.mod_lt h hk0

end Ref.FusedGdn

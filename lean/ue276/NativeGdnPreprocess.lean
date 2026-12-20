/-! native_gdn_preprocess: conv+SiLU, L2 norm, beta sigmoid, gate softplus, out-norm. -/
namespace Ref.NativeGdnPre

/-- The 4-entry conv window for one channel. -/
def convWindow (h0 h1 h2 x : Int) : List Int :=
  [h0] ++ [h1] ++ [h2] ++ [x]

/-- Truncating inner product. -/
def dot : List Int → List Int → Int
  | h₁ :: t₁, h₂ :: t₂ => h₁ * h₂ + dot t₁ t₂
  | _, _ => 0

/-- New history after one step: drop oldest, keep rest. -/
def shiftHist (h0 h1 h2 x : Int) : List Int :=
  [h1, h2, x]

theorem shiftHist_eq (h0 h1 h2 x : Int) :
    shiftHist h0 h1 h2 x = [h1, h2, x] ∧ (shiftHist h0 h1 h2 x).length = 3 := by
  exact ⟨rfl, rfl⟩

theorem conv_raw (h0 h1 h2 x w0 w1 w2 w3 : Int) :
    dot (convWindow h0 h1 h2 x) [w0, w1, w2, w3] = h0 * w0 + (h1 * w1 + (h2 * w2 + (x * w3 + 0))) := by
  simp [convWindow, dot]

theorem zero_bias_identity (s : Int) : s + 0 = s := by ring

theorem hist_slots {c ch t : Nat} (hc : c < ch) (ht : t < 3) : c * 3 + t < 3 * ch := by
  have : (c + 1) * 3 ≤ ch * 3 := Nat.mul_le_mul_right _ (by omega)
  rw [Nat.add_mul] at this; omega

theorem hist_slots_unique {c c' t t' : Nat} (ht : t < 3) (ht' : t' < 3)
    (h : c * 3 + t = c' * 3 + t') : c = c' ∧ t = t' := by constructor <;> omega

/-- Rescaled RMS denominator for the L2 norm formulation. -/
def rmsDenom (width ss eps : Rat) : Rat :=
  ss / width + eps / width

theorem rmsDenom_times_S (ss eps : Rat) : rmsDenom 128 ss eps * 128 = ss + eps := by
  unfold rmsDenom; field_simp

theorem l2_threads_cover {col : Nat} (h : col < 128) : col < 256 := by linarith

/-- Softplus with the overflow identity branch. -/
def softplus (f : Int → Int) (x : Int) : Int :=
  if 20 < x then x else f x

/-- Gate: softplus(alpha + dt) * ssm_a. -/
def gate (f : Int → Int) (alpha dt a : Int) : Int :=
  let sp := softplus f (alpha + dt)
  sp * a

theorem gate_large {f : Int → Int} {alpha dt a : Int} (h : alpha + dt > 20) :
    gate f alpha dt a = (alpha + dt) * a := by
  simp only [gate, softplus]
  split <;> omega

theorem gate_zero_a (f : Int → Int) (alpha dt : Int) : gate f alpha dt 0 = 0 := by
  simp [gate, Int.mul_zero]

/-- Stream and count validation. -/
def countOk (stream : Bool) (count : Int) : Bool :=
  stream && count ≥ 1 && count ≤ 65535

theorem countOk_grid {s : Bool} {n : Int} (h : countOk s n = true) :
    1 ≤ n ∧ n ≤ 65535 ∧ s = true := by
  unfold countOk at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨by omega, h.2, h.1.1⟩

/-- Norm geometry check: width 128, non-negative eps. -/
def normOk (stream : Bool) (rows cols : Int) (epsNonneg : Bool) : Bool :=
  if countOk stream rows && cols == 128 && epsNonneg then true else false

theorem normOk_width {s : Bool} {r c : Int} {e : Bool} (h : normOk s r c e = true) : c = 128 := by
  unfold normOk at h
  split at h
  · rename_i hc; simp only [Bool.and_eq_true, beq_iff_eq] at hc; exact hc.1.2
  · contradiction

/-- Half-open span disjointness. -/
def disjoint (a an b bn : Nat) : Bool :=
  ¬(a < b + bn ∧ b < a + an)

theorem disjoint_symm (a an b bn : Nat) : disjoint a an b bn = disjoint b bn a an := by
  unfold disjoint; simp [and_comm]

theorem disjoint_adjacent (a an bn : Nat) : disjoint a an (a + an) bn = true := by
  unfold disjoint; simp [Nat.lt_irrefl]

theorem conv_pairs_checked :
    ((List.range 3).flatMap (fun i => (List.range i).map (fun j => (i, j)))) =
      [(1, 0), (2, 0), (2, 1)] := by
  simp only [List.range_succ, List.range_zero, List.nil_append, List.cons_append,
             List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil]

end Ref.NativeGdnPre

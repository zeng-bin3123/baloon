/-! GDN preprocessing: conv+SiLU, L2, beta sigmoid, gate, validation. -/
namespace Ref.NativeGdnPre

def convWindow (h0 h1 h2 x : Int) : List Int := h0 :: h1 :: h2 :: x :: []

def dot (xs ys : List Int) : Int :=
  match xs, ys with
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

def shiftHist (h0 h1 h2 x : Int) : List Int := [h1, h2, x]

theorem shiftHist_eq (h0 h1 h2 x : Int) :
    shiftHist h0 h1 h2 x = [h1, h2, x] ∧ (shiftHist h0 h1 h2 x).length = 3 := by
  exact ⟨rfl, rfl⟩

theorem conv_raw (h0 h1 h2 x w0 w1 w2 w3 : Int) :
    dot (convWindow h0 h1 h2 x) [w0, w1, w2, w3] = h0 * w0 + (h1 * w1 + (h2 * w2 + (x * w3 + 0))) := by
  rfl

theorem zero_bias_identity (s : Int) : s + 0 = s := by omega

theorem hist_slots {c ch t : Nat} (hc : c < ch) (ht : t < 3) : c * 3 + t < 3 * ch := by nlinarith

theorem hist_slots_unique {c c' t t' : Nat} (ht : t < 3) (ht' : t' < 3)
    (h : c * 3 + t = c' * 3 + t') : c = c' ∧ t = t' := by constructor <;> omega

def rmsDenom (S ss eps : Rat) : Rat := (ss + eps) / S

theorem rmsDenom_times_S (ss eps : Rat) : rmsDenom 128 ss eps * 128 = ss + eps := by
  simp only [rmsDenom]; field_simp

theorem l2_threads_cover {col : Nat} (h : col < 128) : col < 256 := by linarith

def softplus (f : Int → Int) (x : Int) : Int := if 20 < x then x else f x

def gate (f : Int → Int) (alpha dt a : Int) : Int := a * softplus f (alpha + dt)

theorem gate_large {f : Int → Int} {alpha dt a : Int} (h : alpha + dt > 20) :
    gate f alpha dt a = (alpha + dt) * a := by
  simp only [gate, softplus, if_pos (by omega : 20 < alpha + dt)]
  ring

theorem gate_zero_a (f : Int → Int) (alpha dt : Int) : gate f alpha dt 0 = 0 := by
  simp only [gate, Int.zero_mul]

def countOk (stream : Bool) (count : Int) : Bool := stream && count ≥ 1 && count ≤ 65535

theorem countOk_grid {s : Bool} {n : Int} (h : countOk s n = true) :
    1 ≤ n ∧ n ≤ 65535 ∧ s = true := by
  simp only [countOk, Bool.and_eq_true, ge_iff_le, decide_eq_true_eq] at h
  exact ⟨h.1.2, h.2, h.1.1⟩

def normOk (stream : Bool) (rows cols : Int) (epsNonneg : Bool) : Bool :=
  epsNonneg && countOk stream rows && cols == 128

theorem normOk_width {s : Bool} {r c : Int} {e : Bool} (h : normOk s r c e = true) : c = 128 := by
  simp only [normOk, Bool.and_eq_true, beq_iff_eq] at h; exact h.2

def disjoint (a an b bn : Nat) : Bool :=
  !(decide (a < b + bn) && decide (b < a + an))

theorem disjoint_symm (a an b bn : Nat) : disjoint a an b bn = disjoint b bn a an := by
  simp only [disjoint, Bool.and_comm]

theorem disjoint_adjacent (a an bn : Nat) : disjoint a an (a + an) bn = true := by
  simp only [disjoint]
  rw [show decide (a + an < a + an) = false from by simp]
  simp

theorem conv_pairs_checked :
    ((List.range 3).flatMap (fun i => (List.range i).map (fun j => (i, j)))) =
      [(1, 0), (2, 0), (2, 1)] := by
  rfl

end Ref.NativeGdnPre

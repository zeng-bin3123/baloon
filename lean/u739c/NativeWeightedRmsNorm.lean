/-!
# NativeWeightedRmsNorm — block sizing and column coverage for native_gr_norm.cu
-/
namespace Baloon.NativeNorm

inductive BlockCfg where | small | large
deriving DecidableEq

def BlockCfg.threads : BlockCfg → Nat
  | .small => 256
  | .large => 1024

def selectCfg (nCols : Nat) : BlockCfg :=
  if nCols < 1024 then .small else .large

theorem warps_fit (nCols : Nat) : (selectCfg nCols).threads / 32 ≤ 32 := by
  unfold selectCfg; split <;> simp [BlockCfg.threads]

theorem threads_div32 (nCols : Nat) : (selectCfg nCols).threads % 32 = 0 := by
  unfold selectCfg; split <;> simp [BlockCfg.threads]

-- § strided column visit

def colAt (B tid m : Nat) : Nat := m * B + tid

theorem col_coverage (B col : Nat) (hB : 0 < B) :
    colAt B (col % B) (col / B) = col ∧ col % B < B := by
  constructor
  · unfold colAt
    have h := Nat.div_add_mod col B
    have : col / B * B = B * (col / B) := by ring
    linarith
  · exact Nat.mod_lt _ hB

theorem col_injective {B t1 m1 t2 m2 : Nat} (ht1 : t1 < B) (ht2 : t2 < B)
    (heq : colAt B t1 m1 = colAt B t2 m2) : t1 = t2 ∧ m1 = m2 := by
  unfold colAt at heq
  have h1 : (m1 * B + t1) % B = t1 := by
    have : m1 * B + t1 = t1 + B * m1 := by ring
    rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht1]
  have h2 : (m2 * B + t2) % B = t2 := by
    have : m2 * B + t2 = t2 + B * m2 := by ring
    rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht2]
  have ht : t1 = t2 := by
    have : (m1 * B + t1) % B = (m2 * B + t2) % B := by rw [heq]
    rw [h1, h2] at this; exact this
  have hm : m1 * B = m2 * B := by omega
  exact ⟨ht, Nat.eq_of_mul_eq_mul_right (by omega : 0 < B) hm⟩

theorem elem_safe {r c nR nC : Nat} (hr : r < nR) (hc : c < nC) :
    r * nC + c < nR * nC := by nlinarith

def normOut (s x w : Int) : Int := s * x * w
theorem normOut_unit (s x : Int) : normOut s x 1 = s * x := by unfold normOut; ring

theorem sq_nonneg (x : Int) : 0 ≤ x * x := by nlinarith

theorem sum_sq_nonneg : ∀ xs : List Int,
    0 ≤ xs.foldl (fun acc x => acc + x * x) 0 := by
  intro xs
  suffices ∀ a : Int, 0 ≤ a → 0 ≤ xs.foldl (fun acc x => acc + x * x) a from this 0 le_rfl
  induction xs with
  | nil => intro a ha; simpa
  | cons x xs ih =>
    intro a ha; simp only [List.foldl]
    exact ih _ (by have := sq_nonneg x; omega)

theorem valid_dims {c r : Nat} (hc : 0 < c) (hr : 0 < r) : 0 < c ∧ 0 < r := ⟨hc, hr⟩

end Baloon.NativeNorm

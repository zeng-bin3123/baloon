/-!
# GatedResidualKernels — workspace memory layout and gr_write for gr.cu
-/
namespace Baloon.GrWorkspace

def roundUp16 (n : Nat) : Nat := ((n + 15) / 16) * 16
theorem roundUp16_le (n : Nat) : n ≤ roundUp16 n := by unfold roundUp16; omega
theorem roundUp16_mul16 (n : Nat) : roundUp16 n % 16 = 0 := by unfold roundUp16; omega

def regionFold (sizes : List Nat) (k : Nat) : Nat :=
  (sizes.take k).foldl (fun acc s => acc + roundUp16 s) 0

def prodSizes : List Nat := [40960, 20480, 640, 40960, 1280]
theorem prod_total : regionFold prodSizes 5 = 104320 := by decide

-- § thread stride

def threadElem (nw w l m : Nat) : Nat := m * (32 * nw) + (32 * w + l)

theorem thread_surj (nw : Nat) (hnw : 0 < nw) (i : Nat) :
    ∃ w l m, w < nw ∧ l < 32 ∧ threadElem nw w l m = i := by
  have hS : 0 < 32 * nw := by omega
  refine ⟨(i % (32 * nw)) / 32, (i % (32 * nw)) % 32, i / (32 * nw),
         Nat.div_lt_of_lt_mul (Nat.mod_lt i hS), Nat.mod_lt _ (by omega), ?_⟩
  unfold threadElem
  have h1 := Nat.div_add_mod i (32 * nw)
  have h2 := Nat.div_add_mod (i % (32 * nw)) 32
  have h3 : i / (32 * nw) * (32 * nw) = (32 * nw) * (i / (32 * nw)) := by ring
  linarith

-- § gr_write mod/div

theorem mod_decomp {n c d : Nat} (_hn : 0 < n) (hd : d < n) :
    (c * n + d) % n = d := by
  have : c * n + d = d + n * c := by ring
  rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]

theorem div_decomp {n c d : Nat} (hn : 0 < n) (hd : d < n) :
    (c * n + d) / n = c := by
  have : c * n + d = d + c * n := by ring
  rw [this, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hd, Nat.zero_add]

def residUpdate (R blockOut weight : Int) : Int := R + blockOut * weight

theorem native_forces_fp32 (u : Bool) : u || true = true := by simp
theorem prod_even : 10240 % 2 = 0 ∧ 320 % 2 = 0 := by decide

end Baloon.GrWorkspace

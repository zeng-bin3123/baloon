/-! GDN layer port — recurrence, conv, L2, beta, output norm.
    Reference: include/ref/kernels/gdn.hpp -/
namespace Baloon.Gdn

structure Shapes where (S hk hv : Nat)
def modelShapes : Shapes := ⟨128, 16, 48⟩

def totalChannels (g : Shapes) : Nat := 2 * g.S * g.hk + g.S * g.hv
example : totalChannels modelShapes = 10240 := by decide
example : modelShapes.hv % modelShapes.hk = 0 := by decide
example : totalChannels modelShapes =
    modelShapes.S * modelShapes.hk + modelShapes.S * modelShapes.hk + modelShapes.S * modelShapes.hv := by decide

-- state indexing: kernel (i,h,j) j-fastest; reference (i,j,h) h-fastest
def kernIdx (g : Shapes) (i h j : Nat) : Nat := (i * g.hv + h) * g.S + j
def refIdx (g : Shapes) (i j h : Nat) : Nat := (i * g.S + j) * g.hv + h

theorem kernIdx_stride_j (g : Shapes) (i h j : Nat) :
    kernIdx g i h (j + 1) = kernIdx g i h j + 1 := by unfold kernIdx; ring
theorem refIdx_stride_j (g : Shapes) (i h j : Nat) :
    refIdx g i (j + 1) h = refIdx g i j h + g.hv := by unfold refIdx; ring
example : kernIdx modelShapes 0 1 0 ≠ refIdx modelShapes 0 0 1 := by decide

-- head map: modulo not interleave
def headMap (g : Shapes) (h : Nat) : Nat := h % g.hk
def headMapAlt (g : Shapes) (h : Nat) : Nat := h / (g.hv / g.hk)
theorem headMap_lt (g : Shapes) (h : Nat) (pos : 0 < g.hk) : headMap g h < g.hk := Nat.mod_lt h pos
example : headMap modelShapes 1 = 1 ∧ headMapAlt modelShapes 1 = 0 := ⟨rfl, rfl⟩

-- integer sum
def isum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n+1, f => isum n f + f n

theorem isum_ext {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) : isum n f = isum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold isum; rw [ih (fun i p => h i (Nat.lt_succ_of_lt p))]
    exact congrArg _ (h k (Nat.lt_succ_iff.mpr le_rfl))

-- recurrence
abbrev State := Nat → Nat → Nat → Int
def applyDecay (st : State) (d : Nat → Int) : State := fun i j h => st i j h * d h
def innerProd (g : Shapes) (st : State) (k : Nat → Nat → Int) (h j : Nat) : Int :=
  isum g.S fun i => st i j h * k (headMap g h) i
def delta (g : Shapes) (st : State) (k v : Nat → Nat → Int) (b : Nat → Int) (h j : Nat) : Int :=
  (v h j - innerProd g st k h j) * b h

-- decay THEN rank-1 update
def recStep (g : Shapes) (st : State) (k v : Nat → Nat → Int) (dc b : Nat → Int) : State :=
  let d := applyDecay st dc
  fun i j h => d i j h + k (headMap g h) i * delta g d k v b h j

def readout (g : Shapes) (st : State) (q k v : Nat → Nat → Int) (dc b : Nat → Int) (h j : Nat) : Int :=
  isum g.S fun i => recStep g st k v dc b i j h * q (headMap g h) i

theorem recStep_local (g : Shapes) (s1 s2 : State) (k v : Nat → Nat → Int) (dc b : Nat → Int)
    (j h : Nat) (eq : ∀ i, s1 i j h = s2 i j h) (i : Nat) :
    recStep g s1 k v dc b i j h = recStep g s2 k v dc b i j h := by
  simp only [recStep, delta, innerProd, applyDecay, eq]

theorem readout_local (g : Shapes) (s1 s2 : State) (q k v : Nat → Nat → Int) (dc b : Nat → Int)
    (j h : Nat) (eq : ∀ i, s1 i j h = s2 i j h) :
    readout g s1 q k v dc b h j = readout g s2 q k v dc b h j := by
  exact isum_ext fun i _ => by rw [recStep_local g s1 s2 k v dc b j h eq]

-- wrong order witness
def recStepWrong (g : Shapes) (st : State) (k v : Nat → Nat → Int) (dc b : Nat → Int) : State :=
  fun i j h => (st i j h + k (headMap g h) i * delta g st k v b h j) * dc h

example : recStep ⟨1,1,1⟩ (fun _ _ _ => 1) (fun _ _ => 1) (fun _ _ => 5)
    (fun _ => 2) (fun _ => 1) 0 0 0 = 5 := by decide
example : recStepWrong ⟨1,1,1⟩ (fun _ _ _ => 1) (fun _ _ => 1) (fun _ _ => 5)
    (fun _ => 2) (fun _ => 1) 0 0 0 = 10 := by decide

def recStepGated (g : Shapes) (ef : Int → Int) (st : State) (k v : Nat → Nat → Int)
    (gate b : Nat → Int) : State := recStep g st k v (fun h => ef (gate h)) b

-- conv step: reversed condition vs theory's `if i+1 < d`
def convInp (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) : Int :=
  if d ≤ i + 1 then x c else cs i c

def conv1d (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (w : Nat → Int) (c : Nat) : Int :=
  isum d fun i => convInp d cs x i c * w (c * d + i)

-- shift: reversed condition
def shiftState (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) : Int :=
  if d ≤ i + 2 then x c else cs (i + 1) c

theorem conv_tap0 (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 1 < d) :
    convInp d cs x 0 c = cs 0 c := by unfold convInp; simp; omega
theorem conv_last (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 0 < d) :
    convInp d cs x (d-1) c = x c := by unfold convInp; simp; omega
theorem shift_tail (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (c : Nat) (hd : 1 < d) :
    shiftState d cs x (d-2) c = x c := by unfold shiftState; simp; omega
theorem shift_mid (d : Nat) (cs : Nat → Nat → Int) (x : Nat → Int) (i c : Nat) (hi : i+2 < d) :
    shiftState d cs x i c = cs (i+1) c := by unfold shiftState; simp; omega
example : (1 * 4 + 0 : Nat) ≠ 0 * 10240 + 1 := by decide
example : 4 - 1 = 3 := by decide

-- L2 norm denominator
def l2denom (ss eps : Int) : Int := ss + eps
def meanDenom (ss eps : Int) (w : Nat) : Int := ss / w + eps
example : l2denom (128 * 1) 0 = 128 * meanDenom (128 * 1) 0 128 := by decide
example : 11 * 11 < (128 : Nat) ∧ (128 : Nat) < 12 * 12 := ⟨by omega, by omega⟩

-- beta bound: structure wrapping the two inequalities
structure BetaBound (bn bd : Int) : Prop where
  lo : 0 ≤ bn
  hi : bn ≤ bd

theorem beta_write_bound (e bn bd : Int) (hb : BetaBound bn bd) :
    (e * bn).natAbs ≤ e.natAbs * bd.natAbs := by
  rw [Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (by have := hb.lo; have := hb.hi; omega)
example : delta ⟨1,1,1⟩ (fun _ _ _ => 0) (fun _ _ => 1) (fun _ _ => 1) (fun _ => -3) 0 0 = -3 := by decide

-- output norm
def outGate (irms : (Nat → Int) → Int) (sg : Int → Int) (o z gm : Nat → Nat → Int) (h j : Nat) : Int :=
  o h j * irms (o h) * gm h j * sg (z h j)
theorem outGate_row (irms : (Nat → Int) → Int) (sg : Int → Int) (o o2 z gm : Nat → Nat → Int)
    (h j : Nat) (hr : o h = o2 h) : outGate irms sg o z gm h j = outGate irms sg o2 z gm h j := by
  unfold outGate; rw [hr]
theorem sig_ne_silu (s z : Int) (hs : s ≠ 0) (hz : z ≠ 1) : s ≠ z * s := by
  intro heq; have : (z - 1) * s = 0 := by linarith
  rcases Int.mul_eq_zero.mp this with h1 | h1 <;> omega

end Baloon.Gdn

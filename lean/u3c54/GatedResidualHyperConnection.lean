/-! GR hyper-connection port — workspace, bf16, activation contract, gr_read, gr_write.
    Reference: include/ref/kernels/gr.hpp -/
namespace Baloon.Gr

structure Geo where (ne hc lr : Nat)
def model : Geo := ⟨2560, 4, 320⟩

def soff (g : Geo) (c d : Nat) : Nat := c * g.ne + d

theorem soff_injective (g : Geo) (c1 c2 d1 d2 : Nat) (h1 : d1 < g.ne) (h2 : d2 < g.ne)
    (e : soff g c1 d1 = soff g c2 d2) : c1 = c2 ∧ d1 = d2 := by
  simp only [soff] at e
  have hc : c1 = c2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have h3 := Nat.mul_le_mul_right g.ne (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at h3; omega
    · have h3 := Nat.mul_le_mul_right g.ne (Nat.succ_le_of_lt hgt)
      rw [Nat.succ_mul] at h3; omega
  exact ⟨hc, by subst hc; omega⟩

example : model.hc * model.ne = 10240 := by decide

-- bf16
def pack16 (w : Nat) : Nat := w * 65536
def unpack16 (x : Nat) : Nat := x / 65536
theorem pack_round (w : Nat) : unpack16 (pack16 w) = w := by unfold pack16 unpack16; omega
example : 2 * 288 > (483 : Nat) := by omega
example : 4 * 1374 > (5305 : Nat) := by omega

-- activation contract
inductive Act where
  | useBf16 : Act
  | useFp32 : Act
deriving DecidableEq

structure Flags where (fp32On : Bool := false) (mmvfOn : Bool := false)
def effectiveAct (f : Flags) : Act := if f.fp32On || f.mmvfOn then .useFp32 else .useBf16

example : effectiveAct {} = .useBf16 := by decide
example : effectiveAct { fp32On := true } = .useFp32 := by decide
theorem mmvf_forces_fp32 (b : Bool) : effectiveAct { fp32On := b, mmvfOn := true } = .useFp32 := by
  cases b <;> decide

def applyAct (rnd : Int → Int) : Act → Int → Int
  | .useBf16, x => rnd x
  | .useFp32, x => x
theorem fp32_no_round (rnd : Int → Int) (x : Int) : applyAct rnd .useFp32 x = x := rfl

def capturedAct (f : Flags) : Act := effectiveAct f
def replayAct (saved : Act) (_ : Flags) : Act := saved
theorem capture_sticky (f now : Flags) : replayAct (capturedAct f) now = capturedAct f := rfl
example : capturedAct {} ≠ effectiveAct { fp32On := true } := by decide
example : model.hc * model.ne % 2 = 0 ∧ model.lr % 2 = 0 := ⟨by decide, by decide⟩

-- workspace: 16-byte alignment
def a16 (n : Nat) : Nat := n + (16 - n % 16) % 16
theorem a16_mod (n : Nat) : a16 n % 16 = 0 := by unfold a16; omega
theorem a16_ge (n : Nat) : n ≤ a16 n := by unfold a16; omega

def regionSizes (g : Geo) : List Nat :=
  [4*(g.hc*g.ne), 2*(g.hc*g.ne), 2*g.lr, 4*(g.hc*g.ne), 4*g.lr]

def carveOffsets : Nat → List Nat → List Nat
  | _, [] => []
  | p, b :: bs => a16 p :: carveOffsets (a16 p + b) bs

def totalBytes : Nat → List Nat → Nat
  | p, [] => p
  | p, b :: bs => totalBytes (a16 p + b) bs

theorem carve_all_aligned : ∀ bs p, ∀ o ∈ carveOffsets p bs, o % 16 = 0 := by
  intro bs; induction bs with
  | nil => intro _ _ h; simp [carveOffsets] at h
  | cons b t ih => intro p o h; simp only [carveOffsets, List.mem_cons] at h
                   rcases h with rfl | hm; exact a16_mod p; exact ih _ o hm

theorem total_ge (bs : List Nat) (p : Nat) : p ≤ totalBytes p bs := by
  induction bs generalizing p with
  | nil => exact le_refl _
  | cons b t ih => exact le_trans (a16_ge p) (le_trans (Nat.le_add_right _ _) (ih _))

example : totalBytes 0 (regionSizes model) = 104320 := by decide

def wsAllowed (g : Geo) (have_ : Nat) : Bool := decide (totalBytes 0 (regionSizes g) ≤ have_)
theorem ws_too_small (g : Geo) (n : Nat) (h : n < totalBytes 0 (regionSizes g)) :
    wsAllowed g n = false := by unfold wsAllowed; simp; omega
example : wsAllowed model 0 = false := by decide

-- gr_read pieces
def isum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n+1, f => isum n f + f n

def loPreAct (silu : Int → Int) (a : Int) (hc : Nat) : Int :=
  let q := a / hc; silu q
example : loPreAct (fun x => x * x) 4 4 ≠ (fun x : Int => x * x) 4 / 4 := by decide

def streamMean (g : Geo) (sig : Int → Int) (xn up : Nat → Int) (d : Nat) : Int :=
  isum g.hc (fun c => xn (soff g c d) * sig (up (soff g c d))) / g.hc

private theorem isum_const (n : Nat) (v : Int) : isum n (fun _ => v) = ↑n * v := by
  induction n with
  | zero => simp [isum]
  | succ k ih => simp only [isum, ih]; push_cast; ring

theorem mean_const_streams (g : Geo) (v : Int) (d : Nat) (hp : 0 < g.hc) :
    streamMean g (fun _ => 1) (fun _ => v) (fun _ => 0) d = v := by
  unfold streamMean; simp only [Int.mul_one]
  rw [isum_const]; exact Int.mul_ediv_cancel_left v (by omega)

def injectVal (prev : Int) (w : Option Int) (dot : Int → Int) : Int :=
  match w with | some wv => dot wv | none => prev
theorem inject_null (p : Int) (d : Int → Int) : injectVal p none d = p := rfl

-- weight addressing
def downOff (g : Geo) (k i : Nat) : Nat := k * (g.hc * g.ne) + i
def upOff (g : Geo) (i k : Nat) : Nat := i * g.lr + k
theorem down_stride1 (g : Geo) (k i : Nat) : downOff g k (i+1) = downOff g k i + 1 := by unfold downOff; ring
theorem up_stride1 (g : Geo) (i k : Nat) : upOff g i (k+1) = upOff g i k + 1 := by unfold upOff; ring
theorem down_row_gap (g : Geo) (k i : Nat) :
    downOff g (k+1) i = downOff g k i + g.hc * g.ne := by unfold downOff; ring
example : 267 * 96 = 25632 ∧ 1000 * 100 / 25632 < 4 ∧ 1000 / 262 < 4 := by omega

-- gr_write
def writeStream (g : Geo) (ts : Int → Int) (r bo inj : Nat → Int) (c d : Nat) : Int :=
  r (soff g c d) + bo d * ts (inj c / g.hc)
theorem write_zero_inject (g : Geo) (ts : Int → Int) (ht : ts 0 = 1) (r bo : Nat → Int) (c d : Nat) :
    writeStream g ts r bo (fun _ => 0) c d = r (soff g c d) + bo d := by unfold writeStream; simp [ht]
theorem write_same_weight (g : Geo) (ts : Int → Int) (r bo inj : Nat → Int) (c1 c2 d : Nat)
    (h : inj c1 = inj c2) :
    writeStream g ts r bo inj c1 d - r (soff g c1 d) =
    writeStream g ts r bo inj c2 d - r (soff g c2 d) := by unfold writeStream; rw [h]; omega

end Baloon.Gr

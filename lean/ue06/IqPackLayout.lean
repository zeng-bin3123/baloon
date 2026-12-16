/-!
# MODULE: iq_pack_layout
Native pack for Q2_0/IQ2_XS/IQ3_XXS models: per-layer expert blobs in a GGUF arena,
64-byte-aligned index table, and BF16 router narrowing from F32.
-/

namespace Baloon.NativePack

abbrev expertsPerLayer : Nat := 512

def arenaSize : List Nat → Nat
  | [] => 0
  | b :: bs => b * 512 + arenaSize bs

theorem arenaSizeIsMulSum (bs : List Nat) : arenaSize bs = 512 * bs.sum := by
  induction bs with
  | nil => simp [arenaSize]
  | cons b bs ih => simp only [arenaSize, List.sum_cons, ih]; omega

theorem perExpertRecovery (per : Nat) : (512 * per) / 512 = per := by
  have : 512 * per = per * 512 := Nat.mul_comm 512 per
  rw [this, Nat.mul_div_cancel per (by decide)]

-- per-projection byte sum equals total times width
theorem layerSliceDecomp (g u d : Nat) :
    g * 512 + (u * 512 + d * 512) = (g + u + d) * 512 := by
  rw [Nat.add_mul, Nat.add_mul, Nat.add_assoc]

-- 64-byte aligned index
def align64 (n : Nat) : Nat := ((n + 63) / 64) * 64

theorem align64Props (n : Nat) : n ≤ align64 n ∧ align64 n < n + 64 ∧ align64 n % 64 = 0 := by
  unfold align64
  have hd : (n + 63) / 64 * 64 + (n + 63) % 64 = n + 63 := by
    have := Nat.div_add_mod (n + 63) 64; rw [Nat.mul_comm] at this; exact this
  have hm : (n + 63) % 64 < 64 := Nat.mod_lt _ (by omega)
  exact ⟨by omega, by omega, Nat.mul_mod_left _ _⟩

def indexArenaSize : List Nat → Nat
  | [] => 0
  | n :: ns => align64 n + indexArenaSize ns

theorem rawFitsIndex (ns : List Nat) : ns.sum ≤ indexArenaSize ns := by
  induction ns with
  | nil => simp [indexArenaSize]
  | cons n ns ih => have h := align64Props n; simp only [indexArenaSize, List.sum_cons]; omega

theorem indexAligned (ns : List Nat) : indexArenaSize ns % 64 = 0 := by
  induction ns with
  | nil => simp [indexArenaSize]
  | cons n ns ih => have h := align64Props n; simp only [indexArenaSize]; omega

def narrow16 (u : Nat) : Nat := u / 65536

theorem narrowExact (u : Nat) (h : u % 65536 = 0) : narrow16 u * 65536 = u := by
  unfold narrow16; omega

theorem widenNarrowId (b : Nat) : narrow16 (b * 65536) = b := by unfold narrow16; omega

theorem narrowFits16 (u : Nat) (h : u < 4294967296) : narrow16 u < 65536 := by
  unfold narrow16; omega

theorem layerIdxBound (l mx : Nat) (h : l ≤ mx) : l < 1 + mx := by omega

end Baloon.NativePack

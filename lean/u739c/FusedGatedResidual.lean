/-!
# FusedGatedResidual — tiling and ownership for the fused GR path
-/
namespace Baloon.FusedGrTiling

def kEmbd : Nat := 2560
def kStreams : Nat := 4
def kTotal : Nat := kEmbd * kStreams
def kLr : Nat := 320
def kWarps : Nat := 8
def kUpCols : Nat := 32

theorem geom_ok : kTotal = 10240 ∧ kLr / kWarps = 40 ∧ kEmbd / kUpCols = 80 ∧
    kStreams * kUpCols = 128 := by decide

def isSupported (e s l : Nat) : Bool := e == 2560 && s == 4 && l == 320

theorem supported_spec (e s l : Nat) :
    isSupported e s l = true ↔ e = 2560 ∧ s = 4 ∧ l = 320 := by
  simp [isSupported, and_assoc]

-- § down tiling

def downTile (b w : Nat) : Nat := b * kWarps + w

theorem down_covers {k : Nat} (hk : k < kLr) :
    ∃ b w, b < 40 ∧ w < kWarps ∧ downTile b w = k := by
  refine ⟨k / 8, k % 8, ?_, Nat.mod_lt _ (by decide), ?_⟩
  · simp [kLr] at hk; exact Nat.div_lt_of_lt_mul (by omega)
  · unfold downTile kWarps; have := Nat.div_add_mod k 8; omega

theorem inject_ok : (List.range kWarps).filter (· < kStreams) = [0, 1, 2, 3] := by decide

-- § up tiling

def upTile (b c dd : Nat) : Nat := c * kEmbd + b * kUpCols + dd

theorem up_covers {i : Nat} (hi : i < kTotal) :
    ∃ b c dd, b < 80 ∧ c < kStreams ∧ dd < kUpCols ∧ upTile b c dd = i := by
  have hi' : i < 10240 := by unfold kTotal kEmbd kStreams at hi; omega
  refine ⟨i % 2560 / 32, i / 2560, i % 2560 % 32, ?_, ?_, ?_, ?_⟩
  · exact Nat.div_lt_of_lt_mul (by have := Nat.mod_lt i (show 0 < 2560 by omega); omega)
  · unfold kStreams; exact Nat.div_lt_of_lt_mul (by omega)
  · unfold kUpCols; exact Nat.mod_lt _ (by omega)
  · unfold upTile kEmbd kUpCols
    have h1 := Nat.div_add_mod i 2560
    have h2 := Nat.div_add_mod (i % 2560) 32
    omega

theorem up_injective {b c dd b' c' dd' : Nat}
    (hb : b < 80) (hb' : b' < 80) (hd : dd < 32) (hd' : dd' < 32)
    (heq : upTile b c dd = upTile b' c' dd') : b = b' ∧ c = c' ∧ dd = dd' := by
  simp [upTile, kEmbd, kUpCols] at heq; omega

-- § chunk loading

def chunkLane (j : Nat) : Nat := j % 32

theorem chunk_valid : ∀ j < 40, chunkLane j < 32 ∧ (32 ≤ j → chunkLane j < 8) := by decide

-- § fused previous gr_write

def fusedRead (doFuse : Bool) (R prevOut prevScale : Int) : Int :=
  if doFuse then R + prevOut * prevScale else R

theorem fusedRead_off (R po ps : Int) : fusedRead false R po ps = R := rfl
theorem fusedRead_on (R po ps : Int) : fusedRead true R po ps = R + po * ps := rfl
theorem fuse_distinct {a b : Nat} (h : ¬(true && (a == b)) = true) : a ≠ b := by simp at h; exact h

theorem tok_fits {maxT n k : Nat} (hm : maxT ≤ 32) (hn : n ≤ maxT) (hk : k < n) :
    k < 32 := by omega

end Baloon.FusedGrTiling

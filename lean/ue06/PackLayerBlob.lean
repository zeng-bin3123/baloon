/-!
# MODULE: pack_layer_blob
Expert arena construction from Q2_0 GGUF tensors. One blob = 1,382,400 bytes:
gate/up codes (interleaved), down codes, gate/up scales, down scales.
-/

namespace Baloon.ArenaLayout

abbrev hDim : Nat := 2560
abbrev ffDim : Nat := 640
abbrev nExp : Nat := 512
def guCodeWidth : Nat := 640
def dCodeWidth : Nat := 160
def guScaleBlocks : Nat := 40
def dScaleBlocks : Nat := 10
def perRole : Nat := 460800
def perBlob : Nat := 1382400

theorem codeWidthCalc : hDim * 2 / 8 = guCodeWidth ∧ ffDim * 2 / 8 = dCodeWidth := by decide
theorem blocksCalc : hDim / 64 = guScaleBlocks ∧ ffDim / 64 = dScaleBlocks := by decide

-- Q2_0 block: 16 code bytes (64 elements * 2 bits / 8) + 2 byte fp16 scale
theorem blockParts : 64 * 2 / 8 = 16 ∧ 16 + 2 = 18 := by exact ⟨rfl, rfl⟩

theorem roleCalc : hDim * ffDim / 64 * 18 = perRole := by decide
theorem blobIsThreeRoles : 3 * perRole = perBlob := by decide

theorem blobPlaneTotal :
    2 * 640 * guCodeWidth + 2560 * dCodeWidth + 2 * 640 * guScaleBlocks * 2 + 2560 * dScaleBlocks * 2 = perBlob := by
  decide

-- plane offsets
def pGuCodes : Nat := 0
def pDCodes : Nat := pGuCodes + 2 * ffDim * guCodeWidth
def pGuScales : Nat := pDCodes + hDim * dCodeWidth
def pDScales : Nat := pGuScales + 2 * ffDim * guScaleBlocks * 2

theorem planeValues :
    pDCodes = 819200 ∧ pGuScales = 1228800 ∧ pDScales = 1331200 ∧
    pDScales + hDim * dScaleBlocks * 2 = perBlob := by decide

theorem planesStrictOrder : pGuCodes < pDCodes ∧ pDCodes < pGuScales ∧ pGuScales < pDScales := by decide

-- row interleaving: gate row r -> slot 2r, up row r -> slot 2r+1
def interleaveSlot (row : Nat) (isUp : Bool) : Nat := 2 * row + if isUp then 1 else 0

theorem slotInjective (r1 r2 : Nat) (u1 u2 : Bool) (h1 : r1 < 640) (h2 : r2 < 640)
    (eq : interleaveSlot r1 u1 = interleaveSlot r2 u2) : r1 = r2 ∧ u1 = u2 := by
  unfold interleaveSlot at eq; cases u1 <;> cases u2 <;> simp_all <;> omega

theorem slotRange (r : Nat) (u : Bool) (h1 : r < 640) : interleaveSlot r u < 1280 := by
  unfold interleaveSlot; cases u <;> simp <;> omega

theorem blockRecombine (blk per : Nat) (hp : 0 < per) :
    per * (blk / per) + blk % per = blk ∧ blk % per < per :=
  ⟨Nat.div_add_mod blk per, Nat.mod_lt blk hp⟩

theorem codeRunFits (b : Nat) (h : b < 40) : b * 16 + 16 ≤ guCodeWidth := by
  unfold guCodeWidth; omega

-- scale bounds: s < 1280 slots, b < 40 blocks, 2 bytes per scale
theorem scaleFits (s b : Nat) (hs : s < 1280) (hb : b < 40) :
    (s * 40 + b) * 2 + 2 ≤ 102400 := by
  have hsb : s * 40 + b < 1280 * 40 := by omega
  omega

-- expert contiguity
theorem expertRunCalc : (hDim * ffDim * nExp) / nExp * 18 / 64 = perRole := by decide

def totalArena (n : Nat) : Nat := n * nExp * perBlob
theorem arena48 : totalArena 48 = 33973862400 := by decide

theorem arenaGrows (n : Nat) : totalArena (n + 1) = totalArena n + nExp * perBlob := by
  unfold totalArena nExp perBlob; omega

end Baloon.ArenaLayout

/-!
# MODULE: q2_expert_blob_geometry
Expert blob layout for Q2_0 format with H=2560, FF=640 dimensions.
Four contiguous planes: gate/up codes, down codes, gate/up scales, down scales.
-/

namespace Baloon.ExpertBlob

abbrev hdim : Nat := 2560
abbrev ffn : Nat := 640
abbrev numExperts : Nat := 512
abbrev blockSize : Nat := 64
abbrev chunkWidth : Nat := 32
abbrev blockByteCount : Nat := 18

def maxChunks : Nat := hdim / chunkWidth
def codeRowGU : Nat := hdim * 2 / 8
def codeRowDown : Nat := ffn * 2 / 8
def scaleCountGU : Nat := hdim / blockSize
def scaleCountDown : Nat := ffn / blockSize

def totalBlob : Nat := 3 * (hdim * ffn * blockByteCount / blockSize)

def guCodeBase : Nat := 0
def downCodeBase : Nat := 2 * ffn * codeRowGU
def guScaleBase : Nat := downCodeBase + 1 * hdim * codeRowDown
def downScaleBase : Nat := guScaleBase + 2 * ffn * scaleCountGU * 2

theorem maxChunks_val : maxChunks = 80 := by decide
theorem codeRowGU_val : codeRowGU = 640 := by decide
theorem codeRowDown_val : codeRowDown = 160 := by decide
theorem scaleCountGU_val : scaleCountGU = 40 := by decide
theorem scaleCountDown_val : scaleCountDown = 10 := by decide
theorem totalBlob_val : totalBlob = 1382400 := by decide

theorem offsets_concrete :
    downCodeBase = 819200 ∧ guScaleBase = 1228800 ∧ downScaleBase = 1331200 := by decide

theorem blockDecomp : blockByteCount = 2 + blockSize * 2 / 8 := by decide
theorem blockSpansTwoChunks : blockSize = 2 * chunkWidth := by decide
theorem dimIsChunks : hdim = maxChunks * chunkWidth := by decide

theorem chunksPerRow_gu : hdim / chunkWidth = 2 * scaleCountGU := by decide
theorem chunksPerRow_d : ffn / chunkWidth = 2 * scaleCountDown := by decide
theorem ffnFitsInScratch : ffn / chunkWidth ≤ maxChunks := by decide

theorem codeByteLayout : codeRowGU = scaleCountGU * 16 ∧ codeRowDown = scaleCountDown * 16 := by decide

theorem planesTileBlob :
    guCodeBase ≤ downCodeBase ∧ downCodeBase ≤ guScaleBase ∧
    guScaleBase ≤ downScaleBase ∧ downScaleBase + hdim * scaleCountDown * 2 = totalBlob := by decide

theorem totalCodeAndScaleBytes :
    guScaleBase = 3 * (hdim * ffn * 2 / 8) ∧
    totalBlob - guScaleBase = 3 * (hdim * ffn / blockSize * 2) := by decide

-- row bounds: unfold constants via simp before omega
theorem guRowInCodes (r : Nat) (hr : r < ffn) :
    guCodeBase + (2 * r + 1) * codeRowGU + codeRowGU ≤ downCodeBase := by
  have h1 : codeRowGU = 640 := by decide
  have h2 : downCodeBase = 819200 := by decide
  have h3 : guCodeBase = 0 := rfl
  have hf : r < 640 := hr
  rw [h1, h2, h3]; omega

theorem downRowInCodes (r : Nat) (hr : r < hdim) :
    downCodeBase + (r + 1) * codeRowDown ≤ guScaleBase := by
  have h1 : codeRowDown = 160 := by decide
  have h2 : downCodeBase = 819200 := by decide
  have h3 : guScaleBase = 1228800 := by decide
  have hd : r < 2560 := hr
  rw [h1, h2, h3]; omega

theorem guScaleInRange (r : Nat) (hr : r < ffn) :
    guScaleBase + ((2 * r + 1) * scaleCountGU * 2 + scaleCountGU * 2) ≤ downScaleBase := by
  have h1 : scaleCountGU = 40 := by decide
  have h2 : guScaleBase = 1228800 := by decide
  have h3 : downScaleBase = 1331200 := by decide
  have hf : r < 640 := hr
  rw [h1, h2, h3]; omega

theorem downScaleInRange (r : Nat) (hr : r < hdim) :
    downScaleBase + (r + 1) * scaleCountDown * 2 ≤ totalBlob := by
  have h1 : scaleCountDown = 10 := by decide
  have h2 : downScaleBase = 1331200 := by decide
  have h3 : totalBlob = 1382400 := by decide
  have hd : r < 2560 := hr
  rw [h1, h2, h3]; omega

theorem chunkIdxBound (b : Nat) (hb : b < scaleCountGU) : 2 * b + 1 < maxChunks := by
  have h1 : scaleCountGU = 40 := by decide
  have h2 : maxChunks = 80 := by decide
  rw [h1] at hb; rw [h2]; omega

end Baloon.ExpertBlob

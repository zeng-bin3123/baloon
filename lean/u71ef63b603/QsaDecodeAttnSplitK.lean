set_option linter.unusedVariables false

namespace Baloon.SplitKAttn

-- § fixed geometry

def kHD : Nat := 256
def kGroup : Nat := 12
def kTile : Nat := 64
def kBlkSize : Nat := 256
def kNWarps : Nat := kBlkSize / 32

/-- Production constants: 24/2 = 12 grouped heads, 8 warps of 32 = 256 threads = 256 dims. -/
theorem fixed_geom : kGroup = 24 / 2 ∧ kNWarps = 8 ∧ kNWarps * 32 = kBlkSize ∧ kBlkSize = kHD := by decide

/-- Shape guard: only HD=256, nHead=12*nKvHeads. -/
def shapeOk (hd nh nkv cap nq : Nat) : Prop :=
  hd = kHD ∧ nh = kGroup * nkv ∧ 0 < cap ∧ nq ≤ 65535

/-- The batch dimension fits gridDim.z. -/
theorem batch_fits (hd nh nkv cap nq : Nat) (h : shapeOk hd nh nkv cap nq) : nq ≤ 65535 := h.2.2.2

-- § tiles

/-- Number of tiles (chunks). -/
def numTiles (cap : Nat) : Nat := (cap + kTile - 1) / kTile

/-- Tiles cover the capacity; the last starts before `cap`. -/
theorem tiles_span (cap : Nat) (h : 0 < cap) :
    cap ≤ numTiles cap * kTile ∧ (numTiles cap - 1) * kTile < cap := by
  simp only [numTiles, kTile]; omega

/-- Cells handled by tile `c`. -/
def tileCells (nIds c : Nat) : Nat := min kTile (nIds - c * kTile)

/-- A tile is empty exactly when its first id is past the selection. -/
theorem tileCells_zero_iff (nIds c : Nat) : tileCells nIds c = 0 ↔ nIds ≤ c * kTile := by
  simp only [tileCells, kTile]; omega

/-- Every id `j < nIds ≤ cap` falls in tile `j/64` at a valid offset. -/
theorem id_tile (nIds cap j : Nat) (hc : nIds ≤ cap) (hj : j < nIds) :
    j / kTile < numTiles cap ∧ j = j / kTile * kTile + j % kTile ∧
    j % kTile < tileCells nIds (j / kTile) := by
  simp only [numTiles, tileCells, kTile]; omega

/-- Tile ownership is unique. -/
theorem tile_unique (nIds c j : Nat) (hlo : c * kTile ≤ j) (hhi : j < c * kTile + tileCells nIds c) :
    c = j / kTile := by
  simp only [tileCells, kTile] at *; omega

-- § partial slots

/-- Partial slot for (kv head, tile). -/
def partSlot (nT kvh tile : Nat) : Nat := kvh * nT + tile

/-- Flat partial index for (slot, local head). -/
def flatPart (slot h : Nat) : Nat := slot * kGroup + h

/-- Distinct (kvh, tile, head) triples write distinct flat indices. -/
theorem flatPart_injective (nT k1 c1 h1 k2 c2 h2 : Nat)
    (hc1 : c1 < nT) (hc2 : c2 < nT) (hh1 : h1 < kGroup) (hh2 : h2 < kGroup)
    (he : flatPart (partSlot nT k1 c1) h1 = flatPart (partSlot nT k2 c2) h2) :
    k1 = k2 ∧ c1 = c2 ∧ h1 = h2 := by
  simp only [flatPart, partSlot, kGroup] at *
  have a : h1 = h2 := by omega
  have b : k1 * nT + c1 = k2 * nT + c2 := by omega
  subst a
  rcases Nat.lt_trichotomy k1 k2 with h | h | h
  · have : (k1 + 1) * nT ≤ k2 * nT := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · subst h; exact ⟨rfl, by omega, rfl⟩
  · have : (k2 + 1) * nT ≤ k1 * nT := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul] at this; omega

/-- The merge reads query head `h` from (h/12, h%12) which matches the chunk block's write. -/
theorem merge_reads_right (h : Nat) : h = h / kGroup * kGroup + h % kGroup ∧ h % kGroup < kGroup := by
  simp only [kGroup]; omega

/-- Chunk block writes heads `kvh*12..kvh*12+11`; merge sees the same kvh. -/
theorem chunk_merge_agree (kvh hl : Nat) (hl12 : hl < kGroup) :
    (kvh * kGroup + hl) / kGroup = kvh ∧ (kvh * kGroup + hl) % kGroup = hl := by
  simp only [kGroup] at *; omega

-- § thread coverage

/-- A lane's 8 dims: `lane*8 + j`. -/
def laneDim (lane j : Nat) : Nat := j + 8 * lane

/-- Every dim `< 256` is covered by exactly one (lane, offset). -/
theorem laneDim_cover (d : Nat) (hd : d < kHD) :
    d / 8 < 32 ∧ d % 8 < 8 ∧ laneDim (d / 8) (d % 8) = d := by
  simp only [laneDim, kHD] at *; omega

/-- Two loads at the same dim must share lane and offset. -/
theorem laneDim_injective (l1 j1 l2 j2 : Nat) (hj1 : j1 < 8) (hj2 : j2 < 8)
    (he : laneDim l1 j1 = laneDim l2 j2) : l1 = l2 ∧ j1 = j2 := by
  simp only [laneDim] at he; omega

/-- Int8 scale index. -/
def scaleOff (grp row d : Nat) : Nat := row * (kHD / grp) + d / grp

/-- All 8 values in one load share the same scale (group is a multiple of 8). -/
theorem one_scale_per_load (k row lane j : Nat) (hk : 0 < k) (hj : j < 8) :
    scaleOff (8 * k) row (lane * 8 + j) = scaleOff (8 * k) row (lane * 8) := by
  have e : (lane * 8 + j) / (8 * k) = lane * 8 / (8 * k) := by
    rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]; congr 1; omega
  simp only [scaleOff, e]

/-- Score loop: warp `w` takes cells `w, w+8, …` covering all 64. -/
theorem score_loop_cover (c : Nat) (hc : c < kTile) :
    c % kNWarps < kNWarps ∧ c = c % kNWarps + kNWarps * (c / kNWarps) ∧ c / kNWarps < 8 := by
  simp only [kTile, kNWarps, kBlkSize] at *; omega

/-- Softmax loop: warp w handles heads w and w+8 (covers all 12). -/
theorem softmax_cover (h : Nat) (hh : h < kGroup) :
    (h < kNWarps ∧ h % kNWarps = h) ∨ (kNWarps ≤ h ∧ h - kNWarps < kNWarps) := by
  simp only [kGroup, kNWarps, kBlkSize] at *; omega

/-- Lane pair: lane and lane+32 cover the 64 cells. -/
theorem lane_pair (c : Nat) (hc : c < kTile) : c < 32 ∨ (32 ≤ c ∧ c - 32 < 32) := by
  simp only [kTile] at *; omega

/-- Thread `t` owns dim `t` (256 threads = 256 dims). -/
theorem thread_is_dim (t : Nat) (ht : t < kBlkSize) : t < kHD := by
  simp only [kBlkSize, kHD] at *; omega

-- § merge identity

/-- Finite sum of `f(i)` for `i < n`. -/
def finSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => finSum f n + f n

/-- Scaling a sum scales each term. -/
theorem finSum_scale (f : Nat → Nat) (w n : Nat) : finSum f n * w = finSum (fun i => f i * w) n := by
  induction n with
  | zero => simp [finSum]
  | succ n ih => simp only [finSum, Nat.add_mul, ih]

/-- Sums of pointwise-equal functions agree. -/
theorem finSum_ext (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    finSum f n = finSum g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- Abstract exponential weight with the cocycle (telescoping) law. -/
structure ExpWeight where
  w : Int → Int → Nat
  telescope : ∀ a b c, w a b * w b c = w a c

/-- Chunk exp-sum. -/
def chunkExpSum (W : ExpWeight) (s : Nat → Nat → Int) (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  finSum (fun i => W.w (s c i) (m c)) (n c)

/-- Chunk value accumulator. -/
def chunkValAcc (W : ExpWeight) (s : Nat → Nat → Int) (v : Nat → Nat → Nat)
    (m : Nat → Int) (n : Nat → Nat) (c : Nat) : Nat :=
  finSum (fun i => W.w (s c i) (m c) * v c i) (n c)

/-- Merged sum equals single-pass: `Σ_c l_c·e^{m_c-M} = Σ_c Σ_i e^{s_i-M}`. -/
theorem merge_sum_ok (W : ExpWeight) (s : Nat → Nat → Int) (m : Nat → Int)
    (n : Nat → Nat) (M : Int) (C : Nat) :
    finSum (fun c => chunkExpSum W s m n c * W.w (m c) M) C =
    finSum (fun c => finSum (fun i => W.w (s c i) M) (n c)) C := by
  apply finSum_ext; intro c _; simp only [chunkExpSum]; rw [finSum_scale]
  apply finSum_ext; intro i _; exact W.telescope _ _ _

/-- Merged accumulator equals single-pass: `Σ_c acc_c·e^{m_c-M} = Σ_c Σ_i e^{s_i-M}·v_i`. -/
theorem merge_acc_ok (W : ExpWeight) (s : Nat → Nat → Int) (v : Nat → Nat → Nat)
    (m : Nat → Int) (n : Nat → Nat) (M : Int) (C : Nat) :
    finSum (fun c => chunkValAcc W s v m n c * W.w (m c) M) C =
    finSum (fun c => finSum (fun i => W.w (s c i) M * v c i) (n c)) C := by
  apply finSum_ext; intro c _; simp only [chunkValAcc]; rw [finSum_scale]
  apply finSum_ext; intro i _; rw [Nat.mul_assoc, Nat.mul_comm (v c i), ← Nat.mul_assoc, W.telescope]

/-- An empty tile contributes nothing. -/
theorem empty_tile_zero (w : Nat) : 0 * w = 0 := by simp

-- § merge max and output

/-- Running maximum over tile maxima. -/
def tileMax (m : Nat → Int) : Nat → Int
  | 0 => m 0
  | n + 1 => max (tileMax m n) (m n)

/-- Every tile max is at most the global max M. -/
theorem tile_le_global (m : Nat → Int) (C c : Nat) (hc : c < C) : m c ≤ tileMax m C := by
  induction C with
  | zero => omega
  | succ C ih => simp only [tileMax]; rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hc) with h | h
                 · have := ih h; omega
                 · subst h; omega

/-- Final output: acc/L when L>0, else 0. -/
def finalOut (acc L : Nat) : Nat := match L with | 0 => 0 | _ + 1 => acc / L

/-- All-empty → zero output. -/
theorem finalOut_zero (acc : Nat) : finalOut acc 0 = 0 := rfl

-- § scratch and batching

/-- Scratch allocation in floats. -/
def scratchSize (cap nHead : Nat) : Nat := numTiles cap * nHead * (kHD + 2) + 64

/-- The scratch fits acc + m + l arrays. -/
theorem scratch_fits (cap nHead : Nat) :
    numTiles cap * nHead * kHD + numTiles cap * nHead + numTiles cap * nHead ≤ scratchSize cap nHead := by
  simp only [scratchSize]; rw [Nat.mul_add]; omega

/-- Query offset within the batched q array. -/
def queryOff (nHead z i : Nat) : Nat := z * (nHead * kHD) + i

/-- Batched query rows are non-overlapping. -/
theorem query_disjoint (nHead z i : Nat) (hi : i < nHead * kHD) :
    z * (nHead * kHD) ≤ queryOff nHead z i ∧ queryOff nHead z i < (z + 1) * (nHead * kHD) := by
  simp only [queryOff]; rw [Nat.add_mul, Nat.one_mul]; omega

end Baloon.SplitKAttn

/-!
# MODULE: native_flash_attn_short
SOURCES: src/kernels/cuda/native_flash_attn.cu
Port: short-context flash-attention decode, 24 heads x 256 dims x 2 KV heads.
-/
set_option linter.unusedVariables false

namespace Ref.NativeFlashAttn

-- § launch and step contracts

def accepts : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Bool → Prop := fun nHead nHeadKv headDim idxBlock topK capacity maxContext stream =>
  stream = true ∧ nHead = 24 ∧ nHeadKv = 2 ∧ headDim = 256 ∧ idxBlock = 4 ∧ topK ≥ 256 ∧ capacity ≥ 256 ∧
  maxContext ≥ 1 ∧ maxContext ≤ 256

def stepValid : Nat → Nat → Nat → Nat → Nat → Prop := fun maxContext width nkv pos nbid =>
  width ≥ 1 ∧ width ≤ maxContext ∧ nkv = width ∧ pos + 1 = width ∧ nbid = width / 4

theorem fill_valid (maxContext pos : Nat) (h : pos + 1 ≤ maxContext) :
    stepValid maxContext (pos + 1) (pos + 1) pos ((pos + 1) / 4) := by
  unfold stepValid; exact ⟨by omega, h, rfl, by omega, rfl⟩

def qNaN : Nat := 0x7F_C0_00_00

theorem qNaN_is_nan : (qNaN / 2^23) % 256 = 255 ∧ qNaN % 2^23 ≠ 0 ∧ qNaN / 2^31 = 0 := by
  unfold qNaN; omega

theorem valid_cells_in_capacity (nh nkv hd ib tk cap mc : Nat) (st : Bool) (w n p b c : Nat)
    (ha : accepts nh nkv hd ib tk cap mc st) (hv : stepValid mc w n p b) (hc : c < w) : c < cap := by
  obtain ⟨_, _, _, _, _, _, h7, _, h9⟩ := ha
  obtain ⟨_, h2, _⟩ := hv; omega

-- § heads and scale

theorem kv_of_head (head : Nat) (h : head < 24) : head / 12 < 2 ∧ head = head / 12 * 12 + head % 12 := by
  exact ⟨by omega, by omega⟩

theorem scale_exact : 16 * 16 = 256 ∧ 625 * 16 = 10000 := by
  exact ⟨by omega, by omega⟩

-- § dimension ownership

def qDim : Nat → Nat → Nat → Nat := fun a b j => j + 4 * b + 32 * a

theorem qDim_cover (i : Nat) (hi : i < 128) : i / 32 < 4 ∧ (i % 32) / 4 < 8 ∧ i % 4 < 4 ∧ qDim (i / 32) ((i % 32) / 4) (i % 4) = i := by
  unfold qDim; exact ⟨by omega, by omega, by omega, by omega⟩

theorem qDim_injective (a1 b1 j1 a2 b2 j2 : Nat) (hb1 : b1 < 8) (hb2 : b2 < 8) (hj1 : j1 < 4) (hj2 : j2 < 4)
    (he : qDim a1 b1 j1 = qDim a2 b2 j2) : a1 = a2 ∧ b1 = b2 ∧ j1 = j2 := by
  unfold qDim at he; omega

theorem qreg_slot (a j : Nat) (ha : a < 4) (hj : j < 4) : 32 * a / 8 + j < 16 := by
  have : 32 * a / 8 = 4 * a := by omega; omega

-- § cell ownership in a tile

theorem lane_and_not7 (lane : Nat) : lane - lane % 8 = lane / 8 * 8 := by
  have := Nat.div_add_mod lane 8; omega

def tileCell : Nat → Nat → Nat → Nat → Nat := fun base warp g row =>
  row + g * 8 + warp * 32 + base

theorem tileCell_cover (base c : Nat) (h1 : base ≤ c) (h2 : c < base + 128) :
    (c - base) / 32 < 4 ∧ ((c - base) % 32) / 8 < 4 ∧ (c - base) % 8 < 8 ∧
    tileCell base ((c - base) / 32) (((c - base) % 32) / 8) ((c - base) % 8) = c := by
  unfold tileCell; exact ⟨by omega, by omega, by omega, by omega⟩

theorem tileCell_injective (base w1 g1 r1 w2 g2 r2 : Nat) (hg1 : g1 < 4) (hg2 : g2 < 4) (hr1 : r1 < 8) (hr2 : r2 < 8)
    (he : tileCell base w1 g1 r1 = tileCell base w2 g2 r2) : w1 = w2 ∧ g1 = g2 ∧ r1 = r2 := by
  unfold tileCell at he; omega

theorem two_tiles (c : Nat) (h : c < 256) : (c < 128 ∧ 0 ≤ c) ∨ (128 ≤ c ∧ c < 128 + 128) := by
  rcases Nat.lt_or_ge c 128 with h1 | h1
  · exact Or.inl ⟨h1, Nat.zero_le _⟩
  · exact Or.inr ⟨h1, by omega⟩

-- § K/V addressing and masking

def kvIdx : Nat → Nat → Nat → Nat := fun cell kv d =>
  d + (kv + cell * 2) * 256

theorem kvIdx_in_span (cap cell kv d : Nat) (hc : cell < cap) (hk : kv < 2) (hd : d < 256) :
    kvIdx cell kv d < cap * 512 ∧ cap * 1024 = 2 * (cap * 512) := by
  unfold kvIdx; constructor <;> omega

def maskedRead : Nat → Nat → Int → Int := fun width cell x =>
  if width > cell then x else 0

theorem masked_zero (width cell : Nat) (x : Int) (h : width ≤ cell) : maskedRead width cell x = 0 := by
  unfold maskedRead; split <;> omega

-- § online softmax

structure ExpW : Type where
  E : Int → Int → Nat
  cocycle : ∀ (a : Int) (b : Int) (c : Int), E a b * E b c = E a c

def sumN : (Nat → Nat) → Nat → Nat := fun f n =>
  match n with
  | 0 => 0
  | n + 1 => sumN f n + f n

theorem sumN_mul (f : Nat → Nat) (w n : Nat) : sumN f n * w = sumN (fun i => f i * w) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => unfold sumN; rw [Nat.add_mul, ih]

theorem sumN_congr (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold sumN; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

def onlineSum : ExpW → (Nat → Int) → (Nat → Int) → Nat → Nat := fun W s m n =>
  match n with
  | 0 => 0
  | n + 1 => W.E (s n) (m (n + 1)) + onlineSum W s m n * W.E (m n) (m (n + 1))

theorem onlineSum_exact (W : ExpW) (s m : Nat → Int) (n : Nat) :
    onlineSum W s m n = sumN (fun i => W.E (s i) (m n)) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold onlineSum sumN
    rw [ih, sumN_mul]
    congr 1
    exact sumN_congr _ _ _ (fun i _ => W.cocycle _ _ _)

def onlineAcc : ExpW → (Nat → Int) → (Nat → Int) → (Nat → Nat) → Nat → Nat := fun W s m v n =>
  match n with
  | 0 => 0
  | n + 1 => v n * W.E (s n) (m (n + 1)) + onlineAcc W s m v n * W.E (m n) (m (n + 1))

theorem onlineAcc_exact (W : ExpW) (s m : Nat → Int) (v : Nat → Nat) (n : Nat) :
    onlineAcc W s m v n = sumN (fun i => W.E (s i) (m n) * v i) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold onlineAcc sumN
    rw [ih, sumN_mul]
    congr 1
    · ring
    · apply sumN_congr; intro i _
      rw [Nat.mul_assoc, Nat.mul_comm (v i), ← Nat.mul_assoc, W.cocycle]

theorem warp_merge (W : ExpW) (s : Nat → Nat → Int) (mw : Nat → Int) (n : Nat → Nat) (M : Int) (Wn : Nat) :
    sumN (fun w => sumN (fun i => W.E (s w i) (mw w)) (n w) * W.E (mw w) M) Wn =
    sumN (fun w => sumN (fun i => W.E (s w i) M) (n w)) Wn := by
  apply sumN_congr; intro w _
  rw [sumN_mul]
  exact sumN_congr _ _ _ (fun i _ => W.cocycle _ _ _)

-- § final reduction

def tileIdx : Nat → Nat → Nat → Nat → Nat → Nat := fun warp g b a j =>
  2 * j + 2 * (b * 4 + 32 * a) + g * 256 + warp * 1024

theorem tileIdx_bounds (warp g b a j : Nat) (hw : warp < 4) (hg : g < 4) (hb : b < 8) (ha : a < 4) (hj : j < 4) :
    tileIdx warp g b a j + 1 < 4 * 4 * 256 := by
  unfold tileIdx; omega

theorem final_partials (w group i0 tid : Nat) (hw : w < 4) (hg : group < 4) (hi : i0 < 256) (ht : tid < 128) (hi0 : i0 % 128 = 0) :
    w * 4 * 256 + group * 256 + i0 + tid < 4 * 4 * 256 + 128 := by
  have : i0 ≤ 128 := by omega; omega

-- § spans

def overlaps : Nat → Nat → Nat → Nat → Prop := fun a an b bn =>
  b < a + an ∧ a < b + bn

theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn ↔ overlaps b bn a an := by
  unfold overlaps; constructor <;> (intro ⟨h1, h2⟩; exact ⟨h2, h1⟩)

theorem adjacent_disjoint (a an : Nat) : ¬ overlaps a an (a + an) 4 := by
  unfold overlaps; omega

end Ref.NativeFlashAttn

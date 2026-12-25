/-!
# MODULE: s2_expert_grouped
SOURCES: src/kernels/cuda/s2_expert_grouped.cu
Port: grouped GPU MoE expert for 2-bit (S2/Q2_0) blobs with Q8_0 activations.
-/
set_option linter.unusedVariables false

namespace Ref.S2Expert

-- § blob geometry

def H : Nat := 256 * 10
def FF : Nat := 128 * 5
def QK : Nat := 32 * 2
def ROW_GU : Nat := H / 4
def ROW_D : Nat := FF / 4
def SC_GU : Nat := H / QK
def SC_D : Nat := FF / QK
def O_D_CODES : Nat := ROW_GU * (2 * FF)
def O_GU_SCALES : Nat := ROW_D * H + O_D_CODES
def O_D_SCALES : Nat := SC_GU * 2 * (2 * FF) + O_GU_SCALES
def BLOB_END : Nat := SC_D * 2 * H + O_D_SCALES

theorem geometry_values : ROW_GU = 640 ∧ ROW_D = 160 ∧ SC_GU = 40 ∧ SC_D = 10 ∧ O_D_CODES = 819200 ∧
    O_GU_SCALES = 1228800 ∧ O_D_SCALES = 1331200 ∧ BLOB_END = 1382400 := by
  unfold ROW_GU ROW_D SC_GU SC_D O_D_CODES O_GU_SCALES O_D_SCALES BLOB_END H FF QK
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem gu_row_region (i : Nat) (hi : i < 2 * FF) : (i + 1) * ROW_GU ≤ O_D_CODES := by
  unfold ROW_GU O_D_CODES FF H; omega

theorem d_row_region (r : Nat) (hr : r < H) : O_D_CODES + (r + 1) * ROW_D ≤ O_GU_SCALES := by
  unfold ROW_D O_GU_SCALES O_D_CODES ROW_GU FF H; omega

theorem scale_regions (i r : Nat) (hi : i < 2 * FF) (hr : r < H) :
    O_GU_SCALES + (i + 1) * SC_GU * 2 ≤ O_D_SCALES ∧ O_D_SCALES + (r + 1) * SC_D * 2 ≤ BLOB_END := by
  unfold SC_GU SC_D O_D_SCALES O_GU_SCALES O_D_CODES BLOB_END ROW_GU ROW_D FF H QK; omega

-- § the dot product

def dp4a : Int → Int → Int → Int → Int → Int → Int → Int → Int → Int := fun a0 a1 a2 a3 x0 x1 x2 x3 acc =>
  acc + a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3

theorem dp4a_bias (c0 c1 c2 c3 x0 x1 x2 x3 s hx : Int) :
    dp4a c0 c1 c2 c3 x0 x1 x2 x3 s - dp4a 1 1 1 1 x0 x1 x2 x3 hx =
    (s - hx) + ((c0 - 1) * x0 + (c1 - 1) * x1 + (c2 - 1) * x2 + (c3 - 1) * x3) := by
  unfold dp4a; omega

def sumZ : (Nat → Int) → Nat → Int := fun f n =>
  match n with
  | 0 => 0
  | n + 1 => sumZ f n + f n

theorem s2_dot_identity (c x : Nat → Int) (dw dx : Int) (n : Nat) :
    sumZ (fun j => (c j - 1) * dw * x j * dx) n = dw * dx * (sumZ (fun j => c j * x j) n - sumZ x n) := by
  induction n with
  | zero => simp [sumZ]
  | succ n ih => simp only [sumZ]; rw [ih]; ring

theorem code_byte_fields (b : Nat) (hb : b < 256) :
    b = b % 4 + 4 * ((b / 4) % 4) + 16 * ((b / 16) % 4) + 64 * ((b / 64) % 4) := by
  have h1 : b / 64 < 4 := by omega; omega

def codeWord : Nat → Nat → Nat → Nat → Nat := fun f0 f1 f2 f3 =>
  f3 * 16777216 + f2 * 65536 + f1 * 256 + f0

theorem codeWord_bytes (f0 f1 f2 f3 : Nat) (h0 : f0 < 4) (h1 : f1 < 4) (h2 : f2 < 4) (h3 : f3 < 4) :
    codeWord f0 f1 f2 f3 % 256 = f0 ∧ (codeWord f0 f1 f2 f3 / 2^8) % 256 = f1 ∧
    (codeWord f0 f1 f2 f3 / 2^16) % 256 = f2 ∧ codeWord f0 f1 f2 f3 / 2^24 = f3 := by
  unfold codeWord; constructor <;> [skip; constructor <;> [skip; constructor]] <;> omega

theorem chunk_elements (e : Nat) (he : e < 32) : e / 4 < 8 ∧ e % 4 < 4 ∧ e = 4 * (e / 4) + e % 4 := by
  exact ⟨by omega, by omega, by omega⟩

theorem chunk_scale (c : Nat) (hc : c < H / 32) :
    c / 2 < SC_GU ∧ (c / 2) * QK ≤ c * 32 ∧ c * 32 + 32 ≤ (c / 2 + 1) * QK := by
  unfold SC_GU QK H at *; omega

theorem q8_data_misaligned (c : Nat) (hc : c % 2 = 0) : (c * 34 + 2) % 4 = 2 := by
  obtain ⟨k, rfl⟩ := Nat.dvd_of_mod_eq_zero hc; omega

-- § gate/up rows and the gate-major layout

def slotRow : Nat → Bool × Nat := fun i =>
  (decide (i % 2 = 1), i / 2)

theorem slotRow_spec (i : Nat) : (i % 2 = 0 → slotRow i = (false, i / 2)) ∧ (i % 2 = 1 → slotRow i = (true, (i - 1) / 2)) := by
  unfold slotRow; constructor
  · intro h; simp [h]
  · intro h; simp [h]; omega

def guOut : Nat → Nat → Nat → Nat := fun nHits h i =>
  i / 2 + h * FF + (if i % 2 = 1 then FF * nHits else 0)

theorem guOut_regions (nHits h i : Nat) (hh : h < nHits) (hi : i < 2 * FF) :
    (i % 2 = 0 → guOut nHits h i < nHits * FF) ∧
    (i % 2 = 1 → nHits * FF ≤ guOut nHits h i ∧ guOut nHits h i < 2 * (nHits * FF)) := by
  unfold guOut FF at *
  constructor
  · intro hp; simp [hp]; omega
  · intro hp; simp [hp]; constructor <;> omega

theorem swiglu_pairs (nHits h r : Nat) : guOut nHits h (2 * r) + nHits * FF = guOut nHits h (2 * r + 1) := by
  unfold guOut
  have h1 : (2 * r) % 2 = 0 := Nat.mul_mod_right 2 r
  have h2 : (2 * r + 1) % 2 = 1 := by omega
  have h3 : (2 * r) / 2 = r := by omega
  have h4 : (2 * r + 1) / 2 = r := by omega
  simp [h1, h2, h3, h4]; ring

theorem guOut_injective (nHits h1 i1 h2 i2 : Nat) (hh1 : h1 < nHits) (hh2 : h2 < nHits) (hi1 : i1 < 2 * FF) (hi2 : i2 < 2 * FF)
    (he : guOut nHits h1 i1 = guOut nHits h2 i2) : h1 = h2 ∧ i1 = i2 := by
  have r1 := guOut_regions nHits h1 i1 hh1 hi1
  have r2 := guOut_regions nHits h2 i2 hh2 hi2
  have par : i1 % 2 = i2 % 2 := by
    rcases Nat.mod_two_eq_zero_or_one i1 with a | a <;> rcases Nat.mod_two_eq_zero_or_one i2 with b | b <;>
      simp_all [a, b] <;> (try (have := r1.1 a; have := (r2.2 b).1; omega)) <;> (try (have := r2.1 b; have := (r1.2 a).1; omega))
  unfold guOut at he; simp only [par] at he
  have e : h1 * FF + i1 / 2 = h2 * FF + i2 / 2 := by split at he <;> omega
  have q1 : i1 / 2 < FF := by unfold FF at *; omega
  have q2 : i2 / 2 < FF := by unfold FF at *; omega
  rcases Nat.lt_trichotomy h1 h2 with h | h | h
  · exfalso; have := Nat.mul_le_mul_right FF h; rw [Nat.add_mul, Nat.one_mul] at this; omega
  · exact ⟨h, by omega⟩
  · exfalso; have := Nat.mul_le_mul_right FF h; rw [Nat.add_mul, Nat.one_mul] at this; omega

theorem per_hit_layout_breaks : (2 * FF + 0 = 1 * (2 * FF) + 0) ∧ (2 * FF + 0 ≠ 0 * (2 * FF) + FF + 0) := by
  unfold FF; omega

-- § down rows and destinations

def downOut : Nat → Nat → Nat := fun dst r => r + H * dst

theorem downOut_injective (d1 r1 d2 r2 : Nat) (h1 : r1 < H) (h2 : r2 < H) (he : downOut d1 r1 = downOut d2 r2) :
    d1 = d2 ∧ r1 = r2 := by
  unfold downOut H at *; omega

def hitActive : Nat → Nat → Bool := fun count h => decide (h < count)

theorem hit_inactive (count h : Nat) (hh : count ≤ h) : hitActive count h = false := by
  unfold hitActive; simp; omega

-- § hit compaction

def countTo : (Nat → Bool) → Nat → Nat := fun p n =>
  match n with
  | 0 => 0
  | n + 1 => countTo p n + if p n then 1 else 0

theorem countTo_mono (p : Nat → Bool) {i j : Nat} (h : i ≤ j) : countTo p i ≤ countTo p j := by
  induction j with
  | zero => simp_all [Nat.le_zero.mp h]
  | succ j ih =>
    rcases Nat.lt_or_eq_of_le h with h' | h'
    · calc countTo p i ≤ countTo p j := ih (by omega)
        _ ≤ countTo p j + if p j then 1 else 0 := Nat.le_add_right _ _
        _ = countTo p (j + 1) := by simp [countTo]
    · rw [h']

theorem rank_strict (p : Nat → Bool) (i j : Nat) (hij : i < j) (hp : p i = true) : countTo p i < countTo p j := by
  have h1 := countTo_mono p (show i + 1 ≤ j by omega)
  unfold countTo at h1; simp [hp] at h1; omega

theorem rank_lt_count (p : Nat → Bool) (i k : Nat) (hi : i < k) (hp : p i = true) : countTo p i < countTo p k := by
  exact rank_strict p i k hi hp

theorem countTo_append (p : Nat → Bool) (a b : Nat) : countTo p (a + b) = countTo p a + countTo (fun i => p (a + i)) b := by
  induction b with
  | zero => simp [countTo]
  | succ b ih =>
    rw [show a + (b + 1) = a + b + 1 from by omega]
    simp only [countTo]; rw [ih]; ring_nf; congr 1; omega

-- § grouping and verify window

def entTok : Nat → Nat → Nat := fun k i => i / k

theorem entTok_lt (k T i : Nat) (hk : 0 < k) (hi : i < T * k) : entTok k i < T := by
  exact (Nat.div_lt_iff_lt_mul hk).2 hi

theorem launch_limits (n k : Nat) (hn : 1 ≤ n ∧ n ≤ 128) (hk : 1 ≤ k ∧ k ≤ 32) : n ≤ 4 * 32 ∧ k ≤ 32 := by
  obtain ⟨_, hn2⟩ := hn; obtain ⟨_, hk2⟩ := hk; exact ⟨by omega, hk2⟩

theorem grouped_grids : 2 * FF / 32 * 32 = 2 * FF ∧ H / 64 * 64 = H := by
  unfold FF H; omega

-- § CPU-order reduction

def rnd : Nat → Nat := fun x =>
  if x < 4 then x
  else if x < 8 then (x / 2) * 2
  else if x < 16 then (x / 4) * 4
  else if x < 32 then (x / 8) * 8
  else (x / 16) * 16

def ra : Nat → Nat → Nat := fun a b => rnd (a + b)

def t412 : (Nat → Nat → Nat) → (Nat → Nat) → Nat := fun add v =>
  add (add (add (v 0) (v 4)) (add (v 1) (v 5)))
      (add (add (v 2) (v 6)) (add (v 3) (v 7)))

def t421 : (Nat → Nat → Nat) → (Nat → Nat) → Nat := fun add v =>
  add (add (add (v 0) (v 4)) (add (v 2) (v 6)))
      (add (add (v 1) (v 5)) (add (v 3) (v 7)))

theorem t412_exact (v : Nat → Nat) : t412 (· + ·) v = v 0 + v 1 + v 2 + v 3 + v 4 + v 5 + v 6 + v 7 := by
  unfold t412; omega

theorem trees_differ_rounded :
    t412 ra (fun i => [2, 1, 1, 3, 2, 0, 3, 0].getD i 0) ≠ t421 ra (fun i => [2, 1, 1, 3, 2, 0, 3, 0].getD i 0) := by
  unfold t412 t421 ra rnd; exact (by decide)

theorem correction_placement_matters : rnd (rnd (5 + 5) + 5) ≠ rnd (5 + rnd (5 + 5)) ∨ rnd (6 + 3) ≠ rnd 6 + rnd 3 := by
  unfold rnd; exact (by decide)

def clamp127 : Int → Int := fun v =>
  if v < -127 then -127
  else if 127 < v then 127
  else v

theorem clamp127_range (v : Int) : -127 ≤ clamp127 v ∧ clamp127 v ≤ 127 := by
  unfold clamp127; split <;> [exact ⟨le_refl _, by omega⟩; split <;> omega]

theorem clamp127_id (v : Int) (h1 : -127 ≤ v) (h2 : v ≤ 127) : clamp127 v = v := by
  unfold clamp127; split <;> [omega; split <;> omega]

-- § scratch

def align16 : Nat → Nat := fun x => ((x + 15) / 16) * 16

theorem align16_spec (x : Nat) : x ≤ align16 x ∧ align16 x % 16 = 0 ∧ align16 x < x + 16 := by
  unfold align16; exact ⟨by omega, by omega, by omega⟩

theorem scratch_regions (gu q8 hs : Nat) :
    align16 gu ≤ align16 gu ∧ align16 gu + align16 q8 ≤ align16 gu + align16 q8 + align16 hs ∧
    gu ≤ align16 gu ∧ q8 ≤ align16 q8 := by
  have hgu := align16_spec gu; have hq8 := align16_spec q8
  exact ⟨le_refl _, by omega, hgu.1, hq8.1⟩

end Ref.S2Expert


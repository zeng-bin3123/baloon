-- ExpertCacheResidency: VRAM-resident expert tier slot algebra
namespace ExpertCacheResidency

def lo : Nat → Nat → Nat → Nat := fun slots nl l => l * (slots / nl)

def hi (slots nl l : Nat) : Nat := match Nat.decEq l (nl - 1) with
  | isTrue _ => slots
  | isFalse _ => (l + 1) * (slots / nl)

theorem lo_le_hi {slots nl l : Nat} (h : 0 < nl) (hl : l < nl) : lo slots nl l ≤ hi slots nl l := by
  simp only [lo, hi]
  split
  · calc l * (slots / nl) ≤ nl * (slots / nl) := Nat.mul_le_mul_right _ (by omega)
      _ ≤ slots := Nat.mul_div_le slots nl
  · exact Nat.mul_le_mul_right _ (by omega)

theorem hi_le_slots {slots nl l : Nat} (hl : l < nl) : hi slots nl l ≤ slots := by
  simp only [hi]; split
  · omega
  · calc (l + 1) * (slots / nl) ≤ nl * (slots / nl) := Nat.mul_le_mul_right _ (by omega)
      _ ≤ slots := Nat.mul_div_le slots nl

theorem hi_eq_next_lo {slots nl l : Nat} (hl : l + 1 < nl) : hi slots nl l = lo slots nl (l + 1) := by
  simp only [hi, lo]; split
  · omega
  · rfl

theorem last_hi {slots nl : Nat} : hi slots nl (nl - 1) = slots := by
  simp only [hi]; split
  · rfl
  · omega

def quotaSum (slots nl : Nat) : Nat → Nat := fun
  | 0 => 0
  | m + 1 => quotaSum slots nl m + (hi slots nl m - lo slots nl m)

theorem quotaSum_prefix {slots nl : Nat} (hnl : 0 < nl) :
    ∀ m, m ≤ nl - 1 → quotaSum slots nl m = m * (slots / nl) := by
  intro m; induction m with
  | zero => simp [quotaSum]
  | succ m ih =>
    intro hm
    simp only [quotaSum, ih (by omega)]
    have e1 : hi slots nl m = (m + 1) * (slots / nl) := by
      simp only [hi]; split <;> omega
    have e2 : lo slots nl m = m * (slots / nl) := rfl
    rw [e1, e2]
    have : m * (slots / nl) ≤ (m + 1) * (slots / nl) := Nat.mul_le_mul_right _ (by omega)
    omega

theorem quotaSum_total {slots nl : Nat} (hnl : 0 < nl) : quotaSum slots nl nl = slots := by
  obtain ⟨n, rfl⟩ : ∃ n, nl = n + 1 := ⟨nl - 1, by omega⟩
  simp only [quotaSum]
  rw [quotaSum_prefix hnl n (by omega)]
  have hh : hi slots (n + 1) n = slots := by simp only [hi]; split <;> omega
  have hl : lo slots (n + 1) n = n * (slots / (n + 1)) := rfl
  rw [hh, hl]
  have h1 : n * (slots / (n + 1)) ≤ (n + 1) * (slots / (n + 1)) := Nat.mul_le_mul_right _ (by omega)
  have h2 := Nat.mul_div_le slots (n + 1)
  omega

def admitStep : Nat → Nat → Nat := fun next bound =>
  if next < bound then next + 1 else next

theorem admitStep_le {next hi : Nat} (h : next ≤ hi) : admitStep next hi ≤ hi := by
  show (if next < hi then next + 1 else next) ≤ hi; split <;> omega

theorem admitStep_full {next hi : Nat} (h : hi ≤ next) : admitStep next hi = next := by
  show (if next < hi then next + 1 else next) = next; split <;> omega

def admitN (fuel n bound : Nat) : Nat :=
  match fuel with
  | 0 => n
  | k + 1 => admitN k (admitStep n bound) bound

theorem admitN_le {hi : Nat} : ∀ (k n : Nat), n ≤ hi → admitN k n hi ≤ hi := by
  intro k; induction k with
  | zero => intro n h; exact h
  | succ k ih => intro n h; exact ih _ (admitStep_le h)

theorem global_policy_confinement : 25 * 10 < 256 ∧ 256 ≤ 26 * 10 := by omega

def pairsOk : Nat → Nat → List (Nat × Nat) → Bool := fun nl ne ps =>
  ps.all fun p => decide (p.1 < nl) && decide (p.2 < ne)

theorem pairsOk_mem {nl ne : Nat} {ps : List (Nat × Nat)} (h : pairsOk nl ne ps = true)
    {p : Nat × Nat} (hp : p ∈ ps) : p.1 < nl ∧ p.2 < ne := by
  simp only [pairsOk, List.all_eq_true] at h; simpa using h p hp

def headerOk : Nat → Nat → Nat → Nat → Nat → Nat → Bool :=
  fun nl ne want nr L E => decide (nl = L) && decide (ne = E) && decide (nr ≤ want)

theorem headerOk_ranked_le {nl ne want nr L E : Nat} (h : headerOk nl ne want nr L E = true) :
    nr ≤ want := by
  simp only [headerOk, Bool.and_eq_true, decide_eq_true_eq] at h; omega

theorem headerOk_geometry {nl ne want nr L E : Nat} (h : headerOk nl ne want nr L E = true) :
    nl = L ∧ ne = E := by
  simp only [headerOk, Bool.and_eq_true, decide_eq_true_eq] at h; exact ⟨h.1.1, h.1.2⟩

def align256 : Nat → Nat := fun n => (n + 255) / 256 * 256

theorem align256_ge (n : Nat) : n ≤ align256 n := by
  show n ≤ (n + 255) / 256 * 256; omega

theorem align256_mod (n : Nat) : align256 n % 256 = 0 := by
  show (n + 255) / 256 * 256 % 256 = 0; omega

theorem align256_lt (n : Nat) : align256 n < n + 256 := by
  show (n + 255) / 256 * 256 < n + 256; omega

def arenaBytes : Nat → Nat → Nat := fun slots blob => slots * blob

theorem slots4105_fits_note : arenaBytes 4105 1382400 ≤ 5413 * 1048576 := by
  show 4105 * 1382400 ≤ 5413 * 1048576; omega

theorem slots4105_fits_free : arenaBytes 4105 1382400 ≤ 6414 * 1048576 := by
  show 4105 * 1382400 ≤ 6414 * 1048576; omega

end ExpertCacheResidency

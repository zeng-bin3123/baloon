-- SamplerChain: penalties, greedy argmax, Philox uniform, top-k/top-p
namespace Ref.Sampler

def applyPenalty : Int → Nat → Int → Int → Int → Int :=
  fun logit count rep freq present =>
    if count = 0 then logit
    else (if logit ≤ 0 then logit * rep else logit / rep) - ((count : Int) * freq + 1 * present)

theorem penalty_zero_count (logit rep freq present : Int) :
    applyPenalty logit 0 rep freq present = logit := by
  simp [applyPenalty]

theorem presence_is_boolean (logit rep present : Int) (c₁ c₂ : Nat) (h₁ : 0 < c₁) (h₂ : 0 < c₂) :
    applyPenalty logit c₁ rep 0 present = applyPenalty logit c₂ rep 0 present := by
  have n1 : c₁ ≠ 0 := by omega
  have n2 : c₂ ≠ 0 := by omega
  unfold applyPenalty; simp [n1, n2]

theorem penalty_negative_multiplies : applyPenalty (-3) 1 2 0 0 = -6 := by
  simp [applyPenalty]

theorem penalty_positive_divides : applyPenalty 6 1 2 0 0 = 3 := by
  simp [applyPenalty]

theorem naive_division_inverts : (-6 : Int) < (-3) / 2 := by omega

def winLen : Int → Int → Int := fun plen hl => max 0 (min plen hl)

theorem winLen_nonneg (plen hl : Int) : 0 ≤ winLen plen hl := by simp [winLen]; omega

theorem winLen_le (plen hl : Int) (h : 0 ≤ hl) : winLen plen hl ≤ hl := by simp [winLen]; omega

theorem winStart_tail (plen hl : Int) : (hl - winLen plen hl) + winLen plen hl = hl := by
  simp only [winLen]; omega

abbrev Beats (v i w j : Nat) : Prop := w < v ∨ (v = w ∧ i < j)

theorem beats_asymm (v i w j : Nat) : Beats v i w j → ¬ Beats w j v i := by
  intro h1 h2; cases h1 with
  | inl hv => cases h2 with | inl hw => omega | inr hw => omega
  | inr hv => cases h2 with | inl hw => omega | inr hw => omega

theorem beats_trans (a i b j c k : Nat) : Beats a i b j → Beats b j c k → Beats a i c k := by
  intro h1 h2; cases h1 with
  | inl ha => left; cases h2 with | inl hb => omega | inr hb => omega
  | inr ha => cases h2 with
    | inl hb => left; omega
    | inr hb => right; exact ⟨by omega, by omega⟩

theorem beats_total (v w i j : Nat) (h : i ≠ j) : Beats v i w j ∨ Beats w j v i := by
  by_cases hv : w < v
  · exact Or.inl (Or.inl hv)
  · by_cases hw : v < w
    · exact Or.inr (Or.inl hw)
    · have veq : v = w := by omega
      by_cases hij : i < j
      · exact Or.inl (Or.inr ⟨veq, hij⟩)
      · exact Or.inr (Or.inr ⟨veq.symm, by omega⟩)

theorem sentinel_loses (v w i n : Nat) (hw : w ≤ v) (hi : i < n) : Beats v i w n := by
  by_cases h : w < v
  · exact Or.inl h
  · exact Or.inr ⟨by omega, hi⟩

theorem final_index_lt (wi n : Nat) (hn : 0 < n) : (if wi < n then wi else 0) < n := by
  by_cases h : wi < n <;> simp [h] <;> omega

theorem warp_fold_span : 16 + 8 + 4 + 2 + 1 = 32 - 1 := by omega

theorem block_warps : (1024 + 31) / 32 = 32 := by omega

theorem zero_scale_collapses (a b : Int) : 0 * a = 0 * b :=
  (Int.zero_mul a).trans (Int.zero_mul b).symm

theorem pos_scale_monotone (c a b : Int) (hc : 0 < c) : a < b ↔ c * a < c * b :=
  ⟨fun h => Int.mul_lt_mul_of_pos_left h hc,
   fun h => by
     by_contra hn
     exact not_lt.mpr (Int.mul_le_mul_of_nonneg_left (not_lt.mp hn) (Int.le_of_lt hc)) h⟩

theorem philox_u24_lt (c0 : Nat) (h : c0 < 4294967296) : c0 / 256 < 16777216 := by
  show c0 / 256 < 16777216; omega

def kClamp : Nat → Nat := fun topK => if topK > 0 then min topK 64 else 0

theorem kClamp_le (topK : Nat) : kClamp topK ≤ 64 := by simp [kClamp]; split <;> omega

def cutAdj : Nat → Nat → Nat → Nat := fun cut minKeep nKeep =>
  if cut < minKeep then min minKeep nKeep else cut

theorem cutAdj_le (cut minKeep nKeep : Nat) (h : cut ≤ nKeep) : cutAdj cut minKeep nKeep ≤ nKeep := by
  simp only [cutAdj]; split <;> omega

theorem cutAdj_pos (cut minKeep nKeep : Nat) (h1 : 1 ≤ minKeep) (h2 : 1 ≤ nKeep) (h3 : 1 ≤ cut) :
    1 ≤ cutAdj cut minKeep nKeep := by
  simp only [cutAdj]; split <;> omega

theorem grid_covers (n : Nat) : n ≤ (n + 63) / 64 * 64 ∧ (n + 63) / 64 * 64 < n + 64 :=
  ⟨by omega, by omega⟩

end Ref.Sampler

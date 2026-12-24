/-!
# MODULE: sampler_chain
SOURCES: src/kernels/cuda/sampler.cu
Token sampler: parallel greedy argmax and per-token sampling with truncation and penalties.
-/

namespace SamplerChain

-- § execution order

inductive Stage where
  | penalties
  | topK
  | topP
  | temperature
  | pick
deriving DecidableEq, Repr

def implemented : List Stage := [Stage.topK, Stage.topP, Stage.temperature, Stage.penalties, Stage.pick]

theorem temperature_after_filters :
    implemented.idxOf .temperature > implemented.idxOf .topK ∧
    implemented.idxOf .temperature > implemented.idxOf .topP := by
  simp only [implemented]; decide

theorem penalties_after_temperature : implemented.idxOf .penalties > implemented.idxOf .temperature := by
  simp only [implemented]; decide

theorem header_diagram_differs :
    [Stage.penalties, .topK, .topP, .temperature, .pick] ≠ implemented := by
  simp only [implemented]; decide

-- § penalty logic

def penalize (logit : Int) (cnt : Nat) (r freq pres : Int) : Int :=
  if cnt = 0 then logit
  else (if logit ≤ 0 then logit * r else logit / r) - (cnt * freq + (if cnt > 0 then 1 else 0) * pres)

theorem penalize_absent (l r f p : Int) : penalize l 0 r f p = l := by
  simp only [penalize]; rfl

theorem penalize_le (l r f p : Int) (cnt : Nat) (hr : 1 ≤ r) (hf : 0 ≤ f) (hp : 0 ≤ p) :
    penalize l cnt r f p ≤ l := by
  unfold penalize
  split
  · exact Int.le_refl _
  · have hc : (0 : Int) ≤ cnt * f := Int.mul_nonneg (Int.natCast_nonneg cnt) hf
    split
    · have : l * r ≤ l := by
        have := Int.mul_le_mul_of_nonpos_left (by omega : l ≤ 0) hr
        simpa using this
      have : (0 : Int) ≤ (if cnt > 0 then 1 else 0) * p := by split <;> simp [hp]
      omega
    · have : l / r ≤ l := Int.ediv_le_self r (by omega)
      have : (0 : Int) ≤ (if cnt > 0 then 1 else 0) * p := by split <;> simp [hp]
      omega

theorem naive_division_inverts : (-10 : Int) / 2 > -10 ∧ penalize (-10) 1 2 0 0 = -20 := by
  constructor <;> decide

theorem presence_boolean (c c' : Nat) (hc : 0 < c) (hc' : 0 < c') (p : Int) :
    (if c > 0 then (1 : Int) else 0) * p = (if c' > 0 then (1 : Int) else 0) * p := by
  simp only [hc, hc', ite_true]

theorem frequency_linear (c : Nat) (f : Int) : ((c + 1 : Nat) : Int) * f = c * f + f := by
  rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]

theorem order_observable : penalize (5 * 2) 1 1 1 0 ≠ penalize 5 1 1 1 0 * 2 := by
  unfold penalize; decide

-- § history window

def window (penaltyLen historyLen : Int) : Int × Int :=
  let h := if penaltyLen < historyLen then penaltyLen else historyLen
  let h := if h < 0 then 0 else h
  (historyLen - h, h)

theorem window_tail (plen hl : Int) (hhl : 0 ≤ hl) :
    (window plen hl).1 + (window plen hl).2 = hl ∧ 0 ≤ (window plen hl).1 ∧
    0 ≤ (window plen hl).2 ∧ (window plen hl).2 ≤ hl := by
  unfold window; dsimp only
  split <;> split <;> omega

-- § greedy reduction

def better (x y : Int × Nat) : Int × Nat := if y.1 > x.1 ∨ (y.1 = x.1 ∧ y.2 < x.2) then y else x

theorem better_assoc (a b c : Int × Nat) : better (better a b) c = better a (better b c) := by
  simp only [better]; grind

theorem better_comm (a b : Int × Nat) (h : a.2 ≠ b.2) : better a b = better b a := by
  simp only [better]; grind

theorem better_idem (a : Int × Nat) : better a a = a := by simp only [better]; grind

theorem better_mem (a b : Int × Nat) : better a b = a ∨ better a b = b := by simp only [better]; grind

theorem scanStep (bv s : Int) (best v : Nat) (h : best < v) :
    (if s > bv then (s, v) else (bv, best)) = better (bv, best) (s, v) := by
  simp only [better]; grind

theorem better_dominates (a b : Int × Nat) :
    (better a b).1 ≥ a.1 ∧ (better a b).1 ≥ b.1 ∧
    ((better a b).1 = b.1 → (better a b).2 ≤ b.2 ∨ (better a b).1 > b.1 ∨ better a b = b) := by
  simp only [better]; grind

theorem all_zero_argmax_zero (best v : Nat) (h : best = 0) : better (0, best) (0, v) = (0, 0) := by
  simp only [better]; grind

theorem positive_scale_monotone (a b t : Int) (ht : 0 < t) : a < b ↔ a * t < b * t := by
  exact ⟨fun h => Int.mul_lt_mul_of_pos_right h ht, fun h => Int.lt_of_mul_lt_mul_right h (by omega)⟩

theorem sentinel_loses (v : Int) (i n : Nat) (hi : i < n) : better (v, n) (v, i) = (v, i) ∧
    better (v, i) (v, n) = (v, i) := by simp only [better]; grind

theorem fallback_valid (wi n : Nat) (hn : 0 < n) : (if wi < n then wi else 0) < n := by
  split
  · assumption
  · exact hn

theorem greedyElem (v : Nat) : v = v % 1024 + 1024 * (v / 1024) ∧ v % 1024 < 1024 := by
  exact ⟨by omega, Nat.mod_lt _ (by omega)⟩

theorem greedy_warps : (1024 + 31) / 32 = 32 ∧ 32 ≤ 32 := by
  constructor <;> omega

-- § sampled path

def clampK (k : Int) : Int := if k > 0 then (if k < 64 then k else 64) else 0

theorem clampK_le (t : Int) : clampK t ≤ 64 ∧ 0 ≤ clampK t := by
  simp only [clampK]; (repeat' split) <;> omega

theorem clampK_zero (t : Int) (h : t ≤ 0) : clampK t = 0 := by
  unfold clampK; simp only [show ¬(t > 0) by omega, ite_false]

def cutKeep (c mk nk : Nat) : Nat := if c < mk then (if mk < nk then mk else nk) else c

theorem cutKeep_bounds (cut mk n : Nat) (hc : cut ≤ n) :
    cutKeep cut mk n ≤ n ∧ min mk n ≤ cutKeep cut mk n := by
  simp only [cutKeep]; (repeat' split) <;> omega

theorem top_p_keeps_max (cut mk n : Nat) (hc1 : 1 ≤ cut) (hc : cut ≤ n) : 1 ≤ cutKeep cut mk n := by
  simp only [cutKeep]; (repeat' split) <;> omega

theorem pick_default (n : Nat) (h : 1 ≤ n) : n - 1 < n := Nat.sub_lt (by omega) Nat.one_pos

def selectMax (l : List Int) (taken : List Nat) : Nat → Option (Nat × Int) → Option (Nat × Int)
  | 0, acc => acc
  | n + 1, acc =>
    let v := l.length - (n + 1)
    let x := l.getD v 0
    let acc' := if v ∈ taken then acc else
      match acc with
      | none => some (v, x)
      | some (best, bestVal) => if x > bestVal then some (v, x) else some (best, bestVal)
    selectMax l taken n acc'

theorem selectMax_fresh (l : List Int) (taken : List Nat) (n : Nat) (acc : Option (Nat × Int))
    (hacc : ∀ p ∈ acc, p.1 ∉ taken) : ∀ p ∈ selectMax l taken n acc, p.1 ∉ taken := by
  induction n generalizing acc with
  | zero => simp only [selectMax]; exact hacc
  | succ n ih =>
    simp only [selectMax]
    apply ih
    intro p hp
    by_cases hv : l.length - (n + 1) ∈ taken
    · simp only [hv, ite_true] at hp; exact hacc p hp
    · simp only [hv, ite_false] at hp
      cases acc with
      | none => simp at hp; subst hp; exact hv
      | some q =>
        simp only at hp
        split at hp
        · simp at hp; subst hp; exact hv
        · simp at hp; subst hp; exact hacc q rfl

-- § Philox RNG

def mant24 (counter0 : Nat) : Nat := counter0 >>> 8

theorem mant24_lt (c0 : Nat) (h : c0 < 2^32) : mant24 c0 < 16777216 := by
  simp only [mant24]; rw [Nat.shiftRight_eq_div_pow]; omega

theorem counter_distinct (c t t' : Nat) (h : c + t = c + t') : t = t' := Nat.add_left_cancel h

theorem counter_split (c : Nat) : c % 2^32 + 2^32 * (c / 2^32) = c := by
  have := Nat.mod_add_div c (2^32); omega

-- § launch geometry

theorem sampled_grid (n t : Nat) (h : t < n) : t / 64 < (n + 64 - 1) / 64 := by
  exact Nat.div_lt_of_lt_mul (by omega)

def penaltyOk (lastN : Int) (hasHist : Bool) (hLen : Int) : Bool := !(lastN > 0 && (!hasHist || hLen ≤ 0))

theorem penalty_refusal : penaltyOk 4 false 0 = false ∧ penaltyOk 4 true 8 = true ∧ penaltyOk 0 false 0 = true := by
  unfold penaltyOk; decide

end SamplerChain

/-!
SuffixDrafter: open-addressed trigram hash table for prompt-lookup drafting.
Sources: src/spec/suffix_drafter.cpp
-/
namespace SuffixDrafter

-- § constructor-clamped parameters

/-- min_match_ after clamping to at least 3. -/
def minMatch (m : Nat) : Nat := Nat.max 3 m

theorem minMatch_ge_three (m : Nat) : 3 ≤ minMatch m := by
  simp only [minMatch]; omega

/-- max_match_ after clamping: at least lo. -/
def maxMatch (lo hi : Nat) : Nat := Nat.max lo hi

theorem maxMatch_ge_lo (lo hi : Nat) : lo ≤ maxMatch lo hi := by
  simp only [maxMatch]; omega

-- § table capacity (next power of two, load ≤ ½)

def capFor (t : Nat) : Nat := Nat.nextPowerOfTwo (2 * t)

theorem capFor_ge (t : Nat) : t * 2 ≤ capFor t := by
  simp only [capFor]
  have := Nat.le_nextPowerOfTwo (2 * t)
  linarith [Nat.mul_comm t 2]

-- § key encoding (| 1 so key ≠ 0)

def keyOf (x : Nat) : Nat := 1 ||| x

theorem keyOf_ne_zero (x : Nat) : keyOf x ≠ 0 := by
  simp only [keyOf]; omega

theorem probe_lt (i cap : Nat) (h : 0 < cap) : (i + 1) % cap < cap :=
  Nat.mod_lt (i + 1) h

-- § append: newest-first way shift (WAYS positions)

def shiftIn (l : List Nat) (e W : Nat) : List Nat := List.take W (e :: l)

theorem shiftIn_length_le (l : List Nat) (e W : Nat) : (shiftIn l e W).length ≤ W := by
  simp only [shiftIn]
  exact List.length_take_le _ _

theorem shiftIn_head (l : List Nat) (e w : Nat) : (shiftIn l e (w + 1)).head? = some e := by
  simp only [shiftIn, List.take, List.head?]

/-- New occupied-way count, capped at W. -/
def nNext (n W : Nat) : Nat := if W ≤ n then n else n + 1

theorem nNext_le (n W : Nat) (h : n ≤ W) : nNext n W ≤ W := by
  simp only [nNext]; split <;> omega

theorem nNext_ge (n W : Nat) : n ≤ nNext n W := by
  simp only [nNext]; split <;> omega

-- § propose: backward match loop (while loop in propose)

def matchAux (hist : Nat → Int) (maxm p cur : Nat) : Nat → Nat → Nat
  | 0, len => len
  | f + 1, len =>
    if ¬(len < maxm) ∨ ¬(len ≤ p) ∨ hist (p - len) ≠ hist (cur - len)
    then len
    else matchAux hist maxm p cur f (len + 1)

theorem matchAux_bounds (hist : Nat → Int) (maxm p cur : Nat) (f : Nat) :
    ∀ len, len ≤ maxm → len ≤ p + 1 →
      len ≤ matchAux hist maxm p cur f len ∧ matchAux hist maxm p cur f len ≤ maxm ∧
      matchAux hist maxm p cur f len ≤ p + 1 := by
  induction f with
  | zero =>
    intro len h1 h2
    simp only [matchAux]
    exact ⟨le_refl _, h1, h2⟩
  | succ f ih =>
    intro len h1 h2
    simp only [matchAux]
    split
    · exact ⟨le_refl _, h1, h2⟩
    · rename_i hc
      push_neg at hc
      obtain ⟨c1, c2, _⟩ := hc
      have := ih (len + 1) (by omega) (by omega)
      omega

-- § propose: continuation copy (for loop in propose)

/-- Tokens copied from bestEnd+1..cur, bounded by maxK. -/
def contLen (bestEnd cur maxK : Nat) : Nat := min (cur - bestEnd) maxK

theorem contLen_le_maxK (bestEnd cur maxK : Nat) : contLen bestEnd cur maxK ≤ maxK := by
  simp only [contLen]; omega

theorem contLen_le_span (bestEnd cur maxK : Nat) : contLen bestEnd cur maxK ≤ cur - bestEnd := by
  simp only [contLen]; omega

theorem contLen_pos (bestEnd cur maxK : Nat) (h : bestEnd < cur) (hk : 0 < maxK) :
    0 < contLen bestEnd cur maxK := by
  simp only [contLen]; omega

/-- propose output count: 0 on guard failure, else contLen. -/
def proposeCount (n maxK bestLen minM bestEnd cur : Nat) : Nat :=
  if bestLen < minM ∨ maxK = 0 ∨ n < 4 then 0 else contLen bestEnd cur maxK

theorem proposeCount_le (n maxK bestLen minM bestEnd cur : Nat) :
    proposeCount n maxK bestLen minM bestEnd cur ≤ maxK := by
  simp only [proposeCount]
  split
  · omega
  · exact contLen_le_maxK _ _ _

end SuffixDrafter

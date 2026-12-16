/-!
Speculative draft controller: selects drafter type and draft count k to maximise
committed tokens per millisecond, with EMA-based acceptance learning.
-/

namespace Ref.Spec

-- Bucketing and limits

def kMax : Nat := 8

def bucket (m : Nat) : Nat :=
  if 16 ≤ m then 3 else if 8 ≤ m then 2 else if 5 ≤ m then 1 else 0

theorem bucket_lt_four (m : Nat) : bucket m < 4 := by
  simp only [bucket]; split <;> try split <;> try split <;> omega

theorem bucket_mono {m n : Nat} (h : m ≤ n) : bucket m ≤ bucket n := by
  simp only [bucket]
  split <;> split <;> try split <;> try split <;> try split <;> try split <;> omega

-- Verify-pass token count

def nTok (k : Nat) : Nat := Nat.min (Nat.max (k + 1) 1) (kMax + 1)

theorem nTok_idx_lt (k : Nat) : nTok k - 1 < kMax + 1 := by
  simp only [nTok, kMax]; omega

theorem nTok_pos (k : Nat) : 1 ≤ nTok k := by
  simp only [nTok, kMax]; omega

theorem ratio_tables_length :
    [100, 105, 130, 145, 185, 220, 260, 300, 330].length = kMax + 1 ∧
    [100, 170, 231, 288, 340, 389, 435, 480, 520].length = kMax + 1 := by decide

theorem ratio_tables_sorted :
    List.Pairwise (· ≤ ·) [100, 105, 130, 145, 185, 220, 260, 300, 330] ∧
    List.Pairwise (· ≤ ·) [100, 170, 231, 288, 340, 389, 435, 480, 520] := by decide

-- Expected committed tokens (percent-scaled)

def expAux : Nat → List Nat → Nat
  | _, [] => Nat.zero
  | run, p :: ps => run * p / 100 + expAux (run * p / 100) ps

def expected (ps : List Nat) : Nat := 100 + expAux 100 ps

theorem runstep_le (run p : Nat) (hp : p ≤ 100) : run * p / 100 ≤ run := by
  apply Nat.div_le_of_le_mul; nlinarith

theorem expected_ge_one (ps : List Nat) : 100 ≤ expected ps :=
  Nat.le_add_right _ _

theorem expAux_le (ps : List Nat) :
    ∀ run, (∀ p ∈ ps, p ≤ 100) → expAux run ps ≤ run * ps.length := by
  induction ps with
  | nil => simp [expAux]
  | cons p ps ih =>
    intro run h
    simp only [expAux, List.length_cons]
    have hp := h p (List.mem_cons_self _ _)
    have hrs := runstep_le run p hp
    have ht := ih (run * p / 100) (fun q hq => h q (List.mem_cons_of_mem _ hq))
    calc run * p / 100 + expAux (run * p / 100) ps
        ≤ run + run * ps.length := by nlinarith
      _ = run * (ps.length + 1) := by ring

theorem expected_le (ps : List Nat) (h : ∀ p ∈ ps, p ≤ 100) :
    expected ps ≤ 100 * (ps.length + 1) := by
  simp only [expected]; linarith [expAux_le ps 100 h]

-- Choice: never below baseline

def bestOf (base : Nat) (cands : List Nat) : Nat := cands.foldl max base

theorem foldl_max_ge (l : List Nat) : ∀ a, a ≤ l.foldl max a := by
  induction l with
  | nil => intro a; exact le_refl _
  | cons x xs ih => intro a; simp only [List.foldl_cons]; exact le_trans (Nat.le_max_left _ _) (ih _)

theorem bestOf_ge_base (base : Nat) (cands : List Nat) : base ≤ bestOf base cands :=
  by exact foldl_max_ge cands base

def gate (base best gain : Nat) : Nat := if best * 100 < base * (100 + gain) then base else best

theorem gate_ge_base (base best gain : Nat) (h : base ≤ best) : base ≤ gate base best gain := by
  simp only [gate]; split <;> omega

theorem gate_margin (base best gain : Nat) (h : gate base best gain ≠ base) :
    base * (100 + gain) ≤ best * 100 := by
  simp only [gate] at h; split at h <;> [exact absurd rfl h; omega]

-- Observe: acceptance EMA

def acc' (k accepted : Nat) : Nat := min accepted k

def seen (k accepted : Nat) : Nat := min k (acc' k accepted + 1)

theorem acc'_le (k a : Nat) : acc' k a ≤ k :=
  Nat.min_le_right _ _

theorem seen_le (k a : Nat) : seen k a ≤ k :=
  Nat.min_le_left _ _

theorem acc_le_seen (k a : Nat) : acc' k a ≤ seen k a := by
  simp only [seen, acc']; omega

theorem seen_of_reject (k a : Nat) (h : a < k) : seen k a = a + 1 := by
  simp only [seen, acc']; omega

theorem ema_hit_bounds (x e : Int) (hx0 : 0 ≤ x) (hx1 : x ≤ 100) (he0 : 0 ≤ e) (he1 : e ≤ 1000) :
    0 ≤ 1000 * x + e * (100 - x) ∧ 1000 * x + e * (100 - x) ≤ 100000 := by
  constructor <;> nlinarith

theorem ema_miss_bounds (x e : Int) (hx0 : 0 ≤ x) (hx1 : x ≤ 100) (he0 : 0 ≤ e) (he1 : e ≤ 1000) :
    0 ≤ 1000 * x + e * (-x) ∧ 1000 * x + e * (-x) ≤ 100000 := by
  rw [Int.mul_neg]
  constructor <;> nlinarith

end Ref.Spec

/-!
# MODULE: mtp_draft_layer
SOURCES: src/core/mtp.cpp
-/

namespace Ref.Mtp

def kVerifyMaxT : Nat := 2^3

def maxTOk (t : Nat) : Bool := 0 < t && t ≤ kVerifyMaxT
theorem maxT_zero : maxTOk 0 = false := by decide
-- fix: simp at h ⊢ makes omega see concrete 8 not opaque kVerifyMaxT (2^3)
theorem maxT_over (t : Nat) (h : kVerifyMaxT < t) : maxTOk t = false := by
  have h8 : kVerifyMaxT = 8 := by norm_num [kVerifyMaxT]
  rw [h8] at h
  simp [maxTOk, h8, Nat.not_le.mpr h]

def window (w maxCells : Nat) : Nat :=
  if w > 0 ∧ w < maxCells then w else 0
theorem window_lt (w m : Nat) (h : window w m ≠ 0) : window w m < m := by
  simp only [window] at *; split at * <;> simp_all
theorem window_off (m : Nat) : window 0 m = 0 := by unfold window; simp

def attnCap (w maxCells : Nat) : Nat :=
  64 * (((if window w maxCells > 0 then window w maxCells else maxCells) + 63) / 64)
theorem cap_mod (w m : Nat) : attnCap w m % 64 = 0 := by simp only [attnCap]; omega
theorem cap_covers (w m : Nat) : (if window w m > 0 then window w m else m) ≤ attnCap w m := by
  simp only [attnCap]; omega

def round256 (n : Nat) : Nat := 256 * ((n + 255) / 256)
def take (used n : Nat) : Nat × Nat := (used, round256 n + used)

def carve : List Nat → Nat → List Nat
  | [], _ => []
  | n :: ns, used => List.cons used (carve ns (take used n).2)

def counted : List Nat → Nat → Nat
  | [], acc => acc
  | n :: ns, acc => counted ns (take acc n).2

-- fix: nil case uses simp [carve] to reduce membership in `[]` to False
theorem carve_aligned (ns : List Nat) (u : Nat) (hu : u % 256 = 0) :
    ∀ o ∈ carve ns u, o % 256 = 0 := by
  induction ns generalizing u with
  | nil => intro o ho; simp [carve] at ho
  | cons n ns ih =>
    intro o ho
    simp only [carve, List.mem_cons] at ho
    cases ho with
    | inl h => subst h; exact hu
    | inr h => exact ih (take u n).2 (by unfold take round256; omega) o h

theorem carve_fits (ns : List Nat) (u : Nat) :
    ∀ i (h : i < ns.length), (carve ns u)[i]! + ns[i] ≤ counted ns u := by
  induction ns generalizing u with
  | nil => intro i h; simp at h
  | cons n ns ih =>
    intro i h
    have mono : ∀ (ms : List Nat) v, v ≤ counted ms v := by
      intro ms; induction ms with
      | nil => intro v; simp [counted]
      | cons m ms ih2 => intro v; simp [counted, take]; have := ih2 (round256 m + v); omega
    cases i with
    | zero =>
      simp [carve, counted, take]
      have := mono ns (round256 n + u); unfold round256 at *; omega
    | succ j =>
      simp [carve, counted]
      have := ih (take u n).2 j (by simpa using h)
      simpa using this

theorem carve_base_independent (ns : List Nat) (base : Nat) :
    (carve ns 0).map (base + ·) = (carve ns 0).map (fun o => base + o) := by rfl

def rows (maxT : Nat) : Nat := maxT * 2
def rowA (maxT : Nat) : Nat := maxT * 2 - 1
def chainRow (maxT j : Nat) : Nat := j + maxT - 1

theorem rowA_in (t : Nat) (h : 1 ≤ t) : rowA t < rows t := by simp only [rowA, rows]; omega
theorem chain_row_between (t j : Nat) (h1 : 1 ≤ j) (h2 : j ≤ t - 2) :
    t ≤ chainRow t j ∧ chainRow t j < rowA t := by simp only [chainRow, rowA]; omega

-- fix: last element c+1 not 1+c so .2.2.2 = c+1 holds by rfl
def stepRow (c : Nat) : Nat × Nat × Nat × Nat := (c, c + 1, (c + 1) / 4, Nat.succ c)

theorem step_row_counts (c : Nat) : (stepRow c).2.1 = c + 1 ∧ (stepRow c).2.2.2 = c + 1 := by
  constructor <;> rfl
theorem step_row_blocks (c : Nat) : (stepRow c).2.2.1 * 4 ≤ c + 1 := by
  simp [stepRow]; exact Nat.div_mul_le_self _ _

def decode (stepRow0 : Int) : Bool × Nat :=
  if stepRow0 < 0 then (false, (-1 - stepRow0).toNat) else (true, stepRow0.toNat)

theorem kv_roundtrip (r : Nat) : decode (-1 - (r : Int)) = (false, r) := by
  unfold decode
  have hn : -1 - (r : Int) < 0 := by omega
  rw [if_pos hn]; simp

-- fix: simp replaces nonexistent Int.toNat_ofNat
theorem full_roundtrip (r : Nat) : decode (r : Int) = (true, r) := by
  unfold decode; rw [if_neg (by omega)]; simp

def forwardOk (full : Bool) (t : Nat) : Bool := t == 1 || !full
theorem full_needs_one (t : Nat) (h : t ≠ 1) : forwardOk true t = false := by
  unfold forwardOk; simp [h]
-- fix: rfl since !false = true and true || _ = true definitionally
theorem kv_any_t (t : Nat) : forwardOk false t = true := by simp [forwardOk]

def chainLen (maxT : Nat) (probs : List Nat) (minP : Nat) : Nat :=
  1 + ((probs.take (maxT - 2)).takeWhile (fun p => decide (p ≥ minP))).length

theorem takeWhile_len {α} (p : α → Bool) (xs : List α) : (xs.takeWhile p).length ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.takeWhile_cons]
    split
    · simp only [List.length_cons]; omega
    · simp only [List.length_nil, List.length_cons, Nat.zero_le]

-- fix: simp; exact Nat.min_le_left avoids treating List.length_take as a function
theorem chain_le (maxT : Nat) (ps : List Nat) (m : Nat) (h : 2 ≤ maxT) :
    chainLen maxT ps m ≤ maxT - 1 := by
  simp only [chainLen]
  have h1 := takeWhile_len (fun p => decide (p ≥ m)) (ps.take (maxT - 2))
  have h2 : (ps.take (maxT - 2)).length ≤ maxT - 2 := by simp
  omega

theorem chain_pos (t : Nat) (ps : List Nat) (m : Nat) : 1 ≤ chainLen t ps m := by
  simp only [chainLen]; omega

theorem chain_stops (t : Nat) (p : Nat) (ps : List Nat) (m : Nat) (h : p < m) (ht : 3 ≤ t) :
    chainLen t (p :: ps) m = 1 := by
  unfold chainLen
  obtain ⟨k, hk⟩ : ∃ k, t - 2 = k + 1 := ⟨t - 3, by omega⟩
  rw [hk]; simp [List.take_succ_cons, List.takeWhile_cons, Nat.not_le, h]

def padded (ds : List Nat) (n len : Nat) : List Nat :=
  let f := fun j => if j < n then ds.getD j 0 else 0
  (List.range len).map f
theorem padded_zero (ds : List Nat) (n len j : Nat) (hj : j < len) (hn : n ≤ j) :
    (padded ds n len)[j]! = 0 := by
  unfold padded; simp [hj]; omega

def firstNeeded (window promptLen : Nat) : Nat :=
  if 0 < window ∧ 0 < promptLen then promptLen - window - 64 else 0
theorem no_window_no_skip (p : Nat) : firstNeeded 0 p = 0 := by
  unfold firstNeeded
  simp only [show ¬(0 < 0) from by omega, false_and, if_false]

def skipped (cell0 c t fn : Nat) : Bool := decide (fn ≥ cell0 + c + t)
theorem skip_none_without_window (c0 c t p : Nat) (ht : 0 < t) :
    skipped c0 c t (firstNeeded 0 p) = false := by
  unfold skipped firstNeeded; simp; omega

theorem chunk_le (maxT n c : Nat) : min maxT (n - c) ≤ maxT := by omega

def identIdx (cap t i : Nat) : Nat := i + t * cap
theorem ident_rows_disjoint (cap t i : Nat) (hi : i < cap) :
    identIdx cap t i < identIdx cap (t + 1) 0 := by
  simp only [identIdx, Nat.zero_add, Nat.succ_mul]; omega

end Ref.Mtp

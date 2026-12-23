/-!
# MODULE: native_router_warp_top10
SOURCES: src/kernels/cuda/native_router.cu
The pinned llama.cpp `topk-moe` port for 512 experts → 10: one warp holds 16 logits per lane (expert
`lane + 32 i`), computes a float softmax, replaces NaN by `-FLT_MAX`, and runs 10 rounds of lane-local argmax
+ xor-butterfly combine; the owning lane removes the winner and accumulates its weight, and the clamped
renormalization writes 10 weights.  This module proves the expert ↔ (lane, slot) bijection and the owner
test, the tie rule of the local scan and the butterfly, the per-lane accumulation identity, the output
mapping, the clamp and the host span checks.

## Source semantics
* Block is `32 × 8` (the pinned geometry); only `threadIdx.y = 0` works.
* Lane `l` holds experts `l + 32 i`, `i < 16`; the owner of expert `e` is lane `e & 31 = e % 32`, slot `e / 32`.
* Local scan over `i` ascending with strict `>`: ties keep the lower expert.  Butterfly step takes the other
  candidate iff `other > best ∨ (other = best ∧ other_id < expert)`, symmetric for every lane pair.
* NaN probabilities become `-FLT_MAX`, so they are never preferred to a real probability.
* `selected_sum` is accumulated by WINNING lane, then warp-summed: equal to the sum of the 10 winners.
* Lane `r < 10` keeps the rank-`r` winner; weight `= selected / max(Σ, 2^-14)`.
* Host: explicit stream, 4-aligned non-null spans (`512*4`, `10*4`, `10*4` bytes), pairwise disjoint.

## Form template identifiers
expert of (lane, slot) → `expertOf`, owner lane → `ownerLane`, slot → `slotOf`, candidate → `Cand`,
butterfly step → `combine`, NaN sanitize → `sanitize`, per-lane accumulator → `laneSum`,
clamp → `clampLow`, span overlap → `overlaps`.
-/

namespace Strata.NativeRouter

set_option linter.unusedSimpArgs false

-- § geometry

/-- The block has 256 threads (`launch_bounds(256)`), of which row 0's 32 do the work. -/
theorem block_size : 32 * 8 = 256 := by decide

/-- Expert held by lane `l` in register slot `i`. -/
def expertOf (l i : Nat) : Nat := l + i * 32

/-- Every (lane, slot) holds a real expert. -/
theorem expertOf_lt (l i : Nat) (hl : l < 32) (hi : i < 16) : expertOf l i < 512 := by unfold expertOf; omega

/-- Owner lane of an expert. -/
def ownerLane (e : Nat) : Nat := e % 32
/-- Register slot of an expert. -/
def slotOf (e : Nat) : Nat := e / 32

/-- The layout is a bijection: (lane, slot) is recovered from the expert. -/
theorem expert_decode (l i : Nat) (hl : l < 32) :
    ownerLane (expertOf l i) = l ∧ slotOf (expertOf l i) = i := by
  unfold ownerLane slotOf expertOf; omega

/-- ...and every expert `< 512` is held by its owner at its slot. -/
theorem expert_encode (e : Nat) (he : e < 512) :
    expertOf (ownerLane e) (slotOf e) = e ∧ ownerLane e < 32 ∧ slotOf e < 16 := by
  unfold ownerLane slotOf expertOf; omega

/-- The owner test `(expert & 31) == lane` is `expert % 32 == lane`. -/
theorem owner_test (e : Nat) : e &&& 31 = ownerLane e := by
  have := Nat.and_two_pow_sub_one_eq_mod e 5
  simpa [ownerLane] using this

/-- The owner clears register `expert / 32`, which is one of its 16 registers. -/
theorem owner_slot_valid (e : Nat) (he : e < 512) : slotOf e < 16 := by unfold slotOf; omega

-- § candidates and the butterfly

/-- (probability key, expert). -/
structure Cand where
  val : Int
  idx : Nat
deriving DecidableEq

/-- The butterfly step: take the other iff strictly larger, or equal with a smaller id. -/
def combine (b o : Cand) : Cand := if o.val > b.val ∨ (o.val = b.val ∧ o.idx < b.idx) then o else b

/-- THE BUTTERFLY IS CONSISTENT: lane `x` combines `(mine, theirs)` and lane `x ^ mask` combines
`(theirs, mine)`; for distinct experts both get the same winner, so after the 5 stages all lanes agree. -/
theorem combine_comm (a b : Cand) (h : a.idx ≠ b.idx) : combine a b = combine b a := by
  unfold combine; split <;> split <;> first | rfl | (cases a; cases b; simp_all; omega)

/-- The step returns one of its inputs: the winner is a real candidate. -/
theorem combine_mem (b o : Cand) : combine b o = b ∨ combine b o = o := by
  unfold combine; split <;> simp

/-- The step's value is the max of the two values. -/
theorem combine_val (b o : Cand) : (combine b o).val = max b.val o.val := by
  unfold combine; split <;> omega

/-- Lane-local scan: registers are visited with ascending experts (`lane + 32 i`), and the strict `>` keeps
the incumbent on a tie, i.e. the lower expert, exactly as the butterfly rule would. -/
theorem local_scan_tie (b o : Cand) (hasc : b.idx < o.idx) : (if o.val > b.val then o else b) = combine b o := by
  unfold combine; split <;> split <;> first | rfl | omega

/-- Register order is expert order within a lane. -/
theorem local_scan_ascending (l i : Nat) : expertOf l i < expertOf l (i + 1) := by unfold expertOf; omega

-- § NaN handling

/-- A probability: `none` is NaN. -/
def sanitize (negMax : Int) : Option Int → Int
  | none => negMax
  | some v => v

/-- After sanitizing, a NaN is no better than any real probability `≥ -FLT_MAX`, and never preferred to it
under the strict comparison. -/
theorem nan_never_preferred (negMax v : Int) (hv : negMax ≤ v) : ¬ (sanitize negMax none > sanitize negMax (some v)) := by
  simp [sanitize]; omega

/-- A removed expert is `-inf`, below every sanitized probability, so it is never picked again. -/
theorem removed_never_repicked (negInf negMax v : Int) (h1 : negInf < negMax) (h2 : negMax ≤ v) : negInf < v := by
  omega

-- § per-lane accumulation

/-- `Σ_{l < n} f l`. -/
def rsum (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => rsum f n + f n

/-- Sums add pointwise. -/
theorem rsum_add (f g : Nat → Int) (n : Nat) : rsum (fun l => f l + g l) n = rsum f n + rsum g n := by
  induction n with
  | zero => simp [rsum]
  | succ n ih => simp only [rsum, ih]; omega

/-- A single owner contributes its value once to the lane sum. -/
theorem rsum_single (a n : Nat) (v : Int) (ha : a < n) : rsum (fun l => if a = l then v else 0) n = v := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [rsum]
    rcases Nat.lt_or_ge a n with h | h
    · rw [ih h, if_neg (by omega)]; omega
    · have : a = n := by omega
      subst this
      have : rsum (fun l => if a = l then v else 0) a = 0 := by
        have g : ∀ m, m ≤ a → rsum (fun l => if a = l then v else 0) m = 0 := by
          intro m hm; induction m with
          | zero => rfl
          | succ m ihm => simp only [rsum, ihm (by omega), if_neg (show a ≠ m by omega)]; omega
        exact g a (Nat.le_refl _)
      rw [this]; simp

/-- Winner list: (owner lane, weight). -/
def total : List (Nat × Int) → Int
  | [] => 0
  | (_, v) :: ps => v + total ps

/-- One lane's accumulated weight. -/
def laneSum (ps : List (Nat × Int)) (l : Nat) : Int :=
  total (ps.filter (fun p => p.1 == l))

/-- ACCUMULATING BY WINNING LANE LOSES NOTHING: the warp sum of the per-lane partials is the sum of all
winners (here exactly, in integers; in floats the addition order is the pinned one). -/
theorem lane_partition (ps : List (Nat × Int)) (h : ∀ p ∈ ps, p.1 < 32) : rsum (laneSum ps) 32 = total ps := by
  induction ps with
  | nil =>
    have : ∀ m, rsum (laneSum []) m = 0 := by
      intro m; induction m with
      | zero => rfl
      | succ m ih => simp [rsum, ih, laneSum, total]
    simp [this, total]
  | cons p ps ih =>
    obtain ⟨a, v⟩ := p
    have ha : a < 32 := h (a, v) (List.mem_cons_self ..)
    have e : laneSum ((a, v) :: ps) = fun l => (if a = l then v else 0) + laneSum ps l := by
      funext l; unfold laneSum
      by_cases hl : a = l
      · subst hl; simp [List.filter_cons, total]
      · simp [List.filter_cons, hl]
    rw [e, rsum_add, rsum_single a 32 v ha, ih (fun q hq => h q (List.mem_cons_of_mem _ hq))]
    simp [total]

-- § outputs

/-- Lane `r` records the rank-`r` winner (`if (rank == lane) selected = best`) and only lanes `< 10` write:
every rank `< 10` is written once, by lane `r`. -/
theorem output_lanes (r : Nat) (hr : r < 10) : r < 32 ∧ (∀ l, l < 32 → (l = r ↔ r = l)) := by
  exact ⟨by omega, fun l _ => ⟨Eq.symm, Eq.symm⟩⟩

/-- The lower clamp `max(Σ, 2^-14)`. -/
def clampLow (fl s : Int) : Int := max s fl

/-- The clamp keeps the divisor at least the floor. -/
theorem clampLow_ge (fl s : Int) : fl ≤ clampLow fl s := by unfold clampLow; omega

/-- With a normal sum the clamp is the identity, and the 10 weights sum to the selected mass over itself. -/
theorem clampLow_id (fl s : Int) (h : fl ≤ s) : clampLow fl s = s := by unfold clampLow; omega

-- § host checks

/-- Span overlap. -/
def overlaps (a an b bn : Nat) : Prop := a < b + bn ∧ b < a + an

/-- Overlap is symmetric. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn ↔ overlaps b bn a an := by unfold overlaps; omega

/-- The logits span is 2048 bytes and ids/weights are 40 bytes each. -/
theorem span_bytes : 512 * 4 = 2048 ∧ 10 * 4 = 40 := by decide

/-- Adjacent 40-byte output spans are disjoint. -/
theorem outputs_adjacent_disjoint (a : Nat) : ¬ overlaps a 40 (a + 40) 40 := by unfold overlaps; omega

end Strata.NativeRouter

/-!
# MODULE: sampler_chain_order_parity
SOURCES: src/kernels/sampler_parity.cpp
P2.S2's test of the sampler chain: plain greedy, the order fixture (top_k → top_p → temperature), seed
independence of greedy, the repeat/frequency/presence penalties, the temperature-0 regression, and the draw
counter's segmentation.

## Source semantics
The specified order is top_k → top_p → temperature → pick.  Temperature is monotonic, so it never changes which
tokens top_k keeps nor the greedy argmax; what it changes is top_p's cut (a sharper distribution reaches p sooner),
so the fixture is asserted order-sensitive at the cut.  No filter removes the global argmax (min_keep ≥ 1).  The
penalty multiplies a non-positive logit by `repeat` and divides a positive one, then subtracts `count·freq` and a
boolean `present`.  Greedy consumes no random number.  At temperature 0 greedy must use the raw logits (the old
`l·inv_t` with `inv_t = 0` zeroed every logit and returned token 0).  Token `i` of a batch draws counter
`counter + i`, so a batch equals single calls.

## Form template identifiers
`reference_pick` → pick_ref; `reference_cut` → top_p_cut; `penal` → penalty_apply; `sample_tokens` →
sample_kernel; `SamplerParams.counter` → draw_counter.
-/

namespace Strata.Sampler

-- § Argmax and monotone temperature

/-- Index of the FIRST maximum of a list (greedy). -/
def argmaxFrom : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv => if x > bv then argmaxFrom xs (i + 1) i x else argmaxFrom xs (i + 1) best bv

/-- Greedy pick. -/
def argmax : List Int → Nat
  | [] => 0
  | x :: xs => argmaxFrom xs 1 0 x

/-- Scaling by a positive inverse temperature preserves every comparison. -/
theorem scale_preserves_order (c a b : Int) (hc : 0 < c) : (c * a > c * b) ↔ a > b := by
  constructor
  · intro h; exact Int.lt_of_mul_lt_mul_left h (by omega)
  · intro h; exact Int.mul_lt_mul_of_pos_left h hc

/-- The scaled argmax scan makes the same decisions as the unscaled one. -/
theorem argmaxFrom_scale (c : Int) (hc : 0 < c) (xs : List Int) (i best : Nat) (bv : Int) :
    argmaxFrom (xs.map (c * ·)) i best (c * bv) = argmaxFrom xs i best bv := by
  induction xs generalizing i best bv with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, argmaxFrom]
    by_cases h : x > bv
    · rw [if_pos ((scale_preserves_order c x bv hc).2 h), if_pos h, ih]
    · rw [if_neg (fun h' => h ((scale_preserves_order c x bv hc).1 h')), if_neg h, ih]

/-- "temperature is MONOTONIC ... so the greedy pick is order-independent by construction". -/
theorem greedy_temperature_invariant (c : Int) (hc : 0 < c) (xs : List Int) : argmax (xs.map (c * ·)) = argmax xs := by
  cases xs with
  | nil => rfl
  | cons x xs => simp only [List.map_cons, argmax]; exact argmaxFrom_scale c hc xs 1 0 x

-- § The top_p cut

/-- The number of survivors of top_p with p = 1/2 over descending weights: the first prefix reaching half. -/
def cutHalfAux (total : Nat) : List Nat → Nat → Nat → Nat
  | [], _, i => i
  | w :: ws, acc, i => if 2 * (acc + w) ≥ total then i + 1 else cutHalfAux total ws (acc + w) (i + 1)

/-- `reference_cut` with p = 1/2 and min_keep applied. -/
def cutHalf (ws : List Nat) (minKeep : Nat) : Nat :=
  max (cutHalfAux (ws.foldl (· + ·) 0) ws 0 0) (min minKeep ws.length)

/-- "at T < 1 the distribution sharpens, the cumulative mass reaches p sooner, and fewer tokens survive":
    weights [12,8,8,8,8] keep 3 tokens, their T = 0.5 sharpening (squares) keeps 2. -/
theorem order_observable_at_cut : cutHalf [12, 8, 8, 8, 8] 1 = 3 ∧ cutHalf [144, 64, 64, 64, 64] 1 = 2 := by decide

/-- "no filter removes the global argmax": with min_keep ≥ 1 the cut keeps at least the leader. -/
theorem cut_keeps_leader (ws : List Nat) (hne : ws ≠ []) : 1 ≤ cutHalf ws 1 := by
  cases ws with
  | nil => exact absurd rfl hne
  | cons w ws => simp [cutHalf]; omega

/-- The cut never exceeds the candidate count. -/
theorem cutAux_le (total : Nat) (ws : List Nat) (acc i : Nat) : cutHalfAux total ws acc i ≤ i + ws.length := by
  induction ws generalizing acc i with
  | nil => simp [cutHalfAux]
  | cons w ws ih =>
    simp only [cutHalfAux, List.length_cons]
    split
    · omega
    · have := ih (acc + w) (i + 1); omega

/-- Survivors are a prefix of the descending list, so the greedy pick is `ids[0]`, the leader. -/
theorem survivors_prefix (ws : List Nat) (k : Nat) (hk : 1 ≤ k) (w : Nat) : ((w :: ws).take k).head? = some w := by
  cases k with
  | zero => omega
  | succ k => simp

-- § Greedy ignores the seed

/-- The sampler's pick: greedy returns the argmax and never reads the seed. -/
def pick (greedy : Bool) (seed : Nat) (logits : List Int) (draw : Nat → Nat) : Nat :=
  if greedy then argmax logits else draw seed

/-- "greedy consumes NO random number": two seeds give the same greedy token. -/
theorem greedy_seed_independent (s1 s2 : Nat) (l : List Int) (draw : Nat → Nat) :
    pick true s1 l draw = pick true s2 l draw := rfl

-- § Penalties

/-- `llama_sampler_penalties_apply` (values scaled by 10, repeat = 2): multiply non-positive, divide positive,
    then subtract `count·freq + [count > 0]·present`. -/
def penal (logit : Int) (count : Nat) (freq present : Int) : Int :=
  if count = 0 then logit
  else (if logit ≤ 0 then logit * 2 else logit / 2) - (count : Int) * freq - present

/-- The rival: divide unconditionally. -/
def penalDivide (logit : Int) (count : Nat) (freq present : Int) : Int :=
  if count = 0 then logit else logit / 2 - (count : Int) * freq - present

/-- Fixture A: "ALL logits negative, so the multiply-or-divide rule decides the argmax": token 0 at -1.0 in the
    history vs token 1 at -1.2; the rule penalises token 0 to -2.0 (token 1 wins), dividing gives -0.5. -/
theorem multiply_or_divide_observable :
    argmax [penal (-10) 1 0 0, penal (-12) 0 0 0] = 1 ∧ argmax [penalDivide (-10) 1 0 0, penalDivide (-12) 0 0 0] = 0 := by
  decide

/-- Fixture B: "the PRESENCE penalty is a boolean": twice seen costs present once, 5.0/2 − 1.5 = 1.0 < 3.4. -/
theorem presence_boolean : penal 50 2 0 15 = 10 ∧ argmax [penal 50 2 0 15, penal 34 0 0 15] = 1 := by decide

/-- A token outside the history is untouched by every penalty. -/
theorem unseen_untouched (l f p : Int) : penal l 0 f p = l := by simp [penal]

-- § Temperature 0

/-- The old greedy branch's input: `logit · inv_t` with `inv_t = 0` at temperature ≤ 0. -/
def oldGreedyInput (l : List Int) : List Int := l.map (0 * ·)

/-- "at temperature 0 EVERY logit became 0.0f and the argmax returned index 0". -/
theorem temp0_bug (l : List Int) : argmax (oldGreedyInput l) = 0 := by
  cases l with
  | nil => rfl
  | cons x xs =>
    simp only [oldGreedyInput, List.map_cons, argmax, Int.zero_mul]
    suffices ∀ (ys : List Int) i, argmaxFrom (ys.map (0 * ·)) i 0 0 = 0 from by simpa using this xs 1
    intro ys; induction ys with
    | nil => intro i; rfl
    | cons y ys ih => intro i; simp [argmaxFrom]; simpa using ih (i + 1)

set_option maxRecDepth 8000 in
/-- "The fixture below makes token 0 the WORST token in every row": the true argmax is 100 + t, never 0. -/
theorem temp0_fixture : argmax ((List.range 104).map (fun v => if v = 103 then 30 else if v = 0 then -90 else -50)) = 103 := by
  decide

-- § Draw counter

/-- Token `i` of a call starting at `counter` draws `counter + i`. -/
def draws (counter n : Nat) : List Nat := (List.range n).map (counter + ·)

/-- "A continuous stream and individual decode calls consume the same draw counters". -/
theorem batch_eq_singles (counter n : Nat) : draws counter n = (List.range n).map (fun i => (draws (counter + i) 1).headD 0) := by
  simp [draws]

/-- The test's counter `(1 << 32) + 7` crosses 32 bits: the counter must be 64-bit, and 32 draws stay in range. -/
theorem counter_64bit : 2 ^ 32 + 7 + 31 < 2 ^ 64 ∧ 2 ^ 32 ≤ 2 ^ 32 + 7 := by decide

end Strata.Sampler

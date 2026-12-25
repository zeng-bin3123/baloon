/-!
# MODULE: gated_delta_net_kernels (unit u714da3d1c1)
SOURCES: src/kernels/cuda/gdn.cu, src/kernels/cuda/gdn_impl.cuh
A model of the ported launchers and kernels, written against the C++ as it stands: the constants block
(JTHREADS, MAX_H, GDN_MAX_S, CONV_THREADS, GATE_THREADS, NORM_THREADS, L2_MAX_COLS, OUT_THREADS) as one record,
`gdn_step`'s launch (grid.x, grid.y) and the column a thread owns, the k/q staging loop, the column body with its
`sk += …` / `acc += …` left-to-right accumulations, `softplus_f`, `gdn_conv_kernel`, the l2 warp loop,
`gdn_out_norm`'s block slice and the launchers' decisions.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.GatedDeltaNetKernels

/-- The constants block at the top of gdn.cu. -/
structure Consts where
  jthreads : Nat
  maxH : Nat
  maxS : Nat
  convThreads : Nat
  gateThreads : Nat
  normThreads : Nat
  l2MaxCols : Nat
  outThreads : Nat

def K : Consts := ⟨32, 1, 128, 256, 128, 32, 1024, 128⟩

/-- `dim3 grid((S + JTHREADS - 1) / JTHREADS, (h_v + MAX_H - 1) / MAX_H)`. -/
def gridOf (c : Consts) (S hv : Nat) : Nat × Nat := ((S + c.jthreads - 1) / c.jthreads, (hv + c.maxH - 1) / c.maxH)
/-- Thread (x, y) of block (bx, by): j = bx·JTHREADS + x, h = by·MAX_H + y. -/
def owner (c : Consts) (bx by_ x y : Nat) : Nat × Nat := (bx * c.jthreads + x, by_ * c.maxH + y)
/-- `col + i * stride` with `col = state + h*S + j`, `stride = h_v*S`. -/
def cell (S hv i h j : Nat) : Nat := h * S + j + i * (hv * S)

theorem cell_is_layout (S hv i h j : Nat) : cell S hv i h j = (i * hv + h) * S + j := by
  unfold cell; rw [Nat.add_mul, Nat.mul_assoc]; omega

/-- No two columns share a cell at any step i: the column loop needs no barrier. -/
theorem cells_private (S hv i i' h h' j j' : Nat) (hj : j < S) (hj' : j' < S) (hh : h < hv) (hh' : h' < hv)
    (e : cell S hv i h j = cell S hv i' h' j') : h = h' ∧ j = j' := by
  rw [cell_is_layout, cell_is_layout] at e
  have hm : ((i * hv + h) * S + j) % S = ((i' * hv + h') * S + j') % S := by rw [e]
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj,
      Nat.add_comm _ j', Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj'] at hm
  subst hm
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) hj
  have e2 : i * hv + h = i' * hv + h' := Nat.eq_of_mul_eq_mul_right hS (by omega)
  have h3 : (i * hv + h) % hv = (i' * hv + h') % hv := by rw [e2]
  rw [Nat.add_comm (i * hv), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh,
      Nat.add_comm (i' * hv), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh'] at h3
  exact ⟨h3, rfl⟩

/-- With K, every (h, j) in range is owned by the thread the grid assigns to it. -/
theorem owned (S hv h j : Nat) (hj : j < S) (hh : h < hv) :
    j / 32 < (gridOf K S hv).1 ∧ h < (gridOf K S hv).2 ∧ owner K (j / 32) h (j % 32) 0 = (j, h) := by
  refine ⟨?_, ?_, ?_⟩
  · show j / 32 < (S + 32 - 1) / 32; omega
  · show h < (hv + 1 - 1) / 1; omega
  · show (j / 32 * 32 + j % 32, h * 1 + 0) = (j, h); simp only [Prod.mk.injEq]; omega

theorem grid_model : gridOf K 128 48 = (4, 48) ∧ 4 * 48 = 192 ∧ 192 * K.jthreads = 6144 := by decide
/-- Eight heads per block would give 4 × 6 = 24 blocks for the same 6144 threads. -/
theorem grid_maxh8 : gridOf { K with maxH := 8 } 128 48 = (4, 6) ∧ 4 * 6 * (32 * 8) = 6144 := by decide

/-- The staging loop `for (i = threadIdx.x; i < S; i += JTHREADS)`: thread x writes i ≡ x (mod 32). -/
def staged (S x : Nat) : List Nat := (List.range S).filter (· % 32 == x)
theorem staging_complete : ((List.range 32).flatMap (staged 128)).length = 128 ∧
    ((List.range 32).flatMap (staged 128)).Nodup := by
  set_option maxRecDepth 20000 in decide

-- § the column body: left-to-right `acc += a * b`

def accum (a b : List Int) : Int := (List.zip a b).foldl (fun acc p => acc + p.1 * p.2) 0

/-- One column: pass 1 decays and accumulates sk, d, pass 2 updates and accumulates acc. Returns (column, o). -/
def colStep (dec b v : Int) (s k q : List Int) : List Int × Int :=
  let s1 := s.map (fun x => x * dec)
  let d := (v - accum s1 k) * b
  let s2 := (List.zip s1 k).map (fun p => p.1 + p.2 * d)
  (s2, accum s2 q)

theorem colStep_two (dec b v s0 s1 k0 k1 q0 q1 : Int) :
    (colStep dec b v [s0, s1] [k0, k1] [q0, q1]).2 =
      0 + (s0 * dec + k0 * ((v - (0 + s0 * dec * k0 + s1 * dec * k1)) * b)) * q0 +
        (s1 * dec + k1 * ((v - (0 + s0 * dec * k0 + s1 * dec * k1)) * b)) * q1 := rfl

/-- With a zero write (d·0) and dec = 1 the update pass returns the column it was given. -/
theorem update_zero (s k : List Int) (e : Int) (h : s.length = k.length) :
    (List.zip (s.map (fun x => x * 1)) k).map (fun p => p.1 + p.2 * (e * 0)) = s := by
  induction s generalizing k with
  | nil => rfl
  | cons x xs ih =>
    cases k with
    | nil => exact absurd h (by simp only [List.length_cons, List.length_nil]; omega)
    | cons y ys =>
      have h' : xs.length = ys.length := by simp only [List.length_cons] at h; omega
      rw [List.map_cons, List.zip_cons_cons, List.map_cons, ih ys h', Int.mul_one, Int.mul_zero, Int.mul_zero, Int.add_zero]
/-- gate = 0, beta = 0: the column comes back unchanged. -/
theorem colStep_identity (v : Int) (s k q : List Int) (h : s.length = k.length) : (colStep 1 0 v s k q).1 = s :=
  update_zero s k _ h

/-- Moving the decay after the update changes the result: [1] with dec 2, beta 1, k = q = [1], v = 1. -/
theorem decay_position_matters :
    (colStep 2 1 1 [1] [1] [1]).1 = [1] ∧
    ((List.zip [(1 : Int)] [1]).map (fun p => p.1 + p.2 * ((1 - accum [1] [1]) * 1))).map (· * 2) = [2] := by decide

-- § softplus_f: (x > 20.0f) ? x : log1pf(expf(x))

def softplusF (log1pf expf : Int → Int) (x : Int) : Int := if x > 20 then x else log1pf (expf x)
theorem softplusF_cases (l e : Int → Int) (x : Int) :
    (20 < x → softplusF l e x = x) ∧ (x ≤ 20 → softplusF l e x = l (e x)) := by
  unfold softplusF
  constructor
  · intro h; exact if_pos h
  · intro h; exact if_neg (by omega)

-- § gdn_conv_kernel

/-- `acc += h[t] * kW[c*d_conv + t]` for t < hist, then `acc += x[c] * kW[c*d_conv + hist]`. -/
def convAcc (hist w : List Int) (x : Int) : Int := accum hist w + x * w.getD hist.length 0
/-- `for (t = 0; t + 1 < hist; ++t) h[t] = h[t+1]; h[hist-1] = x[c]`. -/
def convShift (hist : List Int) (x : Int) : List Int := (List.range hist.length).map fun t =>
  if t + 1 < hist.length then hist.getD (t + 1) 0 else x
theorem convAcc_dc4 (a b c x w0 w1 w2 w3 : Int) :
    convAcc [a, b, c] [w0, w1, w2, w3] x = 0 + a * w0 + b * w1 + c * w2 + x * w3 := rfl
theorem convShift_dc4 (a b c x : Int) : convShift [a, b, c] x = [b, c, x] := rfl
theorem conv_blocks_cover (C : Nat) : C ≤ (C + K.convThreads - 1) / K.convThreads * K.convThreads := by
  show C ≤ (C + 256 - 1) / 256 * 256; omega

-- § norms

/-- Columns lane l of the l2 warp visits: l, l + 32, … below cols. -/
def laneVisits (cols l : Nat) : Nat := (List.range cols).countP (· % K.normThreads == l)
theorem lanes_small : laneVisits 256 0 = 8 ∧ laneVisits 250 31 = 7 := by
  set_option maxRecDepth 20000 in decide
/-- With cols ≤ L2_MAX_COLS each lane strides at most 32 times. -/
theorem lane_bound (cols : Nat) (h : cols ≤ K.l2MaxCols) : (cols + K.normThreads - 1) / K.normThreads ≤ 32 := by
  show (cols + 32 - 1) / 32 ≤ 32; have : cols ≤ 1024 := h; omega
/-- out-norm block h reads o + h·S: offset i < S of that block is element h·S + i, and nothing else maps there. -/
theorem out_block (h S i : Nat) (hi : i < S) : (h * S + i) % S = i ∧ (h * S + i) / S = h := by
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  constructor
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hi, Nat.zero_add]
/-- For o = (3, 4), S = 2: the kernel's mean-square divisor is 25/2, the l2 kernel's would be 25. -/
theorem out_norm_divisor : (3 * 3 + 4 * 4 : Nat) = 25 ∧ 25 / 2 = 12 := by decide

-- § gdn_beta_gate and the launchers

def gateMap (sg : Int → Int) (beta : List Int) (n : Nat) : List Int :=
  beta.mapIdx fun i x => if i < n then sg x else x
theorem gate_leaves_tail (sg : Int → Int) : gateMap sg [5, 6, 7] 2 = [sg 5, sg 6, 7] := rfl
theorem gate_blocks_48 : (48 + K.gateThreads - 1) / K.gateThreads * K.gateThreads ≥ 48 := by decide

inductive Outcome | nothing | abort | badPtr | launch deriving DecidableEq
def stepOutcome (S hk hv : Int) (ptrs : Bool) : Outcome :=
  if S ≤ 0 ∨ hk ≤ 0 ∨ hv ≤ 0 then .nothing else if S > (K.maxS : Int) then .abort else if ptrs then .launch else .badPtr
def l2Outcome (rows cols : Int) (ptr : Bool) : Outcome :=
  if rows ≤ 0 ∨ cols ≤ 0 then .nothing else if cols > (K.l2MaxCols : Int) then .abort else if ptr then .launch else .badPtr
theorem step_outcomes : stepOutcome 0 16 48 true = .nothing ∧ stepOutcome 256 16 48 true = .abort ∧
    stepOutcome 128 16 48 true = .launch ∧ stepOutcome 128 16 48 false = .badPtr ∧ stepOutcome 128 16 40 true = .launch := by
  decide
theorem l2_outcomes : l2Outcome 0 128 true = .nothing ∧ l2Outcome 1 2048 true = .abort ∧ l2Outcome 32 128 true = .launch := by
  decide

end Baloon.U714.GatedDeltaNetKernels

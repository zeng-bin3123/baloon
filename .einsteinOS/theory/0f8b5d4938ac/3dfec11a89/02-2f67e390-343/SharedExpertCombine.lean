/-!
# MODULE: shared_expert_combine
SOURCES: src/kernels/cuda/shared_expert.cu
The shared expert `h = silu(x·gate) * (x·up)`, `h·down`, scaled by ONE per-token scalar
`σ(x·gate_inp_shexp)`, with projections dispatched by each weight's activation contract (S2/Q8_0,
Q8_K, Q8_0, or native Q8_1 MMVQ), a caller-carved scratch, a 1..8-token native multi form, and the
MoE combination `y = Σ_e w_e·part_e + shared` (shared added plain).

## Source semantics
* SiLU goes on the GATE projection, not on `up`; the opposite reading is a different function.
* The scalar gate is one value per token, computed from the ORIGINAL hidden state, and multiplies all
  `n_embd` outputs of that token.
* The down projection's activation is quantized to the down weight's own contract; Q8_K requires
  `n_ff % 256 = 0`, which `n_ff = 640` fails, so that case is refused.
* Scratch: `gate | up | q8_0 | q8_k | g`, each 16-byte aligned.
* `moe_combine` accumulates `w_e * part_e` in the reference order and adds the shared output unweighted;
  `k > 64` is refused rather than truncated.

## Form template identifiers
`swiglu_kernel` -> `swiglu`; `scale_kernel`/`scale_rows_kernel` -> `scaleRows`; `gemv` lambda -> `route`;
`shared_expert_scratch_bytes` -> `scratchBytes`; carve offsets -> `offGate`..`offG`;
`moe_combine_kernel` -> `combine`; `scalar_gate_kernel` stride -> `gateTerm`.
-/

namespace SharedExpertCombine

-- § SwiGLU

/-- `swiglu`: `out[i] = act(gate[i]) * up[i]`, elementwise (in place in `gate`). -/
def swiglu (act : Int → Int) (gate up : Nat → Int) (i : Nat) : Int := act (gate i) * up i

/-- The activation goes on the gate: swapping the roles is a different function — with a rectifier
standing in for SiLU, `act(−1)·1 = 0` but `act(1)·(−1) = −1`. -/
theorem silu_on_gate_matters :
    swiglu (fun x => max x 0) (fun _ => -1) (fun _ => 1) 0 ≠ swiglu (fun x => max x 0) (fun _ => 1) (fun _ => -1) 0 := by
  decide

/-- Elementwise: output `i` depends only on `gate[i]` and `up[i]`, so the in-place write is safe. -/
theorem swiglu_local (act : Int → Int) (g g' u u' : Nat → Int) (i : Nat) (hg : g i = g' i) (hu : u i = u' i) :
    swiglu act g u i = swiglu act g' u' i := by simp [swiglu, hg, hu]

/-- Grid `(n_ff + 127)/128` covers the `n_ff` SwiGLU elements; 5 blocks at `n_ff = 640`. -/
theorem swiglu_grid (nff i : Nat) (h : i < nff) : i / 128 < (nff + 127) / 128 ∧ (640 + 127) / 128 = 5 := by
  omega

-- § scalar gate

/-- The scalar gate reduction: 256 threads take `i = tid + 256m`; 10 terms each at `n_embd = 2560`
instead of one thread's 2560-step chain. -/
theorem gateTerm (i : Nat) : i = i % 256 + 256 * (i / 256) ∧ 2560 / 256 = 10 := by omega

/-- 256 threads = 8 warps, matching `scratch[8]`. -/
theorem gate_warps : 256 / 32 = 8 := by decide

/-- The gate weight is BF16, 2 bytes per element: reading it as 2560 floats read 10240 bytes from a
5120-byte tensor — 5120 bytes past its end (the recorded bug). -/
theorem gate_overread : 2560 * 2 = 5120 ∧ 2560 * 4 = 10240 ∧ 10240 - 5120 = 5120 := by decide

/-- `scale_kernel`: every output of the token is multiplied by the SAME scalar `g[0]`. -/
def scaleRows (out g : Nat → Int) (n i : Nat) : Int := out i * g (i / n)

/-- One scalar per token: two outputs of token `t` get the same factor; tokens get their own. -/
theorem one_scalar_per_token (out g : Nat → Int) (n t d d' : Nat) (hd : d < n) (hd' : d' < n) :
    scaleRows out g n (t * n + d) = out (t * n + d) * g t ∧ scaleRows out g n (t * n + d') = out (t * n + d') * g t := by
  have h : ∀ e, e < n → (t * n + e) / n = t := fun e he => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt he, Nat.zero_add]
  simp [scaleRows, h d hd, h d' hd']

/-- A gate in `[0, 1]` (as sigmoid produces) cannot enlarge an output — the quiet failure mode is a
wrong but bounded scale, here modelled with the integer endpoints 0 and 1. -/
theorem gate_bounded (x g : Int) (hg : g = 0 ∨ g = 1) : (x * g).natAbs ≤ x.natAbs := by
  rcases hg with rfl | rfl <;> simp

-- § projection routing

/-- The routes of the `gemv` lambda. -/
inductive Route | s2q80 | q8k | q80
deriving DecidableEq

/-- `code_bits == 2` → S2 over Q8_0; else `act_kind == 1` → Q8_K; else Q8_0. -/
def route (codeBits actKind : Nat) : Route :=
  if codeBits = 2 then .s2q80 else if actKind = 1 then .q8k else .q80

/-- S2 always uses Q8_0, whatever its `act_kind` says. -/
theorem s2_route (k : Nat) : route 2 k = .s2q80 := by simp [route]

/-- A 4/8-bit weight follows its carried activation kind. -/
theorem kind_route (b : Nat) (hb : b ≠ 2) : route b 1 = .q8k ∧ route b 0 = .q80 := by simp [route, hb]

/-- Q8_K for the down projection needs `n_ff % 256 = 0`; `n_ff = 640` fails (refused), Q8_0 (32) fits. -/
theorem down_q8k_impossible : 640 % 256 ≠ 0 ∧ 640 % 32 = 0 := by decide

-- § scratch

/-- `(x + 15) & ~15` as a computation. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- `shared_expert_scratch_bytes`. -/
def scratchBytes (nff : Nat) : Nat := align16 (nff * 4) * 2 + align16 (nff / 32 * 34) + align16 (nff / 256 * 292) + 32

/-- Carve offsets: gate 0, up `a`, q8_0 `2a`, q8_k `2a + q0`, g `2a + q0 + qk`. -/
def offG (nff : Nat) : Nat := align16 (nff * 4) * 2 + align16 (nff / 32 * 34) + align16 (nff / 256 * 292)

/-- Each region fits before the next: gate, up, q8_0, q8_k, then 32 bytes for the scalar `g`. -/
theorem carve_disjoint (nff : Nat) :
    nff * 4 ≤ align16 (nff * 4) ∧
    align16 (nff * 4) + nff * 4 ≤ 2 * align16 (nff * 4) ∧
    2 * align16 (nff * 4) + nff / 32 * 34 ≤ 2 * align16 (nff * 4) + align16 (nff / 32 * 34) ∧
    offG nff + 4 ≤ scratchBytes nff := by
  simp only [offG, scratchBytes, align16]; omega

/-- Every offset is 16-byte aligned. -/
theorem carve_aligned (nff : Nat) : offG nff % 16 = 0 ∧ align16 (nff * 4) % 16 = 0 := by
  simp only [offG, align16]; omega

/-- Real `n_ff = 640`: a = 2560, q0 = 688, qk = 592, total 6432 bytes. -/
theorem scratch_real : align16 (640 * 4) = 2560 ∧ align16 (640 / 32 * 34) = 688 ∧
    align16 (640 / 256 * 292) = 592 ∧ scratchBytes 640 = 6432 := by decide

-- § native multi

/-- `shared_expert_multi` accepts 1..8 tokens. -/
def multiOk (n : Nat) : Bool := 1 ≤ n && n ≤ 8

/-- Range of the multi form. -/
theorem multi_range : multiOk 1 = true ∧ multiOk 8 = true ∧ multiOk 0 = false ∧ multiOk 9 = false := by decide

/-- Multi-token rows: token `t`'s `n_ff` SwiGLU elements are `[t*n_ff, (t+1)*n_ff)`, disjoint. -/
theorem multi_rows (nff t t' i i' : Nat) (hi : i < nff) (hi' : i' < nff) (h : t * nff + i = t' * nff + i') :
    t = t' ∧ i = i' := by
  have h1 : (t * nff + i) / nff = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (t' * nff + i') / nff = t' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi', Nat.zero_add]
  have : t = t' := by rw [← h1, ← h2, h]
  subst this; omega

-- § MoE combination

/-- `Σ_{e<k} w_e * part_e[j]`, in the reference's order. -/
def routed (w : Nat → Int) (part : Nat → Int) : Nat → Int
  | 0 => 0
  | e + 1 => routed w part e + w e * part e

/-- `moe_combine`: routed sum, then the shared output added if present. -/
def combine (w part : Nat → Int) (k : Nat) (shared : Option Int) : Int := routed w part k + shared.getD 0

/-- The shared output is added PLAIN: the combination is the routed sum plus `shared`. -/
theorem shared_plain (w part : Nat → Int) (k : Nat) (s : Int) : combine w part k (some s) = combine w part k none + s := by
  simp [combine]

/-- Not router-weighted: scaling every router weight scales the routed part only. -/
theorem shared_not_weighted (w part : Nat → Int) (k : Nat) (c s : Int) :
    combine (fun e => c * w e) part k (some s) = c * routed w part k + s := by
  have : ∀ n, routed (fun e => c * w e) part n = c * routed w part n := by
    intro n; induction n with
    | zero => simp [routed]
    | succ n ih => simp only [routed, ih, Int.mul_add, Int.mul_assoc]
  simp [combine, this]

/-- Without a shared expert the result is exactly the routed sum. -/
theorem no_shared (w part : Nat → Int) (k : Nat) : combine w part k none = routed w part k := by simp [combine]

/-- `parts[e*n + j]`: expert `e`'s column `j` for distinct experts are distinct cells. -/
theorem parts_layout (n e e' j : Nat) (hj : j < n) (h : e * n + j = e' * n + j) : e = e' := by
  have h1 : (e * n + j) / n = e := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (e' * n + j) / n = e' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  rw [← h1, ← h2, h]

/-- `k > 64` is refused rather than truncated. -/
def combineOk (k : Nat) : Bool := k ≤ 64

/-- Truncation never happens: 64 passes, 65 is refused. -/
theorem combine_cap : combineOk 64 = true ∧ combineOk 65 = false := by decide

/-- Grid `(n_embd + 127)/128`: 20 blocks at `n_embd = 2560` cover every output column. -/
theorem combine_grid (n j : Nat) (h : j < n) : j / 128 < (n + 127) / 128 ∧ (2560 + 127) / 128 = 20 := by omega

end SharedExpertCombine

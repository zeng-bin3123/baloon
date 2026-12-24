/-!
# MODULE: gated_residual_hyper_connection (unit u7fb2c42158)
SOURCES: src/kernels/cuda/gr.cu
Model of gr_read / gr_write as implemented: the activation contract chosen per launch, the workspace carve of
`gr_workspace_init`, the size check, the pre-activation `silu(proj / hc)`, the gate `xn * sigmoid(up)` averaged over the
streams, the injection from `act(xn)`, and the write `R + block * 2sigmoid(inject / hc)`. Nonlinearities are abstract.
-/
namespace U7fb.GatedResidualHyperConnection

-- § activation contract

structure Flags where
  fp32 : Bool := false
  native : Bool := false

/-- `f32 = fp32_activations || native_mmvf`. -/
def fp32Contract (f : Flags) : Bool := f.fp32 || f.native
theorem default_bf16 : fp32Contract {} = false := rfl
theorem native_forces_fp32 (b : Bool) : fp32Contract { fp32 := b, native := true } = true := by cases b <;> rfl
theorem fp32_opt_in : fp32Contract { fp32 := true } = true := rfl

/-- The activation a projection multiplies: the bf16 copy under the bf16 contract, xn itself under fp32. -/
def act (round : Int → Int) (f32 : Bool) (x : Int) : Int := if f32 then x else round x
theorem fp32_reads_xn (round : Int → Int) (x : Int) : act round true x = x := rfl

/-- The native MMVF variant reads bf16 pairs, so it is launched only for even hc*n and hc_lr. -/
def nativeShapeOk (hcDim lr : Nat) : Bool := hcDim % 2 == 0 && lr % 2 == 0
theorem real_native_ok : nativeShapeOk (4 * 2560) 320 = true := by decide
theorem odd_lr_refused : nativeShapeOk (4 * 255) 63 = false := by decide

-- § workspace carve

def align16 (p : Nat) : Nat := (p + 15) / 16 * 16
theorem align16_mul (p : Nat) : align16 p % 16 = 0 := by unfold align16; omega
theorem align16_ge (p : Nat) : p ≤ align16 p := by unfold align16; omega

/-- Region sizes xn, xq, lq, gated, lo. -/
def sizes (hcDim lr : Nat) : List Nat := [4 * hcDim, 2 * hcDim, 2 * lr, 4 * hcDim, 4 * lr]

/-- The loop: `p = align16(p); off[i] = p; p += sz[i]`. Returns the offsets and the final p (the total). -/
def carve : Nat → List Nat → List Nat × Nat
  | p, [] => ([], p)
  | p, s :: ss => let q := align16 p; let r := carve (q + s) ss; (q :: r.1, r.2)

theorem carve_aligned : ∀ (ss : List Nat) (p o : Nat), o ∈ (carve p ss).1 → o % 16 = 0 := by
  intro ss; induction ss with
  | nil => intro p o h; simp [carve] at h
  | cons s ss ih =>
    intro p o h
    simp only [carve, List.mem_cons] at h
    rcases h with h | h
    · subst h; exact align16_mul p
    · exact ih _ o h

theorem carve_total_ge : ∀ (ss : List Nat) (p : Nat), p ≤ (carve p ss).2 := by
  intro ss; induction ss with
  | nil => intro p; simp [carve]
  | cons s ss ih => intro p; simp only [carve]; have := align16_ge p; have := ih (align16 p + s); omega

/-- The real geometry's workspace: 104,320 bytes, the end of the last region. -/
theorem real_total : (carve 0 (sizes (4 * 2560) 320)).2 = 104320 := by decide
theorem real_offsets : (carve 0 (sizes (4 * 2560) 320)).1 = [0, 40960, 61440, 62080, 103040] := by decide
/-- With an unaligned last region the total is its end, not its end rounded up. -/
theorem total_not_padded : (carve 0 [16, 3]).2 = 19 := by decide

/-- `gr_read` proceeds only when the caller's bytes cover the total. -/
def readAllowed (total wsBytes : Nat) (wsNull : Bool) : Bool := !wsNull && decide (total ≤ wsBytes)
theorem one_short_refused (t : Nat) (h : 0 < t) : readAllowed t (t - 1) false = false := by
  simp [readAllowed]; omega
theorem exact_allowed (t : Nat) : readAllowed t t false = true := by simp [readAllowed]

-- § read stages

/-- `lo = silu(acc / hc)`. -/
def loOf (silu : Int → Int) (acc : Int) (hc : Nat) : Int := silu (acc / hc)
theorem division_inside : loOf (fun x => x * x) 8 4 ≠ (8 * 8) / 4 := by decide

/-- `gated[row] = xn[row] * sigmoid(up[row])`. -/
def gatedOf (sig : Int → Int) (xn up : Int) : Int := xn * sig up
/-- The rejected form `up * sigmoid(up)` drops the stream entirely. -/
theorem gate_keeps_xn (sig : Int → Int) (h : sig 2 = 1) : gatedOf sig 7 2 ≠ 2 * sig 2 := by simp [gatedOf, h]

/-- `mixed[d] = (sum over c < hc of gated[c*n + d]) / hc`. -/
def sumStreams (g : Nat → Int) : Nat → Int
  | 0 => 0
  | c + 1 => sumStreams g c + g c
def mixed (g : Nat → Int) (hc : Nat) : Int := sumStreams g hc / hc
theorem mean_of_equal_streams (v : Int) (hc : Nat) (p : 0 < hc) : mixed (fun _ => v) hc = v := by
  have h : ∀ n, sumStreams (fun _ => v) n = n * v := by
    intro n; induction n with
    | zero => simp [sumStreams]
    | succ n ih => simp [sumStreams, ih, Int.add_mul]
  unfold mixed; rw [h]; exact Int.mul_ediv_cancel_left _ (by omega)

/-- The injection dot product multiplies the contract's activation. -/
def injectTerm (round : Int → Int) (f32 : Bool) (xn w : Int) : Int := act round f32 xn * w
theorem inject_bf16_rounds (round : Int → Int) (xn w : Int) : injectTerm round false xn w = round xn * w := rfl

-- § write

/-- `out[c*n + d] = R[c*n + d] + block[d] * twoSig(inject[c] / hc)`. -/
def writeOut (twoSig : Int → Int) (R block inject : Nat → Int) (n hc c d : Nat) : Int :=
  R (c * n + d) + block d * twoSig (inject c / hc)
theorem zero_inject_plain_add (twoSig : Int → Int) (h : twoSig 0 = 1) (R block : Nat → Int) (n hc c d : Nat) :
    writeOut twoSig R block (fun _ => 0) n hc c d = R (c * n + d) + block d := by simp [writeOut, h]
/-- The grid-stride index i covers stream i / n, column i % n. -/
theorem write_index (n i : Nat) : (i / n) * n + i % n = i := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod i n

end U7fb.GatedResidualHyperConnection

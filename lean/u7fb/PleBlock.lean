/-!
# MODULE: ple_block (unit u7fb2c42158)
SOURCES: src/cu/ple_block.cu, include/baloon/kern_ple.hpp
Model of `ple_block` as implemented (build_ple): the key path choice, the native key's prelaunch guards, the score and
signed-square-root gate, the broadcast of the value, the conv over [hist | normalized], the three-term residual, the
scratch size and carve, the output rules, and `ple_history_advance`. Norms, sigmoid, sqrt and SiLU are abstract.
-/
namespace U7fb.PleBlock

def NE : Nat := 2560
def HC : Nat := 4
def HCD : Nat := HC * NE
def NH : Nat := 9

-- § key path

inductive KeyPath | bf16 | native | s2 deriving DecidableEq
/-- BF16 wins; a native key needs type 42; otherwise the S2 planes (both must be present). -/
def keyPath (bf16 native : Bool) (ty : Nat) (codes scales : Bool) : Option KeyPath :=
  if bf16 then some .bf16
  else if native then (if ty = 42 then some .native else none)
  else if codes && scales then some .s2 else none
theorem bf16_wins (n c s : Bool) (t : Nat) : keyPath true n t c s = some .bf16 := rfl
theorem native_needs_42 : keyPath false true 13 true true = none ∧ keyPath false true 42 false false = some .native := by decide
theorem s2_needs_planes : keyPath false false 0 true false = none ∧ keyPath false false 0 true true = some .s2 := by decide

/-- Half-open range overlap, as `plegeo::overlap` (empty ranges never overlap). -/
def overlaps (a la b lb : Nat) : Bool := decide (0 < la) && decide (0 < lb) && decide (a < b + lb) && decide (b < a + la)

/-- Native key guards: q8 present, a stream, 16-byte alignment, q8 disjoint from the workspace, emb, key out and data. -/
def nativeOk (ty : Nat) (q8 : Option Nat) (stream : Bool) (data ws emb outKey : Nat) : Bool :=
  match q8 with
  | none => false
  | some q => ty == 42 && stream && q % 16 == 0 && data % 16 == 0 &&
      !overlaps q 2880 ws 223056 && !overlaps q 2880 emb (4 * NE) && !overlaps q 2880 outKey (4 * HCD) &&
      !overlaps q 2880 data (HCD * (NE / 64) * 18)
/-- Layout of the test fixture: workspace, emb, key out, data and q8 far apart. -/
def ws : Nat := 0
def emb : Nat := 1 <<< 20
def outKey : Nat := 2 <<< 20
def data : Nat := 4 <<< 20
def q8 : Nat := 64 <<< 20
theorem guards :
    nativeOk 42 (some q8) true data ws emb outKey = true ∧
    nativeOk 11 (some q8) true data ws emb outKey = false ∧
    nativeOk 42 none true data ws emb outKey = false ∧
    nativeOk 42 (some q8) false data ws emb outKey = false ∧
    nativeOk 42 (some ws) true data ws emb outKey = false ∧
    nativeOk 42 (some emb) true data ws emb outKey = false ∧
    nativeOk 42 (some outKey) true data ws emb outKey = false ∧
    nativeOk 42 (some (q8 + 1)) true data ws emb outKey = false ∧
    nativeOk 42 (some q8) true (data + 1) ws emb outKey = false ∧
    nativeOk 42 (some data) true data ws emb outKey = false := by decide

-- § gate, broadcast, conv, residual

-- Integer sign: −1 for negatives, 0 for zero, +1 for positives.
def sgn (s : Int) : Int := if s < 0 then -1 else if 0 < s then 1 else 0
/-- The gate argument `sgn(s) * sqrt(max(|s|, eps))`. -/
def gateArg (sqrtF : Int → Int) (eps s : Int) : Int := sgn s * sqrtF (max (Int.ofNat s.natAbs) eps)
-- Score 0 → gate argument 0 → sigmoid(0) = 0.5 as the gate weight.
theorem gate_zero_score (sqrtF : Int → Int) (eps : Int) : gateArg sqrtF eps 0 = 0 := by
  unfold gateArg sgn; simp [mul_zero]
theorem gate_arg_sign (sqrtF : Int → Int) (eps s : Int) (hs : s < 0) :
    gateArg sqrtF eps s = - sqrtF (max (Int.ofNat s.natAbs) eps) := by
  simp only [gateArg, sgn, if_pos hs]; ring

/-- `gated[i] = value[i % NE] * gate[i / NE]`. -/
theorem gated_indices (i : Nat) (hi : i < HCD) : i % NE < NE ∧ i / NE < HC := by
  unfold HCD HC NE at *; constructor <;> omega
/-- Equal gates give equal gated values: the value row is shared by the streams. -/
theorem broadcast (value gate : Nat → Int) (i i' : Nat) (hv : i % NE = i' % NE) (hg : gate (i / NE) = gate (i' / NE)) :
    value (i % NE) * gate (i / NE) = value (i' % NE) * gate (i' / NE) := by rw [hv, hg]

/-- `tap_row(9, 4, 3, k)`. -/
def tapRow (k : Nat) : Nat := NH - (4 - 1 - k) * 3
-- The four tap rows: 0, 3, 6 from history, 9 (= NH) from the normalized current row.
theorem taps_values : [tapRow 0, tapRow 1, tapRow 2, tapRow 3] = [0, 3, 6, 9] := by decide
/-- Only the last tap reads row 9, which the kernel takes from `normalized`, not from the history. -/
theorem only_last_tap_new : (List.range 4).filter (fun k => tapRow k = NH) = [3] := by decide
def histIdx (row c : Nat) : Nat := row + NH * c
def convW (k c : Nat) : Nat := k + 4 * c
theorem hist_row_fastest (r c : Nat) : histIdx (r + 1) c = histIdx r c + 1 := by unfold histIdx; omega
theorem conv_weight_decode (k c : Nat) (hk : k < 4) : convW k c % 4 = k ∧ convW k c / 4 = c := by unfold convW; omega

/-- `result = hidden + gated + silu(conv)`; the fused and separate passes evaluate the same expression per element. -/
def residual (silu : Int → Int) (hidden gated conv : Int) : Int := hidden + gated + silu conv
theorem fused_eq_separate (silu : Int → Int) (h g c : Int) : residual silu h g c = h + g + silu c := rfl

-- § scratch, outputs, history

/-- `4*(5*HCD + NE + HC) + native_q8_1_bytes(2560) + 2*NE`. -/
def scratchBytes : Nat := 4 * (5 * HCD + NE + HC) + 2880 + 2 * NE
theorem scratch_value : scratchBytes = 223056 := by decide
/-- Float carve: key, query, gated, normalized, conv (hc_dim each), value (n_embd), gate (hc); then Q8, then BF16 copy. -/
def floatOff : List Nat := [0, HCD, 2 * HCD, 3 * HCD, 4 * HCD, 5 * HCD, 5 * HCD + NE]
def floatLen : List Nat := [HCD, HCD, HCD, HCD, HCD, NE, HC]
theorem carve_back_to_back : List.zipWith (· + ·) floatOff floatLen = (floatOff.drop 1) ++ [5 * HCD + NE + HC] := by decide
theorem bf16_copy_aligned : (4 * (5 * HCD + NE + HC) + 2880) % 16 = 0 := by decide

/-- Every non-null output disjoint from the scratch; result may be hidden itself but not overlap it partially. -/
def outputsOk (scr : Nat) (outs : List (Nat × Nat)) (result hidden : Nat) : Bool :=
  outs.all (fun o => !overlaps o.1 o.2 scr scratchBytes) && (result == hidden || !overlaps result (4 * HCD) hidden (4 * HCD))
theorem exact_alias_ok : outputsOk (1 <<< 30) [((1 <<< 20), 4 * HCD)] (1 <<< 20) (1 <<< 20) = true := by decide
theorem partial_alias_refused : outputsOk (1 <<< 30) [((1 <<< 20) + 4, 4 * HCD)] ((1 <<< 20) + 4) (1 <<< 20) = false := by decide
theorem output_in_scratch_refused : outputsOk 0 [(40, 16)] (1 <<< 20) (1 <<< 20) = false := by decide

/-- `history_advance_kernel` on one channel: rows shift down, the normalized value becomes the last row. -/
def advance (col : List Int) (x : Int) : List Int := col.drop 1 ++ [x]
theorem advance_keeps_size (col : List Int) (x : Int) (h : col.length = NH) : (advance col x).length = NH := by
  simp [advance, h, NH]
theorem advance_appends (col : List Int) (x : Int) : (advance col x).getLast? = some x := by simp [advance]
/-- The block itself returns the history unchanged (it only reads it). -/
def blockHist (hist : List Int) : List Int := hist
theorem block_pure (h : List Int) : blockHist h = h := rfl

end U7fb.PleBlock

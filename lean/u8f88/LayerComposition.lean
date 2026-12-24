/-!
# MODULE: layer_composition
SOURCES: src/core/layer.cpp
-/

namespace Ref.Layer

def q8kBytes (n : Nat) : Nat := 292 * (n / 256)
def q80Bytes (n : Nat) : Nat := 34 * (n / 32)

theorem q8k_2560 : q8kBytes 2560 = 2920 := rfl
theorem q80_2560 : q80Bytes 2560 = 2720 := rfl
theorem q8k_add (a b : Nat) (ha : a % 256 = 0) : q8kBytes (a + b) = q8kBytes a + q8kBytes b := by
  simp only [q8kBytes]
  have hd : (a + b) / 256 = a / 256 + b / 256 := by omega
  omega

structure WRef where
  quantized : Bool
  codeBits : Nat
  codeBias : Int
  groupElems : Nat
  hasOffset : Bool
  bytes : Nat
  codesBytes : Nat
  scalesBytes : Nat
  offsetBytes : Nat
  wantsQ8k : Bool
  native : Bool
  deriving Repr

structure SForm where
  codeBits : Nat
  codeBias : Int
  groupElems : Nat
  hasOffset : Bool
  deriving DecidableEq, Repr

def sform (w : WRef) : Option SForm :=
  match w.quantized with
  | true => some ⟨w.codeBits, w.codeBias, w.groupElems, w.hasOffset⟩
  | false => none

theorem sform_unquantized (w : WRef) (h : w.quantized = false) : sform w = none := by
  unfold sform; rw [h]
theorem sform_fields (w : WRef) (f : SForm) (h : sform w = some f) :
    f.codeBits = w.codeBits ∧ f.codeBias = w.codeBias ∧ f.groupElems = w.groupElems ∧ f.hasOffset = w.hasOffset := by
  unfold sform at h; split at h <;> simp_all; subst h; exact ⟨rfl, rfl, rfl, rfl⟩

def planesOk (w : WRef) : Bool :=
  (w.codeBits == 2 || w.codeBits == 4 || w.codeBits == 8) &&
  w.codesBytes != 0 && w.scalesBytes != 0 &&
  (w.hasOffset == (w.offsetBytes != 0)) &&
  w.codesBytes + w.scalesBytes + w.offsetBytes == w.bytes

def planeOffsets (w : WRef) : Nat × Nat × Option Nat :=
  let codesOff := 0
  let scalesOff := w.codesBytes
  let offsetOff := if w.offsetBytes != 0 then some (w.codesBytes + w.scalesBytes) else none
  (codesOff, scalesOff, offsetOff)

theorem planes_width (w : WRef) (h : planesOk w = true) : w.codeBits = 2 ∨ w.codeBits = 4 ∨ w.codeBits = 8 := by
  unfold planesOk at h; simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h; omega
theorem planes_sum (w : WRef) (h : planesOk w = true) :
    w.codesBytes + w.scalesBytes + w.offsetBytes = w.bytes := by
  simp only [planesOk, Bool.and_eq_true, beq_iff_eq] at h; omega
theorem planes_offset_flag (w : WRef) (h : planesOk w = true) : w.hasOffset = true ↔ w.offsetBytes ≠ 0 := by
  unfold planesOk at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne] at h
  cases hw : w.hasOffset <;> cases hwo : w.offsetBytes <;> simp_all
theorem planes_offset_end (w : WRef) (h : planesOk w = true) (o : Nat)
    (ho : (planeOffsets w).2.2 = some o) : o + w.offsetBytes = w.bytes := by
  unfold planeOffsets at ho; split at ho <;> simp_all
  subst ho; have := planes_sum w h; omega
theorem planes_refuse_odd (w : WRef) (h : w.codeBits = 3) : planesOk w = false := by
  unfold planesOk; simp [h]

inductive Act | q81 | q80s2 | q80legacy | q8k deriving DecidableEq, Repr

def actKind (w : WRef) : Act :=
  match w.native with
  | true => .q81
  | false => if w.codeBits = 2 then .q80s2 else if !w.wantsQ8k then .q80legacy else .q8k

theorem act_native (w : WRef) (h : w.native = true) : actKind w = .q81 := by
  unfold actKind; rw [h]
theorem act_s2_not_q8k (w : WRef) (h : w.codeBits = 2) : actKind w ≠ .q8k := by
  unfold actKind; cases hw : w.native <;> simp [h]
theorem act_legacy (w : WRef) (h1 : w.native = false) (h2 : w.codeBits = 4) (h3 : w.wantsQ8k = false) :
    actKind w = .q80legacy := by unfold actKind; rw [h1, h2, h3]; simp

def s2Ok (w : WRef) : Bool :=
  w.groupElems == 64 && w.codeBias == -1 && !w.hasOffset && w.offsetBytes == 0
theorem s2_attrs (w : WRef) (h : s2Ok w = true) : w.groupElems = 64 ∧ w.codeBias = -1 ∧ w.hasOffset = false := by
  simp only [s2Ok, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2⟩

def quantizeIssued (native ready : Bool) : Bool := Bool.and native (Bool.not ready)
theorem reuse_skips_quantize : quantizeIssued true true = false := by decide

def align16 (v : Nat) : Nat := 16 * ((v + 15) / 16)
theorem align16_ge (v : Nat) : v ≤ align16 v := by simp only [align16]; omega
theorem align16_mod (v : Nat) : align16 v % 16 = 0 := by simp only [align16]; omega
theorem align16_lt (v : Nat) : align16 v < v + 16 := by simp only [align16]; omega

def carve : List Nat → Nat → List Nat
  | [], _ => []
  | n :: ns, used => List.cons used (carve ns (used + align16 n))

def carveTotal : List Nat → Nat
  | [] => 0
  | p :: ps => align16 p + carveTotal ps

theorem carve_aligned (ps : List Nat) (a : Nat) (ha : a % 16 = 0) :
    ∀ o ∈ carve ps a, o % 16 = 0 := by
  induction ps generalizing a with
  | nil => intro o ho; simp [carve] at ho
  | cons p ps ih =>
    intro o ho
    simp only [carve, List.mem_cons] at ho
    cases ho with
    | inl h => subst h; exact ha
    | inr h => exact ih _ (by have := align16_mod p; omega) o h

-- fix: `simp only [carveTotal]` doesn't close the goal (unlike `simp [carveTotal]`),
-- so `omega` runs on the remaining linear goal instead of "No goals to be solved"
theorem carve_bound (ps : List Nat) (a : Nat) : ∀ o ∈ carve ps a, o ≤ a + carveTotal ps := by
  induction ps generalizing a with
  | nil => intro o ho; simp [carve] at ho
  | cons p ps ih =>
    intro o ho
    simp only [carve, List.mem_cons] at ho
    cases ho with
    | inl h => subst h; simp only [carveTotal]; omega
    | inr h =>
      have := ih (a + align16 p) o h
      simp only [carveTotal] at this ⊢
      omega

def gdnParts (n C V nv S dconv : Nat) : List Nat :=
  [q8kBytes n, q80Bytes n, n * 2, C * 4, C * 4, C * 4, nv * 4, nv * 4, nv * 4,
   nv * S * 4, V * 4, V * 4, q8kBytes V, q80Bytes V, S * nv * S * 4, C * (dconv - 1) * 4]
theorem gdn_parts_count (n C V nv S d : Nat) : (gdnParts n C V nv S d).length = 16 := by
  simp only [gdnParts, List.length_cons, List.length_nil]

def moeParts (n nExp k shScratch : Nat) : List Nat :=
  [n * 2, n * 2, nExp * 4, k * 4, k * 4, n * 4, shScratch, q80Bytes n, q8kBytes n]
theorem moe_parts_count (a b c d : Nat) : (moeParts a b c d).length = 9 := by
  simp only [moeParts, List.length_cons, List.length_nil]

def kOk (k : Nat) : Bool := 0 < k && k ≤ 64
theorem k_zero : kOk 0 = false := rfl
theorem k_65 : kOk 65 = false := rfl
theorem k_ten : kOk 10 = true := rfl

def nativeRouterOk (nExpert k : Nat) : Bool := k == 10 && nExpert == 512
theorem native_router_shape (e k : Nat) (h : nativeRouterOk e k = true) : e = 512 ∧ k = 10 := by
  simp only [nativeRouterOk, Bool.and_eq_true, beq_iff_eq] at h; exact ⟨h.2, h.1⟩

inductive DbOp | copyX | copyIds | copyWeights | ring deriving DecidableEq, Repr

def doorbellOps : List DbOp := List.cons .copyX [.copyIds, .copyWeights, .ring]
theorem ring_last : doorbellOps.getLast? = some .ring := by decide
theorem fields_before_ring :
    ∀ op ∈ [DbOp.copyX, .copyIds, .copyWeights],
    doorbellOps.findIdx (· == op) < doorbellOps.findIdx (· == .ring) := by
  intro op hop; fin_cases hop <;> decide

inductive MoeStep | route | shared | combine deriving DecidableEq, Repr
def moeLayerSteps : List MoeStep := List.cons .route [.shared, .combine]
theorem route_before_combine :
    moeLayerSteps.findIdx (· == .route) < moeLayerSteps.findIdx (· == .combine) := by decide

def gateBytes (n : Nat) (bf16 : Bool) : Nat := n * (if bf16 then 2 else 4)
theorem gate_bf16_bytes : gateBytes 2560 true = 5120 := by decide
theorem gate_misread : gateBytes 2560 false = 2 * gateBytes 2560 true := by decide

structure Flags where
  nativeBf16 : Bool
  fusedGr : Bool
  fusedGdn : Bool
  nativeGdn : Bool
  fastAttn : Bool
  flashShort : Bool
  fastSelect : Bool
  nativeIndexer : Bool
  deriving Repr

def verifyCompatible (f : Flags) : Bool :=
  !f.flashShort && f.nativeBf16 && f.fusedGr && f.fusedGdn && f.nativeGdn &&
  f.fastAttn && f.fastSelect && f.nativeIndexer
theorem verify_needs_bf16 (f : Flags) (h : f.nativeBf16 = false) : verifyCompatible f = false := by
  unfold verifyCompatible; simp [h]
theorem verify_refuses_flash_short (f : Flags) (h : f.flashShort = true) : verifyCompatible f = false := by
  unfold verifyCompatible; simp [h]
theorem verify_all_on : verifyCompatible ⟨true, true, true, true, true, false, true, true⟩ = true := by decide

def runStage (half pfx stage : Nat) : Bool :=
  if pfx > 0 then decide (pfx ≥ stage + 1)
  else if stage < 3 then half == 0 || half == 1
  else half == 0 || half == 2

theorem prefix_runs (h k s : Nat) (hk : 0 < k) : runStage h k s = true ↔ s < k := by
  unfold runStage; simp [hk]

-- fix: simp_all uses the case-split hypotheses; plain `simp` left "No goals" on second branch
theorem half0_all (s : Nat) : runStage 0 0 s = true := by
  unfold runStage
  simp only [show ¬0 > 0 from by omega, if_false]
  split <;> simp_all

theorem half1_mixer (s : Nat) : runStage 1 0 s = true ↔ s ≤ 2 := by
  unfold runStage
  simp only [show ¬0 > 0 from by omega, if_false]
  split
  · simp; omega
  · simp; omega

theorem half2_ffn (s : Nat) : runStage 2 0 s = true ↔ 2 < s := by
  unfold runStage
  simp only [show ¬0 > 0 from by omega, if_false]
  split
  · simp; omega
  · simp; omega

theorem prefix5_full (s : Nat) (hs : s < 5) : runStage 0 5 s = runStage 0 0 s := by
  rw [half0_all]
  unfold runStage
  simp only [show 5 > 0 from by omega, if_true, decide_eq_true_eq]
  omega

def fusedOn (gFused : Bool) (pfx half : Nat) (supported : Bool) : Bool :=
  gFused && supported && pfx == 0 && half == 0
theorem fused_off_split (g s : Bool) : fusedOn g 0 1 s = false := by unfold fusedOn; simp

def pendingFfn (fused : Bool) (layer : Nat) : Bool := fused && layer != 0
theorem pending_layer0 (f : Bool) : pendingFfn f 0 = false := by unfold pendingFfn; simp

def pleRuns (ready : Bool) (layer half : Nat) : Bool :=
  ready && (half == 0 || half == 1) && layer == 1
theorem ple_only_layer1 (r : Bool) (l h : Nat) (hl : l ≠ 1) : pleRuns r l h = false := by
  unfold pleRuns; simp [hl]
theorem ple_not_ffn_half (r : Bool) : pleRuns r 1 2 = false := by unfold pleRuns; simp

def pleExport (scratch blockBytes : Nat) : Nat := blockBytes + scratch
theorem ple_export_disjoint (s b : Nat) : s + b ≤ pleExport s b := by unfold pleExport; omega

def pleScratch (blockBytes hcDim : Nat) : Nat := hcDim * 4 + blockBytes
theorem ple_scratch_holds (b h : Nat) : pleExport 0 b + h * 4 ≤ pleScratch b h := by
  unfold pleExport pleScratch; omega

def postWrites (fused : Bool) (layer nLayers : Nat) : Bool :=
  layer == nLayers - 1 || !fused
theorem post_unfused (l n : Nat) : postWrites false l n = true := by simp [postWrites]
theorem post_fused_mid (l n : Nat) (h : l ≠ n - 1) : postWrites true l n = false := by
  unfold postWrites; simp [h]
theorem post_fused_last (n : Nat) : postWrites true (n - 1) n = true := by
  unfold postWrites; simp

def qsaPosOk (posBase pos maxCells : Nat) : Bool := decide (pos + posBase < maxCells)
theorem qsa_pos_in_table (b p m : Nat) (h : qsaPosOk b p m = true) : b + p < m := by
  simp only [qsaPosOk, decide_eq_true_eq] at h; omega

def isQsaReport (l : Nat) : Bool := 3 == l % 4
theorem report_split : ((List.range 48).filter isQsaReport).length = 12 ∧
    ((List.range 48).filter (fun l => !isQsaReport l)).length = 36 :=
  ⟨by decide, by decide⟩

def qSrc (h hd : Nat) : Nat := 2 * h * hd
theorem q_split_disjoint (h hd : Nat) : qSrc h hd + hd ≤ qSrc (h + 1) hd := by
  simp only [qSrc, Nat.mul_add, Nat.add_mul, Nat.mul_one]; omega

def tokenOk (token ne1 : Nat) : Bool := decide (ne1 > token)
theorem embed_token_range (t n : Nat) (h : tokenOk t n = true) : t < n := by
  simp only [tokenOk, decide_eq_true_eq] at h; omega

def rowCodes (ne0 bits : Nat) : Nat := let d := 8 / bits; ne0 / d
theorem row_codes_vals : rowCodes 2560 2 = 640 ∧ rowCodes 2560 4 = 1280 ∧ rowCodes 2560 8 = 2560 :=
  ⟨rfl, rfl, rfl⟩
theorem row_in_plane (t rows rc : Nat) (h : t < rows) : t * rc + rc ≤ rows * rc := by
  have h1 : (t + 1) * rc ≤ rows * rc := Nat.mul_le_mul_right rc h
  have h2 : (t + 1) * rc = t * rc + rc := Nat.succ_mul t rc
  omega
theorem head_width_ok : 2560 % 256 = 0 := by decide

def dumpStride (n hc nh hd nkv : Nat) : Nat := 8 + 2 * n + 2 * hc + nh * hd + 5 * (nkv * hd)
theorem dump_last_fits (n hc nh hd nkv : Nat) :
    (2 * n + 2 * hc + nh * hd + 2 * (nkv * hd) + 8) + 2 * (nkv * hd) + nkv * hd =
    dumpStride n hc nh hd nkv := by simp only [dumpStride]; omega

-- fix: le_of_eq (Nat.succ_mul).symm avoids omega's nonlinear limit on l*s products
theorem dump_layers_disjoint (l s : Nat) : l * s + s ≤ (l + 1) * s :=
  le_of_eq (Nat.succ_mul l s).symm

def STAGE_SLOTS : Nat := 20
def timed (layer slot : Nat) : Bool :=
  decide (slot < STAGE_SLOTS) && decide (layer < 64)

-- fix: h.1 is slot<20, h.2 is layer<64; exact ⟨h.2, h.1⟩ not ⟨h.2, by omega⟩
theorem timer_bounds (l s : Nat) (h : timed l s = true) : l < 64 ∧ s < 20 := by
  simp [timed, STAGE_SLOTS] at h
  exact ⟨h.2, decide_eq_true_eq.mp h.1⟩

def share (t sum : Nat) : Nat × Nat :=
  if sum > 0 then Prod.mk (100 * t) sum else Prod.mk 0 1
theorem share_guard (t : Nat) : share t 0 = (0, 1) := by simp [share]

end Ref.Layer

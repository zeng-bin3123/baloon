/-!
# MODULE: layer_composition
SOURCES: src/core/layer.cpp
Host composition of one decoder block: the GDN and QSA mixers, the MoE route/shared/combine halves, the doorbell
that publishes routed experts to the host, the embedding row and LM head, the stage-prefix block driver, the PLE
hook at layer 1, buffer carving, and the per-stage debug timer.

## Source semantics
- A Q8_K buffer of `n` elements is `n/256` blocks of 292 bytes; a Q8_0 buffer is `n/32` blocks of 34 bytes.
- `sform_of` refuses an unquantized tensor and copies the canonical form fields.
- `plane_ptrs` accepts code widths 2, 4, 8 only; the three planes must add up to the tensor and `has_offset` must
  agree with a non-empty offset plane; codes at 0, scales after codes, offsets after scales.
- Activation contract per TENSOR: native -> its own Q8_1; `code_bits == 2` -> Q8_0 via `s2_gemv_q8` (group 64,
  bias -1, no offset); a legacy form (`!wants_q8k`) -> Q8_0; otherwise Q8_K.
- Every carved buffer region is rounded up to 16 bytes; the total is the sum of the rounded parts.
- `moe_route`/`moe_finish` require `1 <= k <= 64`; the native router needs 512 experts and k = 10; the doorbell
  copies x, ids, weights and rings LAST.
- `layer_verify_compatible` is true iff every fast-path flag is on (and the short flash path is off).
- Stage driver: `stage_prefix = 0` follows `half` (0 both, 1 mixer, 2 FFN front); `stage_prefix = k` runs stages
  `0..k-1`.
- QSA layer refuses `pos_base + pos >= max_cells`; the timer's report marks layer `l` QSA iff `l % 4 = 3`.
- The PLE block runs only at layer 1 and only for halves 0 and 1; the post half writes the residual when not
  fused, and under fusion only on the last layer.
- `embed_row` refuses a token outside `0..ne1-1` and plane sizes that do not match whole rows.
- The C1 dump stride is `2*n_embd + 2*hc + n_head*head_dim + 5*n_kv*head_dim + 8` floats per layer.

## Form template identifiers
q8k_bytes -> q8kBytes; sform_of -> sform; plane_ptrs -> planes; gemv_quantized -> actKind; gdn_buffers_bytes ->
carve; moe_route -> route; doorbell_publish/ring -> doorbell; block_layer_pre run0..run4 -> runStage;
layer_verify_compatible -> verifyCompatible; dump_stride_floats -> dumpStride
-/

namespace Strata.Layer

-- § activation buffer sizes

def q8kBytes (n : Nat) : Nat := n / 256 * 292
def q80Bytes (n : Nat) : Nat := n / 32 * 34

/-- The 2560-wide activation's Q8_K image is 10 blocks of 292 bytes. -/
theorem q8k_2560 : q8kBytes 2560 = 2920 := by decide

/-- The 2560-wide activation's Q8_0 image is 80 blocks of 34 bytes. -/
theorem q80_2560 : q80Bytes 2560 = 2720 := by decide

/-- Q8_K sizes are additive over whole blocks. -/
theorem q8k_add (a b : Nat) (ha : a % 256 = 0) : q8kBytes (a + b) = q8kBytes a + q8kBytes b := by
  unfold q8kBytes; rw [← Nat.add_mul]; congr 1; omega

-- § S-form and planes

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

structure SForm where
  codeBits : Nat
  codeBias : Int
  groupElems : Nat
  hasOffset : Bool
deriving DecidableEq

/-- `sform_of`: refuse a tensor with no quantized form instead of building one out of zeroes. -/
def sform (w : WRef) : Option SForm :=
  if w.quantized then some ⟨w.codeBits, w.codeBias, w.groupElems, w.hasOffset⟩ else none

theorem sform_unquantized (w : WRef) (h : w.quantized = false) : sform w = none := by simp [sform, h]

/-- The form is carried from the tensor, never derived. -/
theorem sform_fields (w : WRef) (f : SForm) (h : sform w = some f) :
    f.codeBits = w.codeBits ∧ f.codeBias = w.codeBias ∧ f.groupElems = w.groupElems ∧ f.hasOffset = w.hasOffset := by
  unfold sform at h; split at h <;> simp_all; subst h; simp

/-- `plane_ptrs` acceptance. -/
def planesOk (w : WRef) : Bool :=
  (w.codeBits == 2 || w.codeBits == 4 || w.codeBits == 8) &&
  w.codesBytes != 0 && w.scalesBytes != 0 &&
  w.codesBytes + w.scalesBytes + w.offsetBytes == w.bytes &&
  (w.hasOffset == (w.offsetBytes != 0))

/-- Plane offsets inside the tensor: codes, then scales, then (if any) offsets. -/
def planeOffsets (w : WRef) : Nat × Nat × Option Nat :=
  (0, w.codesBytes, if w.offsetBytes != 0 then some (w.codesBytes + w.scalesBytes) else none)

/-- Only S2, S4 and S8 code widths are split into planes. -/
theorem planes_width (w : WRef) (h : planesOk w = true) : w.codeBits = 2 ∨ w.codeBits = 4 ∨ w.codeBits = 8 := by
  simp [planesOk] at h; omega

/-- Accepted planes add up exactly to the loaded tensor: what the loader recorded is what was loaded. -/
theorem planes_sum (w : WRef) (h : planesOk w = true) : w.codesBytes + w.scalesBytes + w.offsetBytes = w.bytes := by
  simp [planesOk] at h; omega

/-- `has_offset` is true exactly when the offset plane is non-empty. -/
theorem planes_offset_flag (w : WRef) (h : planesOk w = true) : w.hasOffset = true ↔ w.offsetBytes ≠ 0 := by
  unfold planesOk at h
  cases hw : w.hasOffset <;> by_cases ho : w.offsetBytes = 0 <;> simp_all

/-- The offset plane, when present, ends exactly at the end of the tensor. -/
theorem planes_offset_end (w : WRef) (h : planesOk w = true) (o : Nat) (ho : (planeOffsets w).2.2 = some o) :
    o + w.offsetBytes = w.bytes := by
  unfold planeOffsets at ho; split at ho <;> simp_all; subst ho; have := planes_sum w h; omega

/-- A 6-bit (or any other) width is refused rather than mis-decoded. -/
theorem planes_refuse_odd (w : WRef) (h : w.codeBits = 3) : planesOk w = false := by simp [planesOk, h]

-- § the activation contract

inductive Act | q81 | q80s2 | q80legacy | q8k deriving DecidableEq

/-- Which activation a weight wants: a property of the TENSOR, not of its role name. -/
def actKind (w : WRef) : Act :=
  if w.native then .q81 else if w.codeBits = 2 then .q80s2 else if !w.wantsQ8k then .q80legacy else .q8k

/-- A native projection quantizes its own Q8_1 input. -/
theorem act_native (w : WRef) (h : w.native = true) : actKind w = .q81 := by simp [actKind, h]

/-- A 2-bit tensor never gets a Q8_K activation (`code_bits 2 has no Q8_K contract`). -/
theorem act_s2_not_q8k (w : WRef) (h : w.codeBits = 2) : actKind w ≠ .q8k := by
  unfold actKind; split <;> simp_all

/-- A legacy 4/8-bit form wants Q8_0 even though its code width is not 2: `code_bits` cannot tell. -/
theorem act_legacy (w : WRef) (h1 : w.native = false) (h2 : w.codeBits = 4) (h3 : w.wantsQ8k = false) :
    actKind w = .q80legacy := by simp [actKind, h1, h2, h3]

/-- The S2 kernel's fixed attributes: group 64, bias -1, no offset plane. -/
def s2Ok (w : WRef) : Bool := !w.hasOffset && w.offsetBytes == 0 && w.groupElems == 64 && w.codeBias == -1

theorem s2_attrs (w : WRef) (h : s2Ok w = true) : w.groupElems = 64 ∧ w.codeBias = -1 ∧ w.hasOffset = false := by
  simp [s2Ok] at h; refine ⟨?_, ?_, ?_⟩ <;> simp_all

/-- A native projection whose previous native projection quantized the same input skips the quantize. -/
def quantizeIssued (native ready : Bool) : Bool := native && !ready
theorem reuse_skips_quantize : quantizeIssued true true = false := rfl

-- § buffer carving

def align16 (v : Nat) : Nat := (v + 15) / 16 * 16

theorem align16_ge (v : Nat) : v ≤ align16 v := by unfold align16; omega
theorem align16_mod (v : Nat) : align16 v % 16 = 0 := by unfold align16; omega
theorem align16_lt (v : Nat) : align16 v < v + 16 := by unfold align16; omega

/-- Region offsets of a carve: each region starts where the previous rounded region ended. -/
def carve : List Nat → Nat → List Nat
  | [], _ => []
  | p :: ps, start => start :: carve ps (start + align16 p)

/-- Total bytes of a carve. -/
def carveTotal (ps : List Nat) : Nat := (ps.map align16).foldr (· + ·) 0

/-- Every region of a carve starting 16-aligned is 16-aligned. -/
theorem carve_aligned (ps : List Nat) (a : Nat) (ha : a % 16 = 0) : ∀ o ∈ carve ps a, o % 16 = 0 := by
  induction ps generalizing a with
  | nil => simp [carve]
  | cons p ps ih =>
    intro o ho; simp [carve] at ho
    rcases ho with rfl | ho
    · exact ha
    · exact ih _ (by have := align16_mod p; omega) o ho

/-- Every region of a carve from `a` starts no later than `a + total`, so the arena holds the whole carve. -/
theorem carve_bound (ps : List Nat) (a : Nat) : ∀ o ∈ carve ps a, o ≤ a + carveTotal ps := by
  induction ps generalizing a with
  | nil => simp [carve]
  | cons p ps ih =>
    intro o ho; simp [carve, carveTotal] at ho ⊢
    rcases ho with rfl | ho
    · omega
    · have := ih _ o ho; simp [carveTotal] at this; omega

/-- The 16 GDN regions are carved in source order; the region count is the pointer count (16). -/
def gdnParts (n C V nv S dconv : Nat) : List Nat :=
  [q8kBytes n, n / 32 * 34, n * 2, C * 4, C * 4, C * 4, nv * 4, nv * 4, nv * 4, nv * S * 4, V * 4, V * 4,
   q8kBytes V, V / 32 * 34, S * nv * S * 4, C * (dconv - 1) * 4]
theorem gdn_parts_count (n C V nv S d : Nat) : (gdnParts n C V nv S d).length = 16 := rfl

/-- The 9 MoE regions. -/
def moeParts (n nExp k shScratch : Nat) : List Nat :=
  [n * 2, n * 2, nExp * 4, k * 4, k * 4, n * 4, shScratch, n / 32 * 34, q8kBytes n]
theorem moe_parts_count (a b c d : Nat) : (moeParts a b c d).length = 9 := rfl

-- § MoE route and combine

def kOk (k : Nat) : Bool := 1 ≤ k && k ≤ 64

/-- `moe_route`, `moe_finish` and `moe_combine_parts` all refuse `k` outside 1..64. -/
theorem k_zero : kOk 0 = false := rfl
theorem k_65 : kOk 65 = false := rfl
theorem k_ten : kOk 10 = true := rfl

/-- The native router is the 512-expert top-10 kernel and nothing else. -/
def nativeRouterOk (nExpert k : Nat) : Bool := nExpert == 512 && k == 10
theorem native_router_shape (e k : Nat) (h : nativeRouterOk e k = true) : e = 512 ∧ k = 10 := by
  simp [nativeRouterOk] at h; exact h

inductive DbOp | copyX | copyIds | copyWeights | ring deriving DecidableEq

/-- The non-kernel doorbell handoff: three copies, and the ring last. -/
def doorbellOps : List DbOp := [.copyX, .copyIds, .copyWeights, .ring]

/-- The ring is the last operation, so a host that sees it knows every published byte is in place. -/
theorem ring_last : doorbellOps.getLast? = some .ring := rfl

/-- Every published field precedes the ring in stream order. -/
theorem fields_before_ring :
    ∀ op ∈ [DbOp.copyX, .copyIds, .copyWeights], doorbellOps.indexOf op < doorbellOps.indexOf .ring := by decide

/-- `moe_layer` = route then finish: `parts` must already be this layer's experts. -/
inductive MoeStep | route | shared | combine deriving DecidableEq
def moeLayerSteps : List MoeStep := [.route, .shared, .combine]
theorem route_before_combine : moeLayerSteps.indexOf .route < moeLayerSteps.indexOf .combine := by decide

/-- The shared expert's scalar gate must be BF16 (engine form 1): 2 bytes per element, not 4. -/
def gateBytes (n : Nat) (bf16 : Bool) : Nat := if bf16 then n * 2 else n * 4
theorem gate_bf16_bytes : gateBytes 2560 true = 5120 := rfl
/-- Reading that gate as f32 would read twice its length. -/
theorem gate_misread : gateBytes 2560 false = 2 * gateBytes 2560 true := rfl

-- § verify compatibility

structure Flags where
  nativeBf16 : Bool
  fusedGr : Bool
  fusedGdn : Bool
  nativeGdn : Bool
  fastAttn : Bool
  flashShort : Bool
  fastSelect : Bool
  nativeIndexer : Bool

/-- The verify window reproduces only the full fast configuration's per-token arithmetic. -/
def verifyCompatible (f : Flags) : Bool :=
  f.nativeBf16 && f.fusedGr && f.fusedGdn && f.nativeGdn && f.fastAttn && !f.flashShort && f.fastSelect &&
  f.nativeIndexer

theorem verify_needs_bf16 (f : Flags) (h : f.nativeBf16 = false) : verifyCompatible f = false := by
  simp [verifyCompatible, h]
theorem verify_refuses_flash_short (f : Flags) (h : f.flashShort = true) : verifyCompatible f = false := by
  simp [verifyCompatible, h]
theorem verify_all_on : verifyCompatible ⟨true, true, true, true, true, false, true, true⟩ = true := rfl

-- § stage selection

/-- `runK` of `block_layer_pre`: which of stages 0..4 run for (`half`, `stage_prefix`). -/
def runStage (half pfx stage : Nat) : Bool :=
  if pfx > 0 then decide (pfx ≥ stage + 1)
  else if stage ≤ 2 then (half == 0 || half == 1) else (half == 0 || half == 2)

/-- `stage_prefix = k` runs exactly stages `0..k-1`, ignoring `half`. -/
theorem prefix_runs (h k s : Nat) (hk : 0 < k) : runStage h k s = true ↔ s < k := by
  simp [runStage, hk]; omega

/-- `half = 0` (every caller before R0.9) runs all five stages. -/
theorem half0_all (s : Nat) : runStage 0 0 s = true := by unfold runStage; split <;> simp_all

/-- `half = 1` runs the mixer (stages 0-2) and skips the FFN front and router. -/
theorem half1_mixer (s : Nat) : runStage 1 0 s = true ↔ s ≤ 2 := by unfold runStage; split <;> simp_all

/-- `half = 2` skips the mixer and runs the FFN front and router (stages 3-4). -/
theorem half2_ffn (s : Nat) : runStage 2 0 s = true ↔ 2 < s := by unfold runStage; split <;> simp_all <;> omega

/-- Prefix 5 runs the same stages as `half = 0`. -/
theorem prefix5_full (s : Nat) (hs : s < 5) : runStage 0 5 s = runStage 0 0 s := by
  rw [half0_all]; simp [runStage]; omega

/-- The fused hyper-connection read is used only for the whole pre (half 0, no prefix). -/
def fusedOn (gFused : Bool) (pfx half : Nat) (supported : Bool) : Bool :=
  gFused && pfx == 0 && half == 0 && supported
theorem fused_off_split (g s : Bool) : fusedOn g 0 1 s = false := by simp [fusedOn]

/-- Layer 1's FFN write is pending under fusion for every layer after 0. -/
def pendingFfn (fused : Bool) (layer : Nat) : Bool := fused && decide (0 < layer)
theorem pending_layer0 (f : Bool) : pendingFfn f 0 = false := by simp [pendingFfn]

-- § PLE hook

/-- The PLE block runs at layer 1 only, and only when the mixer half runs. -/
def pleRuns (ready : Bool) (layer half : Nat) : Bool := ready && layer == 1 && (half == 0 || half == 1)
theorem ple_only_layer1 (r : Bool) (l h : Nat) (hl : l ≠ 1) : pleRuns r l h = false := by simp [pleRuns, hl]
theorem ple_not_ffn_half (r : Bool) : pleRuns r 1 2 = false := by simp [pleRuns]

/-- The PLE export lies after the block's internal workspace, so the two never alias. -/
def pleExport (scratch blockBytes : Nat) : Nat := scratch + blockBytes
theorem ple_export_disjoint (s b : Nat) : s + b ≤ pleExport s b := Nat.le_refl _

/-- Scratch for one PLE run: the workspace plus one `hc_dim` row of floats. -/
def pleScratch (blockBytes hcDim : Nat) : Nat := blockBytes + hcDim * 4
theorem ple_scratch_holds (b h : Nat) : pleExport 0 b + h * 4 ≤ pleScratch b h := by
  simp [pleExport, pleScratch]

-- § post half

/-- `block_layer_post` writes the residual unless fused; fused, only the last layer materialises R. -/
def postWrites (fused : Bool) (layer nLayers : Nat) : Bool := !fused || layer == nLayers - 1
theorem post_unfused (l n : Nat) : postWrites false l n = true := rfl
theorem post_fused_mid (l n : Nat) (h : l ≠ n - 1) : postWrites true l n = false := by simp [postWrites, h]
theorem post_fused_last (n : Nat) : postWrites true (n - 1) n = true := by simp [postWrites]

-- § QSA layer

/-- RoPE reads row `pos_base + pos` of a `max_cells`-row table. -/
def qsaPosOk (posBase pos maxCells : Nat) : Bool := decide (posBase + pos < maxCells)
theorem qsa_pos_in_table (b p m : Nat) (h : qsaPosOk b p m = true) : b + p < m := by simpa [qsaPosOk] using h

/-- The stage report's layer-type rule. -/
def isQsaReport (l : Nat) : Bool := l % 4 == 3

/-- Over 48 layers the report counts 12 QSA layers and 36 GDN layers. -/
theorem report_split : ((List.range 48).filter isQsaReport).length = 12 ∧
    ((List.range 48).filter (fun l => !isQsaReport l)).length = 36 := by decide

/-- The q/gate split takes the first `head_dim` of each `2*head_dim` block: source row `h` starts at `2*h*hd`. -/
def qSrc (h hd : Nat) : Nat := h * (2 * hd)
theorem q_split_disjoint (h hd : Nat) : qSrc h hd + hd ≤ qSrc (h + 1) hd := by
  unfold qSrc; rw [Nat.add_mul, Nat.one_mul]; omega

-- § embedding row and head

/-- `embed_row`: the token must be a row of the table. -/
def tokenOk (token ne1 : Nat) : Bool := decide (token < ne1)
theorem embed_token_range (t n : Nat) (h : tokenOk t n = true) : t < n := by simpa [tokenOk] using h

/-- Row geometry: `ne0 / (8 / code_bits)` code bytes and `ne0 / group` groups per row. -/
def rowCodes (ne0 bits : Nat) : Nat := ne0 / (8 / bits)

/-- A 2-bit 2560-wide row is 640 code bytes; a 4-bit one 1280; an 8-bit one 2560. -/
theorem row_codes_vals : rowCodes 2560 2 = 640 ∧ rowCodes 2560 4 = 1280 ∧ rowCodes 2560 8 = 2560 := by decide

/-- The gathered row starts at `token * row_codes`, inside the code plane of `rows * row_codes` bytes. -/
theorem row_in_plane (t rows rc : Nat) (h : t < rows) : t * rc + rc ≤ rows * rc := by
  have : (t + 1) * rc ≤ rows * rc := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; exact this

/-- `lm_head` requires `n_embd` to be whole Q8_K blocks. -/
theorem head_width_ok : 2560 % 256 = 0 := rfl

-- § C1 dump and stage timer

def dumpStride (n hc nh hd nkv : Nat) : Nat := 2 * n + 2 * hc + nh * hd + 5 * (nkv * hd) + 8

/-- The last region of the dump (the post-RoPE kcur at `base + 2*nvk`, `nvk` long) ends exactly at the stride. -/
theorem dump_last_fits (n hc nh hd nkv : Nat) :
    (2 * n + 2 * hc + nh * hd + 2 * (nkv * hd) + 8) + 2 * (nkv * hd) + nkv * hd = dumpStride n hc nh hd nkv := by
  unfold dumpStride; omega

/-- Layer `l`'s dump slice begins at `l * stride`: slices of distinct layers are disjoint. -/
theorem dump_layers_disjoint (l s : Nat) : l * s + s ≤ (l + 1) * s := by rw [Nat.succ_mul]; exact Nat.le_refl _

def STAGE_SLOTS : Nat := 20
/-- The timer records only for layers below 64 and slots below 20. -/
def timed (layer slot : Nat) : Bool := decide (layer < 64) && decide (slot < STAGE_SLOTS)
theorem timer_bounds (l s : Nat) (h : timed l s = true) : l < 64 ∧ s < 20 := by
  simp [timed, STAGE_SLOTS] at h; exact h

/-- A stage's share is its time over the sum of stages (guarded when the sum is 0). -/
def share (t sum : Nat) : Nat × Nat := if sum > 0 then (100 * t, sum) else (0, 1)
theorem share_guard (t : Nat) : share t 0 = (0, 1) := rfl

end Strata.Layer

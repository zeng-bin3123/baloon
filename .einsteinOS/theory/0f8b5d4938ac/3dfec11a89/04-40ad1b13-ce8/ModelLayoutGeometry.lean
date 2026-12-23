/-!
# MODULE: model_layout_geometry
SOURCES: include/strata/core/layout.hpp
The model geometry every kernel contract depends on, the QSA/GDN layer split derived from
`qsa_interval`, per-layer tensor names `blk.<layer>.<suffix>`, and the load-time shape check that reports the
first mismatch by name, found shape and required shape.

## Source semantics
* Defaults: `n_embd 2560, n_layers 48, qsa_interval 4`; GDN `S 128, k-heads 16, v-heads 48, d_conv 4,
  conv_channels 10240 = 2*128*16 + 128*48, value_dim 6144 = 128*48`; QSA `24 heads, 2 kv heads, head_dim 256,
  indexer 4 query heads of key dim 128`; GR `hc 4, hc_lr 320`; MoE `512 experts, n_ff 640`.
* `hc_dim = hc * n_embd`; `n_qsa_layers = n_layers / qsa_interval`; `n_gdn_layers = n_layers - n_qsa_layers`.
* `is_qsa_layer(l) ⇔ l % qsa_interval = qsa_interval - 1`, i.e. layers 3, 7, …, 47.
* The indexer caches ONE shared key head of 128; sizing it from the 4 query heads overstates it 4×.
* `LayerView::get(suffix)` looks up `blk.<layer>.<suffix>`; a GDN layer has no `attn_q` and a QSA layer has no
  `attn_qkv`; `check_layer` returns the first mismatch; `check_all` additionally requires exactly 12 QSA layers.

## Form template identifiers
ModelGeometry → ModelGeometry, hc_dim → hcDim, n_qsa_layers → nQsa, n_gdn_layers → nGdn,
is_qsa_layer → isQsa, LayerView::name → tensorName, check_layer → firstMismatch, check_all → checkAll,
per-type tensor sets → tensorsFor
-/

namespace Strata.ModelLayoutGeometry

-- § the geometry

/-- The model geometry with the header's defaults. -/
structure ModelGeometry where
  nEmbd : Nat := 2560
  nLayers : Nat := 48
  qsaInterval : Nat := 4
  ssmStateSize : Nat := 128
  ssmKHeads : Nat := 16
  ssmVHeads : Nat := 48
  ssmDConv : Nat := 4
  ssmConvChannels : Nat := 10240
  ssmValueDim : Nat := 6144
  nHead : Nat := 24
  nHeadKv : Nat := 2
  headDim : Nat := 256
  idxQHeads : Nat := 4
  idxKeyDim : Nat := 128
  hc : Nat := 4
  hcLr : Nat := 320
  nExpert : Nat := 512
  nFf : Nat := 640

/-- The default geometry. -/
def g0 : ModelGeometry := {}

/-- `hc_dim = hc * n_embd`. -/
def hcDim (g : ModelGeometry) : Nat := g.hc * g.nEmbd

/-- `n_qsa_layers = n_layers / qsa_interval`. -/
def nQsa (g : ModelGeometry) : Nat := g.nLayers / g.qsaInterval

/-- `n_gdn_layers = n_layers - n_qsa_layers`. -/
def nGdn (g : ModelGeometry) : Nat := g.nLayers - nQsa g

/-- `hc_dim` is 10,240 for this model. -/
theorem hcDim_default : hcDim g0 = 10240 := rfl

/-- 12 QSA layers. -/
theorem nQsa_default : nQsa g0 = 12 := rfl

/-- 36 GDN layers. -/
theorem nGdn_default : nGdn g0 = 36 := rfl

/-- The two kinds always account for every layer. -/
theorem qsa_plus_gdn (g : ModelGeometry) : nQsa g + nGdn g = g.nLayers := by
  unfold nGdn nQsa
  have := Nat.div_le_self g.nLayers g.qsaInterval
  omega

/-- `conv_channels` is `2*S*k_heads + S*v_heads`. -/
theorem conv_channels_derived : g0.ssmConvChannels = 2 * g0.ssmStateSize * g0.ssmKHeads + g0.ssmStateSize * g0.ssmVHeads :=
  rfl

/-- `value_dim` is `S * v_heads`. -/
theorem value_dim_derived : g0.ssmValueDim = g0.ssmStateSize * g0.ssmVHeads := rfl

/-- The GDN conv history holds `d_conv - 1 = 3` rows. -/
theorem conv_history_rows : g0.ssmDConv - 1 = 3 := rfl

/-- Each kv head serves 12 query heads (GQA 24 : 2). -/
theorem gqa_ratio : g0.nHead / g0.nHeadKv = 12 ∧ g0.nHead % g0.nHeadKv = 0 := ⟨rfl, rfl⟩

/-- The expert width matches the CPU kernel's `FF` and the expert count its `NE`. -/
theorem moe_matches_kernel : g0.nFf = 640 ∧ g0.nExpert = 512 := ⟨rfl, rfl⟩

-- § which layers are QSA

/-- `is_qsa_layer`. -/
def isQsa (g : ModelGeometry) (l : Nat) : Bool := l % g.qsaInterval == g.qsaInterval - 1

/-- With interval 4, a layer is QSA exactly when `l % 4 = 3`. -/
theorem isQsa_default (l : Nat) : isQsa g0 l = true ↔ l % 4 = 3 := by
  simp [isQsa, g0]

/-- The QSA layers are 3, 7, …, 47. -/
theorem qsa_layers : (List.range 48).filter (isQsa g0) = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47] := by
  decide

/-- The derived count agrees with the explicit list (one rule, not two lists). -/
theorem qsa_count_matches : ((List.range 48).filter (isQsa g0)).length = nQsa g0 := by decide

/-- Layer 0 (the first) and layer 1 (the PLE layer) are GDN; the last layer 47 is QSA. -/
theorem endpoints : isQsa g0 0 = false ∧ isQsa g0 1 = false ∧ isQsa g0 47 = true := by decide

-- § the indexer key store

/-- The cached indexer key is one shared head of `idx_key_dim` floats per cell. -/
def idxKeyFloats (g : ModelGeometry) : Nat := 1 * g.idxKeyDim

/-- Round 194's sizing used the query-head count instead. -/
def idxKeyFloatsWrong (g : ModelGeometry) : Nat := g.idxQHeads * g.idxKeyDim

/-- The wrong sizing is exactly 4× too big. -/
theorem idx_key_overstated : idxKeyFloatsWrong g0 = 4 * idxKeyFloats g0 := rfl

/-- …and the error tightens (never loosens) the budget, which is why it survived a round. -/
theorem idx_key_wrong_ge (g : ModelGeometry) (h : 1 ≤ g.idxQHeads) : idxKeyFloats g ≤ idxKeyFloatsWrong g := by
  unfold idxKeyFloats idxKeyFloatsWrong
  exact Nat.mul_le_mul_right _ h

-- § names

/-- `LayerView::name`: `blk.<layer>.<suffix>`. -/
def tensorName (layer : Nat) (suffix : String) : String := "blk." ++ toString layer ++ "." ++ suffix

/-- Layer 3's attention query weight. -/
theorem tensorName_example : tensorName 3 "attn_q.weight" = "blk.3.attn_q.weight" := by decide

/-- The tensors each layer type must have (a representative subset of the GDN and QSA sets). -/
def tensorsFor (qsa : Bool) : List String :=
  if qsa then ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"]
  else ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight"]

/-- A GDN layer has no `attn_q` (a null is information, not an error). -/
theorem gdn_no_attn_q : "attn_q.weight" ∉ tensorsFor false := by decide

/-- A QSA layer has no `attn_qkv`. -/
theorem qsa_no_attn_qkv : "attn_qkv.weight" ∉ tensorsFor true := by decide

-- § the shape check

/-- One requirement: a tensor name, the shape found, the shape a kernel requires. -/
structure ShapeReq where
  name : String
  found : Nat × Nat
  required : Nat × Nat

/-- `check_layer`: the first mismatch, or none. -/
def firstMismatch : List ShapeReq → Option ShapeReq
  | [] => none
  | r :: rs => if r.found = r.required then firstMismatch rs else some r

/-- When every shape matches, the check passes. -/
theorem all_match_passes (rs : List ShapeReq) (h : ∀ r ∈ rs, r.found = r.required) : firstMismatch rs = none := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [firstMismatch]
    rw [if_pos (h r (List.mem_cons_self _ _))]
    exact ih (fun r' hr' => h r' (List.mem_cons_of_mem _ hr'))

/-- A reported mismatch names a tensor whose found shape differs from the required one. -/
theorem mismatch_is_real (rs : List ShapeReq) (r : ShapeReq) (h : firstMismatch rs = some r) :
    r ∈ rs ∧ r.found ≠ r.required := by
  induction rs with
  | nil => simp [firstMismatch] at h
  | cons x rs ih =>
    simp only [firstMismatch] at h
    split at h
    · obtain ⟨h1, h2⟩ := ih h
      exact ⟨List.mem_cons_of_mem _ h1, h2⟩
    · rename_i hne
      cases h
      exact ⟨List.mem_cons_self _ _, hne⟩

/-- The FIRST mismatch is reported: a leading mismatch wins over later ones. -/
theorem first_reported (r : ShapeReq) (rs : List ShapeReq) (h : r.found ≠ r.required) :
    firstMismatch (r :: rs) = some r := by
  simp [firstMismatch, h]

/-- `check_all`'s cross-layer rule: exactly `nQsa` QSA layers at the derived indices. -/
def checkAll (g : ModelGeometry) (qsaFlags : List Bool) : Bool :=
  qsaFlags == (List.range g.nLayers).map (isQsa g)

/-- The flags of a correct pack pass. -/
theorem checkAll_correct : checkAll g0 ((List.range 48).map (isQsa g0)) = true := by decide

/-- A pack with a QSA layer at index 0 instead fails. -/
theorem checkAll_rejects_moved :
    checkAll g0 (true :: ((List.range 47).map (fun l => isQsa g0 (l + 1)))) = false := by decide

end Strata.ModelLayoutGeometry

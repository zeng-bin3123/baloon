/-!
# MODULE: layer_shape_checks
SOURCES: src/core/layout.cpp
Load-time shape and engine-form checks for every per-layer tensor, by layer family (GDN or QSA), plus the
whole-model check that the layer-type predicate and the pack agree on the 36 GDN / 12 QSA split.

## Source semantics
- Tensor names are `blk.<layer>.<suffix>`.
- A 2-D requirement names `(ne0, ne1)` with `ne0` the contiguous axis; QSA-only requirements are skipped on GDN
  layers and GDN-only requirements on QSA layers; a missing tensor or a wrong `ne0`/`ne1` fails the layer.
- A 1-D requirement names an element count AND an engine form: every 1-D tensor is F32 (4 B/elem) except
  `ffn_gate_inp_shexp`, which is BF16 (2 B/elem); a wrong form is refused with both byte counts named.
- The indexer's `q_proj` width is `idx_q_heads * idx_key_dim` while `k_proj` is `idx_key_dim`.
- `check_layer` refuses a layer outside `0..n_layers-1`; `check_all` checks every layer and then that the counted
  QSA/GDN split equals the geometry's.

## Form template identifiers
Want2 -> req2; Want1 -> req1; LayerView::name -> tensorName; check_one -> checkLayer; check_all -> checkAll;
is_qsa_layer -> isQsa; WeightKind::F32/Bf16InF32 -> Form.f32/Form.bf16
-/

namespace Strata.Layout

-- § names

/-- `blk.<layer>.<suffix>`. -/
def tensorName (layer : Nat) (suffix : String) : String := "blk." ++ toString layer ++ "." ++ suffix

/-- Every per-layer name is `"blk."` followed by the layer, a dot, and the suffix. -/
theorem name_prefix (l : Nat) (s : String) : ∃ rest, tensorName l s = "blk." ++ rest :=
  ⟨toString l ++ "." ++ s, by simp [tensorName, String.append_assoc]⟩

/-- The same suffix on two different layers gives the per-layer name with that layer's index. -/
theorem name_layer (l : Nat) (s : String) : tensorName l s = "blk." ++ toString l ++ "." ++ s := rfl

-- § geometry and families

structure Geo where
  nLayers : Nat
  interval : Nat
  nEmbd : Nat
  nExpert : Nat
  nFf : Nat
  hc : Nat
  hcLr : Nat
  convCh : Nat
  valueDim : Nat
  dConv : Nat
  vHeads : Nat
  stateSize : Nat
  nHead : Nat
  nHeadKv : Nat
  headDim : Nat
  idxQHeads : Nat
  idxKeyDim : Nat

def Geo.hcDim (g : Geo) : Nat := g.hc * g.nEmbd

/-- The layer-type predicate: QSA where the full-attention interval divides `l + 1`. -/
def isQsa (g : Geo) (l : Nat) : Bool := (l + 1) % g.interval == 0

/-- With interval 4, QSA layers are exactly those with `l % 4 = 3` (the stage report's rule). -/
theorem isQsa_mod4 (g : Geo) (h : g.interval = 4) (l : Nat) : isQsa g l = (l % 4 == 3) := by
  unfold isQsa; rw [h]
  cases h1 : (l + 1) % 4 == 0 <;> cases h2 : l % 4 == 3 <;> simp_all <;> omega

def countQsa (g : Geo) : Nat := ((List.range g.nLayers).filter (isQsa g)).length
def countGdn (g : Geo) : Nat := ((List.range g.nLayers).filter (fun l => !isQsa g l)).length

/-- Splitting a list by a predicate and its negation loses nothing. -/
theorem filter_split {α} (p : α → Bool) (xs : List α) :
    (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases hp : p x <;> simp [List.filter_cons, hp] <;> omega

/-- Every layer is exactly one of QSA or GDN: the two counts add up to the layer count. -/
theorem split_total (g : Geo) : countQsa g + countGdn g = g.nLayers := by
  unfold countQsa countGdn
  simpa using filter_split (isQsa g) (List.range g.nLayers)

/-- The 48-layer, interval-4 model splits into 12 QSA and 36 GDN layers. -/
theorem split_48 (g : Geo) (hl : g.nLayers = 48) (hi : g.interval = 4) : countQsa g = 12 ∧ countGdn g = 36 := by
  have e : isQsa g = fun l => (l + 1) % 4 == 0 := by funext l; simp [isQsa, hi]
  simp only [countQsa, countGdn, e, hl]; decide

-- § requirements

inductive Fam | all | gdnOnly | qsaOnly deriving DecidableEq, Inhabited

/-- A requirement applies to a layer unless its family excludes that layer's type. -/
def applies (f : Fam) (qsa : Bool) : Bool :=
  match f with
  | .all => true
  | .gdnOnly => !qsa
  | .qsaOnly => qsa

theorem qsa_only_skipped_on_gdn : applies .qsaOnly false = false := rfl
theorem gdn_only_skipped_on_qsa : applies .gdnOnly true = false := rfl
theorem all_always (q : Bool) : applies .all q = true := rfl

/-- A 2-D requirement: suffix id, `(ne0, ne1)`, family. -/
structure Req2 where
  ne0 : Nat
  ne1 : Nat
  fam : Fam
deriving Inhabited

/-- The 22 two-dimensional requirements, in source order (6 GR, 4 MoE, 6 GDN, 4 QSA, 2 indexer). -/
def req2 (g : Geo) : List Req2 :=
  [⟨g.hcDim, g.hcLr, .all⟩, ⟨g.hcLr, g.hcDim, .all⟩, ⟨g.hcDim, g.hc, .all⟩,
   ⟨g.hcDim, g.hcLr, .all⟩, ⟨g.hcLr, g.hcDim, .all⟩, ⟨g.hcDim, g.hc, .all⟩,
   ⟨g.nEmbd, g.nExpert, .all⟩, ⟨g.nEmbd, g.nFf, .all⟩, ⟨g.nEmbd, g.nFf, .all⟩, ⟨g.nFf, g.nEmbd, .all⟩,
   ⟨g.nEmbd, g.convCh, .gdnOnly⟩, ⟨g.nEmbd, g.valueDim, .gdnOnly⟩, ⟨g.valueDim, g.nEmbd, .gdnOnly⟩,
   ⟨g.dConv, g.convCh, .gdnOnly⟩, ⟨g.nEmbd, g.vHeads, .gdnOnly⟩, ⟨g.nEmbd, g.vHeads, .gdnOnly⟩,
   ⟨g.nEmbd, 2 * g.nHead * g.headDim, .qsaOnly⟩, ⟨g.nEmbd, g.nHeadKv * g.headDim, .qsaOnly⟩,
   ⟨g.nEmbd, g.nHeadKv * g.headDim, .qsaOnly⟩, ⟨g.nHead * g.headDim, g.nEmbd, .qsaOnly⟩,
   ⟨g.nEmbd, g.idxQHeads * g.idxKeyDim, .qsaOnly⟩, ⟨g.nEmbd, g.idxKeyDim, .qsaOnly⟩]

theorem req2_count (g : Geo) : (req2 g).length = 22 := rfl

/-- A GDN layer is checked against 16 two-dimensional tensors and a QSA layer against 16. -/
theorem req2_per_family (g : Geo) :
    ((req2 g).filter (fun r => applies r.fam false)).length = 16 ∧
    ((req2 g).filter (fun r => applies r.fam true)).length = 16 := by
  simp [req2, applies]

/-- The indexer's query projection is `idx_q_heads` times wider than its key projection. -/
theorem indexer_widths (g : Geo) :
    ((req2 g)[20]!).ne1 = g.idxQHeads * ((req2 g)[21]!).ne1 := rfl

/-- A tensor's observed shape matches a requirement iff both axes match. -/
def shapeOk (r : Req2) (ne0 ne1 : Nat) : Bool := ne0 == r.ne0 && ne1 == r.ne1

theorem shape_ne0_first (r : Req2) (a b : Nat) (h : a ≠ r.ne0) : shapeOk r a b = false := by
  simp [shapeOk, h]

/-- A transposed tensor is refused whenever the two axes differ. -/
theorem shape_transposed (r : Req2) (h : r.ne0 ≠ r.ne1) : shapeOk r r.ne1 r.ne0 = false := by
  simp [shapeOk]; intro h1; exact absurd h1.symm h

-- § engine forms

inductive Form | f32 | bf16 deriving DecidableEq

/-- Bytes per element of an engine form. -/
def bpe : Form → Nat | .f32 => 4 | .bf16 => 2

/-- The bytes a consumer expects to read for `n` elements in form `f`. -/
def wantBytes (n : Nat) (f : Form) : Nat := n * bpe f

/-- The 10 one-dimensional requirements: every form is F32 except the shared expert's scalar gate. -/
def req1Forms : List Form := [.f32, .f32, .bf16, .f32, .f32, .f32, .f32, .f32, .f32, .f32]

theorem req1_count : req1Forms.length = 10 := rfl
theorem req1_one_bf16 : (req1Forms.filter (· == .bf16)).length = 1 := by decide

/-- Reading a BF16 tensor as F32 asks for twice the bytes it holds: walking off its end. -/
theorem misread_doubles (n : Nat) : wantBytes n .f32 = 2 * wantBytes n .bf16 := by
  simp [wantBytes, bpe]; omega

/-- The 2560-element shared gate holds 5120 bytes in its real form. -/
theorem shexp_gate_bytes : wantBytes 2560 .bf16 = 5120 := rfl

/-- A 1-D check passes iff the element count and the form both match. -/
def check1 (wantN : Nat) (wantF : Form) (gotN : Nat) (gotF : Form) : Bool := gotN == wantN && gotF == wantF

theorem check1_form (n : Nat) (f g : Form) (h : f ≠ g) : check1 n f n g = false := by
  simp [check1]; intro e; exact h e.symm

-- § layer and model checks

/-- `check_layer` refuses a layer index outside the model. -/
def layerInRange (g : Geo) (l : Nat) : Bool := decide (l < g.nLayers)
theorem check_layer_oob (g : Geo) (l : Nat) (h : g.nLayers ≤ l) : layerInRange g l = false := by
  simp [layerInRange]; omega

/-- `check_all`: every layer passes AND the counted split equals the geometry's split. -/
def checkAll (perLayer : List Bool) (nQsa nGdn wantQsa wantGdn : Nat) : Bool :=
  perLayer.all id && nQsa == wantQsa && nGdn == wantGdn

/-- A single failing layer fails the whole model. -/
theorem check_all_layer_fail (ps : List Bool) (a b c d : Nat) (h : false ∈ ps) : checkAll ps a b c d = false := by
  simp [checkAll]; intro h1; exact absurd h h1

/-- A passing model has the geometry's exact QSA and GDN counts. -/
theorem check_all_split (ps : List Bool) (a b c d : Nat) (h : checkAll ps a b c d = true) : a = c ∧ b = d := by
  simp [checkAll] at h; exact ⟨h.1.2, h.2⟩

end Strata.Layout

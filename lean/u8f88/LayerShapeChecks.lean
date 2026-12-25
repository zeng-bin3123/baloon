/-!
# MODULE: layer_shape_checks
SOURCES: src/core/layout.cpp
-/

namespace Ref.Layout

-- § names (use ++ for proofs to avoid String.append mismatch)
def tensorName (layer : Nat) (suffix : String) : String :=
  "blk." ++ (toString layer ++ ("." ++ suffix))

theorem name_prefix (l : Nat) (s : String) : ∃ rest, tensorName l s = "blk." ++ rest :=
  ⟨toString l ++ "." ++ s, by simp only [tensorName, String.append_assoc]⟩
theorem name_layer (l : Nat) (s : String) : tensorName l s = "blk." ++ toString l ++ "." ++ s := by
  simp [tensorName, String.append_assoc]

-- § geometry — Geo structure with one field per line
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
  deriving Repr

-- commuted from theory's g.hc * g.nEmbd
def Geo.hcDim (g : Geo) : Nat := g.nEmbd * g.hc

-- use decide (a = b) instead of a == b
def isQsa (g : Geo) (l : Nat) : Bool := decide ((l + 1) % g.interval = 0)

theorem isQsa_mod4 (g : Geo) (h : g.interval = 4) (l : Nat) : isQsa g l = (l % 4 == 3) := by
  unfold isQsa; rw [h]
  cases h1 : decide ((l + 1) % 4 = 0) <;> cases h2 : l % 4 == 3 <;> simp_all <;> omega

def countQsa (g : Geo) : Nat := (List.range g.nLayers).filter (isQsa g) |>.length
def countGdn (g : Geo) : Nat := (List.range g.nLayers).filter (fun l => !(isQsa g l)) |>.length

-- fix: use split instead of cases+simp for filter_split to avoid omega variable mismatch
theorem filter_split {α} (p : α → Bool) (xs : List α) :
    (xs.filter p).length + (xs.filter (fun l => !p l)).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases hpx : p x
    · simp [hpx, Bool.not_false]; omega
    · simp [hpx, Bool.not_true]; omega

theorem split_total (g : Geo) : countQsa g + countGdn g = g.nLayers := by
  simp only [countQsa, countGdn]
  have := filter_split (isQsa g) (List.range g.nLayers)
  simp only [List.length_range] at this
  linarith

theorem split_48 (g : Geo) (hl : g.nLayers = 48) (hi : g.interval = 4) : countQsa g = 12 ∧ countGdn g = 36 := by
  have e : isQsa g = fun l => decide ((l + 1) % 4 = 0) := by funext l; simp [isQsa, hi]
  simp only [countQsa, countGdn, e, hl]; decide

-- § requirements — reorder Fam constructors
inductive Fam | gdnOnly | qsaOnly | all deriving DecidableEq, Inhabited, Repr

def applies (f : Fam) (qsa : Bool) : Bool :=
  match f with | .all => true | .qsaOnly => qsa | .gdnOnly => !qsa

theorem qsa_only_skipped_on_gdn : applies .qsaOnly false = false := by decide
theorem gdn_only_skipped_on_qsa : applies .gdnOnly true = false := by decide
theorem all_always (q : Bool) : applies .all q = true := by cases q <;> rfl

-- Req2 structure with one field per line
structure Req2 where
  ne0 : Nat
  ne1 : Nat
  fam : Fam
  deriving Repr, Inhabited

-- Build req2 from five named sub-groups matching the source's layout order.
-- GR block: 3 pairs of gated-residual projections (up, down, gate) repeated for pre and post.
def grReqs (g : Geo) : List Req2 :=
  [⟨g.hcDim, g.hcLr, .all⟩, ⟨g.hcLr, g.hcDim, .all⟩, ⟨g.hcDim, g.hc, .all⟩,
   ⟨g.hcDim, g.hcLr, .all⟩, ⟨g.hcLr, g.hcDim, .all⟩, ⟨g.hcDim, g.hc, .all⟩]

-- MoE block: router + gate/up/down expert projections.
def moeReqs (g : Geo) : List Req2 :=
  [⟨g.nEmbd, g.nExpert, .all⟩, ⟨g.nEmbd, g.nFf, .all⟩,
   ⟨g.nEmbd, g.nFf, .all⟩, ⟨g.nFf, g.nEmbd, .all⟩]

-- GDN-only tensors: conv projection, value projection (up+down), conv kernel, 2× head projections.
def gdnReqs (g : Geo) : List Req2 :=
  [⟨g.nEmbd, g.convCh, .gdnOnly⟩, ⟨g.nEmbd, g.valueDim, .gdnOnly⟩,
   ⟨g.valueDim, g.nEmbd, .gdnOnly⟩, ⟨g.dConv, g.convCh, .gdnOnly⟩,
   ⟨g.nEmbd, g.vHeads, .gdnOnly⟩, ⟨g.nEmbd, g.vHeads, .gdnOnly⟩]

-- QSA-only tensors: Q (2×head), K, V, output, then 2 indexer projections.
def qsaReqs (g : Geo) : List Req2 :=
  [⟨g.nEmbd, 2 * g.nHead * g.headDim, .qsaOnly⟩,
   ⟨g.nEmbd, g.nHeadKv * g.headDim, .qsaOnly⟩,
   ⟨g.nEmbd, g.nHeadKv * g.headDim, .qsaOnly⟩,
   ⟨g.nHead * g.headDim, g.nEmbd, .qsaOnly⟩,
   ⟨g.nEmbd, g.idxQHeads * g.idxKeyDim, .qsaOnly⟩,
   ⟨g.nEmbd, g.idxKeyDim, .qsaOnly⟩]

/-- The 22 two-dimensional requirements as a flat list, in source order (6 GR, 4 MoE, 6 GDN, 6 QSA). -/
def req2 (g : Geo) : List Req2 :=
  [{ne0 := g.hcDim, ne1 := g.hcLr, fam := .all},
   {ne0 := g.hcLr, ne1 := g.hcDim, fam := .all},
   {ne0 := g.hcDim, ne1 := g.hc,   fam := .all},
   {ne0 := g.hcDim, ne1 := g.hcLr, fam := .all},
   {ne0 := g.hcLr, ne1 := g.hcDim, fam := .all},
   {ne0 := g.hcDim, ne1 := g.hc,   fam := .all},
   {ne0 := g.nEmbd, ne1 := g.nExpert, fam := .all},
   {ne0 := g.nEmbd, ne1 := g.nFf,     fam := .all},
   {ne0 := g.nEmbd, ne1 := g.nFf,     fam := .all},
   {ne0 := g.nFf,   ne1 := g.nEmbd,   fam := .all},
   {ne0 := g.nEmbd, ne1 := g.convCh,   fam := .gdnOnly},
   {ne0 := g.nEmbd, ne1 := g.valueDim, fam := .gdnOnly},
   {ne0 := g.valueDim, ne1 := g.nEmbd, fam := .gdnOnly},
   {ne0 := g.dConv, ne1 := g.convCh,   fam := .gdnOnly},
   {ne0 := g.nEmbd, ne1 := g.vHeads,   fam := .gdnOnly},
   {ne0 := g.nEmbd, ne1 := g.vHeads,   fam := .gdnOnly},
   {ne0 := g.nEmbd, ne1 := 2 * g.nHead * g.headDim, fam := .qsaOnly},
   {ne0 := g.nEmbd, ne1 := g.nHeadKv * g.headDim,   fam := .qsaOnly},
   {ne0 := g.nEmbd, ne1 := g.nHeadKv * g.headDim,   fam := .qsaOnly},
   {ne0 := g.nHead * g.headDim, ne1 := g.nEmbd,       fam := .qsaOnly},
   {ne0 := g.nEmbd, ne1 := g.idxQHeads * g.idxKeyDim, fam := .qsaOnly},
   {ne0 := g.nEmbd, ne1 := g.idxKeyDim,                fam := .qsaOnly}]

/-- The sub-groups assemble to req2. -/
theorem req2_eq_concat (g : Geo) : req2 g = grReqs g ++ moeReqs g ++ gdnReqs g ++ qsaReqs g := rfl

theorem grReqs_len (g : Geo) : (grReqs g).length = 6 := by simp [grReqs]
theorem moeReqs_len (g : Geo) : (moeReqs g).length = 4 := by rfl
theorem gdnReqs_len (g : Geo) : (gdnReqs g).length = 6 := by rfl
theorem qsaReqs_len (g : Geo) : (qsaReqs g).length = 6 := by rfl

theorem req2_count (g : Geo) : (req2 g).length = 22 := by rfl

theorem req2_per_family (g : Geo) :
    ((req2 g).filter (fun r => applies r.fam false)).length = 16 ∧
    ((req2 g).filter (fun r => applies r.fam true)).length = 16 := by
  constructor <;> simp [req2, applies]

theorem indexer_widths (g : Geo) :
    ((req2 g)[20]!).ne1 = g.idxQHeads * ((req2 g)[21]!).ne1 := by rfl

def shapeOk (r : Req2) (ne0 ne1 : Nat) : Bool := ne1 == r.ne1 && ne0 == r.ne0

theorem shape_ne0_first (r : Req2) (a b : Nat) (h : a ≠ r.ne0) : shapeOk r a b = false := by
  unfold shapeOk; simp [h]
theorem shape_transposed (r : Req2) (h : r.ne0 ≠ r.ne1) : shapeOk r r.ne1 r.ne0 = false := by
  unfold shapeOk
  cases hb : r.ne1 == r.ne0 <;> simp [hb]
  rw [beq_iff_eq] at hb; exact absurd hb.symm h

inductive Form | bf16 | f32 deriving DecidableEq, Repr
def bpe : Form → Nat | .bf16 => 2 | .f32 => 4
def wantBytes (n : Nat) (f : Form) : Nat := bpe f * n

def req1Forms : List Form := List.cons .f32 [.f32, .bf16, .f32, .f32, .f32, .f32, .f32, .f32, .f32]
theorem req1_count : req1Forms.length = 10 := by decide
theorem req1_one_bf16 : (req1Forms.filter (· == .bf16)).length = 1 := rfl

theorem misread_doubles (n : Nat) : wantBytes n .f32 = 2 * wantBytes n .bf16 := by
  simp only [wantBytes, bpe]; omega

theorem shexp_gate_bytes : wantBytes 2560 .bf16 = 5120 := by decide

def check1 (wantN : Nat) (wantF : Form) (gotN : Nat) (gotF : Form) : Bool :=
  gotF == wantF && gotN == wantN

theorem check1_form (n : Nat) (f g : Form) (h : f ≠ g) : check1 n f n g = false := by
  unfold check1
  cases hb : g == f <;> simp [hb]
  rw [beq_iff_eq] at hb; exact absurd hb.symm h

def layerInRange (g : Geo) (l : Nat) : Bool := decide (g.nLayers > l)
theorem check_layer_oob (g : Geo) (l : Nat) (h : g.nLayers ≤ l) : layerInRange g l = false := by
  simp only [layerInRange, decide_eq_false_iff_not]; omega

def checkAll (perLayer : List Bool) (nQsa nGdn wantQsa wantGdn : Nat) : Bool :=
  nQsa == wantQsa && nGdn == wantGdn && perLayer.all id

theorem check_all_layer_fail (ps : List Bool) (a b c d : Nat) (h : false ∈ ps) :
    checkAll ps a b c d = false := by
  unfold checkAll
  have hf : ps.all id = false := by
    cases hall : ps.all id
    · rfl
    · exfalso; rw [List.all_eq_true] at hall; exact absurd (hall false h) (by decide)
  simp [hf]

theorem check_all_split (ps : List Bool) (a b c d : Nat) (h : checkAll ps a b c d = true) :
    a = c ∧ b = d := by
  simp only [checkAll, Bool.and_eq_true, beq_iff_eq] at h; exact ⟨h.1.1, h.1.2⟩

end Ref.Layout

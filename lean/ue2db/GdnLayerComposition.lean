/-! GDN layer composition: arena carving, planes, dispatch, stages, dump. -/
namespace Ref.Layer

def align16 (n : Nat) : Nat :=
  let q := (n + 15) / 16
  q * 16

theorem align16_ge (n : Nat) : n ≤ align16 n := by
  simp only [align16]; omega
theorem align16_mod (n : Nat) : align16 n % 16 = 0 := by
  simp only [align16]; omega
theorem align16_lt (n : Nat) : align16 n < n + 16 := by
  simp only [align16]; omega
theorem align16_of_aligned (n : Nat) (h : n % 16 = 0) : align16 n = n := by
  simp only [align16]
  have h1 : n = n / 16 * 16 := by omega
  omega

def q8kBytes (n : Nat) : Nat :=
  let nblocks := n / 256
  nblocks * 292

theorem q8kBytes_blocks (m : Nat) : q8kBytes (256 * m) = 292 * m := by
  simp only [q8kBytes]; omega

def carveTotal : List Nat → Nat
  | [] => 0
  | p :: rest => align16 p + carveTotal rest

def carveOffsets : Nat → List Nat → List Nat
  | _, [] => []
  | b, p :: rest => b :: carveOffsets (b + align16 p) rest

theorem carveOffsets_length (base : Nat) (ps : List Nat) :
    (carveOffsets base ps).length = ps.length := by
  induction ps generalizing base with
  | nil => rfl
  | cons p ps ih =>
    simp only [carveOffsets, List.length_cons]
    exact congrArg (· + 1) (ih _)

theorem carveOffsets_aligned (base : Nat) (ps : List Nat) (hb : base % 16 = 0) :
    ∀ o ∈ carveOffsets base ps, o % 16 = 0 := by
  induction ps generalizing base with
  | nil => intro o h; simp [carveOffsets] at h
  | cons p ps ih =>
    intro o ho; simp only [carveOffsets, List.mem_cons] at ho
    rcases ho with rfl | ho
    · exact hb
    · exact ih _ (by have := align16_mod p; omega) o ho

theorem carveOffsets_ge (base : Nat) (ps : List Nat) :
    ∀ o ∈ carveOffsets base ps, base ≤ o := by
  induction ps generalizing base with
  | nil => intro o h; simp [carveOffsets] at h
  | cons p ps ih =>
    intro o ho; simp only [carveOffsets, List.mem_cons] at ho
    rcases ho with rfl | ho
    · omega
    · have := ih _ o ho; have := align16_ge p; omega

theorem carve_fits (base : Nat) (ps : List Nat) :
    ∀ x ∈ (carveOffsets base ps).zip ps, x.1 + x.2 ≤ base + carveTotal ps := by
  induction ps generalizing base with
  | nil => intro x h; simp [carveOffsets] at h
  | cons p ps ih =>
    intro x hx; simp only [carveOffsets, List.zip_cons_cons, List.mem_cons] at hx
    rcases hx with rfl | hx
    · simp only [carveTotal]; have := align16_ge p; omega
    · have := ih _ x hx; simp only [carveTotal]; omega

theorem carve_disjoint (base : Nat) (ps : List Nat) :
    List.Pairwise (fun a b : Nat × Nat => a.1 + a.2 ≤ b.1) ((carveOffsets base ps).zip ps) := by
  induction ps generalizing base with
  | nil => exact List.Pairwise.nil
  | cons p ps ih =>
    simp only [carveOffsets, List.zip_cons_cons, List.pairwise_cons]
    refine ⟨?_, ih _⟩
    intro b hb
    have hmem : b.1 ∈ carveOffsets (base + align16 p) ps := (List.of_mem_zip hb).1
    have h1 := carveOffsets_ge _ ps b.1 hmem
    have h2 := align16_ge p; omega

structure Geometry where
  nEmbd : Nat := 0
  convChannels : Nat := 0
  valueDim : Nat := 0
  vHeads : Nat := 0
  stateSize : Nat := 0
  dConv : Nat := 0

def gdnParts (g : Geometry) : List Nat :=
  let e := g.nEmbd; let cc := g.convChannels; let vd := g.valueDim
  let vh := g.vHeads; let ss := g.stateSize; let dc := g.dConv
  [q8kBytes e, e / 32 * 34, e * 2, cc * 4, cc * 4, cc * 4, vh * 4, vh * 4, vh * 4,
   vh * ss * 4, vd * 4, vd * 4, q8kBytes vd, vd / 32 * 34, ss * vh * ss * 4, cc * (dc - 1) * 4]

theorem gdnParts_length (g : Geometry) : (carveOffsets 0 (gdnParts g)).length = 16 := by
  simp only [carveOffsets_length, gdnParts]; rfl

theorem gdn_layout_sound (g : Geometry) :
    (∀ o ∈ carveOffsets 0 (gdnParts g), o % 16 = 0) ∧
    (∀ x ∈ (carveOffsets 0 (gdnParts g)).zip (gdnParts g), x.1 + x.2 ≤ carveTotal (gdnParts g)) ∧
    List.Pairwise (fun a b : Nat × Nat => a.1 + a.2 ≤ b.1)
      ((carveOffsets 0 (gdnParts g)).zip (gdnParts g)) :=
  ⟨carveOffsets_aligned 0 _ (by decide),
   fun x hx => by have := carve_fits 0 (gdnParts g) x hx; omega,
   carve_disjoint 0 _⟩

structure WeightRef where
  codeBits : Nat := 0
  codesBytes : Nat := 0
  scalesBytes : Nat := 0
  offsetBytes : Nat := 0
  bytes : Nat := 0
  hasOffset : Bool := false
  groupElems : Nat := 0
  codeBias : Int := 0
  wantsQ8k : Bool := false
  native : Bool := false

def PlanesOk (w : WeightRef) : Prop :=
  (w.codeBits = 2 ∨ w.codeBits = 4 ∨ w.codeBits = 8) ∧
  w.codesBytes > 0 ∧ w.scalesBytes > 0 ∧
  w.codesBytes + w.scalesBytes + w.offsetBytes = w.bytes ∧
  (w.hasOffset = true ↔ w.offsetBytes ≠ 0)

def scalesAt (w : WeightRef) : Nat := 0 + w.codesBytes
def offsetAt (w : WeightRef) : Nat := w.scalesBytes + w.codesBytes

theorem planes_partition (w : WeightRef) (h : PlanesOk w) :
    w.codesBytes ≤ scalesAt w ∧ scalesAt w + w.scalesBytes = offsetAt w ∧
    offsetAt w + w.offsetBytes = w.bytes := by
  obtain ⟨_, _, _, hsum, _⟩ := h; simp only [scalesAt, offsetAt]; omega

/-- `has_offset = false` exactly when the offset plane is empty (`offset_bytes = 0`). -/
theorem planes_no_offset (w : WeightRef) (h : PlanesOk w) :
    w.hasOffset = false ↔ w.offsetBytes = 0 := by
  obtain ⟨_, _, _, _, hiff⟩ := h
  constructor
  · intro hf
    apply Decidable.byContradiction
    intro hne
    have h1 := hiff.mpr hne
    rw [hf] at h1
    exact Bool.false_ne_true h1
  · intro hz
    cases hb : w.hasOffset with
    | false => rfl
    | true => exact absurd hz (hiff.mp hb)

theorem fp16_rederived_rejected (codes s off bytes : Nat) (hs : s ≠ 0)
    (hreal : codes + s + off = bytes) : codes + 2 * s + off ≠ bytes := by
  intro h; omega

inductive Act where
  | native
  | q8_0
  | q8k
  deriving DecidableEq, Repr, Inhabited

def chooseAct (w : WeightRef) : Act :=
  if w.native = true then Act.native
  else if w.codeBits = 2 then Act.q8_0
  else if w.wantsQ8k = true then Act.q8k
  else Act.q8_0

theorem s2_never_q8k (w : WeightRef) (h : w.codeBits = 2) : chooseAct w ≠ .q8k := by
  simp only [chooseAct, h]; split <;> simp

theorem legacy_gets_q8_0 (w : WeightRef) (hn : w.native = false) (hk : w.wantsQ8k = false) :
    chooseAct w = .q8_0 := by
  simp only [chooseAct, hn, hk]; simp

theorem kquant_gets_q8k (w : WeightRef) (hn : w.native = false) (h2 : w.codeBits ≠ 2)
    (hk : w.wantsQ8k = true) : chooseAct w = .q8k := by
  simp only [chooseAct, hn, h2, hk]; simp

theorem native_iff (w : WeightRef) : chooseAct w = .native ↔ w.native = true := by
  simp only [chooseAct]
  cases w.native <;> simp <;> (try split) <;> (try split) <;> simp

def s2Accept (w : WeightRef) : Prop :=
  w.hasOffset = false ∧ w.groupElems = 64 ∧ w.codeBias = (-1 : Int)

theorem codeBits_insufficient (w : WeightRef) (hn : w.native = false) (h2 : w.codeBits = 8) :
    chooseAct { w with wantsQ8k := true } ≠ chooseAct { w with wantsQ8k := false } := by
  have h1 : chooseAct { w with wantsQ8k := true } = .q8k := by
    simp [chooseAct, hn, h2]
  have h3 : chooseAct { w with wantsQ8k := false } = .q8_0 := by
    simp [chooseAct, hn, h2]
  rw [h1, h3]; decide

def runStage (pre half i : Nat) : Bool :=
  if 0 < pre then decide (i + 1 ≤ pre)
  else if i ≤ 2 then half == 0 || half == 1 else half == 0 || half == 2

theorem runStage_prefix (pre half i : Nat) (hp : 0 < pre) :
    runStage pre half i = true ↔ i < pre := by
  simp only [runStage, if_pos hp]
  constructor
  · intro h; have := of_decide_eq_true h; omega
  · intro h; apply decide_eq_true; omega

theorem runStage_all (i : Nat) : runStage 0 0 i = true := by
  unfold runStage; split <;> simp_all

theorem runStage_mixer (i : Nat) : runStage 0 1 i = true ↔ i ≤ 2 := by
  unfold runStage; split <;> simp_all <;> omega

theorem runStage_ffn (i : Nat) : runStage 0 2 i = true ↔ 3 ≤ i := by
  unfold runStage; split <;> simp_all <;> omega

/-- The two split halves cover each stage exactly once: each of the five stages runs in
exactly one of the two halves (`half = 1` for the mixer, `half = 2` for the FFN). -/
theorem halves_partition (i : Nat) (hi : i < 5) :
    (runStage 0 1 i = true ∨ runStage 0 2 i = true) ∧
    ¬(runStage 0 1 i = true ∧ runStage 0 2 i = true) := by
  constructor
  · rw [runStage_mixer, runStage_ffn]; omega
  · rw [runStage_mixer, runStage_ffn]; omega

def ropeRowOk (posBase pos maxCells : Int) : Prop :=
  posBase + pos < maxCells ∧ 0 ≤ posBase

theorem ropeRow_in_table (posBase pos maxCells : Int) (h : ropeRowOk posBase pos maxCells)
    (hp : 0 ≤ pos) : 0 ≤ posBase + pos ∧ posBase + pos < maxCells := by
  obtain ⟨h1, h2⟩ := h; omega

def dumpStride (n hc a nvk : Nat) : Nat := 8 + 5 * nvk + a + 2 * hc + 2 * n
def vsOff (n hc a nvk : Nat) : Nat := a + 2 * (n + hc + nvk)
def kpoolOff (n hc a nvk : Nat) : Nat := vsOff n hc a nvk + 8

theorem dump_slots_fit (n hc a nvk : Nat) :
    let s := dumpStride n hc a nvk
    let b := kpoolOff n hc a nvk
    let vs := vsOff n hc a nvk
    2 * n + 2 * hc ≤ s ∧ 2 * n + 2 * hc + a ≤ s ∧ 2 * n + 2 * hc + a + nvk ≤ s ∧
    vs + nvk / 2 + 8 ≤ s ∧ b + nvk / 2 + nvk / 2 ≤ s ∧ b + nvk + nvk ≤ s ∧ b + 2 * nvk + nvk ≤ s := by
  simp only [dumpStride, kpoolOff, vsOff]; omega

theorem kpool_dump_shadowed (n hc a nvk : Nat) :
    vsOff n hc a nvk ≤ kpoolOff n hc a nvk ∧
    kpoolOff n hc a nvk + nvk / 2 = vsOff n hc a nvk + nvk / 2 + 4 + 4 := by
  simp only [kpoolOff, vsOff]; omega

def doorbellBytes (nEmbd k : Nat) : Nat := nEmbd * 4 + 2 * (k * 4) + 4 + 4

theorem doorbellBytes_ge (nEmbd k : Nat) : nEmbd * 4 + 8 * k ≤ doorbellBytes nEmbd k := by
  simp only [doorbellBytes]; omega

def kOk (k : Int) : Prop := k ≤ 64 ∧ 1 ≤ k

theorem native_router_k (k : Int) (h : k = 10) : kOk k := by
  subst h; exact ⟨by omega, by omega⟩

end Ref.Layer

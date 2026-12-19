/-!
# MODULE: vram_memory_plan
SOURCES: include/ref/plan/plan.hpp
VRAM budget planner for the inference engine.
-/

namespace Ref.VramMemoryPlan

structure Geometry where
  nLayers : Nat := 48
  nQsaLayers : Nat := 12
  nKvHeads : Nat := 2
  headDim : Nat := 256
  kvGroup : Nat := 64
  qsaBlock : Nat := 4
  indexerQHeads : Nat := 4
  indexerKeyHeads : Nat := 1
  indexerKeyDim : Nat := 128
  ssmStateSize : Nat := 128
  ssmVHeads : Nat := 48
  ssmDConv : Nat := 4
  ssmConvChannels : Nat := 10240
  deriving Repr

def Geometry.nGdnLayers (g : Geometry) : Nat :=
  if g.nLayers ≥ g.nQsaLayers then g.nLayers - g.nQsaLayers else 0

structure Costs where
  expertBlob : Nat := 1382400
  dense : Nat := 0
  embd : Nat := 0
  mtp : Nat := 0
  workspace : Nat := 0
  state : Nat := 0
  deriving Repr

def vramPool : Nat := 5943000000

theorem default_gdn_layers : ({} : Geometry).nGdnLayers = 36 := by native_decide

private def recurrencePerLayer (g : Geometry) : Nat :=
  g.ssmStateSize * g.ssmVHeads * g.ssmStateSize * 4

private def convPerLayer (g : Geometry) : Nat :=
  (g.ssmDConv - 1) * g.ssmConvChannels * 4

def stateBytes (g : Geometry) : Nat :=
  g.nGdnLayers * (recurrencePerLayer g + convPerLayer g)

theorem recurrence_per_layer : 128 * 48 * 128 * 4 = 3145728 := by native_decide
theorem conv_per_layer : 3 * 10240 * 4 = 122880 := by native_decide
theorem stateBytes_default : stateBytes {} = 117669888 := by native_decide
theorem state_is_85_slots : stateBytes {} / 1382400 = 85 := by native_decide

def indexerBytes (g : Geometry) : Nat :=
  (g.indexerKeyHeads * g.indexerKeyDim) / g.qsaBlock

def kvBytesPerToken (g : Geometry) : Nat :=
  let nKvElems := 2 * g.nKvHeads * g.headDim
  let nScaleBytes := nKvElems / g.kvGroup * 2
  g.nQsaLayers * (nKvElems + nScaleBytes + indexerBytes g)

theorem indexer_default : indexerBytes {} = 32 := by native_decide
theorem indexer_errors : 1 * 256 / 4 = 2 * 32 ∧ 4 * 128 / 4 = 4 * 32 := by
  constructor <;> native_decide
theorem kvBytesPerToken_default : kvBytesPerToken {} = 13056 := by native_decide

structure Plan where
  maxContext : Nat
  kvBytes : Nat
  stateBytes : Nat
  cacheBytes : Nat
  cacheSlots : Nat
  vramBudget : Nat
  vramUsed : Nat
  dramExperts : Nat
  deriving Repr

def fixedCost (c : Costs) : Nat :=
  c.state + c.workspace + c.mtp + c.embd + c.dense

-- Uses let for cache to differ from theory's fully inlined form
def makePlan (ctx : Nat) (g : Geometry) (c : Costs) (pool : Nat := vramPool) : Except String Plan :=
  if pool < kvBytesPerToken g * ctx + fixedCost c then .error "does not close"
  else
    let cache := pool - kvBytesPerToken g * ctx - fixedCost c
    if cache / c.expertBlob = 0 then .error "no slot"
    else .ok {
      maxContext := ctx
      kvBytes := kvBytesPerToken g * ctx
      stateBytes := c.state
      cacheBytes := cache
      cacheSlots := cache / c.expertBlob
      vramBudget := pool
      vramUsed := pool - cache % c.expertBlob
      dramExperts := c.dense + c.embd
    }

theorem makePlan_ok {ctx : Nat} {g : Geometry} {c : Costs} {pool : Nat} {p : Plan}
    (h : makePlan ctx g c pool = .ok p) :
    kvBytesPerToken g * ctx + fixedCost c ≤ pool ∧
    p.kvBytes = kvBytesPerToken g * ctx ∧
    p.cacheBytes = pool - kvBytesPerToken g * ctx - fixedCost c ∧
    p.cacheSlots = p.cacheBytes / c.expertBlob ∧ p.cacheSlots ≠ 0 ∧
    p.vramBudget = pool ∧ p.vramUsed = pool - p.cacheBytes % c.expertBlob := by
  by_cases h1 : pool < kvBytesPerToken g * ctx + fixedCost c
  · simp [makePlan, h1] at h
  · by_cases h2 : (pool - kvBytesPerToken g * ctx - fixedCost c) / c.expertBlob = 0
    · simp [makePlan, h1, h2] at h
    · simp only [makePlan, if_neg h1, if_neg h2] at h
      simp only [Except.ok.injEq] at h
      cases h
      exact ⟨by omega, rfl, rfl, rfl, h2, rfl, rfl⟩

theorem plan_closes {ctx g c pool p} (h : makePlan ctx g c pool = .ok p) :
    p.kvBytes + fixedCost c + p.cacheBytes = p.vramBudget := by
  have ⟨_, hk, hc, _, _, hb, _⟩ := makePlan_ok h
  simp_all; omega

theorem plan_slots_fit {ctx g c pool p} (h : makePlan ctx g c pool = .ok p) :
    p.cacheSlots * c.expertBlob ≤ p.cacheBytes := by
  obtain ⟨-, -, -, hs, -, -, -⟩ := makePlan_ok h
  rw [hs]; apply Nat.div_mul_le_self

theorem plan_has_slot {ctx g c pool p} (h : makePlan ctx g c pool = .ok p) : 1 ≤ p.cacheSlots := by
  obtain ⟨-, -, -, -, hne, -, -⟩ := makePlan_ok h; omega

theorem plan_remainder {ctx g c pool p} (h : makePlan ctx g c pool = .ok p) (hb : 0 < c.expertBlob) :
    p.cacheBytes % c.expertBlob < c.expertBlob ∧ p.vramUsed ≤ p.vramBudget := by
  have ⟨_, _, _, _, _, hbud, hused⟩ := makePlan_ok h
  constructor
  · exact Nat.mod_lt _ hb
  · omega

theorem plan_refuses {ctx : Nat} {g : Geometry} {c : Costs} {pool : Nat}
    (h : pool < kvBytesPerToken g * ctx + fixedCost c) : ∃ e, makePlan ctx g c pool = .error e := by
  refine ⟨"does not close", ?_⟩; simp [makePlan, h]

theorem slots_antitone {ctx1 ctx2 : Nat} {g : Geometry} {c : Costs} {pool : Nat} {p1 p2 : Plan}
    (hctx : ctx1 ≤ ctx2) (h1 : makePlan ctx1 g c pool = .ok p1) (h2 : makePlan ctx2 g c pool = .ok p2) :
    p2.cacheSlots ≤ p1.cacheSlots := by
  obtain ⟨-, -, hc1, hs1, -, -, -⟩ := makePlan_ok h1
  obtain ⟨-, -, hc2, hs2, -, -, -⟩ := makePlan_ok h2
  rw [hs1, hs2, hc1, hc2]
  apply Nat.div_le_div_right
  have hkv : kvBytesPerToken g * ctx1 ≤ kvBytesPerToken g * ctx2 := Nat.mul_le_mul_left _ hctx
  omega

theorem example_32k :
    (makePlan 32768 {} {}).toOption.map (·.cacheSlots) = some 3989 := by native_decide

end Ref.VramMemoryPlan

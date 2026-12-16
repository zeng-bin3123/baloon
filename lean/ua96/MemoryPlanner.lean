/-!
Memory planner: GDN state sizing, KV budget, and expert-cache slot planning.
Covers plan.hpp make_plan logic and its DoesNotClose refusal path.
-/

namespace Ref.Plan

-- Model geometry

structure Geometry where
  nLayers : Nat
  nQsa : Nat
  nKvHeads : Nat
  headDim : Nat
  kvGroup : Nat
  qsaBlock : Nat
  idxKeyHeads : Nat
  idxKeyDim : Nat
  ssmState : Nat
  ssmVHeads : Nat
  ssmDConv : Nat
  ssmConvChannels : Nat

def defaultG : Geometry where
  nLayers := 48
  nQsa := 12
  nKvHeads := 2
  headDim := 256
  kvGroup := 64
  qsaBlock := 4
  idxKeyHeads := 1
  idxKeyDim := 128
  ssmState := 128
  ssmVHeads := 48
  ssmDConv := 4
  ssmConvChannels := 10240

def Geometry.nGdn (g : Geometry) : Nat := Nat.sub g.nLayers g.nQsa

def stateBytes (g : Geometry) : Nat :=
  g.nGdn * ((g.ssmState * g.ssmVHeads * g.ssmState) * 4 + (g.ssmDConv - 1) * g.ssmConvChannels * 4)

def kvBytesPerToken (g : Geometry) : Nat :=
  let kvElem := 2 * g.nKvHeads * g.headDim
  g.nQsa * ((kvElem + kvElem / g.kvGroup * 2) + g.idxKeyHeads * g.idxKeyDim / g.qsaBlock)

-- Concrete evaluations

theorem default_n_gdn : defaultG.nGdn = 36 := by decide

theorem default_state_bytes : stateBytes defaultG = 117669888 := by decide

theorem default_state_is_85_slots : stateBytes defaultG / 1382400 = 85 := by decide

theorem default_kv_per_token : kvBytesPerToken defaultG = 13056 := by decide

-- Plan results

structure Plan where
  kvBytes : Nat
  stateBytes : Nat
  cacheBytes : Nat
  cacheSlots : Nat
  vramUsed : Nat

def makePlan (ctx pool blob kvPerTok fixed state : Nat) : Option Plan :=
  let kv := kvPerTok * ctx
  if kv + fixed > pool then none
  else let cache := pool - kv - fixed
  if cache / blob = 0 then none
  else some { kvBytes := kv, stateBytes := state, cacheBytes := cache,
              cacheSlots := cache / blob, vramUsed := pool - cache % blob }

-- Plan validity

theorem makePlan_refuses_overflow (ctx pool blob kvPerTok fixed state : Nat)
    (h : kvPerTok * ctx + fixed > pool) : makePlan ctx pool blob kvPerTok fixed state = none := by
  simp only [makePlan, if_pos h]

theorem makePlan_refuses_no_slot (ctx pool blob kvPerTok fixed state : Nat)
    (h1 : ¬ kvPerTok * ctx + fixed > pool) (h2 : (pool - kvPerTok * ctx - fixed) / blob = 0) :
    makePlan ctx pool blob kvPerTok fixed state = none := by
  simp only [makePlan, if_neg h1, if_pos h2]

theorem makePlan_budget {ctx pool blob kvPerTok fixed state : Nat} {p : Plan}
    (h : makePlan ctx pool blob kvPerTok fixed state = some p) :
    p.kvBytes + fixed + p.cacheBytes = pool := by
  simp only [makePlan] at h
  split at h <;> try (simp at h)
  split at h <;> try (simp at h)
  obtain ⟨rfl, _, rfl, _, _⟩ := h
  omega

theorem makePlan_slots_pos {ctx pool blob kvPerTok fixed state : Nat} {p : Plan}
    (h : makePlan ctx pool blob kvPerTok fixed state = some p) : 0 < p.cacheSlots := by
  simp only [makePlan] at h
  split at h <;> try (simp at h)
  rename_i h1
  split at h <;> try (simp at h)
  rename_i h2
  obtain ⟨_, _, _, rfl, _⟩ := h
  exact Nat.pos_of_ne_zero h2

theorem makePlan_slots_fit {ctx pool blob kvPerTok fixed state : Nat} {p : Plan}
    (h : makePlan ctx pool blob kvPerTok fixed state = some p) :
    p.cacheSlots * blob ≤ p.cacheBytes := by
  simp only [makePlan] at h
  split at h <;> try (simp at h)
  split at h <;> try (simp at h)
  obtain ⟨_, _, rfl, rfl, _⟩ := h
  exact Nat.div_mul_le_self _ _

theorem slots_remainder_split (cache blob : Nat) : (cache / blob) * blob + cache % blob = cache := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod cache blob

theorem makePlan_used_le {ctx pool blob kvPerTok fixed state : Nat} {p : Plan}
    (h : makePlan ctx pool blob kvPerTok fixed state = some p) : p.vramUsed ≤ pool := by
  simp only [makePlan] at h
  split at h <;> try (simp at h)
  split at h <;> try (simp at h)
  obtain ⟨_, _, _, _, rfl⟩ := h
  omega

-- Context monotonicity

theorem kv_mono (kvPerTok c1 c2 : Nat) (h : c1 ≤ c2) : kvPerTok * c1 ≤ kvPerTok * c2 := by
  exact Nat.mul_le_mul_left _ h

theorem overflow_persists (kvPerTok c1 c2 pool fixed : Nat) (h : c1 ≤ c2)
    (hov : kvPerTok * c1 + fixed > pool) : kvPerTok * c2 + fixed > pool := by
  calc pool < kvPerTok * c1 + fixed := hov
    _ ≤ kvPerTok * c2 + fixed := by linarith [kv_mono kvPerTok c1 c2 h]

def vramPool : Nat := 5943000000

end Ref.Plan

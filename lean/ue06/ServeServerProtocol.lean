/-!
# MODULE: serve_server_protocol
Serving layer: context admission, image-pad expansion, incremental detokenization,
stop reasons, content-block decisions, image cache eviction, and API-key auth.
-/

namespace Baloon.ServeLogic

-- context admission
def fitsContext (promptLen maxGen ctx : Nat) : Prop := promptLen + maxGen ≤ ctx

theorem fitImpliesBounds (p m c : Nat) (h : fitsContext p m c) : p ≤ c ∧ m ≤ c := by
  unfold fitsContext at h; omega

theorem oversizeRejected (p m c : Nat) (h : c < p + m) : ¬ fitsContext p m c := by
  unfold fitsContext; omega

-- image pad expansion
def expandPads (p : Nat) : List Nat → List Nat → List Nat
  | [], _ => []
  | t :: ts, cs =>
    if t = p then
      (match cs with
       | [] => t :: expandPads p ts []
       | c :: cs' => List.replicate c p ++ expandPads p ts cs')
    else t :: expandPads p ts cs

theorem expandNoPad (p : Nat) :
    ∀ (ts cs : List Nat), (∀ t ∈ ts, t ≠ p) → expandPads p ts cs = ts := by
  intro ts; induction ts with
  | nil => intro cs _; rfl
  | cons t ts ih =>
    intro cs h
    have ht : t ≠ p := h t (by simp)
    simp [expandPads, ht, ih cs (fun x hx => h x (by simp [hx]))]

theorem expandOne (p c : Nat) : expandPads p [p] [c] = List.replicate c p := by simp [expandPads]

theorem expandTotalLen (p : Nat) (cs : List Nat) :
    (expandPads p (List.replicate cs.length p) cs).length = cs.sum := by
  induction cs with
  | nil => simp [expandPads]
  | cons c cs ih => simp [expandPads, List.replicate_succ, ih]

-- incremental detokenization
def newChars (old cur : List Nat) : List Nat := cur.drop old.length

theorem newCharsAppend (old x : List Nat) : newChars old (old ++ x) = x := by simp [newChars]

theorem deltasRecombine (a x y : List Nat) :
    a ++ newChars a (a ++ x) ++ newChars (a ++ x) (a ++ x ++ y) = a ++ x ++ y := by simp [newChars]

-- stop reasons
inductive StopKind where | normal | truncated deriving DecidableEq

def oaiFinish (calls : Nat) (s : StopKind) : Nat :=
  if calls > 0 ∧ s = StopKind.normal then 2 else match s with
  | StopKind.normal => 0 | StopKind.truncated => 1

theorem oaiToolOnlyOnStop (calls : Nat) (s : StopKind) (h : oaiFinish calls s = 2) :
    s = StopKind.normal := by unfold oaiFinish at h; cases s <;> simp_all

theorem oaiTruncPreserved (calls : Nat) : oaiFinish calls StopKind.truncated = 1 := by
  simp [oaiFinish]

def anthFinish (tool : Bool) (s : StopKind) : Nat :=
  if tool = true ∧ s = StopKind.normal then 2 else match s with
  | StopKind.normal => 0 | StopKind.truncated => 1

theorem anthToolOnlyOnStop (u : Bool) (s : StopKind) (h : anthFinish u s = 2) :
    s = StopKind.normal := by unfold anthFinish at h; cases s <;> simp_all

-- content block decisions
-- Stream event kinds with explicit tag values
inductive StreamKind where
  | reasoning : StreamKind
  | content : StreamKind
  | tool : StreamKind
  deriving DecidableEq

def opensBlock (cur : Option StreamKind) (k : StreamKind) : Bool :=
  match k with
  | StreamKind.tool => true
  | _ => decide (cur ≠ some k)

theorem toolAlwaysOpens (cur : Option StreamKind) : opensBlock cur StreamKind.tool = true := rfl
theorem textContinues : opensBlock (some StreamKind.content) StreamKind.content = false := by decide
theorem kindSwitchOpens : opensBlock (some StreamKind.reasoning) StreamKind.content = true := by decide

-- image cache eviction: drop oldest when over capacity
private def cacheCapacity : Nat := 64

def trimCache {α : Type} (l : List α) : List α :=
  if l.length ≤ cacheCapacity then l else l.drop 1

theorem trimCacheBound {α : Type} (l : List α) (h : l.length ≤ 65) : (trimCache l).length ≤ 64 := by
  unfold trimCache cacheCapacity; split <;> simp_all [List.length_drop] <;> omega

-- API-key auth
def keyAccepted (cfg key : String) : Prop := cfg = "" ∨ key = cfg
theorem emptyKeyOpen (key : String) : keyAccepted "" key := Or.inl rfl
theorem correctKeyOk (k : String) : keyAccepted k k := Or.inr rfl

end Baloon.ServeLogic

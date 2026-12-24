/-!
# ExpertLayoutTable — `expert_layout_parse` / `expert_layout` of src/kernels/cpu/expert_layout.cpp
The parser fills per-layer arrays with the sentinel `kLayerMissing = ~0` and then walks layers in index order,
requiring `offset[l] = run` and advancing `run += blob[l]·n_expert`; the version comes from the column count (5, 8 or
9); a pack is refused when built with REF_NATIVE_EXPERTS=0; `avx512_decision` gates the AVX-512 kernels.
-/
namespace U2120.ExpertLayoutTable

/-- The fallback `expert_layout(L, E)`: offset of layer l is l·E·BLOB, total L·E·BLOB. -/
def fbOffset (E blob l : Nat) : Nat := l * E * blob
theorem fallback_last_layer_ends (L E blob : Nat) (h : 0 < L) : fbOffset E blob (L - 1) + E * blob = L * E * blob := by
  unfold fbOffset
  obtain ⟨k, rfl⟩ : ∃ k, L = k + 1 := ⟨L - 1, by omega⟩
  simp [Nat.add_mul, Nat.mul_assoc]

/-- The walk of the parser: `some total` iff every offset equals the running sum. -/
def offsetWalk (E : Nat) : Nat → List (Nat × Nat) → Option Nat
  | run, [] => some run
  | run, (off, blob) :: r => if off = run then offsetWalk E (run + blob * E) r else none

/-- A layer left at the sentinel is refused: the sentinel never equals a reachable running sum. -/
def kLayerMissing : Nat := UInt64.size - 1   -- `~0ull`
theorem missing_refused (E run blob : Nat) (r : List (Nat × Nat)) (h : run < kLayerMissing) :
    offsetWalk E run ((kLayerMissing, blob) :: r) = none := by
  simp [offsetWalk] <;> omega

/-- A successful walk's total is the start plus every layer's blob·E. -/
theorem walk_total (E run : Nat) (ls : List (Nat × Nat)) (t : Nat) (h : offsetWalk E run ls = some t) :
    t = run + (ls.map (fun p => p.2 * E)).sum := by
  induction ls generalizing run with
  | nil => simp [offsetWalk] at h <;> simp [h]
  | cons p r ih =>
    obtain ⟨off, b⟩ := p
    simp only [offsetWalk] at h
    split at h
    · have := ih _ h <;> simp only [List.map_cons, List.sum_cons] <;> omega
    · simp at h

/-- A gap (offset past the running sum) is refused. -/
theorem gap_refused (E run g blob : Nat) (r : List (Nat × Nat)) (hg : 0 < g) :
    offsetWalk E run ((run + g, blob) :: r) = none := by simp [offsetWalk] <;> omega

/-- The version from the token count of a line. -/
def tableVersion (ntok : Nat) : Nat := if ntok = 5 then 1 else if ntok = 8 then 2 else if ntok = 9 then 3 else 0
theorem versions : tableVersion 5 = 1 ∧ tableVersion 8 = 2 ∧ tableVersion 9 = 3 ∧ tableVersion 6 = 0 := by decide

/-- A line's layer index is accepted in [0, L). -/
def layerOk (l : Int) (L : Nat) : Bool := decide (0 ≤ l) && decide (l < L)
theorem layer_bounds (L : Nat) : layerOk (-1) L = false ∧ layerOk L L = false := by simp [layerOk]

/-- v2/v3: the parser stores token `tok[5 + k]` of layer l's line at `gguf_off[3·l + k]`; as a function of the
token's column c (5, 6, 7). -/
def ggufIndexOfColumn (l c : Nat) : Nat := 3 * l + (c - 5)
/-- The three columns of a layer land in three consecutive slots, and the next layer starts after them. -/
theorem columns_consecutive (l : Nat) :
    ggufIndexOfColumn l 5 + 1 = ggufIndexOfColumn l 6 ∧ ggufIndexOfColumn l 6 + 1 = ggufIndexOfColumn l 7 ∧
      ggufIndexOfColumn l 7 + 1 = ggufIndexOfColumn (l + 1) 5 := by
  simp [ggufIndexOfColumn] <;> omega

/-- `avx512_decision(force, max_leaf, cpuid1_ecx, xcr0, feat)`. -/
def avx512Decision (force : Bool) (leaf ecx xcr0 : Nat) (feat : Bool) : Bool :=
  !force && decide (7 ≤ leaf) && (ecx >>> 27) % 2 == 1 && (xcr0 &&& 0xE6) == 0xE6 && feat
theorem forced (l e x : Nat) (f : Bool) : avx512Decision true l e x f = false := rfl
theorem no_zmm_state : avx512Decision false 7 (2 ^ 27) 7 true = false := by decide
theorem full : avx512Decision false 7 (2 ^ 27) 0xE7 true = true := by decide

/-- `kBuiltNativeExperts`: a table loads only when the engine is built with native experts. -/
def tableLoads (built : Bool) : Bool := built
theorem built_without_refuses : tableLoads false = false := rfl

end U2120.ExpertLayoutTable

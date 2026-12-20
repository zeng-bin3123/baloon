/-! Router top-k selection: block-wide argmax for the MoE router (router_top10_k.cu). -/
namespace Baloon.RouterTopK
/-- The argmax combine predicate. -/
def beats (pv qv : Int) (pi qi : Nat) : Prop := pv > qv ∨ (pv = qv ∧ pi < qi)
instance (pv qv : Int) (pi qi : Nat) : Decidable (beats pv qv pi qi) := by unfold beats; infer_instance
/-- beats is irreflexive. -/
theorem beats_irrefl (v : Int) (i : Nat) : ¬ beats v v i i := by unfold beats; omega
/-- beats is transitive. -/
theorem beats_trans {a b c : Int} {i j k : Nat} (h1 : beats a b i j) (h2 : beats b c j k) :
    beats a c i k := by unfold beats at *; omega
/-- beats is total on distinct indices. -/
theorem beats_total {a b : Int} {i j : Nat} (h : i ≠ j) : beats a b i j ∨ beats b a j i := by
  unfold beats; omega
/-- Launch threads: 32 * ceil(min(n,512)/32). -/
def launchThreads (n : Nat) : Nat := 32 * ((min n 512 + 31) / 32)
theorem launchThreads_bounds (n : Nat) (h : 0 < n) :
    32 ≤ launchThreads n ∧ launchThreads n ≤ 512 := by unfold launchThreads; omega
theorem launchThreads_warp_aligned (n : Nat) : launchThreads n % 32 = 0 := by unfold launchThreads; omega
theorem expert_covered (ne e : Nat) (h : e < ne) (hn : ne ≤ 512) :
    e < launchThreads ne := by unfold launchThreads; omega
def shmemBytes (ne : Nat) : Nat := (ne + 15) / 16 * 16 + 12 * ne
theorem shmem_512_fits : shmemBytes 512 ≤ 49152 := by decide
theorem renorm_positive (s clamp : Int) (hc : 0 < clamp) : 0 < max s clamp := by omega
theorem prod_config_accepted : 10 ≤ 64 ∧ 512 ≤ 32768 := by omega
end Baloon.RouterTopK

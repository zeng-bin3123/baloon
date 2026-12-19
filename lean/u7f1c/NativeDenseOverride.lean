/-!
# MODULE: native_dense_override
SOURCES: src/core/native_dense.cpp
Native dense override loader: eligibility, span/shard checks, scratch sizing, batch publication.
-/

namespace Ref.NativeDenseOverride

private def matrixSuffixes : List String :=
  [".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
   ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
   ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"]

def suffixes : List String := matrixSuffixes

def eligible (name : String) (pleKey : Bool) : Bool :=
  let isBlk := name.startsWith "blk."
  let isPle := pleKey && name == "blk.1.ple_key.weight"
  let hasSuffix := matrixSuffixes.any (name.endsWith ·)
  isBlk && (isPle || hasSuffix)

theorem eligible_blk {name : String} {pk : Bool} (h : eligible name pk = true) :
    name.startsWith "blk." = true := by
  unfold eligible at h; simp only [Bool.and_eq_true] at h; exact h.1

theorem eligible_no_ple (name : String) :
    eligible name false = (name.startsWith "blk." && suffixes.any (fun s => name.endsWith s)) := by
  unfold eligible suffixes; simp [matrixSuffixes]

theorem ten_suffixes : suffixes.length = 10 := by native_decide

def spanOk (payload off bytes : Nat) : Bool :=
  if off ≤ payload then decide (bytes ≤ payload - off) else false

theorem spanOk_end {p o b : Nat} (h : spanOk p o b = true) : o + b ≤ p := by
  simp only [spanOk] at h; split at h <;> simp_all [decide_eq_true_eq] <;> omega

def nextOk (off bytes nxt : Nat) : Bool :=
  decide (bytes ≤ nxt - off)

theorem nextOk_end {o b n : Nat} (hlt : o < n) (h : nextOk o b n = true) : o + b ≤ n := by
  simp only [nextOk, decide_eq_true_eq] at h; omega

theorem spans_disjoint {o1 b1 nx o2 : Nat} (h1 : o1 < nx) (hnx : nx ≤ o2)
    (h : nextOk o1 b1 nx = true) : o1 + b1 ≤ o2 :=
  Nat.le_trans (nextOk_end h1 h) hnx

theorem mul_le_of_le_div {x d M : Nat} (hd : 0 < d) (h : x ≤ M / d) : x * d ≤ M :=
  calc x * d ≤ (M / d) * d := Nat.mul_le_mul_right d h
    _ ≤ M := Nat.div_mul_le_self M d

theorem elements_block_divisible {d0 rest be : Nat} (h : d0 % be = 0) : (d0 * rest) % be = 0 := by
  obtain ⟨k, hk⟩ := Nat.dvd_of_mod_eq_zero h
  rw [hk, Nat.mul_assoc]; exact Nat.mul_mod_right be (k * rest)

def shardOk (count no tensors firstCount firstTensors : Nat) : Bool :=
  firstCount != 0 && count == firstCount && no != 0 && decide (no < firstCount) && tensors == firstTensors

theorem shardOk_number {c n t fc ft : Nat} (h : shardOk c n t fc ft = true) : 0 < n ∧ n < fc := by
  unfold shardOk at h
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq, decide_eq_true_eq] at h; omega

theorem first_not_additional (c t fc ft : Nat) : shardOk c 0 t fc ft = false := by
  unfold shardOk; simp

def maxIn (widths : List Nat) : Nat := widths.foldl Nat.max 0

private theorem foldl_max_ge_start : ∀ (l : List Nat) (acc : Nat), acc ≤ l.foldl Nat.max acc := by
  intro l; induction l with
  | nil => intro acc; exact Nat.le_refl _
  | cons x xs ih =>
    intro acc; simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left acc x) (ih _)

private theorem foldl_max_ge_elem : ∀ (l : List Nat) (acc x : Nat), x ∈ l → x ≤ l.foldl Nat.max acc := by
  intro l; induction l with
  | nil => intro _ _ h; cases h
  | cons head tail ih =>
    intro acc elem hmem
    simp only [List.foldl_cons]
    cases List.mem_cons.mp hmem with
    | inl heq =>
      subst heq
      exact Nat.le_trans (Nat.le_max_right acc elem) (foldl_max_ge_start tail _)
    | inr htail => exact ih _ elem htail

theorem scratch_wide_enough {widths : List Nat} {w : Nat} (h : w ∈ widths) : w ≤ maxIn widths := by
  exact foldl_max_ge_elem widths 0 w h

def checkAll {α ε β : Type} (check : α → Except ε β) : List α → Except ε (List β)
  | [] => .ok []
  | a :: rest =>
    match check a with
    | .error e => .error e
    | .ok b =>
      match checkAll check rest with
      | .error e => .error e
      | .ok bs => .ok (b :: bs)

def publish {τ ε β : Type} (tbl : τ) (result : Except ε (List β)) (apply : τ → List β → τ) : τ :=
  match result with
  | .ok xs => apply tbl xs
  | .error _ => tbl

theorem checkAll_fails {α ε β : Type} (check : α → Except ε β) :
    ∀ (items : List α) (a : α) (e0 : ε), a ∈ items → check a = .error e0 →
      ∃ e, checkAll check items = .error e := by
  intro items; induction items with
  | nil => intro a _ h; cases h
  | cons x xs ih =>
    intro a e0 hmem hfail
    simp only [checkAll]
    split
    · rename_i e _; exact ⟨e, rfl⟩
    · rename_i b hb
      rcases List.mem_cons.mp hmem with rfl | htl
      · rw [hfail] at hb; cases hb
      · obtain ⟨e, he⟩ := ih a e0 htl hfail
        rw [he]; exact ⟨e, rfl⟩

theorem checkAll_length {α ε β : Type} (check : α → Except ε β) :
    ∀ (items : List α) (bs : List β), checkAll check items = .ok bs → bs.length = items.length := by
  intro items; induction items with
  | nil => intro bs h; simp only [checkAll, Except.ok.injEq] at h; cases h; rfl
  | cons x xs ih =>
    intro bs h
    simp only [checkAll] at h
    split at h
    · cases h
    · split at h
      · cases h
      · rename_i b _ rest hrest
        simp only [Except.ok.injEq] at h; cases h
        simp [ih rest hrest]

theorem failed_load_untouched {τ ε β : Type} (tbl : τ) (e : ε) (apply : τ → List β → τ) :
    publish tbl (Except.error e : Except ε (List β)) apply = tbl := by
  simp [publish]

end Ref.NativeDenseOverride

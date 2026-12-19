/-!
Unit ua1c077067b — model of the paged KV addressing used by `kv_row` / `kv_row_of_cell`
(`include/baloon/qsa_cache_step.hpp`), `QsaAttnPools::row` (`decode_attn_kernels.hpp`) and the uint2 gather of
`kv_gather_kernel` (`src/ilu_qsa_step.cu`): row = (page * n_head_kv + h) * page_size + slot.
-/
namespace Baloon.Ua1c.PagedRows

def kv_row (page n_head_kv h page_size slot : Nat) : Nat := (page * n_head_kv + h) * page_size + slot

def kv_row_of_cell (table : Nat → Nat) (cell n_head_kv h page_size : Nat) : Nat :=
  kv_row (table (cell / page_size)) n_head_kv h page_size (cell % page_size)

/-- `a * n + i < b * n` from `a < b`, `i < n`. -/
theorem mul_add_lt_of_lt {a b n i : Nat} (hab : a < b) (hi : i < n) : a * n + i < b * n := by
  have h1 : a * n + i < (a + 1) * n := by rw [Nat.succ_mul]; omega
  have h2 : (a + 1) * n ≤ b * n := Nat.mul_le_mul_right n hab
  omega

/-- Split of `q * n + r` with `r < n`. -/
theorem split_unique {q r n : Nat} (hr : r < n) : (q * n + r) / n = q ∧ (q * n + r) % n = r := by
  have hn : 0 < n := by omega
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hr, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]

theorem kv_row_in_pool {page n_pages n_head_kv h page_size slot : Nat}
    (hp : page < n_pages) (hh : h < n_head_kv) (hs : slot < page_size) :
    kv_row page n_head_kv h page_size slot < n_pages * n_head_kv * page_size := by
  unfold kv_row
  exact mul_add_lt_of_lt (mul_add_lt_of_lt hp hh) hs

theorem kv_row_injective {p1 p2 H h1 h2 S s1 s2 : Nat}
    (hh1 : h1 < H) (hh2 : h2 < H) (hs1 : s1 < S) (hs2 : s2 < S)
    (e : kv_row p1 H h1 S s1 = kv_row p2 H h2 S s2) : p1 = p2 ∧ h1 = h2 ∧ s1 = s2 := by
  unfold kv_row at e
  have a1 := split_unique (q := p1 * H + h1) hs1
  have a2 := split_unique (q := p2 * H + h2) hs2
  rw [e] at a1
  have hq : p1 * H + h1 = p2 * H + h2 := a1.1.symm.trans a2.1
  have hs : s1 = s2 := a1.2.symm.trans a2.2
  have b1 := split_unique (q := p1) hh1
  have b2 := split_unique (q := p2) hh2
  rw [hq] at b1
  exact ⟨b1.1.symm.trans b2.1, b1.2.symm.trans b2.2, hs⟩

theorem cell_row_in_pool (table : Nat → Nat) {cell n_pages n_head_kv h page_size : Nat}
    (hps : 0 < page_size) (ht : table (cell / page_size) < n_pages) (hh : h < n_head_kv) :
    kv_row_of_cell table cell n_head_kv h page_size < n_pages * n_head_kv * page_size :=
  kv_row_in_pool ht hh (Nat.mod_lt _ hps)

/-- The real pool: page_size 64, 2 KV heads; cell 130 of head 1 on page table[2] = 7 is row 1026. -/
theorem real_row_example : kv_row_of_cell (fun _ => 7) 130 2 1 64 = 7 * 128 + 64 + 2 := by decide

/-- Gather thread `((id * kv_heads + h) * per + q)` below `n_ids * kv_heads * per` reads an id below `n_ids`. -/
theorem gather_id_lt {id n_ids kv_heads h per q : Nat} (hh : h < kv_heads) (hq : q < per)
    (hi : (id * kv_heads + h) * per + q < n_ids * kv_heads * per) : id < n_ids := by
  refine Nat.lt_of_not_le fun hle => ?_
  have h1 : n_ids * kv_heads ≤ id * kv_heads + h :=
    Nat.le_trans (Nat.mul_le_mul_right kv_heads hle) (Nat.le_add_right _ _)
  have h2 : n_ids * kv_heads * per ≤ (id * kv_heads + h) * per := Nat.mul_le_mul_right per h1
  omega

theorem gather_per_real : 256 / 4 = 64 := by decide

end Baloon.Ua1c.PagedRows

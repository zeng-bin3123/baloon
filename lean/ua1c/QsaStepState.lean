/-!
Unit ua1c077067b — model of the QSA step record as this repo computes it:
`include/baloon/qsa_cache_step.hpp` (`qsa_selection_width`, `step_fill_host`, `step_consistent`) and the host checks of
`src/ilu_qsa_step.cu` (`step_upload` n_kv hint, `validate` head geometry). Real shapes: top_k 2048, r 4.
-/
namespace Baloon.Ua1c.StepRecord

/-- `QsaShapes::sel_cap`: top_k + r - 1. -/
def sel_cap (top_k r : Nat) : Nat := r + top_k - 1

/-- `qsa_selection_width(n_kv, top_k, r)`: `n_kv < cap ? n_kv : cap`. -/
def qsa_selection_width (n_kv top_k r : Nat) : Nat :=
  if n_kv < sel_cap top_k r then n_kv else sel_cap top_k r

/-- `qsa_cs::QsaStep` = {pos, n_kv, n_bid, width}. -/
structure QsaStep where
  pos : Nat
  n_kv : Nat
  n_bid : Nat
  width : Nat

/-- `step_fill_host(pos, top_k, r)`. -/
def step_fill_host (pos top_k r : Nat) : QsaStep :=
  ⟨pos, pos + 1, (pos + 1) / r, qsa_selection_width (pos + 1) top_k r⟩

/-- `step_consistent(s, max_cells, top_k, r)` as a proposition. -/
def step_consistent (s : QsaStep) (max_cells top_k r : Nat) : Prop :=
  1 ≤ s.n_kv ∧ s.n_kv ≤ max_cells ∧ s.pos = s.n_kv - 1 ∧ s.n_bid = s.n_kv / r ∧
    s.width = qsa_selection_width s.n_kv top_k r

/-- `step_upload` accepts a caller's n_kv hint only when it equals pos + 1. -/
def upload_hint_ok (pos hint : Nat) : Bool := hint == pos + 1

/-- `validate`: uint2 gather needs head_dim % 4 = 0, GQA needs n_head % n_head_kv = 0. -/
def geom_ok (head_dim n_head n_head_kv : Nat) : Prop :=
  head_dim % 4 = 0 ∧ 0 < n_head_kv ∧ n_head % n_head_kv = 0

theorem real_sel_cap : sel_cap 2048 4 = 2051 := by decide

theorem width_le_n_kv (n top_k r : Nat) : qsa_selection_width n top_k r ≤ n := by
  unfold qsa_selection_width; split <;> omega

theorem width_le_sel_cap (n top_k r : Nat) : qsa_selection_width n top_k r ≤ sel_cap top_k r := by
  unfold qsa_selection_width; split <;> omega

theorem width_is_identity_below_cap (n top_k r : Nat) (h : n < sel_cap top_k r) :
    qsa_selection_width n top_k r = n := by
  unfold qsa_selection_width; simp [h]

theorem width_fits_topk_capacity (n : Nat) : qsa_selection_width n 2048 4 < 32768 := by
  have := width_le_sel_cap n 2048 4
  rw [real_sel_cap] at this; omega

theorem fill_is_consistent (pos max_cells top_k r : Nat) (hm : pos + 1 ≤ max_cells) :
    step_consistent (step_fill_host pos top_k r) max_cells top_k r := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp [step_fill_host] <;> omega

theorem consistent_is_fill (s : QsaStep) (max_cells top_k r : Nat)
    (h : step_consistent s max_cells top_k r) : s = step_fill_host s.pos top_k r := by
  obtain ⟨h1, _, hp, hb, hw⟩ := h
  have hn : s.n_kv = s.pos + 1 := by omega
  cases s with
  | mk pos n_kv n_bid width =>
    dsimp only at hn hb hw
    subst hn
    simp [step_fill_host, hb, hw]

theorem completed_blocks_fit (pos : Nat) : (pos + 1) / 4 * 4 ≤ pos + 1 ∧ pos + 1 < ((pos + 1) / 4 + 1) * 4 := by
  omega

theorem upload_hint_iff (pos hint : Nat) : upload_hint_ok pos hint = true ↔ hint = pos + 1 := by
  simp [upload_hint_ok]

theorem real_geometry_ok : geom_ok 256 24 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> decide

theorem geom_group (head_dim n_head n_head_kv : Nat) (h : geom_ok head_dim n_head n_head_kv) :
    n_head / n_head_kv * n_head_kv = n_head := by
  obtain ⟨_, _, hm⟩ := h
  have := Nat.div_add_mod n_head n_head_kv
  rw [hm, Nat.add_zero, Nat.mul_comm] at this
  exact this

end Baloon.Ua1c.StepRecord

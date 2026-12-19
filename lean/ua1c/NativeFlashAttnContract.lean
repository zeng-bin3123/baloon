/-!
Unit ua1c077067b — model of the short-context flash decode step: the validity test of `attend`
(`src/native_flash_attn.cu`), the host-side `native_flash_attn_short_step` / `validate_spans`
(`src/kernels/gpu/flash_short.cu`). 24 query heads, 2 KV heads, head_dim 256, width ≤ kFlashMaxCtx = 256.
-/
namespace Baloon.Ua1c.FlashShort

structure FlashStep where
  width : Nat
  n_kv : Nat
  pos : Nat
  n_bid : Nat

/-- The `valid` flag computed at the top of `attend`. -/
def step_ok (s : FlashStep) (max_ctx : Nat) : Prop :=
  1 ≤ s.width ∧ s.width ≤ max_ctx ∧ s.width ≤ 256 ∧ s.n_kv = s.width ∧ s.pos = s.width - 1 ∧ s.n_bid = s.width / 4

/-- The step `qsa_step_fill` writes for `pos` with top_k 2048, r 4 (cap 2051). -/
def filled (pos : Nat) : FlashStep := ⟨min (pos + 1) 2051, pos + 1, pos, (pos + 1) / 4⟩

theorem fill_accepted (pos max_ctx : Nat) (hp : pos < max_ctx) (hm : max_ctx ≤ 256) :
    step_ok (filled pos) max_ctx := by
  unfold step_ok filled; simp only; omega

theorem accepted_is_fill (s : FlashStep) (max_ctx : Nat) (hm : max_ctx ≤ 256) (h : step_ok s max_ctx) :
    s = filled s.pos := by
  cases s with
  | mk width n_kv pos n_bid =>
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
    dsimp only at h1 h2 h3 h4 h5 h6
    simp only [filled, FlashStep.mk.injEq]
    refine ⟨?_, ?_, trivial, ?_⟩ <;> omega

theorem head_maps_to_kv (h : Nat) (hh : h < 24) : h / 12 < 2 := by omega

/-- K/V element `(cell*2 + kv)*256 + d` lies inside `capacity * 512` halves. -/
theorem kv_index_lt (cell kv d capacity : Nat) (hc : cell < capacity) (hk : kv < 2) (hd : d < 256) :
    (cell * 2 + kv) * 256 + d < capacity * 512 := by omega

/-- The two-pass sweep `base ∈ {0, 128}`, `tid < 128` visits every cell below 256 exactly once. -/
theorem sweep_exactly_once (c : Nat) (hc : c < 256) :
    ∃ base tid, base < 2 ∧ tid < 128 ∧ c = base * 128 + tid ∧
      ∀ b' t', b' < 2 → t' < 128 → c = b' * 128 + t' → b' = base ∧ t' = tid :=
  ⟨c / 128, c % 128, by omega, by omega, by omega, fun b' t' _ ht e => by omega⟩

structure Span where
  addr : Nat
  bytes : Nat

def span_overlap (a b : Span) : Prop := a.addr < b.addr + b.bytes ∧ b.addr < a.addr + a.bytes

theorem span_overlap_symm (a b : Span) : span_overlap a b ↔ span_overlap b a := by
  unfold span_overlap; omega

/-- Spans `validate_spans` accepts share no byte. -/
theorem no_shared_byte (a b : Span) (h : ¬ span_overlap a b) (x : Nat)
    (ha : a.addr ≤ x ∧ x < a.addr + a.bytes) (hb : b.addr ≤ x ∧ x < b.addr + b.bytes) : False := by
  unfold span_overlap at h; omega

/-- Byte sizes the host step checks: q/out = 24*256*4, k/v = width*2*256*2. -/
theorem q_bytes : 24 * 256 * 4 = 24576 := by decide
theorem kv_bytes_max : 256 * 2 * 256 * 2 = 262144 := by decide

end Baloon.Ua1c.FlashShort

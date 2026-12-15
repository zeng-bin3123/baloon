/-!
# MODULE: prefill_chunk_pipeline
SOURCES: src/prefill/prefill.cpp
Chunked prefill: arena sizing, chunk loop, expert grouping, staging ring.
-/
namespace Ref.PrefillChunkPipeline

@[inline] def takeBytes (bytes : Nat) : Nat := (bytes + 256 + 255) / 256 * 256

theorem takeBytes_ge (b : Nat) : b + 256 ≤ takeBytes b := by simp only [takeBytes]; omega

theorem takeBytes_mod (b : Nat) : takeBytes b % 256 = 0 := by simp only [takeBytes]; omega

@[simp] def used : List Nat → Nat → Nat
  | [], s => s
  | b :: bs, s => used bs (s + takeBytes b)

theorem used_ge : ∀ (bs : List Nat) (s : Nat), s ≤ used bs s
  | [], s => le_refl s
  | b :: bs, s => by rw [used]; have := used_ge bs (s + takeBytes b); omega

theorem used_append : ∀ (xs ys : List Nat) (s : Nat), used (xs ++ ys) s = used ys (used xs s)
  | [], _, _ => by simp [used]
  | x :: xs, ys, s => by simp only [List.cons_append, used]; exact used_append xs ys _

theorem take_fits (pre post : List Nat) (x cap : Nat) (h : used (pre ++ x :: post) 0 ≤ cap) :
    used pre 0 + takeBytes x ≤ cap := by
  rw [used_append] at h; simp only [used] at h; have := used_ge post (used pre 0 + takeBytes x); omega

@[reducible] def chunkTokens (T n c0 : Nat) : Nat := min T (n - c0)

theorem chunk_bounds (T n c0 : Nat) (hT : 0 < T) (h : c0 < n) :
    0 < chunkTokens T n c0 ∧ c0 + chunkTokens T n c0 ≤ n := by
  unfold chunkTokens; constructor <;> [exact Nat.lt_min.mpr ⟨hT, by omega⟩; exact le_trans (Nat.add_le_add_left (min_le_right ..) _) (by omega)]

theorem src_token_lt (i T K : Nat) (hK : 0 < K) (h : i < T * K) : i / K < T := by
  exact Nat.div_lt_iff_lt_mul hK |>.mpr h

@[simp] def offs (cnt : Nat → Nat) : Nat → Nat
  | 0 => 0
  | e + 1 => offs cnt e + cnt e

theorem offs_mono (cnt : Nat → Nat) {a b : Nat} (h : a ≤ b) : offs cnt a ≤ offs cnt b := by
  induction b with
  | zero => have := Nat.le_zero.mp h; subst this; rfl
  | succ b ih =>
    rcases Nat.eq_or_lt_of_le h with rfl | hlt
    · rfl
    · calc offs cnt a ≤ offs cnt b := ih (by omega)
        _ ≤ offs cnt b + cnt b := Nat.le_add_right ..
        _ = offs cnt (b + 1) := by rfl

theorem slots_disjoint (cnt : Nat → Nat) (e e' : Nat) (h : e < e') : offs cnt e + cnt e ≤ offs cnt e' := by
  have := offs_mono cnt (show e + 1 ≤ e' by omega)
  simp only [offs] at this; omega

theorem slot_in_range (cnt : Nat → Nat) (e j : Nat) (h : j < cnt e) :
    offs cnt e ≤ offs cnt e + j ∧ offs cnt e + j < offs cnt (e + 1) := by
  simp only [offs]; omega

theorem stage_slot_reuse_safe (i j : Nat) (h : i ≤ j + 7) (h8 : 8 ≤ i) :
    i - 8 < j + 0 ∧ (i - 8) % 8 = i % 8 :=
  ⟨by omega, by omega⟩

theorem stage_slot_lt (n : Nat) : n % 8 < 8 := Nat.mod_lt _ (by norm_num)

theorem dq_alternates (j : Nat) : (j + 1) % 2 ≠ j % 2 := by
  intro heq; omega

theorem lookahead_bounded (staged j len : Nat) (h1 : staged < len) (h2 : staged ≤ j + 7) :
    staged < len ∧ staged - j ≤ 7 := by exact ⟨h1, by omega⟩

end Ref.PrefillChunkPipeline

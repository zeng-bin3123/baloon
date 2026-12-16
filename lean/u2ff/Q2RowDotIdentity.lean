/-!
# MODULE: q2_row_dot_identity
The algebra behind the Q2_0 row dot product and VNNI correction path.
-/

namespace Ref.Q2RowDot

def symbol_dot : List (Nat × Int) → Int
  | [] => 0
  | (c, x) :: rest => ((c : Int) - 1) * x + symbol_dot rest

def code_dot : List (Nat × Int) → Int
  | [] => 0
  | (c, x) :: rest => (c : Int) * x + code_dot rest

def activation_sum : List (Nat × Int) → Int
  | [] => 0
  | (_, x) :: rest => x + activation_sum rest

theorem symbol_dot_is_code_dot_minus_sum : ∀ l : List (Nat × Int), symbol_dot l = code_dot l - activation_sum l := by
  intro l; induction l with
  | nil => simp [symbol_dot, code_dot, activation_sum]
  | cons hd tl ih => obtain ⟨c, x⟩ := hd; simp only [symbol_dot, code_dot, activation_sum]; rw [ih]; ring

theorem symbol_dot_distributes_over_append :
    ∀ l₁ l₂ : List (Nat × Int), symbol_dot (l₁ ++ l₂) = symbol_dot l₁ + symbol_dot l₂ := by
  intro l₁; induction l₁ with
  | nil => simp [symbol_dot]
  | cons hd tl ih => intro l₂; obtain ⟨c, x⟩ := hd; simp only [List.cons_append, symbol_dot]; rw [ih l₂]; ring

theorem zero_code_vanishes (x : Int) : (0 : Int) * x = 0 := by ring

theorem two_scale_distribution (dw s0 s1 A0 A1 : Int) :
    dw * (s0 * A0) + dw * (s1 * A1) = dw * (s0 * A0 + s1 * A1) := by ring

theorem single_scale_error (s0 s1 A0 A1 : Int) :
    s0 * A0 + s1 * A1 = s0 * (A0 + A1) ↔ (s1 - s0) * A1 = 0 := by
  constructor <;> (intro h; nlinarith)

theorem single_scale_fails_concretely : ¬ ((1 : Int) * 1 + 2 * 1 = 1 * (1 + 1)) := by omega

def encode_byte (c0 c1 c2 c3 : Nat) : Nat := c0 + 4 * (c1 + 4 * (c2 + 4 * c3))

def extract_code (b : Nat) (pos : Nat) : Nat := b / (4 ^ pos) % 4

theorem encode_fits_byte (c0 c1 c2 c3 : Nat) (h0 : c0 < 4) (h1 : c1 < 4) (h2 : c2 < 4) (h3 : c3 < 4) :
    encode_byte c0 c1 c2 c3 < 256 := by unfold encode_byte; omega

theorem encode_decode_roundtrip (c0 c1 c2 c3 : Nat) (h0 : c0 < 4) (h1 : c1 < 4) (h2 : c2 < 4) (h3 : c3 < 4) :
    encode_byte c0 c1 c2 c3 % 4 = c0 ∧ encode_byte c0 c1 c2 c3 / 4 % 4 = c1 ∧
    encode_byte c0 c1 c2 c3 / 16 % 4 = c2 ∧ encode_byte c0 c1 c2 c3 / 64 % 4 = c3 := by
  simp only [encode_byte]; exact ⟨by omega, by omega, by omega, by omega⟩

theorem lane_byte_boundary (b0 b1 : Nat) (hb0 : b0 < 256) : (b0 + 256 * b1) / 256 % 4 = b1 % 4 := by omega

theorem code_activation_product_bound (c x : Int) (hc0 : 0 ≤ c) (hc3 : c ≤ 3) (hx_lo : -127 ≤ x) (hx_hi : x ≤ 127) :
    -381 ≤ c * x ∧ c * x ≤ 381 := by constructor <;> nlinarith

theorem row_dot_fits_int32 : 2560 * 381 = 975360 ∧ 975360 < 2 ^ 31 := by omega

theorem eight_lanes_not_one (c : Int) (heq : 8 * c = c) : c = 0 := by omega

def token_template_select (n : Nat) : Nat := if n = 0 ∨ n > 7 then 8 else n

theorem template_exact_for_1_to_8 (n : Nat) (h1 : 1 ≤ n) (h2 : n ≤ 8) :
    token_template_select n = n := by
  unfold token_template_select; split
  · next h => rcases h with rfl | h <;> omega
  · rfl

def avx2_token_chunks : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem => if rem = 0 then [] else min 4 rem :: avx2_token_chunks fuel (rem - min 4 rem)

theorem avx2_chunks_sum_to_total : ∀ fuel rem : Nat, rem ≤ 4 * fuel → (avx2_token_chunks fuel rem).sum = rem := by
  intro fuel
  induction fuel with
  | zero =>
    intro rem h
    have hzero : rem = 0 := Nat.le_antisymm (by omega) (Nat.zero_le _)
    simp only [hzero, avx2_token_chunks]
  | succ f ih =>
    intro rem h
    by_cases hrem : rem = 0
    · unfold avx2_token_chunks; simp [hrem]
    · unfold avx2_token_chunks
      simp only [hrem, ite_false, List.sum_cons]
      have hih := ih (rem - min 4 rem) (by omega)
      rw [hih]; omega

theorem avx2_chunks_in_1_to_4 : ∀ fuel rem : Nat, ∀ k ∈ avx2_token_chunks fuel rem, 1 ≤ k ∧ k ≤ 4 := by
  intro fuel; induction fuel with
  | zero => intro rem k hk; simp [avx2_token_chunks] at hk
  | succ f ih =>
    intro rem k hk; by_cases hrem : rem = 0
    · simp [avx2_token_chunks, hrem] at hk
    · simp only [avx2_token_chunks, hrem, ite_false, List.mem_cons] at hk
      rcases hk with rfl | hk
      · exact ⟨by omega, by omega⟩
      · exact ih _ k hk

theorem chunk_map_distributes {α β : Type} (f : α → β) (a b : List α) :
    (a ++ b).map f = a.map f ++ b.map f := by
  induction a with
  | nil => simp
  | cons hd tl ih => simp [ih]

end Ref.Q2RowDot

/-!
# MODULE: gguf_reader_geometry
GGUF v3 header reader geometry.
-/

namespace Ref.GgufReader

def magic_number : Nat := 0x46554747

theorem magic_le_bytes :
    magic_number % 256 = 71 ∧ magic_number / 256 % 256 = 71 ∧
    magic_number / 65536 % 256 = 85 ∧ magic_number / 16777216 = 70 := by
  unfold magic_number; decide

theorem fixed_header_size : 4 + (4 + 8 + 8) = 24 ∧ 4 + 8 = 12 := by omega

def product_of_shape : List Nat → Nat
  | [] => 1
  | d :: rest => d * product_of_shape rest

theorem product_distributes (a b : List Nat) :
    product_of_shape (a ++ b) = product_of_shape a * product_of_shape b := by
  induction a with
  | nil => simp [product_of_shape]
  | cons d rest ih => simp [product_of_shape, ih, Nat.mul_assoc]

def byte_count_for_blocks (elems block_elems block_bytes : Nat) : Option Nat :=
  if elems % block_elems = 0 then some (elems / block_elems * block_bytes) else none

theorem whole_blocks_give_bytes (k be bb : Nat) (hpos : 0 < be) :
    byte_count_for_blocks (k * be) be bb = some (k * bb) := by
  simp only [byte_count_for_blocks, if_pos (Nat.mul_mod_left k be), Nat.mul_div_cancel k hpos]

theorem partial_block_gives_none (e be bb : Nat) (hmod : e % be ≠ 0) :
    byte_count_for_blocks e be bb = none := by
  simp only [byte_count_for_blocks, if_neg hmod]

theorem fused_q2_expert_bytes : byte_count_for_blocks 262144 64 18 = some 73728 := by decide

def round_up_to (pos align : Nat) : Nat := (pos + align - 1) / align * align

theorem alignment_properties (pos a : Nat) (hpos : 0 < a) :
    pos ≤ round_up_to pos a ∧ round_up_to pos a < pos + a ∧ round_up_to pos a % a = 0 := by
  unfold round_up_to
  have hdm : a * ((pos + a - 1) / a) + (pos + a - 1) % a = pos + a - 1 := Nat.div_add_mod ..
  have hmod_lt : (pos + a - 1) % a < a := Nat.mod_lt _ hpos
  have hcomm : (pos + a - 1) / a * a = a * ((pos + a - 1) / a) := Nat.mul_comm ..
  refine ⟨?_, ?_, ?_⟩
  · -- pos ≤ (pos + a - 1) / a * a
    rw [hcomm]; omega
  · -- (pos + a - 1) / a * a < pos + a
    rw [hcomm]; omega
  · -- (pos + a - 1) / a * a % a = 0
    exact Nat.mul_mod_left _ a

theorem align32_fixed_point (k : Nat) : round_up_to (32 * k) 32 = 32 * k := by
  unfold round_up_to; omega

private def type_table : List (Nat × String) :=
  [(0, "F32"), (1, "F16"), (2, "Q4_0"), (8, "Q8_0"), (30, "BF16"),
   (31, "Q4_0_8_8"), (41, "Q4_0_8_8"), (42, "Q2_0")]

def ggml_type_label (id : Nat) : String :=
  match type_table.find? (fun p => p.1 == id) with
  | some (_, name) => name
  | none => "unknown"

theorem type_31_41_name_collision : ggml_type_label 31 = ggml_type_label 41 ∧ (31 : Nat) ≠ 41 :=
  ⟨by decide, by omega⟩

theorem q2_0_at_id_42 : ggml_type_label 42 = "Q2_0" := by decide

theorem id_range_nodup : (List.range 43).Nodup := by decide

end Ref.GgufReader

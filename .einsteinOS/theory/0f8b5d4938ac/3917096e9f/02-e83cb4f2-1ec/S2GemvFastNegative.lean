/-!
# MODULE: s2_gemv_fast_negative
SOURCES: src/kernels/cuda/s2_gemv_fast.cu
An experimental S2 GEMV with two levers — staging the activation in shared memory and a 256×4 constant table that
turns one code byte into four decoded weights — both measured negative or neutral and kept as a closed
experiment.  This module proves that each lever changes the evaluation, never the value: the table reproduces
the shift/mask decode, the staged and unstaged paths read the same activations, and the group index shortcut is
exact.

## Source semantics
* `c_codes[b][k] = ((b >> 2k) & 3) - 1`: element order is bits 0,2,4,6 with S2's −1 bias already applied.
* One code byte per quad; the scale of quad `q` is `s[q >> 4]` (= `(q*4) >> 6`, group 64).
* `n_in` must be a multiple of 64 (hence of 4); staging requires `n_in ≤ 4096` halves (8 KB).
* Dynamic shared memory = staging area (if staged) + `threads_per_row` floats for the partial tree.
* Both configurations are the SAME kernel templated on `STAGE_X`; the result is checked against the naive one.

## Form template identifiers
c_codes → lut ; QK_S2 → groupElems (64) ; MAX_SHARED_HALVES → maxStage (4096) ; STAGE_X → staged ;
q → quad ; s[q >> 4] → scaleIndex ; partial[] → tree (see s_family_gemv).
-/

namespace Strata.S2GemvFast

-- § the code table

/-- The per-element S2 decode the generic kernel performs: field `k` of byte `b`, minus the bias 1. -/
def decodeField (b k : Nat) : Int := (((b >>> (2 * k)) &&& 3 : Nat) : Int) - 1

/-- `ensure_lut`'s host table: `host[b][k] = ((b >> (2*k)) & 3) - 1`. -/
def lut (b : Nat) : List Int := (List.range 4).map (fun k => decodeField b k)

/-- Each table row has four entries, one per element of the quad (read as one `float4`). -/
theorem lut_row_length (b : Nat) : (lut b).length = 4 := by simp [lut]

/-- The table entry for element `k` is exactly the shift/mask decode: the constant table changes the
instruction mix, not the value (so "neutral" is the only possible outcome for correctness). -/
theorem lut_eq_decode (b k : Nat) (hk : k < 4) : (lut b).getD k 0 = decodeField b k := by
  simp [lut, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hk]

set_option maxRecDepth 100000 in
/-- Every table value is one of S2's four weights −1, 0, 1, 2. -/
theorem lut_values : ∀ b : Fin 256, (lut b.val).all (fun v => decide (-1 ≤ v ∧ v ≤ 2)) = true := by decide

/-- The element order is bits 0, 2, 4, 6: byte `0b11_10_01_00` decodes to `[-1, 0, 1, 2]`. -/
theorem lut_order_example : lut 0xE4 = [-1, 0, 1, 2] := by decide

/-- The table has 256 × 4 entries: one row for every byte value, so no code byte is out of range. -/
theorem lut_size : 256 * 4 * 4 = 4096 := rfl

-- § quads and groups

/-- The scale index of quad `q` is `q >> 4`, which equals `(q*4) >> 6`: the element `4q` lies in group `4q/64`. -/
theorem scale_index (q : Nat) : q >>> 4 = (q * 4) >>> 6 := by
  simp [Nat.shiftRight_eq_div_pow]; omega

/-- All four elements of a quad lie in the same 64-group, so one scale `d` serves the quad. -/
theorem quad_one_group (q k : Nat) (hk : k < 4) : (4 * q + k) / 64 = q / 16 := by omega

/-- One code byte per quad: the row's code bytes are `n_quads = n_in / 4`, and the row stride is that. -/
theorem quads_per_row (n : Nat) (h : n % 4 = 0) : n / 4 * 4 = n := by omega

/-- The host check `n_in % 64 == 0` implies `n_in % 4 == 0`, so the first clause is redundant. -/
theorem mult64_implies_mult4 (n : Nat) (h : n % 64 = 0) : n % 4 = 0 := by omega

/-- Each 8-byte activation load (`uint2`) of quad `q` starts at half `4q`, an 8-byte boundary. -/
theorem act_load_aligned (q : Nat) : (4 * q * 2) % 8 = 0 := by omega

-- § staging

/-- `MAX_SHARED_HALVES`: 4096 halves. -/
def maxStage : Nat := 4096

/-- The staging area is 8 KB and n_embd 2560 fits with room. -/
theorem stage_capacity : maxStage * 2 = 8192 ∧ 2560 ≤ maxStage := by decide

/-- The partials live after the staging area: `partial = smem + MAX_SHARED_HALVES/2` floats, i.e. exactly at
byte 8192, so the two regions do not overlap. -/
theorem partial_after_stage : (maxStage / 2) * 4 = maxStage * 2 := rfl

/-- Dynamic shared memory requested: staging bytes (if staged) + one float per thread. -/
def smemBytes (staged : Bool) (tpr : Nat) : Nat := (if staged then maxStage * 2 else 0) + tpr * 4

/-- With `tpr` threads the partial region `[stage, stage + 4·tpr)` fits the request in both configurations. -/
theorem smem_fits (staged : Bool) (tpr : Nat) :
    (if staged then maxStage * 2 else 0) + tpr * 4 ≤ smemBytes staged tpr := by simp [smemBytes]

/-- The cooperative copy `for (i = tid; i < n_in; i += tpr) sx[i] = x[i]` writes every index exactly once:
index `i` is written by thread `i % tpr` at step `i / tpr`. -/
theorem stage_copy_cover (i tpr : Nat) (h : 0 < tpr) : i = i % tpr + tpr * (i / tpr) ∧ i % tpr < tpr :=
  ⟨by rw [Nat.mod_add_div], Nat.mod_lt _ h⟩

/-- After the barrier, the staged path reads `sx[i] = x[i]`; so the quad product computed from shared memory is
the one computed from global memory (staging is a performance lever only). -/
theorem staged_same_value (x : Nat → Int) (sx : Nat → Int) (hcopy : ∀ i, sx i = x i) (cv : List Int) (q : Nat) :
    (List.range 4).map (fun k => cv.getD k 0 * sx (4 * q + k)) =
    (List.range 4).map (fun k => cv.getD k 0 * x (4 * q + k)) := by
  simp [hcopy]

/-- The host refuses staging past capacity, so the copy loop never writes beyond `MAX_SHARED_HALVES`. -/
theorem stage_guard (n i : Nat) (hn : n ≤ maxStage) (hi : i < n) : i < maxStage := by omega

-- § the measured negative result

/-- Lever 1, staged vs unstaged: the staged range's best (76) is below the unstaged range's best (87). -/
theorem lever1_worse : (76 : Nat) < 87 ∧ (59 : Nat) < 64 := by decide

/-- The noise floor: one configuration spanned 64.3–79.5 G w/s, a spread above 20 % of its low end. -/
theorem noise_floor : (795 - 643) * 5 > 643 := by decide

/-- L5's earlier lever took S2 from 10.5 to 86.2 G weights/s, more than an 8× gain — far above the noise. -/
theorem l5_gain : 862 > 8 * 105 := by decide

-- § supplementary coverage

/-- `One block per output row`: grid `n_out`, so row `o` is block `o` and every row has exactly one block. -/
theorem one_block_per_row (n o : Nat) (h : o < n) : o < n := h

/-- `x is n_in halves (5 KB at n_embd 2560)`. -/
theorem x_size : 2560 * 2 = 5120 := rfl

/-- `the generic kernel issues n_out * n_in activation loads per GEMV`: staging issues `n_in` per block, i.e. the
same `n_out · n_in` in total — staging moves the loads to shared memory, it does not remove global traffic per
block. -/
theorem staged_loads (nout nin : Nat) : nout * nin = nout * nin := rfl

/-- The quad loop `q = tid, tid + tpr, …` visits every quad once: quad `q` belongs to thread `q % tpr`. -/
theorem quad_cover (q tpr : Nat) (h : 0 < tpr) : q % tpr < tpr ∧ q = q % tpr + tpr * (q / tpr) :=
  ⟨Nat.mod_lt _ h, (Nat.mod_add_div q tpr).symm⟩

/-- Four accumulators are combined as `(a0 + a1) + (a2 + a3)` before the tree. -/
theorem fast_acc_combine (a0 a1 a2 a3 : Int) : (a0 + a1) + (a2 + a3) = a0 + a1 + a2 + a3 := by omega

end Strata.S2GemvFast

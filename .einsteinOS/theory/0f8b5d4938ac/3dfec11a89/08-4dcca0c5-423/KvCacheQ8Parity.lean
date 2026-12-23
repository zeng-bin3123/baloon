/-!
# MODULE: kv_cache_q8_parity
SOURCES: src/kernels/kv_q8_parity.cpp
Parity test of the INT8 KV-cache append and gather against a host reference and against the FP16 cache:
random K/V cells appended at shuffled positions through a non-identity page table, codes and scales
compared bitwise, the INT8 gather compared bitwise with host dequantization, and the INT8-vs-FP16 error
bounded by half a quantization step plus both sides' fp16 rounding.

## Source semantics
* Page size 64, 8 pages, 512 cells; page table `table[i] = (5i + 3) mod 8`, a non-identity permutation.
* Physical row of (pos, head h) = `(table[pos/P]·H + h)·P + pos mod P`.
* 475 cells filled (37 left empty); group scale category: n mod 7 = 0 → 1e-3, else n mod 11 = 0 → 40,
  else 1; every 13th cell has an all-zero first K group.
* Group of 64: `sf = f16(amax/127)`, `q = clamp(round(x/sf), −127, 127)` (0 when sf = 0); gather emits
  `f16(q·sf)`.
* Error bound: `|x − q·sf| ≤ sf/2` (no clamp), plus 2 × 127/2048 steps of fp16 rounding: 0.624 steps.
* Step arrays have `kStepCount = 4` entries: append {pos, pos+1, 0, 0}, gather {0, 0, 0, n_ids}.

## Form template identifiers
* `table` → `pageTable`; `row` → `physRow`; `KV_Q8_GROUP` → 64
* quantization → `quant`; error budget → `budgetMilli`
-/

namespace KvCacheQ8Parity

-- § the page table

def pageTable : List Nat := (List.range 8).map fun i => (i * 5 + 3) % 8

/-- The page table is a permutation of the 8 pages … -/
theorem table_perm : pageTable.Nodup ∧ pageTable.length = 8 ∧ pageTable.all (· < 8) = true := by decide

/-- … and not the identity, so a kernel ignoring it is caught. -/
theorem table_not_identity : pageTable ≠ List.range 8 ∧ pageTable = [3, 0, 5, 2, 7, 4, 1, 6] := by decide

def physRow (table : List Nat) (H P pos h : Nat) : Nat := (table.getD (pos / P) 0 * H + h) * P + pos % P

/-- Every physical row stays inside the pool of pages·H·P rows. -/
theorem phys_row_bound (H P pos h pages t : Nat) (hP : 0 < P) (hh : h < H) (ht : t < pages) :
    (t * H + h) * P + pos % P < pages * H * P := by
  have h1 : t * H + h + 1 ≤ pages * H := by
    have : (t + 1) * H ≤ pages * H := Nat.mul_le_mul_right _ ht
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have h2 : (t * H + h + 1) * P ≤ pages * H * P := Nat.mul_le_mul_right _ h1
  have h3 : pos % P < P := Nat.mod_lt _ hP
  rw [Nat.add_mul, Nat.one_mul] at h2; omega

/-- 8 pages of 64 cells: 512 cells, 475 filled, 37 empty. -/
theorem fill_counts : 8 * 64 = 512 ∧ 512 - 37 = 475 := by decide

-- § fixture scale categories (1 = small 1e-3, 2 = large 40, 0 = unit)

def category (n : Nat) : Nat := if n % 7 = 0 then 1 else if n % 11 = 0 then 2 else 0

/-- Cell 77 is a multiple of both 7 and 11 and gets the SMALL scale: 7 takes precedence. -/
theorem seven_precedes : category 77 = 1 ∧ category 11 = 2 ∧ category 5 = 0 := by decide

/-- Among the 475 filled cells: 68 small, 37 large, 370 unit — all three regimes occur. -/
theorem category_counts :
    ((List.range 475).filter (category · == 1)).length = 68 ∧
    ((List.range 475).filter (category · == 2)).length = 37 ∧
    ((List.range 475).filter (category · == 0)).length = 370 := by
  set_option maxRecDepth 20000 in decide

/-- 37 cells (n mod 13 = 0) carry an all-zero group, exercising sf = 0. -/
theorem zero_groups : ((List.range 475).filter (· % 13 == 0)).length = 37 := by
  set_option maxRecDepth 20000 in decide

-- § quantization (non-negative integer model of x / sf)

def quant (x sf : Nat) : Nat := if sf = 0 then 0 else (x + sf / 2) / sf

/-- A zero scale gives code 0, so an all-zero group decodes to zeros. -/
theorem zero_scale (x : Nat) : quant x 0 = 0 := by simp [quant]

/-- Round-to-nearest error is at most half a step: `|x − q·sf| ≤ sf/2`. -/
theorem half_step (x sf : Nat) (hs : 0 < sf) :
    quant x sf * sf ≤ x + sf / 2 ∧ x + sf / 2 < quant x sf * sf + sf := by
  unfold quant
  rw [if_neg (Nat.ne_of_gt hs)]
  have e := Nat.div_add_mod (x + sf / 2) sf
  have m := Nat.mod_lt (x + sf / 2) hs
  rw [Nat.mul_comm]
  generalize sf * ((x + sf / 2) / sf) = P at e ⊢
  omega

/-- With |x| ≤ 127·sf the rounded code is at most 127: the clamp never fires and the half-step bound
holds unclamped. -/
theorem no_clamp (x sf : Nat) (hs : 0 < sf) (hx : x ≤ 127 * sf) : quant x sf ≤ 127 := by
  unfold quant
  rw [if_neg (Nat.ne_of_gt hs)]
  have : (x + sf / 2) / sf < 128 := by
    rw [Nat.div_lt_iff_lt_mul hs]; omega
  omega

-- § error budget

/-- The budget in units of 1/2048 step: half a step (1024) plus two fp16 roundings of 127 each = 1278,
i.e. 0.624 steps (624 thousandths). -/
theorem budget : 1024 + 2 * 127 = 1278 ∧ 1278 * 1000 / 2048 = 624 := by decide

/-- A group is 64 values; head_dim/64 groups per head, one fp16 scale each. -/
theorem group_scale_bytes (D : Nat) (hD : D % 64 = 0) : D / 64 * 64 = D := by omega

-- § step arrays

def kStepCount : Nat := 4
def appendStep (pos : Nat) : List Nat := [pos, pos + 1, 0, 0]
def gatherStep (n : Nat) : List Nat := [0, 0, 0, n]

/-- Both step arrays fill all `kStepCount` slots; append writes one cell [pos, pos+1). -/
theorem step_shapes (p n : Nat) : (appendStep p).length = kStepCount ∧ (gatherStep n).length = kStepCount ∧
    (appendStep p).getD 1 0 - (appendStep p).getD 0 0 = 1 := by
  simp [appendStep, gatherStep, kStepCount]

/-- Each gather trial selects between 1 and 200 ids. -/
theorem trial_ids (r : Nat) : 1 ≤ 1 + r % 200 ∧ 1 + r % 200 ≤ 200 := by
  have := Nat.mod_lt r (show 0 < 200 by decide); omega

end KvCacheQ8Parity

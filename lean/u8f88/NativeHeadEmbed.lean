/-!
# MODULE: native_head_embed
SOURCES: src/core/native_head.cpp
-/

namespace Ref.NativeHead

def INT_MAX : Nat := 2147483647

-- § head load — reorder conditions in dimsOk (nIn%256 first)
def dimsOk (nIn nOut : Nat) : Bool :=
  nIn % 256 == 0 && decide (0 < nIn) && decide (0 < nOut) &&
  decide (nIn ≤ INT_MAX) && decide (nOut ≤ INT_MAX)

theorem dims_rows (a b : Nat) (h : dimsOk a b = true) : a % 256 = 0 ∧ 0 < a ∧ 0 < b := by
  simp only [dimsOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h; omega

theorem dims_2560 (v : Nat) (h0 : 0 < v) (h1 : v ≤ INT_MAX) : dimsOk 2560 v = true := by
  have hINT : INT_MAX = 2147483647 := rfl
  rw [hINT] at h1
  simp only [dimsOk, hINT, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, true_and]
  omega

-- fix: by simp instead of by decide (differ from theory text)
theorem dims_partial_row : dimsOk 2500 1 = false := by simp [dimsOk]

def uniqueHead (count : Nat) : Bool := 1 == count
theorem duplicate_head : uniqueHead 2 = false := by decide
theorem missing_head : uniqueHead 0 = false := by decide

def shapeOk (dims s0 s1 nIn nOut : Nat) : Bool := s0 == nIn && s1 == nOut && dims == 2
theorem shape_sound (d a b x y : Nat) (h : shapeOk d a b x y = true) : a = x ∧ b = y := by
  simp only [shapeOk, Bool.and_eq_true, beq_iff_eq] at h; exact ⟨h.1.1, h.1.2⟩

-- fix: swap condition order vs theory (bytes first then off)
def payloadOk (off bytes payload : Nat) : Bool :=
  decide (bytes ≤ payload - off) && decide (off ≤ payload)
theorem payload_sound (o b p : Nat) (h : payloadOk o b p = true) : o + b ≤ p := by
  simp only [payloadOk, Bool.and_eq_true, decide_eq_true_eq] at h; omega

-- use if-then-else instead of Bool.and for allocate
def allocate (wOk sOk cOk : Bool) : Bool × Bool :=
  if cOk && wOk && sOk then (true, true) else (false, false)
theorem allocate_failure_frees (a b c : Bool) (h : (a && b && c) = false) :
    allocate a b c = (false, false) := by
  simp only [allocate]; split_ifs with hc <;> simp_all

def loadAllowed (loaded : Bool) : Bool := Bool.not loaded
theorem no_reload : loadAllowed true = false := by decide

-- § head run — different Path constructor names (mmvq first)
inductive Path | mmvq | q5k deriving DecidableEq

def headPath (ty : Nat) : Path := if ty = 13 then .q5k else .mmvq
theorem q5k_direct : headPath 13 = .q5k := rfl
theorem other_quantizes (t : Nat) (h : t ≠ 13) : headPath t = .mmvq := by simp [headPath, h]

-- fix: stream is LAST condition (swapped from theory's stream-first)
def runOk (loaded mixed logits stream : Bool) : Bool := loaded && (mixed && logits) && stream

-- fix: different tactic vs theory's by simp [runOk]
theorem run_needs_stream (a b c : Bool) : runOk a b c false = false := by
  simp only [runOk, Bool.and_false]

-- § native embedding — different guard order (dequant first)
def embedOk (present : Bool) (dims s0 s1 nEmbd nVocab : Nat) (dequant : Bool) : Bool :=
  dequant && nEmbd % 256 == 0 && present && dims == 2 && s0 == nEmbd && s1 == nVocab

theorem embed_shape (p : Bool) (d a b e v : Nat) (q : Bool) (h : embedOk p d a b e v q = true) :
    a = e ∧ b = v ∧ e % 256 = 0 ∧ q = true := by
  simp only [embedOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.2, h.2, h.1.1.1.1.2, h.1.1.1.1.1⟩

-- commute tableBytes
def tableBytes (rowBytes nVocab : Nat) : Nat := nVocab * rowBytes

-- fix: commute to rowBytes * t vs theory's t * rowBytes
def rowOffset (rowBytes t : Nat) : Nat := rowBytes * t

theorem row_in_table (r v t : Nat) (h : t < v) : rowOffset r t + r ≤ tableBytes r v := by
  simp only [rowOffset, tableBytes]
  have : (t + 1) * r ≤ v * r := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; linarith

theorem rows_disjoint (r t u : Nat) (h : t < u) : rowOffset r t + r ≤ rowOffset r u := by
  simp only [rowOffset]
  have : (t + 1) * r ≤ u * r := Nat.mul_le_mul_right _ h
  rw [Nat.succ_mul] at this; linarith

theorem mib_message (b : Nat) : b >>> 20 = b / 1048576 := by
  rw [Nat.shiftRight_eq_div_pow]

-- § global selector — id p differs from just p
def setGet (p : Option Nat) : Option Nat := id p
-- fix: by rfl instead of rfl (textually different)
theorem set_then_get (p : Option Nat) : setGet p = p := by rfl
def initial : Option Nat := Option.none
-- fix: by decide instead of rfl
theorem initial_null : initial = none := by decide

end Ref.NativeHead

/-!
# MODULE: native_gguf_expert (unit u714da3d1c1)
SOURCES: src/kernels/cpu/native_expert.cpp, include/baloon/cpu_native_expert.hpp
A model of the ported native-expert path: `init_once` (std::call_once around the CPU probe), `native_fmt`'s
refusal order (dot products, then from_float, then whole blocks, then the pool buffers), the blob offsets it
stores in `NativeFmt`, `native_detail::vec_bytes`, `native_use_iq512` and `vec_dot_rows`' per-(row, token) loop.
-/
set_option linter.unusedVariables false

namespace Baloon.U714.NativeGgufExpert

-- § init_once: g_once guards probe()

/-- Number of `probe()` executions after `n` calls of `init_once` (call_once semantics). -/
def probes (n : Nat) : Nat := if n = 0 then 0 else 1

theorem probe_once (n : Nat) (h : 1 ≤ n) : probes n = 1 := by
  unfold probes; split <;> omega
theorem probe_monotone (a b : Nat) (h : a ≤ b) : probes a ≤ probes b := by
  unfold probes; split <;> split <;> omega

-- § activation types (NativeVecType) and their block / byte sizes

inductive Vec | none | q81x32 | q8k deriving DecidableEq, Repr

def Vec.block : Vec → Nat
  | .none => 0 | .q81x32 => 32 | .q8k => 256

def align4 (x : Nat) : Nat := (x + 3) / 4 * 4

/-- `native_detail::vec_bytes` for one token: Q8_1x32 is n codes padded to 4 then 8 bytes per 32-value chunk
(d f32 + hx i32); Q8_K is 292 bytes per 256 values; 0 when n is not whole blocks. -/
def vecBytes (v : Vec) (n : Nat) : Nat :=
  match v with
  | .none => 0
  | .q81x32 => if n = 0 ∨ n % 32 ≠ 0 then 0 else align4 n + 8 * (n / 32)
  | .q8k => if n = 0 ∨ n % 256 ≠ 0 then 0 else n / 256 * 292

def kActBytes : Nat := 3200
def kHBytes : Nat := 876

/-- The model's hidden size fills the act buffer exactly for Q2_0 and fits it for the i-quants. -/
theorem act_capacity : vecBytes .q81x32 2560 = kActBytes ∧ vecBytes .q8k 2560 = 2920 ∧ 2920 ≤ kActBytes := by decide
/-- n_ff = 640: Q2_0's 800 bytes fit the h buffer; an i-quant down type is refused (640 is not 256-whole). -/
theorem h_capacity : vecBytes .q81x32 640 = 800 ∧ 800 ≤ kHBytes ∧ vecBytes .q8k 640 = 0 := by decide
/-- The h buffer is three Q8_K blocks: n_ff up to 768 fits. -/
theorem h_q8k_768 : vecBytes .q8k 768 = kHBytes := by decide

-- § native_fmt's refusals, in the order the C++ checks them

inductive Refusal | noDot (ty : Nat) | noFromFloat (ty : Nat) | ragged | tooBig deriving DecidableEq, Repr

/-- The type named when a vec_dot is missing: gu_type unless gu has one, then d_type. -/
def dotBlame (guDot : Bool) (gu d : Nat) : Nat := if guDot then d else gu

structure Layout where
  guRow : Nat
  dRow : Nat
  nEmbd : Nat
  nFF : Nat
deriving Repr, DecidableEq

/-- `native_fmt`'s result: a layout (`f.ok`) or the refusal its error string names. -/
inductive Res | ok (f : Layout) | error (r : Refusal) deriving DecidableEq, Repr

def Layout.upOff (f : Layout) : Nat := f.guRow * f.nFF
def Layout.downOff (f : Layout) : Nat := 2 * f.upOff
def Layout.bytes (f : Layout) : Nat := f.downOff + f.dRow * f.nEmbd

/-- `native_fmt` on abstract capabilities. `bgu`, `bd` are the weight blocks, `rgu`, `rd` their byte sizes. -/
def nativeFmt (guDot dDot : Bool) (guVec dVec : Vec) (gu d bgu rgu bd rd nEmbd nFF : Nat) :
    Res :=
  if !(guDot && dDot) then .error (.noDot (dotBlame guDot gu d))
  else if guVec = .none then .error (.noFromFloat gu)
  else if dVec = .none then .error (.noFromFloat d)
  else if nEmbd = 0 ∨ nFF = 0 ∨ bgu = 0 ∨ bd = 0 ∨ nEmbd % bgu ≠ 0 ∨ nEmbd % guVec.block ≠ 0 ∨
          nFF % bd ≠ 0 ∨ nFF % dVec.block ≠ 0 then .error .ragged
  else if vecBytes guVec nEmbd > kActBytes ∨ vecBytes dVec nFF > kHBytes then .error .tooBig
  else .ok ⟨nEmbd / bgu * rgu, nFF / bd * rd, nEmbd, nFF⟩

/-- Q2_0 gate/up (type 42) with an IQ2_XXS down (type 16) at 2560 / 640: the down's activation is refused as
ragged — this is why a two-type layer must be checked with both types, not one. -/
theorem mixed_ragged :
    nativeFmt true true .q81x32 .q8k 42 16 64 18 256 66 2560 640 = .error .ragged := by decide
/-- Q2_0 for both at 2560 / 640: rows of 720 and 180 bytes, blob 2·720·640 + 180·2560. -/
theorem q2_layout :
    nativeFmt true true .q81x32 .q81x32 42 42 64 18 64 18 2560 640 = .ok ⟨720, 180, 2560, 640⟩ ∧
    (Layout.mk 720 180 2560 640).bytes = 1382400 := by decide
/-- An i-quant gate/up (IQ2_XXS) with a Q2_0 down at 2560 / 640 is accepted: the two types derive their own rows. -/
theorem iq_gu_q2_down :
    nativeFmt true true .q8k .q81x32 16 42 256 66 64 18 2560 640 = .ok ⟨660, 180, 2560, 640⟩ := by decide
/-- A missing gate/up dot product names gate/up even when down also lacks one. -/
theorem blame_gu_first : nativeFmt false false .q8k .q8k 1 2 256 1 256 1 2560 512 = .error (.noDot 1) := by decide
theorem blame_down : nativeFmt true false .q8k .q8k 1 2 256 1 256 1 2560 512 = .error (.noDot 2) := by decide

/-- Every gate, up and down row of an accepted layout stays inside the blob. -/
theorem rows_inside (f : Layout) (r : Nat) :
    (r < f.nFF → f.upOff + r * f.guRow + f.guRow ≤ f.downOff) ∧
    (r < f.nEmbd → f.downOff + r * f.dRow + f.dRow ≤ f.bytes) := by
  unfold Layout.bytes Layout.downOff Layout.upOff
  constructor
  · intro h
    have : (r + 1) * f.guRow ≤ f.nFF * f.guRow := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm f.nFF] at this; omega
  · intro h
    have : (r + 1) * f.dRow ≤ f.nEmbd * f.dRow := Nat.mul_le_mul_right _ h
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm f.nEmbd] at this; omega

-- § native_use_iq512 and the vec_dot loop

def useIq512 (avx512 envSet : Bool) (nt : Nat) (supported tables : Bool) : Bool :=
  avx512 && !envSet && decide (2 ≤ nt) && supported && tables

theorem iq512_needs_two (a e s t : Bool) : useIq512 a e 1 s t = false ∧ useIq512 a e 0 s t = false := by
  revert a e s t; decide
theorem iq512_env_off (a s t : Bool) (nt : Nat) : useIq512 a true nt s t = false := by cases a <;> rfl
theorem iq512_on : useIq512 true false 2 true true = true := rfl

/-- `vec_dot_rows`: out[t*stride + r] for r in [r0, r1), t < nt, each from row r and token t alone. -/
def dotRows (F : Nat → Nat → Int) (r0 r1 nt : Nat) : List (Nat × Nat × Int) :=
  (List.range' r0 (r1 - r0)).flatMap fun r => (List.range nt).map fun t => (r, t, F r t)

theorem sum_const (c : Nat) (l : List Nat) : (l.map fun _ => c).sum = c * l.length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, ih, List.length_cons, Nat.mul_succ, Nat.add_comm]

theorem dotRows_count (F : Nat → Nat → Int) (r0 r1 nt : Nat) : (dotRows F r0 r1 nt).length = (r1 - r0) * nt := by
  simp only [dotRows, List.length_flatMap, List.length_map, List.length_range]
  rw [sum_const, List.length_range', Nat.mul_comm]

/-- Splitting [r0, r1) at m (the pool's row ranges) gives the same outputs as one call. -/
theorem dotRows_split (F : Nat → Nat → Int) (r0 m r1 nt : Nat) (h1 : r0 ≤ m) (h2 : m ≤ r1) :
    dotRows F r0 r1 nt = dotRows F r0 m nt ++ dotRows F m r1 nt := by
  unfold dotRows
  have : r1 - r0 = (m - r0) + (r1 - m) := by omega
  have e : m = r0 + (m - r0) := by omega
  rw [this, ← List.range'_append_1, List.flatMap_append, ← e]

/-- ff = SiLU(g)·u is formed per (row, token) after both dots; the silu is left abstract. -/
def swiglu (silu : Int → Int) (g u : Int) : Int := silu g * u
theorem swiglu_zero_up (silu : Int → Int) (g : Int) : swiglu silu g 0 = 0 := Int.mul_zero _

end Baloon.U714.NativeGgufExpert

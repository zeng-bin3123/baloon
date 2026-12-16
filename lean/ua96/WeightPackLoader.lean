/-!
Weight pack loader: segment accounting for quantized tensor planes,
chunked staging with fp16/bf16 conversion, and arena compaction.
-/
namespace Ref.WeightPackLoader

-- Segment byte totals

def srcSum (codes scales off : Nat) (fp16 : Bool) : Nat :=
  (codes + (if fp16 = true then scales / 2 else scales)) + off

def dstSum (codes scales off : Nat) : Nat := codes + scales + off

theorem seg_sums_copy (c s o : Nat) : srcSum c s o false = dstSum c s o := by
  simp only [srcSum, dstSum, if_false]

theorem seg_sums_widen (c s o : Nat) (h : s % 2 = 0) :
    dstSum c s o = srcSum c s o true + s / 2 := by
  simp only [srcSum, dstSum, ite_true]; omega

theorem widen_dst_even (elems : Nat) : (elems * 4) % 2 = 0 := by
  show (elems * 4) % 2 = 0; omega

theorem widen_out (n : Nat) (h : n % 2 = 0) : n / 2 * 4 = 2 * n := by
  have := h; omega

theorem promoted_halves (elems : Nat) : elems * 2 * 2 = elems * 4 := by
  ring

-- Chunked transfer

def chunkLen (chunk remaining : Nat) : Nat := min chunk remaining

theorem chunk_progress (chunk rem : Nat) (hc : 0 < chunk) (hr : 0 < rem) :
    0 < chunkLen chunk rem ∧ rem - chunkLen chunk rem < rem := by
  constructor <;> (unfold chunkLen; omega)

theorem chunk_even (rem done : Nat) (hr : rem % 2 = 0) (hd : done % 2 = 0) :
    chunkLen 8388608 (rem - done) % 2 = 0 ∨ rem < done := by
  simp only [chunkLen]; omega

theorem bf16_dst_contiguous (done n : Nat) (hd : done % 4 = 0) (hn : n % 4 = 0) :
    done / 2 + n / 4 * 2 = (done + n) / 2 := by
  have := hd; have := hn; omega

theorem widen_dst_contiguous (done n : Nat) (hd : done % 2 = 0) (hn : n % 2 = 0) :
    done * 2 + n / 2 * 4 = (done + n) * 2 := by
  have := hd; have := hn; omega

theorem stage_out_fits (n chunk : Nat) (h : n ≤ chunk) : n / 2 * 4 ≤ chunk * 2 := by
  have := h; omega

-- Compaction with 256-alignment

def align256 (n : Nat) : Nat := (n + 255) / 256 * 256

theorem align256_ge (n : Nat) : n ≤ align256 n := by
  simp only [align256]; omega

theorem align256_mod (n : Nat) : align256 n % 256 = 0 := by
  simp only [align256]; omega

def carve : List Nat → Nat → Nat
  | .nil, s => s
  | p :: ps, s => carve ps (s + align256 p)

theorem carve_ge : ∀ (parts : List Nat) (s : Nat), s ≤ carve parts s
  | [], _ => le_refl _
  | p :: ps, s => by
      simp only [carve]
      calc s ≤ s + align256 p := Nat.le_add_right _ _
        _ ≤ carve ps (s + align256 p) := carve_ge ps _

theorem carve_append : ∀ (xs ys : List Nat) (s : Nat), carve (xs ++ ys) s = carve ys (carve xs s)
  | [], _, _ => rfl
  | _ :: xs, ys, s => carve_append xs ys _

theorem carve_aligned : ∀ (parts : List Nat) (s : Nat), s % 256 = 0 → carve parts s % 256 = 0
  | [], _, h => h
  | p :: ps, s, h => by
      simp only [carve]
      exact carve_aligned ps _ (by have := align256_mod p; omega)

theorem row_fits (pre post : List Nat) (x : Nat) :
    carve pre 0 + align256 x ≤ carve (pre ++ x :: post) 0 := by
  rw [carve_append]; simp only [carve]
  exact carve_ge post _

theorem row_bytes_fit (pre post : List Nat) (x : Nat) :
    carve pre 0 + x ≤ carve (pre ++ x :: post) 0 := by
  have h1 := row_fits pre post x
  have h2 := align256_ge x
  linarith

-- Index row parse

def rowParsed (n : Nat) : Bool := Nat.beq n 19

theorem row_parsed_iff (n : Nat) : rowParsed n = true ↔ n = 19 := by
  constructor <;> (intro h; simp_all [rowParsed])

end Ref.WeightPackLoader

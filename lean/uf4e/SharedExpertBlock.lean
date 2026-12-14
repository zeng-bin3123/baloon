/-!
# SharedExpertBlock — scratch carving, native guards, routed+shared combination
Ported from src/kernels/cuda/shared_expert.cu for the Baloon project.
-/
namespace Baloon.SharedExpertBlock

-- § scratch carving

/-- Round up to a multiple of 16. -/
def align16 (n : Nat) : Nat :=
  let padded := n + 15
  padded / 16 * 16

/-- Alignment is a multiple of 16. -/
theorem align16_mod (n : Nat) : align16 n % 16 = 0 := by
  simp only [align16]; omega

/-- Alignment never shrinks. -/
theorem align16_ge (n : Nat) : n ≤ align16 n := by
  simp only [align16]; omega

/-- `shared_expert_scratch_bytes`. -/
def scratchBytes (nFf : Nat) : Nat :=
  let gateUp := align16 (nFf * 4) * 2
  let q80 := align16 (nFf / 32 * 34)
  let q8k := align16 (nFf / 256 * 292)
  gateUp + q80 + q8k + 32

/-- Region offsets in carving order. -/
def offUp (nFf : Nat) : Nat :=
  let sz := nFf * 4
  align16 sz

/-- Offset of the Q8_0 image. -/
def offQ80 (nFf : Nat) : Nat :=
  let base := align16 (nFf * 4)
  base * 2

/-- Offset of the Q8_K image. -/
def offQ8k (nFf : Nat) : Nat :=
  let base := align16 (nFf * 4) * 2
  base + align16 (nFf / 32 * 34)

/-- Offset of the scalar gate. -/
def offG (nFf : Nat) : Nat :=
  let base := align16 (nFf * 4) * 2 + align16 (nFf / 32 * 34)
  base + align16 (nFf / 256 * 292)

/-- Every carved region starts 16-byte aligned. -/
theorem offsets_aligned (nFf : Nat) :
    offUp nFf % 16 = 0 ∧ offQ80 nFf % 16 = 0 ∧ offQ8k nFf % 16 = 0 ∧ offG nFf % 16 = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [offUp, offQ80, offQ8k, offG, align16] <;> omega

/-- The scalar gate slot plus its 32-byte tail ends exactly at the scratch size. -/
theorem scratch_end (nFf : Nat) : offG nFf + 32 = scratchBytes nFf := by
  simp only [offG, scratchBytes, align16]

/-- For n_ff = 640 the scratch is 6432 bytes. -/
theorem scratch_640 : scratchBytes 640 = 6432 := by
  rfl

/-- n_ff = 640 is a multiple of 32 but not 256: Q8_K is structurally impossible. -/
theorem down_q8k_impossible_640 : 640 % 32 = 0 ∧ 640 % 256 ≠ 0 := by
  exact ⟨by decide, by decide⟩

-- § native path guards

/-- Token-count guard of `shared_expert_multi`. -/
def tokensOk (n : Nat) : Bool :=
  decide (n ≥ 1 ∧ n ≤ 8)

/-- Valid token counts are exactly 1..8. -/
theorem tokensOk_iff (n : Nat) : tokensOk n = true ↔ (1 ≤ n ∧ n ≤ 8) := by
  simp [tokensOk]

/-- A native projection is used when any of gate/up/down is natively supported. -/
def nativeProjection (g u d : Bool) : Bool :=
  let ud := u || d
  g || ud

/-- Without any native projection the legacy SwiGLU is used. -/
theorem legacy_when_none : nativeProjection false false false = false := by
  rfl

-- § combination

/-- Weighted accumulation `acc += w_e * part_e` in order. -/
def dotAcc : Int → List Int → List Int → Int
  | acc, [], _ => acc
  | acc, _ :: _, [] => acc
  | acc, w :: ws, p :: ps =>
    let next := acc + w * p
    dotAcc next ws ps

/-- Starting accumulator offset passes straight through. -/
theorem dotAcc_shift (ws ps : List Int) (a c : Int) :
    dotAcc (a + c) ws ps = dotAcc a ws ps + c := by
  induction ws generalizing ps a with
  | nil => rfl
  | cons w ws ih =>
    match ps with
    | [] => rfl
    | p :: ps =>
      show dotAcc (a + c + w * p) ws ps = dotAcc (a + w * p) ws ps + c
      rw [show a + c + w * p = (a + w * p) + c from by omega]
      exact ih ps (a + w * p)

/-- Final combination: routed sum plus the shared output. -/
def combine (ws ps : List Int) (shared : Int) : Int :=
  let init := shared
  dotAcc init ws ps

/-- The combination equals the routed sum plus the shared output. -/
theorem combine_eq (ws ps : List Int) (shared : Int) :
    combine ws ps shared = dotAcc 0 ws ps + shared := by
  change dotAcc shared ws ps = dotAcc 0 ws ps + shared
  have h := dotAcc_shift ws ps 0 shared
  simp only [Int.zero_add] at h; exact h

/-- With no routed experts the output is exactly the shared output. -/
theorem combine_nil (ps : List Int) (shared : Int) :
    combine [] ps shared = shared := by
  rfl

/-- The k ≤ 64 guard. -/
def kOk (k : Nat) : Bool :=
  decide (k ≥ 1 ∧ k ≤ 64)

/-- Ten routed experts pass the guard; 65 is refused. -/
theorem kOk_cases : kOk 10 = true ∧ kOk 65 = false := by
  exact ⟨rfl, rfl⟩

end Baloon.SharedExpertBlock

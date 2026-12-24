/-!
# IQuantAvx512Rows — src/kernels/cpu/iq_avx512.cpp as the repo builds and tests it
`iq512_supported` forwards to `iqgeo::supported` (types 16, 17, 18, 21, 22); `Fmt<TY>::bytes` is 66, 74, 98, 110,
82 and the integer `K` (an eighth-unit) is 1, 1, 2, 8, 1; `dot_rows_nt` advances `t0 += group_size(nt, t0)` with at
most 4 tokens per group; `scales4` fills int16 lane l with `s[scale_lane(l)]`, lane l covering values 2l and 2l+1.
-/
namespace U2120.IQuantAvx512Rows

def iqSupported (t : Nat) : Bool := [16, 17, 18, 21, 22].contains t
/-- `Fmt<TY>::bytes`. -/
def fmtBytes (t : Nat) : Nat := match t with | 16 => 66 | 17 => 74 | 18 => 98 | 21 => 110 | 22 => 82 | _ => 0
/-- `Fmt<TY>::K`: the format constant in eighths (IQ2 1/8, IQ3_XXS 2/8, IQ3_S 8/8). -/
def fmtK8 (t : Nat) : Nat := match t with | 16 => 1 | 17 => 1 | 18 => 2 | 21 => 8 | 22 => 1 | _ => 0
theorem supported_iff_sized : ∀ t, t < 64 → (iqSupported t = true ↔ 0 < fmtBytes t) := by decide
theorem supported_iff_scaled : ∀ t, t < 64 → (iqSupported t = true ↔ 0 < fmtK8 t) := by decide
theorem not_iq1m_not_q2 : iqSupported 29 = false ∧ iqSupported 42 = false := by decide
/-- The repo's layout table (`expert_layout_ns::block_bytes`) and the kernel's `Fmt::bytes` agree. -/
def layoutBytes (t : Nat) : Nat :=
  if t = 42 then 18 else if t = 16 then 66 else if t = 17 then 74 else if t = 18 then 98 else if t = 21 then 110 else if t = 22 then 82 else 0
theorem layout_agrees : ∀ t, t < 64 → iqSupported t = true → layoutBytes t = fmtBytes t := by decide

/-- `group_size(nt, t0)`. -/
def groupSize (nt t0 : Nat) : Nat := min 4 (nt - t0)
/-- The group starts the loop visits, with fuel (each step advances by ≥ 1 while t0 < nt). -/
def groupStarts : Nat → Nat → Nat → List Nat
  | 0, _, _ => []
  | fuel + 1, nt, t0 => if t0 < nt then t0 :: groupStarts fuel nt (t0 + groupSize nt t0) else []
def groupLoop (nt : Nat) : List (Nat × Nat) := (groupStarts nt nt 0).map (fun t0 => (t0, groupSize nt t0))
theorem five_tokens_loop : groupLoop 5 = [(0, 4), (4, 1)] := by decide
/-- For every window up to 32 tokens the groups cover each token once and none exceeds 4. -/
theorem loop_covers : ((List.range 33).all fun nt =>
    ((groupLoop nt).map Prod.snd).sum == nt && (groupLoop nt).all (fun g => decide (1 ≤ g.2 ∧ g.2 ≤ 4))) = true := by decide

/-- Lane l of `scales4` holds values 2l, 2l+1; both lie in the 16-value quarter whose scale it reads. -/
theorem lane_values_share_scale : ∀ l, l < 32 → (2 * l) / 16 = l / 8 ∧ (2 * l + 1) / 16 = l / 8 := by decide

theorem maddubs (g1 g2 : Nat) (y1 y2 : Int) (h1 : g1 ≤ 62) (h2 : g2 ≤ 62) (a1 : -128 ≤ y1) (b1 : y1 ≤ 128) (a2 : -128 ≤ y2) (b2 : y2 ≤ 128) :
    -32768 ≤ (g1 : Int) * y1 + g2 * y2 ∧ (g1 : Int) * y1 + g2 * y2 ≤ 32767 := by
  have n1 : (0 : Int) ≤ g1 := Int.natCast_nonneg g1
  have n2 : (0 : Int) ≤ g2 := Int.natCast_nonneg g2
  have l1 := Int.mul_le_mul_of_nonneg_left a1 n1
  have u1 := Int.mul_le_mul_of_nonneg_left b1 n1
  have l2 := Int.mul_le_mul_of_nonneg_left a2 n2
  have u2 := Int.mul_le_mul_of_nonneg_left b2 n2
  generalize (g1 : Int) * y1 = p1 at *
  generalize (g2 : Int) * y2 = p2 at *
  omega

end U2120.IQuantAvx512Rows

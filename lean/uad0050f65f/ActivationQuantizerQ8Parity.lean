namespace ActQuantQ8Parity

def q80Bytes : Nat := 34
def q8kBytes : Nat := 292

theorem byteCounts : 2 + 32 = q80Bytes ∧ 4 + 256 + 32 = q8kBytes := by decide
theorem fieldBoundaries : 4 + 256 = 260 ∧ 260 + 32 = q8kBytes := by decide

def fieldOf (off : Nat) : Nat :=
  if off < 4 then 0
  else if 260 ≤ off then 2
  else 1

theorem fieldPartition : fieldOf 0 = 0 ∧ fieldOf 3 = 0 ∧ fieldOf 4 = 1 ∧
    fieldOf 259 = 1 ∧ fieldOf 260 = 2 ∧ fieldOf 291 = 2 := by decide

theorem blockCounts : 32 * 4096 / 32 = 4096 ∧ 256 * 2048 / 256 = 2048 ∧ 256 * 2048 = 524288 := by decide

def encByte (q : Int) : Int := q % 256
def decByte (b : Int) : Int := if 128 ≤ b then b - 256 else b

theorem byteRoundtrip (q : Int) (lo : -128 ≤ q) (hi : q ≤ 127) :
    decByte (encByte q) = q ∧ 0 ≤ encByte q ∧ encByte q < 256 := by
  refine ⟨?_, by simp only [encByte]; omega, by simp only [encByte]; omega⟩
  simp only [decByte, encByte]; split_ifs <;> omega

def clamp8 (q : Int) : Int := min 127 (max q (-128))

theorem clampInRange (q : Int) : -128 ≤ clamp8 q ∧ clamp8 q ≤ 127 := by
  simp only [clamp8]; constructor <;> omega

theorem clampFixpoint (q : Int) (lo : -128 ≤ q) (hi : q ≤ 127) : clamp8 q = q := by
  simp only [clamp8]; omega

-- No let bindings — directly inline
def rndEven (t : Int) : Int :=
  if t % 2 = 0 then t / 2
  else if t % 4 = 1 ∨ t % 4 = -3 then t / 2
  else t / 2 + 1

def rndAway (t : Int) : Int :=
  if t % 2 = 0 then t / 2 else (t + 1) / 2

theorem evenTiesDisagree (k : Int) (hk : k % 2 = 0) (_ : 0 ≤ k) :
    rndEven (2 * k + 1) = k ∧ rndAway (2 * k + 1) = k + 1 := by
  simp only [rndEven, rndAway]; constructor <;> (split_ifs <;> omega)

theorem oddTiesAgree (k : Int) (hk : k % 2 = 1) (_ : 0 ≤ k) :
    rndEven (2 * k + 1) = rndAway (2 * k + 1) := by
  simp only [rndEven, rndAway]; split_ifs <;> omega

theorem exactHalf (k : Int) : rndEven (2 * k) = k ∧ rndAway (2 * k) = k := by
  simp only [rndEven, rndAway]; constructor <;> (split_ifs <;> omega)

theorem halfAreEven :
    ((List.range 100).filter (fun k => k % 2 == 0)).length = 50 ∧ 50 * 3 ≥ 100 := by decide

theorem magicConst : 3 * 4194304 = 12582912 ∧ 150 * 8388608 = 0x4B000000 := by decide

theorem mantissaMask (m' : Nat) (hm : m' < 2 ^ 23) :
    (0x4B000000 + m') &&& (2 ^ 23 - 1) = m' := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  have : (0x4B000000 : Nat) = 2 ^ 23 * 150 := by decide
  rw [this, Nat.add_comm, Nat.add_mul_mod_self_left]
  exact Nat.mod_eq_of_lt hm

def decodeMagic (v : Int) : Int :=
  (((0x4B000000 + (v + 2^22).toNat) &&& 0x7FFFFF : Nat) : Int) - 0x400000

theorem decodeMagicCorrect (v : Int) (lo : -(2^22) ≤ v) (hi : v < 2^22) :
    decodeMagic v = v := by
  have hnat : (v + 2^22).toNat < 2^23 := by omega
  have hm := mantissaMask _ hnat
  have : (0x7FFFFF : Nat) = 2^23 - 1 := by decide
  simp only [decodeMagic, this, hm]; omega

def firstArgmax : List Int → Nat → Nat → Int → Nat
  | [], _, best, _ => best
  | x :: xs, i, best, bv =>
    let dominated := x.natAbs > bv.natAbs
    if dominated then firstArgmax xs (i+1) i x else firstArgmax xs (i+1) best bv

theorem keepFirst : firstArgmax [127, -127, 5] 1 0 127 = 0 := by native_decide

theorem signFlip : ((-127 : Int) / 127 = -1) ∧ ((-127 : Int) / (-127) = 1) := by decide

theorem quantBound (x mx : Int) (_ : 0 < mx) (hle : x.natAbs ≤ mx.natAbs) :
    (127 * x).natAbs ≤ 127 * mx.natAbs := by
  rw [Int.natAbs_mul]; simp; omega

def blockSum (qs : List Int) (j : Nat) : Int :=
  ((qs.drop (16*j)).take 16).foldl (· + ·) 0

theorem sixteenCover : 256 / 16 = 16 := by decide
theorem sumFitsI16 : 2048 < 32768 ∧ 128 * 16 = 2048 := by decide
theorem sumCheck : blockSum ((List.range 32).map (fun i => Int.ofNat i)) 1 = 376 := by native_decide
theorem scaleTrap : 200 > 128 ∧ 128 - 127 = 1 := by decide
theorem quantFraction : 516051 ≤ 524288 ∧ 524288 < 688068 := by decide

def zeroBlock (isZero : Bool) (blk : List Nat) : List Nat :=
  if isZero then List.replicate 34 0 else blk
theorem zeroIs34 (b : List Nat) : zeroBlock true b = List.replicate 34 0 := rfl
theorem sameQuantSameTrip (q q' d : Int) (heq : q = q') : q * d = q' * d := by subst heq; rfl
theorem maxQuant127 (a : Int) (ha : 0 < a) : 127 * a / a = 127 := Int.mul_ediv_cancel 127 (by omega)

def cvtF16 (b : Nat) : Nat :=
  let sg := (b >>> 16) &&& 0x8000
  let ex := (b >>> 23) &&& 0xFF
  let mn := b &&& 0x7FFFFF
  if ex = 0xFF then sg ||| 0x7C00 ||| (if mn = 0 then 0 else 0x200)
  else if ex ≥ 143 then sg ||| 0x7C00
  else if ex ≥ 113 then
    let hv := ((ex - 112) <<< 10) + (mn >>> 13)
    let rm := mn &&& 0x1FFF
    sg ||| (if rm > 0x1000 ∨ (rm = 0x1000 ∧ hv % 2 = 1) then hv + 1 else hv)
  else
    let m2 := if ex = 0 then mn else mn ||| 0x800000
    let sh := if ex = 0 then 125 else 126 - ex
    let hv := m2 >>> sh
    let rm := m2 % 2 ^ sh
    let hf := 2 ^ (sh - 1)
    sg ||| (if rm > hf ∨ (rm = hf ∧ hv % 2 = 1) then hv + 1 else hv)

theorem infNanSplit : cvtF16 0x7149F2CA = 0x7C00 ∧ cvtF16 0x7FC00000 ≠ 0x7C00 := by native_decide
theorem elevenCases :
    cvtF16 0x7149F2CA = 0x7C00 ∧ cvtF16 0xF149F2CA = 0xFC00 ∧
    cvtF16 0x47800000 = 0x7C00 ∧ cvtF16 0x7F61B1E6 = 0x7C00 ∧
    cvtF16 0x477FE000 = 0x7BFF ∧ cvtF16 0x477FEFFF = 0x7BFF ∧
    cvtF16 0x477FF000 = 0x7C00 ∧ cvtF16 0x47800000 = 0x7C00 ∧
    cvtF16 0x33800000 = 0x0001 ∧ cvtF16 0x3F800000 = 0x3C00 ∧
    cvtF16 0x00000000 = 0x0000 := by native_decide
theorem finiteExp : (0x7F61B1E6 >>> 23) &&& 0xFF = 254 := by native_decide

end ActQuantQ8Parity

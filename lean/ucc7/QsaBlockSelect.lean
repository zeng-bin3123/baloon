/-!
# QsaBlockSelect — facts about baloon's own block scoring and radix top-k
Code: `src/kernels/gpu/qsa_select_native.cu` (`block_scores_kernel`, `block_topk_kernel`, `order_key`,
`qsa_block_scores`, `qsa_block_topk`). `kR = 4`, `SCORE_WARPS = 8`, `TOPK_T = 256`.
-/

namespace Baloon.Ucc7.BlockSelect

def kR : Nat := 4
def scoreWarps : Nat := 8
def topkT : Nat := 256

-- § block geometry (`n_bid = n_kv / kR`, `tail = n_kv - n_bid * kR`, `nb = n_bid + (tail > 0)`)
def nBid (nkv : Nat) : Nat := nkv / kR
def tailW (nkv : Nat) : Nat := nkv - nBid nkv * kR
def nBlocks (nkv : Nat) : Nat := nBid nkv + if tailW nkv > 0 then 1 else 0
/-- `w = b < n_bid ? kR : tail` -/
def weight (nkv b : Nat) : Nat := if b < nBid nkv then kR else tailW nkv

/-- running weight of blocks `0..n-1` -/
def weightSum (nkv : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => weightSum nkv n + weight nkv n

theorem weightSum_full (nkv n : Nat) (h : n ≤ nBid nkv) : weightSum nkv n = kR * n := by
  induction n with
  | zero => rfl
  | succ m ih =>
    have hm : m < nBid nkv := by omega
    simp only [weightSum, weight, hm, ite_true]
    rw [ih (by omega)]; simp only [kR]; omega

/-- the block weights add up to exactly `n_kv` cells, with or without a tail block -/
theorem weights_total (nkv : Nat) : weightSum nkv (nBlocks nkv) = nkv := by
  unfold nBlocks; split
  · rw [weightSum, weightSum_full nkv _ (Nat.le_refl _)]
    simp only [weight, Nat.lt_irrefl, ite_false, tailW, nBid, kR]; omega
  · rw [Nat.add_zero, weightSum_full nkv _ (Nat.le_refl _)]
    simp only [tailW, nBid, kR] at *; omega

theorem weight_le (nkv b : Nat) : weight nkv b ≤ kR := by
  unfold weight; split
  · exact Nat.le_refl _
  · simp only [tailW, nBid, kR]; omega

/-- the tail block exists iff `n_kv` is not a multiple of 4 (this is where `kTailBias` is added) -/
theorem bias_iff (nkv : Nat) : tailW nkv > 0 ↔ nkv % 4 ≠ 0 := by
  simp only [tailW, nBid, kR]; omega

/-- every emitted id `b * kR + c`, `c < w`, is a real cell -/
theorem cell_id_lt (nkv b c : Nat) (hb : b < nBlocks nkv) (hc : c < weight nkv b) : b * kR + c < nkv := by
  unfold nBlocks at hb; unfold weight at hc
  split at hc <;> split at hb <;> simp only [tailW, nBid, kR] at * <;> omega

-- § scoring grid (`b = blockIdx.x * SCORE_WARPS + warp`, `ceil(nb / 8)` blocks, early return at `b >= nb`)
theorem score_grid_covers (nb : Nat) : nb ≤ (nb + scoreWarps - 1) / scoreWarps * scoreWarps := by
  simp only [scoreWarps]; omega

theorem score_block_cover (b : Nat) : ∃ bx warp, warp < scoreWarps ∧ bx * scoreWarps + warp = b :=
  ⟨b / 8, b % 8, by simp [scoreWarps]; omega, by simp [scoreWarps]; omega⟩

/-- lane `l` reads dims `l + 32 j`, `j < 4`: all 128 key dims, once each -/
theorem lane_dims_cover (d : Nat) (h : d < 128) : ∃ l j, l < 32 ∧ j < 4 ∧ l + 32 * j = d :=
  ⟨d % 32, d / 32, by omega, by omega, by omega⟩

-- § per-thread block ranges (`per = ceil(nb / 256)`, `[min(nb, t*per), min(nb, (t+1)*per))`)
def lo (nb per t : Nat) : Nat := min nb (t * per)
def hi (nb per t : Nat) : Nat := min nb ((t + 1) * per)

theorem per_thread_cover (nb : Nat) : nb ≤ topkT * ((nb + topkT - 1) / topkT) := by
  simp only [topkT]; omega

/-- consecutive threads' ranges abut, so no block is scanned twice or skipped -/
theorem ranges_abut (nb per t : Nat) : hi nb per t = lo nb per (t + 1) := rfl

/-- every block lies in the range of thread `b / per` -/
theorem block_owner (nb per b : Nat) (hp : 0 < per) (hb : b < nb) :
    lo nb per (b / per) ≤ b ∧ b < hi nb per (b / per) := by
  simp only [lo, hi]
  have h1 := Nat.div_mul_le_self b per
  have h2 : b < (b / per + 1) * per := by
    rw [Nat.add_mul, Nat.one_mul]; have := Nat.lt_div_mul_add (a := b) hp; omega
  constructor <;> omega

-- § order key (`(u & 0x80000000) ? ~u : (u | 0x80000000)`, NaN -> 0)
def orderKey (u : Nat) : Nat := if u < 2147483648 then u + 2147483648 else 4294967295 - u

/-- every non-negative pattern maps above every negative pattern -/
theorem key_sign_split (u v : Nat) (hu : u < 2147483648) (hv : 2147483648 ≤ v) (hv' : v < 4294967296) :
    orderKey v < orderKey u := by
  have hv2 : ¬ v < 2147483648 := by omega
  simp only [orderKey, hu, hv2, ite_true, ite_false]; omega

/-- larger non-negative floats (larger patterns) get larger keys -/
theorem key_mono_pos (u v : Nat) (hv : v < 2147483648) (h : u < v) : orderKey u < orderKey v := by
  have hu : u < 2147483648 := by omega
  simp only [orderKey, hu, hv, ite_true]; omega

/-- larger negative patterns are more negative floats and get smaller keys -/
theorem key_anti_neg (u v : Nat) (hu : 2147483648 ≤ u) (hv : v < 4294967296) (h : u < v) :
    orderKey v < orderKey u := by
  have hu2 : ¬ u < 2147483648 := by omega
  have hv2 : ¬ v < 2147483648 := by omega
  simp only [orderKey, hu2, hv2, ite_false]; omega

theorem key_lt (u : Nat) (h : u < 4294967296) : orderKey u < 4294967296 := by
  simp only [orderKey]; split <;> omega

-- § radix passes (digit of pass p is `(k >> (24 - 8p)) & 0xFF`; prefix is `prefix << 8 | chosen`)
def digit (k p : Nat) : Nat := k / 256 ^ (3 - p) % 256

theorem digit_lt (k p : Nat) : digit k p < 256 := Nat.mod_lt _ (by decide)

/-- the four digits the passes fix rebuild the 32-bit key exactly -/
theorem digits_roundtrip (k : Nat) (h : k < 4294967296) :
    ((digit k 0 * 256 + digit k 1) * 256 + digit k 2) * 256 + digit k 3 = k := by
  simp only [digit]; omega

/-- pass 0's digit needs no mask: the key's top byte is already below 256 -/
theorem top_digit_lt (k : Nat) (h : k < 4294967296) : digit k 0 = k / 16777216 ∧ k / 16777216 < 256 := by
  simp only [digit]; omega

/-- 4 passes of 8 bits cover the key; and the `static_assert`: `SCORE_WARPS * 32 == TOPK_T` -/
theorem passes_cover : 4 * 8 = 32 ∧ scoreWarps * 32 = topkT := by decide

-- § tie quota (`sh = min(eqc[i], max(0, budget - before_eq))`)
def share (budget before eq : Nat) : Nat := min eq (budget - before)

/-- thread shares over a list of per-thread equal counts, starting from `before` -/
def shares (budget : Nat) : Nat → List Nat → Nat
  | _, [] => 0
  | before, e :: rest => share budget before e + shares budget (before + e) rest

/-- the shares hand out exactly `min(total equal, budget)` threshold-equal cells, lowest threads first -/
theorem shares_total (budget : Nat) : ∀ (before : Nat) (eqs : List Nat),
    shares budget before eqs = min eqs.sum (budget - before)
  | _, [] => by simp [shares]
  | before, e :: rest => by
    simp only [shares, share, List.sum_cons]
    rw [shares_total budget (before + e) rest]; omega

theorem share_le (budget before eq : Nat) : share budget before eq ≤ eq := Nat.min_le_left _ _

theorem share_zero (budget before eq : Nat) (h : budget ≤ before) : share budget before eq = 0 := by
  simp only [share]; omega

/-- strictly-above cells plus the budgeted ties fill the window exactly -/
theorem selected_total (above width : Nat) (h : above ≤ width) : above + (width - above) = width := by omega

/-- `n_kv <= width`: the identity path emits ids `0..n_kv-1`, all inside the window -/
theorem identity_selection (nkv width j : Nat) (h : nkv ≤ width) (hj : j < nkv) : j < width := by omega

end Baloon.Ucc7.BlockSelect

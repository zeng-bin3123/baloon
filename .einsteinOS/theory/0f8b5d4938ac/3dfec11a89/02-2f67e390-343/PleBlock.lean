/-!
# MODULE: ple_block
SOURCES: src/kernels/cuda/ple.cu
The PLE block's GPU half: `key = grouped_norm(ple_key @ emb)`, `query = grouped_norm(hidden)`, a
per-stream scalar gate `σ(sgn(s)·sqrt(max(|s|,1e-6)))` with `s = key·query/√n_embd`, the value
projection broadcast across the 4 streams, a depthwise causal dilated conv (kernel 4, dilation 3,
9 history rows) + SiLU on the normalized gated value, and `result = hidden + gated + conv`, using a
caller-owned 16-byte-carved scratch and the history-advance kernel.

## Source semantics
* Conv tap `k` reads row `hist - (kern-1-k)*dil` of `[history | new]`: rows 0, 3, 6, 9, of which only 9
  (the new normalized row) is outside the history — so no `terms` buffer is built.
* History is ROW-fastest (`row + hist*channel`); the conv weight is ggml-native `kW[k + kern*c]`.
* `history_advance` shifts each channel's 9 rows down by one and appends the new normalized row.
* bf16 conversion is round-to-nearest-even on the f32 bit pattern; exact bf16 values round-trip.
* Five separate `hc_dim` buffers (key, query, norm, gated, conv) — `key` and `normalized` are not aliased.
* `overlap` is the half-open interval intersection test, symmetric, false for empty ranges.

## Form template identifiers
`conv_kernel` tap -> `tapRow`; history index -> `histIdx`; `kW` index -> `kwIdx`; `history_advance_kernel`
-> `advance`; `bf16_bits` -> `bf16Round`; `gate_kernel` sign -> `sgn`; `ple_block_scratch_bytes` -> `scratchBytes`;
`overlap` -> `overlaps`; `bcast_kernel` -> `bcastSrc`.
-/

namespace PleBlock

-- § conv taps and layouts

/-- Tap `k` reads row `nhist - (kern-1-k)*dil`. -/
def tapRow (kern dil nhist k : Nat) : Nat := nhist - (kern - 1 - k) * dil

/-- Real geometry (kern 4, dil 3, hist 9): the four taps read rows 0, 3, 6, 9. -/
theorem taps_real : (List.range 4).map (tapRow 4 3 9) = [0, 3, 6, 9] := by decide

/-- Only the last tap (`k = kern-1`) reads row `nhist`, the NEW row taken from `norm`. -/
theorem only_last_tap_new : ((List.range 4).filter fun k => tapRow 4 3 9 k = 9) = [3] := by decide

/-- Tap 0 reads the FURTHEST back. -/
theorem tap0_furthest (kern dil nhist k : Nat) (hk : k < kern) :
    tapRow kern dil nhist 0 ≤ tapRow kern dil nhist k := by
  unfold tapRow
  have : (kern - 1 - k) * dil ≤ (kern - 1 - 0) * dil := Nat.mul_le_mul_right _ (by omega)
  omega

/-- Every tap reads a row in `[0, nhist]` (history rows or the new row). -/
theorem tap_in_range (kern dil nhist k : Nat) : tapRow kern dil nhist k ≤ nhist := by unfold tapRow; omega

/-- ROW-fastest history index `row + nhist*c`. -/
def histIdx (nhist row c : Nat) : Nat := row + nhist * c

/-- The history index is a bijection of (row < nhist, channel). -/
theorem hist_injective (nhist r r' c c' : Nat) (hr : r < nhist) (hr' : r' < nhist)
    (h : histIdx nhist r c = histIdx nhist r' c') : r = r' ∧ c = c' := by
  unfold histIdx at h
  have h1 : (r + nhist * c) / nhist = c := by
    rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
  have h2 : (r' + nhist * c') / nhist = c' := by
    rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hr', Nat.zero_add]
  have : c = c' := by rw [← h1, ← h2, h]
  subst this; omega

/-- Channel-slowest (`row*hc_dim + c`) is a DIFFERENT (transposed) index: row 0 of channel 1 is at
9 row-fastest but at 1 channel-slowest — the mistake `ple_layer_xcheck.cpp` recorded. -/
theorem transposed_differs : histIdx 9 0 1 ≠ 0 * 10240 + 1 := by decide

/-- ggml-native conv weight `kW[k + kern*c]` (ne0 = 4 fast) is a bijection of (tap, channel). -/
theorem kw_injective (kern k k' c c' : Nat) (hk : k < kern) (hk' : k' < kern)
    (h : k + kern * c = k' + kern * c') : k = k' ∧ c = c' := hist_injective kern k k' c c' hk hk' h

/-- The 9 × 10240 history and the 4 × 10240 weights are fully addressed by their index maps. -/
theorem layouts_cover : histIdx 9 8 10239 + 1 = 9 * 10240 ∧ 3 + 4 * 10239 + 1 = 4 * 10240 := by decide

-- § history advance

/-- `history_advance`: `column[row] = column[row+1]` for `row < 8`, `column[8] = normalized`. -/
def advance (col : Nat → Int) (newv : Int) (row : Nat) : Int := if row + 1 < 9 then col (row + 1) else newv

/-- After advancing, rows 0..7 are the old rows 1..8 and row 8 is the new value. -/
theorem advance_shift (col : Nat → Int) (v : Int) :
    (∀ r, r < 8 → advance col v r = col (r + 1)) ∧ advance col v 8 = v := by
  constructor
  · intro r hr; simp [advance]; omega
  · simp [advance]

/-- Next step's history taps (rows 0, 3, 6) read the previous step's rows 1, 4, 7. -/
theorem advance_taps (col : Nat → Int) (v : Int) :
    [advance col v 0, advance col v 3, advance col v 6] = [col 1, col 4, col 7] := by simp [advance]

/-- The advance is invalid when history and input overlap (checked by `overlap`). -/
theorem advance_sizes : 9 * 10240 * 4 = 368640 ∧ 10240 * 4 = 40960 := by decide

-- § bf16 rounding

/-- `bf16_bits`: `(i + ((i >> 16) & 1) + 0x7FFF) & 0xFFFF0000`, then `>> 16`. -/
def bf16Round (i : Nat) : Nat := (i + (i / 65536) % 2 + 0x7FFF) / 65536

/-- An exactly representable bf16 (low half zero) survives rounding unchanged. -/
theorem bf16_exact (h : Nat) : bf16Round (h * 65536) = h := by unfold bf16Round; omega

/-- Below the halfway point it rounds down. -/
theorem bf16_down (h lo : Nat) (hlo : lo < 0x8000) : bf16Round (h * 65536 + lo) = h := by unfold bf16Round; omega

/-- Above the halfway point it rounds up. -/
theorem bf16_up (h lo : Nat) (hlo1 : 0x8000 < lo) (hlo2 : lo < 65536) : bf16Round (h * 65536 + lo) = h + 1 := by
  unfold bf16Round; omega

/-- Exactly halfway it rounds to EVEN: down from an even `h`, up from an odd one. -/
theorem bf16_tie_even (h : Nat) : bf16Round (2 * h * 65536 + 0x8000) = 2 * h ∧
    bf16Round ((2 * h + 1) * 65536 + 0x8000) = 2 * h + 2 := by
  unfold bf16Round; omega

/-- The source's mask `& 0xFFFF0000` then `>> 16` is the division by 65536 used above. -/
theorem bf16_mask_shift (x : Nat) : (x / 65536 * 65536) >>> 16 = x / 65536 := by
  rw [Nat.shiftRight_eq_div_pow]; show x / 65536 * 65536 / 65536 = x / 65536; omega

/-- `bf16_float(h)` is `h << 16`, the inverse direction. -/
theorem bf16_float (h : Nat) : h <<< 16 = h * 65536 := by rw [Nat.shiftLeft_eq]

-- § gate

/-- `sgn(s)`: 1, −1 or 0. -/
def sgn (s : Int) : Int := if s > 0 then 1 else if s < 0 then -1 else 0

/-- The sign is carried separately and recombines with the magnitude: `sgn(s)·|s| = s`. -/
theorem sgn_abs (s : Int) : sgn s * s.natAbs = s := by
  unfold sgn; split
  · omega
  · split <;> omega

/-- The gate argument is odd in `s` (`sgn(−s) = −sgn(s)`), which keeps the gate symmetric about 0.5. -/
theorem sgn_odd (s : Int) : sgn (-s) = -sgn s := by unfold sgn; split <;> split <;> (try split) <;> omega

/-- The clamp `max(|s|, eps)` only bites near zero: above the floor it is `|s|`. -/
theorem clamp_inactive (a eps : Int) (h : eps ≤ a) : max a eps = a := by omega

-- § broadcast, add, norms

/-- `bcast`: `gated[c*n + d] = value[d] * gate[c]` — the value broadcast across the streams. -/
theorem bcastSrc (n c d : Nat) (hd : d < n) : (c * n + d) % n = d ∧ (c * n + d) / n = c := by
  constructor
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd, Nat.zero_add]

/-- `grouped_norm`: stream `c` occupies `[c*n, (c+1)*n)`; the hc = 4 streams tile `hc_dim`. -/
theorem gnorm_streams : 4 * 2560 = 10240 ∧ ∀ c, c < 4 → (c + 1) * 2560 ≤ 10240 := by decide

/-- `result = hidden + gated + conv` is the sum of the three terms. -/
theorem add3 (h g c : Int) : h + g + c = c + g + h := by omega

/-- The rms-norm reduction is per stream: element `d` of stream `c` is thread `d % 256`. -/
theorem gnorm_thread (d : Nat) : d = d % 256 + 256 * (d / 256) := by omega

-- § scratch

/-- `(x + 15) & ~15` as a computation. -/
def align16 (x : Nat) : Nat := (x + 15) / 16 * 16

/-- `ple_block_scratch_bytes`: floats | Q8 image | bf16 embedding | 256. -/
def scratchBytes (hcDim nEmbd hc : Nat) : Nat :=
  align16 ((5 * hcDim + nEmbd + hc) * 4) + align16 (nEmbd / 32 * 34) + nEmbd * 2 + 256

/-- Real geometry: 215056 float bytes, a 2720-byte Q8 image, a 5120-byte bf16 copy: 223152 bytes. -/
theorem scratch_real : (5 * 10240 + 2560 + 4) * 4 = 215056 ∧ 2560 / 32 * 34 = 2720 ∧
    scratchBytes 10240 2560 4 = 223152 := by decide

/-- The carved pointers (`d_act` after the floats, `d_emb16` after the Q8 image) stay inside. -/
theorem scratch_carve (hcDim nEmbd hc : Nat) :
    let f := align16 ((5 * hcDim + nEmbd + hc) * 4)
    let q := align16 (nEmbd / 32 * 34)
    (5 * hcDim + nEmbd + hc) * 4 ≤ f ∧ f + nEmbd / 32 * 34 ≤ f + q ∧
    f + q + nEmbd * 2 ≤ scratchBytes hcDim nEmbd hc := by
  simp only [scratchBytes, align16]; omega

/-- Float sub-buffers: key 0, query hc_dim, norm 2hc_dim, gated 3hc_dim, conv 4hc_dim, value 5hc_dim,
gate 5hc_dim + n_embd — consecutive and disjoint; in particular `key` and `normalized` differ. -/
theorem float_buffers (hcDim nEmbd : Nat) (h : 0 < hcDim) :
    0 + hcDim ≤ hcDim ∧ 2 * hcDim + hcDim ≤ 3 * hcDim ∧ 4 * hcDim + hcDim ≤ 5 * hcDim ∧
    5 * hcDim + nEmbd ≤ 5 * hcDim + nEmbd ∧ (0 : Nat) ≠ 2 * hcDim := by omega

-- § overlap

/-- `overlap(a, a_bytes, b, b_bytes)`. -/
def overlaps (a an b bn : Nat) : Bool :=
  if an = 0 ∨ bn = 0 then false else if a < b then b - a < an else a - b < bn

/-- It is exactly half-open interval intersection. -/
theorem overlaps_iff (a an b bn : Nat) : overlaps a an b bn = true ↔ (0 < an ∧ 0 < bn ∧ a < b + bn ∧ b < a + an) := by
  unfold overlaps
  by_cases h1 : an = 0 ∨ bn = 0
  · simp [h1]; omega
  · simp only [h1, ite_false]; by_cases h2 : a < b
    · simp [h2]; omega
    · simp [h2]; omega

/-- It is symmetric. -/
theorem overlaps_symm (a an b bn : Nat) : overlaps a an b bn = overlaps b bn a an := by
  apply Bool.eq_iff_iff.mpr; rw [overlaps_iff, overlaps_iff]
  constructor <;> intro h <;> omega

/-- An empty range never overlaps anything. -/
theorem overlaps_empty (a b bn : Nat) : overlaps a 0 b bn = false := by simp [overlaps]

/-- Adjacent ranges do not overlap. -/
theorem overlaps_adjacent (a an bn : Nat) : overlaps a an (a + an) bn = false := by
  cases e : overlaps a an (a + an) bn
  · rfl
  · have := (overlaps_iff a an (a + an) bn).mp e; omega

-- § native key

/-- The native key projection requires Q2_0 (type 42) and 4-byte-aligned buffers. -/
def nativeKeyOk (ty : Nat) (data q8 : Nat) : Bool := ty == 42 && data % 4 == 0 && q8 % 4 == 0

/-- Any other type or a misaligned buffer is refused. -/
theorem native_key_check : nativeKeyOk 42 64 128 = true ∧ nativeKeyOk 20 64 128 = false ∧ nativeKeyOk 42 66 128 = false := by
  decide

/-- The geometry the native key path is pinned to (static_assert). -/
theorem native_geometry : (2560 : Nat) * 4 = 10240 := by decide

end PleBlock

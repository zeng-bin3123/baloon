/-!
# MODULE: pinned_expert_arena
SOURCES: include/strata/core/pinned.hpp
The page-locked host arena the 33.97 GB of expert weights live in: its page backing and why large pages matter,
the per-slice CUDA registration fallback, the parallel loader with per-layer FNV-1a checksums, and the
expert-stream bandwidth model that decides what the VRAM hit rate is worth.

## Source semantics
* 33.97 GB at 4 KB pages is ~8.3 million TLB entries; at 2 MB pages it is 512× fewer.
* `PageBacking` is LargePages, NormalPages or PinnedByCuda; the normal-page fallback is reported, not silent.
* When the whole arena cannot be registered it is registered in slices from the start; a copy that stays inside
  one registered slice can DMA straight from the arena.
* The loader splits the file among threads, each with its own handle; every byte offset belongs to exactly one
  chunk; checksums are FNV-1a 64, one per layer, so a bad read names its layer.
* `fnv1a64` uses seed `1469598103934665603` by default, which is the standard FNV offset basis with its last
  digit dropped: deterministic and fine for self-comparison, but not the standard FNV-1a-64 value.
* `gib_per_second` is 0 when no time elapsed; per token only the misses cross the bus: `(1 - h) × 663.6 MB`.
* `stream_bandwidth` copies the same total in `chunk`-sized transfers into a reused destination.

## Form template identifiers
PinnedArena → arena, PageBacking → PageBacking, registered prefix → dmaDirect, load_experts → chunkOf,
fnv1a64 → fnv / fnvStep, LoadStats::layer_checksums → firstBadLayer, gib_per_second → gibPerSecond,
miss bytes → missBytes, stream_bandwidth → transfers
-/

namespace Strata.PinnedExpertArena

-- § TLB reach

/-- 33.97 GB at 4 KB pages is between 8.29 and 8.30 million pages ("8.3 million TLB entries"). -/
theorem pages_4k : 8290000 ≤ 33970000000 / 4096 ∧ 33970000000 / 4096 < 8300000 := by decide

/-- At 2 MB pages it is 16,198 pages. -/
theorem pages_2m : 33970000000 / 2097152 = 16198 := by decide

/-- A 2 MB page covers 512 4 KB pages. -/
theorem large_page_ratio : 2097152 / 4096 = 512 := by decide

-- § backing

/-- The three backings the arena can report. -/
inductive PageBacking
  | largePages
  | normalPages
  | pinnedByCuda
  deriving DecidableEq

/-- The backing a request gets: large pages need the privilege, CUDA pinning is tried next, else normal pages. -/
def backingFor (havePrivilege cudaPinned : Bool) : PageBacking :=
  if havePrivilege then .largePages else if cudaPinned then .pinnedByCuda else .normalPages

/-- Without SeLockMemoryPrivilege (a normal account) large pages are never reported. -/
theorem no_privilege_no_large (c : Bool) : backingFor false c ≠ .largePages := by
  cases c <;> decide

/-- The common fallback: no privilege and no CUDA pin gives normal pages. -/
theorem fallback_normal : backingFor false false = .normalPages := rfl

-- § slice registration

/-- The pinned prefix after registering `n` slices from the start. -/
def registeredBytes (slices sliceBytes : Nat) : Nat := slices * sliceBytes

/-- A copy `[a, a+n)` can DMA directly if it lies in the registered prefix and inside one slice. -/
def dmaDirect (registered sliceBytes a n : Nat) : Prop :=
  a + n ≤ registered ∧ a / sliceBytes = (a + n - 1) / sliceBytes

/-- A copy inside one registered slice qualifies. -/
theorem in_slice_dma (k s off n : Nat) (hs : 0 < s) (hk : k < 4) (hn : 0 < n) (h : off + n ≤ s) :
    dmaDirect (registeredBytes 4 s) s (k * s + off) n := by
  unfold dmaDirect registeredBytes
  constructor
  · have : (k + 1) * s ≤ 4 * s := Nat.mul_le_mul_right s (by omega)
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  · rw [Nat.add_comm (k * s) off, Nat.add_mul_div_right _ _ hs,
        show off + k * s + n - 1 = (off + n - 1) + k * s by omega, Nat.add_mul_div_right _ _ hs,
        Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]

/-- A copy that crosses the end of the registered prefix does not. -/
theorem past_prefix_no_dma (registered s a n : Nat) (h : registered < a + n) : ¬ dmaDirect registered s a n := by
  unfold dmaDirect; omega

-- § the parallel loader

/-- The loader chunk that owns byte `o` when chunks are `c` bytes. -/
def chunkOf (c o : Nat) : Nat := o / c

/-- Every byte lies inside its own chunk `[k*c, (k+1)*c)`: the chunks cover the file with no gap or overlap. -/
theorem chunk_covers (c o : Nat) (hc : 0 < c) : chunkOf c o * c ≤ o ∧ o < (chunkOf c o + 1) * c := by
  unfold chunkOf
  have h1 := Nat.div_add_mod o c
  have h2 := Nat.mod_lt o hc
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
  constructor <;> omega

-- § FNV-1a 64

/-- One FNV-1a step: xor the byte in, multiply by the FNV prime. -/
def fnvStep (h : UInt64) (b : UInt8) : UInt64 := (h ^^^ b.toUInt64) * 1099511628211

/-- FNV-1a over a byte list from a seed. -/
def fnv (seed : UInt64) (bs : List UInt8) : UInt64 := bs.foldl fnvStep seed

/-- The empty input hashes to the seed. -/
theorem fnv_nil (s : UInt64) : fnv s [] = s := rfl

/-- Hashing is incremental: a chunked read gives the same checksum as one read. -/
theorem fnv_append (s : UInt64) (a b : List UInt8) : fnv s (a ++ b) = fnv (fnv s a) b := by
  simp [fnv, List.foldl_append]

/-- The standard FNV-1a-64 offset basis reproduces the reference value for "a". -/
theorem fnv_standard_vector : fnv 14695981039346656037 [97] = 0xaf63dc4c8601ec8c := by decide

/-- The header's default seed is the standard basis with its last digit dropped. -/
theorem default_seed_truncated : 1469598103934665603 = 14695981039346656037 / 10 := by decide

/-- …so it is not the standard basis, and its checksums are not standard FNV-1a-64 values. -/
theorem default_seed_nonstandard : (1469598103934665603 : Nat) ≠ 14695981039346656037 := by decide

/-- The first layer whose checksum differs. -/
def firstBadLayer : List UInt64 → List UInt64 → Nat → Option Nat
  | a :: as, b :: bs, i => if a = b then firstBadLayer as bs (i + 1) else some i
  | _, _, _ => none

/-- Identical per-layer checksums report no bad layer. -/
theorem same_checksums_ok (cs : List UInt64) (i : Nat) : firstBadLayer cs cs i = none := by
  induction cs generalizing i with
  | nil => rfl
  | cons c cs ih => simp [firstBadLayer, ih]

/-- A corrupt layer is named, not just "the file differs". -/
theorem corrupt_layer_named (good bad : UInt64) (rest : List UInt64) (h : good ≠ bad) :
    firstBadLayer (good :: rest) (bad :: rest) 0 = some 0 := by
  simp [firstBadLayer, h]

-- § bandwidth

/-- `gib_per_second`, in scaled integers: zero when no time elapsed. -/
def gibPerSecond (bytes ms : Nat) : Nat := if ms = 0 then 0 else bytes / ms

/-- No elapsed time reports zero rather than dividing by zero. -/
theorem gib_zero_time (bytes : Nat) : gibPerSecond bytes 0 = 0 := rfl

/-- Miss bytes per token, in 0.1 MB, at hit rate `h` per mille: `(1000 - h) × 6636 / 1000`. -/
def missBytes (hPermille : Nat) : Nat := (1000 - hPermille) * 6636 / 1000

/-- At the design's `h ≈ 0.167`, 552.7 MB of the 663.6 MB still crosses the bus. -/
theorem miss_at_design_h : missBytes 167 = 5527 := by decide

/-- With no cache every expert byte crosses. -/
theorem miss_no_cache : missBytes 0 = 6636 := by decide

/-- A higher hit rate never increases the miss traffic. -/
theorem miss_monotone (h1 h2 : Nat) (h : h1 ≤ h2) : missBytes h2 ≤ missBytes h1 := by
  unfold missBytes; omega

/-- `stream_bandwidth`'s transfer count: `bytes / chunk`, rounded up. -/
def transfers (bytes chunk : Nat) : Nat := (bytes + chunk - 1) / chunk

/-- The transfers cover every byte. -/
theorem transfers_cover (bytes chunk : Nat) (hc : 0 < chunk) : bytes ≤ transfers bytes chunk * chunk := by
  unfold transfers
  have h1 := Nat.div_add_mod (bytes + chunk - 1) chunk
  have h2 := Nat.mod_lt (bytes + chunk - 1) hc
  rw [Nat.mul_comm]; omega

/-- One expert blob is a single 1,382,400 B transfer at expert granularity. -/
theorem one_blob_one_transfer : transfers 1382400 1382400 = 1 := by decide

end Strata.PinnedExpertArena

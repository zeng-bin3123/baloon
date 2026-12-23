/-!
# MODULE: concurrent_bandwidth_probe
SOURCES: src/core/concurrent_main.cpp
`strata-concurrent` measures, in one process, the CPU read rate over a pinned arena alone, the GPU
stream-plus-GEMV rate alone, and both together, and reports the throughput each side loses when the other runs.

## Source semantics
- Geometry: one role plane is `n_out * n_in / 4` bytes of 2-bit codes (2560 x 640 -> 409600 B); the arena holds
  `experts` planes back to back, plane `i` at `i * role_codes`, read from file offset `i * 1382400`.
- Default arena (4096 planes) is 1677721600 B, exactly 50 x a 32 MiB L3 (the source comment's "2 GiB / 64x" is an
  over-statement; the measured quantity is still DRAM, not cache).
- CPU loop touches one byte per 64 but accounts the whole arena per pass.
- GPU loop: prologue copies plane 0, iteration `i` copies plane `(i+1) % experts` into buffer `(i+1)&1` and computes
  on buffer `i&1`; total copies = roles.
- A run with no GPU work sleeps 3000 ms so the window is non-empty; GPU rate is 0 when the GPU did not run.
- Interference = `1 - both/alone`, guarded to 0 when `alone` is 0; 0 means independent, 1 means fully shared.
- CLI: unknown flag or missing `--file` exits 2.

## Form template identifiers
role_codes -> planeBytes; experts -> nPlanes; cpu_work -> readLoop; gpu_work -> streamLoop;
run -> measure; cpu_interference/gpu_interference -> lossFraction; ev/buf -> doubleBuffer
-/

namespace Strata.ConcurrentProbe

-- § geometry

def nIn : Nat := 2560
def nOut : Nat := 640
/-- bytes of one 2-bit role plane: four codes per byte -/
def roleCodes : Nat := nOut * nIn / 4
def fileStride : Nat := 1382400
def defaultExperts : Nat := 4096
def defaultCpuThreads : Nat := 6
def defaultGpuRoles : Nat := 256
def l3Bytes : Nat := 32 * 1024 * 1024

/-- One role plane of 2560 x 640 two-bit codes is 409600 bytes. -/
theorem roleCodes_val : roleCodes = 409600 := by decide

/-- The CPU loop reads the same planes (`plane_bytes = role_codes`). -/
def planeBytes : Nat := roleCodes
theorem planeBytes_eq : planeBytes = roleCodes := rfl

/-- The plane read from each expert blob fits inside the blob's 1382400-byte file stride, so a read never
crosses into the next expert. -/
theorem plane_fits_blob : roleCodes ≤ fileStride := by decide

/-- Arena bytes for `e` planes. -/
def arenaBytes (e : Nat) : Nat := e * roleCodes

/-- The default 4096-plane arena is 1677721600 bytes. -/
theorem default_arena_val : arenaBytes defaultExperts = 1677721600 := by decide

/-- The default arena is exactly 50 times the 32 MiB L3, so the read loop measures DRAM rather than cache. -/
theorem default_arena_vs_l3 : arenaBytes defaultExperts = 50 * l3Bytes := by decide

/-- The default arena is smaller than 2 GiB: the source comment's "2 GiB" is an upper bound, not the size. -/
theorem default_arena_lt_2GiB : arenaBytes defaultExperts < 2 * 1024 * 1024 * 1024 := by decide

/-- The 0.1 GiB arena that measured 206 GB/s (cache bandwidth) is far smaller than the default arena. -/
theorem small_arena_lt_default : 107374182 < arenaBytes defaultExperts := by decide

/-- Plane `i` lives at `i * role_codes` in the arena. -/
def planeOffset (i : Nat) : Nat := i * roleCodes

/-- Distinct planes occupy disjoint arena ranges. -/
theorem planes_disjoint (i j : Nat) (h : i < j) : planeOffset i + roleCodes ≤ planeOffset j := by
  unfold planeOffset
  have : (i + 1) * roleCodes ≤ j * roleCodes := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

/-- Every plane of an `e`-plane arena ends inside the arena. -/
theorem plane_in_arena (e i : Nat) (h : i < e) : planeOffset i + roleCodes ≤ arenaBytes e := by
  unfold planeOffset arenaBytes
  have : (i + 1) * roleCodes ≤ e * roleCodes := Nat.mul_le_mul_right _ h
  simpa [Nat.succ_mul] using this

/-- Expert `i` is read from file offset `i * 1382400`. -/
def fileOffset (i : Nat) : Nat := i * fileStride

/-- Each plane read from the file ends before the next expert's blob begins. -/
theorem file_read_in_blob (i : Nat) : fileOffset i + roleCodes ≤ fileOffset (i + 1) := by
  unfold fileOffset; rw [Nat.succ_mul]; have := plane_fits_blob; omega

-- § the CPU read loop

/-- Bytes touched in one pass with a 64-byte stride over `n` bytes. -/
def touchedPerPass (n : Nat) : Nat := (n + 63) / 64

/-- Bytes the loop accounts per pass: the whole arena (`n += plane_bytes * experts`). -/
def accountedPerPass (e : Nat) : Nat := planeBytes * e

/-- The accounted byte count of `p` passes is `p` times the arena. -/
theorem accounted_passes (e p : Nat) : p * accountedPerPass e = p * arenaBytes e := by
  simp [accountedPerPass, arenaBytes, planeBytes, Nat.mul_comm]

/-- The stride touches at most one byte in 64 (rounded up). -/
theorem touched_le (n : Nat) : touchedPerPass n * 64 ≤ n + 63 := by
  unfold touchedPerPass; omega

-- § the GPU stream loop

/-- The buffer computed on in iteration `i` (`i & 1`). -/
def cur (i : Nat) : Nat := i &&& 1
/-- The buffer filled in iteration `i` (`(i+1) & 1`). -/
def nxt (i : Nat) : Nat := (i + 1) &&& 1

/-- `cur` is the parity of the iteration. -/
theorem cur_eq (i : Nat) : cur i = i % 2 := Nat.and_one_is_mod i

/-- The copy and the compute of one iteration name different buffer slots. -/
theorem cur_ne_nxt (i : Nat) : cur i ≠ nxt i := by
  simp only [cur, nxt, Nat.and_one_is_mod]; omega

/-- The slot filled in iteration `i` is the slot computed on in iteration `i+1`. -/
theorem nxt_is_next_cur (i : Nat) : nxt i = cur (i + 1) := rfl

/-- Both slots of `buf` alias the one device buffer: `buf = {d_codes, d_codes}`. -/
def buf (dCodes : Nat) (_slot : Nat) : Nat := dCodes
theorem buf_alias (d a b : Nat) : buf d a = buf d b := rfl

/-- The plane copied for iteration `i+1` is `(i+1) % experts`, always a valid plane. -/
theorem copy_plane_valid (e i : Nat) (h : 0 < e) : (i + 1) % e < e := Nat.mod_lt _ h

/-- Copies issued by `gpu_work roles`: the prologue plus one for each `i` with `i + 1 < roles`. -/
def copies (roles : Nat) : Nat :=
  1 + ((List.range roles).filter (fun i => decide (i + 1 < roles))).length

/-- Count of `i < n` with `i + 1 < n` is `n - 1`. -/
theorem count_next (n : Nat) :
    ((List.range n).filter (fun i => decide (i + 1 < n))).length = n - 1 := by
  cases n with
  | zero => rfl
  | succ m =>
    rw [List.range_succ, List.filter_append, List.length_append]
    have h : (List.range m).filter (fun i => decide (i + 1 < m + 1)) = List.range m := by
      apply List.filter_eq_self.mpr; intro x hx; simp at hx; simp; omega
    rw [h]; simp

/-- Every role streamed is copied exactly once: `copies roles = roles` for `roles ≥ 1`. -/
theorem copies_eq_roles (roles : Nat) (h : 1 ≤ roles) : copies roles = roles := by
  unfold copies; rw [count_next]; omega

-- § the three runs

/-- A measured window: GPU-only and both run the GPU loop; CPU-only sleeps a fixed 3000 ms. -/
def window (doGpu : Bool) (gpuMs : Nat) : Nat := if doGpu then gpuMs else 3000

/-- A CPU-only run has a real, non-empty window (the first version reported 0.000 s). -/
theorem cpu_only_window_pos (g : Nat) : 0 < window false g := by simp [window]

/-- GPU roles per second, reported only when the GPU ran. Rates are kept as (numerator, denominator). -/
def gpuRate (doGpu : Bool) (roles secs : Nat) : Nat × Nat := if doGpu then (roles, secs) else (0, 1)

/-- A run without GPU work reports a GPU rate of zero. -/
theorem gpu_rate_zero (r s : Nat) : (gpuRate false r s).1 = 0 := rfl

/-- The modes run in the order CPU only, GPU only, BOTH. -/
def modes : List (Bool × Bool) := [(true, false), (false, true), (true, true)]
theorem modes_cover : modes.length = 3 ∧ (true, true) ∈ modes := by decide

-- § independence check

/-- Loss fraction `1 - both/alone` as a pair (numerator, denominator); 0 when `alone = 0`. -/
def loss (alone both : Nat) : Int × Nat :=
  if alone > 0 then ((alone : Int) - both, alone) else (0, 1)

/-- No lost throughput when the combined rate equals the solo rate: fully independent. -/
theorem loss_independent (a : Nat) : (loss a a).1 = 0 := by
  unfold loss; split <;> simp

/-- Full loss (fraction 1) when nothing gets done together: numerator equals denominator. -/
theorem loss_shared (a : Nat) (h : 0 < a) : (loss a 0).1 = (loss a 0).2 := by
  unfold loss; simp [h]

/-- The guard: a side that measured zero alone reports zero interference rather than dividing by zero. -/
theorem loss_guard (b : Nat) : loss 0 b = (0, 1) := by unfold loss; simp

/-- Denominators are always positive. -/
theorem loss_den_pos (a b : Nat) : 0 < (loss a b).2 := by
  unfold loss; split <;> simp_all

-- § command line

inductive Arg | file | experts | cpuThreads | gpuRoles | unknown deriving DecidableEq

/-- Exit status of argument parsing: unknown flags and a missing `--file` give 2, otherwise 0 (run). -/
def parseStatus (args : List Arg) (haveFile : Bool) : Nat :=
  if Arg.unknown ∈ args then 2 else if haveFile then 0 else 2

theorem unknown_exits_2 (as : List Arg) (f : Bool) (h : Arg.unknown ∈ as) : parseStatus as f = 2 := by
  simp [parseStatus, h]

theorem missing_file_exits_2 (as : List Arg) : parseStatus as false = 2 := by
  unfold parseStatus; split <;> rfl

end Strata.ConcurrentProbe

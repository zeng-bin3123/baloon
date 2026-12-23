/-!
# MODULE: stream_overlap_probe
SOURCES: src/core/overlap_main.cpp
`strata-overlap` measures whether streaming an expert's code plane over PCIe overlaps with the GEMV on the
previous one, against a serial baseline in the same process: both loops copy N role planes and run N GEMVs;
the serial loop puts both on one stream, the overlapped loop double-buffers across a copy and a compute stream.

## Source semantics
- One role is `2560 x 640` S2 weights: `409600` code bytes plus `640 * 40` f32 scales, `512000` bytes in all.
- N planes are read from file offset `i * 1382400` into a pinned arena at `i * role_codes`.
- Serial: copy then GEMV on stream 0 for each plane, one synchronisation at the end (no per-step sync, which
  measured the CPU round trip instead).
- Overlapped: prologue copies plane 0 into buffer 0; iteration `i` copies plane `i+1` into buffer `(i+1)&1`,
  records its event, waits for buffer `i&1`'s event, and computes on `i&1`.
- The ratio is overlapped / serial: 1.00 means no overlap, below 1.00 means overlap.
- Ideal pipelined time with copy `c` and compute `g` per plane is `c + (n-1)*max(c,g) + g`, never above the
  serial `n*(c+g)` and never below `n*max(c,g)`.
- CLI: `--file` required, unknown flags exit 2; defaults N = 64, 32 threads per row.

## Form template identifiers
role_codes -> codeBytes; role_bytes -> roleBytes; d_codes[2] -> buffers; ev[2] -> events; s_copy/s_comp ->
streams; serial/overlap -> serialTime/pipeTime; ratio -> overlapRatio
-/

namespace Strata.Overlap

-- § role geometry

def nIn : Nat := 2560
def nOut : Nat := 640
def codeBytes : Nat := nOut * nIn / 4
def scaleBytes : Nat := nOut * (nIn / 64) * 4
def roleBytes : Nat := codeBytes + scaleBytes

theorem code_bytes_val : codeBytes = 409600 := by decide
/-- 40 groups of 64 per 2560-wide row, one f32 scale each. -/
theorem groups_per_row : nIn / 64 = 40 := by decide
theorem scale_bytes_val : scaleBytes = 102400 := by decide
/-- One role's planes are 512000 bytes (500.0 KB as printed). -/
theorem role_bytes_val : roleBytes = 512000 ∧ roleBytes = 500 * 1024 := by decide

def defaultExperts : Nat := 64
def defaultTpr : Nat := 32
/-- A real token streams 1440 roles, far more than the default 64 measured here. -/
theorem token_roles_gt_default : defaultExperts < 1440 := by decide

/-- Plane `i` is read from `i * 1382400` and stored at `i * role_codes`. -/
def fileOff (i : Nat) : Nat := i * 1382400
def arenaOff (i : Nat) : Nat := i * codeBytes
theorem arena_disjoint (i : Nat) : arenaOff i + codeBytes = arenaOff (i + 1) := by
  unfold arenaOff; rw [Nat.succ_mul]
theorem read_in_blob (i : Nat) : fileOff i + codeBytes ≤ fileOff (i + 1) := by
  unfold fileOff; rw [Nat.succ_mul]; have := code_bytes_val; omega

-- § double buffering

def cur (i : Nat) : Nat := i &&& 1
def nxt (i : Nat) : Nat := (i + 1) &&& 1

/-- Buffer indices are 0 or 1. -/
theorem cur_lt (i : Nat) : cur i < 2 := by simp only [cur, Nat.and_one_is_mod]; omega

/-- The plane being copied never lands in the buffer being computed on. -/
theorem no_race (i : Nat) : nxt i ≠ cur i := by simp only [cur, nxt, Nat.and_one_is_mod]; omega

/-- The buffer filled in iteration `i` is the one computed on in iteration `i+1`: the wait is on the right event. -/
theorem handoff (i : Nat) : nxt i = cur (i + 1) := rfl

/-- The prologue fills buffer 0, which is the buffer iteration 0 computes on. -/
theorem prologue_buffer : cur 0 = 0 := rfl

/-- A buffer is refilled only after one intervening iteration: iteration `i+2` reuses `i`'s buffer. -/
theorem reuse_distance (i : Nat) : cur (i + 2) = cur i := by simp only [cur, Nat.and_one_is_mod]; omega

-- § timing model

/-- Serial time: every copy then its GEMV, on one stream. -/
def serialTime (n c g : Nat) : Nat := n * (c + g)

/-- Ideal pipelined time: first copy, then `n-1` steady stages of `max(c, g)`, then the last GEMV. -/
def pipeTime (n c g : Nat) : Nat := c + (n - 1) * max c g + g

/-- Overlap never makes the loop slower than serial (ratio ≤ 1). -/
theorem pipe_le_serial (n c g : Nat) (h : 1 ≤ n) : pipeTime n c g ≤ serialTime n c g := by
  unfold pipeTime serialTime
  have hm : max c g ≤ c + g := by omega
  have : (n - 1) * max c g ≤ (n - 1) * (c + g) := Nat.mul_le_mul_left _ hm
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul] at *; omega

/-- Overlap cannot beat the slower of the two engines doing all of its work. -/
theorem pipe_ge_bound (n c g : Nat) (h : 1 ≤ n) : n * max c g ≤ pipeTime n c g := by
  unfold pipeTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul]; omega

/-- With no copy cost the two loops take the same time: nothing to overlap. -/
theorem no_copy (n g : Nat) (h : 1 ≤ n) : pipeTime n 0 g = serialTime n 0 g := by
  unfold pipeTime serialTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul]

/-- With equal copy and compute, the pipeline approaches half the serial time: `(n+1)c` against `2nc`. -/
theorem balanced (n c : Nat) (h : 1 ≤ n) : pipeTime n c c = (n + 1) * c := by
  unfold pipeTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp [Nat.succ_mul, Nat.add_mul]; omega

/-- The reported ratio, as (overlapped, serial): below 1 iff overlapped < serial. -/
def overlapRatio (o s : Nat) : Nat × Nat := (o, s)
theorem ratio_meaning (o s : Nat) : (overlapRatio o s).1 < (overlapRatio o s).2 ↔ o < s := Iff.rfl

-- § command line

inductive Arg | file | experts | tpr | unknown deriving DecidableEq
def status (args : List Arg) (haveFile : Bool) : Nat :=
  if Arg.unknown ∈ args then 2 else if haveFile then 0 else 2
theorem need_file (as : List Arg) : status as false = 2 := by unfold status; split <;> rfl
theorem unknown_flag (as : List Arg) (f : Bool) (h : Arg.unknown ∈ as) : status as f = 2 := by simp [status, h]

end Strata.Overlap

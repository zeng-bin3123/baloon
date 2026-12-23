/-!
# MODULE: expert_arena_load_tool
SOURCES: src/core/load_main.cpp
`strata-load` loads `layers` layers of 512 expert blobs (1382400 B each) into a pinned (or, with `--no-pin`,
malloc'd) arena with N threads and M-MiB chunks, prints per-layer FNV-1a checksums, optionally sweeps the H2D
stream bandwidth at four granularities, and projects the full 33.97 GB load time from the measured rate.

## Source semantics
- Defaults: 2 layers, 8 threads, 16 MiB chunks, blob 1382400 B, 512 blobs per layer, pinned, no stream sweep.
- `--chunk-mb N` sets `N << 20` bytes; `--file` is required (exit 2), an unknown flag exits 2, `--help` exits 0.
- Arena bytes = `layers * 512 * 1382400`; the full model (48 layers) is the `33973862400` constant.
- Checksums print for the first 4 layers, then a count of the rest.
- Stream sweep granularities: 1 blob, 16 blobs, 1 layer (512 blobs), the whole arena; a granularity larger than the
  arena is skipped; iterations are 3 for the whole arena, 8 when at least 8 chunks fit, else 3; the measured span
  is the largest multiple of the granularity inside the arena.
- Projection table: miss MB per token `(1 - h) * 663.6`, falling as the hit rate `h` rises.
- The full-load projection is `full / rate`, with the rate floored at 1e-9 to avoid division by zero.

## Form template identifiers
layers -> nLayers; blob_bytes -> blobBytes; blobs_per_layer -> perLayer; chunk -> chunkBytes; granularities ->
sweep; iters -> iterations; full -> fullBytes; miss_mb -> missMb
-/

namespace Strata.LoadTool

-- § defaults and arena size

def blobBytes : Nat := 1382400
def perLayer : Nat := 512
def defaultLayers : Nat := 2
def defaultThreads : Nat := 8
def fullBytes : Nat := 33973862400

/-- `--chunk-mb N` is `N << 20` bytes. -/
def chunkBytes (mb : Nat) : Nat := mb <<< 20

/-- The default chunk is 16 MiB. -/
theorem default_chunk : chunkBytes 16 = 16 * 1024 * 1024 := by simp [chunkBytes, Nat.shiftLeft_eq]

/-- `--chunk-mb N` is exactly N MiB. -/
theorem chunk_mib (n : Nat) : chunkBytes n = n * 1048576 := by simp [chunkBytes, Nat.shiftLeft_eq]

/-- Arena bytes for `layers` layers. -/
def arenaBytes (layers : Nat) : Nat := layers * perLayer * blobBytes

/-- One layer's expert set is 707788800 bytes (the sweep's "707 MB"). -/
theorem layer_bytes : arenaBytes 1 = 707788800 := by decide

/-- The default 2-layer load is 1415577600 bytes. -/
theorem default_arena : arenaBytes defaultLayers = 1415577600 := by decide

/-- The projection's `full` constant is exactly the 48-layer expert set: the projection targets the real model. -/
theorem full_is_48_layers : arenaBytes 48 = fullBytes := by decide

/-- The arena grows linearly with layers, so a small load projects to a large one at the same rate. -/
theorem arena_linear (a b : Nat) : arenaBytes (a + b) = arenaBytes a + arenaBytes b := by
  simp [arenaBytes, Nat.add_mul]

-- § command line

inductive Arg | file | layers | threads | chunk | noPin | stream | help | unknown deriving DecidableEq

/-- Exit status: help 0; an unknown flag 2; a missing file 2; otherwise run (0). -/
def status (args : List Arg) (haveFile : Bool) : Nat :=
  match args.find? (fun a => a == .help || a == .unknown) with
  | some .help => 0
  | some _ => 2
  | none => if haveFile then 0 else 2

theorem help_exits_0 (rest : List Arg) (f : Bool) : status (.help :: rest) f = 0 := by simp [status]
theorem unknown_exits_2 (rest : List Arg) (f : Bool) : status (.unknown :: rest) f = 2 := by simp [status]
theorem no_file_exits_2 : status [] false = 2 := rfl

/-- `--no-pin` selects the malloc backing; pinning is the default. -/
def pinned (args : List Arg) : Bool := !(args.contains .noPin)
theorem pinned_default : pinned [] = true := rfl
theorem no_pin (rest : List Arg) : pinned (.noPin :: rest) = false := by simp [pinned]

-- § checksums printout

/-- Lines printed for `n` layer checksums: up to 4 individually, plus one summary line if there are more. -/
def checksumLines (n : Nat) : Nat := min n 4 + (if n > 4 then 1 else 0)
theorem checksum_lines_small (n : Nat) (h : n ≤ 4) : checksumLines n = n := by
  have : ¬ n > 4 := by omega
  simp [checksumLines, this, Nat.min_eq_left h]
theorem checksum_lines_48 : checksumLines 48 = 5 := by decide

-- § stream sweep

/-- The four sweep granularities for an arena of `bytes`. -/
def sweep (bytes : Nat) : List Nat := [blobBytes, 16 * blobBytes, 512 * blobBytes, bytes]

/-- A granularity larger than the arena is skipped. -/
def runs (bytes g : Nat) : Bool := decide (g ≤ bytes)

/-- The whole-arena granularity always runs. -/
theorem whole_runs (b : Nat) : runs b b = true := by simp [runs]

/-- On the default 2-layer arena all four granularities run. -/
theorem default_sweep_all : (sweep (arenaBytes 2)).all (runs (arenaBytes 2)) = true := by decide

/-- Iterations: 3 for the whole arena, 8 when at least 8 chunks fit, else 3. -/
def iterations (bytes g : Nat) : Nat := if g ≥ bytes then 3 else if bytes / g ≥ 8 then 8 else 3

theorem iterations_whole (b : Nat) : iterations b b = 3 := by simp [iterations]
theorem iterations_range (b g : Nat) : iterations b g = 3 ∨ iterations b g = 8 := by
  unfold iterations; split <;> (try split) <;> simp

/-- The measured span: the largest multiple of the granularity inside the arena. -/
def span (bytes g : Nat) : Nat := bytes / g * g
theorem span_le (b g : Nat) : span b g ≤ b := Nat.div_mul_le_self b g
theorem span_whole (b : Nat) (h : 0 < b) : span b b = b := by simp [span, Nat.div_self h]

-- § projections

/-- Miss megabytes per token at hit rate `h` in thousandths: `(1000 - h) * 663.6 / 1000`, kept in tenths of MB
times thousandths, i.e. `(1000 - h) * 6636`. -/
def missScaled (hMilli : Nat) : Nat := (1000 - hMilli) * 6636

/-- A higher hit rate never streams more. -/
theorem miss_monotone (a b : Nat) (h : a ≤ b) : missScaled b ≤ missScaled a := by
  unfold missScaled; exact Nat.mul_le_mul_right _ (by omega)

/-- At h = 0 the whole 663.6 MB expert set streams; at h = 1 nothing does. -/
theorem miss_ends : missScaled 0 = 1000 * 6636 ∧ missScaled 1000 = 0 := by decide

/-- The table's hit rates, in thousandths: 0, 0.5, 0.833, 0.9, 0.95. -/
def table : List Nat := [0, 500, 833, 900, 950]
theorem table_sorted : table.Pairwise (· < ·) := by decide

/-- The rate used for the projection is floored, so the division is always defined. -/
def safeRate (r floor : Nat) : Nat := if r > 0 then r else floor
theorem safe_rate_pos (r f : Nat) (hf : 0 < f) : 0 < safeRate r f := by unfold safeRate; split <;> omega

end Strata.LoadTool

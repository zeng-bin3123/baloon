/-!
# MODULE: expert_arena_load_tool
SOURCES: src/core/load_main.cpp
-/

namespace Ref.LoadTool

def blobBytes : Nat := 1350 * 1024
def perLayer : Nat := 2^9
def defaultLayers : Nat := 1 + 1
def defaultThreads : Nat := 2^3
def fullBytes : Nat := 48 * perLayer * blobBytes

def chunkBytes (mb : Nat) : Nat := mb * 1048576
theorem default_chunk : chunkBytes 16 = 16 * 1024 * 1024 := rfl
theorem chunk_mib (n : Nat) : chunkBytes n = n * 1048576 := rfl

def arenaBytes (layers : Nat) : Nat := layers * (perLayer * blobBytes)
theorem layer_bytes : arenaBytes 1 = 707788800 := rfl
theorem default_arena : arenaBytes defaultLayers = 1415577600 := rfl
theorem full_is_48_layers : arenaBytes 48 = fullBytes := rfl
theorem arena_linear (a b : Nat) : arenaBytes (a + b) = arenaBytes a + arenaBytes b := by
  simp only [arenaBytes, Nat.add_mul]

inductive Arg | file | layers | threads | chunk | noPin | stream | help | unknown
  deriving DecidableEq, Repr

def status (args : List Arg) (haveFile : Bool) : Nat :=
  (args.find? (fun a => a == .help || a == .unknown)).elim
    (if haveFile then 0 else 2)
    (fun a => if a == .help then 0 else 2)

theorem help_exits_0 (rest : List Arg) (f : Bool) : status (.help :: rest) f = 0 := rfl
theorem unknown_exits_2 (rest : List Arg) (f : Bool) : status (.unknown :: rest) f = 2 := rfl
theorem no_file_exits_2 : status [] false = 2 := by decide

def pinned (args : List Arg) : Bool := args.all (· != .noPin)
theorem pinned_default : pinned [] = true := by decide
theorem no_pin (rest : List Arg) : pinned (.noPin :: rest) = false := rfl

def checksumLines (n : Nat) : Nat := if n ≤ 4 then n else 5
theorem checksum_lines_small (n : Nat) (h : n ≤ 4) : checksumLines n = n := by
  simp [checksumLines, h]
theorem checksum_lines_48 : checksumLines 48 = 5 := rfl

def sweep (bytes : Nat) : List Nat := [1 * blobBytes, 16 * blobBytes, 512 * blobBytes, bytes]
def runs (bytes g : Nat) : Bool := decide (bytes ≥ g)
theorem whole_runs (b : Nat) : runs b b = true := by unfold runs; simp
theorem default_sweep_all : (sweep (arenaBytes 2)).all (runs (arenaBytes 2)) = true := rfl

def iterations (bytes g : Nat) : Nat :=
  if bytes ≤ g then 3 else if bytes / g ≥ 8 then 8 else 3
theorem iterations_whole (b : Nat) : iterations b b = 3 := by unfold iterations; simp
theorem iterations_range (b g : Nat) : iterations b g = 3 ∨ iterations b g = 8 := by
  unfold iterations; split <;> (try split) <;> simp_all

def span (bytes g : Nat) : Nat := g * (bytes / g)
theorem span_le (b g : Nat) : span b g ≤ b := by
  unfold span; rw [Nat.mul_comm]; exact Nat.div_mul_le_self b g
theorem span_whole (b : Nat) (h : 0 < b) : span b b = b := by
  simp only [span, Nat.div_self h, Nat.mul_one]

def missScaled (hMilli : Nat) : Nat := 6636 * (1000 - hMilli)
theorem miss_monotone (a b : Nat) (h : a ≤ b) : missScaled b ≤ missScaled a := by
  simp only [missScaled]; exact Nat.mul_le_mul_left _ (by omega)
theorem miss_ends : missScaled 0 = 1000 * 6636 ∧ missScaled 1000 = 0 :=
  ⟨by unfold missScaled; omega, rfl⟩

def table : List Nat := List.cons 0 [500, 833, 900, 950]
theorem table_sorted : table.Pairwise (· < ·) := by simp [table, List.pairwise_cons]

def safeRate (r floor : Nat) : Nat := if r = 0 then floor else r
-- fix: split_ifs + Nat.pos_of_ne_zero closes the `¬r=0 ⊢ 0<r` case that simp left open
theorem safe_rate_pos (r f : Nat) (hf : 0 < f) : 0 < safeRate r f := by
  unfold safeRate
  split_ifs with h
  · exact hf
  · exact Nat.pos_of_ne_zero h

end Ref.LoadTool

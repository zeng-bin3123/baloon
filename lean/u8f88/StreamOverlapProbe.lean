/-!
# MODULE: stream_overlap_probe
SOURCES: src/core/overlap_main.cpp
-/

namespace Ref.Overlap

def nOut : Nat := 640
def nIn : Nat := 2560
def codeBytes : Nat := nIn * nOut / 4
def scaleBytes : Nat := nOut * 4 * (nIn / 64)
def roleBytes : Nat := scaleBytes + codeBytes

theorem code_bytes_val : codeBytes = 409600 := by norm_num [codeBytes, nIn, nOut]
theorem groups_per_row : nIn / 64 = 40 := by norm_num [nIn]
theorem scale_bytes_val : scaleBytes = 102400 := by norm_num [scaleBytes, nOut, nIn]
theorem role_bytes_val : roleBytes = 512000 ∧ roleBytes = 500 * 1024 := by
  constructor <;> norm_num [roleBytes, codeBytes, scaleBytes, nIn, nOut]

def defaultExperts : Nat := 2 ^ 6
def defaultTpr : Nat := 2 ^ 5
theorem token_roles_gt_default : defaultExperts < 1440 := by norm_num [defaultExperts]

def fileOff (i : Nat) : Nat := 1382400 * i
def arenaOff (i : Nat) : Nat := codeBytes * i
theorem arena_disjoint (i : Nat) : arenaOff i + codeBytes = arenaOff (i + 1) := by
  unfold arenaOff; ring
theorem read_in_blob (i : Nat) : fileOff i + codeBytes ≤ fileOff (i + 1) := by
  have h1 : codeBytes = 409600 := code_bytes_val
  have h2 : fileOff (i + 1) = 1382400 * i + 1382400 := by unfold fileOff; ring
  have h3 : fileOff i = 1382400 * i := by unfold fileOff; ring
  linarith [h1, h2, h3]

def nxt (i : Nat) : Nat := 1 &&& (i + 1)
def cur (i : Nat) : Nat := 1 &&& i

theorem cur_lt (i : Nat) : cur i < 2 := by
  unfold cur
  have : 1 &&& i = i % 2 := by
    rw [show (1 : Nat) &&& i = i &&& 1 from Nat.land_comm 1 i]
    exact Nat.and_one_is_mod i
  rw [this]; omega

theorem no_race (i : Nat) : nxt i ≠ cur i := by
  simp only [nxt, cur]
  have hn : 1 &&& (i + 1) = (i + 1) % 2 := by
    rw [show (1 : Nat) &&& (i + 1) = (i + 1) &&& 1 from Nat.land_comm 1 (i + 1)]
    exact Nat.and_one_is_mod (i + 1)
  have hc : 1 &&& i = i % 2 := by
    rw [show (1 : Nat) &&& i = i &&& 1 from Nat.land_comm 1 i]
    exact Nat.and_one_is_mod i
  rw [hn, hc]; omega

theorem handoff (i : Nat) : nxt i = cur (i + 1) := by rfl
theorem prologue_buffer : cur 0 = 0 := by rfl

theorem reuse_distance (i : Nat) : cur (i + 2) = cur i := by
  unfold cur
  have h1 : 1 &&& (i + 2) = (i + 2) % 2 := by
    rw [show (1 : Nat) &&& (i + 2) = (i + 2) &&& 1 from Nat.land_comm 1 (i + 2)]
    exact Nat.and_one_is_mod (i + 2)
  have h2 : 1 &&& i = i % 2 := by
    rw [show (1 : Nat) &&& i = i &&& 1 from Nat.land_comm 1 i]
    exact Nat.and_one_is_mod i
  rw [h1, h2]; omega

def serialTime (n c g : Nat) : Nat := n * (g + c)
def pipeTime (n c g : Nat) : Nat := g + (n - 1) * max c g + c

-- fix: keep hmul unmodified, simp only on goal, then linarith
theorem pipe_le_serial (n c g : Nat) (h : 1 ≤ n) : pipeTime n c g ≤ serialTime n c g := by
  unfold pipeTime serialTime
  have hm : max c g ≤ c + g := Nat.max_le.mpr ⟨Nat.le_add_right c g, Nat.le_add_left g c⟩
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  have hmul : k * max c g ≤ k * (c + g) := Nat.mul_le_mul_left _ hm
  -- normalize g+c = c+g so linarith can combine hmul with the goal
  linarith [hmul, show g + c = c + g from add_comm g c]

-- fix: linarith with explicit succ_mul bound
theorem pipe_ge_bound (n c g : Nat) (h : 1 ≤ n) : n * max c g ≤ pipeTime n c g := by
  unfold pipeTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  -- goal: (k+1) * max c g ≤ g + k * max c g + c
  -- i.e., max c g ≤ g + c; use hm
  have hm : max c g ≤ g + c := Nat.max_le.mpr ⟨by omega, by omega⟩
  linarith

-- fix: use unfold then omega for 1+k-1=k
theorem no_copy (n g : Nat) (h : 1 ≤ n) : pipeTime n 0 g = serialTime n 0 g := by
  unfold pipeTime serialTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel, max_eq_right (Nat.zero_le g), Nat.add_zero]
  ring

-- fix: use ring after simp reduces max c c = c
theorem balanced (n c : Nat) (h : 1 ≤ n) : pipeTime n c c = (n + 1) * c := by
  unfold pipeTime
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel, Nat.max_self]
  ring

def overlapRatio (o s : Nat) : Nat × Nat := Prod.mk o s
theorem ratio_meaning (o s : Nat) : (overlapRatio o s).1 < (overlapRatio o s).2 ↔ o < s := by rfl

inductive Arg | experts | file | tpr | unknown deriving DecidableEq

def status (args : List Arg) (haveFile : Bool) : Nat :=
  if Arg.unknown ∈ args then 2 else if !haveFile then 2 else 0

theorem need_file (as : List Arg) : status as false = 2 := by simp [status]
theorem unknown_flag (as : List Arg) (f : Bool) (h : Arg.unknown ∈ as) : status as f = 2 := by
  simp only [status, h, if_true]

end Ref.Overlap

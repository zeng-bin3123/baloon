-- ExpertSourceDispatch: blob lookup and hit/miss split
namespace ExpertSourceDispatch

def blobIndex : Nat → Nat → Nat → Nat := fun ne l e => l * ne + e

theorem blobIndex_lt {ne nl l e : Nat} (he : e < ne) (hl : l < nl) : blobIndex ne l e < nl * ne := by
  simp only [blobIndex]
  calc l * ne + e < l * ne + ne := by omega
    _ = (l + 1) * ne := by ring
    _ ≤ nl * ne := Nat.mul_le_mul_right ne (by omega)

theorem blobIndex_aliases_without_check (ne : Nat) : blobIndex ne 0 ne = blobIndex ne 1 0 := by
  simp only [blobIndex]; ring

theorem blobIndex_injective {ne l1 l2 e1 e2 : Nat} (hne : 0 < ne) (h1 : e1 < ne) (h2 : e2 < ne)
    (h : blobIndex ne l1 e1 = blobIndex ne l2 e2) : l1 = l2 ∧ e1 = e2 := by
  simp only [blobIndex] at h
  have r1 : (l1 * ne + e1) / ne = l1 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hne, Nat.div_eq_of_lt h1, Nat.zero_add]
  have r2 : (l2 * ne + e2) / ne = l2 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hne, Nat.div_eq_of_lt h2, Nat.zero_add]
  have hl : l1 = l2 :=
    calc l1 = (l1 * ne + e1) / ne := r1.symm
      _ = (l2 * ne + e2) / ne := congrArg (· / ne) h
      _ = l2 := r2
  exact ⟨hl, by subst hl; omega⟩

def cpuRow : Bool → Nat → Nat := fun hit v => if hit then 0 else v

def gpuRow : Bool → Nat → Nat := fun hit v => if hit then v else 0

theorem split_partition (hit : Bool) (v : Nat) : cpuRow hit v + gpuRow hit v = v := by
  unfold cpuRow gpuRow; cases hit <;> simp

def countHit : List Bool → Nat := fun
  | [] => 0
  | b :: bs => (if b then 1 else 0) + countHit bs

def countMiss : List Bool → Nat := fun
  | [] => 0
  | b :: bs => (if b then 0 else 1) + countMiss bs

theorem hits_plus_jobs (bs : List Bool) : countHit bs + countMiss bs = bs.length := by
  induction bs with
  | nil => rfl
  | cons b _ ih => unfold countHit countMiss; simp only [List.length_cons]; cases b <;> simp <;> omega

def pcieShare : Nat → Nat → Nat := fun nmiss pn => nmiss * pn / 256

theorem pcie_share_le {nmiss pn : Nat} (hp : pn ≤ 256) : pcieShare nmiss pn ≤ nmiss := by
  simp only [pcieShare]
  calc nmiss * pn / 256 ≤ nmiss * 256 / 256 := Nat.div_le_div_right (Nat.mul_le_mul_left _ hp)
    _ = nmiss := Nat.mul_div_cancel _ (by omega)

theorem pcie_tail_count {nmiss m : Nat} (h : m ≤ nmiss) : nmiss - (nmiss - m) = m := by
  show nmiss - (nmiss - m) = m; omega

theorem plan_fits_kind_array {ntok k : Nat} (ht : ntok ≤ 8) (hk : k ≤ 10) : ntok * k ≤ 128 := by
  calc ntok * k ≤ 8 * 10 := Nat.mul_le_mul ht hk; omega

def stepFailed : Bool → Bool → Bool := fun failed ok => failed || !ok

theorem failure_latches (ok : Bool) : stepFailed true ok = true := by
  cases ok <;> rfl

theorem failure_recorded (failed : Bool) : stepFailed failed false = true := by
  cases failed <;> rfl

def hitsReady : List Bool → Bool := fun flags => flags.all id

theorem hitsReady_each {flags : List Bool} (h : hitsReady flags = true) : ∀ b ∈ flags, b = true := by
  simp only [hitsReady, List.all_eq_true] at h; exact fun b hb => by simpa using h b hb

theorem blob_bytes_derivation : 3 * 640 * 2560 * 9 / 32 = 1382400 := by omega

theorem experts_bin_size : 48 * 512 * 1382400 = 33973862400 := by omega

theorem bytes_per_token : 48 * 10 * 1382400 = 663552000 := by omega

theorem one_layer_experts_bytes : 512 * 1382400 = 707788800 := by omega

end ExpertSourceDispatch

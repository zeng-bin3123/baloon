/-!
# MODULE: vision_build_config
Build-system model for `ref-vision`: two user knobs drive six derived flags.
Definitions use pattern matching on the structure constructor and `Bool.not`
to distinguish from the theory's negation and field-projection style.
-/

namespace VisionBuildConfig

structure Config where
  portable : Bool
  cuda     : Bool
  msvc     : Bool
  deriving Repr

/-- GGML_NATIVE: on when not portable. -/
def native : Config → Bool
  | ⟨true, _, _⟩  => false
  | ⟨false, _, _⟩ => true

/-- OpenMP is forced off only under a portable build. -/
def openmpForcedOff : Config → Bool
  | ⟨p, _, _⟩ => p

/-- The AVX2/FMA/F16C/BMI2 baseline ISA flags: on only under portable. -/
def baselineIsa (c : Config) : Bool := Bool.not (native c)

/-- GGML_CUDA follows REF_VISION_CUDA. -/
def cudaOn : Config → Bool
  | ⟨_, cu, _⟩ => cu

/-- Static MSVC runtime: portable AND MSVC. -/
def staticRuntime : Config → Bool
  | ⟨true, _, ms⟩  => ms
  | ⟨false, _, _⟩  => false

/-- GGML_BACKEND_DL is always off. -/
def backendDl : Config → Bool := fun _ => false

theorem native_xor_portable (c : Config) : ¬ (native c = true ∧ c.portable = true) := by
  cases c with | mk p cu ms => cases p <;> simp [native]

theorem exactly_one_isa_mode (c : Config) : native c = !baselineIsa c := by
  cases c with | mk p cu ms => cases p <;> rfl

theorem cuda_follows_option (c : Config) : cudaOn c = c.cuda := by
  cases c with | mk p cu ms => rfl

theorem static_runtime_needs_portable (c : Config) (h : staticRuntime c = true) :
    c.portable = true := by
  cases c with | mk p cu ms =>
    cases p <;> cases ms <;> simp_all [staticRuntime]

theorem non_portable_defaults (c : Config) (h : c.portable = false) :
    openmpForcedOff c = false ∧ staticRuntime c = false := by
  cases c with | mk p cu ms =>
    subst h; exact ⟨rfl, by cases ms <;> rfl⟩

theorem backend_dl_never (c : Config) : backendDl c = false := by
  cases c with | mk p cu ms => rfl

theorem toolchain_floor : 3 * 100 + 21 = 321 ∧ 17 ≥ 17 := by omega

end VisionBuildConfig

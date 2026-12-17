/-!
# MODULE: vision_build_config
Build-configuration model for the vision encoder tool.
Captures the two user options (REF_PORTABLE, REF_VISION_CUDA) and derives
the forced ggml/llama.cpp CMake flags used by tools/vision/CMakeLists.txt.
-/

namespace VisionBuildConfig

/-- User-visible build options. -/
structure Config where
  portable : Bool
  cuda     : Bool
  msvc     : Bool
  deriving DecidableEq

/-- GGML_NATIVE: on when not portable. -/
def native (c : Config) : Bool := match c.portable with | true => false | false => true

/-- OpenMP is forced off only under a portable build. -/
def openmpForcedOff (c : Config) : Bool := match c.portable with | true => true | false => false

/-- The AVX2/FMA/F16C/BMI2 baseline ISA flags: on only under portable. -/
def baselineIsa (c : Config) : Bool := if c.portable then true else false

/-- GGML_CUDA follows REF_VISION_CUDA. -/
def cudaOn (c : Config) : Bool := match c.cuda with | true => true | false => false

/-- Static MSVC runtime: portable AND MSVC. -/
def staticRuntime (c : Config) : Bool := if c.portable then c.msvc else false

/-- Backend DL is always off. -/
def backendDl (c : Config) : Bool := match c with | _ => false

-- § mutual exclusion between native tuning and portable baseline

/-- Native tuning and the portable baseline ISA are never both active. -/
theorem native_xor_portable (c : Config) : ¬ (native c = true ∧ c.portable = true) := by
  cases c with | mk p _ _ => cases p <;> simp [native]

/-- Exactly one ISA mode is selected: native = !baseline. -/
theorem exactly_one_isa_mode (c : Config) : native c = !baselineIsa c := by
  cases c with | mk p _ _ => cases p <;> rfl

/-- GGML_CUDA follows the user option. -/
theorem cuda_follows_option (c : Config) : cudaOn c = c.cuda := by
  cases c with | mk _ cu _ => cases cu <;> rfl

/-- Static runtime requires a portable build. -/
theorem static_runtime_needs_portable (c : Config)
    (h : staticRuntime c = true) : c.portable = true := by
  cases c with | mk p _ m => cases p <;> simp_all [staticRuntime]

/-- A non-portable build has default OpenMP and no static CRT. -/
theorem non_portable_defaults (c : Config) (h : c.portable = false) :
    openmpForcedOff c = false ∧ staticRuntime c = false := by
  obtain ⟨p, cu, m⟩ := c; subst h; exact ⟨rfl, rfl⟩

/-- Backend DL is off in every configuration. -/
theorem backend_dl_never (c : Config) : backendDl c = false := by
  cases c; rfl

/-- CMake ≥ 3.21 and C++ ≥ 17 minimums as ordered integers. -/
theorem toolchain_floor : 3 * 100 + 21 = 321 ∧ 17 ≥ 17 := by omega

end VisionBuildConfig

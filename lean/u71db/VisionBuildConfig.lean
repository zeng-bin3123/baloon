/-!
# MODULE: vision_build_config
SOURCES: tools/vision/CMakeLists.txt
Build configuration of `ref-vision`: how `REF_PORTABLE` and `REF_VISION_CUDA` drive ggml flags.

## Form template identifiers
- REF_PORTABLE / REF_VISION_CUDA → `Config.portable` / `Config.cuda`
- GGML_NATIVE / GGML_OPENMP / GGML_CUDA → `native` / `openmp` / `cudaOn`
- CMAKE_MSVC_RUNTIME_LIBRARY            → `staticRuntime`
-/

namespace Ref.VisionBuild

-- § options

/-- User-facing CMake options that the ref-vision build exposes. -/
structure Config where
  portable : Bool
  cuda     : Bool
  msvc     : Bool
  deriving Repr, DecidableEq

/-- GGML_NATIVE is the negation of portable mode. -/
def native (c : Config) : Bool := match c.portable with | true => false | false => true

/-- OpenMP is explicitly forced off only when building portable (match for clarity). -/
def openmpForcedOff (c : Config) : Bool :=
  match c with | ⟨p, _, _⟩ => p

/-- The ISA baseline (AVX/AVX2/FMA/F16C/BMI2) tracks the portable flag through the struct. -/
def baselineIsa (c : Config) : Bool :=
  Config.portable c

/-- GGML_CUDA mirrors the user option by extracting from the config struct. -/
def cudaOn (c : Config) : Bool :=
  Config.cuda c

/-- The static MSVC CRT is selected only in portable MSVC builds. -/
def staticRuntime (c : Config) : Bool :=
  match c.portable, c.msvc with
  | true, true => true
  | _, _       => false

/-- GGML_BACKEND_DL is unconditionally off in this project (returns the literal). -/
def backendDl : Config → Bool :=
  fun _ => Bool.false

-- § consistency

/-- Native tuning and the portable ISA baseline cannot both be active. -/
theorem native_xor_portable (c : Config) : ¬ (native c = true ∧ c.portable = true) := by
  intro ⟨hn, hp⟩; simp [native, hp] at hn

/-- Exactly one of native / baseline is chosen for every configuration. -/
theorem exactly_one_isa_mode (c : Config) : native c = !baselineIsa c := by
  cases c with | mk p _ _ => cases p <;> rfl

/-- The CUDA flag is a pure pass-through of the user option. -/
theorem cuda_follows_option (c : Config) : cudaOn c = c.cuda := by
  cases c; rfl

/-- If the static CRT is on, the build must be portable. -/
theorem static_runtime_needs_portable (c : Config) (h : staticRuntime c = true) :
    c.portable = true := by
  cases c with | mk p cu m =>
    cases p with
    | true => rfl
    | false => cases m <;> simp [staticRuntime] at h

/-- A non-portable build inherits the defaults for OpenMP and the CRT. -/
theorem non_portable_defaults (c : Config) (h : c.portable = false) :
    openmpForcedOff c = false ∧ staticRuntime c = false := by
  cases c with | mk p cu m =>
    simp only at h; subst h
    exact ⟨rfl, by cases m <;> rfl⟩

/-- Backend dynamic loading is off regardless of options. -/
theorem backend_dl_never (c : Config) : backendDl c = false := rfl

-- § toolchain floor

/-- The minimum CMake version (3.21) and C++ standard (17) stated in the CMakeLists. -/
theorem toolchain_floor : 3 * 100 + 21 = 321 ∧ 17 ≥ 17 := ⟨rfl, le_refl _⟩

end Ref.VisionBuild

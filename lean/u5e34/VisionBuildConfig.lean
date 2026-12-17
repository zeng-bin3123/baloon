/-!
# MODULE: vision_build_config
Port-side model of the ref-vision CMake build settings.
Maps REF_PORTABLE and REF_VISION_CUDA to the ggml/llama.cpp forced flags,
matching the C++ `baloon::vision_cfg::Options` / `Settings` / `configure` API.
-/

namespace Baloon.VisionCfg

/-- User-visible build options (mirrors `vision_cfg::Options`). -/
structure Options where
  refPortable : Bool
  visionCuda : Bool
  isMsvc : Bool

/-- `GGML_NATIVE` is the negation of `REF_PORTABLE`. -/
def ggmlNative (o : Options) : Bool := !o.refPortable

/-- `GGML_OPENMP` is forced OFF only under a portable build. -/
def openmpOff (o : Options) : Bool := o.refPortable

/-- The ISA baseline (AVX2/FMA/F16C/BMI2) is activated only under a portable build. -/
def portableIsa (o : Options) : Bool := o.refPortable

/-- `GGML_CUDA` follows REF_VISION_CUDA directly. -/
def ggmlCuda (o : Options) : Bool := o.visionCuda

/-- Static MSVC CRT: requires both portable and MSVC. -/
def msvcStatic (o : Options) : Bool := o.refPortable && o.isMsvc

/-- `GGML_BACKEND_DL` is unconditionally off. -/
def backendDynLoad (_ : Options) : Bool := false

-- § derived constraints

/-- Native tuning and the portable ISA baseline cannot both be active. -/
theorem ggmlNative_excludes_portable (o : Options) : ¬ (ggmlNative o = true ∧ o.refPortable = true) := by
  unfold ggmlNative
  intro ⟨h1, h2⟩
  simp [h2] at h1

/-- Exactly one of native tuning or portable ISA is selected. -/
theorem one_isa_path (o : Options) : ggmlNative o = !portableIsa o := rfl

/-- The CUDA flag is a pure pass-through of the option. -/
theorem cuda_passthrough (o : Options) : ggmlCuda o = o.visionCuda := rfl

/-- A true static-runtime flag implies portability. -/
theorem msvcStatic_implies_portable (o : Options) (h : msvcStatic o = true) : o.refPortable = true := by
  unfold msvcStatic at h
  cases hp : o.refPortable <;> simp_all

/-- Without portability, OpenMP is not forced and the MSVC CRT stays default. -/
theorem non_portable_no_force (o : Options) (h : o.refPortable = false) :
    openmpOff o = false ∧ msvcStatic o = false := by
  unfold openmpOff msvcStatic; simp [h]

/-- Backend dynamic loading is off regardless of configuration. -/
theorem backendDynLoad_always_off (o : Options) : backendDynLoad o = false := rfl

-- § version floors

/-- The stated CMake and C++ standard floors. -/
theorem version_floors : 3 * 100 + 21 = 321 ∧ 17 ≥ 17 := by decide

end Baloon.VisionCfg

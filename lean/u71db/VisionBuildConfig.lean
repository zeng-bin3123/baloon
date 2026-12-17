/-!
# MODULE: vision_build_config
SOURCES: tools/vision/CMakeLists.txt
Build configuration model for ref-vision: REF_PORTABLE and REF_VISION_CUDA option interactions.
-/

namespace Baloon.VisionCfg

-- § build options

/-- The two user-visible toggles plus the platform flag. -/
structure BuildOpts where
  portableMode : Bool
  cudaEnabled : Bool
  isMsvc : Bool

/-- Native tuning is on exactly when portable mode is off. -/
def nativeTuning (o : BuildOpts) : Bool := !o.portableMode

/-- OpenMP is forced off only in portable builds. -/
def openmpSuppressed (o : BuildOpts) : Bool := o.portableMode

/-- The AVX2/FMA/F16C/BMI2 baseline ISA flags are set only in portable builds. -/
def baselineIsaActive (o : BuildOpts) : Bool := o.portableMode

/-- GGML_CUDA mirrors the user's cuda toggle. -/
def ggmlCuda (o : BuildOpts) : Bool := o.cudaEnabled

/-- Static MSVC runtime is used only in portable MSVC builds. -/
def staticMsvcRt (o : BuildOpts) : Bool := o.portableMode && o.isMsvc

/-- Backend dynamic loading is always disabled. -/
def backendDynLoad (_ : BuildOpts) : Bool := false

-- § consistency invariants

/-- Native tuning and the portable baseline are mutually exclusive. -/
theorem native_excludes_portable (o : BuildOpts) :
    ¬ (nativeTuning o = true ∧ o.portableMode = true) := by
  unfold nativeTuning; intro ⟨h1, h2⟩; simp [h2] at h1

/-- Exactly one ISA policy is active at any time. -/
theorem isa_xor (o : BuildOpts) : nativeTuning o = !baselineIsaActive o := rfl

/-- The CUDA flag is a pure pass-through. -/
theorem cuda_passthrough (o : BuildOpts) : ggmlCuda o = o.cudaEnabled := rfl

/-- The static runtime requires portable mode. -/
theorem staticRt_requires_portable (o : BuildOpts) (h : staticMsvcRt o = true) :
    o.portableMode = true := by
  unfold staticMsvcRt at h; cases hp : o.portableMode <;> simp_all

/-- A non-portable build uses no forced suppressions and no static runtime. -/
theorem nonPortable_defaults (o : BuildOpts) (h : o.portableMode = false) :
    openmpSuppressed o = false ∧ staticMsvcRt o = false := by
  unfold openmpSuppressed staticMsvcRt; simp [h]

/-- Backend DL is off unconditionally. -/
theorem backendDl_always_off (o : BuildOpts) : backendDynLoad o = false := rfl

-- § version requirements

/-- CMake 3.21 and C++17 as ordered integers. -/
theorem version_floor : 3 * 100 + 21 = 321 ∧ 17 ≥ 17 := by decide

end Baloon.VisionCfg

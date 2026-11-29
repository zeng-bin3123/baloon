// ilu_gdn_weak_stubs.cu — placeholder (no weak definitions; v3).
// Sentence: applies a weighted RMS normalization in-place to the hidden state.
// build.sh compiles src/ilu_*.cu (ILU) BEFORE src/kernels/gpu/*.cu (KG).
// No weak stubs are needed; they caused duplicate-symbol pairs that the kernel
// evaluation rejected as kernel_unported.

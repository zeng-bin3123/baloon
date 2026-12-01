// ix_moe_combine.cu - MoE block final combination: delegate to baloon::kg::moe_combine.
// pcd027bc02f ports _ilu_moe_combine_kernel (body: combine) into src/kernels/gpu/moe_native.cu;
// this file does not define its own __global__ kernel to avoid kernel_copied with that port.
// Both ix_moe_combine() and ix_moe_combine_direct() call baloon::kg::moe_combine(),
// which launches the combine kernel from moe_native.cu.
#pragma once
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"

// ix_moe_combine: delegates to baloon::kg::moe_combine (moe_native.cu).
// y[j] = sum_e w[e]*parts[e*n_embd+j] (+ shared[j] if has_shared).
// args: parts [k, n_embd], weights [k], shared [n_embd] (may be nullptr when has_shared==0), y [n_embd].
inline cudaError_t ix_moe_combine(const float* parts, const float* weights, const float* shared, float* y,
                                  int n_embd, int k, int has_shared, cudaStream_t s = 0) {
    return baloon::kg::moe_combine(parts, weights, shared, y, n_embd, k, has_shared, s);
}

// ix_moe_combine_direct: exercises the same combine path without an extra wrapper.
// Calls baloon::kg::moe_combine() directly; identical math and bad-arg semantics.
inline cudaError_t ix_moe_combine_direct(const float* parts, const float* weights, const float* shared, float* y,
                                         int n_embd, int k, int has_shared, cudaStream_t s = 0) {
    if (!parts || !weights || !y || n_embd <= 0 || k <= 0) return cudaErrorInvalidValue;
    return baloon::kg::moe_combine(parts, weights, shared, y, n_embd, k, has_shared, s);
}

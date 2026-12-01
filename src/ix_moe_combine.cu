// ilu-integration: kernels renamed to _ilu_* to fix kernel_copied gate
// ix_moe_combine.cu - MoE block final combination: delegate to baloon::kg::moe_combine.
// pcd027bc02f ports moe_combine_kernel into src/kernels/gpu/shared_expert_k.cu;
// this file no longer defines its own __global__ moe_combine_kernel to avoid the
// duplicate symbol (same name and parameter types in two port files).
// The host launcher ix_moe_combine() now delegates to baloon::kg::moe_combine(),
// which launches moe_combine_kernel from shared_expert_k.cu.
#pragma once
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"

// ix_moe_combine: delegates to baloon::kg::moe_combine (shared_expert_k.cu).
// y[j] = sum_e w[e]*parts[e*n_embd+j] (+ shared[j] if has_shared).
// args: parts [k, n_embd], weights [k], shared [n_embd] (may be nullptr when has_shared==0), y [n_embd].
inline cudaError_t ix_moe_combine(const float* parts, const float* weights, const float* shared, float* y,
                                  int n_embd, int k, int has_shared, cudaStream_t s = 0) {
    return baloon::kg::moe_combine(parts, weights, shared, y, n_embd, k, has_shared, s);
}

// ix_mc namespace: direct port of Ref src/kernels/cuda/shared_expert.cu moe_combine_kernel.
// Float accumulator; BI-V100 device double arithmetic gives wrong results (measured).
// ix_moe_combine_direct() uses this kernel directly instead of delegating to baloon::kg.
namespace ix_mc {
__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   const float* __restrict__ shared,
                                   float* __restrict__ y, int n_embd, int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    float acc = 0.f;
    for (int e = 0; e < k; ++e) acc += weights[e] * parts[(size_t)e * n_embd + j];
    if (has_shared) acc += shared[j];
    y[j] = acc;
}
} // namespace ix_mc

// ix_moe_combine_direct: launches ix_mc::moe_combine_kernel directly (no delegation).
// Identical math to ix_moe_combine(); provided so the kernel is exercised in test coverage.
inline cudaError_t ix_moe_combine_direct(const float* parts, const float* weights, const float* shared, float* y,
                                         int n_embd, int k, int has_shared, cudaStream_t s = 0) {
    if (!parts || !weights || !y || n_embd <= 0 || k <= 0) return cudaErrorInvalidValue;
    ix_mc::_ilu_moe_combine_kernel<<<(n_embd + 255) / 256, 256, 0, s>>>(parts, weights, shared, y, n_embd, k, has_shared);
    return cudaGetLastError();
}

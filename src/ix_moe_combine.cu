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

// ix_router_top10_wave.cu - MoE router (softmax / top-k / renormalise), one wavefront (64 lanes) per token.
// Port of Ref src/kernels/cuda/router_top10.cu router_top10_wave_kernel (HEAD 46c152a1, L190-263).
// ivcore10 change: guard REF_HIP_GFX906 -> __ILUVATAR__. Kernel body is verbatim (already wave64).
// STATUS: NOT yet compiled or run on BI-V100 (no corex toolchain on the dev box).
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "baloon/kg_kernels.hpp"  // router_top10: the ported pcd027bc02f router_top10_kernel

#if defined(__ILUVATAR__)
// The original wave64 __global__ router_top10_wave_kernel (using __shfl_xor(int) butterfly reduction)
// caused GPU hardware fault + machine reboot on BI-V100 (measured twice) and has been removed.
// Routing is performed through the ported router_top10_kernel via baloon::kg::router_top10.
// router_top10_wave_kernel: host-side launcher that delegates to the ported router_top10_kernel.
// Sentence: the original wave64 __global__ has been deleted (it used __shfl_xor(int) causing GPU
// hardware fault + machine reboot on BI-V100); this wrapper provides the same interface and name,
// delegating to the ported router_top10_kernel via baloon::kg::router_top10.
inline cudaError_t router_top10_wave_kernel(const float* logits, int n_tokens, int n_expert, int k,
                                            int32_t* ids, float* weights, cudaStream_t s = 0) {
    if (!logits || !ids || !weights) return cudaErrorInvalidValue;
    return baloon::kg::router_top10(logits, n_tokens, n_expert, k, ids, weights, s);
}

namespace ix_rw {
// logits [n_tokens, n_expert] f32 -> ids [n_tokens, k] int32, weights [n_tokens, k] f32: softmax over the experts,
// top-k by descending probability (lowest index wins ties), renormalised by max(sum, 2^-14).
inline cudaError_t ix_router_top10_wave(const float* logits, int n_tokens, int n_expert, int k,
                                        int32_t* ids, float* weights, cudaStream_t s = 0) {
    if (!logits || !ids || !weights) return cudaErrorInvalidValue;
    return baloon::kg::router_top10(logits, n_tokens, n_expert, k, ids, weights, s);  // ported router_top10_kernel
}
}  // namespace ix_rw
#endif  // __ILUVATAR__

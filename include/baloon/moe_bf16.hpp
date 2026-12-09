// moe_bf16.hpp — forwards all MoE declarations to q35_moe.hpp; re-declares or forwards to it and defines nothing.
// Scope sentence: "include/baloon/moe_bf16.hpp only re-declares or forwards to q35_moe.hpp and defines nothing."
// All types (baloon::kg::MoeBf16Weights, baloon::kg::MoeBf16Dims, baloon::pfexp::RoutedExpertsBf16, etc.)
// and all function declarations are now in include/baloon/q35_moe.hpp, declared once there.
#pragma once
#include "baloon/q35_moe.hpp"

// pfexp: the multi-token routed-expert BF16 products of the MoE block, defined in
// src/prefill/expert_bf16.cu (compiled as a separate TU by build.sh alongside pfexp_smoke_main.cu).
// Declarations here so pfexp_smoke_main.cu (which includes this header) finds them.
// q35_moe.cu does NOT include expert_bf16.cu and defines none of these symbols.
namespace baloon {
namespace pfexp {
#ifdef __CUDACC__
__global__ void expert_gu_bf16_kernel(const uint16_t* __restrict__ gate_up_w, const int32_t* __restrict__ ids,
                                      const float* __restrict__ x, float* __restrict__ act, int hidden, int ff,
                                      int k, int n_expert, int only_e);
__global__ void expert_down_bf16_kernel(const uint16_t* __restrict__ down_w, const int32_t* __restrict__ ids,
                                        const float* __restrict__ wts, const float* __restrict__ act,
                                        const float* prior, float* y, int ff, int hidden, int k, int n_expert,
                                        int only_e, int accumulate);
#endif
int expert_gu_bf16_launch(const uint16_t* gate_up_w, const int32_t* ids, const float* x, float* act, int ff,
                          int hidden, int T, int k, int n_expert, cudaStream_t s);
int expert_down_bf16_launch(const uint16_t* down_w, const int32_t* ids, const float* wts, const float* act,
                            const float* prior, float* y, int ff, int hidden, int T, int k, int n_expert,
                            cudaStream_t s);
int expert_gu_bf16_staged_launch(const uint16_t* gate_up_slice, int expert, const int32_t* ids, const float* x,
                                 float* act, int ff, int hidden, int T, int k, int n_expert, cudaStream_t s);
int expert_down_bf16_staged_launch(const uint16_t* down_slice, int expert, const int32_t* ids, const float* wts,
                                   const float* act, const float* prior, float* y, int ff, int hidden, int T, int k,
                                   int n_expert, int first, cudaStream_t s);
using TensorLookup = const uint16_t* (*)(const char* name, void* ctx);
struct RoutedExpertsBf16 {
    const uint16_t* gate_up = nullptr;
    const uint16_t* down = nullptr;
};
int bind_routed_experts(const char* mlp_prefix, TensorLookup lookup, void* ctx, RoutedExpertsBf16* out);
int routed_experts_bf16(const RoutedExpertsBf16& w, const int32_t* ids, const float* wts, const float* x,
                        float* act_scratch, const float* prior, float* y, int T, cudaStream_t s);
}  // namespace pfexp
}  // namespace baloon

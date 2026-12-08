// moe_bf16.hpp - the BF16 MoE block of Qwen3.5-MoE (src/kernels/gpu/moe_bf16_layer.cu): one block per text layer
// (model.language_model.layers.<i>.mlp., i < 40), same shapes for all.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace baloon {
namespace kg {
// MoeBf16Weights: one MoE block's BF16 tensors, as stored in the safetensors.
//   router [n_expert, hidden] (mlp.gate.weight); gate_up_proj [n_expert, 2*ff, hidden] (mlp.experts.gate_up_proj);
//   down_proj [n_expert, hidden, ff] (mlp.experts.down_proj); sh_gate / sh_up [shared_ff, hidden]; sh_down [hidden, shared_ff];
//   sh_scalar [1, hidden] (mlp.shared_expert_gate.weight).
struct MoeBf16Weights {
    const uint16_t* router = nullptr;
    const uint16_t* gate_up_proj = nullptr;
    const uint16_t* down_proj = nullptr;
    const uint16_t* sh_gate = nullptr;
    const uint16_t* sh_up = nullptr;
    const uint16_t* sh_down = nullptr;
    const uint16_t* sh_scalar = nullptr;
};
// MoeBf16Lookup: returns the device pointer of the BF16 tensor with this exact name, or nullptr.
using MoeBf16Lookup = const uint16_t* (*)(const char* name, void* ctx);
// bf16_moe_bind: fills w from lookup(mlp_prefix + group) for the seven groups; cudaErrorInvalidValue if any is missing.
cudaError_t bf16_moe_bind(const char* mlp_prefix, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w);
// bf16_moe_bind_layer: binds text layer `layer` ("model.language_model.layers.{layer}.mlp.*");
// cudaErrorInvalidValue if layer is outside [0, n_layers) or any group is missing.
cudaError_t bf16_moe_bind_layer(int layer, int n_layers, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w);
// MoeBf16Dims: Qwen3.5-MoE uses hidden 2048, n_expert 256, top_k 8, ff 512 (moe_intermediate_size),
// shared_ff 512 (shared_expert_intermediate_size), for each of the 40 text layers.
struct MoeBf16Dims { int hidden = 0, n_expert = 0, top_k = 0, ff = 0, shared_ff = 0; };
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d);
// bf16_moe_route: the router of one MoE block. logits = mlp.gate.weight [n_expert, hidden] . x (bf16_f32_mmvf_kernel),
// then softmax over all n_expert logits, the top_k largest, renormalised to sum 1 (router_top10_kernel):
// ids [top_k] int32, wts [top_k] f32, logits [n_expert] f32 scratch, all device memory.
cudaError_t bf16_moe_route(const uint16_t* router, const MoeBf16Dims& d, const float* x,
                           float* logits, int32_t* ids, float* wts, cudaStream_t s = 0);
// bf16_moe_shared: the shared expert of one MoE block, at shared_ff:
// shared = sigmoid(shared_expert_gate . x) * down_proj . (silu(gate_proj . x) * (up_proj . x))   [hidden] f32.
// scratch must hold shared_expert_scratch_bytes(1, hidden, shared_ff) bytes.
cudaError_t bf16_moe_shared(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* shared,
                            void* scratch, size_t scratch_bytes, cudaStream_t s = 0);
// bf16_moe_block: the MoE block for one token, x [hidden] f32 -> y [hidden] f32 (y may alias x).
// y = routed sum + sigmoid(shared_expert_gate . x) * shared_expert(x), the shared term added plain.
cudaError_t bf16_moe_block(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* y,
                           void* scratch, size_t scratch_bytes, cudaStream_t s = 0);
}  // namespace kg

// pfexp: the multi-token routed-expert BF16 products of the MoE block. Every name below is defined only in
// src/driver/q35_moe.cu (q35_moe.cu #includes src/prefill/expert_bf16.cu so q35_moe.o is the single TU
// that holds them all); this header declares them so callers can include just this header.
namespace pfexp {
#ifdef __CUDACC__
// act[t*k+r, j] = silu(gate_up_proj[e] row j . x[t]) * (row ff+j . x[t]), e = ids[t*k+r]; only_e >= 0: staged slice.
__global__ void expert_gu_bf16_kernel(const uint16_t* __restrict__ gate_up_w, const int32_t* __restrict__ ids,
                                      const float* __restrict__ x, float* __restrict__ act, int hidden, int ff,
                                      int k, int n_expert, int only_e);
// y[t, row] = (prior or y) + sum_r wts[t*k+r] * (down_proj[e] row `row` . act[t*k+r]); only_e >= 0: staged slice.
__global__ void expert_down_bf16_kernel(const uint16_t* __restrict__ down_w, const int32_t* __restrict__ ids,
                                        const float* __restrict__ wts, const float* __restrict__ act,
                                        const float* prior, float* y, int ff, int hidden, int k, int n_expert,
                                        int only_e, int accumulate);
#endif
// Launchers: 0, a CUDA error code, or -1 on invalid arguments (nothing launched).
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
// RoutedExpertsBf16: one layer's two stacked groups, mlp.experts.gate_up_proj and mlp.experts.down_proj.
using TensorLookup = const uint16_t* (*)(const char* name, void* ctx);
struct RoutedExpertsBf16 {
    const uint16_t* gate_up = nullptr;
    const uint16_t* down = nullptr;
};
// bind_routed_experts: looks up mlp_prefix + "mlp.experts.gate_up_proj" / "mlp.experts.down_proj"; -1 if missing.
int bind_routed_experts(const char* mlp_prefix, TensorLookup lookup, void* ctx, RoutedExpertsBf16* out);
// routed_experts_bf16: the routed half of the MoE block over T tokens (model geometry, top 8):
// y[t] = prior[t] + sum_r wts[t*8+r] * down(e_r, swiglu(gate_up(e_r, x[t]))). act_scratch [T*8, 512] f32.
int routed_experts_bf16(const RoutedExpertsBf16& w, const int32_t* ids, const float* wts, const float* x,
                        float* act_scratch, const float* prior, float* y, int T, cudaStream_t s);
}  // namespace pfexp
}  // namespace baloon

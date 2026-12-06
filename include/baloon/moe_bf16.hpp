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
}  // namespace baloon

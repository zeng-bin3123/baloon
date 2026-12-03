// moe_bf16.hpp - the BF16 MoE block of Qwen3.5-MoE (src/kernels/gpu/moe_bf16_layer.cu): one block per text layer
// (model.language_model.layers.<i>.mlp.) and one for the MTP layer (mtp.layers.0.mlp.), same shapes for all.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace baloon {
namespace kg {
// MoeBf16Weights: one MoE block's BF16 tensors, as stored in the safetensors.
//   router [n_expert, hidden] (mlp.gate.weight); gate_up [n_expert, 2*ff, hidden] (mlp.experts.gate_up_proj);
//   down [n_expert, hidden, ff] (mlp.experts.down_proj); sh_gate / sh_up [shared_ff, hidden]; sh_down [hidden, shared_ff];
//   sh_scalar [1, hidden] (mlp.shared_expert_gate.weight).
struct MoeBf16Weights {
    const uint16_t* router = nullptr;
    const uint16_t* gate_up = nullptr;
    const uint16_t* down = nullptr;
    const uint16_t* sh_gate = nullptr;
    const uint16_t* sh_up = nullptr;
    const uint16_t* sh_down = nullptr;
    const uint16_t* sh_scalar = nullptr;
};
// MoeBf16Lookup: returns the device pointer of the BF16 tensor with this exact name, or nullptr.
using MoeBf16Lookup = const uint16_t* (*)(const char* name, void* ctx);
// bf16_moe_bind: fills w from lookup(mlp_prefix + group) for the seven groups; cudaErrorInvalidValue if any is missing.
cudaError_t bf16_moe_bind(const char* mlp_prefix, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w);
// bf16_moe_bind_layer: binds text layer `layer` (is_mtp == 0, "model.language_model.layers.{i}.mlp.experts.*") or
// MTP layer `layer` (is_mtp != 0, "mtp.layers.{i}.mlp.experts.*"); cudaErrorInvalidValue if any group is missing.
cudaError_t bf16_moe_bind_layer(int layer, int is_mtp, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w);
// MoeBf16Dims: Qwen3.5-MoE uses hidden 2048, n_expert 256, top_k 8, ff 512 (moe_intermediate_size),
// shared_ff 512 (shared_expert_intermediate_size), for the 40 text layers and the MTP layer alike.
struct MoeBf16Dims { int hidden = 0, n_expert = 0, top_k = 0, ff = 0, shared_ff = 0; };
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d);
// bf16_moe_block: the MoE block for one token, x [hidden] f32 -> y [hidden] f32 (y may alias x).
// y = routed sum + sigmoid(shared_expert_gate . x) * shared_expert(x), the shared term added plain.
cudaError_t bf16_moe_block(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* y,
                           void* scratch, size_t scratch_bytes, cudaStream_t s = 0);
}  // namespace kg
}  // namespace baloon

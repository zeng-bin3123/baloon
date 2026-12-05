// q35_moe.hpp — Sentence 1: the sparse MoE FFN for one token, for all 40 layers.
// Declared as moe_step(w, scratch, xn_dev, out_dev, s); the driver fills MoeBf16Weights
// from the Layer struct via bf16_moe_bind_layer (moe_bf16.hpp).
#pragma once
#include "baloon/moe_bf16.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace baloon {
namespace q35 {

// Qwen3.5-MoE dimensions, same for all 40 text layers.
static constexpr int kMoeHidden   = 2048;
static constexpr int kMoeNExpert  = 256;
static constexpr int kMoeTopK     = 8;
static constexpr int kMoeFF       = 512;   // moe_intermediate_size
static constexpr int kMoeSharedFF = 512;   // shared_expert_intermediate_size

// MoeScratch: device scratch buffer for one moe_step call.
struct MoeScratch {
    void*  buf   = nullptr;
    size_t bytes = 0;
};

// moe_scratch_bytes: required device scratch bytes for moe_step.
size_t moe_scratch_bytes();

// moe_step: the sparse MoE FFN for one token.
//   w        — seven BF16 weight pointers bound by bf16_moe_bind_layer (moe_bf16.hpp).
//   scratch  — device scratch >= moe_scratch_bytes().
//   xn_dev   — [2048] f32, the post-layernorm hidden state (device).
//   out_dev  — [2048] f32 output (device); may alias xn_dev.
//   s        — CUDA stream.
// Implements Sentences 2-8 of the scope: router, top-k, expert staging, per-expert
// gate_up/SwiGLU/down, shared expert with sigmoid scalar gate, and the final combine.
cudaError_t moe_step(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s);

// Template overload: accepts any Layer type that has a moe sub-struct of type MoeWeights
// (the original baloon::q35::Layer from q35_model.hpp always has this sub-struct).
// q35_weights.cpp step 4 stores the expert stacks as L.moe.gate_up / L.moe.down (host
// or device-mapped pointers), and the shared-expert tensors in the other moe.* fields.
template <class Layer>
inline cudaError_t moe_step(const Layer& L, MoeScratch& scratch,
                             const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    kg::MoeBf16Weights w;
    w.router      = L.moe.router;
    w.gate_up_proj = L.moe.gate_up;
    w.down_proj    = L.moe.down;
    w.sh_gate      = L.moe.sh_gate;
    w.sh_up        = L.moe.sh_up;
    w.sh_down      = L.moe.sh_down;
    w.sh_scalar    = L.moe.sh_scalar;
    return moe_step(w, scratch, xn_dev, out_dev, s);
}

}  // namespace q35
}  // namespace baloon


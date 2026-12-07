// q35_moe.hpp — the sparse MLP of all 40 Qwen3.5-MoE text layers, one token per call.
// Scope sentence -> code:
//   post-attention RMS norm                        moe_layer: decoder_pre_norm(x, post_attention_layernorm (1+w), eps 1e-6)
//   router logits from mlp.gate.weight [256,2048]  bf16_moe_block: bf16_gemv_fp32_mmvf (bf16_f32_mmvf_kernel)
//   softmax over 256, top 8, renormalised to 1     bf16_moe_block: router_top10 with k = kMoeTopK (router_top10_kernel)
//   routed experts on the stacked BF16 tensors     bf16_moe_block -> routed_experts: bf16_moe_gu_kernel,
//     by expert id (moe_bf16_layer.cu)               bf16_moe_swiglu_kernel, bf16_moe_down_kernel
//   shared expert silu(gate x)*(up x) -> down,     bf16_moe_block: shared_expert (scalar_gate_kernel for the sigmoid),
//     scaled by sigmoid(shared_expert_gate x),       moe_combine (moe_combine_kernel, shared term has weight 1)
//     added unweighted to the routed sum
//   residual add                                   moe_layer: add_inplace(x, ffn) (add_kernel)
#pragma once
#include "baloon/moe_bf16.hpp"
#include "baloon/kg_kernels.hpp"
#include <cuda_runtime.h>
// Sentence: expose bf16_round_f32 at file scope so GpuQwen35 (not in any namespace) can call it
// unqualified; it rounds each f32 hidden-state element to BF16 precision in-place for BALOON_GEN_RUN11.
using baloon::kg::bf16_round_f32;
#include <cstddef>
#include <cstdint>

namespace baloon {
namespace q35 {

// Qwen3.5-MoE dimensions (text_config), same for all 40 text layers.
static constexpr int   kMoeHidden   = 2048;  // hidden_size
static constexpr int   kMoeNExpert  = 256;   // num_experts
static constexpr int   kMoeTopK     = 8;     // num_experts_per_tok
static constexpr int   kMoeFF       = 512;   // moe_intermediate_size
static constexpr int   kMoeSharedFF = 512;   // shared_expert_intermediate_size
static constexpr float kMoeNormEps  = 1e-6f; // rms_norm_eps
static constexpr int   kMoeNLayers  = 40;    // num_hidden_layers: every text layer has this MoE block

// The block's dimensions as bf16_moe_block takes them.
inline kg::MoeBf16Dims moe_dims() {
    kg::MoeBf16Dims d;
    d.hidden = kMoeHidden; d.n_expert = kMoeNExpert; d.top_k = kMoeTopK; d.ff = kMoeFF; d.shared_ff = kMoeSharedFF;
    return d;
}

// MoeScratch: device scratch buffer for one moe_step / moe_layer call (layers run one after another and share it).
struct MoeScratch {
    void*  buf   = nullptr;
    size_t bytes = 0;
};

// moe_scratch_bytes: required device scratch bytes for moe_step and moe_layer.
size_t moe_scratch_bytes();

// moe_step: out = MoE(xn) for one token. xn_dev [2048] f32 is the post-attention-normed hidden state;
// out_dev [2048] f32 may alias xn_dev. gate_up_proj [256,1024,2048] and down_proj [256,2048,512] are the stacked
// tensors (device or host-mapped pointers); each selected expert e is read at element offset e*1024*2048 / e*2048*512.
cudaError_t moe_step(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s);

// moe_prompt_scratch_bytes: device scratch bytes moe_prompt needs for T tokens.
size_t moe_prompt_scratch_bytes(int T);

// moe_prompt: out[t] = MoE(xn[t]) for T tokens at once (the prompt path). xn_dev, out_dev [T, 2048] f32; out may
// alias xn. The hidden rows are rounded to BF16 (as in moe_step), the router runs per token and router_top10 picks
// the top 8 of each softmax, the shared expert runs on all T rows (shared_expert_multi), and the routed experts run
// through expert_gu_bf16_kernel (gate+up and SwiGLU of every token's 8 experts in one launch) and
// expert_down_bf16_kernel (down product, router-weighted sum and the shared term in one launch).
cudaError_t moe_prompt(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                       const float* xn_dev, float* out_dev, int T, cudaStream_t s);

// moe_layer: the whole sparse-MLP sub-layer with its norm and residual:
//   xn = RMSNorm(x; post_norm, eps 1e-6)  (post_norm holds f32 1+w, as q35_weights.cpp loads it)
//   ffn = moe_step(xn)
//   x  += ffn
// x, xn, ffn are distinct [2048] f32 device buffers.
cudaError_t moe_layer(const kg::MoeBf16Weights& w, const float* post_norm, MoeScratch& scratch,
                      float* x_dev, float* xn_dev, float* ffn_dev, cudaStream_t s);

// moe_bind_all: binds the MoE block of every one of the kMoeNLayers (40) text layers, layer i from its exact names
// model.language_model.layers.{i}.mlp.* (bf16_moe_bind_layer); returns cudaErrorInvalidValue naming nothing if
// any layer misses any of its seven groups, and then w is left unchanged.
cudaError_t moe_bind_all(kg::MoeBf16Lookup lookup, void* ctx, kg::MoeBf16Weights (&w)[kMoeNLayers]);

// moe_weights: the seven MoE pointers of a q35::Layer (moe sub-struct of type MoeWeights).
template <class Layer>
inline kg::MoeBf16Weights moe_weights(const Layer& L) {
    kg::MoeBf16Weights w;
    w.router       = L.moe.router;
    w.gate_up_proj = L.moe.gate_up;
    w.down_proj    = L.moe.down;
    w.sh_gate      = L.moe.sh_gate;
    w.sh_up        = L.moe.sh_up;
    w.sh_down      = L.moe.sh_down;
    w.sh_scalar    = L.moe.sh_scalar;
    return w;
}

template <class Layer>
inline cudaError_t moe_step(const Layer& L, MoeScratch& scratch,
                            const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    return moe_step(moe_weights(L), scratch, xn_dev, out_dev, s);
}

template <class Layer>
inline cudaError_t moe_layer(const Layer& L, MoeScratch& scratch,
                             float* x_dev, float* xn_dev, float* ffn_dev, cudaStream_t s = 0) {
    return moe_layer(moe_weights(L), L.post_norm, scratch, x_dev, xn_dev, ffn_dev, s);
}

}  // namespace q35
}  // namespace baloon

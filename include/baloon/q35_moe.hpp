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
#include "baloon/kg_kernels.hpp"
#include <cuda_runtime.h>
// Sentence: expose bf16_round_f32 at file scope so GpuQwen35 (not in any namespace) can call it
// unqualified; it rounds each f32 hidden-state element to BF16 precision in-place for BALOON_GEN_RUN11.
using baloon::kg::bf16_round_f32;
#include <cstddef>
#include <cstdint>

namespace baloon {
namespace kg {
// kg:: MoE types — formerly in moe_bf16.hpp, declared once here so moe_bf16.hpp can forward to q35_moe.hpp.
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
// MoeBf16Dims: Qwen3.5-MoE uses hidden 2048, n_expert 256, top_k 8, ff 512, shared_ff 512, 40 layers.
struct MoeBf16Dims { int hidden = 0, n_expert = 0, top_k = 0, ff = 0, shared_ff = 0; };
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d);
// bf16_moe_route: router logits via bf16_f32_mmvf_kernel, then softmax+top_k+renorm via router_top10_kernel.
cudaError_t bf16_moe_route(const uint16_t* router, const MoeBf16Dims& d, const float* x,
                           float* logits, int32_t* ids, float* wts, cudaStream_t s = 0);
// bf16_moe_shared: shared expert — sigmoid(scalar.x)*down(silu(gate.x)*(up.x)), scratch >= shared_expert_scratch_bytes.
cudaError_t bf16_moe_shared(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* shared,
                            void* scratch, size_t scratch_bytes, cudaStream_t s = 0);
// bf16_moe_block: full MoE block for one token — routed sum + gated shared expert, scratch >= bf16_moe_block_scratch_bytes.
cudaError_t bf16_moe_block(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* y,
                           void* scratch, size_t scratch_bytes, cudaStream_t s = 0);
}  // namespace kg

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

// pfexp: the multi-token routed-expert BF16 products of the MoE block, defined in exactly one
// translation unit src/driver/q35_moe.cu (q35_moe.cu #includes src/prefill/expert_bf16.cu so
// q35_moe.o is the single TU that holds them all); declared once here in q35_moe.hpp.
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

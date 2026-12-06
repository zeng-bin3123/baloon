// q35_moe.cu — definitions of moe_scratch_bytes(), moe_step() and moe_layer() declared in
// include/baloon/q35_moe.hpp (moe conversation).
// moe_step delegates to kg::bf16_moe_block, which runs bf16_moe_gu_kernel, bf16_moe_swiglu_kernel and
// bf16_moe_down_kernel per selected expert and bf16_moe_weighted_sum_kernel for the router-weighted sum,
// then moe_combine_kernel to add the gated shared expert unweighted, for every one of the 40 layers.
#define QSA_NO_GLOBAL_CONSTS 1
#include <cuda_runtime.h>
#include "baloon/q35_moe.hpp"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace q35 {

static constexpr int H   = kMoeHidden;
static constexpr int NE  = kMoeNExpert;
static constexpr int K   = kMoeTopK;
static constexpr int FF  = kMoeFF;
static constexpr int SFF = kMoeSharedFF;

size_t moe_scratch_bytes() {
    const kg::MoeBf16Dims dims{H, NE, K, FF, SFF};
    return kg::bf16_moe_block_scratch_bytes(dims);
}

cudaError_t moe_step(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s) {
    const kg::MoeBf16Dims dims{H, NE, K, FF, SFF};
    if (!xn_dev || !out_dev || !scratch.buf || scratch.bytes < kg::bf16_moe_block_scratch_bytes(dims))
        return cudaErrorInvalidValue;
    return kg::bf16_moe_block(w, dims, xn_dev, out_dev, scratch.buf, scratch.bytes, s);
}

// moe_layer: xn = RMSNorm(x)*(1+post_attention_layernorm) (rms_norm_weighted_kernel via decoder_pre_norm, eps 1e-6);
// ffn = moe_step(xn); x += ffn (add_kernel via add_inplace).
cudaError_t moe_layer(const kg::MoeBf16Weights& w, const float* post_norm, MoeScratch& scratch,
                      float* x_dev, float* xn_dev, float* ffn_dev, cudaStream_t s) {
    if (!post_norm || !x_dev || !xn_dev || !ffn_dev) return cudaErrorInvalidValue;
    cudaError_t e = kg::decoder_pre_norm(x_dev, post_norm, xn_dev, 1, H, kMoeNormEps, s);
    if (e != cudaSuccess) return e;
    e = moe_step(w, scratch, xn_dev, ffn_dev, s);
    if (e != cudaSuccess) return e;
    return kg::add_inplace(x_dev, ffn_dev, H, s);
}

// moe_bind_all: binds the MoE block of every one of the kMoeNLayers (40) text layers.
// The MoE block of all 40 layers: router mlp.gate [256,2048] → softmax → top 8 → renormalise;
// routed experts on the stacked BF16 tensors (gate_up_proj / down_proj via bf16_moe_gu_kernel,
// bf16_moe_swiglu_kernel, bf16_moe_down_kernel); shared expert gate/up/down at 512 with swiglu,
// scaled by sigmoid(shared_expert_gate·x) and added unweighted to the routed sum (moe_combine).
cudaError_t moe_bind_all(kg::MoeBf16Lookup lookup, void* ctx, kg::MoeBf16Weights (&w)[kMoeNLayers]) {
    kg::MoeBf16Weights tmp[kMoeNLayers];
    for (int i = 0; i < kMoeNLayers; ++i) {
        const cudaError_t e = kg::bf16_moe_bind_layer(i, kMoeNLayers, lookup, ctx, &tmp[i]);
        if (e != cudaSuccess) return e;
    }
    for (int i = 0; i < kMoeNLayers; ++i) w[i] = tmp[i];
    return cudaSuccess;
}

}  // namespace q35
}  // namespace baloon

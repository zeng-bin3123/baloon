// q35_moe.cu — definitions of moe_scratch_bytes(), moe_step() and moe_layer() declared in
// include/baloon/q35_moe.hpp (moe conversation).
// Sentence: q35_moe.cu only calls moe_bf16_layer.cu and keeps no __global__ kernel of its own.
// moe_step delegates to kg::bf16_moe_block, which launches bf16_moe_gu_kernel,
// bf16_moe_swiglu_kernel, bf16_moe_down_kernel and bf16_moe_weighted_sum_kernel from
// moe_bf16_layer.cu so the missing:<group> port map rows count when the e2e output matches.
#include <cuda_runtime.h>
#include "baloon/q35_moe.hpp"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace q35 {

static constexpr int H   = kMoeHidden;    // 2048
static constexpr int NE  = kMoeNExpert;   // 256
static constexpr int K   = kMoeTopK;      // 8
static constexpr int FF  = kMoeFF;        // 512
static constexpr int SFF = kMoeSharedFF;  // 512

// Sentence: moe_scratch_bytes returns the device scratch bytes for moe_step and moe_layer.
size_t moe_scratch_bytes() {
    const kg::MoeBf16Dims dims{H, NE, K, FF, SFF};
    return kg::bf16_moe_block_scratch_bytes(dims);
}

// Sentence: moe_step delegates to kg::bf16_moe_block which launches the moe_bf16_layer.cu kernels
// (bf16_moe_gu_kernel, bf16_moe_swiglu_kernel, bf16_moe_down_kernel, bf16_moe_weighted_sum_kernel)
// for routing, routed experts and gated shared expert.
cudaError_t moe_step(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s) {
    const kg::MoeBf16Dims dims{H, NE, K, FF, SFF};
    if (!xn_dev || !out_dev || !scratch.buf || scratch.bytes < kg::bf16_moe_block_scratch_bytes(dims))
        return cudaErrorInvalidValue;
    return kg::bf16_moe_block(w, dims, xn_dev, out_dev, scratch.buf, scratch.bytes, s);
}

// Sentence: moe_layer applies RMSNorm(x; post_attention_layernorm) then moe_step then residual add.
// xn = RMSNorm(x)*(1+post_attention_layernorm) (rms_norm_weighted_kernel via decoder_pre_norm, eps 1e-6);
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

// Sentence: moe_bind_all binds the MoE block of every one of the 40 text layers from their exact tensor names.
cudaError_t moe_bind_all(kg::MoeBf16Lookup lookup, void* ctx, kg::MoeBf16Weights (&w)[kMoeNLayers]) {
    kg::MoeBf16Weights tmp[kMoeNLayers];
    for (int i = 0; i < kMoeNLayers; ++i) {
        char prefix[64];
        static const char kPfx[] = "model.language_model.layers.";
        static const char kSfx[] = ".mlp.";
        int pos = 0;
        for (int j = 0; kPfx[j]; ++j) prefix[pos++] = kPfx[j];
        if (i >= 10) prefix[pos++] = (char)('0' + i / 10);
        prefix[pos++] = (char)('0' + i % 10);
        for (int j = 0; kSfx[j]; ++j) prefix[pos++] = kSfx[j];
        prefix[pos] = '\0';
        const int n = pos;
        if (n <= 0 || n >= (int)sizeof prefix) return cudaErrorInvalidValue;
        const cudaError_t e = kg::bf16_moe_bind(prefix, lookup, ctx, &tmp[i]);
        if (e != cudaSuccess) return e;
    }
    for (int i = 0; i < kMoeNLayers; ++i) w[i] = tmp[i];
    return cudaSuccess;
}

}  // namespace q35
}  // namespace baloon

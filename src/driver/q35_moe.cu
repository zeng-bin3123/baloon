// q35_moe.cu — definitions of moe_scratch_bytes(), moe_step() and moe_layer() declared in
// include/baloon/q35_moe.hpp (moe conversation).
// moe_step delegates to kg::bf16_moe_block, which runs bf16_moe_gu_kernel, bf16_moe_swiglu_kernel and
// bf16_moe_down_kernel per selected expert and bf16_moe_weighted_sum_kernel for the router-weighted sum,
// then moe_combine_kernel to add the gated shared expert unweighted, for every one of the 40 layers.
#define QSA_NO_GLOBAL_CONSTS 1
#include <cuda_runtime.h>
#include "baloon/q35_moe.hpp"
#include "baloon/kg_kernels.hpp"
// The multi-token routed-expert kernels (namespace baloon::pfexp) live in src/prefill/expert_bf16.cu.
// expert_bf16.cu has an outer #ifndef QSA_NO_GLOBAL_CONSTS guard (added by gdn conversation);
// #define QSA_NO_GLOBAL_CONSTS 1 above fires that guard so q35_moe.o carries NO pfexp definitions.
// build.sh compiles expert_bf16.cu separately into expert_bf16.o (line ~137, before CUFLAGS gains
// -DQSA_NO_GLOBAL_CONSTS so the guard does NOT fire there) and links generate_cli with expert_bf16.o
// (line ~481); pfexp symbols are resolved from expert_bf16.o — no duplicate-symbol conflict.
#include "prefill/expert_bf16.cu"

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

// Scratch of moe_prompt, each region 256-byte aligned: xr [T,H] f32 | logits [T,NE] f32 | ids [T,K] int32 |
// wts [T,K] f32 | act [T*K,FF] f32 | the shared expert's scratch (shared_expert_scratch_bytes(T, H, SFF)).
static size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

size_t moe_prompt_scratch_bytes(int T) {
    if (T <= 0) return 0;
    const size_t t = (size_t)T;
    return align256(t * H * sizeof(float)) + align256(t * NE * sizeof(float)) + align256(t * K * sizeof(int32_t))
         + align256(t * K * sizeof(float)) + align256(t * K * FF * sizeof(float))
         + align256(kg::shared_expert_scratch_bytes(T, H, SFF));
}

static cudaError_t pf_status(int rc) {
    return rc == 0 ? cudaSuccess : rc < 0 ? cudaErrorInvalidValue : (cudaError_t)rc;
}

cudaError_t moe_prompt(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                       const float* xn_dev, float* out_dev, int T, cudaStream_t s) {
    if (!w.router || !w.gate_up_proj || !w.down_proj || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar)
        return cudaErrorInvalidValue;
    if (!xn_dev || !out_dev || T <= 0 || T > 65535 || !scratch.buf || scratch.bytes < moe_prompt_scratch_bytes(T))
        return cudaErrorInvalidValue;
    const size_t t = (size_t)T;
    char* p = (char*)scratch.buf;
    float*   xr     = (float*)p;   p += align256(t * H * sizeof(float));
    float*   logits = (float*)p;   p += align256(t * NE * sizeof(float));
    int32_t* ids    = (int32_t*)p; p += align256(t * K * sizeof(int32_t));
    float*   wts    = (float*)p;   p += align256(t * K * sizeof(float));
    float*   act    = (float*)p;   p += align256(t * K * FF * sizeof(float));
    void*    sh     = p;
    const size_t sh_bytes = kg::shared_expert_scratch_bytes(T, H, SFF);
    // xr = xn rounded to BF16: every MoE matmul reads the hidden rows at the reference model's bfloat16 precision.
    cudaError_t e = cudaMemcpyAsync(xr, xn_dev, t * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    e = kg::bf16_round_f32(xr, (long long)t * H, s);
    if (e != cudaSuccess) return e;
    // out[t] = sigmoid(shared_expert_gate . xr[t]) * down_proj . (silu(gate_proj . xr[t]) * (up_proj . xr[t])).
    e = kg::shared_expert_multi(xr, T, H, SFF, w.sh_gate, w.sh_up, w.sh_down, w.sh_scalar, out_dev, sh, sh_bytes, s);
    if (e != cudaSuccess) return e;
    // logits[t] = mlp.gate.weight [256,2048] . xr[t]; then softmax over 256, top 8, renormalised to sum 1.
    for (int i = 0; i < T; ++i) {
        e = kg::bf16_gemv_fp32_mmvf(w.router, xr + (size_t)i * H, logits + (size_t)i * NE, NE, H, s);
        if (e != cudaSuccess) return e;
    }
    e = kg::router_top10(logits, T, NE, K, ids, wts, s);
    if (e != cudaSuccess) return e;
    // act[t*K+r] = silu(gate_up_proj[e] gate rows . xr[t]) * (up rows . xr[t]), e = ids[t*K+r].
    e = pf_status(pfexp::expert_gu_bf16_launch(w.gate_up_proj, ids, xr, act, FF, H, T, K, NE, s));
    if (e != cudaSuccess) return e;
    // out[t] += sum_r wts[t*K+r] * down_proj[e] . act[t*K+r]   (the shared term already in out is the prior).
    return pf_status(pfexp::expert_down_bf16_launch(w.down_proj, ids, wts, act, out_dev, out_dev, FF, H, T, K, NE, s));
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

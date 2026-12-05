// q35_moe.cu — definitions of moe_scratch_bytes() and moe_step() declared in
// include/baloon/q35_moe.hpp (moe conversation).
// Each scope sentence launches the named kernel through its kg_kernels.hpp launcher.
#define QSA_NO_GLOBAL_CONSTS 1
#include <cuda_runtime.h>
#include <cstring>
#include "baloon/q35_moe.hpp"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace q35 {

static constexpr int H  = kMoeHidden;
static constexpr int NE = kMoeNExpert;
static constexpr int K  = kMoeTopK;
static constexpr int FF = kMoeFF;
static constexpr int SFF = kMoeSharedFF;
static constexpr long long GU_ELEMS = 1024LL * H;
static constexpr long long DN_ELEMS = (long long)H * FF;
static constexpr size_t SZ_ROUTER  = NE * sizeof(float);
static constexpr size_t SZ_IDS     = K * sizeof(int32_t);
static constexpr size_t SZ_WEIGHTS = K * sizeof(float);
static constexpr size_t SZ_XBF16   = H * sizeof(uint16_t);
static constexpr size_t SZ_STG_GU  = GU_ELEMS * sizeof(uint16_t);
static constexpr size_t SZ_STG_DN  = DN_ELEMS * sizeof(uint16_t);
static constexpr size_t SZ_HGU     = 1024 * sizeof(float);
static constexpr size_t SZ_AACT    = FF * sizeof(float);
static constexpr size_t SZ_ABF16   = FF * sizeof(uint16_t);
static constexpr size_t SZ_PARTS   = (size_t)K * H * sizeof(float);
static constexpr size_t SZ_SHARED  = H * sizeof(float);

size_t moe_scratch_bytes() {
    const size_t sh_scratch = kg::shared_expert_scratch_bytes(1, H, SFF);
    return SZ_ROUTER + SZ_IDS + SZ_WEIGHTS + SZ_XBF16
         + SZ_STG_GU + SZ_STG_DN + SZ_HGU + SZ_AACT + SZ_ABF16
         + SZ_PARTS + SZ_SHARED + sh_scratch;
}

cudaError_t moe_step(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s) {
    if (!xn_dev || !out_dev || !scratch.buf || scratch.bytes < moe_scratch_bytes())
        return cudaErrorInvalidValue;
    char* p = static_cast<char*>(scratch.buf);
    float*    router_logits = reinterpret_cast<float*>(p);    p += SZ_ROUTER;
    int32_t*  top_ids       = reinterpret_cast<int32_t*>(p);  p += SZ_IDS;
    float*    top_weights   = reinterpret_cast<float*>(p);    p += SZ_WEIGHTS;
    uint16_t* x_bf16        = reinterpret_cast<uint16_t*>(p); p += SZ_XBF16;
    uint16_t* staging_gu    = reinterpret_cast<uint16_t*>(p); p += SZ_STG_GU;
    uint16_t* staging_dn    = reinterpret_cast<uint16_t*>(p); p += SZ_STG_DN;
    float*    h_gu          = reinterpret_cast<float*>(p);    p += SZ_HGU;
    float*    a_act         = reinterpret_cast<float*>(p);    p += SZ_AACT;
    uint16_t* a_bf16        = reinterpret_cast<uint16_t*>(p); p += SZ_ABF16;
    float*    parts         = reinterpret_cast<float*>(p);    p += SZ_PARTS;
    float*    shared_out    = reinterpret_cast<float*>(p);    p += SZ_SHARED;
    void*     sh_scratch    = static_cast<void*>(p);
    const size_t sh_bytes   = kg::shared_expert_scratch_bytes(1, H, SFF);
    cudaError_t e;
    // Sentence 1: Router logits = mlp.gate * x (256, f32; bf16_f32_mmvf_kernel).
    e = kg::bf16_gemv_fp32_mmvf(w.router, xn_dev, router_logits, NE, H, s);
    if (e != cudaSuccess) return e;
    // Sentence 2: Softmax over all 256, keep the top 8, renormalise (router_top10_kernel).
    e = kg::router_top10(router_logits, 1, NE, K, top_ids, top_weights, s);
    if (e != cudaSuccess) return e;
    // Convert input to bf16 for per-expert bf16_gemv_warp_kernel.
    e = kg::f32_to_bf16_bulk(xn_dev, x_bf16, H, s);
    if (e != cudaSuccess) return e;
    int32_t h_ids[K];
    e = cudaMemcpyAsync(h_ids, top_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    for (int i = 0; i < K; ++i) {
        const int eid = h_ids[i];
        // Sentence 3: bring expert weights to staging (copy_from_mapped_kernel).
        const uint16_t* src_gu = w.gate_up_proj + (size_t)eid * GU_ELEMS;
        e = kg::copy_from_mapped(reinterpret_cast<const float*>(src_gu),
                                 reinterpret_cast<float*>(staging_gu),
                                 (long long)(GU_ELEMS / 2), s);
        if (e != cudaSuccess) return e;
        const uint16_t* src_dn = w.down_proj + (size_t)eid * DN_ELEMS;
        e = kg::copy_from_mapped(reinterpret_cast<const float*>(src_dn),
                                 reinterpret_cast<float*>(staging_dn),
                                 (long long)(DN_ELEMS / 2), s);
        if (e != cudaSuccess) return e;
        // Sentence 4a: h = W_gu[e] * x (1024; bf16_gemv_warp_kernel).
        e = kg::bf16_gemv(x_bf16, staging_gu, h_gu, H, 1024, s);
        if (e != cudaSuccess) return e;
        // Sentence 4b: a = silu(gate) * up (swiglu_kernel).
        e = kg::swiglu_launch(h_gu, h_gu + FF, a_act, FF, s);
        if (e != cudaSuccess) return e;
        e = kg::f32_to_bf16_bulk(a_act, a_bf16, FF, s);
        if (e != cudaSuccess) return e;
        // Sentence 4c: y_e = W_down[e] * a (bf16_gemv_warp_kernel).
        e = kg::bf16_gemv(a_bf16, staging_dn, parts + (size_t)i * H, FF, H, s);
        if (e != cudaSuccess) return e;
    }
    // Sentence 5: shared expert scaled by sigmoid(gate) (scalar_gate_kernel).
    e = kg::shared_expert(xn_dev, H, SFF, w.sh_gate, w.sh_up, w.sh_down,
                          w.sh_scalar, shared_out, sh_scratch, sh_bytes, s);
    if (e != cudaSuccess) return e;
    // Sentence 6: out = sum_e w_e*y_e + shared (moe_combine_kernel; shared not router-weighted).
    e = kg::moe_combine(parts, top_weights, shared_out, out_dev, H, K, 1, s);
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}

}  // namespace q35
}  // namespace baloon

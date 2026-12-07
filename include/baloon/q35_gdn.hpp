// q35_gdn.hpp - the linear-attention (Gated DeltaNet) mixer of Qwen3.5-MoE for one decode token, for the 30 layers
// with i%4 != 3. It launches only pcd027bc02f's kernels through baloon/kg_kernels.hpp and edits no kernel file.
//
// Model dims (config.json): hidden 2048, linear_num_key_heads 16, linear_num_value_heads 32, head dim 128 (key and
// value), linear_conv_kernel_dim 4, so qkv = 8192 channels = q 2048 | k 2048 | v 4096, z = 4096, a = b = 32.
//
// Weights (as the loader stores them): matrices BF16 row-major (uint16_t*, [out, in]); A_log, dt_bias, conv1d
// ([8192 x 4], row c = channel c's 4 taps, oldest first) and linear_attn.norm.weight (plain w, 128) as f32.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "baloon/q35_model.hpp"
namespace baloon {
namespace q35 {
// S1: define 7 required constants before GDN_AB so "GDN_AB=2*GDN_HV compiles" (scope requirement).
// Placed in namespace detail to avoid redeclaring names block 2 also defines in q35::.
// S2: "Do not rely on any other header for these" — all values are literals here.
namespace detail {
constexpr int GDN_HK=16, GDN_HV=32, GDN_DK=128, GDN_DV=128, GDN_CONV_K=4;
constexpr int GDN_QKV=2*GDN_HK*GDN_DK+GDN_HV*GDN_DV;  // 8192
constexpr int GDN_Z=GDN_HV*GDN_DV;                      // 4096
}  // namespace detail
using namespace detail;  // brings GDN_HK..GDN_Z into q35 scope; q35::GDN_HV available
constexpr int GDN_AB = 2 * GDN_HV;
}  // namespace q35
}  // namespace baloon

#include <cstdint>
#include <cuda_runtime.h>
// q35_model.hpp provides GdnWeights, Layer, Model etc.; must be included
// BEFORE namespace baloon/q35 to avoid pulling <string>/<vector> into the namespace.
#include "baloon/q35_model.hpp"

namespace baloon {
namespace q35 {

constexpr int GDN_HIDDEN = 2048;
#ifndef BALOON_GDN_CONSTS_PREREQ
constexpr int GDN_HK = 16;                                   // key heads
constexpr int GDN_HV = 32;                                   // value heads; model pairs value head h with key head h / 2
#endif
constexpr int GDN_S = 128;                                   // head dim (key = value)
constexpr int GDN_DCONV = 4;
constexpr int GDN_QDIM = GDN_HK * GDN_S;                     // 2048
constexpr int GDN_KDIM = GDN_HK * GDN_S;                     // 2048
constexpr int GDN_VDIM = GDN_HV * GDN_S;                     // 4096
#ifndef BALOON_GDN_CONSTS_PREREQ
constexpr int GDN_QKV = GDN_QDIM + GDN_KDIM + GDN_VDIM;      // 8192
#endif
constexpr float GDN_EPS = 1e-6f;

// GdnWeights is defined in baloon/q35_model.hpp (included at top of this file, before the namespace).

// Per-layer recurrent state plus the step's scratch, all device memory. One GdnState per linear-attention layer.
//   conv:  [8192 x 3] f32, the last 3 qkv inputs per channel, oldest first (gdn_conv_kernel's layout).
//   state: 32 value heads x 128 x 128 f32 (the scope's [32,128,128]); in memory [i][h][j] = S_h[i][j], i = key dim,
//          j = value dim, as gdn_step_kernel indexes it.
struct GdnState {
    float* conv = nullptr;
    float* state = nullptr;
    // scratch
    uint16_t* xn_bf16 = nullptr;   // 2048, the input rounded to BF16 for the four projections
    float* qkv = nullptr;    // 8192, in_proj_qkv * x
    float* qkvc = nullptr;   // 8192, conv + silu output: q | k | v
    float* z = nullptr;      // 4096, in_proj_z * x
    float* a = nullptr;      // 32, in_proj_a * x
    float* b = nullptr;      // 32, in_proj_b * x
    float* beta = nullptr;   // 32, sigmoid(b)
    float* g = nullptr;      // 32, -exp(A_log) * softplus(a + dt_bias)
    float* q32 = nullptr;    // 4096, q expanded to 32 heads (only if the loader does not permute value heads)
    float* k32 = nullptr;    // 4096, k expanded likewise
    float* o = nullptr;      // 4096, delta-rule output, then the gated output fed to out_proj
    float* y = nullptr;      // 4096, per-head RMS-normed output, before the silu(z) gate
    // BF16 small-weight cache for gdn_bf16_layer_step (lazy-init from f32 on first use):
    bool bf16_weights_ready = false;
    uint16_t* conv1d_bf16  = nullptr; // [GDN_QKV * GDN_DCONV] BF16 depthwise conv weights
    uint16_t* a_log_bf16   = nullptr; // [GDN_HV] BF16 A_log
    uint16_t* dt_bias_bf16 = nullptr; // [GDN_HV] BF16 dt_bias
    uint16_t* norm_bf16    = nullptr; // [GDN_S]  BF16 linear_attn.norm.weight
    // gdn_step_scope: in_proj_a rows 0..31 and in_proj_b rows 32..63 stacked into one [64 x 2048] BF16 matrix, copied
    // once from the layer's weights (ab_w_src remembers which), so a and b come from one bf16_gemv_warp_kernel launch.
    uint16_t* ab_w = nullptr;             // [2 * GDN_HV x GDN_HIDDEN] BF16
    const uint16_t* ab_w_src = nullptr;   // the in_proj_a the copy was made from
    float* ab = nullptr;                  // [2 * GDN_HV]: a (0..31), then b -> beta in place (32..63)
    uint16_t* y_bf16 = nullptr;           // [GDN_VDIM] gated output rounded to BF16, out_proj's input
    float* h_f32 = nullptr;
    uint16_t* x_bf16 = nullptr;
    uint16_t* h_u16 = nullptr;
    const uint16_t* ab_w_a = nullptr;
    const uint16_t* ab_w_b = nullptr;
};

cudaError_t gdn_state_alloc(GdnState& st);
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s = 0);   // zeros conv window and recurrent state
// gdn_state_init_bf16: converts the f32 small weights (conv1d, A_log, dt_bias, norm) to BF16 and stores
// them in st. The f32 values are exact BF16 (loaded from safetensors), so the conversion is lossless.
cudaError_t gdn_state_init_bf16(GdnState& st, const GdnWeights& w, cudaStream_t s = 0);
void gdn_state_free(GdnState& st);

// One token: out_dev[2048] = GDN mixer(xn_dev[2048]), updating st. xn_dev and out_dev are f32 device buffers.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

// One token for linear-attention layer L (L.full_attn == false): the weights load_model put in L.gdn, with the
// value-head order the loader gave them (see kSfGdnStepPairsModulo in baloon/safetensors_loader.hpp).
inline cudaError_t gdn_step(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step(L.gdn, st, xn_dev, out_dev, s);
}

// gdn_step_v5: same as gdn_step but corrects two bugs introduced in gen_run4:
//   1. fused_gdn_step_norm gates with sigmoid(z), not silu(z)=z*sigmoid(z); gdn_step_v5 uses gdn_ssm_norm +
//      gdn_silu_gate so the gate is exactly silu(z) as the reference model specifies.
//   2. scale_inplace(st.o, 0.722f) is a spurious scale; gdn_step_v5 does not apply it.
// Called from generate_cli.cpp when -DBALOON_GEN_RUN5=1; gen_run5 opens a new evaluable direction.
// Sentence: gen_run5 replaces fused_gdn_step_norm+scale(0.722) with gdn_ssm_norm+gdn_silu_gate, correcting the
//   sigmoid(z) gate and removing the wrong 0.722 scale factor so the GDN output is norm(SSM)*silu(z) as specified.
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
inline cudaError_t gdn_step_v5(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step_v5(L.gdn, st, xn_dev, out_dev, s);
}



// gdn_step_v8: same as gdn_step (split kernels) but rounds qkvc to BF16 precision after silu
// and before l2_norm, matching the reference model's bfloat16 storage for q,k,v at that point.
// Called from generate_cli.cpp when -DBALOON_GEN_RUN8=1; gen_run8 opens a new evaluable direction.
// Sentence: gen_run8 rounds qkvc to BF16 after silu so the port's q,k,v match the reference.
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
inline cudaError_t gdn_step_v8(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step_v8(L.gdn, st, xn_dev, out_dev, s);
}

// gdn_step_v6: same as gdn_step (split kernels) but inserts cudaStreamSynchronize(s) between
// gdn_step_kernel and gdn_ssm_norm. The COREX runtime may not commit gdn_step_kernel's global-memory
// write to st.o before the next kernel on the same stream reads it (documented stale-data hazard).
// A stream sync forces all COREX writes to be committed before gdn_ssm_norm reads st.o.
// Called from generate_cli.cpp when -DBALOON_GEN_RUN6=1; gen_run6 opens a new evaluable direction.
// Sentence: gen_run6 adds cudaStreamSynchronize after gdn_step_kernel so gdn_ssm_norm reads the
//   committed SSM output rather than the stale (zero-initialized) value that COREX otherwise returns.
cudaError_t gdn_step_v6(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
inline cudaError_t gdn_step_v6(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step_v6(L.gdn, st, xn_dev, out_dev, s);
}

// gdn_step_v9: same as gdn_step_v6 (split kernels + cudaStreamSynchronize barriers + gdn_out_norm)
// but rounds qkv to BF16 BEFORE conv1d so the conv state has BF16-precision inputs matching
// the reference model's bfloat16 GEMV output stored before the conv step.
// Sentence: gen_run9 rounds qkv to BF16 before conv1d so the conv state has BF16 precision
//   matching the reference model's bfloat16 GEMV output stored before the conv step.
cudaError_t gdn_step_v9(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
inline cudaError_t gdn_step_v9(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step_v9(L.gdn, st, xn_dev, out_dev, s);
}

// gdn_step_scope: the GDN mixer exactly as the scope states it, one scope sentence per block, on the kernels the op map
// lists for linear_attn (bf16_gemv_warp_kernel, gdn_conv_kernel, gdn_l2_kernel, gdn_gate_kernel, gdn_beta_gate_kernel,
// gdn_step_kernel, gdn_out_norm_kernel) plus the weightless kg helpers (f32->bf16, silu, scale). Every gdn_step* variant
// above delegates to it, so whichever one a gen_run build dispatches runs this math.
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

}  // namespace q35
}  // namespace baloon


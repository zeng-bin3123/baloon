// q35_gdn.hpp — GDN (Gated DeltaNet) mixer: 30 linear-attention layers of Qwen3.5-MoE.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "baloon/q35_model.hpp"
namespace baloon {
namespace q35 {
constexpr int GDN_HK=16, GDN_HV=32, GDN_DK=128, GDN_DV=128, GDN_CONV=4, GDN_CONV_K=GDN_CONV;
constexpr int GDN_QKV=2*GDN_HK*GDN_DK+GDN_HV*GDN_DV;  // 8192 = q 2048 | k 2048 | v 4096
constexpr int GDN_Z=GDN_HV*GDN_DV;                      // 4096
constexpr int GDN_AB=2*GDN_HV;                          // 64 = a (32) | b (32)
constexpr int GDN_S=GDN_DK, GDN_DCONV=GDN_CONV_K, GDN_VDIM=GDN_Z;
constexpr int GDN_HIDDEN=2048, GDN_QDIM=GDN_HK*GDN_DK, GDN_KDIM=GDN_HK*GDN_DK;
constexpr float GDN_EPS=1e-6f;
// Sentence: "q is scaled by 1/sqrt(128)". gdn_step_scope applies it to q itself, before the state reads q:
// rms_norm_weighted_kernel on the 16 q rows with eps GDN_EPS/GDN_DK and a weight of GDN_Q_NORM_W = 1/GDN_DK in every
// column gives q*sqrt(DK)/sqrt(|q|^2+eps) * (1/DK) = q/sqrt(|q|^2+eps) * 1/sqrt(DK): the l2 norm (eps 1e-6) times the scale.
constexpr float GDN_Q_SCALE=0.08838834764831845f;   // 1/sqrt(128)
constexpr float GDN_Q_NORM_W=1.0f/(float)GDN_DK;     // rms weight: rms_norm(q)*w = l2_norm(q)*GDN_Q_SCALE
constexpr float GDN_Q_NORM_EPS=GDN_EPS/(float)GDN_DK;
static_assert(GDN_Q_SCALE*GDN_Q_SCALE*(float)GDN_DK > 0.9999f && GDN_Q_SCALE*GDN_Q_SCALE*(float)GDN_DK < 1.0001f, "1/sqrt(DK)");
static_assert(GDN_QKV==8192 && GDN_Z==4096 && GDN_AB==64 && GDN_DK==GDN_DV, "GDN dims of config.json");
// Sentence: "q35_gdn.hpp alone defines every GDN_* constant it uses (GDN_HV=32, GDN_HK=16, GDN_DK=128, GDN_DV=128, GDN_CONV=4)"
static_assert(GDN_HV==32 && GDN_HK==16 && GDN_DK==128 && GDN_DV==128 && GDN_CONV==4, "GDN_* as the scope lists them");

// Layout of the mixer for one decode token (x = input-normed hidden [2048], f32 on the device):
//   qkv = in_proj_qkv·x [8192] -> causal depthwise conv1d (weight [8192,1,4], last 3 inputs kept) -> silu
//   -> q [16x128] | k [16x128] | v [32x128];  z = in_proj_z·x [4096], a = in_proj_a·x [32], b = in_proj_b·x [32];
//   beta = sigmoid(b); g = -exp(A_log)*softplus(a+dt_bias); q,k l2-normed per head (eps 1e-6), q *= 1/sqrt(128);
//   value head h uses key head h/2; S[h] [128x128] f32: S*=exp(g[h]); kv=S^T k; delta=(v-kv)*beta[h]; S+=k x delta; o=S^T q;
//   o_h = rmsnorm(o_h)*norm.weight (plain w) * silu(z_h); out = out_proj·o [2048].
// Weights (GdnWeights, baloon/q35_model.hpp): matrices BF16 row-major [out,in]; conv1d [8192 x 4] taps oldest first,
// A_log, dt_bias and norm.weight as f32.

// GdnWeights is defined in baloon/q35_model.hpp.

// Per-layer recurrent state plus the step's scratch, all device memory. One GdnState per linear-attention layer.
//   conv:  [8192 x 3] f32, the last 3 qkv inputs per channel, oldest first (gdn_conv_kernel's layout).
//   state: 32 value heads x 128 x 128 f32; in memory [i][h][j] = S_h[i][j], i = key dim, j = value dim,
//          as gdn_step_kernel indexes it.
struct GdnState {
    float* conv = nullptr;
    float* state = nullptr;
    float* qkv = nullptr;    // 8192, in_proj_qkv·x
    float* qkvc = nullptr;   // 8192, conv + silu output: q | k | v
    float* z = nullptr;      // 4096, in_proj_z·x
    float* ab = nullptr;     // 64: a = in_proj_a·x (0..31), then b = in_proj_b·x -> beta in place (32..63)
    float* g = nullptr;      // 32, -exp(A_log)*softplus(a+dt_bias)
    float* qn = nullptr;     // 2048, l2_norm(q)/sqrt(128) per key head
    float* q32 = nullptr;    // 4096, q with value head h <- key head h/2
    float* k32 = nullptr;    // 4096, k likewise
    float* o = nullptr;      // 4096, delta-rule output
    float* y = nullptr;      // 4096, rmsnorm(o)*norm.weight*silu(z), out_proj's input
    float* ones = nullptr;   // 8192 of 1.0f: swiglu_kernel's up operand, so silu(c) = silu(c)*1 after the conv
    float* qw = nullptr;     // 128 of GDN_Q_NORM_W: rms_norm_weighted_kernel's weight for q's l2 norm and scale
};

cudaError_t gdn_state_alloc(GdnState& st);
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s = 0);   // zeros conv window and recurrent state
void gdn_state_free(GdnState& st);

// gdn_step_scope: the GDN mixer as the scope states it, one sentence per block, on the kernels the op map lists for
// the linear_attn groups. out_dev[2048] = mixer(xn_dev[2048]), updating st. Both are f32 device buffers.
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

// Sentence: "decode and prefill one token at a time with state carried in f32".
// gdn_prefill: T prompt tokens, token t's input at xn_dev + t*2048 and its output at out_dev + t*2048 (both f32 device
// buffers, T*2048 each). Token t runs gdn_step_scope with the conv window and the f32 state token t-1 left in st, so a
// prefill of T tokens leaves st exactly as T decode steps would. Returns cudaErrorInvalidValue for T <= 0.
cudaError_t gdn_prefill(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, int T, cudaStream_t s = 0);

// gdn_step and the gen_run variants generate_cli.cpp dispatches (v5, v6, v8, v9) all run gdn_step_scope, so every
// driver path computes the same mixer.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
cudaError_t gdn_step_v6(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);
cudaError_t gdn_step_v9(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

// Layer overloads: linear-attention layer L (L.full_attn == false) with the weights load_model put in L.gdn.
#define BALOON_GDN_LAYER_OVERLOAD(fn_) \
    inline cudaError_t fn_(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) { \
        if (L.full_attn) return cudaErrorInvalidValue; \
        return fn_(L.gdn, st, xn_dev, out_dev, s); \
    }
BALOON_GDN_LAYER_OVERLOAD(gdn_step)
BALOON_GDN_LAYER_OVERLOAD(gdn_step_v5)
BALOON_GDN_LAYER_OVERLOAD(gdn_step_v6)
BALOON_GDN_LAYER_OVERLOAD(gdn_step_v8)
BALOON_GDN_LAYER_OVERLOAD(gdn_step_v9)
#undef BALOON_GDN_LAYER_OVERLOAD
inline cudaError_t gdn_prefill(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, int T, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_prefill(L.gdn, st, xn_dev, out_dev, T, s);
}

}  // namespace q35
}  // namespace baloon

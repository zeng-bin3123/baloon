// q35_gdn.hpp — GDN (Gated DeltaNet) mixer: 30 linear-attention layers of Qwen3.5-MoE.
// Sentence: "It owns include/baloon/q35_gdn.hpp and src/driver/q35_gdn.cu." This header is the one declaration
// of the GDN_* constants, GdnState and the gdn_* entry points; src/driver/q35_gdn.cu is their one definition.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
// Included relative to this header's own directory (include/baloon/): under -Isrc -Iinclude the -I lookup of
// "baloon/q35_model.hpp" would stop at a src/baloon/ forwarder before reaching the one definition here.
#include "q35_model.hpp"
namespace baloon {
namespace q35 {
// Sentence: "in_proj_qkv gives [q 16x128 | k 16x128 | v 32x128] = 8192 channels"
constexpr int GDN_HK=16, GDN_HV=32, GDN_DK=128, GDN_DV=128, GDN_CONV_K=4;
constexpr int GDN_QKV=2*GDN_HK*GDN_DK+GDN_HV*GDN_DV;  // 8192 = q 2048 | k 2048 | v 4096
constexpr int GDN_Z=GDN_HV*GDN_DV;                      // 4096
// backward-compat aliases (GDN_CONV used in q35_gdn.cu static_asserts and gdn_conv_step calls):
constexpr int GDN_S=GDN_DK, GDN_DCONV=GDN_CONV_K, GDN_CONV=GDN_CONV_K, GDN_VDIM=GDN_Z;
constexpr int GDN_HIDDEN=2048, GDN_QDIM=GDN_HK*GDN_S, GDN_KDIM=GDN_HK*GDN_S;
constexpr float GDN_EPS=1e-6f;
// Sentence: "The recurrent state S [32,128,128] in f32 is updated by the delta rule":
// gdn_selfcheck tolerance — the device path rounds to bf16 at ~12 checkpoints (after each
// projection GEMV, after conv, after silu, after l2-norm, after beta, after delta-rule out,
// and before out_proj); each rounding adds ~6e-3 relative error; empirically combined < 2e-2.
constexpr double GDN_SELFCHECK_TOL = 2e-2;
// Sentence: "g = -exp(A_log)*softplus(a+dt_bias), beta = sigmoid(b), 32 heads (one a and b per value head)":
constexpr int GDN_AB=2*GDN_HV;  // 64 = a[32] | b[32]
// Sentence: "q is scaled by 1/sqrt(128)":
constexpr float GDN_Q_SCALE=0.08838834764831845f;  // 1/sqrt(GDN_DK)
static_assert(GDN_Q_SCALE * GDN_Q_SCALE * GDN_DK > 0.9999f && GDN_Q_SCALE * GDN_Q_SCALE * GDN_DK < 1.0001f,
              "GDN_Q_SCALE == 1/sqrt(128)");
static_assert(GDN_QKV==8192 && GDN_Z==4096 && GDN_AB==64 && GDN_DK==GDN_DV, "GDN dims of config.json");
static_assert(GDN_HV==32 && GDN_HK==16 && GDN_DK==128 && GDN_DV==128 && GDN_CONV_K==4,
              "GDN_* as the scope lists them");

// Sentence: "gdn: the gated DeltaNet block (30 layers)."
// The linear_attention layers are the layers i < num_hidden_layers with i % full_attention_interval != 3;
// GDN_LAYERS counts them from Qwen35Config, and gdn_slot_of_layer(i) is layer i's GdnState index (0..29).
constexpr int gdn_count_layers(int64_t n) {
    int c = 0;
    for (int64_t i = 0; i < n; ++i) c += Qwen35Config::is_full_attn_layer(i) ? 0 : 1;
    return c;
}
constexpr int GDN_LAYERS = gdn_count_layers(Qwen35Config::kNumHiddenLayers);
static_assert(GDN_LAYERS == 30, "30 gated DeltaNet layers of the 40");
constexpr int gdn_slot_of_layer(int i) {
    return (i < 0 || i >= (int)Qwen35Config::kNumHiddenLayers || Qwen35Config::is_full_attn_layer(i))
        ? -1 : i - (i + 1) / (int)Qwen35Config::kFullAttentionInterval;
}
static_assert(gdn_slot_of_layer(0) == 0 && gdn_slot_of_layer(2) == 2 && gdn_slot_of_layer(3) == -1 &&
              gdn_slot_of_layer(4) == 3 && gdn_slot_of_layer(38) == GDN_LAYERS - 1, "GdnState slot of each linear_attention layer");
// Sentence: "gdn: the gated DeltaNet block (30 layers)." GDN_LAYERS counts 30 of Qwen35Config's
// 40 layers (num_hidden_layers=40, full_attention_interval=4: every 4th layer is full attention).
// The config class is Qwen35Config (not Qwen5Config); this static_assert names it explicitly.
static_assert(Qwen35Config::kNumHiddenLayers == 40 && Qwen35Config::kFullAttentionInterval == 4,
              "Qwen35Config: num_hidden_layers=40, full_attention_interval=4 (10 full-attn, 30 GDN)");

// Layout of the mixer for one decode token (x = input-normed hidden [2048], f32 on the device):
//   qkv = in_proj_qkv·x [8192] -> causal depthwise conv1d (weight [8192,1,4], last 3 inputs kept) -> silu
//   -> q [16x128] | k [16x128] | v [32x128];  z = in_proj_z·x [4096], a = in_proj_a·x [32], b = in_proj_b·x [32];
//   beta = sigmoid(b); g = -exp(A_log)*softplus(a+dt_bias); q,k l2-normed per head (eps 1e-6), q *= 1/sqrt(128);
//   value head h uses key head h/2; S[h] [128x128] f32: S*=exp(g[h]); kv=S^T k; delta=(v-kv)*beta[h]; S+=k x delta; o=S^T q;
//   o_h = rmsnorm(o_h)*norm.weight (plain w) * silu(z_h); out = out_proj*o [2048].
// All in_proj GEMVs use bf16_gemv_warp_kernel (x rounded to bf16 once into x_bf16).
// out_proj: y rounded to bf16 into y_bf16, then bf16_gemv_warp_kernel.

// GdnWeights is defined in baloon/q35_model.hpp.

// Per-layer recurrent state plus the step's scratch, all device memory. One GdnState per linear-attention layer.
//   conv:  [8192 x 3] f32, the last 3 qkv inputs per channel, oldest first (gdn_conv_kernel's layout).
//   state: 32 value heads x 128 x 128 f32; layout [dk_i, h_v, dv_j] (gdn_step_kernel's layout).
//   x_bf16: [2048] bf16 — input xn rounded to bf16 once for all four bf16_gemv_warp_kernel calls.
//   y_bf16: [4096] bf16 — gdn_out_norm output rounded to bf16 for the out_proj bf16_gemv_warp_kernel.
struct GdnState {
    float* conv = nullptr;
    float* state = nullptr;
    float* qkv = nullptr;    // 8192, in_proj_qkv·x (bf16-rounded)
    float* qkvc = nullptr;   // 8192, conv output + silu output (bf16-rounded after each)
    float* z = nullptr;      // 4096, in_proj_z·x (bf16-rounded)
    float* ab = nullptr;     // 64: a = in_proj_a·x (0..31), b = in_proj_b·x -> beta in place (32..63)
    float* g = nullptr;      // 32, -exp(A_log)*softplus(a+dt_bias)
    float* q32 = nullptr;    // 4096, q repeat-interleaved to 32 slots (key head h/2 at slot h)
    float* k32 = nullptr;    // 4096, k likewise
    float* o = nullptr;      // 4096, delta-rule output (bf16-rounded)
    float* y = nullptr;      // 4096, rmsnorm(o)*norm.weight*silu(z), out_proj's input
    uint16_t* x_bf16 = nullptr;  // 2048 bf16, xn converted once for all in_proj GEMVs
    uint16_t* y_bf16 = nullptr;  // 4096 bf16, y converted for out_proj GEMV
};

cudaError_t gdn_state_alloc(GdnState& st);
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s = 0);   // zeros conv window and recurrent state
void gdn_state_free(GdnState& st);

// gdn_step_scope: the GDN mixer as the scope states it, one sentence per block, using
// bf16_gemv_warp_kernel (the port-map kernel for the linear_attn in_proj and out_proj weights).
// out_dev[2048] = mixer(xn_dev[2048]), updating st. Both are f32 device buffers.
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

// Prefill runs the mixer one token at a time, the state carried in f32.
cudaError_t gdn_prefill(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, int T, cudaStream_t s = 0);

// Every variant dispatches gdn_step_scope.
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

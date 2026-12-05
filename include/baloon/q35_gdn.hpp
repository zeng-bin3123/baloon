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

namespace baloon {
namespace q35 {

constexpr int GDN_HIDDEN = 2048;
constexpr int GDN_HK = 16;                                   // key heads
constexpr int GDN_HV = 32;                                   // value heads; model pairs value head h with key head h / 2
constexpr int GDN_S = 128;                                   // head dim (key = value)
constexpr int GDN_DCONV = 4;
constexpr int GDN_QDIM = GDN_HK * GDN_S;                     // 2048
constexpr int GDN_KDIM = GDN_HK * GDN_S;                     // 2048
constexpr int GDN_VDIM = GDN_HV * GDN_S;                     // 4096
constexpr int GDN_QKV = GDN_QDIM + GDN_KDIM + GDN_VDIM;      // 8192
constexpr float GDN_EPS = 1e-6f;

// Device pointers of one linear_attention layer.
struct GdnWeights {
    const uint16_t* in_proj_qkv = nullptr;   // [8192, 2048] BF16
    const uint16_t* in_proj_z = nullptr;     // [4096, 2048] BF16
    const uint16_t* in_proj_a = nullptr;     // [32, 2048]   BF16
    const uint16_t* in_proj_b = nullptr;     // [32, 2048]   BF16
    const float* conv1d = nullptr;           // [8192, 4]    f32
    const float* A_log = nullptr;            // [32]         f32
    const float* dt_bias = nullptr;          // [32]         f32
    const float* ssm_norm = nullptr;         // [128]        f32, linear_attn.norm.weight as stored (plain w)
    const uint16_t* out_proj = nullptr;      // [2048, 4096] BF16
};

// Per-layer recurrent state plus the step's scratch, all device memory.
//   conv:  [8192 x 3] f32, the last 3 qkv inputs per channel, oldest first (gdn_conv_kernel's layout).
//   state: [128 x 32 x 128] f32, state[i][h][j] = S_h[i][j], i = key dim, j = value dim (gdn_step_kernel's layout).
struct GdnState {
    float* conv = nullptr;
    float* state = nullptr;
    // scratch
    float* qkv = nullptr;    // 8192, in_proj_qkv·x
    float* qkvc = nullptr;   // 8192, conv + silu output: q | k | v
    float* z = nullptr;      // 4096
    float* a = nullptr;      // 32
    float* beta = nullptr;   // 32
    float* g = nullptr;      // 32
    float* q32 = nullptr;    // 4096, q expanded to 32 heads (used only if the loader does not permute value heads)
    float* k32 = nullptr;    // 4096, k expanded likewise
    float* o = nullptr;      // 4096, delta-rule output
    float* y = nullptr;      // 4096, normed and gated output
};

cudaError_t gdn_state_alloc(GdnState& st);
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s = 0);   // zeros conv window and recurrent state
void gdn_state_free(GdnState& st);

// One token: out_dev[2048] = GDN mixer(xn_dev[2048]), updating st. xn_dev and out_dev are f32 device buffers.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

// gdn_step(const Layer&, ...): the model's layer type (baloon::q35::Layer, filled by src/driver/q35_weights.cpp
// load_model) is read through the members that loader assigns for a linear_attention layer:
//   lin_in_qkv, lin_in_z, lin_in_a, lin_in_b, lin_out (BF16), lin_conv, lin_A_log, lin_dt_bias, lin_norm (f32).
template <class Layer>
inline GdnWeights gdn_weights_of(const Layer& L) {
    GdnWeights w;
    w.in_proj_qkv = L.lin_in_qkv; w.in_proj_z = L.lin_in_z; w.in_proj_a = L.lin_in_a; w.in_proj_b = L.lin_in_b;
    w.conv1d = L.lin_conv; w.A_log = L.lin_A_log; w.dt_bias = L.lin_dt_bias; w.ssm_norm = L.lin_norm;
    w.out_proj = L.lin_out;
    return w;
}
template <class Layer>
inline cudaError_t gdn_step(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    return gdn_step(gdn_weights_of(L), st, xn_dev, out_dev, s);
}

}  // namespace q35
}  // namespace baloon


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
// q35_model.hpp provides GdnWeights, Layer, Model etc.; must be included
// BEFORE namespace baloon/q35 to avoid pulling <string>/<vector> into the namespace.
#include "baloon/q35_model.hpp"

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

// GdnWeights is defined in baloon/q35_model.hpp (included at top of this file, before the namespace).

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
    // 4096 f32 of +inf, written once by gdn_state_alloc: the gate operand of gdn_out_norm_kernel. That kernel gates with
    // sigmoid(z) = 1/(1+expf(-z)), which is exactly 1.0f at z = +inf, so it yields rmsnorm(o)*norm.weight with no gate,
    // and the model's silu(z) gate is applied after it by swiglu_kernel.
    float* unit_gate = nullptr;
};

cudaError_t gdn_state_alloc(GdnState& st);
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s = 0);   // zeros conv window and recurrent state
void gdn_state_free(GdnState& st);

// One token: out_dev[2048] = GDN mixer(xn_dev[2048]), updating st. xn_dev and out_dev are f32 device buffers.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0);

// One token for linear-attention layer L (L.full_attn == false): the weights load_model put in L.gdn, with the
// value-head order the loader gave them (see kSfGdnStepPairsModulo in baloon/safetensors_loader.hpp).
inline cudaError_t gdn_step(const Layer& L, GdnState& st, const float* xn_dev, float* out_dev, cudaStream_t s = 0) {
    if (L.full_attn) return cudaErrorInvalidValue;
    return gdn_step(L.gdn, st, xn_dev, out_dev, s);
}

}  // namespace q35
}  // namespace baloon


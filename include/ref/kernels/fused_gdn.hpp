// ref/kernels/fused_gdn.hpp — reference specification of the fused gated-delta-net CUDA kernels.
// S = 128, 4 row groups of 32 rows each, 512-thread blocks.
#pragma once
#include <cstdint>

namespace ref {
namespace kernels {

// Fused alpha/beta gate: beta = sigmoid(b), g = -exp(a_log) * softplus(a + dt_bias).
void fused_gdn_ab(const float* a, const float* b, const float* a_log, const float* dt_bias,
                  float* beta, float* g, int n);

// Fused conv + L2 norm over q|k|v channels; first 2*h_k heads get L2 normalised.
void fused_gdn_conv_l2(float* conv_state, const float* x, const float* kW, float* out,
                       int h_k, int h_v, int d_conv, float eps);

// Fused GDN recurrent step + gated output RMS norm; RG=4 heads per block.
void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v,
                         const float* gate, const float* beta, const float* z,
                         const float* ssm_norm, float* y, int h_k, int h_v, float eps);

}  // namespace kernels
}  // namespace ref


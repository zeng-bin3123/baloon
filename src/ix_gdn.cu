// ix_gdn.cu - gated delta-net non-projection launchers for ivcore10 (BI-V100), header-style (included by tests/test_gdn.cu
// and tests/k39_integration/gdn_parity.cu). Defines no kernel: every entry runs pcd027bc02f's ported kernel of
// src/kernels/gpu/gdn_core.cu through its baloon::kg launcher (declared in baloon/kg_kernels.hpp):
//   ix_gdn_step      -> kg::gdn_step      (gdn_step_kernel)
//   ix_gdn_conv_step -> kg::gdn_conv_step (gdn_conv_kernel)
//   ix_gdn_l2_norm   -> kg::gdn_l2_norm   (gdn_l2_kernel)
//   ix_gdn_beta_gate -> kg::gdn_beta_gate (gdn_beta_gate_kernel)
//   ix_gdn_out_norm  -> kg::gdn_out_norm  (gdn_out_norm_kernel)
// The argument checks of the former own kernels are kept so callers see the same cudaErrorInvalidValue contract.
#pragma once
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"

inline cudaError_t ix_gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
                               const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s = 0) {
    if (S <= 0 || h_k <= 0 || h_v <= 0 || S > 128) return cudaErrorInvalidValue;
    return baloon::kg::gdn_step(state, q, k, v, gate, beta, o, S, h_k, h_v, s);
}
inline cudaError_t ix_gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int channels,
                                    int d_conv, cudaStream_t s = 0) {
    if (channels <= 0 || d_conv < 2) return cudaErrorInvalidValue;
    return baloon::kg::gdn_conv_step(conv_state, x, kW, out, channels, d_conv, s);
}
inline cudaError_t ix_gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s = 0) {
    if (rows <= 0 || cols <= 0 || cols > 1024) return cudaErrorInvalidValue;
    return baloon::kg::gdn_l2_norm(x, rows, cols, eps, s);
}
inline cudaError_t ix_gdn_beta_gate(float* beta, int h_v, cudaStream_t s = 0) {
    if (beta == nullptr || h_v <= 0) return cudaErrorInvalidValue;
    return baloon::kg::gdn_beta_gate(beta, h_v, s);
}
inline cudaError_t ix_gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int h_v, int S,
                                   float eps, cudaStream_t s = 0) {
    if (h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    return baloon::kg::gdn_out_norm(o, z, ssm_norm, y, h_v, S, eps, s);
}

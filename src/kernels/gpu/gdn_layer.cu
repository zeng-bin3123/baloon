// gdn_layer.cu — GDN sub-layer entry points with f32 activations (uintegration01529aaa82b9).
// No kernel is defined here: every entry point runs a kernel a prior unit ported.
//   gdn_gates        — A_log / dt_bias already f32 (widened at load): pcd027bc02f's gdn_ab_kernel (fused_gdn_ab).
//   gdn_bf16_gates   — A_log / dt_bias arrive BF16, are widened to f32 with pcd027bc02f's bf16_f32_mmvf_kernel
//                      (bf16_widen), then gate and beta come from pcd027bc02f's gdn_ab_kernel (fused_gdn_ab):
//                      gate[h] = -exp(A_log[h]) * softplus(a[h] + dt_bias[h]), beta[h] = sigmoid(b[h]).
//   gdn_ssm_norm     — per-head RMS norm with f32 norm weights on pcd027bc02f's rms_norm_weighted_kernel
//                      (rms_norm_weighted), rows = h_v heads, cols = S.
//   gdn_sigmoid_gate — y[i] *= sigmoid(z[i]), in place, on u02c65ed515's qsa_gate_apply_f32_kernel (qsa_gate_apply_f32).
// gdn_bf16_in_proj, gdn_bf16_conv_step, gdn_ssm_norm_bf16w, gdn_bf16_out_proj, gdn_bf16_layer_step live in gdn_bf16_layer.cu.
// Declared in baloon/kg_kernels.hpp.
// Tensor groups consumed by this file:
//   model.language_model.layers.{i}.linear_attn.A_log        → gdn_ab_kernel
//   model.language_model.layers.{i}.linear_attn.dt_bias      → gdn_ab_kernel
//   model.language_model.layers.{i}.linear_attn.in_proj_z.weight (its product z) → qsa_gate_apply_f32_kernel
//   model.language_model.layers.{i}.linear_attn.norm.weight  → rms_norm_weighted_kernel
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include "baloon/qsa_step_kernels.hpp"

#include <cstddef>

namespace baloon {
namespace kg {

// bf16_widen and its (device, stream, slot) scratch slots; the header defines no kernel.
#include "gdn_bf16_layer_detail.cuh"

cudaError_t gdn_gates(const float* a_log, const float* dt_bias, const float* a, const float* b,
                       float* gate, float* beta, int h_v, cudaStream_t s) {
    if (!a_log || !dt_bias || !a || !b || !gate || !beta || h_v <= 0) return cudaErrorInvalidValue;
    return fused_gdn_ab(a, b, a_log, dt_bias, beta, gate, h_v, s);
}

cudaError_t gdn_bf16_gates(const uint16_t* a_log_bf16, const uint16_t* dt_bias_bf16,
                            const float* a, const float* b,
                            float* gate, float* beta, int h_v, cudaStream_t s) {
    if (!a_log_bf16 || !dt_bias_bf16 || !a || !b || !gate || !beta || h_v <= 0)
        return cudaErrorInvalidValue;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    cudaError_t e = bf16_widen(a_log_bf16, (size_t)h_v, gdn_bf16_detail::kALog, &a_log, s);
    if (e == cudaSuccess) e = bf16_widen(dt_bias_bf16, (size_t)h_v, gdn_bf16_detail::kDtBias, &dt_bias, s);
    if (e != cudaSuccess) return e;
    return fused_gdn_ab(a, b, a_log, dt_bias, beta, gate, h_v, s);
}

cudaError_t gdn_ssm_norm(const float* o, const float* norm_w, float* y,
                          int h_v, int S, float eps, cudaStream_t s) {
    if (!o || !norm_w || !y || h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    return rms_norm_weighted(o, norm_w, y, h_v, S, eps, s);
}

cudaError_t gdn_sigmoid_gate(float* y, const float* z, int64_t n, cudaStream_t s) {
    if (!y || !z || n <= 0) return cudaErrorInvalidValue;
    // qsa_gate_apply_f32 returns 0, the cudaError_t of the launch (> 0), or -1 when it refuses its arguments.
    const int rc = baloon::qsa_step::qsa_gate_apply_f32(y, z, n, (void*)s);
    if (rc == 0) return cudaSuccess;
    return rc > 0 ? (cudaError_t)rc : cudaErrorInvalidValue;
}

}  // namespace kg
}  // namespace baloon

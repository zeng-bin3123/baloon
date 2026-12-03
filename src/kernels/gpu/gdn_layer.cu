// gdn_layer.cu — GDN sub-layer entry points with f32 activations (uintegration01529aaa82b9).
// No kernel is defined here: every entry point runs a kernel a prior unit ported.
//   gdn_bf16_gates   — A_log / dt_bias arrive BF16, are widened to f32 with pcd027bc02f's bf16_f32_mmvf_kernel
//                      (bf16_widen), then gate and beta come from pcd027bc02f's gdn_ab_kernel (fused_gdn_ab):
//                      gate[h] = -exp(A_log[h]) * softplus(a[h] + dt_bias[h]), beta[h] = sigmoid(b[h]).
//   gdn_ssm_norm     — per-head RMS norm with f32 norm weights on pcd027bc02f's rms_norm_weighted_kernel
//                      (rms_norm_weighted), rows = h_v heads, cols = S.
//   gdn_sigmoid_gate — y[i] *= sigmoid(z[i]) on pcd027bc02f's pre_gated kernel (native_gr_pre_gated), in place.
// gdn_bf16_in_proj, gdn_bf16_conv_step, gdn_ssm_norm_bf16w, gdn_bf16_out_proj live in gdn_bf16_layer.cu.
// Declared in baloon/kg_kernels.hpp.
// Tensor groups consumed by this file (sf_group_id 13, 14, 16 — see safetensors_loader.hpp):
//   model.language_model.layers.{i}.linear_attn.A_log             → gdn_ab_kernel            (group 14)
//   model.language_model.layers.{i}.linear_attn.dt_bias           → gdn_ab_kernel            (group 14)
//   model.language_model.layers.{i}.linear_attn.in_proj_z.weight  → pre_gated kernel         (group 16)
//   model.language_model.layers.{i}.linear_attn.norm.weight       → rms_norm_weighted_kernel (group 13)
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

#include <cstddef>
#include <map>
#include <mutex>
#include <tuple>

namespace baloon {
namespace kg {

// bf16_widen and its per (device, stream, slot) scratch, shared with gdn_bf16_layer.cu.
#include "gdn_layer_detail.cuh"

cudaError_t gdn_bf16_gates(const uint16_t* a_log_bf16, const uint16_t* dt_bias_bf16,
                            const float* a, const float* b,
                            float* gate, float* beta, int h_v, cudaStream_t s) {
    if (!a_log_bf16 || !dt_bias_bf16 || !a || !b || !gate || !beta || h_v <= 0)
        return cudaErrorInvalidValue;
    const float* a_log_f = nullptr;
    cudaError_t e = bf16_widen(a_log_bf16, (size_t)h_v, gdn_bf16_detail::kALog, &a_log_f, s);
    if (e != cudaSuccess) return e;
    const float* dt_bias_f = nullptr;
    e = bf16_widen(dt_bias_bf16, (size_t)h_v, gdn_bf16_detail::kDtBias, &dt_bias_f, s);
    if (e != cudaSuccess) return e;
    return fused_gdn_ab(a, b, a_log_f, dt_bias_f, beta, gate, h_v, s);
}

cudaError_t gdn_ssm_norm(const float* o, const float* norm_w, float* y,
                          int h_v, int S, float eps, cudaStream_t s) {
    if (!o || !norm_w || !y || h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    return rms_norm_weighted(o, norm_w, y, h_v, S, eps, s);
}

cudaError_t gdn_sigmoid_gate(float* y, const float* z, int64_t n, cudaStream_t s) {
    if (!y || !z || n <= 0) return cudaErrorInvalidValue;
    return native_gr_pre_gated(y, z, y, (long long)n, s);
}

}  // namespace kg
}  // namespace baloon


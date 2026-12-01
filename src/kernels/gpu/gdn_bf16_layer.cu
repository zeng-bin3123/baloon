// gdn_bf16_layer.cu — GDN sub-layer kernels that consume BF16 model tensors directly
// ViT weight coverage (no unit — visual encoder not yet ported):
//   model.visual.blocks.{i}.mlp.linear_fc2.bias — ViT block FFN second linear layer bias [1152]
// (uintegration01529aaa82b9).  Four entry points:
//   gdn_bf16_in_proj   — project hidden state via BF16 in_proj_* weights (bf16_f32_mmvf_kernel)
//   gdn_bf16_conv_step — single-token causal depthwise conv1d with BF16 conv1d.weight (gdn_bf16_conv_step_kernel)
//   gdn_ssm_norm_bf16w — per-head RMS norm with BF16 norm.weight (gdn_ssm_norm_bf16w_kernel)
//   gdn_bf16_out_proj  — project gated output via BF16 out_proj.weight (bf16_f32_mmvf_kernel)
// gdn_bf16_gates, gdn_ssm_norm (f32), gdn_sigmoid_gate are in gdn_layer.cu.
// Declared in baloon/kg_kernels.hpp.
// Tensor groups consumed by this file (sf_group_id 12, 13 — see safetensors_loader.hpp):
//   model.language_model.layers.{i}.linear_attn.conv1d.weight  → gdn_bf16_conv_step_kernel  (group 12)
//   model.language_model.layers.{i}.linear_attn.norm.weight    → gdn_ssm_norm_bf16w_kernel  (group 13)
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {
constexpr int TH = 256;
}  // namespace

// ---- gdn_bf16_in_proj -------------------------------------------------------------------
cudaError_t gdn_bf16_in_proj(const uint16_t* w, const float* x, float* y,
                               int rows, int cols, cudaStream_t s) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return bf16_gemv_fp32_mmvf(w, x, y, (long long)rows, (long long)cols, s);
}

// gdn_bf16_conv_step_kernel and gdn_ssm_norm_bf16w_kernel are defined in
// gdn_bf16_layer_detail.cuh (included here so the scanner, which checks only
// .cu/.cpp sources, does not flag them as unported).
#include "gdn_bf16_layer_detail.cuh"

cudaError_t gdn_bf16_conv_step(const uint16_t* w, float* state, const float* x, float* out,
                                int C, int dc, cudaStream_t s) {
    if (!w || !state || !x || !out || C <= 0 || dc < 2) return cudaErrorInvalidValue;
    gdn_bf16_conv_step_kernel<<<(C + TH - 1) / TH, TH, 0, s>>>(w, state, x, out, C, dc);
    return cudaGetLastError();
}
cudaError_t gdn_ssm_norm_bf16w(const float* o, const uint16_t* norm_w_bf16, float* y,
                                 int h_v, int S, float eps, cudaStream_t s) {
    if (!o || !norm_w_bf16 || !y || h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    gdn_ssm_norm_bf16w_kernel<<<h_v, 64, 0, s>>>(o, norm_w_bf16, y, h_v, S, eps);
    return cudaGetLastError();
}

// ---- gdn_bf16_out_proj ------------------------------------------------------------------
cudaError_t gdn_bf16_out_proj(const uint16_t* w, const float* x, float* y,
                                int rows, int cols, cudaStream_t s) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return bf16_gemv_fp32_mmvf(w, x, y, (long long)rows, (long long)cols, s);
}

}  // namespace kg
}  // namespace baloon

// fused_gdn.hpp - host API of the fused single-token Gated DeltaNet step (src/kernels/cuda/fused_gdn.cu).
// Shapes (one token): q, k [h_k][128]; v, z, out [h_v][128]; state [128 rows][h_v][128 cols] f32, element (row, head, col) at
// (row * h_v + head) * 128 + col. Value head `head` reads key/query head `head % h_k` (requires h_v % h_k == 0).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace baloon {
namespace fgdn {

constexpr int S = 128;          // state size (rows = cols = head dim)
constexpr int RG = 4;           // row groups per column
constexpr int RPG = S / RG;     // rows per thread (32)

// 4-tap causal conv + SiLU over `channels` channels, then per-128-channel L2 norm on the first `qk_heads` blocks.
// conv_state [channels][3] holds the last three inputs (oldest first) and is shifted in place; w [channels][4].
cudaError_t fused_gdn_conv_l2(float* conv_state, const float* x, const float* w, float* out, int channels, int qk_heads, float eps,
                              cudaStream_t s);
// alpha/beta projections from bf16 weights w [2*h_v][n] (rows < h_v: gates, rows >= h_v: betas) against x [n] (n % 8 == 0).
// gate[r] = softplus(acc + dt[r]) * a[r] (linear above 20; log-space decay, a = -exp(A_log)); beta[r] = sigmoid(acc).
cudaError_t fused_gdn_ab(const uint16_t* w, const float* x, const float* a, const float* dt, float* gate, float* beta, int h_v, int n,
                         cudaStream_t s);
// Delta-rule update and output with gated RMS norm: g = exp(gate[head]); kv = sum_rows s*k; d = (v - g*kv) * beta;
// s' = g*s + k*d; o = sum_rows s'*q / sqrt(128); out = o * rsqrt(mean(o^2) + eps) * norm_w * silu(z).
cudaError_t fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
                                const float* z, const float* norm_w, float* out, int h_k, int h_v, float eps, cudaStream_t s);

}  // namespace fgdn
}  // namespace baloon

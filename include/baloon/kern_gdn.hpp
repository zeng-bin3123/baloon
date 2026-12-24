// kern_gdn.hpp - gated delta-net layer CUDA kernels: recurrence step, causal conv,
// L2 normalization, beta sigmoid gate, and gated output RMS norm.
// Unit u7fb2c42158 (GatedDeltaNet module). Implementations in src/kernels/cuda/gdn.cu.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace baloon {
namespace kern {

// Geometry of one GDN layer (reference: S=128, h_k=16, h_v=48; h_v must be a multiple of h_k).
struct GdnShapes {
    int S   = 128;  // state/sequence dimension (also the head size)
    int h_k = 16;   // key/query heads
    int h_v = 48;   // value heads (must be a positive multiple of h_k)
};

// Delta-rule recurrence step: for each value head h, decay the state column, then
// apply a rank-1 update (rank-1 delta, computed from the DECAYED state), then read out.
// State layout: (h_v, S, S) = (i, h, j) with j fastest.
// Head pairing: q/k head index = h % h_k (modulo, NOT interleave).
// Vectors: q,k (h_k x S); v,o (h_v x S); gate,beta (h_v,).
cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* o,
                     int S, int h_k, int h_v, cudaStream_t s = nullptr);

// Depthwise causal convolution step (single new token).
// out[c] = sum_{i<d_conv} inp[i][c] * kW[c*d_conv + i], inp = [conv_state | x].
// History layout (channel-major, oldest first): conv_state[c*(d_conv-1) + tap].
// Weight layout: kW[c*d_conv + tap] = GGML-native (d_conv fastest).
// After computing out, shifts history left by one and appends x as the last row.
cudaError_t gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out,
                           int channels, int d_conv, cudaStream_t s = nullptr);

// Per-row L2 normalization: x[row] /= sqrt(sum(x[row]^2) + eps).
// Denominator is sqrt(sum_sq + eps) — no division by width (per theory).
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s = nullptr);

// In-place sigmoid gate: beta[i] = sigmoid(beta[i]) for all i in [0, n).
// The write strength must be a fraction; passing the raw ssm_beta leaves it unbounded.
cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s = nullptr);

// Per-head gated RMS norm: y[h*S+i] = rms_norm(o[h]) * ssm_norm[i] * sigmoid(z[h*S+i]).
// o,z,y: (h_v x S) laid out row-major; ssm_norm: (S,) shared RMS weights.
// SIGMOID, not SiLU (the gate is sigmoid(z), not z*sigmoid(z)).
cudaError_t gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y,
                          int h_v, int S, float eps, cudaStream_t s = nullptr);

}  // namespace kern
}  // namespace baloon


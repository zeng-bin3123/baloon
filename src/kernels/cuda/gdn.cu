// gdn.cu - Gated Delta-Net layer CUDA kernels (Iluvatar ivcore10 / BI-V100 port).
// Recurrence step (gdn_step_kernel), causal conv (gdn_conv_kernel), L2 norm (gdn_l2_kernel),
// beta sigmoid gate (gdn_beta_gate_kernel), gated output RMS norm (gdn_out_norm_kernel).
// Unit u7fb2c42158 (GatedDeltaNet module).
// Reference: include/ref/kernels/gdn.hpp and theory section GatedDeltaNet.lean.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace baloon {
namespace kern {

// ---- constants ---------------------------------------------------------------------------------

// Threads per block for j-dimension operations (state columns, channels, norm rows).
constexpr int JTHREADS = 128;
// Maximum supported h_v (value heads); gdn_step_kernel grid.x == h_v must not exceed this.
constexpr int MAX_H = 128;

// ---- device helpers (sigmoid_f, softplus_f defined in gdn_impl.cuh) ----------------------------
#include "gdn_impl.cuh"
using baloon::kern::sigmoid_f;
using baloon::kern::softplus_f;

namespace {

// ---- gdn_step_kernel ---------------------------------------------------------------------------
// One CUDA block per value head h (grid.x = h_v).  Thread j in [0, S) owns column j; threads
// [S, JTHREADS) are idle.
//
// State layout: (h_v, S, S) = (i, h, j) with j fastest, stride h_v*S between rows.
//   state[i * h_v * S + h * S + j]
//
// Recurrence (decay BEFORE the rank-1 update, per theory):
//   1. Decay: st[i,h,j] *= exp(gate[h])
//   2. sk[h,j] = sum_i st[i,h,j] * k[src,i]       (from decayed state)
//   3. d = (v[h,j] - sk[h,j]) * beta[h]
//   4. Rank-1 update: st[i,h,j] += k[src,i] * d
//   5. Read-out: o[h,j] = sum_i st[i,h,j] * q[src,i]
//
// Head pairing: src = h % h_k  (modulo, not interleave).
__global__ __launch_bounds__(JTHREADS)
void gdn_step_kernel(float* __restrict__ state,
                     const float* __restrict__ q,
                     const float* __restrict__ k,
                     const float* __restrict__ v,
                     const float* __restrict__ gate,
                     const float* __restrict__ beta,
                     float* __restrict__ o,
                     int S, int h_k, int h_v) {
    const int h = (int)blockIdx.x;
    const int j = (int)threadIdx.x;
    if (j >= S || h >= h_v) return;

    const int src = h % h_k;
    const float dec = __expf(gate[h]);
    const float b   = beta[h];
    const float* kk = k + (size_t)src * S;
    const float* qq = q + (size_t)src * S;
    const size_t stride = (size_t)h_v * S;
    float* col = state + (size_t)h * S + j;  // base of column (j, h); row stride = h_v*S

    // Pass 1: decay in-place and accumulate sk from decayed state
    float sk = 0.f;
    for (int i = 0; i < S; ++i) {
        float* p = col + (size_t)i * stride;
        float s = *p * dec;
        *p = s;
        sk += s * kk[i];
    }

    // Write delta (from decayed sk, not undecayed)
    const float d = (v[(size_t)h * S + j] - sk) * b;

    // Pass 2: rank-1 update and accumulate output
    float acc = 0.f;
    for (int i = 0; i < S; ++i) {
        float* p = col + (size_t)i * stride;
        float s = *p + kk[i] * d;
        *p = s;
        acc += s * qq[i];
    }
    o[(size_t)h * S + j] = acc;
}

// ---- gdn_conv_kernel ---------------------------------------------------------------------------
// Depthwise causal 1-D convolution step for one new input token; one thread per channel c.
//
// History layout: (channels, d_conv-1) = channel-major, oldest tap first.
//   hist[c] = conv_state + c*(d_conv-1)
//
// Weight layout: kW[c*d_conv + tap] — GGML-native (d_conv fastest, tap 0 = oldest input).
//
// Operation:
//   out[c] = sum_{t<d_conv-1} hist[c][t] * kW[c*d_conv+t] + x[c] * kW[c*d_conv+d_conv-1]
// History advance: shift left by one, append x[c] as the last tap.
__global__ __launch_bounds__(JTHREADS)
void gdn_conv_kernel(float* __restrict__ conv_state,
                     const float* __restrict__ x,
                     const float* __restrict__ kW,
                     float* __restrict__ out,
                     int channels, int d_conv) {
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= channels) return;

    const int hist = d_conv - 1;
    float* h = conv_state + (size_t)c * hist;

    // Accumulate history taps then the new input (tap d_conv-1)
    float acc = 0.f;
    for (int t = 0; t < hist; ++t)
        acc += h[t] * kW[(size_t)c * d_conv + t];
    acc += x[c] * kW[(size_t)c * d_conv + hist];
    out[c] = acc;

    // Advance: drop oldest (t=0), shift left, append x as last row
    for (int t = 0; t + 1 < hist; ++t) h[t] = h[t + 1];
    if (hist > 0) h[hist - 1] = x[c];
}

// ---- gdn_l2_kernel -----------------------------------------------------------------------------
// Per-row L2 normalization: x[row] /= sqrt(sum(x[row]^2) + eps).
// One block per row; JTHREADS threads accumulate partial sums into shared memory, then
// all threads apply the same inverse-root scale to their strided elements.
// Denominator: sqrt(sum_sq + eps)  — no division by width (per theory: gdn_l2_norm).
__global__ __launch_bounds__(JTHREADS)
void gdn_l2_kernel(float* __restrict__ x, int cols, float eps) {
    const int row = (int)blockIdx.x;
    float* rp = x + (size_t)row * cols;

    __shared__ float sh[JTHREADS];
    float ss = 0.f;
    for (int i = (int)threadIdx.x; i < cols; i += JTHREADS) {
        float v = rp[i]; ss += v * v;
    }
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int s = JTHREADS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] + eps);
    for (int i = (int)threadIdx.x; i < cols; i += JTHREADS)
        rp[i] *= inv;
}

// ---- gdn_beta_gate_kernel ----------------------------------------------------------------------
// In-place sigmoid: beta[i] = sigmoid(beta[i]).  One thread per element.
// Ensures the write strength is a fraction in [0, 1] (per theory: betaFrac).
__global__ __launch_bounds__(JTHREADS)
void gdn_beta_gate_kernel(float* __restrict__ beta, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    beta[i] = sigmoid_f(beta[i]);
}

// ---- gdn_out_norm_kernel -----------------------------------------------------------------------
// Per-head gated RMS norm.  One block per value head h; JTHREADS threads.
// y[h*S+i] = o[h*S+i] * invrms(o[h]) * ssm_norm[i] * sigmoid(z[h*S+i])
// Gate is SIGMOID(z), not SiLU(z) (per theory: sigmoid_not_silu).
// RMS is per-head (over S elements); ssm_norm weights are shared across heads.
__global__ __launch_bounds__(JTHREADS)
void gdn_out_norm_kernel(const float* __restrict__ o,
                         const float* __restrict__ z,
                         const float* __restrict__ ssm_norm,
                         float* __restrict__ y,
                         int S, float eps) {
    const int h = (int)blockIdx.x;
    const float* or_ = o + (size_t)h * S;
    const float* zr  = z + (size_t)h * S;
    float*       yr  = y + (size_t)h * S;

    __shared__ float sh[JTHREADS];
    float ss = 0.f;
    for (int i = (int)threadIdx.x; i < S; i += JTHREADS) {
        float v = or_[i]; ss += v * v;
    }
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int s = JTHREADS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] + eps);
    for (int i = (int)threadIdx.x; i < S; i += JTHREADS)
        yr[i] = or_[i] * inv * ssm_norm[i] * sigmoid_f(zr[i]);
}

}  // anonymous namespace

// ---- host launchers ----------------------------------------------------------------------------

cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* o,
                     int S, int h_k, int h_v, cudaStream_t s) {
    if (!state || !q || !k || !v || !gate || !beta || !o) return cudaErrorInvalidValue;
    if (S <= 0 || h_k <= 0 || h_v <= 0) return cudaErrorInvalidValue;
    if (h_v % h_k != 0) return cudaErrorInvalidValue;
    if (h_v > MAX_H) return cudaErrorInvalidValue;
    gdn_step_kernel<<<h_v, JTHREADS, 0, s>>>(state, q, k, v, gate, beta, o, S, h_k, h_v);
    return cudaGetLastError();
}

cudaError_t gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out,
                           int channels, int d_conv, cudaStream_t s) {
    if (!conv_state || !x || !kW || !out) return cudaErrorInvalidValue;
    if (channels <= 0 || d_conv < 2) return cudaErrorInvalidValue;
    const int blocks = (channels + JTHREADS - 1) / JTHREADS;
    gdn_conv_kernel<<<blocks, JTHREADS, 0, s>>>(conv_state, x, kW, out, channels, d_conv);
    return cudaGetLastError();
}

cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s) {
    if (!x || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    gdn_l2_kernel<<<rows, JTHREADS, 0, s>>>(x, cols, eps);
    return cudaGetLastError();
}

cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s) {
    if (!beta || n <= 0) return cudaErrorInvalidValue;
    const int blocks = (n + JTHREADS - 1) / JTHREADS;
    gdn_beta_gate_kernel<<<blocks, JTHREADS, 0, s>>>(beta, n);
    return cudaGetLastError();
}

cudaError_t gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y,
                          int h_v, int S, float eps, cudaStream_t s) {
    if (!o || !z || !ssm_norm || !y) return cudaErrorInvalidValue;
    if (h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    gdn_out_norm_kernel<<<h_v, JTHREADS, 0, s>>>(o, z, ssm_norm, y, S, eps);
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon


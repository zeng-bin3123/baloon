// gdn.cu - Gated Delta-Net layer CUDA kernels (Iluvatar ivcore10 / BI-V100 port).
// Recurrence step (gdn_step_kernel), causal conv (gdn_conv_kernel), L2 norm (gdn_l2_kernel),
// beta sigmoid gate (gdn_beta_gate_kernel), gated output RMS norm (gdn_out_norm_kernel).
// Unit u7fb2c42158 (GatedDeltaNet module).
// Reference: include/ref/kernels/gdn.hpp and theory section GatedDeltaNet.lean.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace baloon {
namespace kern {

// ---- constants ---------------------------------------------------------------------------------

// gdn_step: one thread owns one whole (h, j) state column; a block is JTHREADS columns of MAX_H heads.
// grid = (ceil(S / JTHREADS), ceil(h_v / MAX_H)); for S = 128, h_v = 48 that is 4 x 48 = 192 blocks of 32
// threads (4 warps per SM on 48 SMs). The column count S * h_v = 6144 does not depend on MAX_H.
constexpr int JTHREADS = 32;
constexpr int MAX_H = 1;
// The staged k / q rows are 128 wide: S <= GDN_MAX_S is enforced before launch.
constexpr int GDN_MAX_S = 128;
// Block sizes of the other kernels.
constexpr int CONV_THREADS = 256;   // gdn_conv_step: ceil(C / 256) blocks
constexpr int GATE_THREADS = 128;   // gdn_beta_gate: ceil(n / 128) blocks
constexpr int NORM_THREADS = 32;    // gdn_l2_norm: one warp per row
constexpr int L2_MAX_COLS = 1024;   // each lane strides at most 32 times
constexpr int OUT_THREADS = 128;    // gdn_out_norm: one block per head

// ---- device helpers (sigmoid_f, softplus_f defined in gdn_impl.cuh) ----------------------------
#include "gdn_impl.cuh"
using baloon::kern::sigmoid_f;
using baloon::kern::softplus_f;

namespace {

// ---- gdn_step_kernel ---------------------------------------------------------------------------
// grid (ceil(S/JTHREADS), ceil(h_v/MAX_H)), block (JTHREADS, MAX_H): thread (x, y) owns column
// j = blockIdx.x*JTHREADS + x of head h = blockIdx.y*MAX_H + y and walks i with stride h_v*S, so the
// recurrence needs no barrier between columns.
//
// State layout: (S, h_v, S) = (i, h, j) with j fastest: element (i, h, j) at (i*h_v + h)*S + j.
//
// Recurrence (decay BEFORE the rank-1 update):
//   1. Decay: st[i,h,j] *= exp(gate[h])
//   2. sk = sum_i st[i,h,j] * k[src,i]       (from the decayed state)
//   3. d = (v[h,j] - sk) * beta[h]
//   4. Rank-1 update: st[i,h,j] += k[src,i] * d
//   5. Read-out: o[h,j] = sum_i st[i,h,j] * q[src,i]   (against the UPDATED state)
//
// Head pairing: src = h % h_k  (modulo, not interleave).
__global__ __launch_bounds__(JTHREADS * MAX_H)
void gdn_step_kernel(float* __restrict__ state,
                     const float* __restrict__ q,
                     const float* __restrict__ k,
                     const float* __restrict__ v,
                     const float* __restrict__ gate,
                     const float* __restrict__ beta,
                     float* __restrict__ o,
                     int S, int h_k, int h_v) {
    __shared__ float ks[MAX_H][GDN_MAX_S];
    __shared__ float qs[MAX_H][GDN_MAX_S];
    const int y = (int)threadIdx.y;
    const int h = (int)blockIdx.y * MAX_H + y;
    const int j = (int)blockIdx.x * JTHREADS + (int)threadIdx.x;
    const int src = h < h_v ? h % h_k : 0;
    // Stage this head's k and q rows once per block (all threads take part, then one barrier).
    for (int i = (int)threadIdx.x; i < S; i += JTHREADS) {
        ks[y][i] = h < h_v ? k[(size_t)src * S + i] : 0.f;
        qs[y][i] = h < h_v ? q[(size_t)src * S + i] : 0.f;
    }
    __syncthreads();
    if (j >= S || h >= h_v) return;

    const float dec = __expf(gate[h]);
    const float b   = beta[h];
    const size_t stride = (size_t)h_v * S;
    float* col = state + (size_t)h * S + j;  // (0, h, j); row i is col + i*stride

    float sk = 0.f;
    for (int i = 0; i < S; ++i) {
        float* p = col + (size_t)i * stride;
        const float s = *p * dec;
        *p = s;
        sk += s * ks[y][i];
    }
    const float d = (v[(size_t)h * S + j] - sk) * b;
    float acc = 0.f;
    for (int i = 0; i < S; ++i) {
        float* p = col + (size_t)i * stride;
        const float s = *p + ks[y][i] * d;
        *p = s;
        acc += s * qs[y][i];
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
__global__ __launch_bounds__(CONV_THREADS)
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
// Per-row L2 normalization: x[row] /= sqrt(sum(x[row]^2) + eps) — eps floors the squared NORM (no width
// division). One warp per row: each of the 32 lanes strides over the row (at most 32 times, since
// cols <= 1024 is enforced), then a butterfly reduction gives every lane the sum.
__global__ __launch_bounds__(NORM_THREADS)
void gdn_l2_kernel(float* __restrict__ x, int cols, float eps) {
    const int row = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    float* rp = x + (size_t)row * cols;
    float ss = 0.f;
    for (int i = lane; i < cols; i += NORM_THREADS) { const float v = rp[i]; ss += v * v; }
    for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    const float inv = 1.0f / sqrtf(ss + eps);
    for (int i = lane; i < cols; i += NORM_THREADS) rp[i] *= inv;
}

// ---- gdn_beta_gate_kernel ----------------------------------------------------------------------
// In-place sigmoid: beta[i] = sigmoid(beta[i]).  One thread per element.
// Ensures the write strength is a fraction in [0, 1] (per theory: betaFrac).
__global__ __launch_bounds__(GATE_THREADS)
void gdn_beta_gate_kernel(float* __restrict__ beta, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    beta[i] = sigmoid_f(beta[i]);
}

// ---- gdn_out_norm_kernel -----------------------------------------------------------------------
// Per-head gated RMS norm.  One block per value head h over that head's own S values [h*S, h*S+S).
// y[h*S+i] = o[h*S+i] / sqrt(sum_i o^2 / S + eps) * ssm_norm[i] * sigmoid(z[h*S+i])
// eps floors the MEAN square here (unlike gdn_l2_norm, which floors the sum).
// Gate is SIGMOID(z), not SiLU(z) (per theory: sigmoid_not_silu).
// RMS is per-head (over S elements); ssm_norm weights are shared across heads.
__global__ __launch_bounds__(OUT_THREADS)
void gdn_out_norm_kernel(const float* __restrict__ o,
                         const float* __restrict__ z,
                         const float* __restrict__ ssm_norm,
                         float* __restrict__ y,
                         int S, float eps) {
    const int h = (int)blockIdx.x;
    const float* or_ = o + (size_t)h * S;
    const float* zr  = z + (size_t)h * S;
    float*       yr  = y + (size_t)h * S;

    __shared__ float sh[OUT_THREADS];
    float ss = 0.f;
    for (int i = (int)threadIdx.x; i < S; i += OUT_THREADS) {
        float v = or_[i]; ss += v * v;
    }
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int s = OUT_THREADS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sh[0] / (float)S + eps);
    for (int i = (int)threadIdx.x; i < S; i += OUT_THREADS)
        yr[i] = or_[i] * inv * ssm_norm[i] * sigmoid_f(zr[i]);
}

// The reference aborts on a shape its kernels cannot hold (it is a programming error, not data).
[[noreturn]] inline void gdn_abort(const char* what) {
    std::fprintf(stderr, "%s\n", what);
    std::abort();
}

}  // anonymous namespace

// ---- host launchers ----------------------------------------------------------------------------

cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* o,
                     int S, int h_k, int h_v, cudaStream_t s) {
    if (S <= 0 || h_k <= 0 || h_v <= 0) return cudaSuccess;      // non-positive shape: nothing launches
    if (S > GDN_MAX_S) gdn_abort("gdn_step: S > 128 does not fit the staged k/q rows");
    if (!state || !q || !k || !v || !gate || !beta || !o) return cudaErrorInvalidValue;
    const dim3 grid((unsigned)((S + JTHREADS - 1) / JTHREADS), (unsigned)((h_v + MAX_H - 1) / MAX_H));
    const dim3 block(JTHREADS, MAX_H);
    gdn_step_kernel<<<grid, block, 0, s>>>(state, q, k, v, gate, beta, o, S, h_k, h_v);
    return cudaGetLastError();
}

cudaError_t gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out,
                           int channels, int d_conv, cudaStream_t s) {
    if (channels <= 0 || d_conv <= 0) return cudaSuccess;          // non-positive shape: nothing launches
    if (!conv_state || !x || !kW || !out) return cudaErrorInvalidValue;
    const int blocks = (channels + CONV_THREADS - 1) / CONV_THREADS;
    gdn_conv_kernel<<<blocks, CONV_THREADS, 0, s>>>(conv_state, x, kW, out, channels, d_conv);
    return cudaGetLastError();
}

cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s) {
    if (rows <= 0 || cols <= 0) return cudaSuccess;                // non-positive shape: nothing launches
    if (cols > L2_MAX_COLS) gdn_abort("gdn_l2_norm: cols > 1024");
    if (!x) return cudaErrorInvalidValue;
    gdn_l2_kernel<<<rows, NORM_THREADS, 0, s>>>(x, cols, eps);
    return cudaGetLastError();
}

cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;                                // nothing to gate
    if (!beta) return cudaErrorInvalidValue;
    const int blocks = (n + GATE_THREADS - 1) / GATE_THREADS;      // ceil(48/128) * 128 >= 48 heads
    gdn_beta_gate_kernel<<<blocks, GATE_THREADS, 0, s>>>(beta, n);
    return cudaGetLastError();
}

cudaError_t gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y,
                          int h_v, int S, float eps, cudaStream_t s) {
    if (h_v <= 0 || S <= 0) return cudaSuccess;                    // non-positive shape: nothing launches
    if (!o || !z || !ssm_norm || !y) return cudaErrorInvalidValue;
    gdn_out_norm_kernel<<<h_v, OUT_THREADS, 0, s>>>(o, z, ssm_norm, y, S, eps);
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon


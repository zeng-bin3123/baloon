// ilu_gdn_prep.cu - GDN preprocessing kernels for BI-V100 (ivcore10): causal conv1d + SiLU with a 3-deep history,
// per-row L2 / RMS norms over 128-wide rows, beta sigmoid, softplus gate and the gated output RMSNorm.
// Norm kernels run 256 threads per row; threads 128..255 contribute zero to the block sum (block_sum256 reduces in
// 32-lane segments, so the result does not depend on the 64-lane hardware wave).
// Kernels and the reference kernels of unit pcd027bc02f they port (src/kernels/cuda/native_gdn_preprocess.cu,
// src/kernels/cuda/elementwise.cu):
//   beta_sigmoid_kernel -> beta_sigmoid      b = sigmoid(b), in place
//   conv_silu_kernel    -> conv_silu         out = silu(sum_i w[i]*[h0,h1,h2,x][i]); history becomes [h1,h2,x]
//   gdn_gate_kernel     -> gdn_gate_kernel   out = softplus(alpha + bias) * a_neg
//   l2_norm             -> l2_norm           x *= rsqrt(sum x^2 + eps)
//   row_norm_kernel     -> norm              x *= rsqrt(sum x^2 / cols + eps)
//   out_norm_kernel     -> out_norm          y = o * rsqrt(mean o^2 + eps) * w * sigmoid(z)
#include <cuda_runtime.h>
#include "baloon/ilu_gdn_kernels.hpp"
#include "ilu_gdn_shfl.cuh"

namespace baloon {
namespace ilu_gdn {
namespace {

constexpr int kThreads = native_gdn_pre::kThreads;  // 256
constexpr int kRow = native_gdn_pre::kS;            // 128

__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }

inline int blocks_for(int n) { return (n + kThreads - 1) / kThreads; }

// Sum of squares of one row of `cols` (<= 256) floats; every thread of the block receives it.
__device__ __forceinline__ float row_sumsq(const float* row, int cols, float* v_out, float* sums) {
    const int col = threadIdx.x;
    const float v = col < cols ? row[col] : 0.f;
    *v_out = v;
    return block_sum256(v * v, sums);
}

__global__ void beta_sigmoid_kernel(float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = sigmoidf_(b[i]);
}

// One thread per channel. cs[c*(dc-1) ..] holds the dc-1 previous inputs (oldest first), kW[c*dc ..] the taps.
__global__ void conv_silu_kernel(float* __restrict__ cs, const float* __restrict__ x, const float* __restrict__ kW,
                                 float* __restrict__ out, int C, int dc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t)c * (dc - 1);
    const float* w = kW + (size_t)c * dc;
    float acc = w[dc - 1] * x[c];
    for (int i = 0; i < dc - 1; ++i) acc += w[i] * st[i];
    out[c] = acc * sigmoidf_(acc);
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];
    st[dc - 2] = x[c];
}

__global__ void gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ bias,
                                const float* __restrict__ a_neg, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = alpha[i] + bias[i];
    const float sp = v > kSoftplusThreshold ? v : log1pf(expf(v));
    out[i] = sp * a_neg[i];
}

// One block per row.
__global__ void l2_norm(float* __restrict__ x, int cols, float eps) {
    __shared__ float sums[32];
    float* row = x + (size_t)blockIdx.x * cols;
    float v;
    const float sum = row_sumsq(row, cols, &v, sums);
    if ((int)threadIdx.x < cols) row[threadIdx.x] = v * rsqrtf(sum + eps);
}

// One block per row.
__global__ void row_norm_kernel(float* __restrict__ x, int cols, float eps) {
    __shared__ float sums[32];
    float* row = x + (size_t)blockIdx.x * cols;
    float v;
    const float sum = row_sumsq(row, cols, &v, sums);
    if ((int)threadIdx.x < cols) row[threadIdx.x] = v * rsqrtf(sum / (float)cols + eps);
}

// One block per 128-wide row (head).
__global__ void out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                const float* __restrict__ w, float* __restrict__ y, float eps) {
    __shared__ float sums[32];
    const size_t base = (size_t)blockIdx.x * kRow;
    float v;
    const float sum = row_sumsq(o + base, kRow, &v, sums);
    const int col = threadIdx.x;
    if (col < kRow) y[base + col] = v * rsqrtf(sum / (float)kRow + eps) * w[col] * sigmoidf_(z[base + col]);
}

}  // namespace

int conv_silu(float* hist, const float* x, const float* w, float* out, int channels, void* stream) {
    if (!native_gdn_pre::count_ok(channels)) return kInvalid;
    constexpr int dc = 4;  // history depth 3 + current 1
    const uint64_t c = (uint64_t)channels;
    const Region rg[] = {region(hist, c * 12, true), region(out, c * 4, true), region(x, c * 4, false),
                         region(w, c * 16, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    conv_silu_kernel<<<blocks_for(channels), kThreads, 0, (cudaStream_t)stream>>>(hist, x, w, out, channels, dc);
    return (int)cudaGetLastError();
}

int row_norm(float* x, int rows, float eps, bool rms, void* stream) {
    if (!native_gdn_pre::count_ok(rows)) return kInvalid;
    const Region rg[] = {region(x, (uint64_t)rows * kRow * 4, true)};
    if (!regions_ok(rg, 1)) return kInvalid;
    if (rms)
        row_norm_kernel<<<rows, kThreads, 0, (cudaStream_t)stream>>>(x, kRow, eps);
    else
        l2_norm<<<rows, kThreads, 0, (cudaStream_t)stream>>>(x, kRow, eps);
    return (int)cudaGetLastError();
}

int beta_sigmoid(const float* raw, float* out, int n, void* stream) {
    if (!native_gdn_pre::count_ok(n)) return kInvalid;
    const Region rg[] = {region(out, (uint64_t)n * 4, true), region(raw, (uint64_t)n * 4, false)};
    if (!regions_ok(rg, 2)) return kInvalid;
    const cudaStream_t s = (cudaStream_t)stream;
    const cudaError_t e = cudaMemcpyAsync(out, raw, (uint64_t)n * 4, cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return (int)e;
    beta_sigmoid_kernel<<<blocks_for(n), kThreads, 0, s>>>(out, n);
    return (int)cudaGetLastError();
}

int gate_from_alpha(const float* alpha, const float* bias, const float* a_neg, float* out, int n, void* stream) {
    if (!native_gdn_pre::count_ok(n)) return kInvalid;
    const uint64_t b = (uint64_t)n * 4;
    const Region rg[] = {region(out, b, true), region(alpha, b, false), region(bias, b, false), region(a_neg, b, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    gdn_gate_kernel<<<blocks_for(n), kThreads, 0, (cudaStream_t)stream>>>(alpha, bias, a_neg, out, n);
    return (int)cudaGetLastError();
}

int out_rms_gate(const float* o, const float* z, const float* w, float* y, int rows, float eps, void* stream) {
    if (!native_gdn_pre::count_ok(rows)) return kInvalid;
    const uint64_t rb = (uint64_t)rows * kRow * 4;
    const Region rg[] = {region(y, rb, true), region(o, rb, false), region(z, rb, false),
                         region(w, (uint64_t)kRow * 4, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    out_norm_kernel<<<rows, kThreads, 0, (cudaStream_t)stream>>>(o, z, w, y, eps);
    return (int)cudaGetLastError();
}

}  // namespace ilu_gdn
}  // namespace baloon

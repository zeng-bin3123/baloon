// [unit u739c93b0c3] native_gr_postops.cu — element-wise postops for the native GR path.
// down_silu, pre_gated (stream mean), post (residual + scaled block output).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace baloon {
namespace kern {

static constexpr int THREADS = 256;

static inline int blocks(int n) { return (n + THREADS - 1) / THREADS; }

static inline cudaError_t check_launch(const char* name) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(e));
    return e;
}

static inline bool check_pointer(const void* p, const char* name) {
    if (!p) { fprintf(stderr, "native_gr_postops: null %s\n", name); return false; }
    return true;
}

static inline bool check_shape(int n, int hc) {
    return n > 0 && hc > 0 && (int64_t)n * hc <= 2147483647LL;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float scale_zero_bias(float x, float s) { return __fmaf_rn(s, x, 0.0f); }

// ---- down_silu: lo = silu(lo / hc) ----
__global__ void down_silu(float* __restrict__ lo, int hc_lr, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc_lr) return;
    float x = lo[i] / (float)hc;
    lo[i] = x * sigmoid(x);
}

// ---- pre_gated: stream gate product then mean over streams ----
__global__ void pre_gated(const float* __restrict__ xn, const float* __restrict__ gate,
                          float* __restrict__ gated_out, float* __restrict__ mixed,
                          int n, int hc) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float g = xn[(int64_t)c * n + d] * sigmoid(gate[(int64_t)c * n + d]);
        gated_out[(int64_t)c * n + d] = g;
        sum += g;
    }
    mixed[d] = scale_zero_bias(sum, 1.0f / (float)hc);
}

// ---- post: out[i] = fma(block_out[i%n], 2*sigmoid(inject[i/n]/hc), residual[i]) ----
__global__ void post(const float* __restrict__ residual, const float* __restrict__ block_out,
                     const float* __restrict__ inject, float* __restrict__ out,
                     int n, int hc) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n * hc;
    if (i >= total) return;
    int c = (int)(i / n);
    int d = (int)(i % n);
    float sg = sigmoid(inject[c] / (float)hc);
    out[i] = __fmaf_rn(block_out[d], 2.0f * sg, residual[i]);
}

// ---- host entry points ----
cudaError_t native_gr_down_silu(float* lo, int hc_lr, int hc, cudaStream_t s) {
    down_silu<<<blocks(hc_lr), THREADS, 0, s>>>(lo, hc_lr, hc);
    return check_launch("native_gr_down_silu");
}

cudaError_t native_gr_pre_gated(const float* xn, const float* gate,
                                float* gated_out, float* mixed, int n, int hc, cudaStream_t s) {
    if (!check_shape(n, hc)) return cudaErrorInvalidValue;
    pre_gated<<<blocks(n), THREADS, 0, s>>>(xn, gate, gated_out, mixed, n, hc);
    return check_launch("native_gr_pre_gated");
}

cudaError_t native_gr_post(const float* residual, const float* block_out,
                           const float* inject, float* out, int n, int hc, cudaStream_t s) {
    if (!check_shape(n, hc)) return cudaErrorInvalidValue;
    int64_t total = (int64_t)n * hc;
    post<<<blocks((int)total), THREADS, 0, s>>>(residual, block_out, inject, out, n, hc);
    return check_launch("native_gr_post");
}

}  // namespace kern
}  // namespace baloon

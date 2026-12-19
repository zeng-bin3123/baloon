// [unit u739c93b0c3] native_gr_norm.cu — weighted RMS norm for the native gated-residual path.
// One block per row, block size 256 or 1024, out = rsqrt(mean(x^2) + eps) * x * gamma.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace baloon {
namespace kern {

__device__ __forceinline__ float norm_warp_sum(float v) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFF, v, m);
    return v;
}

static inline bool check_pointer(const void* p, const char* name) {
    if (!p) { fprintf(stderr, "native_gr_norm: null %s\n", name); return false; }
    if ((uintptr_t)p % 4 != 0) { fprintf(stderr, "native_gr_norm: unaligned %s\n", name); return false; }
    return true;
}

template <int BLOCK>
__global__ void weighted_rms_norm(const float* __restrict__ x, const float* __restrict__ gamma,
                                  float* __restrict__ out, int n_cols, float eps) {
    int row = blockIdx.x;
    const float* xr = x + (int64_t)row * n_cols;
    float* or_ = out + (int64_t)row * n_cols;
    const float* gr = gamma + (int64_t)row * n_cols;

    __shared__ float sums[32];
    float ss = 0.0f;
    for (int c = threadIdx.x; c < n_cols; c += BLOCK) ss += xr[c] * xr[c];
    ss = norm_warp_sum(ss);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) sums[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = lane < (BLOCK / 32) ? sums[lane] : 0.0f;
        ss = norm_warp_sum(ss);
    }
    __syncthreads();
    // Broadcast from lane 0
    if (warp == 0 && lane == 0) sums[0] = ss;
    __syncthreads();
    ss = sums[0];
    float scale = rsqrtf(ss / (float)n_cols + eps);
    for (int c = threadIdx.x; c < n_cols; c += BLOCK) or_[c] = scale * xr[c] * gr[c];
}

cudaError_t native_gr_rms_norm_weighted(const float* x, const float* gamma, float* out,
                                        int n_rows, int n_cols, float eps, cudaStream_t s) {
    if (n_rows <= 0 || n_cols <= 0) return cudaErrorInvalidValue;
    if (!check_pointer(x, "x") || !check_pointer(gamma, "gamma") || !check_pointer(out, "out"))
        return cudaErrorInvalidValue;
    if (n_cols < 1024) {
        weighted_rms_norm<256><<<n_rows, 256, 0, s>>>(x, gamma, out, n_cols, eps);
    } else {
        weighted_rms_norm<1024><<<n_rows, 1024, 0, s>>>(x, gamma, out, n_cols, eps);
    }
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon

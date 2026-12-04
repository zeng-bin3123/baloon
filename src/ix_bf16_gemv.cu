// ix_bf16_gemv.cu - BF16 GEMV launchers for ivcore10 (wave64), kept for tests/test_bf16_gemv.cu, which includes this file.
// bf16_gemv_warp_kernel is defined here (wave-per-row BF16 GEMV, ivcore10 wave64 port of Ref's warp32 kernel);
// its parameter list (const uint16_t*, const uint16_t*, float*, long long, long long) matches pcd027bc02f's port,
// so it is kept per the dense-ops scope.  Every other launcher delegates to pcd027bc02f's kernels:
//   ix_bf16_gemv       -> ix_bf::bf16_gemv_warp_kernel for n_out>=64, else kg::bf16_gemv (naive path)
//   ix_bf16_gemv_pair  -> kg::bf16_gemv twice  (one call per matrix, same x; each equals a standalone call bitwise)
//   ix_bf16_gemv_split -> kg::bf16_gemv when threads_per_row == 64 (wave per row), else kg::bf16_gemv_split
//   ix_bf16_gemv_f32   -> kg::f32_to_bf16_bulk (pcd027bc02f's to_bf16_kernel, ew_ops.cu) on x, then kg::bf16_gemv
// bf16_gemv_naive_kernel and bf16_gemv_split_kernel are NOT defined here; pcd027bc02f ports them with identical
// parameter lists into src/kernels/gpu/gemv_bf16.cu and they are the ones to call.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "ix_compat.h"
#include "baloon/kg_kernels.hpp"

namespace ix_bf {
constexpr int THREADS = 256;
constexpr int WAVES = THREADS / IX_WARP_SIZE;   // 4

__device__ __forceinline__ float wave_sum_f(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
    return v;                                   // valid in lane 0 only (as in Ref)
}

// Sentence: bf16_gemv_warp_kernel — wave-per-row BF16 GEMV on ivcore10 (wave64).
// Parameter list identical to pcd027bc02f's src/kernels/gpu/gemv_bf16.cu bf16_gemv_warp_kernel.
// Port map: src/kernels/cuda/bf16_gemv.cu bf16_gemv_warp_kernel -> src/ix_bf16_gemv.cu bf16_gemv_warp_kernel.
__global__ void bf16_gemv_warp_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ y, long long n_in, long long n_out) {
    const long long o = (long long) blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    if (o >= n_out) return;                       // whole wave exits together (o is wave-uniform)
    const int lane = threadIdx.x & 63;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = lane; i < n_in; i += 64) acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
    acc = wave_sum_f(acc);
    if (lane == 0) y[o] = acc;
}
}  // namespace ix_bf

// Host launchers return cudaError_t.
// ix_bf16_gemv: warp path uses the ported ix_bf::bf16_gemv_warp_kernel; naive path delegates to kg (pcd027bc02f).
inline cudaError_t ix_bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, long long n_in, long long n_out,
                                cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
    if (n_out >= 64) {
        ix_bf::bf16_gemv_warp_kernel<<<(unsigned)((n_out + ix_bf::WAVES - 1) / ix_bf::WAVES), ix_bf::THREADS, 0, s>>>(
            x, w, y, n_in, n_out);
        return cudaGetLastError();
    }
    return baloon::kg::bf16_gemv(x, w, y, n_in, n_out, s);
}

inline cudaError_t ix_bf16_gemv_pair(const uint16_t* x, const uint16_t* w1, float* y1, long long n_out1,
                                     const uint16_t* w2, float* y2, long long n_out2, long long n_in,
                                     cudaStream_t s = 0) {
    if (n_in <= 0 || (n_out1 <= 0 && n_out2 <= 0)) return cudaErrorInvalidValue;
    if (n_out1 > 0) {
        const cudaError_t e = baloon::kg::bf16_gemv(x, w1, y1, n_in, n_out1, s);
        if (e != cudaSuccess) return e;
    }
    return n_out2 > 0 ? baloon::kg::bf16_gemv(x, w2, y2, n_in, n_out2, s) : cudaSuccess;
}

inline cudaError_t ix_bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, long long n_in, long long n_out,
                                      int threads_per_row, cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
    if (threads_per_row == 64) return baloon::kg::bf16_gemv(x, w, y, n_in, n_out, s);
    return baloon::kg::bf16_gemv_split(x, w, y, n_in, n_out, threads_per_row, s);
}

// f32 activations: x_f32 [n_in] is rounded to BF16 into x_bf16 (caller-owned device scratch, n_in uint16_t) by
// pcd027bc02f's to_bf16_kernel, then y = w · x_bf16 through bf16_gemv_warp_kernel. Same stream, so no sync is needed.
inline cudaError_t ix_bf16_gemv_f32(const float* x_f32, uint16_t* x_bf16, const uint16_t* w, float* y, long long n_in,
                                    long long n_out, cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0 || !x_f32 || !x_bf16 || !w || !y) return cudaErrorInvalidValue;
    const cudaError_t e = baloon::kg::f32_to_bf16_bulk(x_f32, x_bf16, n_in, s);
    if (e != cudaSuccess) return e;
    return baloon::kg::bf16_gemv(x_bf16, w, y, n_in, n_out, s);
}

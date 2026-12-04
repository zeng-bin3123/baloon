// ix_bf16_gemv.cu - BF16 GEMV launchers for ivcore10 (wave64), kept for tests/test_bf16_gemv.cu, which includes this file.
// No kernel is defined here: every launcher runs pcd027bc02f's port of src/kernels/cuda/bf16_gemv.cu
// (src/kernels/gpu/gemv_bf16.cu, declared in baloon/kg_kernels.hpp):
//   ix_bf16_gemv       -> kg::bf16_gemv        (bf16_gemv_warp_kernel for n_out >= 64, else bf16_gemv_naive_kernel)
//   ix_bf16_gemv_pair  -> kg::bf16_gemv twice  (one call per matrix, same x; each equals a standalone call bitwise)
//   ix_bf16_gemv_split -> kg::bf16_gemv when threads_per_row == 64 (wave per row), else kg::bf16_gemv_split
//   ix_bf16_gemv_f32   -> kg::f32_to_bf16_bulk (pcd027bc02f's to_bf16_kernel, ew_ops.cu) on x, then kg::bf16_gemv
// Weights and activations are BF16 bits; accumulation is float. An f32 activation is made BF16 by to_bf16_kernel first.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "baloon/kg_kernels.hpp"

inline cudaError_t ix_bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, long long n_in, long long n_out,
                                cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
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

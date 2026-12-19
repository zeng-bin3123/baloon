// bf16_gemv.cu - BF16 GEMV for the baloon project (ivcore10 / wave64).
// Unit ub7edb4cd1f: Bf16GemvDispatch — three kernels (naive/warp/split) and two host dispatchers.
// y[o] = Σ_i bf16(x[i]) * bf16(w[o*n_in + i])
// Three kernels: naive (one thread per output), warp (one wave of 64 per output),
// split (one block per row, shared-memory binary tree) and two host dispatchers.
// This file is the project-local counterpart of the reference src/kernels/cuda/bf16_gemv.cu.
#include <cuda_runtime.h>
#include <cstdint>
#include "ix_compat.h"  // ix_bf16_to_f32, IX_WARP_SIZE, __shfl_down

namespace baloon {
namespace kern {

constexpr int THREADS = 256;                           // threads per CUDA block
static_assert(THREADS == 256, "Lean Bf16GemvDispatch.warpGrid_threshold requires THREADS=256");
static constexpr int WAVES = THREADS / IX_WARP_SIZE;   // wavefronts per block (= 4 for wave64)

// finish: check the CUDA error after a launch (port of Ref's exit(1) path as a library error return).
inline cudaError_t finish() { return cudaGetLastError(); }

// --- bf16_gemv_naive_kernel ---
// One thread per output row; each thread walks the full input vector.
// Used when n_out < 64 (the small-output branch of bf16_gemv).
__global__ void bf16_gemv_naive_kernel(const uint16_t* __restrict__ x,
                                        const uint16_t* __restrict__ w,
                                        float* __restrict__ y,
                                        long long n_in, long long n_out) {
    const long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = 0; i < n_in; ++i)
        acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
    y[o] = acc;
}

// --- bf16_gemv_warp_kernel ---
// One wave (64 lanes) per output row; lanes stride over the input, then shuffle-reduce.
// Used when n_out >= 64. Grid: ceil(n_out / WAVES) blocks of THREADS threads.
__global__ void bf16_gemv_warp_kernel(const uint16_t* __restrict__ x,
                                       const uint16_t* __restrict__ w,
                                       float* __restrict__ y,
                                       long long n_in, long long n_out) {
    const long long o = (long long)blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 63;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = lane; i < n_in; i += 64)
        acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_down(acc, off, 64);
    if (lane == 0) y[o] = acc;
}

// --- bf16_gemv_split_kernel ---
// One block per output row, tpr threads; each thread strides over the input,
// then a shared-memory binary tree reduces the partial sums.
// tpr must be a power of two and ≤ 1024.
__global__ void bf16_gemv_split_kernel(const uint16_t* __restrict__ x,
                                        const uint16_t* __restrict__ w,
                                        float* __restrict__ y,
                                        long long n_in, long long n_out, int tpr) {
    extern __shared__ float scratch[];
    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int t = threadIdx.x;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = t; i < n_in; i += tpr)
        acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
    scratch[t] = acc;
    __syncthreads();
    for (int off = tpr >> 1; off > 0; off >>= 1) {
        if (t < off) scratch[t] += scratch[t + off];
        __syncthreads();
    }
    if (t == 0) y[o] = scratch[0];
}

// --- bf16_gemv ---
// Host dispatcher: n_out >= 64 → warp kernel, else → naive kernel.
// Returns cudaErrorInvalidValue for empty shapes; otherwise the launch error.
inline cudaError_t bf16_gemv(const uint16_t* x, const uint16_t* w, float* y,
                              long long n_in, long long n_out, cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
    if (n_out >= 64) {
        unsigned grid = (unsigned)((n_out + WAVES - 1) / WAVES);
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out);
    } else {
        unsigned grid = (unsigned)((n_out + THREADS - 1) / THREADS);
        bf16_gemv_naive_kernel<<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out);
    }
    return finish();
}

// --- bf16_gemv_split ---
// Host dispatcher for the split (block-per-row) path.
// tpr=64 selects the warp path; other values must be a positive power of two ≤ 1024.
inline cudaError_t bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y,
                                    long long n_in, long long n_out, int tpr, cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
    if (tpr == 64) {
        unsigned grid = (unsigned)((n_out + WAVES - 1) / WAVES);
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out);
        return finish();
    }
    if (tpr <= 0 || tpr > 1024 || (tpr & (tpr - 1)) != 0) return cudaErrorInvalidValue;
    bf16_gemv_split_kernel<<<(unsigned)n_out, tpr, (size_t)tpr * sizeof(float), s>>>(x, w, y, n_in, n_out, tpr);
    return finish();
}

}  // namespace kern
}  // namespace baloon


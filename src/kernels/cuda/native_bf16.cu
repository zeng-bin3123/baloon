// [unit u46070c5c24] native_bf16.cu — BF16 matrix-vector product (mmvf) for Iluvatar BI-V100 (wave64).
// Reference: src/kernels/cuda/native_bf16.cu  Module: Bf16MmvfBlockSelect
//
// y[row] = sum_c bf16(w[row*cols + c]) * x[c], fp32 activations, fp32 accumulation.
// One block per output row; each thread walks PAIRS of bf16 weights (one uint32) against one float2
// of activations. Block size is chosen by mmvf_block_size(cols) from the candidates 32..256 step 32.
// Cross-warp reduction: wave64 warps write per-warp partial sums to shared memory, thread 0 adds them.
//
// Theory (Bf16MmvfBlockSelect.lean):
//   blockSize: start (32, ceil(n/64)); for c = 64,96,...,256 adopt c when ceil(n/(2c)) is strictly smaller.
//   switchCases: [32, 64, 96, 128, 160, 192, 224, 256] — no default.
//   Host contract: n_in > 0, n_in even, n_in <= INT_MAX, 0 < n_out <= INT_MAX; x 8-byte aligned, w 4-byte, y 4-byte.
//   Pair p: lo16 = element 2p (low half), hi16 = element 2p+1 (high half), little-endian.
//   Cross-warp: BLOCK_SIZE/32 <= 8 warp sums fit the 32-entry partials array (reference 32-lane warps).
//   On wave64 hardware the warp count is BLOCK_SIZE/64, so shared memory is at most 4 entries.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {

// ---- mmvf_warp_sum: 64-lane butterfly reduction (wave64, Iluvatar BI-V100) ----
// Theory (Bf16MmvfBlockSelect): cross-warp step uses warp-level sums; on wave64 each warp
// is 64 lanes and the xor-butterfly with offsets 32,16,...,1 computes the sum across all lanes.
// For block sizes >= 64 all lanes of a full wave participate; for BS=32 (a partial wave)
// only lanes 0-31 are active, so the width-32 half-wave butterfly is used instead.
__device__ __forceinline__ float mmvf_warp_sum(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 64);
    return v;
}

// Half-wave (32-lane) reduction for block sizes that are not multiples of 64.
// Theory: for BS=32 or BS=96 etc. (BS % 64 != 0), the trailing partial wave
// uses __shfl_xor with width=32 so that lanes 0-31 reduce among themselves.
__device__ __forceinline__ float mmvf_halfwave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

// ---- mmvf_block_size: optimal block size selection ----
// Theory (Bf16MmvfBlockSelect.blockSize):
//   iters(n, c) = ceil(n / (2*c)) — per-thread pair iterations.
//   Start: (best=32, best_iters=ceil(n/64)).
//   For c in [64, 96, 128, 160, 192, 224, 256]:
//     if iters(n, c) < best_iters then (best, best_iters) = (c, iters(n, c)).
//   Ties keep the smaller block (strict < means first wins).
//   Result is always in switchCases = {32, 64, 96, 128, 160, 192, 224, 256}.
//   blockSize_examples: blockSize(2560)=256, blockSize(640)=160, blockSize(64)=32.
int mmvf_block_size(long long n) {
    // iters(n, c) = (n + 2*c - 1) / (2*c)
    int best = 32;
    long long best_iters = (n + 63) / 64;  // iters(n, 32)
    // candidates: 64, 96, 128, 160, 192, 224, 256
    for (int c = 64; c <= 256; c += 32) {
        long long it = (n + 2 * (long long)c - 1) / (2 * (long long)c);
        if (it < best_iters) {
            best = c;
            best_iters = it;
        }
    }
    return best;
}

// ---- bf16_f32_mmvf_kernel: one block per row, pair-based accumulation ----
// Theory: pair p covers elements 2p (lo16 = wd % 65536) and 2p+1 (hi16 = wd / 65536 % 65536).
// The kernel reads weights as uint32 (two packed bf16) and activations as float2 (two fp32).
// Wave64: shared memory for cross-warp reduction holds BS/64 partial sums.
// The template parameter BS is the block size (number of threads).
template <int BS>
__global__ void bf16_f32_mmvf_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    long long cols)
{
    // Shared memory for cross-warp partial sums.
    // BS/64 full warps on wave64 + 1 if there's a partial tail (BS%64==32).
    // At most 256/64 + 1 = 5 entries, but BS=256 has no tail so max is 4.
    __shared__ float partials[BS / 64 + (BS % 64 > 0 ? 1 : 0)];

    const long long row = (long long)blockIdx.x;
    const uint32_t* row_w = (const uint32_t*)(w + row * cols);
    const long long n_pairs = cols / 2;

    float acc = 0.0f;

    // Each thread iterates over pairs with stride BS.
    // Pair p: weight word row_w[p] packs bf16 elements 2p (low) and 2p+1 (high).
    // Activation pair: x[2p] and x[2p+1], read as float2 from (const float2*)(x + 2p).
    for (long long p = (long long)threadIdx.x; p < n_pairs; p += BS) {
        uint32_t wd = row_w[p];
        // lo16: element 2p — low 16 bits of wd (bf16 pattern)
        uint16_t lo_bits = (uint16_t)(wd & 0xFFFFu);
        // hi16: element 2p+1 — high 16 bits of wd (bf16 pattern)
        uint16_t hi_bits = (uint16_t)(wd >> 16);
        // Convert bf16 to fp32: shift left by 16 and reinterpret.
        uint32_t lo32 = (uint32_t)lo_bits << 16;
        uint32_t hi32 = (uint32_t)hi_bits << 16;
        float wlo, whi;
        memcpy(&wlo, &lo32, 4);
        memcpy(&whi, &hi32, 4);
        // Activation pair: x read as float2 for 8-byte aligned access (theory: alignOk x%8==0).
        const float2* xp = (const float2*)(x + 2 * p);
        float2 xv = *xp;
        acc += wlo * xv.x + whi * xv.y;
    }

    // Handle the odd trailing element if cols is odd (theory: argsOk requires n_in even, so this
    // should not fire, but we guard anyway for robustness).
    if (cols % 2 != 0 && threadIdx.x == 0) {
        long long last = cols - 1;
        uint16_t wb = w[row * cols + last];
        uint32_t wb32 = (uint32_t)wb << 16;
        float wf;
        memcpy(&wf, &wb32, 4);
        acc += wf * x[last];
    }

    // Cross-warp reduction.
    // On wave64 hardware: full warps have 64 lanes, partial warps (BS % 64 != 0) use the
    // trailing threads. Full warps use mmvf_warp_sum (width=64); a partial warp at the end
    // uses mmvf_halfwave_sum (width=32) since BS is always a multiple of 32.
    //
    // Warp assignment: warp_id = threadIdx.x / 64, lane_id = threadIdx.x % 64.
    // Number of full warps: BS / 64. Partial tail: BS % 64 threads (0 or 32).
    constexpr int FULL_WARPS = BS / 64;
    constexpr int TAIL = BS % 64;  // 0 or 32 (since BS is a multiple of 32)
    // Total slots in partials: FULL_WARPS + (TAIL > 0 ? 1 : 0)
    constexpr int N_SLOTS = FULL_WARPS + (TAIL > 0 ? 1 : 0);

    int warp_id = threadIdx.x / 64;
    int lane_id = threadIdx.x % 64;

    if (FULL_WARPS > 0 && warp_id < FULL_WARPS) {
        // Full 64-lane warp: use wave64 butterfly.
        acc = mmvf_warp_sum(acc);
        if (lane_id == 0) partials[warp_id] = acc;
    } else if (TAIL > 0) {
        // Partial warp (last 32 threads): use 32-lane butterfly.
        acc = mmvf_halfwave_sum(acc);
        int local_lane = threadIdx.x % 32;
        if (local_lane == 0) partials[FULL_WARPS] = acc;
    }
    __syncthreads();

    // Thread 0 sums all partial slots.
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int k = 0; k < N_SLOTS; ++k)
            total += partials[k];
        y[row] = total;
    }
}

}  // anonymous namespace

// ---- REF_MMVF_CASE: dispatch macro for the launch switch ----
// Theory (Bf16MmvfBlockSelect.switchCases): [32, 64, 96, 128, 160, 192, 224, 256].
// Each case launches bf16_f32_mmvf_kernel<BS> with one block per row.
#define REF_MMVF_CASE(BS) \
    case BS: bf16_f32_mmvf_kernel<BS><<<(unsigned)rows, BS, 0, s>>>(w, x, y, cols); break;

// ---- bf16_gemv_fp32_mmvf: host launcher with argument validation ----
// Theory (Bf16MmvfBlockSelect.argsOk):
//   n_in > 0, n_in % 2 == 0, n_in <= INT_MAX, 0 < n_out <= INT_MAX.
// Theory (Bf16MmvfBlockSelect.alignOk):
//   x != null (8-byte aligned for float2), w != null (4-byte aligned), y != null (4-byte aligned).
// Violations return cudaErrorInvalidValue (the reference throws invalid_argument).
cudaError_t bf16_gemv_fp32_mmvf(const uint16_t* w, const float* x, float* y,
                                long long rows, long long cols, cudaStream_t s) {
    // Null pointer checks.
    if (!w || !x || !y) return cudaErrorInvalidValue;
    // Size checks: n_in > 0, n_in even, n_in <= INT_MAX, 0 < n_out <= INT_MAX.
    if (cols <= 0 || cols % 2 != 0 || cols > 2147483647LL) return cudaErrorInvalidValue;
    if (rows <= 0 || rows > 2147483647LL) return cudaErrorInvalidValue;
    // Alignment checks: x as float2 needs 8-byte alignment, w and y need 4-byte alignment.
    if (((uintptr_t)x & 7) != 0) return cudaErrorInvalidValue;
    if (((uintptr_t)w & 3) != 0) return cudaErrorInvalidValue;
    if (((uintptr_t)y & 3) != 0) return cudaErrorInvalidValue;

    int bs = mmvf_block_size(cols);
    switch (bs) {
        REF_MMVF_CASE(32)
        REF_MMVF_CASE(64)
        REF_MMVF_CASE(96)
        REF_MMVF_CASE(128)
        REF_MMVF_CASE(160)
        REF_MMVF_CASE(192)
        REF_MMVF_CASE(224)
        REF_MMVF_CASE(256)
        // No default: theory proves blockSize always lands on a switchCase.
    }
    return cudaGetLastError();
}

#undef REF_MMVF_CASE

}  // namespace kg
}  // namespace baloon


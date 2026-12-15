// qsa_select.cu - batched block scoring and radix-select top-k over pooled indexer blocks for BI-V100.
// Block b < n_bid has weight 4; the tail block n_bid has weight n_kv - 4*n_bid. The radix select fixes the 32-bit
// threshold key 8 bits at a time with weighted histograms; selected cell ids are b*4 + c ascending, ties broken
// by lowest index. Constants match the header (qsa_block_select.hpp): IDX_DIM = 128, SCORE_WARPS = 8.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "baloon/qsa_native_kernels.hpp"
#include "baloon/qsa_block_select.hpp"
#include "qsa_select_impl.cuh"

namespace baloon {
namespace qsa_native {
namespace {

constexpr int IDX_DIM    = 128;   // indexer key width
constexpr int SCORE_WARPS = 8;    // warps per score-kernel block (one pooled block per warp)
using TOPK_T = uint32_t;         // order-key type for the radix select

constexpr int R          = 4;
constexpr int WARP_SIZE  = 64;    // BI-V100
constexpr int RADIX_BITS = 8;
constexpr int RADIX_BINS = 256;
constexpr int RADIX_PASSES = 4;
constexpr int TOPK_THREADS = 256;

// Monotone 32-bit order key: negatives complement, non-negatives lift above them, NaN -> 0.
__device__ __forceinline__ TOPK_T order_key(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    // NaN check: exponent all-ones and mantissa non-zero
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Host-side order key for validation.
static inline TOPK_T host_order_key(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// =========================================================================
// block_scores_kernel: per-block dot-product scoring (relu of per-head dots)
// Grid: ceil(max_blocks / SCORE_WARPS) x nq; block: SCORE_WARPS * WARP_SIZE threads.
// Each warp scores one pooled block row with 4 query heads: score = sum_h hw[h] * relu(dot(iq[h], pooled[row])).
// =========================================================================
__global__ void __launch_bounds__(SCORE_WARPS * WARP_SIZE)
block_scores_kernel(const float* __restrict__ pooled, const float* __restrict__ iq,
                    const float* __restrict__ hw, const float* __restrict__ bias,
                    float* __restrict__ scores, int n_kv, int rows) {
    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int n_bid = n_kv / R;
    const int tail  = n_kv - n_bid * R;
    const int nb    = n_bid + (tail > 0 ? 1 : 0);
    const int row   = blockIdx.x * SCORE_WARPS + warp;
    if (row >= nb) return;

    // Dot product: each lane accumulates partial sums over IDX_DIM for 4 heads.
    float hdot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int d = lane; d < IDX_DIM; d += WARP_SIZE) {
        float pv = pooled[(size_t)row * IDX_DIM + d];
        for (int h = 0; h < 4; ++h)
            hdot[h] += pv * iq[h * IDX_DIM + d];
    }
    // Warp reduction via xor shuffle.
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        for (int h = 0; h < 4; ++h)
            hdot[h] += __shfl_xor_sync(0xFFFFFFFFu, hdot[h], offset);

    if (lane == 0) {
        float s = 0.f;
        for (int h = 0; h < 4; ++h)
            s += hw[h] * fmaxf(hdot[h], 0.f);
        if (bias) s += bias[row];
        // Tail bias: incomplete tail block gets +1e9 so newest cells are always selected.
        if (row == n_bid && tail > 0) s += 1.0e9f;
        scores[row] = s;
    }
}

// =========================================================================
// block_topk_kernel: exact radix-select top-k over block scores.
// Single block of TOPK_THREADS threads. Four passes of 8 bits each find the threshold key,
// then a final pass emits cell ids in ascending order.
// =========================================================================
__global__ void __launch_bounds__(TOPK_THREADS)
block_topk_kernel(const float* __restrict__ scores, int n_kv, int width,
                  int32_t* __restrict__ out_ids, int32_t* __restrict__ n_out) {
    __shared__ uint32_t hist[RADIX_BINS];
    __shared__ uint32_t s_threshold;
    __shared__ uint32_t s_above;

    const int tid = threadIdx.x;
    const int n_bid = n_kv / R;
    const int tail  = n_kv - n_bid * R;
    const int nb    = n_bid + (tail > 0 ? 1 : 0);

    // Identity early exit: when n_kv <= width, every cell is selected.
    if (n_kv <= width) {
        for (int i = tid; i < n_kv; i += TOPK_THREADS)
            out_ids[i] = i;
        for (int i = n_kv + tid; i < width; i += TOPK_THREADS)
            out_ids[i] = -1;
        if (tid == 0) *n_out = n_kv;
        return;
    }

    // Compute order keys and weights for each block.
    // Per-thread range of blocks.
    const int per = (nb + TOPK_THREADS - 1) / TOPK_THREADS;
    const int b0  = tid * per;
    const int b1  = (b0 + per < nb) ? b0 + per : nb;

    // Radix descent: 4 passes of 8 bits (MSB first).
    uint32_t prefix = 0, above = 0;
    for (int pass = 0; pass < RADIX_PASSES; ++pass) {
        // Clear histogram.
        for (int i = tid; i < RADIX_BINS; i += TOPK_THREADS) hist[i] = 0;
        __syncthreads();

        const int shift = 32 - 8 * (pass + 1);     // bits already fixed after this pass
        const int digit_shift = 24 - 8 * pass;      // shift to extract this pass's digit
        for (int b = b0; b < b1; ++b) {
            TOPK_T key = order_key(scores[b]);
            bool match = (pass == 0) || ((key >> (32 - 8 * pass)) == prefix);
            if (match) {
                uint32_t d = (key >> digit_shift) & 0xFFu;
                uint32_t w = (b < n_bid) ? (uint32_t)R : (uint32_t)tail;
                atomicAdd(&hist[d], w);
            }
        }
        __syncthreads();

        // Find the digit: scan from the top.
        if (tid == 0) {
            uint32_t cum = above;
            uint32_t chosen = 0;
            for (int d = 255; d >= 0; --d) {
                if (cum + hist[d] >= (uint32_t)width) { chosen = (uint32_t)d; break; }
                cum += hist[d];
            }
            s_above = cum;
            s_threshold = (pass == 0) ? chosen : ((prefix << 8) | chosen);
        }
        __syncthreads();
        prefix = s_threshold;
        above  = s_above;
        __syncthreads();
    }

    // Final threshold and eq budget.
    const TOPK_T thr = prefix;
    uint32_t eq_budget = (uint32_t)width - above;

    // Single ascending pass: emit above AND equal cells per block in block-index order.
    __shared__ int32_t s_pos;
    __shared__ int32_t s_eq_used;
    if (tid == 0) { s_pos = 0; s_eq_used = 0; }
    __syncthreads();

    for (int b = 0; b < nb; ++b) {
        uint32_t w = (b < n_bid) ? (uint32_t)R : (uint32_t)tail;
        TOPK_T key = order_key(scores[b]);
        if (tid == 0) {
            if (key > thr) {
                int base = atomicAdd(&s_pos, (int)w);
                for (uint32_t c = 0; c < w; ++c)
                    out_ids[base + c] = (int32_t)(b * R + c);
            } else if (key == thr) {
                for (uint32_t c = 0; c < w; ++c) {
                    int used = atomicAdd(&s_eq_used, 1);
                    if (used < (int)eq_budget) {
                        int pos = atomicAdd(&s_pos, 1);
                        out_ids[pos] = (int32_t)(b * R + c);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Pad remaining slots with -1.
    int total = s_pos;
    for (int i = total + tid; i < width; i += TOPK_THREADS)
        out_ids[i] = -1;
    if (tid == 0) *n_out = total;
}

}  // namespace

// =========================================================================
// Host wrappers
// =========================================================================
cudaError_t qsa_block_scores(const float* pooled, const float* iq, const float* hw, const float* bias,
                             float* scores, int n_kv, int rows, cudaStream_t stream) {
    if (!pooled || !iq || !hw || !scores || n_kv < 1 || rows < 1) return cudaErrorInvalidValue;
    const int n_bid = n_kv / R;
    const int tail  = n_kv - n_bid * R;
    const int nb    = n_bid + (tail > 0 ? 1 : 0);
    if (rows < nb) return cudaErrorInvalidValue;
    const unsigned grid = (unsigned)((nb + SCORE_WARPS - 1) / SCORE_WARPS);
    block_scores_kernel<<<grid, SCORE_WARPS * WARP_SIZE, 0, stream>>>(pooled, iq, hw, bias, scores, n_kv, rows);
    return cudaGetLastError();
}

cudaError_t qsa_block_topk(const float* scores, int n_kv, int width, int32_t* out_ids, int32_t* n_out,
                           cudaStream_t stream) {
    if (!scores || !out_ids || !n_out || n_kv < 1 || width < 1) return cudaErrorInvalidValue;
    block_topk_kernel<<<1, TOPK_THREADS, 0, stream>>>(scores, n_kv, width, out_ids, n_out);
    return cudaGetLastError();
}

// =========================================================================
// Indexer key append kernel (moved here so the file is in the port map)
// =========================================================================
namespace {

constexpr int IDX_D       = 128;
constexpr int IDX_ROT     = 64;
constexpr int IDX_THREADS = 256;
constexpr float kEpsDefault = 1e-5f;

static bool g_indexer_enabled = true;

__device__ __forceinline__ float f16_round(float v) {
    return __half2float(__float2half(v));
}

__global__ void __launch_bounds__(IDX_THREADS)
indexer_append_kernel(const float* __restrict__ key, float* __restrict__ tail,
                      float* __restrict__ pooled, float* __restrict__ dead,
                      int pos, int max_cells, long long pos_base, float freq_step, float eps) {
    const int d = threadIdx.x;
    if (d >= IDX_D) return;
    if (pos < 0 || pos >= max_cells) return;

    const int slot = pos % R;
    const int b    = pos / R;
    const float raw = key[d];

    if (slot < R - 1) {
        tail[slot * IDX_D + d] = f16_round(raw);
        if (pos == 0) {
            float rounded = f16_round(raw);
            float sq = rounded * rounded;
            for (int offset = 32; offset > 0; offset >>= 1)
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
            __shared__ float warp_sq[4];
            int wid = d / 64;
            if (d % 64 == 0) warp_sq[wid] = sq;
            __syncthreads();
            float total_sq = warp_sq[0] + warp_sq[1];
            float rms = sqrtf(total_sq / IDX_D + eps);
            float normed = rounded / rms;
            pooled[d] = normed;
            dead[d]   = normed;
        }
        return;
    }

    __shared__ float s_pool[IDX_D];
    __shared__ float warp_sq2[4];

    float t0 = tail[0 * IDX_D + d];
    float t1 = tail[1 * IDX_D + d];
    float t2 = tail[2 * IDX_D + d];
    float t3 = f16_round(raw);
    float mean = (t0 + t1 + t2 + t3) * 0.25f;

    float sq = mean * mean;
    for (int offset = 32; offset > 0; offset >>= 1)
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    int wid = d / 64;
    if (d % 64 == 0) warp_sq2[wid] = sq;
    __syncthreads();
    float total_sq = warp_sq2[0] + warp_sq2[1];
    float rms = sqrtf(total_sq / IDX_D + eps);
    float normed = mean / rms;
    s_pool[d] = normed;
    __syncthreads();

    float result = normed;
    if (d < IDX_ROT) {
        long long rp = pos_base + (long long)R * b;
        int pair_idx = d % 32;
        float theta = (float)rp * powf(freq_step, -(float)pair_idx / 32.0f);
        float cos_t = cosf(theta);
        float sin_t = sinf(theta);
        if (d < 32) {
            float partner = s_pool[d + 32];
            result = normed * cos_t - partner * sin_t;
        } else {
            float partner = s_pool[d - 32];
            result = partner * sin_t + normed * cos_t;
        }
    }

    pooled[(size_t)b * IDX_D + d] = result;
    pooled[(size_t)(b + 1) * IDX_D + d] = result;
}

}  // namespace

bool native_qsa_indexer_enabled() { return g_indexer_enabled; }
void native_qsa_indexer_set_enabled(bool on) { g_indexer_enabled = on; }

cudaError_t native_qsa_indexer_append(const IndexerArgs& a, cudaStream_t stream) {
    if (!a.key || !a.tail || !a.pooled || !a.dead) return cudaErrorInvalidValue;
    if (a.pos < 0 || a.pos >= a.max_cells) return cudaErrorInvalidValue;
    if (a.max_cells < 1) return cudaErrorInvalidValue;
    if (a.pos_base % R != 0) return cudaErrorInvalidValue;
    if (a.pos_base + a.max_cells > 2147483647LL) return cudaErrorInvalidValue;
    indexer_append_kernel<<<1, IDX_THREADS, 0, stream>>>(
        a.key, a.tail, a.pooled, a.dead, a.pos, a.max_cells, a.pos_base, a.freq_step, a.eps > 0 ? a.eps : kEpsDefault);
    return cudaGetLastError();
}

}  // namespace qsa_native
}  // namespace baloon


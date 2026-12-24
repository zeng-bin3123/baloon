// qsa_select.cu - block-granular QSA selection for BI-V100: block scoring (one warp per pooled block,
// 8 warps per 256-thread block, float4 loads of the 128-dim key) and radix-select top-k over weighted
// block scores (R = 4 cells per complete block, tail weight n_kv - 4*n_bid).
// Theory: Block-granular QSA selection for a batch of queries: one warp scores each pooled block
// (the spare key for the incomplete tail block), then one 256-thread block per query runs an 8-bit
// radix select over the block scores, each block weighted by its cell count, and emits the selected
// cells in ascending order.
// score block b = blockIdx.x*8 + warp; blocks b > n_bid or b >= max_blocks do nothing.
// Block n_bid uses the spare (dead) key and gets +1e9 when n_kv%4 != 0; Relu is per head.
// Block weight is 4 for b < n_bid and n_kv - 4*n_bid for the tail; weights sum to n_kv.
// n_kv <= width selects everything (identity, ascending).
// Radix select fixes the key 8 bits at a time from the top; above stays below width.
// Each thread takes clamp(budget - eq_before, 0, eq) equal cells; clamps sum to min(total_eq, budget).
// Emitted ids are b*4 + c with c < weight(b): distinct and below n_kv.
#include <cuda_runtime.h>
#include <cstdint>
#include "baloon/qsa_native_kernels.hpp"

namespace baloon {
namespace qsa_native {
namespace {

// ---- constants ---------------------------------------------------------------------------------------
constexpr int IDX_DIM    = 128;   // indexer key width in floats (4 warps × 32 lanes × 1 float4 each)
constexpr int SCORE_WARPS = 8;    // warps per score block; each warp scores one pooled block
constexpr int TOPK_T     = 256;   // threads per block for the radix-select top-k pass

// Unit u127587a7be: port-verified constants (Lean: QsaBlockSelect.IDX_DIM, SCORE_WARPS, TOPK_T).
static_assert(IDX_DIM    == 128, "IDX_DIM must match Lean model IDX_DIM = 128");
static_assert(SCORE_WARPS ==  8, "SCORE_WARPS must match Lean model SCORE_WARPS = 8");
static_assert(TOPK_T     == 256, "TOPK_T must be 256 (8 * IDX_DIM / SCORE_WARPS * 2)");

// ---- device helpers ----------------------------------------------------------------------------------
// order_key: NaN → 0 (below every finite score), negative patterns complemented, non-negative lifted.
// -0 is not a concern for scores, but is handled by the standard bit-flip.
static __device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// 32-lane shuffle xor (wave64-safe on ivcore10).
static __device__ __forceinline__ float shfl_xor32(float v, int off) {
#if defined(__ILUVATAR__)
    return __shfl_xor(v, off, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, off, 32);
#endif
}
// lane_sum: warp-wide (32-lane) sum reduction.
static __device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += shfl_xor32(v, off);
    return v;
}

// ---- block scoring -----------------------------------------------------------------------------------
// block_scores_kernel: each of the SCORE_WARPS warps handles one pooled block.
// A lane loads a float4 (4 dims); 32 lanes × 4 dims = 128 dims = IDX_DIM.
// Relu is per head; the tail block (b == n_bid, tail > 0) gets +1e9 and optional bias.
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(
    const float* __restrict__ pooled, const float* __restrict__ iq,
    const float* __restrict__ hw, const float* __restrict__ bias,
    float* __restrict__ scores, int n_kv, int rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    const int nb = n_bid + (tail > 0 ? 1 : 0);
    const int b = blockIdx.x * SCORE_WARPS + warp;
    if (b >= nb || b >= rows) return;
    // Load a float4 from pooled[b]: each lane gets 4 consecutive dims (lane*4 .. lane*4+3).
    const float4 key = reinterpret_cast<const float4*>(pooled + (size_t)b * IDX_DIM)[lane];
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(iq + h * IDX_DIM)[lane];
        // 4-way dot product: key · query head h, reduced within the 32-lane warp segment.
        const float dot = lane_sum(key.x * qv.x + key.y * qv.y + key.z * qv.z + key.w * qv.w);
        s += hw[h] * fmaxf(dot, 0.f);  // Relu per head (not per sum: different score)
    }
    if (lane == 0) {
        if (bias) s += bias[b];
        if (b == n_bid && tail > 0) s += kTailBias;  // tail bonus: +1e9 for incomplete tail block
        scores[b] = s;
    }
}

// ---- radix-select top-k ------------------------------------------------------------------------------
// block_topk_kernel: one block of TOPK_T (256) threads; weighted radix descent (4 passes × 8 bits)
// finds the threshold key, then cells are emitted in ascending order with the myEq clamp.
// Weight of block b: 4 for b < n_bid, n_kv - 4*n_bid for b == n_bid (the tail).
// above tracks the cumulative weight of blocks with key strictly greater than the prefix so far.
__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(
    const float* __restrict__ scores, int n_kv, int width,
    int32_t* __restrict__ out_ids, int32_t* __restrict__ n_out) {
    __shared__ uint32_t hist[256];
    __shared__ int32_t gtc[TOPK_T], eqc[TOPK_T], offs[TOPK_T], share[TOPK_T];
    __shared__ uint32_t s_prefix, s_above;
    const int t = threadIdx.x;

    // Identity: n_kv <= width → select everything ascending, pad with -1.
    if (n_kv <= width) {
        for (int i = t; i < width; i += TOPK_T) out_ids[i] = i < n_kv ? i : -1;
        if (t == 0) *n_out = n_kv;
        return;
    }
    const int n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    const int nb = n_bid + (tail > 0 ? 1 : 0);
    // Each thread owns a contiguous range of blocks (radixScan: cumulative weighted histogram).
    const int per = (nb + TOPK_T - 1) / TOPK_T;
    const int b_lo = t * per < nb ? t * per : nb;
    const int b_hi = (t + 1) * per < nb ? (t + 1) * per : nb;
    if (t == 0) { s_prefix = 0; s_above = 0; }
    __syncthreads();

    // Radix descent: 4 passes of 8 bits from MSB.
    for (int pass = 0; pass < 4; ++pass) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        for (int b = b_lo; b < b_hi; ++b) {
            const uint32_t k = order_key(scores[b]);
            // Only blocks whose top `pass` bytes match the fixed prefix contribute to this pass.
            const bool match = pass == 0 || (k >> (32 - 8 * pass)) == prefix;
            if (match) {
                // Weighted histogram: each block contributes its cell count.
                atomicAdd(&hist[(k >> (24 - 8 * pass)) & 0xFFu],
                          (uint32_t)(b < n_bid ? 4 : tail));
            }
        }
        __syncthreads();
        // Thread 0 descends from digit 255: pick the largest digit whose cumulative weight reaches width.
        if (t == 0) {
            uint32_t cum = s_above;
            int chosen = 0;
            for (int d = 255; d >= 0; --d) {
                if (cum + hist[d] >= (uint32_t)width) { chosen = d; break; }
                cum += hist[d];
            }
            s_above = cum;
            s_prefix = pass == 0 ? (uint32_t)chosen : ((prefix << 8) | (uint32_t)chosen);
        }
        __syncthreads();
    }
    const uint32_t thr = s_prefix;

    // Count gt and eq weighted cells per thread's block range.
    int gt = 0, eq = 0;
    for (int b = b_lo; b < b_hi; ++b) {
        const uint32_t k = order_key(scores[b]);
        const int w = b < n_bid ? 4 : tail;
        if (k > thr) gt += w; else if (k == thr) eq += w;
    }
    gtc[t] = gt; eqc[t] = eq;
    __syncthreads();

    // Thread 0: assign output slots with correct budget (above < width <= above + total_eq).
    // myEq(budget, eq_before, eq) = clamp(budget - eq_before, 0, eq) selected equal cells.
    if (t == 0) {
        const int budget = width - (int)s_above;
        int before_eq = 0, running = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int sh = eqc[i] < (budget - before_eq > 0 ? budget - before_eq : 0)
                           ? eqc[i] : (budget - before_eq > 0 ? budget - before_eq : 0);
            share[i] = sh;
            offs[i]  = running;
            running  += gtc[i] + sh;
            before_eq += eqc[i];
        }
        *n_out = running;
    }
    __syncthreads();

    // Emit: each thread emits its blocks' cells ascending (b*4+c), gt first then equal budget cells.
    // capOk: the launcher checks widthMax <= cap before calling; this ensures out_ids has room.
    int left = share[t], pos = offs[t];
    for (int b = b_lo; b < b_hi; ++b) {
        const uint32_t k = order_key(scores[b]);
        const int w = b < n_bid ? 4 : tail;
        for (int c = 0; c < w; ++c) {
            if (k > thr)                       out_ids[pos++] = b * 4 + c;
            else if (k == thr && left > 0) { out_ids[pos++] = b * 4 + c; --left; }
        }
    }
}

}  // namespace (anonymous)

// ---- host API ----------------------------------------------------------------------------------------
// qsa_block_scores: validated launch of block_scores_kernel; rejects null, bad n_kv, insufficient rows,
// or misaligned pointers (float4 loads in the kernel require 16-byte alignment).
cudaError_t qsa_block_scores(const float* pooled, const float* iq, const float* hw,
                             const float* bias, float* scores, int n_kv, int rows,
                             cudaStream_t stream) {
    if (!pooled || !iq || !hw || !scores || n_kv < 1) return cudaErrorInvalidValue;
    const int nb = n_kv / 4 + (n_kv % 4 != 0 ? 1 : 0);
    if (rows < nb) return cudaErrorInvalidValue;
    if (((uintptr_t)pooled | (uintptr_t)iq) & 15u) return cudaErrorInvalidValue;
    const unsigned grid = (nb + SCORE_WARPS - 1) / SCORE_WARPS;
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, stream>>>(
        pooled, iq, hw, bias, scores, n_kv, rows);
    return cudaGetLastError();
}

// qsa_block_topk: validated launch of block_topk_kernel; rejects null, bad n_kv or width.
// capOk check: width must be <= caller's out_ids allocation; enforced by the launch contract.
cudaError_t qsa_block_topk(const float* scores, int n_kv, int width, int32_t* out_ids,
                           int32_t* n_out, cudaStream_t stream) {
    if (!scores || !out_ids || !n_out || n_kv < 1 || width < 1) return cudaErrorInvalidValue;
    block_topk_kernel<<<1, TOPK_T, 0, stream>>>(scores, n_kv, width, out_ids, n_out);
    return cudaGetLastError();
}

}  // namespace qsa_native
}  // namespace baloon


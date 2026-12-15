// qsa_select_impl.cuh - device-side helpers for the QSA block select and indexer kernels.
// Included by qsa_select.cu; not a standalone compilation unit.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace baloon {
namespace qsa_native {
namespace impl {

// Monotone 32-bit order key on the device: negatives complement, non-negatives lift.
__device__ __forceinline__ uint32_t device_order_key(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block weight: 4 for full blocks, remainder for the tail.
__device__ __forceinline__ uint32_t device_block_weight(int n_kv, int n_bid, int b) {
    return (b < n_bid) ? 4u : (uint32_t)(n_kv - n_bid * 4);
}

// Number of blocks (including tail if non-empty).
__device__ __forceinline__ int device_num_blocks(int n_kv) {
    int n_bid = n_kv / 4;
    int tail = n_kv - n_bid * 4;
    return n_bid + (tail > 0 ? 1 : 0);
}

// Indexer: tail slot = pos & 3.
__device__ __forceinline__ int idx_tail_slot(int pos) { return pos & 3; }

// Indexer: block index = pos >> 2.
__device__ __forceinline__ int idx_block(int pos) { return pos >> 2; }

// Indexer: block completion check.
__device__ __forceinline__ bool idx_completes(int pos) { return (pos & 3) == 3; }

// Warp-level sum reduction for 64-wide warps (BI-V100).
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 32; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    return val;
}

}  // namespace impl
}  // namespace qsa_native
}  // namespace baloon


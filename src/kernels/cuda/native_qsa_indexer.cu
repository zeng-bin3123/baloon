// native_qsa_indexer.cu - indexer helpers for the QSA key append.
// The indexer_append_kernel and host wrappers (native_qsa_indexer_append etc.) live in qsa_select.cu;
// this file provides device-side slot/block helpers used by the indexer kernel.
#include <cuda_runtime.h>
#include "baloon/qsa_native_kernels.hpp"
#include "baloon/native_qsa_indexer_append.hpp"

namespace baloon {
namespace qsa_native {
namespace qsa_indexer_helpers {

// Device-side tail slot computation: pos % 4.
__device__ __forceinline__ int tail_slot(int pos) { return pos & 3; }

// Device-side block index: pos / 4.
__device__ __forceinline__ int block_idx(int pos) { return pos >> 2; }

// Device-side check: does this position complete a block?
__device__ __forceinline__ bool completes_block(int pos) { return (pos & 3) == 3; }

// Device-side pooled row count from max_cells.
__device__ __forceinline__ int pooled_row_count(int max_cells) { return (max_cells >> 2) + 1; }

// Device-side tail address: slot * 128 + d.
__device__ __forceinline__ int tail_addr(int slot, int d) { return slot * 128 + d; }

}  // namespace qsa_indexer_helpers
}  // namespace qsa_native
}  // namespace baloon

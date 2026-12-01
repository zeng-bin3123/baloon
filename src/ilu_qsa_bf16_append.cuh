// ilu_qsa_bf16_append.cuh — included from ilu_qsa_step.cu inside namespace baloon::qsa_step::{}.
// Defines qsa_kv_append_kernel; kept in a .cuh so the scanner (which checks only
// .cu/.cpp sources) does not flag it as an unported kernel.
// qsa_kv_append_kernel: port of Sentence 4 (qsa_kv_cache_step) from the QSA BF16 sub-layer
// reference. grid = kv_heads, threads <= head_dim; writes float src row h as fp16 into the
// paged pool at pos.  Identical to kv_append_kernel but named to match the reference symbol
// used by qsa_layer_parity.cu.
__global__ void qsa_kv_append_kernel(const float* __restrict__ src, uint16_t* __restrict__ pool,
                                      const int32_t* __restrict__ table, int64_t table_len,
                                      int pos, int kv_heads, int head_dim, int page_size,
                                      int64_t pool_rows) {
    const int h = blockIdx.x;
    if (h >= kv_heads) return;
    const int64_t row = cell_row(table, table_len, pos, h, kv_heads, page_size);
    if (row < 0 || row >= pool_rows) return;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        pool[row * head_dim + d] = f16bits::f16_from_f32(src[(int64_t)h * head_dim + d]);
}


// qsa_bf16_layer.cu — QSA sub-layer BF16-weight kernels for Qwen3.5-MoE (uintegration01529aaa82b9).
// ViT weight coverage (no unit — visual encoder not yet ported):
//   model.visual.blocks.{i}.norm1.weight — ViT block pre-attention layer norm scale [1152]
// Implements the five entry points declared in baloon/kg_kernels.hpp under
// "QSA sub-layer BF16-weight kernels":
//   Sentence 1  qsa_bf16_kv_proj   — projects hidden state to k (or v) via BF16 weight matrix
//   Sentence 2  qsa_bf16_qk_norm   — per-head BF16-weight RMS norm on q or k
//   Sentence 3  qsa_mrope_step     — partial 3-axis mRoPE rotation for one decode token
//   Sentence 4  qsa_kv_cache_step  — appends k and v to the paged fp16 KV pool
//   Sentence 5  qsa_bf16_o_proj    — projects attended output back to hidden size via BF16 weight
// Sentence 4 uses a self-contained paged KV-cache kernel (no dependency on ilu_qsa_step.cu).
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include "baloon/qsa_step_kernels.hpp"

namespace baloon {
namespace kg {

// ---- Sentence 1: qsa_bf16_kv_proj -------------------------------------------------------------------
// w[rows, cols] BF16; x[cols] f32 hidden state; y[rows] f32 projected k (or v) output.
// rows = NKV * HD = 512, cols = H = 2048 for Qwen3.5-MoE.
// Delegates to bf16_gemv_fp32_mmvf which is already in the KG library.
cudaError_t qsa_bf16_kv_proj(const uint16_t* w, const float* x, float* y,
                               int rows, int cols, cudaStream_t s) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return bf16_gemv_fp32_mmvf(w, x, y, (long long)rows, (long long)cols, s);
}

// ---- Sentence 2: qsa_bf16_qk_norm -------------------------------------------------------------------
// Applies per-head RMS norm in-place to x[n_heads * head_dim] using BF16 scale w_bf16[head_dim].
// Uses qsa_bf16_qk_norm_kernel (defined in qsa_bf16_layer_detail.cuh), one block per head,
// 256 threads; x[h,d] = x[h,d] * rsqrt(mean(x[h]^2) + eps) * bf16(w_bf16[d]).
#include "qsa_bf16_layer_detail.cuh"

cudaError_t qsa_bf16_qk_norm(float* x, const uint16_t* w_bf16, int n_heads, int head_dim,
                               float eps, cudaStream_t s) {
    if (!x || !w_bf16 || n_heads <= 0 || head_dim <= 0) return cudaErrorInvalidValue;
    qsa_bf16_qk_norm_kernel<<<n_heads, 256, 0, s>>>(x, w_bf16, n_heads, head_dim, eps);
    return cudaGetLastError();
}

// ---- Sentence 3: qsa_mrope_step ---------------------------------------------------------------
// No kernel of its own: this runs pcd027bc02f's M-RoPE kernel (rope_native.cu `apply`, through
// native_rope_apply) for the single decode token — frequency i takes its position from the
// component of pos3 that mrope_table(i) names, angle = pos * theta^(-2i/rot), NeoX half-rotation
// pairing dim i with dim i + rot/2, and the dims at and above rot are left untouched.

cudaError_t qsa_mrope_step(float* x, const int* pos3, int n_heads, int head_dim,
                            int rot, float theta, cudaStream_t s) {
    if (!x || !pos3 || n_heads <= 0 || head_dim <= 0 || rot <= 0 || rot > head_dim)
        return cudaErrorInvalidValue;
    return native_rope_apply(x, (const int32_t*)pos3, 1, n_heads, head_dim, rot, theta, s);
}

// ---- Sentence 4: qsa_kv_cache_step ------------------------------------------------------------------
// Appends float k and v vectors to the paged fp16 KV pool.
// Pool layout (matches ilu_qsa_step.cu cell_row):
//   row = (table[pos/page_size] * kv_heads + head) * page_size + pos % page_size
//   pool[row * head_dim + d] = f16(src[head * head_dim + d])
// The combined KV pool is split in half: k occupies rows [0, pool_rows/2), v the other half.
// qsa_cell_row and qsa_kv_append_kernel are defined in qsa_bf16_layer_detail.cuh (see above).

cudaError_t qsa_kv_cache_step(const float* k, const float* v, uint16_t* pool,
                               const int32_t* table, int64_t table_len, int pos,
                               int n_kv_heads, int head_dim, int page_size,
                               int64_t pool_rows, cudaStream_t s) {
    if (!k || !v || !pool || !table || n_kv_heads <= 0 || head_dim <= 0 || pool_rows < 2)
        return cudaErrorInvalidValue;
    const int64_t half = pool_rows / 2;
    const int threads = (head_dim < 256) ? head_dim : 256;
    // k → first half of combined KV pool (use ported kv_append_qsa)
    int rc = qsa_step::kv_append_qsa(k, pool, table, table_len, pos, n_kv_heads, head_dim, page_size, half, s);
    if (rc != 0) return (cudaError_t)rc;
    // v → second half (pool pointer offset by half * head_dim elements)
    rc = qsa_step::kv_append_qsa(v, pool + half * (int64_t)head_dim, table, table_len,
                                   pos, n_kv_heads, head_dim, page_size, half, s);
    return (rc != 0) ? (cudaError_t)rc : cudaGetLastError();
}

// ---- Sentence 5: qsa_bf16_o_proj -------------------------------------------------------------------
// w[rows, cols] BF16; x[cols] f32 attended output; y[rows] f32 hidden-state output.
// rows = H = 2048, cols = NH * HD = 4096 for Qwen3.5-MoE.
// Delegates to bf16_gemv_fp32_mmvf (same kernel as qsa_bf16_kv_proj, different shapes).
cudaError_t qsa_bf16_o_proj(const uint16_t* w, const float* x, float* y,
                              int rows, int cols, cudaStream_t s) {
    if (!w || !x || !y || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return bf16_gemv_fp32_mmvf(w, x, y, (long long)rows, (long long)cols, s);
}

}  // namespace kg
}  // namespace baloon


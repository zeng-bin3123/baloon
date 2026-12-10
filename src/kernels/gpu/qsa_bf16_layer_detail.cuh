// qsa_bf16_layer_detail.cuh — full-attention sub-layer step functions for layers i%4==3
// (uintegration01529aaa82b9).  Included from qsa_bf16_layer.cu and qsa_layer_parity.cu.
// It declares no kernel entry point of its own: every step calls a kernel another unit already
// ported (pcd027bc02f to_bf16_kernel + bf16_gemv_warp_kernel for q/k/v/o_proj, rms_norm / rope_neox, u02c65ed515 kv_append,
// u52d156705c attn_chunk_kernel+attn_merge_kernel via qsa_decode_attn_step, u02c65ed515 qsa_gate_apply_f32).
//
// Model geometry (Qwen3.5-MoE full_attention layers, config.json):
//   hidden_size=2048, num_attention_heads=16, head_dim=256,
//   num_key_value_heads=2, partial_rotary_factor=0.25 (rot=64),
//   rope_theta=1e7, rms_norm_eps=1e-6, attn_output_gate=true.

#include "baloon/qsa_layer_geometry.hpp"

#if !defined(BALOON_QSA_LAYER_GEOMETRY_ONLY)
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"
#include "baloon/qsa_step_kernels.hpp"
#include "baloon/decode_attn_kernels.hpp"

namespace baloon {
namespace kg {
namespace qsa_layer {

// Sub-layer constants derived from config.json.
static constexpr int kNKV    = 2;                       // num_key_value_heads
static constexpr int kKVDim  = kNKV * kHeadDim;         // 512
static constexpr int kRot    = 64;                       // partial_rotary_factor * head_dim
static constexpr float kTheta = 1e7f;                   // rope_theta
static constexpr float kEps   = 1e-6f;                  // rms_norm_eps
static constexpr float kScale = 1.0f / 16.0f;           // 1/sqrt(head_dim)
static constexpr int kG      = kHeads / kNKV;           // 8 (GQA ratio: query head h reads KV head h/kG)
// attn_chunk_kernel from u52d156705c has G=12 hard-wired (attn_kernels::kG=12).  For the two KV heads
// we zero-pad q to 12 heads per KV head: pad[kv * 12 + 0..7] = q[kv * 8 + 0..7], pad[kv*12+8..11]=0.
// Output uses the same padded layout; we copy back the kG=8 valid heads.
static constexpr int kAttnG  = baloon::attn_kernels::kG;        // 12 — the kernel's hard-wired group size
static_assert(kAttnG >= kG, "attention kernel group size must cover kG query heads");

#define BALOON_QL_TRY(expr) do { const cudaError_t e_ = (expr); if (e_ != cudaSuccess) return e_; } while (0)
#define BALOON_QL_RC(expr)  do { const int rc_ = (expr); if (rc_ != 0) return (cudaError_t)rc_; } while (0)

// Step 1: xb = bf16(x) (pcd027bc02f to_bf16_kernel via f32_to_bf16_bulk, round-to-nearest-even), then
// qfull = q_proj . xb (8192 f32) with pcd027bc02f bf16_gemv_warp_kernel (bf16_gemv, n_out >= 64 takes the warp
// schedule), then two strided device copies split it into q [16][256] and gate [16][256].
// xb [kHidden] bf16 is left filled for kv_proj, which reads the same activation.
inline cudaError_t q_gate_proj(const uint16_t* w_q, const float* x, uint16_t* xb, float* qfull, float* q, float* gate,
                               cudaStream_t s) {
    if (!w_q || !x || !xb || !qfull || !q || !gate) return cudaErrorInvalidValue;
    BALOON_QL_TRY(f32_to_bf16_bulk(x, xb, kHidden, s));
    BALOON_QL_TRY(bf16_gemv(xb, w_q, qfull, kHidden, kQRows, s));
    const size_t row = (size_t)kHeadDim * sizeof(float), pitch = 2 * row;
    BALOON_QL_TRY(cudaMemcpy2DAsync(q, row, qfull + q_row(0, 0), pitch, row, kHeads, cudaMemcpyDeviceToDevice, s));
    BALOON_QL_TRY(cudaMemcpy2DAsync(gate, row, qfull + gate_row(0, 0), pitch, row, kHeads, cudaMemcpyDeviceToDevice, s));
    return cudaSuccess;
}

// Step 2: k = k_proj . xb [kKVDim=512], v = v_proj . xb [kKVDim=512], xb the bf16 activation step 1 wrote;
// pcd027bc02f bf16_gemv_warp_kernel (bf16_gemv).
inline cudaError_t kv_proj(const uint16_t* w_k, const uint16_t* w_v, const uint16_t* xb,
                            float* k, float* v, cudaStream_t s) {
    if (!w_k || !w_v || !xb || !k || !v) return cudaErrorInvalidValue;
    BALOON_QL_TRY(bf16_gemv(xb, w_k, k, kHidden, kKVDim, s));
    BALOON_QL_TRY(bf16_gemv(xb, w_v, v, kHidden, kKVDim, s));
    return cudaSuccess;
}

// Step 3: per-head RMSNorm of q [kHeads][256] and k [kNKV][256] with the f32 1+w copies of q_norm / k_norm
// (the weights part stores 1+w, since these are zero-centred RMSNorms), eps 1e-6:
//   qn[h][d] = q[h][d] / sqrt(mean_d q[h][d]^2 + eps) * q_norm_w[d]   (same for k with k_norm_w).
// qk_norm must launch weighted_rms_norm, the planner's pcd027bc02f kernel for q_norm.weight / k_norm.weight
// (op lines: pcd027bc02f weighted_rms_norm).  native_gr_rms_norm_weighted has the same signature as
// rms_norm_weighted and launches __global__ weighted_rms_norm (gr_native_norm.cu); the define redirects
// the two rms_norm_weighted calls below while leaving all other callers in this file unaffected.
#define rms_norm_weighted baloon::kg::native_gr_rms_norm_weighted
// Out of place: pcd027bc02f rms_norm_weighted_kernel takes __restrict__ x and y, so x and y must not alias.
inline cudaError_t qk_norm(const float* q, const float* k, const float* q_norm_w, const float* k_norm_w,
                           float* qn, float* kn, cudaStream_t s) {
    if (!q || !k || !q_norm_w || !k_norm_w || !qn || !kn) return cudaErrorInvalidValue;
    if (q == qn || k == kn) return cudaErrorInvalidValue;
    BALOON_QL_TRY(rms_norm_weighted(q, q_norm_w, qn, kHeads, kHeadDim, kEps, s));
    BALOON_QL_TRY(rms_norm_weighted(k, k_norm_w, kn, kNKV,  kHeadDim, kEps, s));
    return cudaSuccess;
}
#undef rms_norm_weighted  // restore; only qk_norm uses weighted_rms_norm

// Step 4: NeoX RoPE on the first kRot=64 of 256 dims of q [kHeads heads] and k [kNKV heads]; dims 64..255 pass through.
// Pairs are (i, i+32) for i < 32, angle = pos * theta^(-2i/64), theta 1e7, pos = token index.
// pcd027bc02f rope_neox_kernel (rope_core.cu) takes the rotary width `rot` as a parameter, so it is used here and
// u7991572426 rope_kernel is not.  The model's interleaved M-RoPE (mrope_section [11,11,10]) assigns frequency i to
// axis i%3 (t,h,w); for text all three axis positions equal the token index, so every frequency gets the same angle
// as above and M-RoPE equals this NeoX rope (checked in qsa_layer_parity.cu).
// rope_table must be built by build_rope_table(table, max_pos+1, kRot, kTheta); pos points to one int32 on the device.
inline cudaError_t apply_rope(float* q, float* k, const float* rope_table, const int32_t* pos, cudaStream_t s) {
    if (!q || !k || !rope_table || !pos) return cudaErrorInvalidValue;
    BALOON_QL_TRY(rope_neox_apply(q, rope_table, pos, 1, kHeads, kHeadDim, kRot, s));
    BALOON_QL_TRY(rope_neox_apply(k, rope_table, pos, 1, kNKV,  kHeadDim, kRot, s));
    return cudaSuccess;
}

// Step 5: append k and v to fp16 paged KV cache.
// Pool layout: k occupies rows [0, pool_rows/2), v occupies [pool_rows/2, pool_rows).
inline cudaError_t kv_cache_append(const float* k, const float* v, uint16_t* pool,
                                    const int32_t* table, int64_t table_len,
                                    int pos, int page_size, int64_t pool_rows, cudaStream_t s) {
    if (!k || !v || !pool || !table) return cudaErrorInvalidValue;
    const int64_t half = pool_rows / 2;
    BALOON_QL_RC(qsa_step::kv_append_qsa(k, pool, table, table_len, pos, kNKV, kHeadDim, page_size, half, (void*)s));
    BALOON_QL_RC(qsa_step::kv_append_qsa(v, pool + half * kHeadDim, table, table_len,
                                           pos, kNKV, kHeadDim, page_size, half, (void*)s));
    return cudaSuccess;
}

// Step 6: dense causal attention over positions [0..pos] using u52d156705c attn_chunk_kernel +
// attn_merge_kernel (src/qsa_decode_attn.cu, via qsa_decode_attn_step).
// The kernel has kAttnG=12 query heads per KV head hard-wired.  This model has kG=8.
// qpad[kNKV * kAttnG * kHeadDim] must be zeroed before every call; the kG valid query heads of
// each KV group are copied into the first kG slots and the remaining kAttnG-kG slots stay zero.
// ids[c] = c for c in [0, cap) (identity) and n_ids_dev holds any count >= n_sel (cap is fine); n_sel = pos + 1.
// The query at pos then attends to cells 0..pos with scale 1/16, query head h reading KV head h/8.
// scratch must have >= qsa_scratch_floats(cap, kNKV*kAttnG) f32 elements; cap >= n_sel.
// out receives kNKV * kAttnG * kHeadDim floats (12 heads per KV group); the caller copies back
// the kG valid heads per KV group into the kQDim output.
inline cudaError_t dense_attend(const float* q,
                                 const uint16_t* kpool, const uint16_t* vpool,
                                 const int32_t* table, int64_t table_len,
                                 const int32_t* ids, const int32_t* n_ids_dev,
                                 int n_sel, int cap, int page_size,
                                 int64_t pool_half_rows,
                                 float* qpad, float* out_pad, float* out,
                                 float* scratch, cudaStream_t s) {
    if (!q || !kpool || !vpool || !table || !ids || !n_ids_dev || !qpad || !out_pad || !scratch)
        return cudaErrorInvalidValue;
    if (n_sel <= 0 || n_sel > cap || page_size <= 0) return cudaErrorInvalidValue;
    // The kernel reads cells 0..cap-1 at row (id/page_size * kNKV + h) * page_size + id%page_size of each half pool:
    // those pages must be in the (identity) table and those rows inside the half pool.
    const int64_t pages = ((int64_t)cap + page_size - 1) / page_size;
    if (pages > table_len || pages * kNKV * page_size > pool_half_rows) return cudaErrorInvalidValue;
    // Zero-pad q into kNKV * kAttnG heads: heads [kv*kAttnG .. kv*kAttnG+kG) = q[kv*kG .. (kv+1)*kG).
    BALOON_QL_TRY(cudaMemsetAsync(qpad, 0, (size_t)kNKV * kAttnG * kHeadDim * sizeof(float), s));
    for (int kv = 0; kv < kNKV; ++kv)
        BALOON_QL_TRY(cudaMemcpyAsync(qpad + (size_t)(kv * kAttnG) * kHeadDim,
                                       q + (size_t)(kv * kG) * kHeadDim,
                                       (size_t)kG * kHeadDim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
    // Run u52d156705c attn_chunk_kernel + attn_merge_kernel.
    baloon::attn_kernels::QsaArgs a{};
    a.q = qpad; a.k = kpool; a.v = vpool; a.k_scale = nullptr; a.v_scale = nullptr;
    a.ids = ids; a.n_ids = n_ids_dev; a.scratch = scratch; a.out = out_pad;
    // Dense causal mask: cells >= n_sel (= pos+1) are masked by n_cells, so with identity ids 0..cap-1 the
    // query at position pos attends to exactly the cells 0..pos.  No indexer and no top-k block selection.
    a.nq = 1; a.n_kv = kNKV; a.cap = cap; a.page_size = page_size; a.n_cells = n_sel;
    a.q8 = false; a.scale = kScale;
    const int rc = baloon::attn_kernels::qsa_decode_attn_step(a, (void*)s);
    if (rc != 0) return rc < 0 ? cudaErrorInvalidValue : (cudaError_t)rc;
    // Copy back kG valid heads per KV group into out (kQDim = kHeads * kHeadDim floats).
    for (int kv = 0; kv < kNKV; ++kv)
        BALOON_QL_TRY(cudaMemcpyAsync(out + (size_t)(kv * kG) * kHeadDim,
                                       out_pad + (size_t)(kv * kAttnG) * kHeadDim,
                                       (size_t)kG * kHeadDim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
    return cudaSuccess;
}

// Step 7: attn_out[i] *= sigmoid(gate[i]) for i in [0, kQDim).
inline cudaError_t gate_apply(float* attn_out, const float* gate, cudaStream_t s) {
    if (!attn_out || !gate) return cudaErrorInvalidValue;
    BALOON_QL_RC(qsa_step::qsa_gate_apply_f32(attn_out, gate, kQDim, (void*)s));
    return cudaSuccess;
}

// Step 8: ab = bf16(attn_out) (pcd027bc02f to_bf16_kernel), y = o_proj . ab [kHidden from kQDim] with
// pcd027bc02f bf16_gemv_warp_kernel (bf16_gemv).  ab is kQDim bf16 scratch.
inline cudaError_t o_proj(const uint16_t* w_o, const float* attn_out, uint16_t* ab, float* y, cudaStream_t s) {
    if (!w_o || !attn_out || !ab || !y) return cudaErrorInvalidValue;
    BALOON_QL_TRY(f32_to_bf16_bulk(attn_out, ab, kQDim, s));
    BALOON_QL_TRY(bf16_gemv(ab, w_o, y, kQDim, kHidden, s));
    return cudaSuccess;
}

// Step 9: residual[i] += y[i].
inline cudaError_t residual_add(float* residual, const float* y, cudaStream_t s) {
    if (!residual || !y) return cudaErrorInvalidValue;
    BALOON_QL_TRY(add_inplace(residual, y, kHidden, s));
    return cudaSuccess;
}

// ---- The whole full_attention sub-layer for one token (layers i%4 == 3) -----------------------------------------
// Device pointers of one layer's weights: BF16 matrices as loaded, q_norm / k_norm as the f32 1+w copies.
struct AttnLayerWeights {
    const uint16_t* q_proj;   // [8192][2048]  self_attn.q_proj.weight
    const uint16_t* k_proj;   // [512][2048]   self_attn.k_proj.weight
    const uint16_t* v_proj;   // [512][2048]   self_attn.v_proj.weight
    const uint16_t* o_proj;   // [2048][4096]  self_attn.o_proj.weight
    const float* q_norm;      // [256] f32 1+w self_attn.q_norm.weight
    const float* k_norm;      // [256] f32 1+w self_attn.k_norm.weight
};
// One layer's fp16 paged KV cache: k rows in [0, pool_rows/2), v rows in [pool_rows/2, pool_rows), 256 wide.
// table must be the identity (table[p] = p) because attn_chunk_kernel addresses cell c at page c/page_size.
struct AttnLayerCache {
    uint16_t* pool; const int32_t* table; int64_t table_len; int64_t pool_rows; int page_size; int cap;
};
// Scratch shared by the layers (device): sizes in floats unless noted.
struct AttnWork {
    float* qfull;    // kQRows
    float* q;        // kQDim   (raw query, before the norm)
    float* gate;     // kQDim
    float* k;        // kKVDim  (raw)
    float* v;        // kKVDim
    float* qn;       // kQDim   (normed + roped query)
    float* kn;       // kKVDim  (normed + roped key)
    float* qpad;     // kNKV * kAttnG * kHeadDim
    float* out_pad;  // kNKV * kAttnG * kHeadDim
    float* attn;     // kQDim
    float* y;        // kHidden
    float* scratch;  // qsa_scratch_floats(cap, kNKV * kAttnG)
    const float* rope_table;   // build_rope_table(rope_table, cap, kRot, kTheta)
    const int32_t* ids;        // identity 0..cap-1 (also the rope position source: ids + pos holds pos)
    const int32_t* n_ids_dev;  // one int32 >= cap
    uint16_t* xb;              // kHidden bf16: x_normed rounded for the q/k/v bf16_gemv_warp_kernel
    uint16_t* attnb;           // kQDim  bf16: gated attention rounded for the o_proj bf16_gemv_warp_kernel
};

// residual += o_proj . (dense_causal_attention(rope(norm(q)), cache) * sigmoid(gate)) for the token at pos, where
// x_normed = rmsnorm(residual) . (1+input_layernorm) is given by the caller (driver).  Steps 1-9 above in order:
// q/gate split, k/v projections, q/k RMSNorm, NeoX rope, KV append, dense attention, sigmoid gate, o_proj, residual add.
inline cudaError_t full_attention_step(const AttnLayerWeights& w, const AttnLayerCache& c, const AttnWork& b,
                                       const float* x_normed, float* residual, int pos, cudaStream_t s) {
    if (!x_normed || !residual || !c.pool || !c.table || !b.ids || !b.n_ids_dev || !b.rope_table || !b.xb || !b.attnb)
        return cudaErrorInvalidValue;
    if (pos < 0 || pos >= c.cap || c.page_size <= 0) return cudaErrorInvalidValue;
    BALOON_QL_TRY(q_gate_proj(w.q_proj, x_normed, b.xb, b.qfull, b.q, b.gate, s));
    BALOON_QL_TRY(kv_proj(w.k_proj, w.v_proj, b.xb, b.k, b.v, s));
    BALOON_QL_TRY(qk_norm(b.q, b.k, w.q_norm, w.k_norm, b.qn, b.kn, s));
    BALOON_QL_TRY(apply_rope(b.qn, b.kn, b.rope_table, b.ids + pos, s));
    BALOON_QL_TRY(kv_cache_append(b.kn, b.v, c.pool, c.table, c.table_len, pos, c.page_size, c.pool_rows, s));
    const int64_t half = c.pool_rows / 2;
    BALOON_QL_TRY(dense_attend(b.qn, c.pool, c.pool + half * kHeadDim, c.table, c.table_len, b.ids, b.n_ids_dev,
                               pos + 1, c.cap, c.page_size, half, b.qpad, b.out_pad, b.attn, b.scratch, s));
    BALOON_QL_TRY(gate_apply(b.attn, b.gate, s));
    BALOON_QL_TRY(o_proj(w.o_proj, b.attn, b.attnb, b.y, s));
    BALOON_QL_TRY(residual_add(residual, b.y, s));
    return cudaSuccess;
}

// @@device-end (sub-layer functions: qk_norm_out, dense_causal_attend, full_attention_step)
}  // namespace qsa_layer
}  // namespace kg
}  // namespace baloon
#endif  // !BALOON_QSA_LAYER_GEOMETRY_ONLY

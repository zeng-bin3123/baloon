// q35_attn.hpp - the gated full-attention mixer of Qwen3.5-MoE for one token, for the 10 layers with i%4==3
// (uintegration01529aaa82b9, part "attention"). Defined in src/driver/q35_attn.cu.
//
// This header includes no kernel header and no .cuh: Layer is only forward-declared (baloon/q35_model.hpp defines it),
// so the driver can include it beside qsa_bf16_layer_detail.cuh, which has no include guard.
//
// attn_step(layer, cache, pos, xn_dev, out_dev, s), every pointer device memory, xn_dev [2048] f32 =
// rmsnorm(x, input_layernorm) from the driver, out_dev [2048] f32 = the mixer output (the driver adds the residual):
//   q_proj . x -> 8192, read per head h as [query 256 | gate 256]          (interleaved per head; split_q)
//   q, k RMSNorm over 256 with the (1+w) f32 q_norm / k_norm, eps 1e-6     (weighted_rms_norm)
//   k = k_proj . x [512], v = v_proj . x [512]                              (bf16_gemv_warp_kernel)
//   NeoX rotate-half RoPE on dims 0..63, inv_freq = 1e7^(-2i/64), position = pos      (rope_neox_kernel)
//   k, v appended to the layer's KV cache at cell pos                       (kv_append_kernel, u02c65ed515)
//   o_h = softmax(q_h . K^T / 16) V over cells 0..pos, q head h on kv head h/8   (attn_chunk + attn_merge, u52d156705c)
//   o *= sigmoid(gate)                                                      (qsa_gate_apply_kernel)
//   out = o_proj . o [2048 x 4096]                                          (bf16_gemv_warp_kernel)
#pragma once

#include <cstdint>
#include <string>
#include <cuda_runtime.h>

namespace baloon {
namespace q35 {

struct Layer;  // baloon/q35_model.hpp

// Geometry of the full-attention layers (config.json text_config).
constexpr int ATTN_HIDDEN   = 2048;                        // hidden_size
constexpr int ATTN_HEADS    = 16;                          // num_attention_heads
constexpr int ATTN_KV_HEADS = 2;                           // num_key_value_heads
constexpr int ATTN_HEAD_DIM = 256;                         // head_dim
constexpr int ATTN_GROUP    = ATTN_HEADS / ATTN_KV_HEADS;  // 8: query head h reads kv head h/8
constexpr int ATTN_Q_ROWS   = 2 * ATTN_HEADS * ATTN_HEAD_DIM;  // 8192: q_proj rows, [query 256 | gate 256] per head
constexpr int ATTN_Q_DIM    = ATTN_HEADS * ATTN_HEAD_DIM;      // 4096
constexpr int ATTN_KV_DIM   = ATTN_KV_HEADS * ATTN_HEAD_DIM;   // 512: k_proj / v_proj rows
constexpr int ATTN_ROT      = 64;                          // partial_rotary_factor 0.25 * head_dim
constexpr float ATTN_THETA  = 1e7f;                        // rope_theta
constexpr float ATTN_EPS    = 1e-6f;                       // rms_norm_eps
constexpr float ATTN_SCALE  = 0.0625f;                     // 1/sqrt(256)
// u7991572426 split_q_kernel (src/prefill/kernels.cu) is written for 24 heads: per token it reads a 12288-float row
// (24 x [query 256 | gate 256]) and writes 6144 query and 6144 gate floats, element i = h*256 + d taking
// qfull[h*512 + d] and qfull[h*512 + 256 + d]. For heads 0..15 that is exactly this model's per-head interleave, so
// the step runs it unchanged on buffers padded to its sizes and reads only the first 16 heads.
constexpr int ATTN_SPLITQ_IN  = 12288;  // split_q_kernel's q_proj row per token
constexpr int ATTN_SPLITQ_OUT = 6144;   // split_q_kernel's query / gate floats per token
static_assert(ATTN_Q_ROWS <= ATTN_SPLITQ_IN && ATTN_Q_DIM <= ATTN_SPLITQ_OUT, "split_q_kernel covers the 16 heads");

// One full-attention layer's KV cache and the step's scratch, all device memory on the device current at
// kv_cache_init (the layer's device). K and V are stored as fp16 (the attention kernel's cell format), 256 wide:
// k rows [0, pool_rows/2), v rows [pool_rows/2, pool_rows); cell c of kv head h is row
// (c/page_size * 2 + h) * page_size + c%page_size of each half, i.e. [2 kv heads x max_ctx x 256] in pages.
struct KvCache {
    int max_ctx = 0;          // positions 0..max_ctx-1 may be written
    int cap = 0;              // max_ctx rounded up to page_size
    int page_size = 64;
    int64_t pool_rows = 0;
    uint16_t* pool = nullptr;        // [pool_rows][256] fp16
    int32_t* table = nullptr;        // identity page table [cap/page_size]
    int32_t* ids = nullptr;          // identity 0..cap-1: the attended cells, and ids+pos is the RoPE position
    int32_t* n_ids = nullptr;        // one int32 = cap
    float* rope_table = nullptr;     // [cap][32][cos, sin], inv_freq = 1e7^(-2i/64)
    // per-step scratch
    float* qfull = nullptr;          // ATTN_SPLITQ_IN: q_proj output in [0, 8192), the tail zero
    float* q = nullptr;              // ATTN_SPLITQ_OUT: query, raw, heads 0..15 in [0, 4096)
    float* gate = nullptr;           // ATTN_SPLITQ_OUT: gate, heads 0..15 in [0, 4096)
    float* k = nullptr;              // 512 raw key
    float* v = nullptr;              // 512 value
    float* qn = nullptr;             // 4096 normed + roped query
    float* kn = nullptr;             // 512 normed + roped key
    float* qpad = nullptr;           // 2 x 12 x 256: the attention kernel's 12-head groups, heads 8..11 zero
    float* out_pad = nullptr;        // 2 x 12 x 256
    float* attn = nullptr;           // 4096 attention output, then gated
    float* scratch = nullptr;        // qsa_scratch_floats(cap, 24)
    uint16_t* xb = nullptr;          // 2048 bf16 of xn
    uint16_t* attnb = nullptr;       // 4096 bf16 of the gated output
    uint16_t* gate16 = nullptr;      // 4096 fp16 of gate: qsa_gate_apply_kernel reads the gate as fp16
};

// Allocates the cache for positions 0..max_ctx-1 on the current device and zero-fills it.
bool kv_cache_init(KvCache& c, int max_ctx, cudaStream_t s, std::string& err);
void kv_cache_free(KvCache& c);
// Forgets every cached position (a new sequence) without reallocating.
cudaError_t kv_cache_reset(KvCache& c, cudaStream_t s);

// The full-attention mixer for the token at position pos (layer.full_attn must be true, 0 <= pos < c.max_ctx).
cudaError_t attn_step(const Layer& layer, KvCache& c, int pos, const float* xn_dev, float* out_dev, cudaStream_t s);

// Host check that the model's interleaved M-RoPE (mrope_section [11,11,10]) with t = h = w = pos gives every one of
// the 32 frequencies the angle pos * 1e7^(-2i/64) the NeoX rope above uses.
bool mrope_text_equals_neox(int pos);

}  // namespace q35
}  // namespace baloon


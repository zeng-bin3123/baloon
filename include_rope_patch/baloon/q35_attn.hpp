// q35_attn.hpp (rope_patch shadow) — identical to include/baloon/q35_attn.hpp except that
// KvCache carries rope_table to satisfy the shared src/driver/q35_attn.cu which references it.
// (rope_table was removed from the main header in commit 5721800; the shared file cannot be changed.)
// This copy lives at include_rope_patch/baloon/q35_attn.hpp; build.sh compiles q35_attn.cu with
// -Iinclude_rope_patch ahead of -Iinclude so this file shadows the original.
#pragma once

#include <cstdint>
#include <string>
#include <cuda_runtime.h>

namespace baloon {
namespace q35 {

struct Layer;  // baloon/q35_model.hpp

// Geometry of the full-attention layers (config.json text_config).
constexpr int ATTN_N_LAYERS = 40;                          // num_hidden_layers
constexpr int ATTN_INTERVAL = 4;                           // full_attention_interval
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
constexpr float ATTN_SCALE  = 0.0625f;                     // 1/sqrt(256) = 1/16

// S1: layer l is a gated GQA attention layer iff l % 4 == 3 (layer_types: linear x3, full x1, repeated).
constexpr bool is_attn_layer(int l) { return l >= 0 && l < ATTN_N_LAYERS && l % ATTN_INTERVAL == ATTN_INTERVAL - 1; }
constexpr int count_attn_layers() {
    int n = 0;
    for (int l = 0; l < ATTN_N_LAYERS; ++l) n += is_attn_layer(l) ? 1 : 0;
    return n;
}
constexpr int ATTN_LAYERS = count_attn_layers();
static_assert(ATTN_LAYERS == 10, "layers 3, 7, ..., 39");
static_assert(is_attn_layer(3) && is_attn_layer(39) && !is_attn_layer(0) && !is_attn_layer(38), "layer pattern");

// One full-attention layer's KV cache and the step's scratch, all device memory on the device current at
// kv_cache_init (the layer's device).
struct KvCache {
    int max_ctx = 0;          // positions 0..max_ctx-1 may be written
    int cap = 0;              // max_ctx rounded up to page_size
    int page_size = 64;
    uint16_t* kbf = nullptr;         // [cap][2][256] BF16 keys (normed + roped)
    uint16_t* vbf = nullptr;         // [cap][2][256] BF16 values
    int64_t pool_rows = 0;
    uint16_t* pool = nullptr;        // [pool_rows][256] fp16 cell view for attn_chunk_kernel
    int32_t* table = nullptr;        // identity page table [cap/page_size]
    int32_t* ids = nullptr;          // identity 0..cap-1: the attended cells, and ids+pos is the RoPE position
    int32_t* n_ids = nullptr;        // one int32 = cap
    float* rope_table = nullptr;     // [cap][ATTN_ROT] f32 RoPE table; compat for shared q35_attn.cu
    // per-step scratch
    float* qfull = nullptr;          // 8192 q_proj output
    float* q = nullptr;              // 4096 query, raw
    float* gate = nullptr;           // 4096 gate
    float* k = nullptr;              // 512 raw key
    float* v = nullptr;              // 512 value
    float* qn = nullptr;             // 4096 normed + roped query
    float* kn = nullptr;             // 512 normed + roped key
    float* qpad = nullptr;           // 2 x 12 x 256: the attention kernel's 12-head groups, heads 8..11 zero
    float* out_pad = nullptr;        // 2 x 12 x 256
    float* attn = nullptr;           // 4096 attention output
    float* gated = nullptr;          // 4096 attention output * sigmoid(gate)
    float* scratch = nullptr;        // qsa_scratch_floats(cap, 24)
    uint16_t* xb = nullptr;          // 2048 bf16 of xn
    uint16_t* attnb = nullptr;       // 4096 bf16 of the gated output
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


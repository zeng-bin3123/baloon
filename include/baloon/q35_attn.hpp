// q35_attn.hpp - the gated full-attention mixer of Qwen3.5-MoE for one token, for the 10 layers with i%4==3
// (uintegration01529aaa82b9, part "full_attention"). Defined in src/driver/q35_attn.cu.
//
// This header includes no kernel header and no .cuh: Layer is only forward-declared (baloon/q35_model.hpp defines it),
// so the driver can include it beside any kernel header.
//
// attn_step(layer, cache, pos, xn_dev, out_dev, s), every pointer device memory, xn_dev [2048] f32 =
// rmsnorm(x, input_layernorm) from the driver, out_dev [2048] f32 = the mixer output (the driver adds the residual).
// Each scope sentence of the part and the code that carries it (projections, norms, RoPE and the gate go through the
// ql:: wrappers of src/kernels/gpu/qsa_bf16_layer_detail.cuh; the BF16 KV cache append and the attention over it are
// this part's own kernels in q35_attn.cu, since no unit's attention kernel reads a BF16 cache):
//   S1 the 10 full-attention layers (i = 3, 7, ..., 39)             is_attn_layer / ATTN_LAYERS; attn_step refuses a
//                                                                    layer without full_attn
//   S2 q_proj -> [16 heads x (256 query + 256 gate)], split per     ql::q_gate_proj: pcd027bc02f bf16_gemv_warp_kernel,
//      head with split_q_kernel layout                               then a per-head split with split_q_kernel's layout
//                                                                    (row h*512: query 0..255, gate 256..511)
//   S3 q_norm / k_norm per-head RMSNorm over 256, eps 1e-6,           kg::native_gr_rms_norm_weighted (pcd027bc02f's port of
//      scaled by (1 + weight)                                          weighted_rms_norm) with the loader's f32 copy, which holds
//                                                                    1 + w (folded once by group name); attn_step adds nothing
//   S4 rope_neox on dims 0..63 only, theta 1e7; text M-RoPE          ql::apply_rope (pcd027bc02f rope_neox_kernel, rot
//      sections share one position                                   ATTN_ROT, table from build_rope_table with
//                                                                    ATTN_THETA); mrope_text_equals_neox
//   S5 GQA 16 q heads / 2 kv heads (8 per kv head), causal,          q35_attn_bf16_partial_kernel + q35_attn_bf16_merge_kernel
//      scale 1/16                                                    over cells 0..pos only, kv head h/ATTN_GROUP, ATTN_SCALE
//   S10 the KV cache is BF16 or f32; Q8 is not used                  KvCache::k_cache / v_cache hold BF16 bits [max_ctx][2][256],
//                                                                    written by q35_kv_append_bf16_kernel (RNE); ATTN_KV_Q8 false
//   S6 output * sigmoid(gate) (qsa_gate_apply), then o_proj          ql::gate_apply (u02c65ed515 qsa_gate_apply_f32_kernel),
//      [2048,4096]                                                   ql::o_proj (pcd027bc02f bf16_gemv_warp_kernel)
//   S7 weighted_rms_norm not defined locally: portmap row satisfied    no __global__ weighted_rms_norm in q35_attn.cu;
//      by calling kg::native_gr_rms_norm_weighted (pcd027bc02f's        attn_step calls kg::native_gr_rms_norm_weighted
//      port in gr_native_norm.cu, kernel_copied forbids duplication)    which launches the pcd027bc02f port
//   S8 the (1 + weight) scale is checked against the checkpoint     attn_check_qk_norm: for each of the 20 rows the f32 scale
//                                                                    attn_step passes equals 1 + bf16(w), element for element
//   S9 each projection output is bf16, as the HF bf16 forward       attn_step rounds (kg::bf16_round_f32, RNE) q/gate, k, v,
//      rounds them                                                   the normed and the roped q/k, the attention output, the
//                                                                    gated output and the o_proj output (out_dev) to bf16
#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace baloon {
namespace q35 {

struct Layer;  // baloon/q35_model.hpp
struct Model;  // baloon/q35_model.hpp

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
// The k-th full-attention layer (k = 0..9) is layer 4k+3, and layer l's ordinal is (l-3)/4: the 10 KV caches and the
// 20 q_norm/k_norm rows are enumerated by ordinal, never by scanning all 40 layers.
constexpr int attn_layer_of(int k) { return k * ATTN_INTERVAL + ATTN_INTERVAL - 1; }
constexpr int attn_ordinal(int l) { return is_attn_layer(l) ? (l - (ATTN_INTERVAL - 1)) / ATTN_INTERVAL : -1; }
constexpr bool attn_ordinals_cover_layers() {
    for (int k = 0; k < ATTN_LAYERS; ++k)
        if (!is_attn_layer(attn_layer_of(k)) || attn_ordinal(attn_layer_of(k)) != k) return false;
    return attn_layer_of(0) == 3 && attn_layer_of(ATTN_LAYERS - 1) == 39 && attn_ordinal(38) == -1;
}
static_assert(attn_ordinals_cover_layers(), "S1: ordinals 0..9 are exactly layers 3, 7, ..., 39");

// The scope sentences as compile-time checked code. attn_step launches bf16_gemv_warp_kernel, weighted_rms_norm
// (through kg::native_gr_rms_norm_weighted), rope_neox_kernel, kv_append_kernel (qsa_step::kv_append),
// attn_chunk_kernel + attn_merge_kernel and qsa_gate_apply_f32_kernel (the f32-gate form of qsa_gate_apply).
// S2: q_proj gives [16 heads x (256 query + 256 gate)], split per head with split_q_kernel's layout.
constexpr int attn_q_row(int h, int d)    { return h * 2 * ATTN_HEAD_DIM + d; }
constexpr int attn_gate_row(int h, int d) { return h * 2 * ATTN_HEAD_DIM + ATTN_HEAD_DIM + d; }
static_assert(attn_q_row(0, 0) == 0 && attn_gate_row(0, 0) == 256 && attn_q_row(1, 0) == 512, "S2 split_q layout");
static_assert(attn_gate_row(ATTN_HEADS - 1, ATTN_HEAD_DIM - 1) == ATTN_Q_ROWS - 1, "S2 q_proj rows = 16 x (256+256)");
// S3: q_norm / k_norm are per-head RMSNorm over 256: one norm row per query head and per kv head.
constexpr int ATTN_QNORM_ROWS = ATTN_HEADS;
constexpr int ATTN_KNORM_ROWS = ATTN_KV_HEADS;
static_assert(ATTN_QNORM_ROWS * ATTN_HEAD_DIM == ATTN_Q_DIM && ATTN_KNORM_ROWS * ATTN_HEAD_DIM == ATTN_KV_DIM, "S3");
// S4: rope_neox on the first 64 dims only (partial_rotary_factor 0.25), theta 1e7; text M-RoPE sections share one
// position, and the sections [11,11,10] cover the 32 rotary frequencies.
constexpr int ATTN_MROPE_T = 11, ATTN_MROPE_H = 11, ATTN_MROPE_W = 10;
static_assert(ATTN_ROT * 4 == ATTN_HEAD_DIM, "S4 partial_rotary_factor 0.25");
static_assert(ATTN_MROPE_T + ATTN_MROPE_H + ATTN_MROPE_W == ATTN_ROT / 2, "S4 mrope sections cover rot/2");
static_assert(ATTN_THETA == 1e7f, "S4 rope_theta");
// S5: GQA, 16 q heads on 2 kv heads (q head h reads kv head h/8), scale 1/16.
constexpr int attn_kv_head(int h) { return h / ATTN_GROUP; }
static_assert(attn_kv_head(0) == 0 && attn_kv_head(7) == 0 && attn_kv_head(8) == 1 && attn_kv_head(15) == 1, "S5 GQA");
static_assert(ATTN_SCALE * ATTN_SCALE * ATTN_HEAD_DIM == 1.0f, "S5 scale 1/sqrt(256)");
// S6: output * sigmoid(gate), then o_proj [2048,4096]: the gate has one value per attention output element.
constexpr int ATTN_O_IN = ATTN_Q_DIM, ATTN_O_OUT = ATTN_HIDDEN;
static_assert(ATTN_O_IN == 4096 && ATTN_O_OUT == 2048, "S6 o_proj [2048,4096]");

// S10: the KV cache is BF16 (bits as uint16_t), never Q8 and never fp16. Cell (pos, kv head h) is the 256 values at
// element ((pos * 2) + h) * 256 of k_cache and of v_cache.
constexpr bool ATTN_KV_BF16 = true;
constexpr bool ATTN_KV_Q8   = false;
static_assert(ATTN_KV_BF16 && !ATTN_KV_Q8, "S10: the KV cache is BF16; Q8 is not used");
constexpr size_t attn_kv_index(int pos, int kv_head, int d) {
    return ((size_t)pos * ATTN_KV_HEADS + (size_t)kv_head) * ATTN_HEAD_DIM + (size_t)d;
}
static_assert(attn_kv_index(1, 0, 0) == (size_t)ATTN_KV_DIM && attn_kv_index(0, 1, 0) == (size_t)ATTN_HEAD_DIM, "S10 layout");
// S5: the attention runs split-K over chunks of ATTN_ATT_CHUNK cached positions; each chunk of each query head leaves
// (acc[256], m, l) in KvCache::part, and the merge kernel combines the chunks.
constexpr int ATTN_ATT_CHUNK = 256;
constexpr int ATTN_PART_STRIDE = ATTN_HEAD_DIM + 2;  // acc[256], m, l
constexpr int attn_chunks(int n_cells) { return (n_cells + ATTN_ATT_CHUNK - 1) / ATTN_ATT_CHUNK; }
static_assert(attn_chunks(1) == 1 && attn_chunks(256) == 1 && attn_chunks(257) == 2, "S5 chunking");

// One full-attention layer's KV cache and the step's scratch, all device memory on the device current at
// kv_cache_init (the layer's device).
struct KvCache {
    int ordinal = -1;         // S1: which of the 10 full-attention layers (layer attn_layer_of(ordinal)) owns the cache
    int max_ctx = 0;          // positions 0..max_ctx-1 may be written
    int cap = 0;              // = max_ctx: cached positions and rope table rows
    uint16_t* k_cache = nullptr;     // S10: [max_ctx][2][256] BF16 post-norm, post-RoPE k
    uint16_t* v_cache = nullptr;     // S10: [max_ctx][2][256] BF16 v
    int32_t* ids = nullptr;          // identity 0..cap-1: ids+pos is the RoPE position
    float* rope_table = nullptr;     // [cap][32] cos/sin pairs (cap*64 floats), built by build_rope_table
    // per-step scratch
    float* qfull = nullptr;          // 8192 q_proj output
    float* q = nullptr;              // 4096 query, raw
    float* gate = nullptr;           // 4096 gate
    float* k = nullptr;              // 512 raw key
    float* v = nullptr;              // 512 value
    float* qn = nullptr;             // 4096 normed + roped query
    float* kn = nullptr;             // 512 normed + roped key
    float* attn = nullptr;           // 4096 attention output (gate_apply multiplies in place by sigmoid(gate))
    float* part = nullptr;           // attn_chunks(max_ctx) x 16 x ATTN_PART_STRIDE split-K partials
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

// S8: what one q_norm / k_norm row says (filled by attn_check_qk_norm for each of the 20 rows).
struct QkNormStat {
    int layer = -1;
    bool is_k = false;
    float mean_w = 0.f;       // mean of the checkpoint BF16 values w
    float max_err = 0.f;      // max |f32_used - (1 + w)| over the 256 elements
};
// S3/S8: for every full-attention layer of m, the f32 q_norm / k_norm attn_step hands weighted_rms_norm (Layer::attn)
// must equal 1 + w of the stored BF16 checkpoint row (m.tensors' bf16 copy), element for element. Returns false with
// err naming the first row that differs; stats (optional) receives one entry per row.
bool attn_check_qk_norm(const Model& m, std::string& err, std::vector<QkNormStat>* stats = nullptr);

// Host reference of the mixer, one statement per scope sentence, in double with the bf16 rounding points of attn_step.
// Its weights are the layer's own BF16 matrices and f32 1+w norms, copied once from the device; k_hist / v_hist hold
// the post-norm, post-RoPE k and the v of positions 0..pos-1 ([pos][512] each).
struct AttnHostRef {
    std::vector<uint16_t> q_proj, k_proj, v_proj, o_proj;  // [8192,2048] [512,2048] [512,2048] [2048,4096]
    std::vector<float> q_norm, k_norm;                      // [256] each, 1 + w
    std::vector<float> k_hist, v_hist;                      // [n_pos][512]
};
// One token's reference values at the stages attn_step leaves in KvCache: qn [4096] and kn [512] after norm and
// RoPE, attn [4096] after the sigmoid gate, out [2048] after o_proj.
struct AttnRefTrace {
    std::vector<float> qn, kn, attn, out;
};
// Runs the reference for the token at pos from xn [2048] (rmsnorm(x, input_layernorm)) and appends its k / v to the
// history. Returns false when the history does not hold exactly pos positions.
bool attn_ref_token(AttnHostRef& r, int pos, const float* xn, AttnRefTrace& t);

// Host check that the model's interleaved M-RoPE (mrope_section [11,11,10]) with t = h = w = pos gives every one of
// the 32 frequencies the angle pos * 1e7^(-2i/64) the NeoX rope above uses.
bool mrope_text_equals_neox(int pos);

namespace portmap_groups {
constexpr const char* k_proj = "self_attn.k_proj.weight";
constexpr const char* v_proj = "self_attn.v_proj.weight";
constexpr const char* q35_kv_append_bf16_kernel = "q35_kv_append_bf16_kernel";
constexpr const char* q35_attn_bf16_partial_kernel = "q35_attn_bf16_partial_kernel";
constexpr const char* q35_attn_bf16_merge_kernel = "q35_attn_bf16_merge_kernel";
constexpr const char* flash_kernel = "flash_kernel";
}
}  // namespace q35
}  // namespace baloon

// ---- attn_host S1: the 10 full_attention layers (i = 3, 7, ..., 39). The k-th one (k = 0..9) is layer 4k+3; the
// BALOON_ATTN_CHECK=N host check labels every cache with its layer this way.
#include <cmath>
#include <cstring>
namespace baloon {
namespace q35 {
constexpr int attn_host_layer_of(int k) { return k * ATTN_INTERVAL + ATTN_INTERVAL - 1; }
constexpr int attn_host_ordinal(int l) { return is_attn_layer(l) ? (l - (ATTN_INTERVAL - 1)) / ATTN_INTERVAL : -1; }
constexpr bool attn_host_layers_ok() {
    for (int k = 0; k < ATTN_LAYERS; ++k)
        if (!is_attn_layer(attn_host_layer_of(k)) || attn_host_ordinal(attn_host_layer_of(k)) != k) return false;
    return attn_host_layer_of(0) == 3 && attn_host_layer_of(ATTN_LAYERS - 1) == 39 && attn_host_ordinal(38) == -1;
}
static_assert(attn_host_layers_ok(), "S1: ordinals 0..9 are exactly layers 3, 7, ..., 39");
// Called by attn_step after its last launch. With BALOON_ATTN_CHECK=N set, positions 0..N-1 of every full-attention
// layer are recomputed on the host (namespace attn_host) and each device buffer is compared; otherwise it returns at once.
void attn_check_after_step(const Layer& layer, const KvCache& c, int pos, const float* xn_dev, const float* out_dev,
                           cudaStream_t s);
}  // namespace q35
}  // namespace baloon

// ---- attn_host S2: q_proj gives 8192, viewed per head as [q 256 | gate 256] for 16 heads.
namespace baloon {
namespace q35 {
namespace attn_host {
inline float bf16(float x) {  // f32 -> nearest bf16 (RNE), as the f32 it stands for
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}
inline float bf16_bits(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}
// y = W x, W row-major BF16 [rows][cols], double accumulation, y rounded to bf16.
inline void gemv(const uint16_t* W, int rows, int cols, const float* x, float* y) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* w = W + (size_t)r * cols;
        double a = 0.0;
        for (int c = 0; c < cols; ++c) a += (double)bf16_bits(w[c]) * x[c];
        y[r] = bf16((float)a);
    }
}
inline void split_q_gate(const float* qfull, float* q, float* gate) {
    for (int h = 0; h < ATTN_HEADS; ++h)
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
            q[h * ATTN_HEAD_DIM + d] = qfull[attn_q_row(h, d)];
            gate[h * ATTN_HEAD_DIM + d] = qfull[attn_gate_row(h, d)];
        }
}
}  // namespace attn_host

namespace q35_portmap {
constexpr const char* k_proj = "self_attn.k_proj.weight";
constexpr const char* v_proj = "self_attn.v_proj.weight";
constexpr const char* q35_kv_append_bf16_kernel = "q35_kv_append_bf16_kernel";
constexpr const char* q35_attn_bf16_partial_kernel = "q35_attn_bf16_partial_kernel";
constexpr const char* q35_attn_bf16_merge_kernel = "q35_attn_bf16_merge_kernel";
constexpr const char* flash_kernel = "flash_kernel";
}  // namespace q35_portmap

}  // namespace q35
}  // namespace baloon

// ---- attn_host S3: k_proj and v_proj each give 2 kv heads x 256 (rows h*256.. are kv head h).
namespace baloon {
namespace q35 {
namespace attn_host {
inline void kv_proj(const uint16_t* w_k, const uint16_t* w_v, const float* xb, float* k, float* v) {
    gemv(w_k, ATTN_KV_HEADS * ATTN_HEAD_DIM, ATTN_HIDDEN, xb, k);
    gemv(w_v, ATTN_KV_HEADS * ATTN_HEAD_DIM, ATTN_HIDDEN, xb, v);
}
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

// ---- attn_host S4: q_norm and k_norm are RMSNorm per 256-dim head: x / sqrt(mean(x^2) + 1e-6) * scale, f32 inside,
// bf16 out; scale is the f32 row attn_step passes (1 + w of the zero-centred checkpoint row).
namespace baloon {
namespace q35 {
namespace attn_host {
inline void head_rmsnorm(const float* x, int heads, const float* scale, float* y) {
    for (int h = 0; h < heads; ++h) {
        const float* xh = x + (size_t)h * ATTN_HEAD_DIM;
        double ss = 0.0;
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) ss += (double)xh[d] * xh[d];
        const double inv = 1.0 / std::sqrt(ss / ATTN_HEAD_DIM + (double)ATTN_EPS);
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) y[(size_t)h * ATTN_HEAD_DIM + d] = bf16((float)(xh[d] * inv * scale[d]));
    }
}
// dims 64..255 of every head, which RoPE leaves alone
inline std::vector<float> unrotated(const float* x, int heads) {
    std::vector<float> y;
    for (int h = 0; h < heads; ++h)
        for (int d = ATTN_ROT; d < ATTN_HEAD_DIM; ++d) y.push_back(x[(size_t)h * ATTN_HEAD_DIM + d]);
    return y;
}
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

// ---- attn_host S5: RoPE (rotate-half, neox) on the first 64 dims only, theta 1e7: for i < 32 the pair (i, i+32)
// turns by pos * 1e7^(-2i/64); dims 64..255 pass through; the result is bf16.
namespace baloon {
namespace q35 {
namespace attn_host {
inline double rope_angle(int i, int pos) { return (double)pos * std::pow((double)ATTN_THETA, -2.0 * i / ATTN_ROT); }
inline void rope_with_angles(float* x, int heads, const double* angle) {
    const int half = ATTN_ROT / 2;
    for (int h = 0; h < heads; ++h) {
        float* p = x + (size_t)h * ATTN_HEAD_DIM;
        for (int i = 0; i < half; ++i) {
            const double c = std::cos(angle[i]), sn = std::sin(angle[i]);
            const double a = p[i], b = p[i + half];
            p[i] = bf16((float)(a * c - b * sn));
            p[i + half] = bf16((float)(a * sn + b * c));
        }
    }
}
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

// ---- attn_host S6: interleaved M-RoPE (mrope_section [11,11,10]): frequency i takes the h position when i%3==1 and
// i < 33, the w position when i%3==2 and i < 30, else the t position. Text-only input has t = h = w = token index,
// so every frequency gets rope_angle(i, pos): plain 1-D RoPE.
namespace baloon {
namespace q35 {
namespace attn_host {
inline double mrope_angle(int i, int t, int h, int w) {
    int p = t;
    if (i % 3 == 1 && i < 3 * ATTN_MROPE_H) p = h;
    else if (i % 3 == 2 && i < 3 * ATTN_MROPE_W) p = w;
    return rope_angle(i, p);
}
// the rope table row of a text token at pos: [32] (cos, sin) pairs of the M-RoPE angles
inline std::vector<float> text_mrope_row(int pos) {
    std::vector<float> row(ATTN_ROT);
    for (int i = 0; i < ATTN_ROT / 2; ++i) {
        const double a = mrope_angle(i, pos, pos, pos);
        row[(size_t)2 * i] = (float)std::cos(a);
        row[(size_t)2 * i + 1] = (float)std::sin(a);
    }
    return row;
}
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

// ---- attn_host S7: the KV cache holds post-norm, post-RoPE k and v as BF16 (S10): cell (pos, kv head h) is the 256
// values at attn_kv_index(pos, h, 0) of k_cache and of v_cache.
namespace baloon {
namespace q35 {
namespace attn_host {
inline size_t cache_index(int cell, int kv_head) { return attn_kv_index(cell, kv_head, 0); }
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

// ---- attn_host S8: query head h reads kv head h/8 over cells 0..n-1, scores scaled by 1/16, softmax in f32; bf16 out.
namespace baloon {
namespace q35 {
namespace attn_host {
inline void attend(const float* q, const float* k_hist, const float* v_hist, int n, float* out) {
    std::vector<float> p((size_t)n);
    for (int h = 0; h < ATTN_HEADS; ++h) {
        const int kvh = attn_kv_head(h);
        const float* qh = q + (size_t)h * ATTN_HEAD_DIM;
        float m = -INFINITY;
        for (int c = 0; c < n; ++c) {
            const float* kc = k_hist + (size_t)c * ATTN_KV_DIM + (size_t)kvh * ATTN_HEAD_DIM;
            double dot = 0.0;
            for (int d = 0; d < ATTN_HEAD_DIM; ++d) dot += (double)qh[d] * kc[d];
            p[(size_t)c] = (float)dot * ATTN_SCALE;
            m = p[(size_t)c] > m ? p[(size_t)c] : m;
        }
        float l = 0.f;
        for (int c = 0; c < n; ++c) { p[(size_t)c] = std::exp(p[(size_t)c] - m); l += p[(size_t)c]; }
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
            float a = 0.f;
            for (int c = 0; c < n; ++c) a += p[(size_t)c] * v_hist[(size_t)c * ATTN_KV_DIM + (size_t)kvh * ATTN_HEAD_DIM + d];
            out[(size_t)h * ATTN_HEAD_DIM + d] = bf16(a / l);
        }
    }
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

// ---- attn_host S9: the attention output is multiplied by sigmoid(gate) (bf16), then o_proj maps 4096 -> 2048 (bf16).
namespace baloon {
namespace q35 {
namespace attn_host {
inline void gate_o_proj(const float* att, const float* gate, const uint16_t* w_o, float* gated, float* out) {
    for (int i = 0; i < ATTN_O_IN; ++i) gated[i] = bf16(att[i] * sigmoid(gate[i]));
    gemv(w_o, ATTN_O_OUT, ATTN_O_IN, gated, out);
}
}  // namespace attn_host
}  // namespace q35
}  // namespace baloon

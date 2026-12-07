// q35_attn.hpp - the gated full-attention mixer of Qwen3.5-MoE for one token, for the 10 layers with i%4==3
// (uintegration01529aaa82b9, part "full_attention"). Defined in src/driver/q35_attn.cu.
//
// This header includes no kernel header and no .cuh: Layer is only forward-declared (baloon/q35_model.hpp defines it),
// so the driver can include it beside any kernel header.
//
// attn_step(layer, cache, pos, xn_dev, out_dev, s), every pointer device memory, xn_dev [2048] f32 =
// rmsnorm(x, input_layernorm) from the driver, out_dev [2048] f32 = the mixer output (the driver adds the residual).
// Each scope sentence of the part and the code that carries it (all launches go through the ql:: wrappers of
// src/kernels/gpu/qsa_bf16_layer_detail.cuh; this part defines no __global__ kernel):
//   S1 the 10 full-attention layers (i = 3, 7, ..., 39)             is_attn_layer / ATTN_LAYERS; attn_step refuses a
//                                                                    layer without full_attn
//   S2 q_proj -> [16 heads x (256 query + 256 gate)], split per     ql::q_gate_proj: pcd027bc02f bf16_gemv_warp_kernel,
//      head with split_q_kernel layout                               then a per-head split with split_q_kernel's layout
//                                                                    (row h*512: query 0..255, gate 256..511)
//   S3 q_norm / k_norm per-head RMSNorm over 256                     kg::native_gr_rms_norm_weighted, the call into
//                                                                    pcd027bc02f's port of weighted_rms_norm
//   S4 rope_neox on dims 0..63 only, theta 1e7; text M-RoPE          ql::apply_rope (pcd027bc02f rope_neox_kernel, rot
//      sections share one position                                   ATTN_ROT, table from build_rope_table with
//                                                                    ATTN_THETA); mrope_text_equals_neox
//   S5 GQA 16 q heads / 2 kv heads, scale 1/16, attn_chunk /         qsa_step::kv_append (u02c65ed515 kv_append_kernel) for k and v,
//      attn_merge with kv_append                                     ql::dense_attend (u52d156705c attn_chunk_kernel +
//                                                                    attn_merge_kernel), ATTN_GROUP, ATTN_SCALE
//   S6 output * sigmoid(gate) (qsa_gate_apply), then o_proj          ql::gate_apply (u02c65ed515 qsa_gate_apply_f32_kernel),
//      [2048,4096]                                                   ql::o_proj (pcd027bc02f bf16_gemv_warp_kernel)
//   S7 weighted_rms_norm not defined locally: portmap row satisfied    no __global__ weighted_rms_norm in q35_attn.cu;
//      by calling kg::native_gr_rms_norm_weighted (pcd027bc02f's        attn_step calls kg::native_gr_rms_norm_weighted
//      port in gr_native_norm.cu, kernel_copied forbids duplication)    which launches the pcd027bc02f port
//   S8 q_norm / k_norm scale by (1+w) if the stored weights are      attn_check_qk_norm reads each layer's checkpoint BF16
//      centred near 0; check the values                              q_norm / k_norm, decides centred from |mean(w)|, and
//                                                                    requires the f32 attn_step uses to be 1+w (centred)
//                                                                    or w (not centred), element for element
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

// One full-attention layer's KV cache and the step's scratch, all device memory on the device current at
// kv_cache_init (the layer's device).
//   pool: the KV cache as attn_chunk_kernel reads it, fp16 cells written by u02c65ed515 kv_append (kv_append_kernel).
//         k rows [0, pool_rows/2), v rows [pool_rows/2, pool_rows); cell c of kv head h is row
//         (c/page_size * 2 + h) * page_size + c%page_size of each half. Only cells 0..pos are attended.
struct KvCache {
    int max_ctx = 0;          // positions 0..max_ctx-1 may be written
    int cap = 0;              // max_ctx rounded up to page_size
    int page_size = 64;
    int64_t pool_rows = 0;
    uint16_t* pool = nullptr;        // [pool_rows][256] fp16 cell view for attn_chunk_kernel
    int32_t* table = nullptr;        // identity page table [cap/page_size]
    int32_t* ids = nullptr;          // identity 0..cap-1: the attended cells, and ids+pos is the RoPE position
    int32_t* n_ids = nullptr;        // one int32 = cap
    float* rope_table = nullptr;     // [cap][32] cos/sin pairs (cap*64 floats), built by build_rope_table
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
    float* attn = nullptr;           // 4096 attention output (gate_apply multiplies in place by sigmoid(gate))
    float* scratch = nullptr;        // qsa_scratch_floats(cap, 24)
    uint16_t* xb = nullptr;          // 2048 bf16 of xn
    uint16_t* attnb = nullptr;       // 4096 bf16 of the gated output
    // S3: the (1 + weight) scales weighted_rms_norm uses, [256] f32 each, built from the layer's q_norm / k_norm on
    // the first attn_step of the layer (attn_norm_effective), whatever convention the loader stored them in.
    float* q_norm_eff = nullptr;
    float* k_norm_eff = nullptr;
    const float* norm_src_q = nullptr;  // the Layer copies q_norm_eff / k_norm_eff were built from
    const float* norm_src_k = nullptr;
};

// Allocates the cache for positions 0..max_ctx-1 on the current device and zero-fills it.
bool kv_cache_init(KvCache& c, int max_ctx, cudaStream_t s, std::string& err);
void kv_cache_free(KvCache& c);
// Forgets every cached position (a new sequence) without reallocating.
cudaError_t kv_cache_reset(KvCache& c, cudaStream_t s);

// The full-attention mixer for the token at position pos (layer.full_attn must be true, 0 <= pos < c.max_ctx).
cudaError_t attn_step(const Layer& layer, KvCache& c, int pos, const float* xn_dev, float* out_dev, cudaStream_t s);

// S8: q_norm / k_norm are "centred near 0" when |mean(w)| of the stored BF16 values is below this bound (a (1+w)
// norm stores w ~ 0, a plain norm stores w ~ 1; the bound sits halfway).
constexpr float ATTN_NORM_CENTRED_MAX = 0.5f;
// What the values of one stored q_norm / k_norm row say (filled by attn_check_qk_norm for each of the 20 rows).
struct QkNormStat {
    int layer = -1;
    bool is_k = false;
    float mean_w = 0.f;       // mean of the checkpoint BF16 values
    bool centred = false;     // |mean_w| < ATTN_NORM_CENTRED_MAX: attn_step must scale by (1+w)
    float max_err = 0.f;      // max |f32_used - (centred ? 1+w : w)| over the 256 elements
};
// S8: reads, for every full-attention layer of m, the stored BF16 q_norm.weight / k_norm.weight (m.tensors' bf16
// copy, as the checkpoint holds it) and the f32 copy attn_step passes to weighted_rms_norm (Layer::attn), decides
// from the values whether the row is centred near 0, and checks the f32 equals 1+w when it is and w when it is not.
// Returns false with err naming the first row that disagrees; stats (optional) receives one entry per row.
bool attn_check_qk_norm(const Model& m, std::string& err, std::vector<QkNormStat>* stats = nullptr);

// S3: the scale RMSNorm multiplies by for q_norm / k_norm is (1 + weight). in[256] is the layer's f32 copy: when it is
// centred near 0 (|mean| < ATTN_NORM_CENTRED_MAX) it is the raw checkpoint w and out = 1 + w; otherwise the loader
// already folded it and out = in. Host function, n values.
void attn_norm_effective(const float* in, float* out, int n);

// Host check that the model's interleaved M-RoPE (mrope_section [11,11,10]) with t = h = w = pos gives every one of
// the 32 frequencies the angle pos * 1e7^(-2i/64) the NeoX rope above uses.
bool mrope_text_equals_neox(int pos);

}  // namespace q35
}  // namespace baloon

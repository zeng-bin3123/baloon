// qwen35_attn.hpp - gated full attention of the hybrid checkpoint's self_attn layers (i = 3, 7, ..., 39), one decode position
// per call, built on the ported kernels: bf16_f32_mmvf_kernel (q/k/v/o projections), rms_norm_weighted_kernel (q/k norm),
// rope_neox_kernel (partial NEOX rope), kv_append_kernel (fp16 KV cache), attn_chunk_kernel + attn_merge_kernel (GQA attention)
// and qsa_gate_apply_f32_kernel (output gate).
//
// Sources this part links against (the integration build must compile them beside src/model/qwen35_attn.cu):
//   src/kernels/gpu/bf16_native.cu, src/kernels/gpu/ew_ops.cu, src/kernels/gpu/rope_core.cu  (baloon::kg)
//   src/ilu_qsa_step.cu                                                                        (baloon::qsa_step)
//   src/kernels/cuda/qsa_decode_attn.cu                                                        (baloon::attn_kernels)
// forward() attends densely through qsa_attend_kernel (src/ilu_qsa_step.cu) with the identity selection 0..pos while the
// step has at most qsa_step::kMaxWidth cells; above that it keeps attend() (attn_chunk_kernel + attn_merge_kernel).
// The attention of a step is qsa_attend_kernel (src/ilu_qsa_step.cu) over the identity selection 0..pos: every cell of the
// cache is attended densely. Above qsa_step::kMaxWidth cells (the widest selection qsa_attend takes) the chunked
// attn_chunk_kernel + attn_merge_kernel pair computes the same dense attention.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace baloon {
namespace qwen35 {

// ---- geometry of the self_attn layers (config.json text_config) -------------------------------------------------------------
constexpr int kAttnHidden = 2048;      // hidden_size
constexpr int kAttnHeads = 16;         // num_attention_heads
constexpr int kAttnKvHeads = 2;        // num_key_value_heads
constexpr int kAttnHeadDim = 256;      // head_dim
constexpr int kAttnInterval = 4;       // full_attention_interval: layers 3, 7, ..., 39
constexpr int kAttnLayers = 10;        // number of self_attn layers among the 40
constexpr int kAttnRot = 64;           // rotary dims per head: head_dim * partial_rotary_factor (0.25)
constexpr float kAttnRopeTheta = 1e7f; // rope_theta (text-only interleaved mrope equals plain rope)
constexpr float kAttnNormEps = 1e-6f;  // rms_norm_eps
constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(kAttnHeadDim) = 1 / sqrt(256): the scale the scope names as 1/16

// The self_attn layers are the last of every group of `interval` layers: i = interval-1, 2*interval-1, ...
inline bool is_full_attention_layer(int layer, int n_layers = 40, int interval = kAttnInterval) {
    return interval > 0 && layer >= 0 && layer < n_layers && (layer + 1) % interval == 0;
}
// Index 0..9 of a self_attn layer among the self_attn layers (per-layer KV caches are kept in this order); -1 otherwise.
inline int attn_slot(int layer, int n_layers = 40, int interval = kAttnInterval) {
    return is_full_attention_layer(layer, n_layers, interval) ? layer / interval : -1;
}

// ---- the six tensor groups of one self_attn layer -------------------------------------------------------------------------------
enum AttnTensor { kQProj = 0, kKProj, kVProj, kOProj, kQNorm, kKNorm, kAttnTensorCount };
struct AttnTensorSpec {
    std::string name;   // safetensors key
    long long rows;     // first dimension
    long long cols;     // second dimension (0 for a vector)
};
// Name and shape of tensor `t` of layer `layer`; `prefix` is the language-model prefix of the checkpoint's keys.
AttnTensorSpec attn_tensor_spec(int layer, AttnTensor t, const std::string& prefix = "model.language_model.");

// Device views of one self_attn layer's weights. Matrices are bf16 bits, row-major [rows][cols] exactly as stored.
// q_norm_1pw / k_norm_1pw are f32 copies of (1 + w): the checkpoint's norms are zero-centred and the ported norm multiplies by its weight.
struct AttnLayerWeights {
    const uint16_t* q_proj = nullptr;    // [16 * (256 q | 256 gate)][2048]
    const uint16_t* k_proj = nullptr;    // [2 * 256][2048]
    const uint16_t* v_proj = nullptr;    // [2 * 256][2048]
    const uint16_t* o_proj = nullptr;    // [2048][16 * 256]
    const float* q_norm_1pw = nullptr;   // [256]
    const float* k_norm_1pw = nullptr;   // [256]
    bool valid() const { return q_proj && k_proj && v_proj && o_proj && q_norm_1pw && k_norm_1pw; }
};

// KV cache of one self_attn layer: fp16 rows of 256, one page of `ctx` cells, row (kv head h, cell c) = h * ctx + c - the
// addressing of kv_append_kernel and attn_chunk_kernel with page_size = ctx and the page table {0}. k and v are bf16 values
// in the implementation, which fp16 holds exactly in their range. Cells above the current position are never read, so a new
// sequence reuses the cache without clearing it.
struct AttnKvCache {
    uint16_t* k = nullptr;   // [2 * ctx][256] fp16 bits
    uint16_t* v = nullptr;   // [2 * ctx][256] fp16 bits
    int ctx = 0;
    int device = -1;
};

// Device scratch of the attention step, on the device that was current at init(). Shared by every self_attn layer of that device
// (the layers run one after another on one stream). Return codes: 0 ok, -1 rejected arguments, >0 a cudaError_t value.
class AttnWorkspace {
public:
    AttnWorkspace() = default;
    AttnWorkspace(const AttnWorkspace&) = delete;
    AttnWorkspace& operator=(const AttnWorkspace&) = delete;
    ~AttnWorkspace() { release(); }

    int init(int ctx, cudaStream_t s);   // ctx = the run's context (prompt + generated tokens), > 0
    void release();
    int ctx() const { return ctx_; }

    // KV cache of one layer on this workspace's device, sized to its context. free_cache releases it (null-safe).
    int alloc_cache(AttnKvCache* c) const;
    static void free_cache(AttnKvCache* c);
    // kv_append_kernel writes the normed, rotated k() and the raw v() of position pos into cell pos of the cache.
    int kv_append(AttnKvCache& c, int pos, cudaStream_t s);
    // Dense GQA attention of the 16 query heads (head h reads kv head h / 8), scale 1/16, over every cell 0..pos of the cache:
    // qsa_attend_kernel with the identity selection ids = 0..pos while pos + 1 <= qsa_step::kMaxWidth, else attend_chunked().
    // Afterwards attn() holds the 16 head outputs [16][256].
    int attend(const AttnKvCache& c, int pos, cudaStream_t s);
    // qsa_attend_kernel: the 16 query heads in head order (head h reads kv head h / 8), the identity selection ids = 0..pos,
    // so every cell is attended densely, scale 1/16. Afterwards attn() holds [16][256]. Rejects pos + 1 > qsa_step::kMaxWidth.
    int attend_dense(const AttnKvCache& c, int pos, cudaStream_t s);
    // qsa_attend_kernel alone: the 16 query heads in head order, 8 per kv head, the selection ids_[0..pos] (the identity),
    // scale 1/16; rejects pos + 1 > qsa_step::kMaxWidth.
    // attn_chunk_kernel + attn_merge_kernel over the same cells, in the kernel's padded head order (any pos < ctx).
    int attend_chunked(const AttnKvCache& c, int pos, cudaStream_t s);
    const float* attn() const { return attn_; }
    // qsa_gate_apply_f32_kernel multiplies attn() by sigmoid(gate()), then o_proj through mmvf writes y [2048] (f32, device).
    int gate_out_proj(const AttnLayerWeights& w, float* y, cudaStream_t s);

    // The whole mixer of one self_attn layer at position pos: y = o_proj(attention(x) * sigmoid(gate)), x = the input-normed
    // hidden state [2048]. y must not alias x; the caller adds y to the residual.
    int forward(const AttnLayerWeights& w, AttnKvCache& c, const float* x, float* y, int pos, cudaStream_t s);
    // forward() finished with the residual add: y = the mixer output as above, then add_kernel adds it to the residual
    // stream h [2048] (f32, device) in place, h += y. h is the pre-norm hidden state the input RMSNorm read x from;
    // y must alias neither x nor h.
    int forward_residual(const AttnLayerWeights& w, AttnKvCache& c, const float* x, float* h, float* y, int pos, cudaStream_t s);
    int device() const { return device_; }

    // Projections of the normed hidden state x [2048] (f32, device): q_proj (16 heads x [q 256 | gate 256]), k_proj and v_proj
    // (2 kv heads x 256). Afterwards q() holds the 16 query heads in the attention kernel's padded head order, gate() [16][256]
    // the gate halves, k() and v() [2][256].
    int project(const AttnLayerWeights& w, const float* x, cudaStream_t s);

    // Per-head (1+w) RMSNorm of q and k (q_norm_1pw / k_norm_1pw), then NEOX rope on the first 64 dims of every head with
    // theta 1e7 at position pos (0 <= pos < ctx). Afterwards q() and k() return the normed, rotated heads.
    int qk_norm_rope(const AttnLayerWeights& w, int pos, cudaStream_t s);

    const float* q_proj_heads() const { return qpad_; }   // after project(): the 16 raw query heads, same padded order as q()
    const float* k_proj_heads() const { return kraw_; }   // after project(): the 2 raw key heads
    const float* q() const { return qn_; }
    const float* gate() const { return gate_; }
    const float* k() const { return kn_; }
    const float* v() const { return vraw_; }
    const float* q_full() const { return qfull_; }   // after project(): q_proj's whole output, per head [q 256 | gate 256]
    long long q_pad_elems() const;                   // floats of q() (the padded query rows; the padding rows are zero)

private:
    int ctx_ = 0, device_ = -1;
    float* qfull_ = nullptr;   // [16][512]  q_proj output, per head [q | gate]
    float* qpad_ = nullptr;    // [2 * 12][256] query heads, head h at slot (h / 8) * 12 + h % 8, other slots zero
    float* gate_ = nullptr;    // [16][256]
    float* kraw_ = nullptr;    // [2][256]
    float* vraw_ = nullptr;    // [2][256]
    float* qn_ = nullptr;      // [2 * 12][256] normed + rotated query rows (zero rows stay zero)
    float* qdense_ = nullptr;  // [16][256] normed + rotated query heads in head order: qsa_attend_kernel's q
    float* kn_ = nullptr;      // [2][256] normed + rotated keys
    float* rope_tbl_ = nullptr;   // [ctx][32] (cos, sin) pairs of the rope table
    int32_t* step_ = nullptr;     // device [pos, pos + 1]: the rope position and the number of attended cells
    int32_t* page_table_ = nullptr;   // device {0}: the cache is one page of ctx cells
    int32_t* ids_ = nullptr;      // device [ctx]: cell ids 0..ctx-1 (the attended cells are the first pos + 1)
    float* attn_scratch_ = nullptr;   // per-chunk (acc, m, l) partials of the attention kernel
    float* opad_ = nullptr;       // [2 * 12][256] attention output in the kernel's padded head order
    float* attn_ = nullptr;       // [16][256] attention output per query head
    float* sg_ = nullptr;         // [16][256] bf16(sigmoid(gate)), the implementation's torch.sigmoid(gate) tensor
    uint16_t* bits_ = nullptr;    // [16][256] bf16 bits for the rounding of the o_proj input
};

}  // namespace qwen35
}  // namespace baloon


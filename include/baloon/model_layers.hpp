// model_layers.hpp - geometry, layer-weight structs, per-device scratch and entry points of the real-model backend.
// generate_model.cu (the model part) defines everything declared here except the three layer-forward functions, which the
// attention (src/model/full_attn_layer.cu), GDN (src/model/gdn_layer.cu) and MoE (src/model/moe_layer.cu) parts define.
// The driver (src/driver/generate_cli.cpp, -DBALOON_REAL_MODEL) calls the baloon::model entry points.
//
// Geometry of the Qwen3.5-MoE checkpoint (config.json text_config), checked against config.json at load:
//   hidden_size 2048, num_hidden_layers 40, vocab_size 248320, num_experts 256, num_experts_per_tok 8,
//   moe_intermediate_size 512, shared_expert_intermediate_size 512, num_attention_heads 16, num_key_value_heads 2,
//   head_dim 256, partial_rotary_factor 0.25, rope_theta 1e7, full_attention_interval 4, attn_output_gate true,
//   linear_num_key_heads 16, linear_num_value_heads 32, linear_key_head_dim 128, linear_value_head_dim 128,
//   linear_conv_kernel_dim 4, rms_norm_eps 1e-6.
// Zero-centred RMSNorm: input_layernorm, post_attention_layernorm, the final norm, q_norm and k_norm store (w - 1); the
// model part adds 1 at load so rms_norm_weighted_kernel receives the actual scale. linear_attn.norm is a plain scale.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// ---- geometry (MDL_ prefix avoids collisions with local names in anonymous namespaces) ------------------------------
constexpr int MDL_H     = 2048;    // hidden_size
constexpr int MDL_NL    = 40;      // num_hidden_layers
constexpr int MDL_VOC   = 248320;  // vocab_size
constexpr int MDL_NE    = 256;     // num_experts
constexpr int MDL_TOPK  = 8;       // num_experts_per_tok
constexpr int MDL_MI    = 512;     // moe_intermediate_size == shared_expert_intermediate_size

constexpr int MDL_NH    = 16;      // num_attention_heads
constexpr int MDL_NKV   = 2;       // num_key_value_heads
constexpr int MDL_HD    = 256;     // head_dim
constexpr int MDL_ROT   = 64;      // head_dim * partial_rotary_factor = 256 * 0.25

constexpr int MDL_LKH   = 16;      // linear_num_key_heads
constexpr int MDL_LVH   = 32;      // linear_num_value_heads
constexpr int MDL_LD    = 128;     // linear_key_head_dim == linear_value_head_dim
constexpr int MDL_QKV   = 8192;    // conv channels: q 2048 | k 2048 | v 4096
constexpr int MDL_VALD  = 4096;    // LVH * LD: z width, GDN output width
constexpr int MDL_CONV  = 4;       // linear_conv_kernel_dim

constexpr int MDL_FAI   = 4;       // full_attention_interval
constexpr int MDL_NBM   = 8;       // tokens per forward window (prefill runs in windows of this size)
constexpr float MDL_EPS        = 1e-6f;   // rms_norm_eps
constexpr float MDL_ROPE_THETA = 1.0e7f;
constexpr float MDL_ATTN_SCALE = 0.0625f; // 1 / sqrt(head_dim)

// mdl_gemv's per-device scratch: the widest input row (o_proj / out_proj: 4096) and the tallest accumulated output.
constexpr int MDL_GEMV_MAX_COLS = 4096;
constexpr int MDL_GEMV_MAX_ROWS = 8192;
constexpr int MDL_MAX_GPUS      = 8;

// CUDA check of the model part: throws, so baloon::model::init / prefill / decode report the failure to the driver.
#define MDL_CK(x)                                                                                                    \
    do {                                                                                                             \
        const cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                                     \
            char b_[512];                                                                                            \
            std::snprintf(b_, sizeof b_, "%s: %s (%s:%d)", #x, cudaGetErrorString(e_), __FILE__, __LINE__);          \
            throw std::runtime_error(b_);                                                                            \
        }                                                                                                            \
    } while (0)

template <class T> inline void mdl_dalloc(T*& p, size_t count) { MDL_CK(cudaMalloc((void**)&p, count * sizeof(T))); }

// ---- per-layer weights (device pointers on g_D[gpu_of(l)]) ---------------------------------------------------------
struct LW {
    bool full = false;                       // layer_types[l] == "full_attention"
    float *in_ln = nullptr, *post_ln = nullptr;  // f32 [H], (1+w) folded
    // full attention
    uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;  // bf16 [NH*2*HD][H], [NKV*HD][H] x2, [H][NH*HD]
    float *qn = nullptr, *kn = nullptr;      // f32 [HD], (1+w) folded
    float *Kc = nullptr, *Vc = nullptr;      // f32 [maxctx][NKV][HD]
    // GDN (linear attention)
    uint16_t *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *outp = nullptr;  // bf16
    float *conv = nullptr, *Alog = nullptr, *dtb = nullptr, *gnorm = nullptr;          // f32 [QKV*4], [LVH], [LVH], [LD]
    float *S = nullptr, *hist = nullptr;     // f32 recurrent state [LVH][LD][LD], conv state 3*QKV
    // MoE
    uint16_t *gate = nullptr;                // bf16 [NE][H]
    uint16_t *gu = nullptr, *dn = nullptr;   // bf16 [NE][2*MI][H] (gate rows 0..MI-1, up rows MI..2MI-1), [NE][H][MI]
    uint16_t *sg = nullptr, *su = nullptr, *sd = nullptr, *seg = nullptr;  // shared expert [MI][H] x2, [H][MI], [1][H]
};

// ---- per-device activations and scratch (n <= MDL_NBM tokens) -------------------------------------------------------
struct Dev {
    int id = 0;                                   // CUDA device id
    float *x = nullptr, *xn = nullptr;            // residual stream / normed input [NBM][H]
    float *big = nullptr, *big2 = nullptr;        // [NBM][NH*2*HD], [NBM][VALD]
    float *kb = nullptr, *vb = nullptr;           // [NBM][NKV*HD]
    float *qo = nullptr, *attn_o = nullptr;       // [NBM][NH*HD]
    float *rl = nullptr, *wt = nullptr;           // router logits [NBM][NE], routing weights [NBM][TOPK]
    int32_t *idx = nullptr;                       // selected experts [NBM][TOPK]
    float *eh = nullptr, *ebuf = nullptr;         // [NBM*TOPK][MI], [NBM*TOPK][H]
    float *shg = nullptr, *shu = nullptr, *sho = nullptr, *sgate = nullptr;  // shared expert
    int32_t *tok = nullptr, *pos = nullptr;       // [NBM], [3*NBM]
    uint16_t *xbf = nullptr, *ehbf = nullptr;     // bf16 [NBM][H], [MI]
    uint16_t *gx = nullptr;                       // mdl_gemv bf16 input [GEMV_MAX_COLS]
    float *gt = nullptr;                          // mdl_gemv f32 output [GEMV_MAX_ROWS]
    void* se_scratch = nullptr;
    size_t se_bytes = 0;
};

// ---- model state (defined in generate_model.cu) ---------------------------------------------------------------------
extern LW g_L[MDL_NL];
extern Dev g_D[MDL_MAX_GPUS];
extern int g_ngpu, g_maxctx;
extern int g_route_mode;                          // 0 off, 1 record routing ids, 2 replay recorded ids
extern std::vector<int32_t> g_route_rec[MDL_NL];
// embedding / head buffers (also named by conversation fe537c5a's header): g_embed_f32 f32 [VOC][H] on g_D[gpu_of(0)]
// (the table embedding_gather_kernel reads), g_head bf16 [VOC][H], g_fnorm f32 [H] ((1+w) folded), g_logits f32 [VOC],
// the last three on g_D[gpu_of(MDL_NL-1)]. g_embed (a bf16 copy of the table) is not uploaded and stays nullptr.
extern uint16_t *g_embed, *g_head;
extern float *g_fnorm, *g_logits, *g_embed_f32;

int gpu_of(int l);                                // index into g_D of the device that holds layer l
// y[b] (=|+=) W x[b] for b < n; W bf16 [rows][cols], x f32 [n][cols], y f32 rows at stride ystride. Current device.
void mdl_gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, int n, int ystride, int accum);
// copy `bytes` of f32 activations from device da to device db
void mdl_hop(int da, const float* pa, int db, float* pb, size_t bytes);

// ---- layer-forward functions of the other parts: read g_D[gpu_of(l)].xn, add the result into g_D[gpu_of(l)].x ------
void model_attn_forward(int l, int n, int p0);    // src/model/full_attn_layer.cu
// model_gdn_forward: defined in src/model/gdn_layer.cu as extern "C", called by generate_model.cu's layer_fwd.
// xn [T][H] is the input-layernorm output; the layer's result is ADDED to x [T][H].
// ssm_state [LVH][LD][LD] and conv_state [QKV][CONV-1] are the f32 recurrent state for this layer.
extern "C" int model_gdn_forward(
    const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
    const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
    const float* norm_w, float* ssm_state, float* conv_state, const float* xn, float* x, int T);
void model_moe_forward(int l, int n, int p0);     // src/model/moe_layer.cu

// ---- entry points called by the driver ------------------------------------------------------------------------------
namespace baloon {
namespace model {

// Loads config.json and the safetensors in `dir`, KV caches for `max_ctx` positions, on the CUDA devices `gpus`
// (empty = every visible device). Returns false and sets `err` on failure.
bool init(const std::string& dir, int max_ctx, const std::vector<int>& gpus, std::string& err);
int vocab();                                      // vocab size (valid after init)
int logits_device();                              // CUDA device id holding the logits (valid after init)
// Resets the sequence state, runs the n prompt tokens at positions 0..n-1; returns device f32 logits [VOC] of the last
// token on logits_device(), or nullptr on failure.
const float* prefill(const int32_t* tokens, int n);
// Runs one token at position `pos`; returns device f32 logits [VOC], or nullptr on failure.
const float* decode(int32_t token, int pos);
void reset();                                     // clears GDN recurrent and conv state (KV is overwritten by position)
void shutdown();                                  // frees the device memory of the model

}  // namespace model
}  // namespace baloon

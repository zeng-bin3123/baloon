// model_layers.hpp - layer-weight structs, model geometry constants and entry-point declarations for the real-model
// backend (src/model/generate_model.cu). The attention, GDN and MoE parts each implement one layer-forward function
// declared here; the driver (src/driver/generate_cli.cpp) calls the baloon::model namespace entry points.
//
// Qwen3.5-MoE checkpoint geometry (config.json):
//   hidden_size 2048, num_hidden_layers 40, vocab_size 248320, num_experts 256, num_experts_per_tok 8,
//   moe_intermediate_size 512, shared_expert_intermediate_size 512, num_attention_heads 16, num_key_value_heads 2,
//   head_dim 256, partial_rotary_factor 0.25, rope_theta 1e7, full_attention_interval 4, attn_output_gate true,
//   linear_num_key_heads 16, linear_num_value_heads 32, linear_key_head_dim 128, linear_value_head_dim 128,
//   linear_conv_kernel_dim 4, rms_norm_eps 1e-6.
//   Zero-centred RMSNorm: input_layernorm, post_attention_layernorm and final norm store (w - 1); the model part
//   adds 1.0 when loading so that rms_norm_weighted_kernel receives the actual scale.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

// =====================================================================================================================
// model geometry constants (MDL_ prefix avoids collisions with local names in anonymous namespaces)
// =====================================================================================================================
constexpr int MDL_H     = 2048;    // hidden_size
constexpr int MDL_NL    = 40;      // num_hidden_layers
constexpr int MDL_VOC   = 248320;  // vocab_size
constexpr int MDL_NE    = 256;     // num_experts
constexpr int MDL_TOPK  = 8;       // num_experts_per_tok
constexpr int MDL_MI    = 512;     // moe_intermediate_size == shared_expert_intermediate_size

constexpr int MDL_NH    = 16;      // num_attention_heads
constexpr int MDL_NKV   = 2;       // num_key_value_heads
constexpr int MDL_HD    = 256;     // head_dim
constexpr int MDL_ROT   = 64;     // head_dim * partial_rotary_factor = 256 * 0.25

constexpr int MDL_LKH   = 16;     // linear_num_key_heads
constexpr int MDL_LVH   = 32;     // linear_num_value_heads
constexpr int MDL_LD    = 128;     // linear_key_head_dim == linear_value_head_dim
constexpr int MDL_QKV   = 8192;    // 2*LKH*LD + LVH*LD = q 2048 | k 2048 | v 4096
constexpr int MDL_VALD  = 4096;    // LVH * LD: z width, output width
constexpr int MDL_CONV  = 4;       // linear_conv_kernel_dim

constexpr int MDL_NBM   = 8;       // max window (tokens per forward call)
constexpr float MDL_EPS  = 1e-6f;  // rms_norm_eps
constexpr float MDL_ROPE_THETA = 1.0e7f;
constexpr float MDL_ATTN_SCALE = 0.0625f;  // 1 / sqrt(head_dim) = 1/16

// =====================================================================================================================
// baloon::model — entry points implemented by generate_model.cu, called by generate_cli.cpp
// =====================================================================================================================
namespace baloon {
namespace model {

// Loads the HF safetensors checkpoint from `dir`, allocating KV caches for `max_ctx` positions on the
// given GPUs (empty = auto). Returns false and sets `err` on failure.
bool init(const std::string& dir, int max_ctx, const std::vector<int>& gpus, std::string& err);

// Model vocab size (valid after init).
int vocab();

// GPU id where the logits buffer lives (valid after init).
int logits_device();

// Prefill `n` prompt tokens. Returns a device pointer to the f32 logits [VOC] on logits_device(),
// or nullptr on failure. Resets the KV caches and GDN state before the prefill.
const float* prefill(const int32_t* tokens, int n);

// Decode one token (the previously sampled id). Returns a device pointer to f32 logits [VOC], or nullptr.
const float* decode(int32_t token);

// Reset all per-sequence state (KV caches, GDN recurrent state). Called by prefill; can also be called
// explicitly between sequences.
void reset();

}  // namespace model
}  // namespace baloon

// =====================================================================================================================
// layer-forward functions — declared here, defined by the attention / GDN / MoE parts
// =====================================================================================================================

// --- attention part (src/model/full_attn_layer.cu) ---
// Full-attention forward for n tokens at positions p0..p0+n-1.
// q_proj [NH*2*HD][H]: per head, first HD rows are query, next HD are output gate.
// k_proj [NKV*HD][H], v_proj [NKV*HD][H], o_proj [H][NH*HD].
// q_norm [HD] and k_norm [HD]: per-head RMSNorm weights, (1+w) already folded.
// Kc [maxctx*NKV*HD] and Vc [maxctx*NKV*HD]: KV cache (device f32).
// xn [n][H] is the layernorm'd input (f32 device), result ADDED to x [n][H].
extern "C" int model_attn_forward(
    const uint16_t* q_proj, const uint16_t* k_proj, const uint16_t* v_proj, const uint16_t* o_proj,
    const float* q_norm, const float* k_norm,
    float* Kc, float* Vc,
    const float* xn, float* x,
    int n, int p0);

// --- GDN part (src/model/gdn_layer.cu + src/kernels/gpu/gdn_model_wrappers.cu) ---
// GDN forward for n tokens. Same extern "C" signature as gdn_model_layer_forward.
extern "C" int model_gdn_forward(
    const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
    const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
    const float* norm_w, float* ssm_state, float* conv_state,
    const float* xn, float* x, int T);

// --- MoE part (src/model/moe_layer.cu) ---
// MoE block for n tokens. xn [n][H] is the post-attention layernorm'd input, result ADDED to x [n][H].
// gate_w [NE][H], experts_gu [NE][2*MI][H], experts_dn [NE][H][MI].
// se_gate [MI][H], se_up [MI][H], se_down [H][MI], se_gating [1][H] (shared expert).
extern "C" int model_moe_forward(
    const uint16_t* gate_w,
    const uint16_t* experts_gu, const uint16_t* experts_dn,
    const uint16_t* se_gate, const uint16_t* se_up, const uint16_t* se_down, const uint16_t* se_gating,
    const float* xn, float* x, int n);


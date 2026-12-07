// q35_model.hpp — shared model types for the Qwen3.5-MoE text model on the BI-V100.
// Used by q35_attn.hpp (attention conv), q35_gdn.hpp (gdn conv),
// q35_weights.cpp (weights conv) and src/driver/generate_cli.cpp (driver conv).
// Single canonical definition: src/baloon/q35_model.hpp and include_model_patch/baloon/q35_model.hpp
// both forward here so the build uses one definition across all translation units.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <map>
namespace baloon {
namespace q35 {
// Model-wide constants of this checkpoint's text model (config.json text_config). load_model refuses
// a checkpoint whose config.json disagrees with them, since every kernel is sized by these values.
constexpr int   HIDDEN             = 2048;     // hidden_size
constexpr int   N_LAYERS           = 40;       // num_hidden_layers
constexpr int   VOCAB              = 248320;   // vocab_size
constexpr float RMS_EPS            = 1e-6f;    // rms_norm_eps
constexpr int   FULL_ATTN_INTERVAL = 4;        // full_attention_interval: layer i is full attention iff i%4==3
constexpr bool  is_full_attn_layer(int i) { return i % FULL_ATTN_INTERVAL == FULL_ATTN_INTERVAL - 1; }
// NormScale: how the device copy of a tensor's weights is stored.
//   kRaw      = plain BF16 or exact f32 (large BF16 matrices, linear_attn.norm, etc.)
//   kOnePlusW = f32 with 1+w folded (zero-centred RMSNorms: input_layernorm,
//               post_attention_layernorm, model.language_model.norm, self_attn.q_norm,
//               self_attn.k_norm). sf_group_one_plus_w returns true for these groups.
enum class NormScale : int { kRaw = 0, kOnePlusW = 1 };
// kNormScalePlain: plain w (linear_attn.norm.weight) — f32 holds w exactly (not 1+w).
constexpr NormScale kNormScalePlain = static_cast<NormScale>(2);

// TensorRef: an entry in Model::tensors keyed by the safetensors tensor name.
struct TensorRef {
    std::vector<int64_t> shape;
    NormScale            scale       = NormScale::kRaw;
    const uint16_t*      bf16        = nullptr;
    const float*         f32         = nullptr;
    bool                 host_mapped = false;
};

struct GdnWeights {
    const uint16_t* in_proj_qkv = nullptr;
    const uint16_t* in_proj_z   = nullptr;
    const uint16_t* in_proj_a   = nullptr;
    const uint16_t* in_proj_b   = nullptr;
    const uint16_t* out_proj    = nullptr;
    const float* conv1d  = nullptr;
    const float* A_log   = nullptr;
    const float* dt_bias = nullptr;
    const float* norm    = nullptr;
};
struct AttnWeights {
    const uint16_t* q_proj = nullptr;
    const uint16_t* k_proj = nullptr;
    const uint16_t* v_proj = nullptr;
    const uint16_t* o_proj = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
};
struct MoeWeights {
    const uint16_t* router    = nullptr;
    const uint16_t* gate_up   = nullptr;
    const uint16_t* down      = nullptr;
    const uint16_t* sh_gate   = nullptr;
    const uint16_t* sh_up     = nullptr;
    const uint16_t* sh_down   = nullptr;
    const uint16_t* sh_scalar = nullptr;
};
// Norm weights (in_norm, post_norm, final_norm, attn.q_norm, attn.k_norm) hold f32 (1+w) as loaded by
// q35_weights.cpp: the loader folds 1+w once; kernels use them directly (rms_norm_weighted_kernel, qsa_qk_norm).
// gdn.norm (linear_attn.norm.weight) is NOT zero-centred; it is stored as exact f32, not 1+w.
struct Layer {
    bool full_attn = false;
    const float* in_norm   = nullptr;
    const float* post_norm = nullptr;
    GdnWeights  gdn;
    AttnWeights attn;
    MoeWeights  moe;
};
struct Config {
    int64_t hidden=HIDDEN, num_layers=N_LAYERS, vocab=VOCAB;
    int64_t heads=16, kv_heads=2, head_dim=256, rot_dim=64;
    int64_t lk_heads=16, lv_heads=32, lk_dim=128, lv_dim=128, conv_k=4;
    int64_t experts=256, top_k=8, moe_inter=512, shared_inter=512;
    int64_t eos=248044;
    float eps=RMS_EPS;
    double rope_theta=1e7;
    std::vector<bool> full;
    // driver: compatibility aliases for q35_weights.cpp naming conventions
    int64_t layers=N_LAYERS, experts_per_tok=8, q_heads=16, rotary_dim=64;
    int64_t lin_k_heads=16, lin_k_dim=128, lin_v_heads=32, lin_v_dim=128;
};
// MmapInfo for q35_weights.cpp's destroy_model (maps vector with addr/len/registered)
struct MmapInfo { void* addr=nullptr; size_t len=0; std::vector<std::pair<void*,size_t>> registered; };
struct Model {
    Config cfg;
    const uint16_t* embed      = nullptr;
    const float*    final_norm = nullptr;
    const uint16_t* lm_head   = nullptr;
    std::vector<Layer> layers;
    std::vector<void*> allocs;
    std::vector<std::pair<void*,size_t>> mmaps;
    // compatibility fields for q35_weights.cpp
    std::vector<void*> dev_allocs;
    std::vector<MmapInfo> maps;
    size_t device_bytes = 0;
    int device = 0;
    // layer type counters set by load_model (30 linear + 10 full on this model)
    int n_full = 0;
    int n_linear = 0;
    // tensor registry: every loaded text-path tensor keyed by full checkpoint name
    std::map<std::string, TensorRef> tensors;
};
// Per-expert slices of the stacked routed-expert tensors. load_model keeps each layer's
// mlp.experts.gate_up_proj [E, 2*I, H] and mlp.experts.down_proj [E, H, I] whole (one pointer per layer);
// expert e is reached by an element offset into that stack, never by a separate allocation.
//   gate_up_proj[e]: row-major [2*I, H] at element e*2*I*H (rows 0..I-1 gate, rows I..2I-1 up)
//   down_proj[e]   : row-major [H, I]   at element e*H*I
inline int64_t expert_gate_up_offset(const Config& c, int64_t e) { return e * 2 * c.moe_inter * c.hidden; }
inline int64_t expert_down_offset(const Config& c, int64_t e)    { return e * c.hidden * c.moe_inter; }
inline int64_t expert_gate_up_numel(const Config& c) { return 2 * c.moe_inter * c.hidden; }
inline int64_t expert_down_numel(const Config& c)    { return c.hidden * c.moe_inter; }
// Pointer to expert e's slice in layer l; nullptr when l or e is out of range or the stack is not loaded.
inline const uint16_t* expert_gate_up(const Model& m, int64_t l, int64_t e) {
    if (l < 0 || l >= (int64_t)m.layers.size() || e < 0 || e >= m.cfg.experts) return nullptr;
    const uint16_t* base = m.layers[(size_t)l].moe.gate_up;
    return base ? base + expert_gate_up_offset(m.cfg, e) : nullptr;
}
inline const uint16_t* expert_down(const Model& m, int64_t l, int64_t e) {
    if (l < 0 || l >= (int64_t)m.layers.size() || e < 0 || e >= m.cfg.experts) return nullptr;
    const uint16_t* base = m.layers[(size_t)l].moe.down;
    return base ? base + expert_down_offset(m.cfg, e) : nullptr;
}
// LoadOptions for the q35_weights.cpp overload
struct LoadOptions {};
bool load_model(const std::string& dir, Model& m, std::string& err);
bool load_model(const std::string& dir, Model& m, std::string& err, const LoadOptions& opt);
void destroy_model(Model& m);
}  // namespace q35
}  // namespace baloon

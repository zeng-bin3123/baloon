// q35_model.hpp — shared model types for the Qwen3.5-MoE text model on the BI-V100.
// Used by q35_attn.hpp (attention conv), q35_gdn.hpp (gdn conv),
// q35_weights.cpp (weights conv) and src/driver/generate_cli.cpp (driver conv).
// Single canonical definition: src/baloon/q35_model.hpp and include_model_patch/baloon/q35_model.hpp
// both forward here so the build uses one definition across all translation units.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cctype>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cmath>
namespace baloon {
namespace q35 {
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

// Qwen35Config: the text_config object of config.json, read field by field (no defaults are invented:
// a key the file lacks is an error). load_model fills Model::qwen35 from it and checks it against the
// constexpr constants above, which every kernel is sized by.
struct Qwen35Config {
    // The values this checkpoint's text_config holds. Qwen35Config is the one owner of the model constants
    // (GDN_* excepted, which q35_gdn.hpp alone defines); every other constant of this header derives from these.
    // load_model refuses a config.json that disagrees with them, since every kernel is sized by them.
    static constexpr int64_t kHiddenSize            = 2048;
    static constexpr int64_t kNumHiddenLayers       = 40;
    static constexpr int64_t kVocabSize             = 248320;
    static constexpr int64_t kNumAttentionHeads     = 16;
    static constexpr int64_t kNumKeyValueHeads      = 2;
    static constexpr int64_t kHeadDim               = 256;
    static constexpr int64_t kLinearNumKeyHeads     = 16;
    static constexpr int64_t kLinearNumValueHeads   = 32;
    static constexpr int64_t kLinearKeyHeadDim      = 128;
    static constexpr int64_t kLinearValueHeadDim    = 128;
    static constexpr int64_t kLinearConvKernelDim   = 4;
    static constexpr int64_t kFullAttentionInterval = 4;   // layer i is full attention iff i%4==3
    static constexpr int64_t kNumExperts            = 256;
    static constexpr int64_t kNumExpertsPerTok      = 8;
    static constexpr int64_t kMoeIntermediateSize   = 512;
    static constexpr int64_t kSharedExpertIntermediateSize = 512;
    static constexpr int64_t kEosTokenId            = 248044;
    static constexpr float   kRmsNormEps            = 1e-6f;
    static constexpr double  kRopeTheta             = 1e7;
    static constexpr double  kPartialRotaryFactor   = 0.25;
    static constexpr int64_t kRotaryDim             = 64;  // head_dim * partial_rotary_factor
    static constexpr bool is_full_attn_layer(int64_t i) { return i % kFullAttentionInterval == kFullAttentionInterval - 1; }
    int64_t hidden_size = 0, num_hidden_layers = 0, vocab_size = 0;
    int64_t num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
    int64_t linear_num_key_heads = 0, linear_num_value_heads = 0, linear_key_head_dim = 0, linear_value_head_dim = 0;
    int64_t linear_conv_kernel_dim = 0, full_attention_interval = 0;
    int64_t num_experts = 0, num_experts_per_tok = 0, moe_intermediate_size = 0, shared_expert_intermediate_size = 0;
    int64_t eos_token_id = 0;
    double  rms_norm_eps = 0, rope_theta = 0, partial_rotary_factor = 0;
    std::vector<bool> full_attention;  // layer_types[i] == "full_attention"
};
namespace cfgjson {
// The balanced {...} that follows "key": in js, or "" when absent.
inline std::string object_of(const std::string& js, const char* key) {
    const size_t k = js.find(std::string("\"") + key + "\"");
    if (k == std::string::npos) return {};
    size_t p = js.find('{', k);
    if (p == std::string::npos) return {};
    int depth = 0; bool str = false;
    for (size_t q = p; q < js.size(); ++q) {
        const char ch = js[q];
        if (str) { if (ch == '\\') ++q; else if (ch == '"') str = false; continue; }
        if (ch == '"') str = true;
        else if (ch == '{') ++depth;
        else if (ch == '}' && --depth == 0) return js.substr(p, q - p + 1);
    }
    return {};
}
// Position just past `"key"\s*:\s*` in js, or npos.
inline size_t value_at(const std::string& js, const char* key) {
    const std::string pat = std::string("\"") + key + "\"";
    for (size_t k = js.find(pat); k != std::string::npos; k = js.find(pat, k + 1)) {
        size_t p = k + pat.size();
        while (p < js.size() && std::isspace((unsigned char)js[p])) ++p;
        if (p >= js.size() || js[p] != ':') continue;
        ++p;
        while (p < js.size() && std::isspace((unsigned char)js[p])) ++p;
        return p;
    }
    return std::string::npos;
}
inline bool number(const std::string& js, const char* key, double* out) {
    const size_t p = value_at(js, key);
    if (p == std::string::npos) return false;
    char* end = nullptr;
    const double v = std::strtod(js.c_str() + p, &end);
    if (end == js.c_str() + p) return false;
    *out = v; return true;
}
}  // namespace cfgjson
// Reads <dir>/config.json and fills c from its text_config (rope_theta / partial_rotary_factor may sit in
// text_config.rope_parameters; the first occurrence inside text_config is taken). false + err on any miss.
inline bool read_qwen35_config(const std::string& dir, Qwen35Config& c, std::string& err) {
    std::string js;
    std::FILE* f = std::fopen((dir + "/config.json").c_str(), "rb");
    if (!f) { err = "config.json: cannot open " + dir + "/config.json"; return false; }
    char buf[65536]; size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) js.append(buf, n);
    std::fclose(f);
    const std::string tc = cfgjson::object_of(js, "text_config");
    if (tc.empty()) { err = "config.json: no text_config object"; return false; }
    struct I { const char* key; int64_t* dst; } ints[] = {
        {"hidden_size", &c.hidden_size}, {"num_hidden_layers", &c.num_hidden_layers}, {"vocab_size", &c.vocab_size},
        {"num_attention_heads", &c.num_attention_heads}, {"num_key_value_heads", &c.num_key_value_heads},
        {"head_dim", &c.head_dim}, {"linear_num_key_heads", &c.linear_num_key_heads},
        {"linear_num_value_heads", &c.linear_num_value_heads}, {"linear_key_head_dim", &c.linear_key_head_dim},
        {"linear_value_head_dim", &c.linear_value_head_dim}, {"linear_conv_kernel_dim", &c.linear_conv_kernel_dim},
        {"full_attention_interval", &c.full_attention_interval}, {"num_experts", &c.num_experts},
        {"num_experts_per_tok", &c.num_experts_per_tok}, {"moe_intermediate_size", &c.moe_intermediate_size},
        {"shared_expert_intermediate_size", &c.shared_expert_intermediate_size}, {"eos_token_id", &c.eos_token_id}};
    for (const I& it : ints) {
        double v;
        if (!cfgjson::number(tc, it.key, &v)) { err = std::string("config.json text_config: missing ") + it.key; return false; }
        *it.dst = (int64_t)v;
    }
    struct D { const char* key; double* dst; } dbls[] = {
        {"rms_norm_eps", &c.rms_norm_eps}, {"rope_theta", &c.rope_theta}, {"partial_rotary_factor", &c.partial_rotary_factor}};
    for (const D& it : dbls)
        if (!cfgjson::number(tc, it.key, it.dst)) { err = std::string("config.json text_config: missing ") + it.key; return false; }
    const size_t lp = cfgjson::value_at(tc, "layer_types");
    if (lp == std::string::npos || tc[lp] != '[') { err = "config.json text_config: missing layer_types"; return false; }
    c.full_attention.clear();
    for (size_t q = lp + 1; q < tc.size() && tc[q] != ']'; ++q) {
        if (tc[q] != '"') continue;
        const size_t e = tc.find('"', q + 1);
        if (e == std::string::npos) break;
        c.full_attention.push_back(tc.compare(q + 1, e - q - 1, "full_attention") == 0);
        q = e;
    }
    if ((int64_t)c.full_attention.size() != c.num_hidden_layers) {
        err = "config.json text_config: layer_types has " + std::to_string(c.full_attention.size()) +
              " entries, num_hidden_layers is " + std::to_string(c.num_hidden_layers);
        return false;
    }
    return true;
}
// true when c (as read from config.json) equals the constants Qwen35Config owns; otherwise err names the first field that differs.
inline bool qwen35_config_matches(const Qwen35Config& c, std::string& err) {
    using Q = Qwen35Config;
    struct F { const char* key; int64_t got, want; } fs[] = {
        {"hidden_size", c.hidden_size, Q::kHiddenSize}, {"num_hidden_layers", c.num_hidden_layers, Q::kNumHiddenLayers},
        {"vocab_size", c.vocab_size, Q::kVocabSize}, {"num_attention_heads", c.num_attention_heads, Q::kNumAttentionHeads},
        {"num_key_value_heads", c.num_key_value_heads, Q::kNumKeyValueHeads}, {"head_dim", c.head_dim, Q::kHeadDim},
        {"linear_num_key_heads", c.linear_num_key_heads, Q::kLinearNumKeyHeads},
        {"linear_num_value_heads", c.linear_num_value_heads, Q::kLinearNumValueHeads},
        {"linear_key_head_dim", c.linear_key_head_dim, Q::kLinearKeyHeadDim},
        {"linear_value_head_dim", c.linear_value_head_dim, Q::kLinearValueHeadDim},
        {"linear_conv_kernel_dim", c.linear_conv_kernel_dim, Q::kLinearConvKernelDim},
        {"full_attention_interval", c.full_attention_interval, Q::kFullAttentionInterval},
        {"num_experts", c.num_experts, Q::kNumExperts}, {"num_experts_per_tok", c.num_experts_per_tok, Q::kNumExpertsPerTok},
        {"moe_intermediate_size", c.moe_intermediate_size, Q::kMoeIntermediateSize},
        {"shared_expert_intermediate_size", c.shared_expert_intermediate_size, Q::kSharedExpertIntermediateSize},
        {"eos_token_id", c.eos_token_id, Q::kEosTokenId}};
    for (const F& f : fs)
        if (f.got != f.want) { err = std::string("config.json text_config.") + f.key + " = " + std::to_string(f.got) + ", the kernels are sized for " + std::to_string(f.want); return false; }
    if (std::fabs(c.rms_norm_eps - (double)Q::kRmsNormEps) > 1e-12 || std::fabs(c.rope_theta - Q::kRopeTheta) > 1e-3 ||
        std::fabs(c.partial_rotary_factor - Q::kPartialRotaryFactor) > 1e-9) {
        err = "config.json text_config: rms_norm_eps / rope_theta / partial_rotary_factor differ from Qwen35Config"; return false;
    }
    for (size_t i = 0; i < c.full_attention.size(); ++i)
        if (c.full_attention[i] != Q::is_full_attn_layer((int64_t)i)) { err = "config.json text_config.layer_types[" + std::to_string(i) + "] differs from full_attention_interval"; return false; }
    return true;
}
// The model-wide names the loader and the kernels were written against, each taken from Qwen35Config (their owner).
constexpr int   HIDDEN             = (int)Qwen35Config::kHiddenSize;             // hidden_size
constexpr int   N_LAYERS           = (int)Qwen35Config::kNumHiddenLayers;        // num_hidden_layers
constexpr int   VOCAB              = (int)Qwen35Config::kVocabSize;              // vocab_size
constexpr float RMS_EPS            = Qwen35Config::kRmsNormEps;                  // rms_norm_eps
constexpr int   FULL_ATTN_INTERVAL = (int)Qwen35Config::kFullAttentionInterval;  // layer i is full attention iff i%4==3
constexpr bool  is_full_attn_layer(int i) { return Qwen35Config::is_full_attn_layer(i); }
// Config: the run's sizes, every default taken from Qwen35Config (load_model fills them from config.json).
struct Config {
    using Q = Qwen35Config;
    int64_t hidden=Q::kHiddenSize, num_layers=Q::kNumHiddenLayers, vocab=Q::kVocabSize;
    int64_t heads=Q::kNumAttentionHeads, kv_heads=Q::kNumKeyValueHeads, head_dim=Q::kHeadDim, rot_dim=Q::kRotaryDim;
    int64_t lk_heads=Q::kLinearNumKeyHeads, lv_heads=Q::kLinearNumValueHeads, lk_dim=Q::kLinearKeyHeadDim, lv_dim=Q::kLinearValueHeadDim, conv_k=Q::kLinearConvKernelDim;
    int64_t experts=Q::kNumExperts, top_k=Q::kNumExpertsPerTok, moe_inter=Q::kMoeIntermediateSize, shared_inter=Q::kSharedExpertIntermediateSize;
    int64_t eos=Q::kEosTokenId;
    float eps=Q::kRmsNormEps;
    double rope_theta=Q::kRopeTheta;
    std::vector<bool> full;
    // driver: compatibility aliases for q35_weights.cpp naming conventions
    int64_t layers=Q::kNumHiddenLayers, experts_per_tok=Q::kNumExpertsPerTok, q_heads=Q::kNumAttentionHeads, rotary_dim=Q::kRotaryDim;
    int64_t lin_k_heads=Q::kLinearNumKeyHeads, lin_k_dim=Q::kLinearKeyHeadDim, lin_v_heads=Q::kLinearNumValueHeads, lin_v_dim=Q::kLinearValueHeadDim;
};
// MmapInfo for q35_weights.cpp's destroy_model (maps vector with addr/len/registered)
struct MmapInfo { void* addr=nullptr; size_t len=0; std::vector<std::pair<void*,size_t>> registered; };
struct Model {
    Config cfg;
    Qwen35Config qwen35;  // text_config of config.json, as read by read_qwen35_config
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
// Expert slice layout verified against config.json shapes
//   gate_up_proj [E, 2*I, H] = [256, 1024, 2048]: slice e starts at e * 2*I*H = e * 1024 * 2048
//   down_proj    [E,   H, I] = [256, 2048,  512]: slice e starts at e *   H*I = e * 2048 *  512

static_assert(Qwen35Config::kHeadDim * Qwen35Config::kPartialRotaryFactor == Qwen35Config::kRotaryDim, "q35_model: rotary dim");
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

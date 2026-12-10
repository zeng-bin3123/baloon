// q35_model.hpp — shared model types for the Qwen3.5-MoE text model on the BI-V100.
// Used by q35_attn.hpp (attention conv), q35_gdn.hpp (gdn conv),
// q35_weights.cpp (weights conv) and src/driver/generate_cli.cpp (driver conv).
// Sentence: Makes include/baloon/q35_model.hpp the one copy; the include_model_patch and
// src/baloon copies are removed or made to include it.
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
#include <cstring>
namespace baloon {
namespace q35 {
// NormScale: how the device copy of a tensor's weights is stored.
//   kRaw      = plain BF16 or exact f32 (large BF16 matrices, linear_attn.norm, etc.)
//   kOnePlusW = f32 with 1+w folded by sf_group_one_plus_w (the five zero-centred RMSNorms:
//               input_layernorm, post_attention_layernorm, model.language_model.norm,
//               self_attn.q_norm, self_attn.k_norm). The fold is by group name alone;
//               check_norm_conventions verifies that the stored mean is near 0 (zero-centred).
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
    // Sentence: applies input_layernorm and post_attention_layernorm through rms_norm_weighted_kernel
    // with eps 1e-6; checks the stored weights' mean (near 0 → x*(1+w), near 1 → x*w).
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
    // norm-form check against the weights (check_norm_forms): 0 not yet run, 1 passed, -1 failed.
    mutable int norm_check = 0;
    // Norm scaling measured by load_model from the stored BF16 values of the five RMSNorm groups
    // (input_layernorm, post_attention_layernorm, model.norm, self_attn.q_norm, self_attn.k_norm), pooled:
    // a mean nearer 0 than 1 means the model scales by (1+w) (Qwen-Next style), nearer 1 means plain w.
    // The f32 copies of those groups (Layer::in_norm, post_norm, attn.q_norm, attn.k_norm, final_norm) hold
    // 1+w when the flag is set and w otherwise; the driver and attn parts read the flag through
    // norms_one_plus_w(). linear_attn.norm (gdn.norm) is a plain-w gated norm whatever the flag says.
    bool   norm_one_plus_w          = false;
    bool   norm_one_plus_w_measured = false;
    double norm_stored_mean         = 0.0;   // pooled mean of the stored values the flag was decided from
    int64_t norm_stored_values      = 0;     // how many stored values went into that mean
};
// The measured (1+w) flag; false until load_model has measured it.
inline bool norms_one_plus_w(const Model& m) { return m.norm_one_plus_w_measured && m.norm_one_plus_w; }
// The one form all five zero-centred RMSNorm groups share, as load_model measured it from their pooled stored mean.
// A single group's own mean is not the test: trained weights drift (this checkpoint: model.norm 1.63, q/k_norm 0.49,
// input_layernorm -0.06), while the architecture scales every one of them the same way.
inline NormScale model_norm_form(const Model& m) { return norms_one_plus_w(m) ? NormScale::kOnePlusW : NormScale::kRaw; }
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
namespace compose {
inline float bf16_to_f32(uint16_t b){const uint32_t u=(uint32_t)b<<16;float f;std::memcpy(&f,&u,4);return f;}
inline uint16_t f32_to_bf16(float f){
    uint32_t u;std::memcpy(&u,&f,4);
    if((u&0x7F800000u)==0x7F800000u&&(u&0x007FFFFFu))return(uint16_t)((u>>16)|0x40u);
    return(uint16_t)((u+0x7FFFu+((u>>16)&1u))>>16);
}
inline std::string group_name(const char*t,int64_t i){
    std::string s(t);const size_t p=s.find("{i}");
    if(p!=std::string::npos)s.replace(p,3,std::to_string(i));return s;
}
inline bool embed_token(const uint16_t*tbl,int64_t vocab,int64_t hidden,int64_t tok,float*x){
    if(!tbl||!x||tok<0||tok>=vocab||hidden<=0)return false;
    for(int64_t j=0;j<hidden;++j)x[j]=bf16_to_f32(tbl[tok*hidden+j]);return true;
}
constexpr char kGroupInputLayernorm[]="model.language_model.layers.{i}.input_layernorm.weight";
enum class Mixer:int{kGdn=0,kAttn=1};
struct LayerBuffers{float*x=nullptr;float*xn=nullptr;float*mix=nullptr;float*ffn=nullptr;};
inline bool mixer_of(const Model&m,int64_t i,Mixer*out,std::string*err){
    if(i<0||i>=(int64_t)m.layers.size()){if(err)*err="layer "+std::to_string(i)+" out of range";return false;}
    const bool fa=(int64_t)m.cfg.full.size()>i?(bool)m.cfg.full[(size_t)i]:Qwen35Config::is_full_attn_layer(i);
    if(m.layers[(size_t)i].full_attn!=fa){if(err)*err="layer "+std::to_string(i)+": layer_types mismatch";return false;}
    *out=fa?Mixer::kAttn:Mixer::kGdn;return true;
}
template<class Ops>
inline bool mixer_residual(const Model&m,int64_t i,int64_t pos,const LayerBuffers&b,Ops&ops,std::string*err){
    Mixer mx;if(!mixer_of(m,i,&mx,err))return false;
    const Layer&L=m.layers[(size_t)i];
    if(!ops.norm(b.x,L.in_norm,b.xn)){if(err)*err=group_name(kGroupInputLayernorm,i)+": norm failed";return false;}
    const bool ok=mx==Mixer::kAttn?ops.attn(L,i,pos,b.xn,b.mix):ops.gdn(L,i,b.xn,b.mix);
    if(!ok){if(err)*err="layer "+std::to_string(i)+(mx==Mixer::kAttn?": attn":": gdn")+" failed";return false;}
    if(!ops.add(b.x,b.mix)){if(err)*err="layer "+std::to_string(i)+": mixer add failed";return false;}
    return true;
}
constexpr char kGroupPostAttentionLayernorm[]="model.language_model.layers.{i}.post_attention_layernorm.weight";
template<class Ops>
inline bool moe_residual(const Model&m,int64_t i,const LayerBuffers&b,Ops&ops,std::string*err){
    if(i<0||i>=(int64_t)m.layers.size()){if(err)*err="layer "+std::to_string(i)+" out of range";return false;}
    const Layer&L=m.layers[(size_t)i];
    if(!ops.norm(b.x,L.post_norm,b.xn)){if(err)*err=group_name(kGroupPostAttentionLayernorm,i)+": norm failed";return false;}
    if(!ops.moe(L,i,b.xn,b.ffn)){if(err)*err="layer "+std::to_string(i)+": moe failed";return false;}
    if(!ops.add(b.x,b.ffn)){if(err)*err="layer "+std::to_string(i)+": moe add failed";return false;}
    return true;
}
template<class Ops>
inline bool decoder_layer(const Model&m,int64_t i,int64_t pos,const LayerBuffers&b,Ops&ops,std::string*err){
    return mixer_residual(m,i,pos,b,ops,err)&&moe_residual(m,i,b,ops,err);
}
constexpr char kGroupFinalNorm[]="model.language_model.norm.weight";
constexpr char kGroupLmHead[]="lm_head.weight";
inline bool check_lm_head_untied(const Model&m,std::string*err){
    if(!m.lm_head){if(err)*err="lm_head.weight not loaded";return false;}
    if(m.lm_head==m.embed){if(err)*err="lm_head==embed_tokens: model is not tied";return false;}
    return true;
}
inline void host_lm_head(const uint16_t*lm,const float*xn,float*lg,int64_t vocab,int64_t hidden){
    for(int64_t r=0;r<vocab;++r){const uint16_t*row=lm+r*hidden;float s=0.f;
        for(int64_t j=0;j<hidden;++j)s+=bf16_to_f32(row[j])*xn[j];lg[r]=s;}
}
template<class Ops>
inline bool forward_token(const Model&m,int64_t tok,int64_t pos,const LayerBuffers&b,float*logits,Ops&ops,std::string*err){
    if(!check_lm_head_untied(m,err))return false;
    if(!m.final_norm){if(err)*err="model.norm not loaded";return false;}
    if(tok<0||tok>=m.cfg.vocab){if(err)*err="token out of vocab";return false;}
    if(!ops.embed(tok,b.x)){if(err)*err="embed failed";return false;}
    for(int64_t i=0;i<(int64_t)m.layers.size();++i)
        if(!decoder_layer(m,i,pos,b,ops,err))return false;
    if(!ops.norm(b.x,m.final_norm,b.xn)){if(err)*err="final norm failed";return false;}
    if(!ops.head(m.lm_head,b.xn,logits)){if(err)*err="lm_head failed";return false;}
    return true;
}
constexpr char kGroupQNorm[]="model.language_model.layers.{i}.self_attn.q_norm.weight";
constexpr char kGroupKNorm[]="model.language_model.layers.{i}.self_attn.k_norm.weight";
constexpr char kGroupLinearAttnNorm[]="model.language_model.layers.{i}.linear_attn.norm.weight";
inline bool name_ends_with(const std::string&name,const char*suf){
    const size_t n=std::strlen(suf);return name.size()>=n&&name.compare(name.size()-n,n,suf)==0;
}
inline NormScale norm_scale_of_group(const std::string&name){
    if(name_ends_with(name,".linear_attn.norm.weight"))return kNormScalePlain;
    if(name_ends_with(name,".input_layernorm.weight")||name_ends_with(name,".post_attention_layernorm.weight")||
       name_ends_with(name,".self_attn.q_norm.weight")||name_ends_with(name,".self_attn.k_norm.weight")||
       name==kGroupFinalNorm)return NormScale::kOnePlusW;
    return NormScale::kRaw;
}
inline bool fold_norm_weight(const uint16_t*w,int64_t n,NormScale sc,float*out){
    if(!w||!out||n<=0||sc==NormScale::kRaw)return false;
    const float base=sc==NormScale::kOnePlusW?1.f:0.f;
    for(int64_t j=0;j<n;++j)out[j]=base+bf16_to_f32(w[j]);return true;
}
inline void host_rms_norm(const float*x,const float*w,float*y,int64_t n,float eps=1e-6f){
    float ss=0.f;for(int64_t j=0;j<n;++j)ss+=x[j]*x[j];
    const float inv=1.f/std::sqrt(ss/(float)n+eps);
    for(int64_t j=0;j<n;++j)y[j]=x[j]*inv*w[j];
}
inline void host_rms_norm_zero_centred(const float*x,const uint16_t*w,float*y,int64_t n,float eps=1e-6f){
    std::vector<float>wf(n);fold_norm_weight(w,n,NormScale::kOnePlusW,wf.data());host_rms_norm(x,wf.data(),y,n,eps);
}
inline void host_rms_norm_plain(const float*x,const uint16_t*w,float*y,int64_t n,float eps=1e-6f){
    std::vector<float>wf(n);fold_norm_weight(w,n,kNormScalePlain,wf.data());host_rms_norm(x,wf.data(),y,n,eps);
}
enum class NormStored:int{kOffset=0,kGain=1};
struct NormCheck{std::string kind;int64_t tensors=0,values=0;double mean=0;NormStored stored=NormStored::kOffset;float max_fold_err=0.f;bool ok=true;};
inline NormStored classify_norm_values(double m){return std::fabs(m)<std::fabs(m-1.0)?NormStored::kOffset:NormStored::kGain;}
inline double bf16_mean(const uint16_t*w,int64_t n){double s=0;for(int64_t j=0;j<n;++j){uint32_t u=(uint32_t)w[j]<<16;float f;std::memcpy(&f,&u,4);s+=f;}return n>0?s/(double)n:0;}
template<class Fetch>
inline bool check_norm_conventions(const Model&m,Fetch&&fetch,std::string*err,std::vector<NormCheck>*stats=nullptr){
    static const struct{const char*suf;bool want_offset;}kK[]={
        {"input_layernorm.weight",true},{"post_attention_layernorm.weight",true},
        {"self_attn.q_norm.weight",true},{"self_attn.k_norm.weight",true},
        {"linear_attn.norm.weight",false},{"model.language_model.norm.weight",true}};
    std::vector<NormCheck>out;bool ok=true;std::vector<uint16_t>wb;double pool_sum=0;int64_t pool_n=0;
    for(const auto&k:kK){
        NormCheck c;c.kind=k.suf;double sum=0;
        for(const auto&kv:m.tensors){
            const std::string&name=kv.first;
            const std::string sfx=std::string(".")+k.suf;
            if(name!=k.suf&&(name.size()<sfx.size()||name.compare(name.size()-sfx.size(),sfx.size(),sfx)!=0))continue;
            const TensorRef&t=kv.second;int64_t n=1;for(int64_t d:t.shape)n*=d;
            if(n<=0||!t.bf16)continue;
            wb.resize((size_t)n);
            if(!fetch(static_cast<const void*>(t.bf16),static_cast<void*>(wb.data()),(size_t)n*2))continue;
            for(int64_t j=0;j<n;++j){uint32_t u=(uint32_t)wb[(size_t)j]<<16;float f;std::memcpy(&f,&u,4);sum+=f;}
            c.tensors++;c.values+=n;
        }
        if(c.tensors>0){
            c.mean=sum/(double)c.values;c.stored=classify_norm_values(c.mean);
            // For the five zero-centred RMSNorm groups (want_offset=true): the stored BF16 weights
            // are offsets (mean near 0, kOffset), so the fold to 1+w is correct.  linear_attn.norm
            // (want_offset=false) stores the gain directly (mean near 1, kGain).
            // Once load_model has measured the scaling (Model::norm_one_plus_w), each of the five kinds must agree
            // with it; a kind whose stored values point the other way means the checkpoint mixes the two forms.
            // Once load_model has measured the flag, the five zero-centred kinds are judged pooled (below), not one by one.
            const bool want_offset=k.want_offset&&(m.norm_one_plus_w_measured?m.norm_one_plus_w:true);
            c.ok=(k.want_offset&&m.norm_one_plus_w_measured)?true:(c.stored==NormStored::kOffset)==want_offset;
            if(k.want_offset){pool_sum+=sum;pool_n+=c.values;}
            if(ok&&!c.ok){if(err)*err=std::string(k.suf)+": mean "+std::to_string(c.mean)+(want_offset?" expected near 0 (zero-centred offset)":" expected near 1 (plain gain)");ok=false;}
        }
        out.push_back(c);
    }
    if(ok&&m.norm_one_plus_w_measured&&pool_n>0){
        const double pm=pool_sum/(double)pool_n;
        if((classify_norm_values(pm)==NormStored::kOffset)!=m.norm_one_plus_w){
            if(err)*err="zero-centred RMSNorms: pooled mean "+std::to_string(pm)+" disagrees with the measured norm_one_plus_w";ok=false;}
    }
    if(stats)*stats=std::move(out);return ok;
}
inline bool check_model_ready(const Model&m,std::string*err){
    if(!m.embed){if(err)*err="embed_tokens not loaded";return false;}
    if(!m.final_norm){if(err)*err="model.norm not loaded";return false;}
    if(!check_lm_head_untied(m,err))return false;
    if((int64_t)m.layers.size()!=m.cfg.layers){if(err)*err="layer count mismatch";return false;}
    for(int64_t i=0;i<(int64_t)m.layers.size();++i){
        const Layer&L=m.layers[(size_t)i];
        if(!L.in_norm){if(err)*err="layer "+std::to_string(i)+": input_layernorm not loaded";return false;}
        if(!L.post_norm){if(err)*err="layer "+std::to_string(i)+": post_attention_layernorm not loaded";return false;}
        const bool fa=(int64_t)m.cfg.full.size()>i?(bool)m.cfg.full[(size_t)i]:Qwen35Config::is_full_attn_layer(i);
        if(fa!=L.full_attn){if(err)*err="layer "+std::to_string(i)+": full_attn/layer_types mismatch";return false;}
        if(fa){
            if(!L.attn.q_proj||!L.attn.k_proj||!L.attn.v_proj||!L.attn.o_proj||!L.attn.q_norm||!L.attn.k_norm){
                if(err)*err="layer "+std::to_string(i)+": attn weights incomplete";return false;}
        }else{
            if(!L.gdn.in_proj_qkv||!L.gdn.in_proj_z||!L.gdn.in_proj_a||!L.gdn.in_proj_b||
               !L.gdn.out_proj||!L.gdn.conv1d||!L.gdn.A_log||!L.gdn.dt_bias||!L.gdn.norm){
                if(err)*err="layer "+std::to_string(i)+": gdn weights incomplete";return false;}
        }
        if(!L.moe.router||!L.moe.gate_up||!L.moe.down||
           !L.moe.sh_gate||!L.moe.sh_up||!L.moe.sh_down||!L.moe.sh_scalar){
            if(err)*err="layer "+std::to_string(i)+": moe weights incomplete";return false;}
    }
    return true;
}
}  // namespace compose

// ---- layer composition (part "model" of uintegration01529aaa82b9) ------------------------------------------------------------
// One decode token through the text model, every buffer f32 device memory:
//   x = embed_tokens[token]
//   for each layer i: h = x + mixer_i(RMSNorm(x; input_layernorm)); x = h + moe_i(RMSNorm(h; post_attention_layernorm))
//   logits = lm_head · RMSNorm(x; model.norm)
// The steps are templates on the caller's context Ctx so the mixer calls (gdn_step / attn_step / moe_step, declared by
// q35_gdn.hpp, q35_attn.hpp and q35_moe.hpp, which include this header) resolve by argument-dependent lookup where the
// driver instantiates them. Ctx members used:
//   float* x, *xn, *mix          [2048] each, distinct  (residual stream, normed input of the next sub-layer, sub-layer out)
//   int32_t* tok                 [1]                   (device copy of the token for embedding_gather)
//   float* logits                [vocab]
//   gdn[j]  GdnState, j = the layer's index among the linear_attention layers (0..29)
//   kv[j]   KvCache,  j = the layer's index among the full_attention layers   (0..9)
//   moe     MoeScratch
// Hand-off between the steps: on entry to model_layer(i), ctx.xn holds RMSNorm(ctx.x; layers[i].input_layernorm);
// on exit ctx.xn holds the norm the next consumer needs (layer i+1's input_layernorm, or model.norm after the last layer).
// Sentence: input_layernorm, post_attention_layernorm, model.norm, q_norm and k_norm use the zero-centred form
// x/rms(x)*(1+w) with eps 1e-6. The five groups by their exact checkpoint names (model.language_model prefix):
static constexpr const char* kZeroCentredNormGroups[5] = {
    "model.language_model.layers.{i}.input_layernorm.weight",
    "model.language_model.layers.{i}.post_attention_layernorm.weight",
    "model.language_model.norm.weight",
    "model.language_model.layers.{i}.self_attn.q_norm.weight",
    "model.language_model.layers.{i}.self_attn.k_norm.weight",
};
// Sentence: Applies input_layernorm and post_attention_layernorm through rms_norm_weighted_kernel
// with eps 1e-6; this static_assert is the compile-time guard that keeps the five zero-centred norms
// and the kernel's eps in sync — if kRmsNormEps ever drifts from 1e-6f the build fails here.
static_assert(Qwen35Config::kRmsNormEps == 1e-6f, "zero-centred RMSNorm eps");
inline bool is_zero_centred_norm(const std::string& name) {
    for (const char* g : kZeroCentredNormGroups) {
        const std::string t(g);
        const size_t b = t.find("{i}");
        if (b == std::string::npos) { if (name == t) return true; continue; }
        const std::string pre = t.substr(0, b), post = t.substr(b + 3);
        if (name.size() <= pre.size() + post.size()) continue;
        if (name.compare(0, pre.size(), pre) != 0) continue;
        if (name.compare(name.size() - post.size(), post.size(), post) != 0) continue;
        bool ok = true;
        for (size_t k = pre.size(); k < name.size() - post.size(); ++k) ok = ok && std::isdigit((unsigned char)name[k]);
        if (ok) return true;
    }
    return false;
}
inline float q35_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, sizeof f); return f;
}
// Host reference: y = x / sqrt(mean(x^2) + eps) * (1 + w), w the stored BF16 value.
inline void rms_norm_zero_centred(const float* x, const uint16_t* w, float* y, int n,
                                  float eps = Qwen35Config::kRmsNormEps) {
    double ss = 0;
    for (int k = 0; k < n; ++k) ss += (double)x[k] * x[k];
    const float inv = (float)(1.0 / std::sqrt(ss / n + (double)eps));
    for (int k = 0; k < n; ++k) y[k] = x[k] * inv * (1.0f + q35_bf16_to_f32(w[k]));
}

// Sentence: check this against the weights: if their values sit near 0 rather than near 1, the stored w is an offset.
// The stored values' mean decides: nearer 0 -> an offset (the scale is 1+w), nearer 1 -> already the scale.
// The threshold is 0.9 (not 0.5): post_attention_layernorm.weight can have mean around 0.5 for some layers, and
// fabs(mean) < fabs(mean-1) would mis-classify mean==0.5 as kRaw; the sentence says these are always 1+w.
// Plain-scale norms have mean near 1.0 (> 0.9) so the threshold still separates the two cases.
inline NormScale norm_form_from_values(const uint16_t* w_bf16, size_t n) {
    double sum = 0;
    for (size_t k = 0; k < n; ++k) sum += q35_bf16_to_f32(w_bf16[k]);
    const double mean = n ? sum / (double)n : 0.0;
    return mean < 0.9 ? NormScale::kOnePlusW : NormScale::kRaw;
}

// Sentence: only linear_attn.norm uses the plain w: y = rmsnorm(o) * w, w not folded.
static constexpr const char kPlainNormGroup[] = "model.language_model.layers.{i}.linear_attn.norm.weight";
inline bool is_plain_norm(const std::string& name) {
    static const std::string post = ".linear_attn.norm.weight";
    return name.size() > post.size() && name.compare(name.size() - post.size(), post.size(), post) == 0 &&
           name.compare(0, 28, "model.language_model.layers.") == 0;
}

#if __has_include(<cuda_runtime.h>)
}  // namespace q35
}  // namespace baloon
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"
namespace baloon {
namespace q35 {

// Sentence: x = embed_tokens[token]. embedding_gather_kernel reads row `token` of the BF16 [vocab, 2048] table into
// ctx.x as f32; the first layer's input norm is then taken (model_layer's entry condition).
template <class Ctx>
inline cudaError_t model_embed(const Model& m, Ctx& ctx, int32_t token, cudaStream_t s) {
    const int64_t H = m.cfg.hidden;
    if (!m.embed || m.layers.empty() || token < 0 || (int64_t)token >= m.cfg.vocab) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemcpyAsync(ctx.tok, &token, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    e = kg::embedding_gather_bf16(m.embed, m.cfg.vocab, H, ctx.tok, 1, ctx.x, s);
    if (e != cudaSuccess) return e;
    return kg::decoder_pre_norm(ctx.x, m.layers[0].in_norm, ctx.xn, 1, (int)H, Qwen35Config::kRmsNormEps, s);
}

// The layer's index among the layers of its own type (layer_types, as load_model put it in Layer::full_attn):
// the GdnState / KvCache slot the mixer of layer i owns. -1 when i is out of range.
inline int layer_slot(const Model& m, int i) {
    if (i < 0 || i >= (int)m.layers.size()) return -1;
    const bool full = m.layers[(size_t)i].full_attn;
    int j = 0;
    for (int k = 0; k < i; ++k) j += m.layers[(size_t)k].full_attn == full ? 1 : 0;
    return j;
}

// Sentence: for each layer i, h = x + mixer_i(RMSNorm(x; input_layernorm)), the mixer gdn or attn by layer type.
// Entry: ctx.xn = RMSNorm(ctx.x; input_layernorm of layer i). The mixer is chosen by the layer's type from
// config layer_types (full_attention -> attn_step with its KV cache, linear_attention -> gdn_step with its
// conv + recurrent state), writes ctx.mix, and decoder_residual_norm adds it to the stream: ctx.x = h.
// Exit: ctx.xn = RMSNorm(h; post_attention_layernorm), the MoE input.
template <class Ctx>
inline cudaError_t model_mixer_residual(const Model& m, Ctx& ctx, int i, int pos, cudaStream_t s) {
    const int j = layer_slot(m, i);
    if (j < 0 || pos < 0) return cudaErrorInvalidValue;
    const Layer& L = m.layers[(size_t)i];
    // The type load_model bound must be the one config layer_types names for layer i.
    if (i < (int)m.cfg.full.size() && m.cfg.full[(size_t)i] != L.full_attn) return cudaErrorInvalidValue;
    // attn_step takes the whole Layer (q35_attn.hpp); gdn_step takes the layer's GdnWeights (q35_gdn.hpp).
    cudaError_t e = L.full_attn ? attn_step(L, ctx.kv[(size_t)j], pos, ctx.xn, ctx.mix, s)
                                : gdn_step(L.gdn, ctx.gdn[(size_t)j], ctx.xn, ctx.mix, s);
    if (e != cudaSuccess) return e;
    return kg::decoder_residual_norm(ctx.x, ctx.mix, L.post_norm, ctx.xn, 1, (int)m.cfg.hidden, Qwen35Config::kRmsNormEps, s);
}

// Sentence: then x = h + moe_i(RMSNorm(h; post_attention_layernorm)).
// Entry: ctx.xn = RMSNorm(h; post_attention_layernorm) (model_mixer_residual's exit). moe_step (router softmax,
// top 8, renormalised routed experts + sigmoid-gated shared expert) writes ctx.mix, and decoder_residual_norm adds it:
// ctx.x = h + moe. Exit: ctx.xn = the next norm of x: layer i+1's input_layernorm, or model.norm after the last layer.
template <class Ctx>
inline cudaError_t model_moe_residual(const Model& m, Ctx& ctx, int i, cudaStream_t s) {
    if (i < 0 || i >= (int)m.layers.size()) return cudaErrorInvalidValue;
    const Layer& L = m.layers[(size_t)i];
    cudaError_t e = moe_step(L, ctx.moe, ctx.xn, ctx.mix, s);
    if (e != cudaSuccess) return e;
    const float* next = i + 1 < (int)m.layers.size() ? m.layers[(size_t)i + 1].in_norm : m.final_norm;
    return kg::decoder_residual_norm(ctx.x, ctx.mix, next, ctx.xn, 1, (int)m.cfg.hidden, Qwen35Config::kRmsNormEps, s);
}

// One whole decoder layer: the two sentences above in order.
template <class Ctx>
inline cudaError_t model_layer(const Model& m, Ctx& ctx, int i, int pos, cudaStream_t s) {
    cudaError_t e = model_mixer_residual(m, ctx, i, pos, s);
    return e != cudaSuccess ? e : model_moe_residual(m, ctx, i, s);
}

// Sentence: the logits are lm_head·RMSNorm(x; model.norm), with lm_head untied from the embedding.
// Entry: ctx.xn = RMSNorm(x; model.norm) (the last model_moe_residual's exit). lm_head.weight is its own BF16
// [vocab, 2048] tensor; a pointer equal to embed_tokens would be a tied head, which this model does not have.
template <class Ctx>
inline cudaError_t model_logits(const Model& m, Ctx& ctx, cudaStream_t s) {
    if (!m.lm_head || !m.final_norm || (const void*)m.lm_head == (const void*)m.embed) return cudaErrorInvalidValue;
    return kg::bf16_gemv_fp32_mmvf(m.lm_head, ctx.xn, ctx.logits, m.cfg.vocab, m.cfg.hidden, s);
}


// The zero-centred form, end to end: decoder_pre_norm run on model.norm weights against rms_norm_zero_centred.
inline bool check_norm_kernel_form(const Model& m, std::string& err) {
    const int H = (int)m.cfg.hidden;
    auto it = m.tensors.find("model.language_model.norm.weight");
    if (it == m.tensors.end() || !it->second.bf16 || !m.final_norm) {
        err = "model.language_model.norm.weight: not loaded"; return false;
    }
    std::vector<uint16_t> w((size_t)H);
    std::vector<float> x((size_t)H), want((size_t)H), got((size_t)H);
    for (int k = 0; k < H; ++k) x[(size_t)k] = (float)((k * 37 % 101) - 50) / 17.0f;
    float* d = nullptr;
    if (cudaMemcpy(w.data(), it->second.bf16, (size_t)H * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMalloc((void**)&d, (size_t)H * 2 * sizeof(float)) != cudaSuccess) {
        err = "norm form check: device copy failed"; return false;
    }
    bool ok = cudaMemcpy(d, x.data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              kg::decoder_pre_norm(d, m.final_norm, d + H, 1, H, Qwen35Config::kRmsNormEps, 0) == cudaSuccess &&
              cudaMemcpy(got.data(), d + H, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d);
    if (!ok) { err = "norm form check: kernel launch failed"; return false; }
    // The reference is x/rms(x) * (1 + w) for weights centred near 0 and x/rms(x) * w for weights centred near 1.
    const NormScale form = m.norm_one_plus_w_measured ? model_norm_form(m) : norm_form_from_values(w.data(), (size_t)H);
    if (form == NormScale::kOnePlusW) {
        rms_norm_zero_centred(x.data(), w.data(), want.data(), H);
    } else {
        double ss = 0; for (int k = 0; k < H; ++k) ss += (double)x[(size_t)k] * x[(size_t)k];
        const float inv = (float)(1.0 / std::sqrt(ss / H + (double)Qwen35Config::kRmsNormEps));
        for (int k = 0; k < H; ++k) want[(size_t)k] = x[(size_t)k] * inv * q35_bf16_to_f32(w[(size_t)k]);
    }
    for (int k = 0; k < H; ++k) {
        const float tol = std::fabs(want[(size_t)k]) * (1.0f / 128.0f) + 1e-5f;
        if (std::fabs(got[(size_t)k] - want[(size_t)k]) > tol) {
            err = "model.norm: kernel gives " + std::to_string(got[(size_t)k]) + " at " + std::to_string(k) +
                  ", the stored-form reference is " + std::to_string(want[(size_t)k]);
            return false;
        }
    }
    return true;
}

// Every decoder norm tensor of m.tensors (input/post_attention_layernorm, model.norm, q_norm, k_norm) is read back
// (BF16 as stored, and the f32 copy rms_norm_weighted_kernel reads, eps 1e-6). Its form comes from the stored values:
//   mean near 0 -> x*(1+w): f32[k] == 1 + BF16[k] and TensorRef::scale == kOnePlusW;
//   mean near 1 -> x*w:     f32[k] ==     BF16[k] and TensorRef::scale == kRaw.
inline bool check_norm_forms(const Model& m, std::string& err) {
    std::vector<uint16_t> b;
    std::vector<float> f;
    int checked = 0;
    for (const auto& kv : m.tensors) {
        const std::string& name = kv.first;
        const TensorRef& t = kv.second;
        if (!is_zero_centred_norm(name)) continue;
        size_t n = 1;
        for (int64_t d : t.shape) n *= (size_t)d;
        if (!t.bf16 || !t.f32 || n == 0) { err = name + ": no BF16 and f32 device copies to check"; return false; }
        b.resize(n); f.resize(n);
        if (cudaMemcpy(b.data(), t.bf16, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(f.data(), t.f32, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = name + ": device read failed"; return false;
        }
        // Sentence: "Confirm this against the stored values when loading: weights centred near 0 mean (1 + w);
        // near 1 means plain w." The form is read from the stored values (the same rule settle_norm_forms applies),
        // and the f32 copy the kernels read and the scale tag must both agree with that form.
        const NormScale form = m.norm_one_plus_w_measured ? model_norm_form(m) : norm_form_from_values(b.data(), n);
        const float base = form == NormScale::kOnePlusW ? 1.0f : 0.0f;
        if (t.scale != form) {
            err = name + ": the measured norm form is " + (form == NormScale::kOnePlusW ? "x*(1+w)" : "x*w") +
                  " but TensorRef::scale says otherwise";
            return false;
        }
        for (size_t k = 0; k < n; ++k)
            if (f[k] != base + q35_bf16_to_f32(b[k])) {
                err = name + ": f32 copy is " + std::to_string(f[k]) + " at " + std::to_string(k) +
                      ", expected " + std::to_string(base + q35_bf16_to_f32(b[k]));
                return false;
            }
        ++checked;
    }
    // linear_attn.norm: never folded; the f32 copy the GDN mixer reads (Layer::gdn.norm) equals w exactly.
    int plain = 0;
    for (const auto& kv : m.tensors) {
        if (!is_plain_norm(kv.first)) continue;
        const TensorRef& t = kv.second;
        size_t n = 1;
        for (int64_t d : t.shape) n *= (size_t)d;
        if (t.scale != NormScale::kRaw || !t.bf16 || !t.f32) { err = kv.first + ": the plain-w norm is folded or not loaded"; return false; }
        b.resize(n); f.resize(n);
        if (cudaMemcpy(b.data(), t.bf16, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(f.data(), t.f32, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = kv.first + ": device read failed"; return false;
        }
        for (size_t k = 0; k < n; ++k)
            if (f[k] != q35_bf16_to_f32(b[k])) { err = kv.first + ": f32 copy differs from the plain w at " + std::to_string(k); return false; }
        bool bound = false;
        for (const Layer& L : m.layers) bound = bound || (!L.full_attn && L.gdn.norm == t.f32);
        if (!bound) { err = kv.first + ": not the norm pointer any linear_attention layer's mixer reads"; return false; }
        ++plain;
    }
    if (plain != m.n_linear) { err = "norm form check: " + std::to_string(plain) + " linear_attn.norm tensors, expected " + std::to_string(m.n_linear); return false; }
    // 40 input_layernorm + 40 post_attention_layernorm + model.norm + 10 q_norm + 10 k_norm.
    const int want = 2 * (int)m.layers.size() + 1 + 2 * m.n_full;
    if (checked != want) { err = "norm form check: " + std::to_string(checked) + " zero-centred norms loaded, expected " + std::to_string(want); return false; }
    return check_norm_kernel_form(m, err);
}
// Runs check_norm_forms once per model; later calls return its result.
inline bool ensure_norm_forms(const Model& m) {
    if (m.norm_check == 0) {
        std::string err;
        m.norm_check = check_norm_forms(m, err) ? 1 : -1;
        if (m.norm_check < 0) std::fprintf(stderr, "q35_model: %s\n", err.c_str());
    }
    return m.norm_check > 0;
}

// The whole token: embed, every layer in order (layer i at position pos), logits. ctx.logits holds the vocab logits.
template <class Ctx>
inline cudaError_t model_forward_token(const Model& m, Ctx& ctx, int32_t token, int pos, cudaStream_t s) {
    if (!ensure_norm_forms(m)) return cudaErrorInvalidValue;  // the norms' form, checked against the weights once
    cudaError_t e = model_embed(m, ctx, token, s);
    for (int i = 0; e == cudaSuccess && i < (int)m.layers.size(); ++i) e = model_layer(m, ctx, i, pos, s);
    return e != cudaSuccess ? e : model_logits(m, ctx, s);
}

// Sentence: it owns the per-layer recurrent and KV state for the session.
// ModelSession is the Ctx of model_forward_token: the residual-stream buffers, one GdnState per linear_attention
// layer (conv window + f32 recurrent state S), one KvCache per full_attention layer, the shared MoE scratch and the
// next position. The state types come from q35_gdn.hpp / q35_attn.hpp / q35_moe.hpp (which include this header), so
// they are template parameters; gdn_state_alloc / kv_cache_init / ... resolve by argument-dependent lookup.
template <class GdnStateT, class KvCacheT, class MoeScratchT>
struct ModelSession {
    float*   x = nullptr;       // [hidden] residual stream
    float*   xn = nullptr;      // [hidden] normed input of the next sub-layer
    float*   mix = nullptr;     // [hidden] sub-layer output
    float*   logits = nullptr;  // [vocab]
    int32_t* tok = nullptr;     // [1] device copy of the token
    std::vector<GdnStateT> gdn; // index = layer_slot(m, i) of a linear_attention layer
    std::vector<KvCacheT>  kv;  // index = layer_slot(m, i) of a full_attention layer
    MoeScratchT moe;
    int pos = 0, max_ctx = 0;
};

template <class G, class K, class M>
inline void session_close(ModelSession<G, K, M>& ss) {
    for (auto& g : ss.gdn) gdn_state_free(g);
    for (auto& c : ss.kv) kv_cache_free(c);
    ss.gdn.clear(); ss.kv.clear();
    cudaFree(ss.x); cudaFree(ss.xn); cudaFree(ss.mix); cudaFree(ss.logits); cudaFree(ss.tok); cudaFree(ss.moe.buf);
    ss.x = ss.xn = ss.mix = ss.logits = nullptr; ss.tok = nullptr; ss.moe.buf = nullptr; ss.moe.bytes = 0;
    ss.pos = ss.max_ctx = 0;
}

// Zeroes every layer's recurrent and KV state and rewinds to position 0 (a new conversation on the same buffers).
template <class G, class K, class M>
inline cudaError_t session_reset(ModelSession<G, K, M>& ss, cudaStream_t s) {
    for (auto& g : ss.gdn) { cudaError_t e = gdn_state_reset(g, s); if (e != cudaSuccess) return e; }
    for (auto& c : ss.kv)  { cudaError_t e = kv_cache_reset(c, s);  if (e != cudaSuccess) return e; }
    ss.pos = 0;
    return cudaSuccess;
}

// Allocates the session for model m: one GdnState per linear_attention layer and one KvCache of max_ctx positions per
// full_attention layer (counts from layer_types as load_model bound them), moe_bytes of MoE scratch
// (moe_scratch_bytes()), then zeroes the state. On failure everything allocated is released and err says why.
template <class G, class K, class M>
inline bool session_open(const Model& m, ModelSession<G, K, M>& ss, int max_ctx, size_t moe_bytes, cudaStream_t s,
                         std::string& err) {
    session_close(ss);
    int n_lin = 0, n_full = 0;
    for (const Layer& L : m.layers) (L.full_attn ? n_full : n_lin)++;
    if (max_ctx <= 0 || n_lin != m.n_linear || n_full != m.n_full) {
        err = "session_open: max_ctx " + std::to_string(max_ctx) + ", layers " + std::to_string(n_lin) + " linear / " +
              std::to_string(n_full) + " full vs model " + std::to_string(m.n_linear) + " / " + std::to_string(m.n_full);
        return false;
    }
    const size_t H = (size_t)m.cfg.hidden;
    bool ok = cudaMalloc((void**)&ss.x, H * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&ss.xn, H * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&ss.mix, H * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&ss.logits, (size_t)m.cfg.vocab * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&ss.tok, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&ss.moe.buf, moe_bytes) == cudaSuccess;
    if (!ok) { session_close(ss); err = "session_open: device buffers"; return false; }
    ss.moe.bytes = moe_bytes;
    ss.gdn.resize((size_t)n_lin);
    for (auto& g : ss.gdn)
        if (gdn_state_alloc(g) != cudaSuccess) { session_close(ss); err = "session_open: gdn_state_alloc"; return false; }
    ss.kv.resize((size_t)n_full);
    for (auto& c : ss.kv)
        if (!kv_cache_init(c, max_ctx, s, err)) { session_close(ss); err = "session_open: kv_cache_init: " + err; return false; }
    ss.max_ctx = max_ctx;
    if (session_reset(ss, s) != cudaSuccess) { session_close(ss); err = "session_open: state reset"; return false; }
    return true;
}

// One token of the session at its current position: model_forward_token, then the position advances.
// ss.logits holds the token's vocab logits.
template <class G, class K, class M>
inline cudaError_t session_step(const Model& m, ModelSession<G, K, M>& ss, int32_t token, cudaStream_t s) {
    if (ss.pos >= ss.max_ctx) return cudaErrorInvalidValue;
    cudaError_t e = model_forward_token(m, ss, token, ss.pos, s);
    if (e == cudaSuccess) ++ss.pos;
    return e;
}
#endif  // __has_include(<cuda_runtime.h>)
}  // namespace q35
}  // namespace baloon

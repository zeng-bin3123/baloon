// q35_model.hpp — shared model types for the Qwen3.5-MoE text model on the BI-V100.
// Used by q35_attn.hpp (attention conv), q35_gdn.hpp (gdn conv),
// q35_weights.cpp (weights conv) and src/driver/generate_cli.cpp (driver conv).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <map>
namespace baloon {
namespace q35 {
// NormScale: q35_weights.cpp stores how the f32 device copy was transformed.
//   none      = not a normalisation weight (e.g. large projection)
//   one_plus_w = loaded as (1 + bf16_value), folded by the loader
//   plain     = loaded as exact f32 (e.g. linear_attn.norm.weight)
enum class NormScale : int { none = 0, one_plus_w = 1, plain = 2 };

// TensorRef: an entry in Model::tensors keyed by the safetensors tensor name.
struct TensorRef {
    std::vector<int64_t> shape;
    NormScale            scale       = NormScale::none;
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
    int64_t hidden=2048, num_layers=40, vocab=248320;
    int64_t heads=16, kv_heads=2, head_dim=256, rot_dim=64;
    int64_t lk_heads=16, lv_heads=32, lk_dim=128, lv_dim=128, conv_k=4;
    int64_t experts=256, top_k=8, moe_inter=512, shared_inter=512;
    int64_t eos=248044;
    float eps=1e-6f;
    double rope_theta=1e7;
    std::vector<bool> full;
    // driver: compatibility aliases for q35_weights.cpp naming conventions
    int64_t layers=40, experts_per_tok=8, q_heads=16, rotary_dim=64;
    int64_t lin_k_heads=16, lin_k_dim=128, lin_v_heads=32, lin_v_dim=128;
};
// driver: MmapInfo for q35_weights.cpp's destroy_model (maps vector with addr/len/registered)
struct MmapInfo { void* addr=nullptr; size_t len=0; std::vector<std::pair<void*,size_t>> registered; };
struct Model {
    Config cfg;
    const uint16_t* embed      = nullptr;
    const float*    final_norm = nullptr;
    const uint16_t* lm_head   = nullptr;
    std::vector<Layer> layers;
    std::vector<void*> allocs;
    std::vector<std::pair<void*,size_t>> mmaps;
    // driver: compatibility fields for q35_weights.cpp
    std::vector<void*> dev_allocs;
    std::vector<MmapInfo> maps;
    size_t device_bytes = 0;
    int device = 0;
    // layer type counters set by load_model
    int n_full = 0;    // count of full-attention layers
    int n_linear = 0;  // count of linear-attention (GDN) layers
    // tensor registry: maps safetensors tensor name to its TensorRef
    std::map<std::string, TensorRef> tensors;
};
// driver: LoadOptions for the q35_weights.cpp overload
struct LoadOptions {};
bool load_model(const std::string& dir, Model& m, std::string& err);
bool load_model(const std::string& dir, Model& m, std::string& err, const LoadOptions& opt);
void destroy_model(Model& m);
}  // namespace q35
}  // namespace baloon

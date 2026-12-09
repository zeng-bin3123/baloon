// weight_loader.hpp - plane-by-plane segment list of a quantized tensor, the 8 MiB chunked transform loop (copy, bf16
// high half, fp16 widen) and arena placement under a skip set. Pure host code.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <string>
#include "f16_conversion.hpp"  // same directory: resolves through every forwarding copy

namespace baloon {
namespace wldr {

// Sentence: Makes include/baloon/weight_loader.hpp the one copy; this file is the canonical loader theory
// (CHUNK = 8388608 from the theory's weight_loader module; the static_assert is the proof obligation).
// src/baloon/weight_loader.hpp and future patch copies forward here.
constexpr uint64_t kChunk = 8ull << 20;      // 8 MiB
static_assert(kChunk == 8388608ull, "theory weight_loader: CHUNK = 8388608");
constexpr uint64_t kStageOut = 2 * kChunk;   // converted output of one chunk fits here for every transform

inline uint64_t chunk_len(uint64_t rem, uint64_t chunk = kChunk) { return rem < chunk ? rem : chunk; }
inline uint64_t src_scale_bytes(uint64_t sb, bool fp16) { return fp16 ? sb / 2 : sb; }
inline uint64_t align_up256(uint64_t n) { return (n + 255) / 256 * 256; }

enum class Xform : uint8_t { Copy = 0, WidenF16 = 1, Bf16High = 2 };
struct Seg { uint64_t src_off, dst_off, src_bytes, dst_bytes; Xform x; };

// Quantized tensor = codes | scales | offsets. If fp16 the source scale plane is half size and widened to f32.
// Returns false (and leaves segs empty) for an odd fp16 scale plane.
inline bool plan_quantized(uint64_t cb, uint64_t sb, uint64_t ob, bool fp16, std::vector<Seg>& segs) {
    segs.clear();
    if (fp16 && (sb % 2) != 0) return false;
    const uint64_t ss = src_scale_bytes(sb, fp16);
    segs.push_back({0, 0, cb, cb, Xform::Copy});
    segs.push_back({cb, cb, ss, sb, fp16 ? Xform::WidenF16 : Xform::Copy});
    segs.push_back({cb + ss, cb + sb, ob, ob, Xform::Copy});
    return true;
}
inline uint64_t seg_src_total(const std::vector<Seg>& s) { uint64_t t = 0; for (auto& g : s) t += g.src_bytes; return t; }
inline uint64_t seg_dst_total(const std::vector<Seg>& s) { uint64_t t = 0; for (auto& g : s) t += g.dst_bytes; return t; }

// A promoted tensor (bf16/f16 held in f32 in the source) is 4*elems in and 2*elems out.
inline bool promoted_ok(uint64_t elems, uint64_t src, uint64_t dst) { return src == elems * 4 && dst == elems * 2 && dst * 2 == src; }

// Chunked transform. Returns bytes written, or UINT64_MAX when the span does not divide the element size.
// `chunk` must be a multiple of 4 (so no chunk splits an element); defaults to the 8 MiB production size.
inline uint64_t transform_chunked(Xform x, const uint8_t* src, uint64_t src_bytes, uint8_t* dst, uint64_t chunk = kChunk) {
    if (chunk == 0 || chunk % 4 != 0) return UINT64_MAX;
    if (x == Xform::Bf16High && src_bytes % 4 != 0) return UINT64_MAX;
    if (x == Xform::WidenF16 && src_bytes % 2 != 0) return UINT64_MAX;
    uint64_t done = 0, out = 0;
    while (done < src_bytes) {
        const uint64_t n = chunk_len(src_bytes - done, chunk);
        switch (x) {
            case Xform::Copy: std::memcpy(dst + out, src + done, n); out += n; break;
            case Xform::Bf16High:
                for (uint64_t i = 0; i < n / 4; ++i) {  // high 16 bits of each little-endian f32
                    dst[out + 2 * i] = src[done + 4 * i + 2];
                    dst[out + 2 * i + 1] = src[done + 4 * i + 3];
                }
                out += n / 4 * 2; break;
            case Xform::WidenF16:
                for (uint64_t i = 0; i < n / 2; ++i) {
                    const uint16_t h = (uint16_t)(src[done + 2 * i] | (src[done + 2 * i + 1] << 8));
                    const float f = f16::half_to_float(h);
                    std::memcpy(dst + out + 4 * i, &f, 4);
                }
                out += n / 2 * 4; break;
        }
        done += n;
    }
    return out;
}

// Arena placement: kept tensors are re-placed in index order at 256-byte alignment.
struct Placement { std::vector<uint64_t> off; uint64_t total = 0; };
inline Placement place(const std::vector<uint64_t>& sizes, const std::vector<bool>& skip) {
    Placement p; p.off.assign(sizes.size(), UINT64_MAX);
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (i < skip.size() && skip[i]) continue;
        p.off[i] = p.total;
        p.total += align_up256(sizes[i]);
    }
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
// Text-path tensor groups of the BF16 checkpoint in /tmp/model, spelled as its safetensors headers write them.
// Scope says which layers carry the group; dims is the stored shape (dtype BF16 for every group).
namespace wgroups {

enum class Scope : uint8_t { Global = 0, All = 1, Linear = 2, Full = 3, Mtp = 4 };
struct Group { const char* name; Scope scope; int nd; int64_t d[3]; };

static const Group kTextGroups[] = {
    { "lm_head.weight",                                              Scope::Global, 2, {248320, 2048, 0} },
    { "model.language_model.embed_tokens.weight",                           Scope::Global, 2, {248320, 2048, 0} },
    { "model.language_model.norm.weight",                                   Scope::Global, 1, {2048, 0, 0} },
    { "model.language_model.layers.{i}.input_layernorm.weight",             Scope::All,    1, {2048, 0, 0} },
    { "model.language_model.layers.{i}.post_attention_layernorm.weight",    Scope::All,    1, {2048, 0, 0} },
    { "model.language_model.layers.{i}.mlp.gate.weight",                    Scope::All,    2, {256, 2048, 0} },
    { "model.language_model.layers.{i}.mlp.experts.gate_up_proj",           Scope::All,    3, {256, 1024, 2048} },
    { "model.language_model.layers.{i}.mlp.experts.down_proj",              Scope::All,    3, {256, 2048, 512} },
    { "model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight", Scope::All,    2, {512, 2048, 0} },
    { "model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight",   Scope::All,    2, {512, 2048, 0} },
    { "model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight", Scope::All,    2, {2048, 512, 0} },
    { "model.language_model.layers.{i}.mlp.shared_expert_gate.weight",      Scope::All,    2, {1, 2048, 0} },
    { "model.language_model.layers.{i}.linear_attn.A_log",                  Scope::Linear, 1, {32, 0, 0} },
    { "model.language_model.layers.{i}.linear_attn.dt_bias",                Scope::Linear, 1, {32, 0, 0} },
    { "model.language_model.layers.{i}.linear_attn.conv1d.weight",          Scope::Linear, 3, {8192, 1, 4} },
    { "model.language_model.layers.{i}.linear_attn.in_proj_a.weight",       Scope::Linear, 2, {32, 2048, 0} },
    { "model.language_model.layers.{i}.linear_attn.in_proj_b.weight",       Scope::Linear, 2, {32, 2048, 0} },
    { "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight",     Scope::Linear, 2, {8192, 2048, 0} },
    { "model.language_model.layers.{i}.linear_attn.in_proj_z.weight",       Scope::Linear, 2, {4096, 2048, 0} },
    { "model.language_model.layers.{i}.linear_attn.norm.weight",            Scope::Linear, 1, {128, 0, 0} },
    { "model.language_model.layers.{i}.linear_attn.out_proj.weight",        Scope::Linear, 2, {2048, 4096, 0} },
    { "model.language_model.layers.{i}.self_attn.q_proj.weight",            Scope::Full,   2, {8192, 2048, 0} },
    { "model.language_model.layers.{i}.self_attn.k_proj.weight",            Scope::Full,   2, {512, 2048, 0} },
    { "model.language_model.layers.{i}.self_attn.v_proj.weight",            Scope::Full,   2, {512, 2048, 0} },
    { "model.language_model.layers.{i}.self_attn.q_norm.weight",            Scope::Full,   1, {256, 0, 0} },
    { "model.language_model.layers.{i}.self_attn.k_norm.weight",            Scope::Full,   1, {256, 0, 0} },
    { "model.language_model.layers.{i}.self_attn.o_proj.weight",            Scope::Full,   2, {2048, 4096, 0} },
    { "mtp.fc.weight",                                               Scope::Global, 2, {2048, 4096, 0} },
    { "mtp.norm.weight",                                             Scope::Global, 1, {2048, 0, 0} },
    { "mtp.pre_fc_norm_embedding.weight",                            Scope::Global, 1, {2048, 0, 0} },
    { "mtp.pre_fc_norm_hidden.weight",                               Scope::Global, 1, {2048, 0, 0} },
    { "mtp.layers.{i}.input_layernorm.weight",                       Scope::Mtp,    1, {2048, 0, 0} },
    { "mtp.layers.{i}.post_attention_layernorm.weight",              Scope::Mtp,    1, {2048, 0, 0} },
    { "mtp.layers.{i}.mlp.gate.weight",                              Scope::Mtp,    2, {256, 2048, 0} },
    { "mtp.layers.{i}.mlp.experts.gate_up_proj",                     Scope::Mtp,    3, {256, 1024, 2048} },
    { "mtp.layers.{i}.mlp.experts.down_proj",                        Scope::Mtp,    3, {256, 2048, 512} },
    { "mtp.layers.{i}.mlp.shared_expert.gate_proj.weight",           Scope::Mtp,    2, {512, 2048, 0} },
    { "mtp.layers.{i}.mlp.shared_expert.up_proj.weight",             Scope::Mtp,    2, {512, 2048, 0} },
    { "mtp.layers.{i}.mlp.shared_expert.down_proj.weight",           Scope::Mtp,    2, {2048, 512, 0} },
    { "mtp.layers.{i}.mlp.shared_expert_gate.weight",                Scope::Mtp,    2, {1, 2048, 0} },
    { "mtp.layers.{i}.self_attn.q_proj.weight",                      Scope::Mtp,    2, {8192, 2048, 0} },
    { "mtp.layers.{i}.self_attn.k_proj.weight",                      Scope::Mtp,    2, {512, 2048, 0} },
    { "mtp.layers.{i}.self_attn.v_proj.weight",                      Scope::Mtp,    2, {512, 2048, 0} },
    { "mtp.layers.{i}.self_attn.q_norm.weight",                      Scope::Mtp,    1, {256, 0, 0} },
    { "mtp.layers.{i}.self_attn.k_norm.weight",                      Scope::Mtp,    1, {256, 0, 0} },
    { "mtp.layers.{i}.self_attn.o_proj.weight",                      Scope::Mtp,    2, {2048, 4096, 0} },
};
constexpr int kTextGroupCount = (int)(sizeof(kTextGroups) / sizeof(kTextGroups[0]));

inline uint64_t group_elems(const Group& g) { uint64_t n = 1; for (int k = 0; k < g.nd; ++k) n *= (uint64_t)g.d[k]; return n; }
inline uint64_t group_bf16_bytes(const Group& g) { return group_elems(g) * 2; }

// The concrete tensor name of a group at layer i ("{i}" replaced); global groups ignore i.
inline std::string concrete_name(const Group& g, int i) {
    std::string n = g.name;
    const size_t b = n.find("{i}");
    if (b != std::string::npos) n.replace(b, 3, std::to_string(i));
    return n;
}

// Index of the group a concrete name belongs to, and its layer (-1 for global groups); -1 if none.
inline int find_group(const std::string& name, int* layer) {
    for (int g = 0; g < kTextGroupCount; ++g) {
        const char* t = kTextGroups[g].name;
        const char* ph = std::strstr(t, "{i}");
        if (!ph) { if (name == t) { if (layer) *layer = -1; return g; } continue; }
        const size_t plen = (size_t)(ph - t);
        if (name.size() <= plen || name.compare(0, plen, t, plen) != 0) continue;
        const char* r = name.c_str() + plen; const char* rp = r; int v = 0;
        while (*rp >= '0' && *rp <= '9') v = v * 10 + (*rp++ - '0');
        if (rp != r && std::strcmp(rp, ph + 3) == 0) { if (layer) *layer = v; return g; }
    }
    return -1;
}

// Layer i is a full-attention layer iff i % interval == interval - 1 (interval 4: layers 3, 7, ..., 39).
inline bool is_full_layer(int i, int interval) { return interval > 0 && i >= 0 && i % interval == interval - 1; }

// Whether group g has a tensor at layer i: linear_attn groups only on i % 4 != 3, self_attn groups only on
// i % 4 == 3, layer-wide groups on every text layer, mtp groups on mtp layers, global groups once (i = -1).
inline bool present(const Group& g, int i, int layers, int interval, int mtp_layers) {
    switch (g.scope) {
        case Scope::Global: return i < 0;
        case Scope::All:    return i >= 0 && i < layers;
        case Scope::Linear: return i >= 0 && i < layers && !is_full_layer(i, interval);
        case Scope::Full:   return i >= 0 && i < layers && is_full_layer(i, interval);
        case Scope::Mtp:    return i >= 0 && i < mtp_layers;
    }
    return false;
}

// Every concrete text-path tensor name the checkpoint must hold for this config.
inline std::vector<std::string> expected_names(int layers, int interval, int mtp_layers) {
    std::vector<std::string> out;
    for (int g = 0; g < kTextGroupCount; ++g) {
        const Group& G = kTextGroups[g];
        if (G.scope == Scope::Global) { out.push_back(G.name); continue; }
        const int n = G.scope == Scope::Mtp ? mtp_layers : layers;
        for (int i = 0; i < n; ++i) if (present(G, i, layers, interval, mtp_layers)) out.push_back(concrete_name(G, i));
    }
    return out;
}

// The table uses canonical "model.language_model.*"; the checkpoint's safetensors headers write
// the compact prefix "model.language_model.*".  checkpoint_spelling converts canonical → checkpoint.
inline std::string checkpoint_spelling(const std::string& n) {
    static const char kCanon[]  = "model.language_model.";
    static const char kCompact[] = "model.language_model.";
    if (n.compare(0, sizeof(kCanon) - 1, kCanon) == 0) return std::string(kCompact) + n.substr(sizeof(kCanon) - 1);
    return n;
}

// A stored tensor is accepted only as BF16 with exactly the group's shape. The routed experts in particular are
// the stacked [256,1024,2048] / [256,2048,512] tensors, not per-expert or quantized blobs.
inline bool stored_ok(const Group& g, const char* dtype, const std::vector<int64_t>& shape) {
    if (!dtype || std::strcmp(dtype, "BF16") != 0) return false;
    if ((int)shape.size() != g.nd) return false;
    for (int k = 0; k < g.nd; ++k) if (shape[(size_t)k] != g.d[k]) return false;
    return true;
}

// Sentence: "fails loudly on a mismatch" — names the tensor, the expected BF16 shape of its group and the
// dtype/shape the header actually stores, so a wrong checkpoint is diagnosed from the one error line.
inline std::string mismatch_text(const Group& g, const char* dtype, const std::vector<int64_t>& shape) {
    auto dims = [](const int64_t* d, int n) {
        std::string t = "[";
        for (int k = 0; k < n; ++k) { if (k) t += ","; t += std::to_string(d[k]); }
        return t + "]";
    };
    std::string want = "BF16 " + dims(g.d, g.nd);
    std::string got  = std::string(dtype ? dtype : "?") + " " + dims(shape.data(), (int)shape.size());
    return std::string("expected ") + want + ", header stores " + got;
}

// Every text-path group is moved to the device as-is: the bytes on disk are the bytes the kernels read.
inline Xform load_xform(const Group&) { return Xform::Copy; }

// Sentence: the same rule (x*(1+w), eps 1e-6, via rms_norm_weighted_kernel) applies to
// model.language_model.norm and self_attn.q_norm / self_attn.k_norm — all three are listed here
// alongside input/post_attention_layernorm as the five zero-centred groups that use 1+w.
// RMSNorms of this model scale by (1 + w): input/post_attention_layernorm, model.language_model.norm, q_norm/k_norm and the
// mtp norms. linear_attn.norm scales by plain w and is never folded.
inline bool is_one_plus_w_norm(const Group& g) {
    const char* n = g.name;
    if (std::strstr(n, "linear_attn.norm")) return false;
    return std::strstr(n, "layernorm.weight") || std::strstr(n, "q_norm.weight") || std::strstr(n, "k_norm.weight") ||
           std::strcmp(n, "model.language_model.norm.weight") == 0 || std::strcmp(n, "mtp.norm.weight") == 0 ||
           std::strstr(n, "mtp.pre_fc_norm_");
}

// Optional fold for norm kernels that apply plain w: out[k] = 1 + bf16(w[k]), computed in f32.
inline void fold_one_plus_w(const uint16_t* w_bf16, uint64_t n, float* out) {
    for (uint64_t k = 0; k < n; ++k) {
        const uint32_t bits = (uint32_t)w_bf16[k] << 16;
        float f; std::memcpy(&f, &bits, 4);
        out[k] = 1.0f + f;
    }
}

// model.visual.* (the image encoder) is not part of the text-only e2e run and is never loaded.
inline bool is_visual(const std::string& name) { return name.compare(0, 13, "model.visual.") == 0; }

}  // namespace wgroups

}  // namespace wldr
}  // namespace baloon

// src/baloon/weight_loader.hpp includes this file with sf_group_norm_scale #defined to another name: the
// definition below is then renamed and the name itself left undefined. Record it, so safetensors_loader.hpp
// (whose own definition the same guard skips) defines the name.
#ifdef sf_group_norm_scale
#define BALOON_SF_GROUP_NORM_SCALE_RENAMED
#endif
// sf_group_norm_scale is used by q35_weights.cpp as sf::sf_group_norm_scale.
// It returns 1 (NORM_SCALE_ONE_PLUS_W) for weight groups that use 1+w centring, 0 otherwise.
// Logic mirrors wldr::wgroups::is_one_plus_w_norm but works on template strings from kSfTextGroups.
// Guard against redefinition when safetensors_loader.hpp also defines this function.
#ifndef BALOON_SF_GROUP_NORM_SCALE_DEFINED
#define BALOON_SF_GROUP_NORM_SCALE_DEFINED
namespace baloon { namespace sf {
inline int sf_group_norm_scale(const char* tmpl) {
    if (!tmpl || std::strstr(tmpl, "linear_attn.norm")) return 0;
    return (std::strstr(tmpl, "layernorm.weight") || std::strstr(tmpl, "q_norm.weight") ||
            std::strstr(tmpl, "k_norm.weight") || std::strstr(tmpl, ".norm.weight") ||
            std::strstr(tmpl, "mtp.pre_fc_norm_")) ? 1 : 0;
}
} }  // namespace baloon::sf
#endif  // BALOON_SF_GROUP_NORM_SCALE_DEFINED

// src/baloon/weight_loader.hpp includes this file with sf_group_norm_scale #defined to another name, so the
// definition above takes that name; its guard also skips safetensors_loader.hpp's definition, which left
// sf::sf_group_norm_scale undefined for q35_weights.cpp. While the rename is in force: bind the renamed
// function (the call below is renamed with it), lift the rename to define the name itself, then restore it.
#if defined(sf_group_norm_scale) && !defined(BALOON_SF_GROUP_NORM_SCALE_FORWARDED)
#define BALOON_SF_GROUP_NORM_SCALE_FORWARDED
namespace baloon { namespace sf {
inline int sf_group_norm_scale_renamed_(const char* tmpl) { return sf_group_norm_scale(tmpl); }
} }  // namespace baloon::sf
#pragma push_macro("sf_group_norm_scale")
#undef sf_group_norm_scale
namespace baloon { namespace sf {
inline int sf_group_norm_scale(const char* tmpl) { return sf_group_norm_scale_renamed_(tmpl); }
} }  // namespace baloon::sf
#pragma pop_macro("sf_group_norm_scale")
#endif  // BALOON_SF_GROUP_NORM_SCALE_FORWARDED

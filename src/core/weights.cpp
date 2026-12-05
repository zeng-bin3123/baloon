// weights.cpp - host model of the dense-weight loader (see core_weights.hpp).
#include "baloon/core_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <sstream>

#include "baloon/f16_conversion.hpp"

namespace baloon {
namespace core {
namespace weights_impl {

// Short local names for the loader's vocabulary (type aliases and the staging chunk size).
using Conv = WConv;
using IndexRow = WIndexRow;
using Seg = WSeg;
[[maybe_unused]] static constexpr uint64_t CHUNK = kWeightChunk;

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

static std::string file_name(const std::string& dir, const std::string& f) {
    if (dir.empty()) return f;
    return dir.back() == '/' ? dir + f : dir + "/" + f;
}

static bool read_at(std::FILE* f, uint64_t off, uint64_t n, uint8_t* buf) {
    if (n == 0) return true;
    if (std::fseek(f, (long)off, SEEK_SET) != 0) return false;
    return std::fread(buf, 1, (size_t)n, f) == (size_t)n;
}

static void set_err(std::string* e, const std::string& m) { if (e) *e = m; }

}  // namespace weights_impl
using namespace weights_impl;

// Sentence: parses each index.txt line into a named WIndexRow with source byte range, destination size, quantization plane sizes (codes/scales/offset), and the fp16 scale flag.
bool parse_index(const std::string& text, std::vector<WIndexRow>& rows, std::string* err) {
    rows.clear();
    std::istringstream in(text);
    std::string line;
    int ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        WIndexRow r;
        unsigned long long so, sb, db, c, s, o;
        int fp16;
        if (!(ls >> r.name >> r.kind >> so >> sb >> db >> c >> s >> o >> fp16) || (fp16 != 0 && fp16 != 1)) {
            set_err(err, "bad index line " + std::to_string(ln));
            return false;
        }
        r.src_off = so; r.src_bytes = sb; r.dst_bytes = db; r.codes = c; r.scales = s; r.offset = o;
        r.scales_fp16 = fp16 == 1;
        r.engine_kind = map_kind(r.kind);
        rows.push_back(std::move(r));
    }
    return true;
}

// Sentence: splits each tensor row plane by plane into segments — codes, scales (copied or fp16-widened to f32), and offset — checking that the segment byte totals match the index src_bytes and dst_bytes.
bool plan_segments(const WIndexRow& r, std::vector<WSeg>& segs) {
    segs.clear();
    const bool quantized = r.codes != 0 || r.scales != 0 || r.offset != 0;
    if (quantized) {
        if (r.scales_fp16 && r.scales % 2 != 0) return false;           // an fp16 plane has whole elements
        const uint64_t src_scales = r.scales_fp16 ? r.scales / 2 : r.scales;   // half as large in the pack
        const uint64_t src_total = r.codes + src_scales + r.offset, dst_total = r.codes + r.scales + r.offset;
        if (src_total != r.src_bytes || dst_total != r.dst_bytes) return false;   // checked before any byte moves
        uint64_t so = r.src_off, d = 0;
        segs.push_back({so, d, r.codes, r.codes, WConv::Copy});
        so += r.codes; d += r.codes;
        segs.push_back({so, d, src_scales, r.scales, r.scales_fp16 ? WConv::WidenF16 : WConv::Copy});
        so += src_scales; d += r.scales;
        segs.push_back({so, d, r.offset, r.offset, WConv::Copy});
        return true;
    }
    const WConv c = conv_for(is_raw16(r.kind), r.kind);
    uint64_t want_dst = r.src_bytes;
    if (c == WConv::Bf16High || c == WConv::ToF16) {
        if (r.src_bytes % 4 != 0) return false;
        want_dst = r.src_bytes / 2;                                       // 4 B/elem in, 2 B/elem out
    }
    if (want_dst != r.dst_bytes) return false;
    segs.push_back({r.src_off, 0, r.src_bytes, r.dst_bytes, c});
    return true;
}

// Sentence: converting BF16 high-halves and widening fp16 scale planes.
uint64_t convert_segment(const WSeg& s, const WReader& read, uint8_t* dst, uint64_t dst_cap, uint64_t chunk) {
    if (!dst || s.dst_off + s.dst_bytes > dst_cap || chunk == 0) return UINT64_MAX;
    // Chunks never split an element: round the chunk down to the element group of the conversion.
    const uint64_t group = (s.conv == WConv::Copy) ? 1 : (s.conv == WConv::WidenF16 ? 2 : 4);
    uint64_t step = chunk - chunk % group;
    if (step == 0) step = group;
    if (s.conv != WConv::Copy && s.src_bytes % group != 0) return UINT64_MAX;
    std::vector<uint8_t> buf((size_t)std::min<uint64_t>(step, s.src_bytes ? s.src_bytes : 1));
    uint64_t done = 0, out = 0;
    while (done < s.src_bytes) {
        const uint64_t n = std::min<uint64_t>(step, s.src_bytes - done);
        if (!read(s.src_off + done, n, buf.data())) return UINT64_MAX;
        uint8_t* o = dst + s.dst_off + out;
        switch (s.conv) {
            case WConv::Copy: std::memcpy(o, buf.data(), (size_t)n); out += n; break;
            case WConv::WidenF16:
                for (uint64_t i = 0; i < n / 2; ++i) {
                    uint16_t h; std::memcpy(&h, buf.data() + 2 * i, 2);
                    const float f = f16::half_to_float(h);
                    std::memcpy(o + 4 * i, &f, 4);
                }
                out += 4 * (n / 2);
                break;
            case WConv::Bf16High:
                for (uint64_t i = 0; i < n / 4; ++i) {
                    float f; std::memcpy(&f, buf.data() + 4 * i, 4);
                    const uint16_t h = f16::float_high_half(f);
                    std::memcpy(o + 2 * i, &h, 2);
                }
                out += 2 * (n / 4);
                break;
            case WConv::ToF16:
                for (uint64_t i = 0; i < n / 4; ++i) {
                    float f; std::memcpy(&f, buf.data() + 4 * i, 4);
                    const uint16_t h = f16::float_to_half(f);
                    std::memcpy(o + 2 * i, &h, 2);
                }
                out += 2 * (n / 4);
                break;
        }
        done += n;
    }
    return out == s.dst_bytes ? out : UINT64_MAX;
}

// Sentence: placing each tensor at a 256-byte-aligned cursor with optional skip-set compaction.
bool WeightTable::place(const std::string& index_text, const std::set<std::string>& skip, std::string* err) {
    rows_.clear(); pool_ = 0;
    if (!parse_index(index_text, rows_, err)) return false;
    uint64_t at = 0;
    for (auto& r : rows_) {
        if (skip.count(r.name)) { r.placed = false; continue; }          // compaction: skipped rows take no space
        r.placed = true;
        r.arena_off = at;
        at += weight_align256(r.dst_bytes);
    }
    pool_ = at;
    return true;
}

const WIndexRow* WeightTable::find(const std::string& name) const {
    for (auto& r : rows_) if (r.name == name && r.placed) return &r;
    return nullptr;
}

// Sentence: streams the rows of weights.bin named by index.txt into the arena in 8-MiB chunks (CHUNK = 8388608).
bool WeightTable::load_from(const std::string& index_text, const WReader& read, uint8_t* arena, uint64_t arena_bytes,
                            const std::set<std::string>& skip, std::string* err) {
    if (!place(index_text, skip, err)) return false;
    if (!(pool_ <= arena_bytes)) { set_err(err, "arena smaller than the weight pool"); return false; }
    const double t0 = weights_impl::now_ms();
    for (auto& r : rows_) {
        if (!r.placed) continue;
        std::vector<WSeg> segs;
        if (!plan_segments(r, segs)) { set_err(err, "segment totals disagree with the index for " + r.name); return false; }
        for (auto s : segs) {
            s.dst_off += r.arena_off;
            if (s.dst_bytes == 0 && s.src_bytes == 0) continue;
            if (convert_segment(s, read, arena, arena_bytes) == UINT64_MAX) { set_err(err, "read/convert failed for " + r.name); return false; }
        }
    }
    last_ms_ = weights_impl::now_ms() - t0;
    return true;
}

// Sentence: opens dir/index.txt and dir/weights.bin, reads all BF16 dense weights into the arena via load_from, closing both files whether or not the load succeeds.
bool WeightTable::load(const std::string& dir, uint8_t* arena, uint64_t arena_bytes, const std::set<std::string>& skip,
                       std::string* err) {
    std::FILE* fi = std::fopen(file_name(dir, "index.txt").c_str(), "rb");
    if (!fi) { set_err(err, "cannot open index.txt"); return false; }
    std::string text;
    char tmp[4096];
    size_t n;
    while ((n = std::fread(tmp, 1, sizeof tmp, fi)) > 0) text.append(tmp, n);
    std::fclose(fi);
    std::FILE* fp = std::fopen(file_name(dir, "weights.bin").c_str(), "rb");
    if (!fp) { set_err(err, "cannot open weights.bin"); return false; }
    WReader rd = [fp](uint64_t off, uint64_t len, uint8_t* buf) { return read_at(fp, off, len, buf); };
    const bool ok = load_from(text, rd, arena, arena_bytes, skip, err);
    std::fclose(fp);
    return ok;
}

uint64_t WeightTable::pool_bytes() const { return pool_; }

// ---- the model's tensor groups -------------------------------------------------------------------------------------

namespace weights_impl {

// The text between the braces of "key": { ... } (brace-matched, strings skipped); empty when absent.
static std::string json_object(const std::string& s, const std::string& key) {
    const size_t k = s.find("\"" + key + "\"");
    if (k == std::string::npos) return {};
    const size_t open = s.find('{', k);
    if (open == std::string::npos) return {};
    int depth = 0;
    bool in_str = false;
    for (size_t p = open; p < s.size(); ++p) {
        const char c = s[p];
        if (in_str) { if (c == '\\') ++p; else if (c == '"') in_str = false; continue; }
        if (c == '"') in_str = true;
        else if (c == '{') ++depth;
        else if (c == '}' && --depth == 0) return s.substr(open, p - open + 1);
    }
    return {};
}

// Integer value of "key": N at nesting depth 1 of obj; false when absent.
static bool json_int(const std::string& obj, const std::string& key, int64_t* out) {
    const std::string pat = "\"" + key + "\"";
    int depth = 0;
    bool in_str = false;
    for (size_t p = 0; p < obj.size(); ++p) {
        const char c = obj[p];
        if (in_str) { if (c == '\\') ++p; else if (c == '"') in_str = false; continue; }
        if (c == '{' || c == '[') { ++depth; continue; }
        if (c == '}' || c == ']') { --depth; continue; }
        if (c != '"') continue;
        if (depth == 1 && obj.compare(p, pat.size(), pat) == 0) {
            size_t q = p + pat.size();
            while (q < obj.size() && (obj[q] == ' ' || obj[q] == ':' || obj[q] == '\t' || obj[q] == '\n')) ++q;
            char* end = nullptr;
            const long long v = std::strtoll(obj.c_str() + q, &end, 10);
            if (end == obj.c_str() + q) return false;
            *out = v;
            return true;
        }
        in_str = true;
    }
    return false;
}

static uint64_t numel(const std::vector<int64_t>& shape) {
    uint64_t n = 1;
    for (int64_t v : shape) n *= (uint64_t)v;
    return n;
}

static bool raw_bf16(const WIndexRow& r) {
    return r.engine_kind == 1 && r.codes == 0 && r.scales == 0 && r.offset == 0 && (is_raw16(r.kind) || r.kind == 1);
}

static const WGroupSpec* find_spec(const std::vector<WGroupSpec>& specs, const std::string& templ) {
    for (const auto& g : specs) if (g.templ == templ) return &g;
    return nullptr;
}

}  // namespace weights_impl

// Sentence: the dims are read from config.json's text_config and vision_config, so every shape below is the model's.
bool parse_model_dims(const std::string& config_json, WModelDims* d, std::string* err) {
    if (!d) return false;
    *d = WModelDims{};
    std::string text = json_object(config_json, "text_config");
    if (text.empty()) text = config_json;                     // a text-only config keeps the keys at the top level
    const std::string vis = json_object(config_json, "vision_config");
    struct K { const char* key; int64_t* dst; };
    const K required[] = {
        {"num_hidden_layers", &d->layers}, {"full_attention_interval", &d->full_attention_interval},
        {"hidden_size", &d->hidden}, {"vocab_size", &d->vocab}, {"num_experts", &d->experts},
        {"moe_intermediate_size", &d->moe_inter}, {"shared_expert_intermediate_size", &d->shared_inter},
        {"num_attention_heads", &d->heads}, {"num_key_value_heads", &d->kv_heads}, {"head_dim", &d->head_dim},
        {"linear_num_key_heads", &d->lin_k_heads}, {"linear_num_value_heads", &d->lin_v_heads},
        {"linear_key_head_dim", &d->lin_k_dim}, {"linear_value_head_dim", &d->lin_v_dim},
        {"linear_conv_kernel_dim", &d->conv_kernel},
    };
    for (const K& k : required)
        if (!json_int(text, k.key, k.dst) || *k.dst <= 0) { set_err(err, std::string("config.json lacks text_config.") + k.key); return false; }
    json_int(text, "mtp_num_hidden_layers", &d->mtp_layers);
    if (!vis.empty()) {
        const K vk[] = {
            {"depth", &d->vit_depth}, {"hidden_size", &d->vit_hidden}, {"intermediate_size", &d->vit_inter},
            {"in_channels", &d->vit_in_ch}, {"patch_size", &d->vit_patch}, {"temporal_patch_size", &d->vit_tpatch},
            {"num_position_embeddings", &d->vit_pos}, {"spatial_merge_size", &d->vit_merge},
            {"out_hidden_size", &d->vit_out},
        };
        for (const K& k : vk) json_int(vis, k.key, k.dst);
    }
    return true;
}

std::string expand_group(const std::string& templ, int64_t i) {
    std::string out = templ;
    const std::string idx = std::to_string(i);
    for (size_t p = out.find("{i}"); p != std::string::npos; p = out.find("{i}", p + idx.size())) out.replace(p, 3, idx);
    return out;
}

// Sentence: layers 3, 7, ..., 39 are full attention (QSA) and the others linear attention (GDN), from full_attention_interval.
bool is_full_attention_layer(const WModelDims& d, int64_t i) {
    return d.full_attention_interval > 0 && (i + 1) % d.full_attention_interval == 0;
}

std::vector<int64_t> group_layers(const WGroupSpec& g, const WModelDims& d) {
    std::vector<int64_t> out;
    if (g.layers == WLayerKind::None) { out.push_back(-1); return out; }
    const int64_t n = g.set == WGroupSet::Mtp ? d.mtp_layers : (g.set == WGroupSet::Vision ? d.vit_depth : d.layers);
    for (int64_t i = 0; i < n; ++i) {
        const bool full = g.set == WGroupSet::Mtp || is_full_attention_layer(d, i);   // the MTP layer is full attention
        if (g.layers == WLayerKind::All || (g.layers == WLayerKind::Full && full) || (g.layers == WLayerKind::Linear && !full))
            out.push_back(i);
    }
    return out;
}

std::vector<WGroupSpec> weight_group_specs(const WModelDims& d) {
    using S = WGroupSet;
    using L = WLayerKind;
    const int64_t h = d.hidden;
    const int64_t conv_ch = 2 * d.lin_k_heads * d.lin_k_dim + d.lin_v_heads * d.lin_v_dim;   // q, k, v channels
    const int64_t lin_v = d.lin_v_heads * d.lin_v_dim;
    const int64_t q_out = 2 * d.heads * d.head_dim;            // query and its output gate (attn_output_gate)
    const int64_t kv_out = d.kv_heads * d.head_dim;
    const int64_t attn_out = d.heads * d.head_dim;
    std::vector<WGroupSpec> g;
    auto add = [&](S set, L layers, const std::string& templ, std::vector<int64_t> shape) {
        g.push_back({templ, set, layers, std::move(shape)});
    };
    // Sentence: one text decoder layer i — its two RMS norms, GDN (linear) or QSA (full) attention, and the MoE FFN;
    //   every group is named in full so the loader's table is the model's tensor list.
    add(S::Text, L::None, "model.language_model.embed_tokens.weight", {d.vocab, h});
    add(S::Text, L::All, "model.language_model.layers.{i}.input_layernorm.weight", {h});
    add(S::Text, L::All, "model.language_model.layers.{i}.post_attention_layernorm.weight", {h});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.A_log", {d.lin_v_heads});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.dt_bias", {d.lin_v_heads});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.conv1d.weight", {conv_ch, 1, d.conv_kernel});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.in_proj_a.weight", {d.lin_v_heads, h});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.in_proj_b.weight", {d.lin_v_heads, h});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight", {conv_ch, h});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.in_proj_z.weight", {lin_v, h});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.norm.weight", {d.lin_v_dim});
    add(S::Text, L::Linear, "model.language_model.layers.{i}.linear_attn.out_proj.weight", {h, lin_v});
    add(S::Text, L::Full, "model.language_model.layers.{i}.self_attn.q_proj.weight", {q_out, h});
    add(S::Text, L::Full, "model.language_model.layers.{i}.self_attn.k_proj.weight", {kv_out, h});
    add(S::Text, L::Full, "model.language_model.layers.{i}.self_attn.v_proj.weight", {kv_out, h});
    add(S::Text, L::Full, "model.language_model.layers.{i}.self_attn.q_norm.weight", {d.head_dim});
    add(S::Text, L::Full, "model.language_model.layers.{i}.self_attn.k_norm.weight", {d.head_dim});
    add(S::Text, L::Full, "model.language_model.layers.{i}.self_attn.o_proj.weight", {h, attn_out});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.gate.weight", {d.experts, h});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.experts.gate_up_proj", {d.experts, 2 * d.moe_inter, h});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.experts.down_proj", {d.experts, h, d.moe_inter});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.shared_expert_gate.weight", {1, h});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight", {d.shared_inter, h});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight", {d.shared_inter, h});
    add(S::Text, L::All, "model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight", {h, d.shared_inter});
    // Sentence: the text path ends with the final norm and lm_head.
    add(S::Text, L::None, "model.language_model.norm.weight", {h});
    add(S::Text, L::None, "lm_head.weight", {d.vocab, h});
    // Sentence: the MTP head — fc over [embedding ; hidden], its pre-fc norms, its full-attention decoder layer(s) with
    //   their own input/post-attention norms, and its final norm.
    if (d.mtp_layers > 0) {
        add(S::Mtp, L::None, "mtp.fc.weight", {h, 2 * h});
        add(S::Mtp, L::None, "mtp.pre_fc_norm_embedding.weight", {h});
        add(S::Mtp, L::None, "mtp.pre_fc_norm_hidden.weight", {h});
        add(S::Mtp, L::None, "mtp.norm.weight", {h});
        add(S::Mtp, L::All, "mtp.layers.{i}.input_layernorm.weight", {h});
        add(S::Mtp, L::All, "mtp.layers.{i}.post_attention_layernorm.weight", {h});
        add(S::Mtp, L::Full, "mtp.layers.{i}.self_attn.q_proj.weight", {q_out, h});
        add(S::Mtp, L::Full, "mtp.layers.{i}.self_attn.k_proj.weight", {kv_out, h});
        add(S::Mtp, L::Full, "mtp.layers.{i}.self_attn.v_proj.weight", {kv_out, h});
        add(S::Mtp, L::Full, "mtp.layers.{i}.self_attn.q_norm.weight", {d.head_dim});
        add(S::Mtp, L::Full, "mtp.layers.{i}.self_attn.k_norm.weight", {d.head_dim});
        add(S::Mtp, L::Full, "mtp.layers.{i}.self_attn.o_proj.weight", {h, attn_out});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.gate.weight", {d.experts, h});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.experts.gate_up_proj", {d.experts, 2 * d.moe_inter, h});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.experts.down_proj", {d.experts, h, d.moe_inter});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.shared_expert_gate.weight", {1, h});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.shared_expert.gate_proj.weight", {d.shared_inter, h});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.shared_expert.up_proj.weight", {d.shared_inter, h});
        add(S::Mtp, L::All, "mtp.layers.{i}.mlp.shared_expert.down_proj.weight", {h, d.shared_inter});
    }
    // Sentence: the vision encoder — patch embedding, positions, ViT blocks with their pre-attention (norm1) and
    //   pre-FFN (norm2) layer norms, and the patch merger.
    if (d.vit_depth > 0 && d.vit_hidden > 0) {
        const int64_t vh = d.vit_hidden, vi = d.vit_inter, md = vh * d.vit_merge * d.vit_merge;
        add(S::Vision, L::None, "model.visual.patch_embed.proj.weight", {vh, d.vit_in_ch, d.vit_tpatch, d.vit_patch, d.vit_patch});
        add(S::Vision, L::None, "model.visual.patch_embed.proj.bias", {vh});
        add(S::Vision, L::None, "model.visual.pos_embed.weight", {d.vit_pos, vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.norm1.weight", {vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.norm1.bias", {vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.norm2.weight", {vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.norm2.bias", {vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.attn.qkv.weight", {3 * vh, vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.attn.qkv.bias", {3 * vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.attn.proj.weight", {vh, vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.attn.proj.bias", {vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.mlp.linear_fc1.weight", {vi, vh});
        add(S::Vision, L::All, "model.visual.blocks.{i}.mlp.linear_fc1.bias", {vi});
        add(S::Vision, L::All, "model.visual.blocks.{i}.mlp.linear_fc2.weight", {vh, vi});
        add(S::Vision, L::All, "model.visual.blocks.{i}.mlp.linear_fc2.bias", {vh});
        add(S::Vision, L::None, "model.visual.merger.norm.weight", {vh});
        add(S::Vision, L::None, "model.visual.merger.norm.bias", {vh});
        add(S::Vision, L::None, "model.visual.merger.linear_fc1.weight", {md, md});
        add(S::Vision, L::None, "model.visual.merger.linear_fc1.bias", {md});
        add(S::Vision, L::None, "model.visual.merger.linear_fc2.weight", {d.vit_out, md});
        add(S::Vision, L::None, "model.visual.merger.linear_fc2.bias", {d.vit_out});
    }
    return g;
}

// Sentence: after a load, every group the model needs is in the arena, and every raw BF16 row is exactly numel * 2 bytes.
bool check_groups(const WeightTable& t, const WModelDims& d, WGroupReport* rep, std::string* err) {
    WGroupReport local;
    WGroupReport& r = rep ? *rep : local;
    r = WGroupReport{};
    if (d.layers <= 0 || d.hidden <= 0) { set_err(err, "model dims not set"); return false; }
    const auto specs = weight_group_specs(d);
    bool any_mtp = false, any_vis = false;
    for (const auto& row : t.rows()) {
        if (!row.placed) continue;
        any_mtp = any_mtp || row.name.compare(0, 4, "mtp.") == 0;
        any_vis = any_vis || row.name.compare(0, 13, "model.visual.") == 0;
    }
    for (const auto& g : specs) {
        if ((g.set == WGroupSet::Mtp && !any_mtp) || (g.set == WGroupSet::Vision && !any_vis)) continue;
        const uint64_t want = numel(g.shape) * 2;
        for (int64_t i : group_layers(g, d)) {
            const std::string name = i < 0 ? g.templ : expand_group(g.templ, i);
            ++r.expected;
            const WIndexRow* row = t.find(name);
            if (!row) { r.missing.push_back(name); continue; }
            ++r.present;
            if (raw_bf16(*row) && row->dst_bytes != want) r.wrong.push_back(name);
        }
    }
    if (!r.missing.empty()) { set_err(err, "missing " + r.missing.front() + " (+" + std::to_string(r.missing.size() - 1) + ")"); return false; }
    if (!r.wrong.empty()) { set_err(err, "size differs from the config shape: " + r.wrong.front()); return false; }
    return true;
}

// Sentence: a group's raw BF16 slab is handed out as const uint16_t*, the weight type of the BF16 kernels.
const uint16_t* bf16_group(const WeightTable& t, const uint8_t* arena, const WModelDims& d, const std::string& templ,
                           int64_t i, uint64_t* elems) {
    if (!arena) return nullptr;
    const auto specs = weight_group_specs(d);
    const WGroupSpec* g = find_spec(specs, templ);
    if (!g) return nullptr;
    const WIndexRow* row = t.find(i < 0 ? templ : expand_group(templ, i));
    if (!row || !raw_bf16(*row) || row->dst_bytes != numel(g->shape) * 2) return nullptr;
    if (elems) *elems = numel(g->shape);
    return reinterpret_cast<const uint16_t*>(arena + row->arena_off);
}

// Sentence: expert e of experts.gate_up_proj / experts.down_proj is the e-th [rows, cols] block of the layer's slab, the
//   w that expert_gu_bf16 (w[2*ff, hidden]) and expert_down_bf16 (w[hidden, ff]) read, on the ported bf16_f32_mmvf_kernel.
const uint16_t* bf16_expert(const WeightTable& t, const uint8_t* arena, const WModelDims& d, const std::string& templ,
                            int64_t i, int64_t e) {
    const auto specs = weight_group_specs(d);
    const WGroupSpec* g = find_spec(specs, templ);
    if (!g || g->shape.size() != 3 || e < 0 || e >= g->shape[0]) return nullptr;
    const uint16_t* slab = bf16_group(t, arena, d, templ, i);
    if (!slab) return nullptr;
    return slab + (uint64_t)e * (uint64_t)g->shape[1] * (uint64_t)g->shape[2];
}

}  // namespace core
}  // namespace baloon

// qwen35_weights.cu - weights part: config.json + every safetensors header -> device-resident text-path groups, one
// LayerWeights per layer. What each pointer holds is documented in qwen35_weights.hpp.
#include "qwen35_weights.hpp"

// Linkage of the external definitions below. Empty when this file is its own object; model_weights.cu includes this file
// with it defined as __attribute__((weak)), so model_weights.o links alone or beside qwen35_weights.o without a duplicate.
#ifndef BALOON_Q35W_DEF
#define BALOON_Q35W_DEF
#endif

#include <cuda_runtime.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>

namespace baloon {
namespace qwen35 {
namespace {

// ============================================================ json
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;
    const JVal* get(const std::string& k) const {
        if (t != Obj) return nullptr;
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

class JParser {
public:
    JParser(const char* p, const char* e) : b_(p), p_(p), e_(e) {}
    bool parse(JVal& v, std::string& err) {
        if (!value(v, 0)) { err = err_; return false; }
        ws();
        if (p_ != e_) { err = "trailing bytes after the JSON value"; return false; }
        return true;
    }

private:
    const char *b_, *p_, *e_;
    std::string err_;
    bool fail(const char* m) {
        if (err_.empty()) err_ = std::string(m) + " at JSON byte " + std::to_string(p_ - b_);
        return false;
    }
    void ws() { while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_; }
    bool lit(const char* s) {
        const size_t n = strlen(s);
        if ((size_t)(e_ - p_) < n || memcmp(p_, s, n) != 0) return false;
        p_ += n;
        return true;
    }
    bool hex4(unsigned& u) {
        if (e_ - p_ < 4) return fail("short \\u escape");
        u = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            u <<= 4;
            if (c >= '0' && c <= '9') u |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') u |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') u |= (unsigned)(c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    static void utf8(std::string& out, unsigned u) {
        if (u < 0x80) out += (char)u;
        else if (u < 0x800) { out += (char)(0xC0 | (u >> 6)); out += (char)(0x80 | (u & 63)); }
        else if (u < 0x10000) { out += (char)(0xE0 | (u >> 12)); out += (char)(0x80 | ((u >> 6) & 63)); out += (char)(0x80 | (u & 63)); }
        else { out += (char)(0xF0 | (u >> 18)); out += (char)(0x80 | ((u >> 12) & 63)); out += (char)(0x80 | ((u >> 6) & 63)); out += (char)(0x80 | (u & 63)); }
    }
    bool str(std::string& out) {
        if (p_ == e_ || *p_ != '"') return fail("expected a string");
        ++p_;
        while (p_ < e_ && *p_ != '"') {
            const char c = *p_++;
            if (c != '\\') { out += c; continue; }
            if (p_ == e_) return fail("bad escape");
            const char x = *p_++;
            switch (x) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned u = 0;
                    if (!hex4(u)) return false;
                    if (u >= 0xD800 && u < 0xDC00 && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        unsigned lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo >= 0xE000) return fail("bad surrogate pair");
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, u);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        if (p_ == e_) return fail("unterminated string");
        ++p_;
        return true;
    }
    bool value(JVal& v, int depth) {
        if (depth > 64) return fail("JSON nested too deeply");
        ws();
        if (p_ == e_) return fail("unexpected end of JSON");
        const char c = *p_;
        if (c == '{' || c == '[') {
            const bool obj = c == '{';
            const char close = obj ? '}' : ']';
            v.t = obj ? JVal::Obj : JVal::Arr;
            ++p_;
            ws();
            if (p_ < e_ && *p_ == close) { ++p_; return true; }
            for (;;) {
                ws();
                if (obj) {
                    std::string k;
                    if (!str(k)) return false;
                    ws();
                    if (p_ == e_ || *p_ != ':') return fail("expected ':'");
                    ++p_;
                    v.o.emplace_back(std::move(k), JVal());
                    if (!value(v.o.back().second, depth + 1)) return false;
                } else {
                    v.a.emplace_back();
                    if (!value(v.a.back(), depth + 1)) return false;
                }
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == close) { ++p_; return true; }
                return fail(obj ? "expected ',' or '}'" : "expected ',' or ']'");
            }
        }
        if (c == '"') { v.t = JVal::Str; return str(v.s); }
        if (lit("true")) { v.t = JVal::Bool; v.b = true; return true; }
        if (lit("false")) { v.t = JVal::Bool; v.b = false; return true; }
        if (lit("null")) { v.t = JVal::Null; return true; }
        const char* s = p_;
        while (p_ < e_ && (isdigit((unsigned char)*p_) || *p_ == '-' || *p_ == '+' || *p_ == '.' || *p_ == 'e' || *p_ == 'E')) ++p_;
        if (p_ == s) return fail("unexpected character");
        const std::string t(s, p_);
        char* end = nullptr;
        v.n = strtod(t.c_str(), &end);
        if (end == nullptr || *end != '\0') return fail("bad number");
        v.t = JVal::Num;
        return true;
    }
};

bool read_file(const std::string& path, std::string& out, std::string& err) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read " + path + ": " + strerror(errno); return false; }
    char buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, r);
    const bool bad = ferror(f) != 0;
    fclose(f);
    if (bad) { err = "error reading " + path; return false; }
    return true;
}

bool as_u64(const JVal& v, uint64_t& out) {
    if (v.t != JVal::Num || v.n < 0 || v.n > 9007199254740992.0 || v.n != std::floor(v.n)) return false;
    out = (uint64_t)v.n;
    return true;
}

// ============================================================ config fields
bool need_int(const JVal& o, const char* k, int& out, std::string& err) {
    const JVal* v = o.get(k);
    uint64_t u = 0;
    if (!v || !as_u64(*v, u) || u == 0 || u > (1u << 30)) { err = std::string("config.json: ") + k + " is missing or not a positive integer"; return false; }
    out = (int)u;
    return true;
}
bool need_num(const JVal& o, const char* k, double& out, std::string& err) {
    const JVal* v = o.get(k);
    if (!v || v->t != JVal::Num || !(v->n > 0)) { err = std::string("config.json: ") + k + " is missing or not a positive number"; return false; }
    out = v->n;
    return true;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

}  // namespace

// ============================================================ config.json
BALOON_Q35W_DEF bool parse_config(const std::string& json_text, Config& cfg, std::string& err) {
    JVal root;
    JParser jp(json_text.data(), json_text.data() + json_text.size());
    if (!jp.parse(root, err)) { err = "config.json: " + err; return false; }
    if (root.t != JVal::Obj) { err = "config.json: not a JSON object"; return false; }
    const JVal* tc = root.get("text_config");
    if (!tc) tc = &root;
    if (tc->t != JVal::Obj) { err = "config.json: text_config is not an object"; return false; }
    Config c;
    const struct { const char* k; int* dst; } ints[] = {
        {"hidden_size", &c.hidden_size}, {"num_hidden_layers", &c.num_hidden_layers}, {"vocab_size", &c.vocab_size},
        {"num_experts", &c.num_experts}, {"num_experts_per_tok", &c.num_experts_per_tok},
        {"moe_intermediate_size", &c.moe_intermediate_size}, {"shared_expert_intermediate_size", &c.shared_expert_intermediate_size},
        {"num_attention_heads", &c.num_attention_heads}, {"num_key_value_heads", &c.num_key_value_heads}, {"head_dim", &c.head_dim},
        {"linear_num_key_heads", &c.linear_num_key_heads}, {"linear_num_value_heads", &c.linear_num_value_heads},
        {"linear_key_head_dim", &c.linear_key_head_dim}, {"linear_value_head_dim", &c.linear_value_head_dim},
        {"linear_conv_kernel_dim", &c.linear_conv_kernel_dim}, {"full_attention_interval", &c.full_attention_interval}};
    for (const auto& f : ints) if (!need_int(*tc, f.k, *f.dst, err)) return false;
    if (!need_num(*tc, "rms_norm_eps", c.rms_norm_eps, err)) return false;
    const JVal* rp = tc->get("rope_parameters");
    const JVal& rope = (rp && rp->t == JVal::Obj && rp->get("rope_theta")) ? *rp : *tc;
    if (!need_num(rope, "rope_theta", c.rope_theta, err)) return false;
    if (rope.get("partial_rotary_factor") && !need_num(rope, "partial_rotary_factor", c.partial_rotary_factor, err)) return false;
    const JVal* tie = tc->get("tie_word_embeddings");
    if (!tie) tie = root.get("tie_word_embeddings");
    c.tie_word_embeddings = tie && tie->t == JVal::Bool && tie->b;
    if (c.linear_num_value_heads % c.linear_num_key_heads != 0) { err = "config.json: linear_num_value_heads is not a multiple of linear_num_key_heads"; return false; }
    if (c.num_attention_heads % c.num_key_value_heads != 0) { err = "config.json: num_attention_heads is not a multiple of num_key_value_heads"; return false; }
    if (c.num_experts_per_tok > c.num_experts) { err = "config.json: num_experts_per_tok exceeds num_experts"; return false; }
    c.full_attention.assign((size_t)c.num_hidden_layers, 0);
    const JVal* lt = tc->get("layer_types");
    if (lt) {
        if (lt->t != JVal::Arr || lt->a.size() != (size_t)c.num_hidden_layers) { err = "config.json: layer_types does not list num_hidden_layers entries"; return false; }
        for (size_t i = 0; i < lt->a.size(); ++i) {
            const JVal& e = lt->a[i];
            if (e.t == JVal::Str && e.s == "full_attention") c.full_attention[i] = 1;
            else if (e.t == JVal::Str && e.s == "linear_attention") c.full_attention[i] = 0;
            else { err = "config.json: layer_types[" + std::to_string(i) + "] is neither full_attention nor linear_attention"; return false; }
        }
    } else {
        for (int i = 0; i < c.num_hidden_layers; ++i) c.full_attention[(size_t)i] = (i + 1) % c.full_attention_interval == 0;
    }
    c.layer_types.assign((size_t)c.num_hidden_layers, std::string());
    for (int i = 0; i < c.num_hidden_layers; ++i)
        c.layer_types[(size_t)i] = c.full_attention[(size_t)i] ? "full_attention" : "linear_attention";
    cfg = c;
    return true;
}

BALOON_Q35W_DEF bool read_config(const std::string& model_dir, Config& cfg, std::string& err) {
    std::string txt;
    if (!read_file(model_dir + "/config.json", txt, err)) return false;
    return parse_config(txt, cfg, err);
}

// ============================================================ safetensors headers
BALOON_Q35W_DEF size_t dtype_size(const std::string& d) {
    if (d == "BF16" || d == "F16" || d == "I16" || d == "U16") return 2;
    if (d == "F32" || d == "I32" || d == "U32") return 4;
    if (d == "F64" || d == "I64" || d == "U64") return 8;
    if (d == "U8" || d == "I8" || d == "BOOL" || d == "F8_E4M3" || d == "F8_E5M2") return 1;
    return 0;
}

BALOON_Q35W_DEF bool parse_safetensors_header(const std::string& file, const std::string& header_json, uint64_t data_start, uint64_t file_size,
                              TensorIndex& index, std::string& err) {
    JVal root;
    JParser jp(header_json.data(), header_json.data() + header_json.size());
    if (!jp.parse(root, err)) { err = file + ": header: " + err; return false; }
    if (root.t != JVal::Obj) { err = file + ": header is not a JSON object"; return false; }
    for (const auto& kv : root.o) {
        if (kv.first == "__metadata__") continue;
        const JVal& v = kv.second;
        const JVal* dt = v.get("dtype");
        const JVal* sh = v.get("shape");
        const JVal* of = v.get("data_offsets");
        if (!dt || dt->t != JVal::Str || !sh || sh->t != JVal::Arr || !of || of->t != JVal::Arr || of->a.size() != 2) {
            err = file + ": tensor " + kv.first + " lacks dtype / shape / data_offsets";
            return false;
        }
        TensorInfo t;
        t.file = file;
        t.dtype = dt->s;
        for (const JVal& d : sh->a) {
            uint64_t u;
            if (!as_u64(d, u)) { err = file + ": tensor " + kv.first + " has a bad shape"; return false; }
            t.shape.push_back((int64_t)u);
        }
        uint64_t b0, b1;
        if (!as_u64(of->a[0], b0) || !as_u64(of->a[1], b1) || b1 < b0 || data_start + b1 > file_size) {
            err = file + ": tensor " + kv.first + " has data_offsets outside the file";
            return false;
        }
        const size_t es = dtype_size(t.dtype);
        if (es == 0) { err = file + ": tensor " + kv.first + " has unknown dtype " + t.dtype; return false; }
        if ((uint64_t)t.numel() * es != b1 - b0) { err = file + ": tensor " + kv.first + " byte length disagrees with its shape"; return false; }
        t.offset = data_start + b0;
        t.bytes = b1 - b0;
        if (index.count(kv.first)) { err = "tensor " + kv.first + " appears in more than one shard"; return false; }
        index.emplace(kv.first, std::move(t));
    }
    return true;
}

BALOON_Q35W_DEF bool read_safetensors_headers(const std::string& model_dir, TensorIndex& index, std::vector<std::string>& shards, std::string& err) {
    DIR* dp = opendir(model_dir.c_str());
    if (!dp) { err = "cannot open " + model_dir + ": " + strerror(errno); return false; }
    while (dirent* de = readdir(dp)) {
        const std::string n = de->d_name;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) shards.push_back(model_dir + "/" + n);
    }
    closedir(dp);
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) { err = "no *.safetensors in " + model_dir; return false; }
    for (const std::string& s : shards) {
        const int fd = open(s.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + s + ": " + strerror(errno); return false; }
        struct stat st;
        uint8_t lb[8];
        if (fstat(fd, &st) != 0 || pread(fd, lb, 8, 0) != 8) { close(fd); err = s + ": cannot read the header length"; return false; }
        uint64_t n = 0;
        for (int i = 0; i < 8; ++i) n |= (uint64_t)lb[i] << (8 * i);
        if (n > (uint64_t)st.st_size - 8 || n > ((uint64_t)100 << 20)) { close(fd); err = s + ": header length out of range"; return false; }
        std::string hdr((size_t)n, '\0');
        const ssize_t r = pread(fd, &hdr[0], (size_t)n, 8);
        close(fd);
        if (r != (ssize_t)n) { err = s + ": short header read"; return false; }
        if (!parse_safetensors_header(s, hdr, 8 + n, (uint64_t)st.st_size, index, err)) return false;
    }
    return true;
}

BALOON_Q35W_DEF std::string text_prefix(const TensorIndex& index) {
    static const std::string tail = "embed_tokens.weight";
    for (const auto& kv : index) {
        const std::string& k = kv.first;
        if (is_unloaded_group(k) || k.size() < tail.size()) continue;
        if (k.compare(k.size() - tail.size(), tail.size(), tail) == 0) return k.substr(0, k.size() - tail.size());
    }
    return std::string();
}

// ============================================================ device placement
BALOON_Q35W_DEF int device_of_layer(int layer, int num_layers, int num_devices) {
    if (num_layers <= 0 || num_devices <= 1) return 0;
    return (int)((long long)layer * num_devices / num_layers);
}

// ============================================================ load-time fix-ups
BALOON_Q35W_DEF float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

BALOON_Q35W_DEF float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float)(m + 1024), (int)e - 25);
    return s ? -v : v;
}

BALOON_Q35W_DEF bool to_f32(const TensorInfo& t, const uint8_t* raw, std::vector<float>& out, std::string& err) {
    const size_t n = t.numel();
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (t.dtype == "BF16") { uint16_t b; memcpy(&b, raw + 2 * i, 2); out[i] = bf16_to_f32(b); }
        else if (t.dtype == "F16") { uint16_t b; memcpy(&b, raw + 2 * i, 2); out[i] = f16_to_f32(b); }
        else if (t.dtype == "F32") memcpy(&out[i], raw + 4 * i, 4);
        else { err = "dtype " + t.dtype + " cannot become f32"; return false; }
    }
    return true;
}

BALOON_Q35W_DEF void norm_offset_inplace(std::vector<float>& w) { for (float& x : w) x = 1.0f + x; }

BALOON_Q35W_DEF void ssm_a_inplace(std::vector<float>& a_log) { for (float& x : a_log) x = -std::exp(x); }

// ============================================================ GDN value-head permutation
BALOON_Q35W_DEF int gdn_value_head_source(int stored_head, int value_heads, int key_heads) {
    const int r = value_heads / key_heads;
    return (stored_head % key_heads) * r + stored_head / key_heads;
}

BALOON_Q35W_DEF std::vector<int> gdn_value_head_permutation(int value_heads, int key_heads) {
    std::vector<int> p((size_t)value_heads);
    for (int n = 0; n < value_heads; ++n) p[(size_t)n] = gdn_value_head_source(n, value_heads, key_heads);
    return p;
}

BALOON_Q35W_DEF void permute_row_blocks(uint8_t* data, size_t row_bytes, size_t first_row, int nblocks, size_t rows_per_block, const std::vector<int>& src_of) {
    const size_t bb = row_bytes * rows_per_block;
    uint8_t* base = data + first_row * row_bytes;
    std::vector<uint8_t> tmp(base, base + bb * (size_t)nblocks);
    for (int n = 0; n < nblocks; ++n) memcpy(base + (size_t)n * bb, tmp.data() + (size_t)src_of[(size_t)n] * bb, bb);
}

BALOON_Q35W_DEF void permute_col_blocks(uint8_t* data, size_t rows, size_t row_elems, size_t elem_bytes, size_t first_col, int nblocks,
                        size_t cols_per_block, const std::vector<int>& src_of) {
    const size_t bb = cols_per_block * elem_bytes;
    std::vector<uint8_t> tmp(bb * (size_t)nblocks);
    for (size_t r = 0; r < rows; ++r) {
        uint8_t* base = data + (r * row_elems + first_col) * elem_bytes;
        memcpy(tmp.data(), base, tmp.size());
        for (int n = 0; n < nblocks; ++n) memcpy(base + (size_t)n * bb, tmp.data() + (size_t)src_of[(size_t)n] * bb, bb);
    }
}

// ============================================================ groups left unloaded
BALOON_Q35W_DEF const std::vector<SkippedGroupSpec>& skipped_groups() {
    static const std::vector<SkippedGroupSpec> t = {
        // vision tower: 27 blocks, merger, patch embedding, position embedding
        {"model.visual.blocks.{i}.attn.proj.bias", {1152}},
        {"model.visual.blocks.{i}.attn.proj.weight", {1152, 1152}},
        {"model.visual.blocks.{i}.attn.qkv.bias", {3456}},
        {"model.visual.blocks.{i}.attn.qkv.weight", {3456, 1152}},
        {"model.visual.blocks.{i}.mlp.linear_fc1.bias", {4304}},
        {"model.visual.blocks.{i}.mlp.linear_fc1.weight", {4304, 1152}},
        {"model.visual.blocks.{i}.mlp.linear_fc2.bias", {1152}},
        {"model.visual.blocks.{i}.mlp.linear_fc2.weight", {1152, 4304}},
        {"model.visual.blocks.{i}.norm1.bias", {1152}},
        {"model.visual.blocks.{i}.norm1.weight", {1152}},
        {"model.visual.blocks.{i}.norm2.bias", {1152}},
        {"model.visual.blocks.{i}.norm2.weight", {1152}},
        {"model.visual.merger.linear_fc1.bias", {4608}},
        {"model.visual.merger.linear_fc1.weight", {4608, 4608}},
        {"model.visual.merger.linear_fc2.bias", {2048}},
        {"model.visual.merger.linear_fc2.weight", {2048, 4608}},
        {"model.visual.merger.norm.bias", {1152}},
        {"model.visual.merger.norm.weight", {1152}},
        {"model.visual.patch_embed.proj.bias", {1152}},
        {"model.visual.patch_embed.proj.weight", {1152, 3, 2, 16, 16}},
        {"model.visual.pos_embed.weight", {2304, 1152}},
        // multi-token-prediction head: one layer
        {"mtp.fc.weight", {2048, 4096}},
        {"mtp.layers.{i}.input_layernorm.weight", {2048}},
        {"mtp.layers.{i}.mlp.experts.down_proj", {256, 2048, 512}},
        {"mtp.layers.{i}.mlp.experts.gate_up_proj", {256, 1024, 2048}},
        {"mtp.layers.{i}.mlp.gate.weight", {256, 2048}},
        {"mtp.layers.{i}.mlp.shared_expert.down_proj.weight", {2048, 512}},
        {"mtp.layers.{i}.mlp.shared_expert.gate_proj.weight", {512, 2048}},
        {"mtp.layers.{i}.mlp.shared_expert.up_proj.weight", {512, 2048}},
        {"mtp.layers.{i}.mlp.shared_expert_gate.weight", {1, 2048}},
        {"mtp.layers.{i}.post_attention_layernorm.weight", {2048}},
        {"mtp.layers.{i}.self_attn.k_norm.weight", {256}},
        {"mtp.layers.{i}.self_attn.k_proj.weight", {512, 2048}},
        {"mtp.layers.{i}.self_attn.o_proj.weight", {2048, 4096}},
        {"mtp.layers.{i}.self_attn.q_norm.weight", {256}},
        {"mtp.layers.{i}.self_attn.q_proj.weight", {8192, 2048}},
        {"mtp.layers.{i}.self_attn.v_proj.weight", {512, 2048}},
        {"mtp.norm.weight", {2048}},
        {"mtp.pre_fc_norm_embedding.weight", {2048}},
        {"mtp.pre_fc_norm_hidden.weight", {2048}},
    };
    return t;
}

BALOON_Q35W_DEF bool match_group_pattern(const char* pattern, const std::string& name) {
    const char* hole = strstr(pattern, "{i}");
    if (!hole) return name == pattern;
    const size_t head = (size_t)(hole - pattern), tail = strlen(hole + 3);
    if (name.size() < head + 1 + tail) return false;
    if (name.compare(0, head, pattern, head) != 0) return false;
    if (name.compare(name.size() - tail, tail, hole + 3) != 0) return false;
    for (size_t i = head; i < name.size() - tail; ++i) if (!isdigit((unsigned char)name[i])) return false;
    return true;
}

BALOON_Q35W_DEF const SkippedGroupSpec* skipped_group_of(const std::string& name) {
    for (const SkippedGroupSpec& g : skipped_groups()) if (match_group_pattern(g.name, name)) return &g;
    return nullptr;
}

BALOON_Q35W_DEF bool is_unloaded_group(const std::string& name) {
    if (skipped_group_of(name)) return true;
    static const char* const pre[] = {"model.visual.", "visual.", "mtp.", "model.mtp."};
    for (const char* p : pre) if (name.compare(0, strlen(p), p) == 0) return true;
    return false;
}

// ============================================================ the text-path groups, by exact name
BALOON_Q35W_DEF const std::vector<GroupSpec>& text_groups() {
    static const std::vector<GroupSpec> t = {
        {G_LM_HEAD, "lm_head.weight", L_NONE, {248320, 2048}, false, F_NONE},
        {G_EMBED_TOKENS, "model.language_model.embed_tokens.weight", L_NONE, {248320, 2048}, false, F_NONE},
        {G_FINAL_NORM, "model.language_model.norm.weight", L_NONE, {2048}, true, F_ONE_PLUS_W},
        {G_INPUT_NORM, "model.language_model.layers.{i}.input_layernorm.weight", L_ALL, {2048}, true, F_ONE_PLUS_W},
        {G_POST_NORM, "model.language_model.layers.{i}.post_attention_layernorm.weight", L_ALL, {2048}, true, F_ONE_PLUS_W},
        {G_LA_A_LOG, "model.language_model.layers.{i}.linear_attn.A_log", L_LINEAR, {32}, true, F_NEG_EXP},
        {G_LA_CONV1D, "model.language_model.layers.{i}.linear_attn.conv1d.weight", L_LINEAR, {8192, 1, 4}, true, F_NONE},
        {G_LA_DT_BIAS, "model.language_model.layers.{i}.linear_attn.dt_bias", L_LINEAR, {32}, true, F_NONE},
        {G_LA_IN_PROJ_A, "model.language_model.layers.{i}.linear_attn.in_proj_a.weight", L_LINEAR, {32, 2048}, false, F_NONE},
        {G_LA_IN_PROJ_B, "model.language_model.layers.{i}.linear_attn.in_proj_b.weight", L_LINEAR, {32, 2048}, false, F_NONE},
        {G_LA_IN_PROJ_QKV, "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight", L_LINEAR, {8192, 2048}, false, F_NONE},
        {G_LA_IN_PROJ_Z, "model.language_model.layers.{i}.linear_attn.in_proj_z.weight", L_LINEAR, {4096, 2048}, false, F_NONE},
        {G_LA_NORM, "model.language_model.layers.{i}.linear_attn.norm.weight", L_LINEAR, {128}, true, F_NONE},
        {G_LA_OUT_PROJ, "model.language_model.layers.{i}.linear_attn.out_proj.weight", L_LINEAR, {2048, 4096}, false, F_NONE},
        {G_SA_Q_PROJ, "model.language_model.layers.{i}.self_attn.q_proj.weight", L_FULL, {8192, 2048}, false, F_NONE},
        {G_SA_K_PROJ, "model.language_model.layers.{i}.self_attn.k_proj.weight", L_FULL, {512, 2048}, false, F_NONE},
        {G_SA_V_PROJ, "model.language_model.layers.{i}.self_attn.v_proj.weight", L_FULL, {512, 2048}, false, F_NONE},
        {G_SA_O_PROJ, "model.language_model.layers.{i}.self_attn.o_proj.weight", L_FULL, {2048, 4096}, false, F_NONE},
        {G_SA_Q_NORM, "model.language_model.layers.{i}.self_attn.q_norm.weight", L_FULL, {256}, true, F_ONE_PLUS_W},
        {G_SA_K_NORM, "model.language_model.layers.{i}.self_attn.k_norm.weight", L_FULL, {256}, true, F_ONE_PLUS_W},
        {G_MLP_GATE, "model.language_model.layers.{i}.mlp.gate.weight", L_ALL, {256, 2048}, false, F_NONE},
        {G_MLP_GATE_UP_PROJ, "model.language_model.layers.{i}.mlp.experts.gate_up_proj", L_ALL, {256, 1024, 2048}, false, F_NONE},
        {G_MLP_DOWN_PROJ, "model.language_model.layers.{i}.mlp.experts.down_proj", L_ALL, {256, 2048, 512}, false, F_NONE},
        {G_MLP_SH_GATE_PROJ, "model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight", L_ALL, {512, 2048}, false, F_NONE},
        {G_MLP_SH_UP_PROJ, "model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight", L_ALL, {512, 2048}, false, F_NONE},
        {G_MLP_SH_DOWN_PROJ, "model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight", L_ALL, {2048, 512}, false, F_NONE},
        {G_MLP_SH_EXPERT_GATE, "model.language_model.layers.{i}.mlp.shared_expert_gate.weight", L_ALL, {1, 2048}, false, F_NONE},
    };
    return t;
}

BALOON_Q35W_DEF const GroupSpec& group_spec(Group g) { return text_groups()[(size_t)g]; }

BALOON_Q35W_DEF std::string group_name(Group g, int layer, const std::string& prefix) {
    static const std::string measured = "model.language_model.";
    std::string n = group_spec(g).name;
    const size_t i = n.find("{i}");
    if (i != std::string::npos) n.replace(i, 3, std::to_string(layer));
    if (prefix != measured && n.compare(0, measured.size(), measured) == 0) n = prefix + n.substr(measured.size());
    return n;
}

BALOON_Q35W_DEF bool layer_has(LayerSet s, bool full_attention) {
    return s == L_ALL || (s == L_LINEAR && !full_attention) || (s == L_FULL && full_attention);
}

BALOON_Q35W_DEF bool check_text_groups(const TensorIndex& index, const Config& cfg, const std::string& prefix, std::string& err) {
    for (const GroupSpec& g : text_groups()) {
        const int n = g.layers == L_NONE ? 1 : cfg.num_hidden_layers;
        for (int l = 0; l < n; ++l) {
            if (g.layers != L_NONE && !layer_has(g.layers, cfg.full_attention[(size_t)l] != 0)) continue;
            const std::string name = group_name(g.id, l, prefix);
            auto it = index.find(name);
            if (it == index.end()) {
                if (g.id == G_LM_HEAD && cfg.tie_word_embeddings) continue;
                err = "text-path tensor " + name + " is absent from the safetensors headers";
                return false;
            }
            if (it->second.dtype != "BF16") { err = "text-path tensor " + name + " is " + it->second.dtype + ", measured BF16"; return false; }
            if (it->second.shape != g.shape) {
                err = "text-path tensor " + name + " has shape " + shape_str(it->second.shape) + ", measured " + shape_str(g.shape);
                return false;
            }
        }
    }
    return true;
}

// ============================================================ device upload
namespace {

using ByteFix = std::function<void(uint8_t*)>;
using FloatFix = std::function<void(std::vector<float>&)>;

class Loader {
public:
    Loader(const TensorIndex& idx, ModelWeights& mw, std::string& err) : idx_(idx), mw_(mw), err_(err) {}
    ~Loader() { for (auto& f : fds_) close(f.second); }
    const std::set<std::string>& used() const { return used_; }

    // A BF16 matrix, kept BF16. Without a fix it streams from the file in chunks; with one it is fixed on the host first.
    const uint16_t* bf16(int dev, const std::string& name, const std::vector<int64_t>& shape, const ByteFix& fix = nullptr) {
        const TensorInfo* t = find(name, shape);
        if (!t) return nullptr;
        if (t->dtype != "BF16") { err_ = "tensor " + name + " is " + t->dtype + ", expected BF16"; return nullptr; }
        void* d = alloc(dev, t->bytes);
        if (!d) return nullptr;
        if (fix) {
            std::vector<uint8_t> h(t->bytes);
            if (!read(*t, 0, t->bytes, h.data())) return nullptr;
            fix(h.data());
            if (!cu(cudaMemcpy(d, h.data(), t->bytes, cudaMemcpyHostToDevice), name)) return nullptr;
            mw_.bf16_groups[name] = (const uint16_t*)d;
            return (const uint16_t*)d;
        }
        const uint64_t chunk = (uint64_t)64 << 20;
        buf_.resize((size_t)std::min<uint64_t>(chunk, t->bytes));
        for (uint64_t o = 0; o < t->bytes; o += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, t->bytes - o);
            if (!read(*t, o, n, buf_.data())) return nullptr;
            if (!cu(cudaMemcpy((char*)d + o, buf_.data(), (size_t)n, cudaMemcpyHostToDevice), name)) return nullptr;
        }
        mw_.bf16_groups[name] = (const uint16_t*)d;
        return (const uint16_t*)d;
    }

    // A vector / small tensor converted to f32 (BF16, F16 or F32 on disk), then fixed on the host. A BF16 one is also
    // uploaded as is (after raw_fix, the same layout permutation as the f32 copy) and recorded in bf16_groups.
    const float* f32(int dev, const std::string& name, const std::vector<int64_t>& shape, const FloatFix& fix = nullptr,
                     const ByteFix& raw_fix = nullptr) {
        const TensorInfo* t = find(name, shape);
        if (!t) return nullptr;
        std::vector<uint8_t> raw(t->bytes);
        if (!read(*t, 0, t->bytes, raw.data())) return nullptr;
        if (t->dtype == "BF16") {
            std::vector<uint8_t> b(raw);
            if (raw_fix) raw_fix(b.data());
            void* db = alloc(dev, b.size());
            if (!db) return nullptr;
            if (!cu(cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice), name)) return nullptr;
            mw_.bf16_groups[name] = (const uint16_t*)db;
        }
        std::vector<float> h;
        std::string e;
        if (!to_f32(*t, raw.data(), h, e)) { err_ = "tensor " + name + ": " + e; return nullptr; }
        if (fix) fix(h);
        void* d = alloc(dev, h.size() * sizeof(float));
        if (!d) return nullptr;
        if (!cu(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), name)) return nullptr;
        return (const float*)d;
    }

private:
    const TensorIndex& idx_;
    ModelWeights& mw_;
    std::string& err_;
    std::map<std::string, int> fds_;
    std::set<std::string> used_;
    std::vector<uint8_t> buf_;

    bool cu(cudaError_t e, const std::string& what) {
        if (e == cudaSuccess) return true;
        err_ = what + ": CUDA error " + cudaGetErrorString(e);
        return false;
    }
    const TensorInfo* find(const std::string& name, const std::vector<int64_t>& shape) {
        auto it = idx_.find(name);
        if (it == idx_.end()) { err_ = "missing tensor " + name; return nullptr; }
        if (it->second.shape != shape) {
            err_ = "tensor " + name + " has shape " + shape_str(it->second.shape) + ", expected " + shape_str(shape);
            return nullptr;
        }
        used_.insert(name);
        return &it->second;
    }
    bool read(const TensorInfo& t, uint64_t off, uint64_t n, void* dst) {
        auto it = fds_.find(t.file);
        if (it == fds_.end()) {
            const int fd = open(t.file.c_str(), O_RDONLY);
            if (fd < 0) { err_ = "cannot open " + t.file + ": " + strerror(errno); return false; }
            it = fds_.emplace(t.file, fd).first;
        }
        uint8_t* p = (uint8_t*)dst;
        uint64_t done = 0;
        while (done < n) {
            const ssize_t r = pread(it->second, p + done, (size_t)std::min<uint64_t>(n - done, (uint64_t)1 << 30), (off_t)(t.offset + off + done));
            if (r <= 0) { err_ = "short read from " + t.file; return false; }
            done += (uint64_t)r;
        }
        return true;
    }
    void* alloc(int dev, size_t bytes) {
        void* d = nullptr;
        if (!cu(cudaSetDevice(dev), "cudaSetDevice") || !cu(cudaMalloc(&d, bytes), "cudaMalloc")) return nullptr;
        mw_.allocations.emplace_back(dev, d);
        mw_.device_bytes[(size_t)dev] += bytes;
        return d;
    }
};

#define NEED(x) do { if (!(x)) return false; } while (0)

// The load-time transform text_groups() records for group g (1+w for input/post/final/q/k norms, -exp for A_log, none for
// linear_attn.norm), then `then` (a layout permutation) when given. Always f32.
FloatFix fix_of(Group g, const FloatFix& then = nullptr) {
    const Fix f = group_spec(g).fix;
    return [f, then](std::vector<float>& w) {
        if (f == F_ONE_PLUS_W) norm_offset_inplace(w);
        else if (f == F_NEG_EXP) ssm_a_inplace(w);
        if (then) then(w);
    };
}

// ============================================================ global groups
// lm_head.weight, embed_tokens.weight (BF16 row gather source) and the final norm (1+w).
bool load_globals(Loader& ld, ModelWeights& mw) {
    const Config& c = mw.cfg;
    const int64_t V = c.vocab_size, H = c.hidden_size;
    mw.embed_device = 0;
    mw.head_device = device_of_layer(c.num_hidden_layers - 1, c.num_hidden_layers, mw.num_devices);
    NEED(mw.embed_tokens = ld.bf16(mw.embed_device, group_name(G_EMBED_TOKENS, 0, mw.prefix), {V, H}));
    NEED(mw.final_norm = ld.f32(mw.head_device, group_name(G_FINAL_NORM, 0, mw.prefix), {H}, fix_of(G_FINAL_NORM)));
    const std::string head = group_name(c.tie_word_embeddings ? G_EMBED_TOKENS : G_LM_HEAD, 0, mw.prefix);
    if (c.tie_word_embeddings && mw.head_device == mw.embed_device) mw.lm_head = mw.embed_tokens;
    else NEED(mw.lm_head = ld.bf16(mw.head_device, head, {V, H}));
    return true;
}

// ============================================================ per-layer norms
// input_layernorm.weight and post_attention_layernorm.weight, both stored as 1+w.
bool load_layer_norms(Loader& ld, const ModelWeights& mw, LayerWeights& L) {
    const int64_t H = mw.cfg.hidden_size;
    NEED(L.input_norm = ld.f32(L.device, group_name(G_INPUT_NORM, L.index, mw.prefix), {H}, fix_of(G_INPUT_NORM)));
    NEED(L.post_norm = ld.f32(L.device, group_name(G_POST_NORM, L.index, mw.prefix), {H}, fix_of(G_POST_NORM)));
    return true;
}

// ============================================================ linear_attn groups
// A_log, conv1d.weight, dt_bias, in_proj_a/b/qkv/z.weight, norm.weight, out_proj.weight. ssm_a = -exp(A_log); norm used as is.
// With a permutation every value-head-indexed axis is reordered the same way (see gdn_value_head_source).
bool load_gdn(Loader& ld, const ModelWeights& mw, LayerWeights& L, const std::vector<int>* perm) {
    const Config& c = mw.cfg;
    const int64_t H = c.hidden_size, QKV = c.lin_qkv_dim(), VD = c.lin_v_dim(), HV = c.linear_num_value_heads;
    const int64_t DV = c.linear_value_head_dim, K = c.linear_conv_kernel_dim;
    const size_t v_first = (size_t)c.lin_q_dim() + (size_t)c.lin_k_dim();
    const int hv = c.linear_num_value_heads;
    const size_t row = (size_t)H * 2;  // bytes of one BF16 row of an [*, H] matrix
    GdnWeights& g = L.gdn;
    ByteFix qkv_fix, z_fix, ab_fix, out_fix;
    FloatFix conv_fix, head_fix;
    ByteFix conv_raw_fix, head_raw_fix;  // the same permutations on the BF16 copies
    if (perm) {
        conv_raw_fix = [&](uint8_t* d) { permute_row_blocks(d, (size_t)K * 2, v_first, hv, (size_t)DV, *perm); };
        head_raw_fix = [&](uint8_t* d) { permute_row_blocks(d, 2, 0, hv, 1, *perm); };
        qkv_fix = [&](uint8_t* d) { permute_row_blocks(d, row, v_first, hv, (size_t)DV, *perm); };
        z_fix = [&](uint8_t* d) { permute_row_blocks(d, row, 0, hv, (size_t)DV, *perm); };
        ab_fix = [&](uint8_t* d) { permute_row_blocks(d, row, 0, hv, 1, *perm); };
        out_fix = [&](uint8_t* d) { permute_col_blocks(d, (size_t)H, (size_t)VD, 2, 0, hv, (size_t)DV, *perm); };
        conv_fix = [&](std::vector<float>& w) { permute_row_blocks((uint8_t*)w.data(), (size_t)K * 4, v_first, hv, (size_t)DV, *perm); };
        head_fix = [&](std::vector<float>& w) { permute_row_blocks((uint8_t*)w.data(), 4, 0, hv, 1, *perm); };
    }
    NEED(g.in_proj_qkv = ld.bf16(L.device, group_name(G_LA_IN_PROJ_QKV, L.index, mw.prefix), {QKV, H}, qkv_fix));
    NEED(g.in_proj_z = ld.bf16(L.device, group_name(G_LA_IN_PROJ_Z, L.index, mw.prefix), {VD, H}, z_fix));
    NEED(g.in_proj_a = ld.bf16(L.device, group_name(G_LA_IN_PROJ_A, L.index, mw.prefix), {HV, H}, ab_fix));
    NEED(g.in_proj_b = ld.bf16(L.device, group_name(G_LA_IN_PROJ_B, L.index, mw.prefix), {HV, H}, ab_fix));
    NEED(g.out_proj = ld.bf16(L.device, group_name(G_LA_OUT_PROJ, L.index, mw.prefix), {H, VD}, out_fix));
    NEED(g.conv1d = ld.f32(L.device, group_name(G_LA_CONV1D, L.index, mw.prefix), {QKV, 1, K}, fix_of(G_LA_CONV1D, conv_fix), conv_raw_fix));
    NEED(g.dt_bias = ld.f32(L.device, group_name(G_LA_DT_BIAS, L.index, mw.prefix), {HV}, fix_of(G_LA_DT_BIAS, head_fix), head_raw_fix));
    NEED(g.ssm_a = ld.f32(L.device, group_name(G_LA_A_LOG, L.index, mw.prefix), {HV}, fix_of(G_LA_A_LOG, head_fix), head_raw_fix));
    g.a_neg = g.ssm_a;  // the GDN forward (qwen35_gdn.cu) reads -exp(A_log) as a_neg and refuses a null one
    NEED(g.norm = ld.f32(L.device, group_name(G_LA_NORM, L.index, mw.prefix), {DV}, fix_of(G_LA_NORM)));
    return true;
}

// ============================================================ self_attn groups
// q_proj, k_proj, v_proj, o_proj (BF16) and q_norm, k_norm (1+w).
bool load_attn(Loader& ld, const ModelWeights& mw, LayerWeights& L) {
    const Config& c = mw.cfg;
    const int64_t H = c.hidden_size, HD = c.head_dim;
    AttnWeights& a = L.attn;
    NEED(a.q_proj = ld.bf16(L.device, group_name(G_SA_Q_PROJ, L.index, mw.prefix), {c.q_proj_rows(), H}));
    NEED(a.k_proj = ld.bf16(L.device, group_name(G_SA_K_PROJ, L.index, mw.prefix), {c.kv_dim(), H}));
    NEED(a.v_proj = ld.bf16(L.device, group_name(G_SA_V_PROJ, L.index, mw.prefix), {c.kv_dim(), H}));
    NEED(a.o_proj = ld.bf16(L.device, group_name(G_SA_O_PROJ, L.index, mw.prefix), {H, c.attn_out_dim()}));
    NEED(a.q_norm = ld.f32(L.device, group_name(G_SA_Q_NORM, L.index, mw.prefix), {HD}, fix_of(G_SA_Q_NORM)));
    NEED(a.k_norm = ld.f32(L.device, group_name(G_SA_K_NORM, L.index, mw.prefix), {HD}, fix_of(G_SA_K_NORM)));
    return true;
}

}  // namespace

BALOON_Q35W_DEF void split_gate_up(MoeWeights& m, int experts, int moe_intermediate, int hidden) {
    const size_t mat = (size_t)moe_intermediate * (size_t)hidden;  // one [MI, H] (or [H, MI]) matrix, in elements
    m.expert_gate.assign((size_t)experts, nullptr);
    m.expert_up.assign((size_t)experts, nullptr);
    m.expert_down.assign((size_t)experts, nullptr);
    for (int e = 0; e < experts; ++e) {
        if (m.gate_up_proj) {
            m.expert_gate[(size_t)e] = m.gate_up_proj + (size_t)e * 2 * mat;   // rows 0..MI-1 of [e]
            m.expert_up[(size_t)e] = m.gate_up_proj + (size_t)e * 2 * mat + mat;  // rows MI..2MI-1 of [e]
        }
        if (m.down_proj) m.expert_down[(size_t)e] = m.down_proj + (size_t)e * mat;
    }
}

namespace {

// ============================================================ mlp groups
// gate, experts.gate_up_proj, experts.down_proj, shared_expert.{gate,up,down}_proj, shared_expert_gate (all BF16).
bool load_moe(Loader& ld, const ModelWeights& mw, LayerWeights& L) {
    const Config& c = mw.cfg;
    const int64_t H = c.hidden_size, E = c.num_experts, MI = c.moe_intermediate_size, SI = c.shared_expert_intermediate_size;
    MoeWeights& m = L.moe;
    NEED(m.gate = ld.bf16(L.device, group_name(G_MLP_GATE, L.index, mw.prefix), {E, H}));
    NEED(m.gate_up_proj = ld.bf16(L.device, group_name(G_MLP_GATE_UP_PROJ, L.index, mw.prefix), {E, 2 * MI, H}));
    NEED(m.down_proj = ld.bf16(L.device, group_name(G_MLP_DOWN_PROJ, L.index, mw.prefix), {E, H, MI}));
    NEED(m.shared_gate_proj = ld.bf16(L.device, group_name(G_MLP_SH_GATE_PROJ, L.index, mw.prefix), {SI, H}));
    NEED(m.shared_up_proj = ld.bf16(L.device, group_name(G_MLP_SH_UP_PROJ, L.index, mw.prefix), {SI, H}));
    NEED(m.shared_down_proj = ld.bf16(L.device, group_name(G_MLP_SH_DOWN_PROJ, L.index, mw.prefix), {H, SI}));
    NEED(m.shared_expert_gate = ld.bf16(L.device, group_name(G_MLP_SH_EXPERT_GATE, L.index, mw.prefix), {1, H}));
    split_gate_up(m, (int)E, (int)MI, (int)H);
    return true;
}

// ============================================================ coverage: visual.* / mtp.* unloaded, nothing else left out
bool check_coverage(const TensorIndex& idx, const std::set<std::string>& used, ModelWeights& mw, std::string& err) {
    size_t unloaded = 0;
    for (const auto& kv : idx) {
        if (used.count(kv.first)) continue;
        if (is_unloaded_group(kv.first)) {
            ++unloaded;
            if (!skipped_group_of(kv.first)) {
                ++mw.tensors_unloaded_unmeasured;
                fprintf(stderr, "qwen35_weights: warning: %s skipped as visual/mtp, but no measured group names it\n", kv.first.c_str());
            }
            continue;
        }
        err = "tensor " + kv.first + " is on the text path but no LayerWeights slot takes it";
        return false;
    }
    mw.tensors_loaded = used.size();
    mw.tensors_unloaded = unloaded;
    return true;
}

}  // namespace

// ============================================================ load
BALOON_Q35W_DEF bool load_weights(const std::string& model_dir, const LoadOptions& opt, ModelWeights& mw, std::string& err) {
    mw = ModelWeights();
    if (!read_config(model_dir, mw.cfg, err)) return false;
    TensorIndex idx;
    std::vector<std::string> shards;
    if (!read_safetensors_headers(model_dir, idx, shards, err)) return false;
    mw.prefix = text_prefix(idx);
    if (mw.prefix.empty()) { err = "no embed_tokens.weight in " + model_dir; return false; }
    if (!check_text_groups(idx, mw.cfg, mw.prefix, err)) return false;
    int nd = 0;
    const cudaError_t ce = cudaGetDeviceCount(&nd);
    if (ce != cudaSuccess || nd < 1) { err = std::string("no usable device: ") + (ce != cudaSuccess ? cudaGetErrorString(ce) : "0 devices"); return false; }
    if (opt.max_devices > 0) nd = std::min(nd, opt.max_devices);
    mw.num_devices = nd;
    mw.device_bytes.assign((size_t)nd, 0);
    const Config& c = mw.cfg;
    std::vector<int> perm;
    if (opt.gdn_step_key_heads > 0 && opt.gdn_step_key_heads != c.linear_num_key_heads &&
        opt.gdn_step_key_heads != c.linear_num_value_heads) {
        err = "LoadOptions::gdn_step_key_heads " + std::to_string(opt.gdn_step_key_heads) +
              " is neither linear_num_key_heads nor linear_num_value_heads";
        return false;
    }
    const bool permute = opt.gdn_step_key_heads > 0 ? gdn_step_needs_value_permutation(c, opt.gdn_step_key_heads)
                                                    : opt.permute_gdn_value_heads;
    if (permute) {
        perm = gdn_value_head_permutation(c.linear_num_value_heads, c.linear_num_key_heads);
        mw.gdn_value_heads_permuted = true;
    }
    bool ok;
    {
        Loader ld(idx, mw, err);
        ok = load_globals(ld, mw);
        mw.layers.resize((size_t)c.num_hidden_layers);
        for (int l = 0; ok && l < c.num_hidden_layers; ++l) {
            LayerWeights& L = mw.layers[(size_t)l];
            L.index = l;
            L.device = device_of_layer(l, c.num_hidden_layers, nd);
            L.full_attention = c.full_attention[(size_t)l] != 0;
            if (idx.count(group_name(G_SA_Q_PROJ, l, mw.prefix)) != (L.full_attention ? 1u : 0u)) {
                err = "layer " + std::to_string(l) + ": the checkpoint's attention kind disagrees with config.json layer_types";
                ok = false;
                break;
            }
            ok = load_layer_norms(ld, mw, L) &&
                 (L.full_attention ? load_attn(ld, mw, L) : load_gdn(ld, mw, L, perm.empty() ? nullptr : &perm)) &&
                 load_moe(ld, mw, L);
        }
        ok = ok && check_coverage(idx, ld.used(), mw, err);
        for (int l = 0; ok && l < c.num_hidden_layers; ++l) mw.layers_by_type[c.layer_types[(size_t)l]].push_back(l);
    }
    if (!ok) { free_weights(mw); return false; }
    if (opt.verbose) {
        fprintf(stderr, "qwen35_weights: %zu tensors from %zu shard(s) under %s on %d device(s); %zu visual/mtp tensor(s) left unloaded%s\n",
                mw.tensors_loaded, shards.size(), mw.prefix.c_str(), nd, mw.tensors_unloaded,
                mw.gdn_value_heads_permuted ? "; GDN value heads permuted" : "");
        for (int d = 0; d < nd; ++d) fprintf(stderr, "qwen35_weights:   device %d: %.2f GiB\n", d, (double)mw.device_bytes[(size_t)d] / (1u << 30));
    }
    return true;
}

BALOON_Q35W_DEF bool gdn_step_needs_value_permutation(const Config& cfg, int step_key_heads) {
    const int hk = cfg.linear_num_key_heads, hv = cfg.linear_num_value_heads;
    return hk > 0 && hv > hk && step_key_heads == hk;
}

BALOON_Q35W_DEF std::vector<const LayerWeights*> layers_of_type(const ModelWeights& mw, const std::string& type) {
    std::vector<const LayerWeights*> out;
    const auto it = mw.layers_by_type.find(type);
    if (it == mw.layers_by_type.end()) return out;
    for (int l : it->second)
        if (l >= 0 && (size_t)l < mw.layers.size()) out.push_back(&mw.layers[(size_t)l]);
    return out;
}

BALOON_Q35W_DEF const uint16_t* bf16_group(const ModelWeights& mw, Group g, int layer) {
    const auto it = mw.bf16_groups.find(group_name(g, layer, mw.prefix));
    return it == mw.bf16_groups.end() ? nullptr : it->second;
}

BALOON_Q35W_DEF void free_weights(ModelWeights& mw) {
    for (const auto& a : mw.allocations) {
        cudaSetDevice(a.first);
        cudaFree(a.second);
    }
    const Config cfg = mw.cfg;
    mw = ModelWeights();
    mw.cfg = cfg;
}

}  // namespace qwen35
}  // namespace baloon

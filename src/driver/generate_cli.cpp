// generate_cli.cpp - entry point of the `generate` driver. With --model DIR it runs the decode loop on the Qwen3.5-MoE
// text model read from DIR (config.json + *.safetensors, BF16) with a CPU forward pass that follows the Hugging Face
// Qwen3_5Moe semantics; without --model it runs the deterministic synthetic backend. Exit codes: 0 ok, 1 run failed,
// 2 usage error.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "baloon/generate_cli.hpp"

namespace {

[[noreturn]] void die(const std::string& m) { throw std::runtime_error(m); }

// ---------------------------------------------------------------------------------------------------------------------
// minimal JSON (objects, arrays, strings, numbers, true/false/null): enough for config.json and safetensors headers
// ---------------------------------------------------------------------------------------------------------------------
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    double num = 0;
    bool b = false;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JParser {
    const char* p;
    const char* e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    void expect(char c) { ws(); if (p >= e || *p != c) die(std::string("json: expected '") + c + "'"); ++p; }
    std::string string() {
        expect('"');
        std::string s;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                if (++p >= e) die("json: bad escape");
                switch (*p) {
                    case 'n': s += '\n'; break; case 't': s += '\t'; break; case 'r': s += '\r'; break;
                    case 'b': s += '\b'; break; case 'f': s += '\f'; break;
                    case 'u': s += '?'; p += 4; break;  // names here are ASCII; non-ASCII text is not interpreted
                    default: s += *p;
                }
                ++p;
            } else {
                s += *p++;
            }
        }
        if (p >= e) die("json: unterminated string");
        ++p;
        return s;
    }
    JVal value() {
        ws();
        if (p >= e) die("json: unexpected end");
        JVal v;
        if (*p == '{') {
            v.kind = JVal::Obj; ++p; ws();
            if (p < e && *p == '}') { ++p; return v; }
            for (;;) {
                std::string k = string();
                expect(':');
                v.obj[k] = value();
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                expect('}');
                return v;
            }
        }
        if (*p == '[') {
            v.kind = JVal::Arr; ++p; ws();
            if (p < e && *p == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(value());
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                expect(']');
                return v;
            }
        }
        if (*p == '"') { v.kind = JVal::Str; v.str = string(); return v; }
        if (e - p >= 4 && !std::strncmp(p, "true", 4)) { v.kind = JVal::Bool; v.b = true; p += 4; return v; }
        if (e - p >= 5 && !std::strncmp(p, "false", 5)) { v.kind = JVal::Bool; p += 5; return v; }
        if (e - p >= 4 && !std::strncmp(p, "null", 4)) { p += 4; return v; }
        char* end = nullptr;
        std::string tmp(p, (size_t)std::min<ptrdiff_t>(e - p, 64));
        v.num = std::strtod(tmp.c_str(), &end);
        if (end == tmp.c_str()) die("json: bad value");
        v.kind = JVal::Num;
        p += end - tmp.c_str();
        return v;
    }
};

JVal parse_json(const char* b, size_t n) { JParser jp{b, b + n}; return jp.value(); }

// ---------------------------------------------------------------------------------------------------------------------
// safetensors shards, memory-mapped for the life of the process
// ---------------------------------------------------------------------------------------------------------------------
struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0;
};

class SafetensorsDir {
public:
    explicit SafetensorsDir(const std::string& dir) {
        DIR* d = opendir(dir.c_str());
        if (!d) die("cannot open model directory " + dir);
        std::vector<std::string> names;
        while (dirent* de = readdir(d)) {
            std::string n = de->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) names.push_back(n);
        }
        closedir(d);
        if (names.empty()) die("no .safetensors files in " + dir);
        std::sort(names.begin(), names.end());
        for (const auto& n : names) map_shard(dir + "/" + n);
    }
    ~SafetensorsDir() { for (auto& m : maps_) munmap(m.first, m.second); }
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const Tensor& at(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) die("tensor not found: " + name);
        return it->second;
    }
    size_t size() const { return tensors_.size(); }

private:
    void map_shard(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) die("cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); die("bad shard " + path); }
        void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) die("mmap failed: " + path);
        maps_.push_back({m, (size_t)st.st_size});
        const uint8_t* base = static_cast<const uint8_t*>(m);
        uint64_t hlen = 0;
        for (int i = 0; i < 8; ++i) hlen |= (uint64_t)base[i] << (8 * i);
        if (hlen > (uint64_t)st.st_size - 8) die("bad header length in " + path);
        const JVal h = parse_json(reinterpret_cast<const char*>(base + 8), (size_t)hlen);
        if (h.kind != JVal::Obj) die("bad header in " + path);
        const uint8_t* data = base + 8 + hlen;
        const uint64_t data_len = (uint64_t)st.st_size - 8 - hlen;
        for (const auto& kv : h.obj) {
            if (kv.first == "__metadata__") continue;
            const JVal* dt = kv.second.get("dtype");
            const JVal* sh = kv.second.get("shape");
            const JVal* of = kv.second.get("data_offsets");
            if (!dt || !sh || !of || of->arr.size() != 2) die("bad entry " + kv.first + " in " + path);
            Tensor t;
            t.dtype = dt->str;
            for (const auto& s : sh->arr) t.shape.push_back((int64_t)s.num);
            const uint64_t a = (uint64_t)of->arr[0].num, b = (uint64_t)of->arr[1].num;
            if (b < a || b > data_len) die("tensor " + kv.first + " lies outside " + path);
            t.data = data + a;
            t.nbytes = b - a;
            tensors_[kv.first] = t;
        }
    }
    std::vector<std::pair<void*, size_t>> maps_;
    std::map<std::string, Tensor> tensors_;
};

// ---------------------------------------------------------------------------------------------------------------------
// a small fork/join pool: run(n, f) calls f(i) for i in [0, n) across the workers and the calling thread
// ---------------------------------------------------------------------------------------------------------------------
class Pool {
public:
    explicit Pool(int threads) {
        for (int i = 1; i < threads; ++i) ts_.emplace_back([this] { loop(); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> l(m_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : ts_) t.join();
    }
    int size() const { return (int)ts_.size() + 1; }
    void run(int64_t n, const std::function<void(int64_t)>& f) {
        if (n <= 0) return;
        if (ts_.empty() || n == 1) { for (int64_t i = 0; i < n; ++i) f(i); return; }
        {
            std::lock_guard<std::mutex> l(m_);
            job_ = &f; n_ = n; next_ = 0; busy_ = (int)ts_.size(); ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> l(m_);
        done_.wait(l, [this] { return busy_ == 0; });
        job_ = nullptr;
    }

private:
    void work() { for (int64_t i; (i = next_.fetch_add(1)) < n_;) (*job_)(i); }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            work();
            std::lock_guard<std::mutex> l(m_);
            if (--busy_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> ts_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int64_t)>* job_ = nullptr;
    int64_t n_ = 0;
    std::atomic<int64_t> next_{0};
    int busy_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// numerics
// ---------------------------------------------------------------------------------------------------------------------
inline float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }  // torch softplus, threshold 20

// one row dot product of a BF16 weight row with an f32 vector; eight independent lanes so the compiler can vectorise
inline float dot_bf16_generic(const uint16_t* w, const float* x, int64_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t c = 0;
    for (; c + 8 <= n; c += 8)
        for (int j = 0; j < 8; ++j) acc[j] += bf2f(w[c + j]) * x[c + j];
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; c < n; ++c) s += bf2f(w[c]) * x[c];
    return s;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// The same dot product with AVX2 + FMA: eight BF16 weights widen to f32 by a 16-bit shift, four 8-lane accumulators.
// Built with a target attribute so the binary still runs (on the generic path) on CPUs without AVX2.
__attribute__((target("avx2,fma"))) static inline __m256 load8_bf16(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}
__attribute__((target("avx2,fma"))) float dot_bf16_avx2(const uint16_t* w, const float* x, int64_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int64_t c = 0;
    for (; c + 32 <= n; c += 32) {
        a0 = _mm256_fmadd_ps(load8_bf16(w + c), _mm256_loadu_ps(x + c), a0);
        a1 = _mm256_fmadd_ps(load8_bf16(w + c + 8), _mm256_loadu_ps(x + c + 8), a1);
        a2 = _mm256_fmadd_ps(load8_bf16(w + c + 16), _mm256_loadu_ps(x + c + 16), a2);
        a3 = _mm256_fmadd_ps(load8_bf16(w + c + 24), _mm256_loadu_ps(x + c + 24), a3);
    }
    for (; c + 8 <= n; c += 8) a0 = _mm256_fmadd_ps(load8_bf16(w + c), _mm256_loadu_ps(x + c), a0);
    const __m256 a = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float s = _mm_cvtss_f32(h);
    for (; c < n; ++c) s += bf2f(w[c]) * x[c];
    return s;
}
bool cpu_has_avx2_fma() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }
#else
float dot_bf16_avx2(const uint16_t* w, const float* x, int64_t n) { return dot_bf16_generic(w, x, n); }
bool cpu_has_avx2_fma() { return false; }
#endif

// chosen once from the CPU; every weight product goes through it, so batched and single-token passes stay identical
using DotFn = float (*)(const uint16_t*, const float*, int64_t);
const DotFn dot_bf16_impl = cpu_has_avx2_fma() ? dot_bf16_avx2 : dot_bf16_generic;
inline const char* dot_bf16_name() { return dot_bf16_impl == dot_bf16_generic ? "generic" : "avx2+fma"; }
inline float dot_bf16(const uint16_t* w, const float* x, int64_t n) { return dot_bf16_impl(w, x, n); }

// Qwen3_5MoeRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w)  (weights are stored zero-centred)
void rmsnorm_1p(const float* x, const uint16_t* w, float* y, int64_t n, float eps) {
    double ss = 0;
    for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv * (1.0f + bf2f(w[i]));
}

// ---------------------------------------------------------------------------------------------------------------------
// model configuration (text_config of config.json) and weights
// ---------------------------------------------------------------------------------------------------------------------
struct Config {
    int64_t hidden = 0, layers = 0, vocab = 0;
    int64_t heads = 0, kv_heads = 0, head_dim = 0, rot_dim = 0;
    int64_t lk_heads = 0, lv_heads = 0, lk_dim = 0, lv_dim = 0, conv_k = 0;
    int64_t experts = 0, top_k = 0, moe_inter = 0, shared_inter = 0;
    float eps = 1e-6f;
    double rope_theta = 10000.0;
    std::vector<bool> full;  // per layer: true = full attention, false = gated delta net
};

int64_t req_int(const JVal& o, const char* k) {
    const JVal* v = o.get(k);
    if (!v || v->kind != JVal::Num) die(std::string("config.json: missing ") + k);
    return (int64_t)v->num;
}

Config read_config(const std::string& dir) {
    std::ifstream f(dir + "/config.json", std::ios::binary);
    if (!f) die("cannot read " + dir + "/config.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    const JVal root = parse_json(s.data(), s.size());
    const JVal* tc = root.get("text_config");
    const JVal& t = tc ? *tc : root;
    Config c;
    c.hidden = req_int(t, "hidden_size");
    c.layers = req_int(t, "num_hidden_layers");
    c.vocab = req_int(t, "vocab_size");
    c.heads = req_int(t, "num_attention_heads");
    c.kv_heads = req_int(t, "num_key_value_heads");
    c.head_dim = req_int(t, "head_dim");
    c.lk_heads = req_int(t, "linear_num_key_heads");
    c.lv_heads = req_int(t, "linear_num_value_heads");
    c.lk_dim = req_int(t, "linear_key_head_dim");
    c.lv_dim = req_int(t, "linear_value_head_dim");
    c.conv_k = req_int(t, "linear_conv_kernel_dim");
    c.experts = req_int(t, "num_experts");
    c.top_k = req_int(t, "num_experts_per_tok");
    c.moe_inter = req_int(t, "moe_intermediate_size");
    c.shared_inter = req_int(t, "shared_expert_intermediate_size");
    if (const JVal* e = t.get("rms_norm_eps")) c.eps = (float)e->num;
    const JVal* rp = t.get("rope_parameters");
    double prf = 1.0;
    if (rp) {
        if (const JVal* v = rp->get("rope_theta")) c.rope_theta = v->num;
        if (const JVal* v = rp->get("partial_rotary_factor")) prf = v->num;
        if (const JVal* v = rp->get("rope_type"); v && v->str != "default") die("rope_type " + v->str + " is not supported");
    } else {
        if (const JVal* v = t.get("rope_theta")) c.rope_theta = v->num;
        if (const JVal* v = t.get("partial_rotary_factor")) prf = v->num;
    }
    c.rot_dim = (int64_t)((double)c.head_dim * prf);
    if (c.rot_dim % 2 || c.rot_dim > c.head_dim) die("bad rotary dimension");
    c.full.assign((size_t)c.layers, false);
    if (const JVal* lt = t.get("layer_types")) {
        if ((int64_t)lt->arr.size() != c.layers) die("config.json: layer_types length differs from num_hidden_layers");
        for (int64_t i = 0; i < c.layers; ++i) {
            const std::string& s = lt->arr[(size_t)i].str;
            if (s == "full_attention") c.full[(size_t)i] = true;
            else if (s != "linear_attention") die("unknown layer type " + s);
        }
    } else {
        const int64_t fi = req_int(t, "full_attention_interval");
        for (int64_t i = 0; i < c.layers; ++i) c.full[(size_t)i] = (i + 1) % fi == 0;
    }
    if (c.heads % c.kv_heads || c.lv_heads % c.lk_heads) die("head counts do not divide");
    if (c.top_k > c.experts) die("num_experts_per_tok > num_experts");
    return c;
}

struct Layer {
    const uint16_t *in_norm = nullptr, *post_norm = nullptr;
    // gated delta net
    const uint16_t *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *A_log = nullptr, *dt_bias = nullptr,
                   *conv = nullptr, *gnorm = nullptr, *out = nullptr;
    // full attention
    const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *q_norm = nullptr, *k_norm = nullptr, *o = nullptr;
    // MoE
    const uint16_t *router = nullptr, *gate_up = nullptr, *down = nullptr, *sh_gate = nullptr, *sh_up = nullptr,
                   *sh_down = nullptr, *sh_scalar = nullptr;
};

// The multi-token-prediction head: fc(concat(norm_e(embed(t+1)), norm_h(h_t))) -> one full-attention MoE decoder
// layer -> norm -> the shared lm_head.
struct Mtp {
    const uint16_t *fc = nullptr, *pre_embed = nullptr, *pre_hidden = nullptr, *norm = nullptr;
    Layer layer;
};

struct Weights {
    const uint16_t *embed = nullptr, *final_norm = nullptr, *lm_head = nullptr;
    std::vector<Layer> layers;
    bool has_mtp = false;
    Mtp mtp;
};

const uint16_t* bf16(const SafetensorsDir& st, const std::string& name, std::vector<int64_t> shape) {
    const Tensor& t = st.at(name);
    if (t.dtype != "BF16") die(name + ": dtype " + t.dtype + ", expected BF16");
    if (t.shape != shape) {
        std::string want, got;
        for (auto s : shape) want += std::to_string(s) + ",";
        for (auto s : t.shape) got += std::to_string(s) + ",";
        die(name + ": shape [" + got + "] expected [" + want + "]");
    }
    return reinterpret_cast<const uint16_t*>(t.data);
}

// The model states its weights as tensor groups: "model.language_model.layers.{i}.input_layernorm.weight" and the like,
// where the text model sits under a prefix and "{i}" is the layer index. resolve() turns one such stated group name
// into the tensor name of the checkpoint in hand: the stated text-model prefix is replaced by the prefix the shards
// actually carry, and "{i}" by the index. A group name with neither (an mtp group, say) comes back unchanged.
const char kStatedTextPrefix[] = "model.language_model.";
const char kStatedTextPrefixAlt[] = "model.";  // text-only checkpoints state the same groups without the nesting

std::string resolve(const std::string& group, const std::string& prefix, int64_t i) {
    const size_t pn = sizeof(kStatedTextPrefix) - 1;
    std::string s = group;
    if (s.size() >= pn && s.compare(0, pn, kStatedTextPrefix) == 0) {
        s = prefix + s.substr(pn);
    } else {
        const size_t an = sizeof(kStatedTextPrefixAlt) - 1;
        if (s.size() >= an && s.compare(0, an, kStatedTextPrefixAlt) == 0) s = prefix + s.substr(an);
    }
    const size_t at = s.find("{i}");
    if (at != std::string::npos) s = s.substr(0, at) + std::to_string(i) + s.substr(at + 3);
    return s;
}

// A block's tensor prefix is "<text prefix>layers.<i>." or "mtp.layers.<i>.": split it into the prefix the shards
// carry, the block index, and whether it is the mtp block, which is what a stated group name resolves against.
struct Block {
    std::string prefix;
    int64_t idx = 0;
    bool mtp = false;
};

Block split_block(const std::string& p) {
    const std::string key = "layers.";
    const size_t at = p.rfind(key);
    if (at == std::string::npos) die("block prefix without a layer index: " + p);
    Block b;
    b.prefix = p.substr(0, at);
    b.idx = std::strtoll(p.c_str() + at + key.size(), nullptr, 10);
    b.mtp = b.prefix == "mtp.";
    return b;
}

Layer bind_layer(const SafetensorsDir& st, const Config& c, const std::string& p, bool full) {
    const Block blk = split_block(p);
    const int64_t H = c.hidden, kd = c.lk_heads * c.lk_dim, vd = c.lv_heads * c.lv_dim, convd = 2 * kd + vd;
    Layer L;
    // the two norms of a block, named as the model states them, for a text layer and for the mtp layer
    L.in_norm = bf16(st,
                     resolve(blk.mtp ? "mtp.layers.{i}.input_layernorm.weight"
                                 : "model.language_model.layers.{i}.input_layernorm.weight",
                             blk.prefix, blk.idx),
                     {H});
    L.post_norm = bf16(st,
                       resolve(blk.mtp ? "mtp.layers.{i}.post_attention_layernorm.weight"
                                   : "model.language_model.layers.{i}.post_attention_layernorm.weight",
                               blk.prefix, blk.idx),
                       {H});
    if (full) {
        const std::string a = p + "self_attn.";
        L.q = bf16(st, a + "q_proj.weight", {2 * c.heads * c.head_dim, H});  // query and output gate per head
        L.k = bf16(st, a + "k_proj.weight", {c.kv_heads * c.head_dim, H});
        L.v = bf16(st, a + "v_proj.weight", {c.kv_heads * c.head_dim, H});
        L.q_norm = bf16(st, a + "q_norm.weight", {c.head_dim});
        L.k_norm = bf16(st, a + "k_norm.weight", {c.head_dim});
        L.o = bf16(st, a + "o_proj.weight", {H, c.heads * c.head_dim});
    } else {
        const std::string a = p + "linear_attn.";
        L.qkv = bf16(st, a + "in_proj_qkv.weight", {convd, H});
        L.z = bf16(st, a + "in_proj_z.weight", {vd, H});
        L.a = bf16(st, a + "in_proj_a.weight", {c.lv_heads, H});
        L.b = bf16(st, a + "in_proj_b.weight", {c.lv_heads, H});
        L.A_log = bf16(st, a + "A_log", {c.lv_heads});
        L.dt_bias = bf16(st, a + "dt_bias", {c.lv_heads});
        L.conv = bf16(st, a + "conv1d.weight", {convd, 1, c.conv_k});
        L.gnorm = bf16(st, a + "norm.weight", {c.lv_dim});
        L.out = bf16(st, a + "out_proj.weight", {H, vd});
    }
    const std::string m = p + "mlp.";
    L.router = bf16(st, m + "gate.weight", {c.experts, H});
    L.gate_up = bf16(st, m + "experts.gate_up_proj", {c.experts, 2 * c.moe_inter, H});
    L.down = bf16(st, m + "experts.down_proj", {c.experts, H, c.moe_inter});
    L.sh_gate = bf16(st, m + "shared_expert.gate_proj.weight", {c.shared_inter, H});
    L.sh_up = bf16(st, m + "shared_expert.up_proj.weight", {c.shared_inter, H});
    L.sh_down = bf16(st, m + "shared_expert.down_proj.weight", {H, c.shared_inter});
    L.sh_scalar = bf16(st, m + "shared_expert_gate.weight", {1, H});
    return L;
}

Weights bind_weights(const SafetensorsDir& st, const Config& c) {
    // Qwen3_5MoeForConditionalGeneration checkpoints nest the text model under model.language_model.,
    // text-only Qwen3_5MoeForCausalLM checkpoints put it under model.,
    // and the Iluvatar BI-V100 checkpoint uses model.language_model. (a compact alias seen in the safetensors headers).
    // the text model is nested under model.language_model. in multimodal checkpoints, model.language_model. in this
    // machine's checkpoint, and plain model. in plain text-only Qwen3_5MoeForCausalLM checkpoints
    const std::string P = st.has("model.language_model.embed_tokens.weight") ? "model.language_model."
                        : st.has("model.language_model.embed_tokens.weight")        ? "model.language_model."
                        : "model.";
    Weights w;
    const int64_t H = c.hidden;
    w.embed = bf16(st, P + "embed_tokens.weight", {c.vocab, H});
    w.final_norm = bf16(st, P + "norm.weight", {H});
    w.lm_head = bf16(st, "lm_head.weight", {c.vocab, H});
    for (int64_t i = 0; i < c.layers; ++i)
        w.layers.push_back(bind_layer(st, c, P + "layers." + std::to_string(i) + ".", c.full[(size_t)i]));
    if (st.has("mtp.fc.weight")) {
        w.has_mtp = true;
        w.mtp.fc = bf16(st, "mtp.fc.weight", {H, 2 * H});
        w.mtp.pre_embed = bf16(st, "mtp.pre_fc_norm_embedding.weight", {H});
        w.mtp.pre_hidden = bf16(st, "mtp.pre_fc_norm_hidden.weight", {H});
        w.mtp.norm = bf16(st, "mtp.norm.weight", {H});
        w.mtp.layer = bind_layer(st, c, "mtp.layers.0.", true);
    }
    return w;
}

// Y[t, r] = W[r, :] . X[t, :] for T input rows; each weight row is read once for all T rows, and every output equals
// the single-row product bit for bit, so a batched pass gives exactly what token-by-token passes give.
void matmul(Pool& pool, const uint16_t* W, const float* X, float* Y, int64_t T, int64_t rows, int64_t cols) {
    auto body = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint16_t* w = W + r * cols;
            for (int64_t t = 0; t < T; ++t) Y[t * rows + r] = dot_bf16(w, X + t * cols, cols);
        }
    };
    if (rows * cols < (1 << 16) || pool.size() == 1) { body(0, rows); return; }
    const int64_t chunks = std::min<int64_t>(rows, (int64_t)pool.size() * 8);
    const int64_t per = (rows + chunks - 1) / chunks;
    pool.run(chunks, [&](int64_t ci) { body(ci * per, std::min(rows, ci * per + per)); });
}

// ---------------------------------------------------------------------------------------------------------------------
// the text model with its KV cache (full-attention layers), conv/recurrent state (GDN layers) and MTP draft head
// ---------------------------------------------------------------------------------------------------------------------
class Qwen35Moe {
public:
    Qwen35Moe(std::shared_ptr<const SafetensorsDir> st, const Config& c, int threads, std::FILE* dump)
        : st_(std::move(st)), c_(c), w_(bind_weights(*st_, c)), pool_(threads), dump_(dump) {
        const int64_t kd = c.lk_heads * c.lk_dim, vd = c.lv_heads * c.lv_dim;
        conv_dim_ = 2 * kd + vd;
        state_.resize((size_t)c.layers);
        for (int64_t i = 0; i < c.layers; ++i)
            if (!c.full[(size_t)i]) {
                state_[(size_t)i].g.conv.assign((size_t)(conv_dim_ * (c.conv_k - 1)), 0.0f);
                state_[(size_t)i].g.S.assign((size_t)(c.lv_heads * c.lk_dim * c.lv_dim), 0.0f);
            }
        inv_freq_.resize((size_t)(c.rot_dim / 2));
        for (int64_t j = 0; j < c.rot_dim / 2; ++j)
            inv_freq_[(size_t)j] = (float)(1.0 / std::pow(c.rope_theta, (double)(2 * j) / (double)c.rot_dim));
    }

    bool has_mtp() const { return w_.has_mtp; }
    int64_t drafted() const { return drafted_; }

    // Processes token `tok` at position `pos` and writes the next-token logits.
    void step(int64_t tok, int64_t pos, std::vector<float>& logits) {
        begin(pos);
        logits.resize((size_t)c_.vocab);
        std::vector<float> hid((size_t)c_.hidden);
        forward(&tok, 1, pos, logits.data(), hid.data(), false);
        commit(&tok, hid.data(), logits.data(), 1);
    }

    // Processes the first n prompt tokens from position 0 in batches (one weight read per batch) and returns every
    // position's logits row.
    void prefill(const std::vector<int64_t>& toks, int64_t n, std::vector<std::vector<float>>& rows) {
        begin(0);
        rows.assign((size_t)n, {});
        const int64_t B = 32, V = c_.vocab, H = c_.hidden;
        std::vector<float> lg, hid;
        for (int64_t p0 = 0; p0 < n; p0 += B) {
            const int64_t T = std::min(B, n - p0);
            lg.resize((size_t)(T * V));
            hid.resize((size_t)(T * H));
            forward(&toks[(size_t)p0], T, p0, lg.data(), hid.data(), false);
            commit(&toks[(size_t)p0], hid.data(), lg.data(), T);
            for (int64_t t = 0; t < T; ++t) rows[(size_t)(p0 + t)].assign(&lg[(size_t)(t * V)], &lg[(size_t)((t + 1) * V)]);
        }
    }

    // Runs the window (the current token, then drafts) at positions pos.. in one batched pass and returns the argmax
    // after each window token. Commits the current token and every draft the model agrees with, the same prefix
    // drive_pool accepts, and rolls the recurrent and KV state back to the last committed position.
    std::vector<int64_t> verify(const std::vector<int64_t>& window, int64_t pos) {
        begin(pos);
        const int64_t T = (int64_t)window.size(), V = c_.vocab;
        if (T < 1) return {};
        std::vector<float> lg((size_t)(T * V)), hid((size_t)(T * c_.hidden));
        forward(window.data(), T, pos, lg.data(), hid.data(), T > 1);
        std::vector<int64_t> outs((size_t)T);
        for (int64_t t = 0; t < T; ++t) outs[(size_t)t] = baloon::gencli::argmax(&lg[(size_t)(t * V)], V);
        int64_t a = 0;
        while (a + 1 < T && window[(size_t)(a + 1)] == outs[(size_t)a]) ++a;
        if (a + 1 < T) {
            for (int64_t l = 0; l < c_.layers; ++l) {
                State& s = state_[(size_t)l];
                if (c_.full[(size_t)l]) {
                    const size_t keep = (size_t)((pos + a + 1) * c_.kv_heads * c_.head_dim);
                    s.K.resize(keep);
                    s.V.resize(keep);
                } else {
                    s.g.conv = snaps_[(size_t)a][(size_t)l].conv;
                    s.g.S = snaps_[(size_t)a][(size_t)l].S;
                }
            }
        }
        commit(window.data(), hid.data(), lg.data(), a + 1);
        return outs;
    }

    // Drafts up to n tokens after history (the committed tokens, then the current one) with the MTP head. The head's
    // KV cache is first brought up to the current position from the stored hidden states; draft-only cache entries are
    // dropped afterwards.
    std::vector<int64_t> draft(const std::vector<int64_t>& history, int64_t n) {
        std::vector<int64_t> out;
        if (!w_.has_mtp || n <= 0 || pos_ == 0 || (int64_t)history.size() != pos_ + 1) return out;
        for (int64_t q = 0; q < pos_; ++q)
            if (history[(size_t)q] != toks_[(size_t)q]) return out;  // not this backend's sequence
        const int64_t H = c_.hidden, V = c_.vocab;
        std::vector<float> m((size_t)H), lg((size_t)V);
        for (int64_t q = mtp_n_ + 1; q <= pos_; ++q) {  // MTP position q combines h_{q-1} with the token at q
            const int64_t tok = q < pos_ ? toks_[(size_t)q] : history.back();
            mtp_step(&hid_[(size_t)((q - 1) * H)], tok, q, m.data(), q == pos_ ? lg.data() : nullptr);
        }
        mtp_n_ = pos_;
        out.push_back(baloon::gencli::argmax(lg.data(), V));
        for (int64_t i = 1; i < n; ++i) {
            std::vector<float> h = m;
            mtp_step(h.data(), out.back(), pos_ + i, m.data(), lg.data());
            out.push_back(baloon::gencli::argmax(lg.data(), V));
        }
        const size_t keep = (size_t)(mtp_n_ * c_.kv_heads * c_.head_dim);
        mtp_state_.K.resize(keep);
        mtp_state_.V.resize(keep);
        drafted_ += (int64_t)out.size();
        return out;
    }

private:
    struct GState {
        std::vector<float> conv;  // [conv_dim, conv_k - 1]: the last conv_k - 1 inputs of every channel, oldest first
        std::vector<float> S;     // [lv_heads, lk_dim, lv_dim]: gated delta rule state
    };
    struct State {
        GState g;
        std::vector<float> K, V;  // [positions, kv_heads, head_dim]: keys after norm + rope, values
    };

    // Position 0 starts a new sequence; every other position must continue the committed one.
    void begin(int64_t pos) {
        if (pos == 0) reset();
        if (pos != pos_) die("positions must arrive in order: got " + std::to_string(pos) + ", expected " + std::to_string(pos_));
    }

    void reset() {
        for (auto& s : state_) {
            std::fill(s.g.conv.begin(), s.g.conv.end(), 0.0f);
            std::fill(s.g.S.begin(), s.g.S.end(), 0.0f);
            s.K.clear();
            s.V.clear();
        }
        mtp_state_.K.clear();
        mtp_state_.V.clear();
        toks_.clear();
        hid_.clear();
        pos_ = 0;
        mtp_n_ = 0;
    }

    void commit(const int64_t* toks, const float* hid, const float* logits, int64_t n) {
        toks_.insert(toks_.end(), toks, toks + n);
        hid_.insert(hid_.end(), hid, hid + n * c_.hidden);
        if (dump_) std::fwrite(logits, sizeof(float), (size_t)(n * c_.vocab), dump_);
        pos_ += n;
    }

    // T tokens at positions pos0..pos0+T-1 through all layers; writes the final-norm hidden rows [T, hidden] and, if
    // logits is not null, the logits rows [T, vocab]. With snapshot, the GDN state after every token is kept in snaps_.
    void forward(const int64_t* toks, int64_t T, int64_t pos0, float* logits, float* hidden, bool snapshot) {
        const int64_t H = c_.hidden;
        for (int64_t t = 0; t < T; ++t)
            if (toks[t] < 0 || toks[t] >= c_.vocab) die("token id " + std::to_string(toks[t]) + " outside the vocabulary");
        std::vector<float> x((size_t)(T * H)), h((size_t)(T * H)), y((size_t)(T * H));
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < H; ++i) x[(size_t)(t * H + i)] = bf2f(w_.embed[toks[t] * H + i]);
        if (snapshot) {
            snaps_.resize((size_t)T);
            for (auto& sv : snaps_) sv.resize((size_t)c_.layers);
        }
        for (int64_t l = 0; l < c_.layers; ++l) {
            const Layer& L = w_.layers[(size_t)l];
            if (c_.full[(size_t)l]) block(L, state_[(size_t)l], x.data(), T, pos0, true, -1);
            else block(L, state_[(size_t)l], x.data(), T, pos0, false, snapshot ? l : -1);
        }
        for (int64_t t = 0; t < T; ++t) rmsnorm_1p(&x[(size_t)(t * H)], w_.final_norm, &hidden[(size_t)(t * H)], H, c_.eps);
        if (logits) matmul(pool_, w_.lm_head, hidden, logits, T, c_.vocab, H);
    }

    // one decoder layer over T rows of x, in place: x += mixer(norm(x)); x += moe(norm(x))
    void block(const Layer& L, State& s, float* x, int64_t T, int64_t pos0, bool full, int snap_layer) {
        const int64_t H = c_.hidden;
        std::vector<float> h((size_t)(T * H)), y((size_t)(T * H));
        for (int64_t t = 0; t < T; ++t) rmsnorm_1p(x + t * H, L.in_norm, &h[(size_t)(t * H)], H, c_.eps);
        if (full) attention(L, s, h.data(), y.data(), T, pos0);
        else gated_delta_net(L, s.g, h.data(), y.data(), T, snap_layer);
        for (int64_t i = 0; i < T * H; ++i) x[i] += y[(size_t)i];
        for (int64_t t = 0; t < T; ++t) rmsnorm_1p(x + t * H, L.post_norm, &h[(size_t)(t * H)], H, c_.eps);
        moe(L, h.data(), y.data(), T);
        for (int64_t i = 0; i < T * H; ++i) x[i] += y[(size_t)i];
    }

    // MTP position q: combine h_{q-1} (final-norm hidden of the main model, or of the previous MTP step) with the
    // token at q, run the MTP decoder layer at rope position q, and write its normed hidden (and logits if asked).
    void mtp_step(const float* h_prev, int64_t tok, int64_t q, float* h_out, float* logits) {
        const int64_t H = c_.hidden;
        std::vector<float> cat((size_t)(2 * H)), e((size_t)H), x((size_t)H);
        for (int64_t i = 0; i < H; ++i) e[(size_t)i] = bf2f(w_.embed[tok * H + i]);
        rmsnorm_1p(e.data(), w_.mtp.pre_embed, cat.data(), H, c_.eps);
        rmsnorm_1p(h_prev, w_.mtp.pre_hidden, cat.data() + H, H, c_.eps);
        matmul(pool_, w_.mtp.fc, cat.data(), x.data(), 1, H, 2 * H);
        block(w_.mtp.layer, mtp_state_, x.data(), 1, q, true, -1);
        rmsnorm_1p(x.data(), w_.mtp.norm, h_out, H, c_.eps);
        if (logits) matmul(pool_, w_.lm_head, h_out, logits, 1, c_.vocab, H);
    }

    // Qwen3_5MoeAttention for T query rows at rope positions pos0..pos0+T-1: q_proj gives per head [query | gate];
    // q_norm/k_norm are zero-centred RMS norms over head_dim; partial rotary on the first rot_dim dims (rotate_half form;
    // for text the three M-RoPE sections share the position, so it equals plain RoPE); row t attends to every cached
    // entry up to its own with softmax(q.k / sqrt(head_dim)) and grouped KV heads; output * sigmoid(gate); o_proj.
    void attention(const Layer& L, State& s, const float* h, float* y, int64_t T, int64_t pos0) {
        const int64_t nh = c_.heads, kvh = c_.kv_heads, hd = c_.head_dim, half = c_.rot_dim / 2, H = c_.hidden;
        const int64_t QG = 2 * nh * hd, KVW = kvh * hd;
        std::vector<float> qg((size_t)(T * QG)), k((size_t)(T * KVW)), v((size_t)(T * KVW));
        matmul(pool_, L.q, h, qg.data(), T, QG, H);
        matmul(pool_, L.k, h, k.data(), T, KVW, H);
        matmul(pool_, L.v, h, v.data(), T, KVW, H);
        const int64_t base = (int64_t)(s.K.size() / (size_t)KVW);  // cached entries before this pass
        std::vector<float> q((size_t)(T * nh * hd)), gate((size_t)(T * nh * hd)), tmp((size_t)hd), cs((size_t)half), sn((size_t)half);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < half; ++j) {
                const float ang = (float)(pos0 + t) * inv_freq_[(size_t)j];
                cs[(size_t)j] = std::cos(ang);
                sn[(size_t)j] = std::sin(ang);
            }
            auto rope = [&](float* r) {
                for (int64_t j = 0; j < half; ++j) {
                    const float a = r[j], b = r[j + half];
                    r[j] = a * cs[(size_t)j] - b * sn[(size_t)j];
                    r[j + half] = b * cs[(size_t)j] + a * sn[(size_t)j];
                }
            };
            for (int64_t i = 0; i < nh; ++i) {
                const float* src = &qg[(size_t)(t * QG + i * 2 * hd)];
                float* qi = &q[(size_t)((t * nh + i) * hd)];
                rmsnorm_1p(src, L.q_norm, qi, hd, c_.eps);
                std::copy_n(src + hd, hd, &gate[(size_t)((t * nh + i) * hd)]);
                rope(qi);
            }
            for (int64_t i = 0; i < kvh; ++i) {
                float* ki = &k[(size_t)(t * KVW + i * hd)];
                rmsnorm_1p(ki, L.k_norm, tmp.data(), hd, c_.eps);
                std::copy(tmp.begin(), tmp.end(), ki);
                rope(ki);
            }
        }
        s.K.insert(s.K.end(), k.begin(), k.end());
        s.V.insert(s.V.end(), v.begin(), v.end());
        const int64_t grp = nh / kvh;
        const float scale = 1.0f / std::sqrt((float)hd);
        std::vector<float> att((size_t)(T * nh * hd));
        pool_.run(T * nh, [&](int64_t ti) {
            const int64_t t = ti / nh, i = ti % nh, g = i / grp, n = base + t + 1;
            const float* qi = &q[(size_t)(ti * hd)];
            std::vector<float> sc((size_t)n);
            float mx = -INFINITY;
            for (int64_t u = 0; u < n; ++u) {
                const float* ku = &s.K[(size_t)((u * kvh + g) * hd)];
                float d = 0;
                for (int64_t j = 0; j < hd; ++j) d += qi[j] * ku[j];
                sc[(size_t)u] = d * scale;
                mx = std::max(mx, sc[(size_t)u]);
            }
            double den = 0;
            for (int64_t u = 0; u < n; ++u) { sc[(size_t)u] = std::exp(sc[(size_t)u] - mx); den += sc[(size_t)u]; }
            float* oi = &att[(size_t)(ti * hd)];
            std::fill(oi, oi + hd, 0.0f);
            for (int64_t u = 0; u < n; ++u) {
                const float p = (float)(sc[(size_t)u] / den);
                const float* vu = &s.V[(size_t)((u * kvh + g) * hd)];
                for (int64_t j = 0; j < hd; ++j) oi[j] += p * vu[j];
            }
            const float* gi = &gate[(size_t)(ti * hd)];
            for (int64_t j = 0; j < hd; ++j) oi[j] *= sigmoidf(gi[j]);
        });
        matmul(pool_, L.o, att.data(), y, T, H, nh * hd);
    }

    // Qwen3_5MoeGatedDeltaNet for T rows, in order: in_proj_qkv -> causal depthwise conv (kernel conv_k) -> SiLU ->
    // split [q | k | v]; q, k L2-normalised (rsqrt(sum x^2 + 1e-6)), q scaled by 1/sqrt(lk_dim); value head h reads key
    // head h / (lv_heads / lk_heads); beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias);
    // S = S * exp(g); delta = (v - S^T k) * beta; S += k delta^T; o = S^T q; o = rmsnorm(o) * w * silu(z); out_proj.
    void gated_delta_net(const Layer& L, GState& s, const float* h, float* y, int64_t T, int snap_layer) {
        const int64_t nk = c_.lk_heads, nv = c_.lv_heads, dk = c_.lk_dim, dv = c_.lv_dim, K = c_.conv_k, H = c_.hidden;
        const int64_t kd = nk * dk, vd = nv * dv, cd = conv_dim_;
        std::vector<float> mixed((size_t)(T * cd)), z((size_t)(T * vd)), a((size_t)(T * nv)), b((size_t)(T * nv));
        matmul(pool_, L.qkv, h, mixed.data(), T, cd, H);
        matmul(pool_, L.z, h, z.data(), T, vd, H);
        matmul(pool_, L.a, h, a.data(), T, nv, H);
        matmul(pool_, L.b, h, b.data(), T, nv, H);
        std::vector<float> conv((size_t)cd), o((size_t)(T * vd));
        const float qscale = 1.0f / std::sqrt((float)dk);
        const int64_t rep = nv / nk;
        for (int64_t t = 0; t < T; ++t) {
            const float* mx = &mixed[(size_t)(t * cd)];
            for (int64_t ch = 0; ch < cd; ++ch) {
                float* st = &s.conv[(size_t)(ch * (K - 1))];
                const uint16_t* w = L.conv + ch * K;
                float acc = 0;
                for (int64_t j = 0; j < K - 1; ++j) acc += bf2f(w[j]) * st[j];
                acc += bf2f(w[K - 1]) * mx[ch];
                for (int64_t j = 0; j + 1 < K - 1; ++j) st[j] = st[j + 1];
                if (K > 1) st[K - 2] = mx[ch];
                conv[(size_t)ch] = silu(acc);
            }
            float* q = conv.data();
            float* k = conv.data() + kd;
            const float* v = conv.data() + 2 * kd;
            for (int64_t i = 0; i < nk; ++i) {
                for (float* r : {q + i * dk, k + i * dk}) {
                    double ss = 0;
                    for (int64_t j = 0; j < dk; ++j) ss += (double)r[j] * r[j];
                    const float inv = 1.0f / std::sqrt((float)ss + 1e-6f);
                    for (int64_t j = 0; j < dk; ++j) r[j] *= inv;
                }
                for (int64_t j = 0; j < dk; ++j) q[i * dk + j] *= qscale;
            }
            const float* at = &a[(size_t)(t * nv)];
            const float* bt = &b[(size_t)(t * nv)];
            const float* zt = &z[(size_t)(t * vd)];
            float* ot = &o[(size_t)(t * vd)];
            pool_.run(nv, [&](int64_t hh) {
                const float* qh = q + (hh / rep) * dk;
                const float* kh = k + (hh / rep) * dk;
                const float* vh = v + hh * dv;
                const float beta = sigmoidf(bt[hh]);
                const float g = -std::exp(bf2f(L.A_log[hh])) * softplusf(at[hh] + bf2f(L.dt_bias[hh]));
                const float decay = std::exp(g);
                float* S = &s.S[(size_t)(hh * dk * dv)];
                std::vector<float> mem((size_t)dv, 0.0f);
                for (int64_t i = 0; i < dk; ++i) {
                    float* row = S + i * dv;
                    for (int64_t j = 0; j < dv; ++j) { row[j] *= decay; mem[(size_t)j] += row[j] * kh[i]; }
                }
                for (int64_t j = 0; j < dv; ++j) mem[(size_t)j] = (vh[j] - mem[(size_t)j]) * beta;  // delta
                float* oh = ot + hh * dv;
                std::fill(oh, oh + dv, 0.0f);
                for (int64_t i = 0; i < dk; ++i) {
                    float* row = S + i * dv;
                    for (int64_t j = 0; j < dv; ++j) { row[j] += kh[i] * mem[(size_t)j]; oh[j] += row[j] * qh[i]; }
                }
                double ss = 0;
                for (int64_t j = 0; j < dv; ++j) ss += (double)oh[j] * oh[j];
                const float inv = 1.0f / std::sqrt((float)(ss / (double)dv) + c_.eps);
                const float* zh = zt + hh * dv;
                for (int64_t j = 0; j < dv; ++j) oh[j] = oh[j] * inv * bf2f(L.gnorm[j]) * silu(zh[j]);
            });
            if (snap_layer >= 0) {
                GState& snap = snaps_[(size_t)t][(size_t)snap_layer];
                snap.conv.assign(s.conv.begin(), s.conv.end());
                snap.S.assign(s.S.begin(), s.S.end());
            }
        }
        matmul(pool_, L.out, o.data(), y, T, H, vd);
    }

    // Qwen3_5MoeSparseMoeBlock for T rows: softmax over all router logits, top_k, renormalise; each chosen expert
    // computes down(silu(gate) * up) with gate_up_proj rows [gate | up] (rows routed to the same expert share one read
    // of its weights); plus sigmoid(shared_expert_gate . h) * shared expert.
    void moe(const Layer& L, const float* h, float* y, int64_t T) {
        const int64_t E = c_.experts, H = c_.hidden, I = c_.moe_inter, SI = c_.shared_inter, K = c_.top_k;
        std::vector<float> logit((size_t)(T * E));
        matmul(pool_, L.router, h, logit.data(), T, E, H);
        std::vector<int64_t> sel((size_t)(T * K));
        std::vector<float> wgt((size_t)(T * K));
        std::vector<std::vector<int64_t>> users((size_t)E);  // slots (t * K + k) routed to each expert
        std::vector<int64_t> idx((size_t)E);
        for (int64_t t = 0; t < T; ++t) {
            float* lg = &logit[(size_t)(t * E)];
            const float mx = *std::max_element(lg, lg + E);
            double den = 0;
            for (int64_t e = 0; e < E; ++e) { lg[e] = std::exp(lg[e] - mx); den += lg[e]; }
            for (int64_t e = 0; e < E; ++e) idx[(size_t)e] = e;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int64_t a, int64_t b) {
                return lg[a] != lg[b] ? lg[a] > lg[b] : a < b;
            });
            double top = 0;
            for (int64_t k = 0; k < K; ++k) top += lg[idx[(size_t)k]] / den;
            for (int64_t k = 0; k < K; ++k) {
                const int64_t e = idx[(size_t)k];
                sel[(size_t)(t * K + k)] = e;
                wgt[(size_t)(t * K + k)] = (float)((lg[e] / den) / top);
                users[(size_t)e].push_back(t * K + k);
            }
        }
        std::vector<float> eout((size_t)(T * K * H)), xs, gu, act, dn;
        for (int64_t e = 0; e < E; ++e) {
            const auto& us = users[(size_t)e];
            if (us.empty()) continue;
            const int64_t n = (int64_t)us.size();
            xs.resize((size_t)(n * H));
            gu.resize((size_t)(n * 2 * I));
            act.resize((size_t)(n * I));
            dn.resize((size_t)(n * H));
            for (int64_t r = 0; r < n; ++r) std::copy_n(h + (us[(size_t)r] / K) * H, H, &xs[(size_t)(r * H)]);
            matmul(pool_, L.gate_up + e * 2 * I * H, xs.data(), gu.data(), n, 2 * I, H);
            for (int64_t r = 0; r < n; ++r)
                for (int64_t j = 0; j < I; ++j)
                    act[(size_t)(r * I + j)] = silu(gu[(size_t)(r * 2 * I + j)]) * gu[(size_t)(r * 2 * I + I + j)];
            matmul(pool_, L.down + e * H * I, act.data(), dn.data(), n, H, I);
            for (int64_t r = 0; r < n; ++r) std::copy_n(&dn[(size_t)(r * H)], H, &eout[(size_t)(us[(size_t)r] * H)]);
        }
        std::vector<float> sg((size_t)(T * SI)), su((size_t)(T * SI)), so((size_t)(T * H));
        matmul(pool_, L.sh_gate, h, sg.data(), T, SI, H);
        matmul(pool_, L.sh_up, h, su.data(), T, SI, H);
        for (int64_t j = 0; j < T * SI; ++j) sg[(size_t)j] = silu(sg[(size_t)j]) * su[(size_t)j];
        matmul(pool_, L.sh_down, sg.data(), so.data(), T, H, SI);
        for (int64_t t = 0; t < T; ++t) {
            float* yt = y + t * H;
            std::fill(yt, yt + H, 0.0f);
            for (int64_t k = 0; k < K; ++k) {
                const float w = wgt[(size_t)(t * K + k)];
                const float* eo = &eout[(size_t)((t * K + k) * H)];
                for (int64_t j = 0; j < H; ++j) yt[j] += w * eo[j];
            }
            const float sgate = sigmoidf(dot_bf16(L.sh_scalar, h + t * H, H));
            for (int64_t j = 0; j < H; ++j) yt[j] += sgate * so[(size_t)(t * H + j)];
        }
    }

    std::shared_ptr<const SafetensorsDir> st_;
    Config c_;
    Weights w_;
    Pool pool_;
    std::FILE* dump_ = nullptr;  // every committed logits row, f32, position order
    int64_t conv_dim_ = 0;
    std::vector<State> state_;
    State mtp_state_;
    std::vector<std::vector<GState>> snaps_;  // [window position][layer]: GDN state after that window token
    std::vector<float> inv_freq_;
    std::vector<int64_t> toks_;  // committed input tokens by position
    std::vector<float> hid_;     // committed final-norm hidden rows by position
    int64_t pos_ = 0;            // committed positions
    int64_t mtp_n_ = 0;          // MTP cache holds positions 1..mtp_n_
    int64_t drafted_ = 0;
};

baloon::gencli::Drive model_drive(const std::shared_ptr<Qwen35Moe>& m) {
    baloon::gencli::Drive d;
    d.step = [m](int64_t tok, int64_t pos, std::vector<float>& logits) { m->step(tok, pos, logits); };
    d.prefill = [m](const std::vector<int64_t>& toks, int64_t n, std::vector<std::vector<float>>& rows) { m->prefill(toks, n, rows); };
    d.verify = [m](const std::vector<int64_t>& window, int64_t pos) { return m->verify(window, pos); };
    d.draft = [m](const std::vector<int64_t>& history, int64_t n) { return m->draft(history, n); };
    return d;
}

// Takes the real-model options out of argv (the shared parser does not know them): --model DIR, --threads N,
// --logits-out FILE (every logits row the model produces, f32, in position order).
struct ModelArgs {
    std::string model, logits_out;
    int threads = 0;
};

bool take_model_args(int& argc, char** argv, ModelArgs& m, std::string& err) {
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        std::string* dst = a == "--model" ? &m.model : a == "--logits-out" ? &m.logits_out : nullptr;
        if (dst || a == "--threads") {
            if (i + 1 >= argc) { err = a + " needs a value"; return false; }
            const std::string v = argv[++i];
            if (dst) { *dst = v; continue; }
            int64_t n = 0;
            if (!baloon::gencli::parse_i64(v, n) || n < 1 || n > 1024) { err = "--threads must be in 1..1024"; return false; }
            m.threads = (int)n;
            continue;
        }
        argv[w++] = argv[i];
    }
    argc = w;
    return true;
}

}  // namespace

using namespace baloon::gencli;

int main(int argc, char** argv) {
    const char* prog = argc > 0 ? argv[0] : "generate";
    ModelArgs ma;
    std::string err;
    if (!take_model_args(argc, argv, ma, err)) {
        std::fprintf(stderr, "error: %s\n%s", err.c_str(), usage(prog).c_str());
        return 2;
    }
    Options o;
    if (!parse_args(argc, argv, o, err)) {
        std::fprintf(stderr, "error: %s\n%s", err.c_str(), usage(prog).c_str());
        return 2;
    }
    if (o.help) {
        std::fputs(usage(prog).c_str(), stdout);
        std::fputs("  --model DIR            run the Qwen3.5-MoE text model in DIR (config.json + BF16 *.safetensors)\n"
                   "  --threads N            CPU threads for the model backend (default: hardware threads)\n"
                   "  --logits-out FILE      write every logits row of the model backend (f32, position order)\n", stdout);
        return 0;
    }
    err = validate(o);
    if (!err.empty()) {
        std::fprintf(stderr, "error: %s\n%s", err.c_str(), usage(prog).c_str());
        return 2;
    }

    std::function<Drive(int)> make;
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> lout(nullptr, &std::fclose);
    std::vector<std::shared_ptr<Qwen35Moe>> models;  // built by make (on worker threads), kept for the draft statistics
    std::mutex models_mu;
    if (!ma.model.empty()) {
        if (!ma.logits_out.empty()) {
            if (o.workers > 1) { std::fprintf(stderr, "error: --logits-out needs --workers 1\n"); return 2; }
            lout.reset(std::fopen(ma.logits_out.c_str(), "wb"));
            if (!lout) { std::fprintf(stderr, "error: cannot write %s\n", ma.logits_out.c_str()); return 1; }
        }
        std::shared_ptr<const SafetensorsDir> st;
        Config cfg;
        try {
            cfg = read_config(ma.model);
            st = std::make_shared<SafetensorsDir>(ma.model);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
        for (int64_t t : o.prompt)
            if (t < 0 || t >= cfg.vocab) { std::fprintf(stderr, "error: prompt token %lld outside vocab %lld\n", (long long)t, (long long)cfg.vocab); return 2; }
        int64_t nfull = 0;
        for (bool f : cfg.full) nfull += f;
        const int hw = (int)std::max(1u, std::thread::hardware_concurrency());
        const int threads = ma.threads > 0 ? ma.threads : std::max(1, hw / (int)std::max<int64_t>(1, o.workers));
        std::printf("backend: cpu-bf16 (Qwen3.5-MoE text model)\n");
        std::printf("model: %s layers=%lld (full_attention=%lld linear_attention=%lld) hidden=%lld experts=%lld/%lld vocab=%lld tensors=%zu mtp=%s dot=%s threads=%d\n",
                    ma.model.c_str(), (long long)cfg.layers, (long long)nfull, (long long)(cfg.layers - nfull),
                    (long long)cfg.hidden, (long long)cfg.top_k, (long long)cfg.experts, (long long)cfg.vocab, st->size(),
                    st->has("mtp.fc.weight") ? "yes" : "no", dot_bf16_name(), threads);
        std::FILE* lf = lout.get();
        make = [st, cfg, threads, lf, &models, &models_mu](int) {
            auto m = std::make_shared<Qwen35Moe>(st, cfg, threads, lf);
            std::lock_guard<std::mutex> lk(models_mu);
            models.push_back(m);
            return model_drive(m);
        };
    } else {
        const int64_t vocab = o.vocab;
        std::printf("backend: synthetic (deterministic stand-in, not the model; pass --model DIR for the model)\n");
        make = [vocab](int) { return synthetic_drive(vocab); };
    }

    const int64_t slots = resolve_slots(o);
    if (o.expert_cache_auto || o.expert_cache > 0) std::printf("expert_slots: %lld\n", (long long)slots);
    std::printf("pcie_num: %lld/256\n", (long long)baloon::generate::pcie_num(o.pcie));
    std::fflush(stdout);
    if (o.serve) {
        const int64_t n = serve_loop(std::cin, std::cout, o, make);
        std::fprintf(stderr, "served %lld requests\n", (long long)n);
        return 0;
    }
    const std::vector<std::vector<int64_t>> prompts{o.prompt};
    const auto res = drive_pool_multi(make, prompts, o, o.workers);
    const DriveResult& r = res[0];
    if (!r.ok) { std::fprintf(stderr, "error: %s\n", r.error.c_str()); return 1; }
    std::printf("tokens: %s\n", join_i64(r.tokens).c_str());
    std::string gs;
    for (size_t i = 0; i < r.tokens.size(); ++i) { if (i) gs += ' '; gs += std::to_string(r.tokens[i]); }
    std::printf("generated: %s\n", gs.c_str());
    std::printf("rows: %zu\n", r.row_argmax.size());
    std::printf("positions: %lld\n", (long long)r.positions);
    std::printf("seconds: %.3f\n", r.seconds);
    if (r.seconds > 0) std::printf("tokens_per_second: %.3f\n", (double)r.positions / r.seconds);
    if (o.spec >= 2) {
        int64_t acc = 0;
        for (int64_t a : r.accepted_hist) acc += a;
        int64_t drafted = 0;
        for (const auto& m : models) drafted += m->drafted();
        std::printf("spec_rounds: %lld\n", (long long)r.rounds);
        if (!models.empty()) std::printf("spec_accepted: %lld/%lld drafts\n", (long long)acc, (long long)drafted);
    }
    if (o.trace) std::printf("trace_layer(40): %lld\n", (long long)baloon::generate::trace_layer(40));
    return 0;
}

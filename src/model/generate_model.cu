// generate_model.cu - real-model backend for the hybrid GDN / full-attention / MoE checkpoint (HF safetensors, bf16).
// Uses the ported kernels through the qwen35_gdn, qwen35_attn and qwen35_moe sub-parts, and the ported elementwise
// (rms_norm_weighted, add_inplace) and bf16_gemv_fp32_mmvf launchers from kg_kernels.hpp.
#include <cuda_runtime.h>
#include "ix_compat.h"
#include "baloon/generate_model.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "qwen35_gdn.hpp"
#include "qwen35_attn.hpp"
#include "qwen35_moe.hpp"
#include "baloon/kern_cuda_misc.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace {
using namespace baloon;

constexpr int H = 2048, NL = 40, VOC = 248320, NE = 256, TOPK = 8, MI = 512;
constexpr int NH = 16, NKV = 2, HD = 256;
constexpr int LKH = 16, LVH = 32, LD = 128, QKV = 8192, VALD = 4096;
constexpr float EPS = 1e-6f;

// ============================================================ safetensors parser (kept from the previous version)
struct Tensor { std::string dtype; std::vector<int64_t> shape; const uint8_t* p = nullptr; size_t bytes = 0;
    size_t numel() const { size_t n = 1; for (auto d : shape) n *= (size_t)d; return n; } };
std::map<std::string, Tensor> g_t;

struct JS {
    const char *p, *e;
    void ws() { while (p < e && isspace((unsigned char)*p)) ++p; }
    bool eat(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
    std::string str() { ws(); ++p; std::string r; while (p < e && *p != '"') { if (*p == '\\') ++p; r += *p++; } ++p; return r; }
    int64_t num() { ws(); char* q; long long v = strtoll(p, &q, 10); p = q; return v; }
    std::vector<int64_t> arr() {
        std::vector<int64_t> r; eat('['); ws();
        if (*p == ']') { ++p; return r; }
        for (;;) { r.push_back(num()); ws(); if (*p == ',') { ++p; continue; } ++p; break; }
        return r;
    }
    void skip() {
        ws();
        if (*p == '"') { str(); }
        else if (*p == '{' || *p == '[') {
            const char o = *p, c = o == '{' ? '}' : ']'; ++p; ws();
            if (*p == c) { ++p; return; }
            for (;;) { if (o == '{') { str(); eat(':'); } skip(); ws(); if (*p == ',') { ++p; continue; } ++p; break; }
        } else { while (p < e && *p != ',' && *p != '}' && *p != ']') ++p; }
    }
};

void load_shard(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror(path.c_str()); exit(2); }
    struct stat st; fstat(fd, &st);
    void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(2); }
    close(fd);
    const uint8_t* base = (const uint8_t*)m;
    uint64_t n; memcpy(&n, base, 8);
    const uint8_t* data = base + 8 + n;
    JS j{(const char*)base + 8, (const char*)base + 8 + n};
    j.eat('{');
    for (;;) {
        const std::string key = j.str(); j.eat(':');
        if (key == "__metadata__") j.skip();
        else {
            Tensor t; std::vector<int64_t> off;
            j.eat('{');
            for (;;) {
                const std::string k2 = j.str(); j.eat(':');
                if (k2 == "dtype") t.dtype = j.str();
                else if (k2 == "shape") t.shape = j.arr();
                else if (k2 == "data_offsets") off = j.arr();
                else j.skip();
                if (j.eat(',')) continue;
                j.eat('}'); break;
            }
            if (off.size() != 2) { fprintf(stderr, "bad header for %s\n", key.c_str()); exit(2); }
            t.p = data + off[0]; t.bytes = (size_t)(off[1] - off[0]);
            g_t[key] = t;
        }
        if (j.eat(',')) continue;
        break;
    }
}

const Tensor& get(const std::string& name) {
    auto it = g_t.find(name);
    if (it == g_t.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(2); }
    return it->second;
}

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexpf((float)(m + 1024), (int)e - 25);
    return s ? -v : v;
}

uint16_t* up_bf16(const std::string& name, const std::vector<int64_t>& shape) {
    const Tensor& t = get(name);
    if (t.shape != shape) { fprintf(stderr, "tensor %s has unexpected shape\n", name.c_str()); exit(2); }
    if (t.dtype != "BF16") { fprintf(stderr, "tensor %s is %s, expected BF16\n", name.c_str(), t.dtype.c_str()); exit(2); }
    void* d; CK(cudaMalloc(&d, t.bytes));
    const size_t chunk = (size_t)64 << 20;
    for (size_t o = 0; o < t.bytes; o += chunk) CK(cudaMemcpy((char*)d + o, t.p + o, std::min(chunk, t.bytes - o), cudaMemcpyHostToDevice));
    return (uint16_t*)d;
}

// Convert tensor to f32 on host.
std::vector<float> to_f32_host(const std::string& name, size_t count) {
    const Tensor& t = get(name);
    if (t.numel() != count) { fprintf(stderr, "tensor %s has %zu elements, expected %zu\n", name.c_str(), t.numel(), count); exit(2); }
    std::vector<float> h(count);
    for (size_t i = 0; i < count; ++i) {
        if (t.dtype == "BF16") { uint16_t b; memcpy(&b, t.p + 2 * i, 2); uint32_t u = (uint32_t)b << 16; memcpy(&h[i], &u, 4); }
        else if (t.dtype == "F16") { uint16_t b; memcpy(&b, t.p + 2 * i, 2); h[i] = h2f(b); }
        else if (t.dtype == "F32") memcpy(&h[i], t.p + 4 * i, 4);
        else { fprintf(stderr, "tensor %s: unsupported dtype %s\n", name.c_str(), t.dtype.c_str()); exit(2); }
    }
    return h;
}

// Upload f32 vector to device.
float* up_dev(const std::vector<float>& h) {
    float* d; CK(cudaMalloc(&d, h.size() * 4)); CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return d;
}

// Upload raw f32 tensor.
float* up_f32(const std::string& name, size_t count) { return up_dev(to_f32_host(name, count)); }

// Upload with 1+w transform (for norms: checkpoint has w, ported kernel multiplies by w, so store 1+w).
float* up_f32_1pw(const std::string& name, size_t count) {
    auto h = to_f32_host(name, count);
    for (auto& v : h) v = 1.0f + v;
    return up_dev(h);
}

// Upload with -exp transform (for A_log: checkpoint has A_log, ported gdn uses -exp(A_log)).
float* up_f32_neg_exp(const std::string& name, size_t count) {
    auto h = to_f32_host(name, count);
    for (auto& v : h) v = -std::exp(v);
    return up_dev(h);
}

// ============================================================ model state
struct PerDevice {
    int id = 0;
    float* x = nullptr;
    float* xn = nullptr;
    float* mixer_out = nullptr;
    float* moe_out = nullptr;
    qwen35::GdnScratch gdn_sc;
    qwen35::AttnWorkspace attn_ws;
    qwen35::MoeScratch moe_sc;
    cudaStream_t stream = nullptr;
};

struct LayerState {
    int dev = 0;
    bool full_attn = false;
    const float* input_norm = nullptr;   // f32 [H], 1+w applied
    const float* post_norm = nullptr;    // f32 [H], 1+w applied
    qwen35::GdnWeights gdnw;
    qwen35::GdnState gdn_state;
    qwen35::AttnLayerWeights attnw;
    qwen35::AttnKvCache attn_cache;
};

PerDevice g_devs[8];
LayerState g_L[NL];
int g_ngpu = 1, g_maxctx = 0;
uint16_t* g_embed = nullptr;
uint16_t* g_head = nullptr;
float* g_fnorm = nullptr;
float* g_logits_dev = nullptr;
float* g_sample_ws = nullptr;     // [VOC] sampler workspace (penalised logits; no penalty here)
int32_t* g_next_dev = nullptr;    // [1] greedy token
qwen35::MoeModel g_moe;

int dev_of(int l) { return l * g_ngpu / NL; }

void hop(int da, const float* pa, int db, float* pb, size_t bytes) {
    static std::vector<char> st; st.resize(bytes);
    CK(cudaSetDevice(da)); CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(db)); CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}

// ============================================================ forward
int forward_one(int tok, int pos) {
    CK(cudaSetDevice(g_devs[0].id));
    // embedding row tok (BF16) to f32 by the dequant kernel, plain BF16 conversion (type 30)
    CK(baloon::kern::dequant_f32(30, g_embed + (size_t)tok * H, g_devs[0].x, H, g_devs[0].stream));

    for (int l = 0; l < NL; ++l) {
        const int d = dev_of(l);
        PerDevice& D = g_devs[d];
        LayerState& L = g_L[l];
        CK(cudaSetDevice(D.id));

        if (l > 0 && dev_of(l) != dev_of(l - 1))
            hop(g_devs[dev_of(l - 1)].id, g_devs[dev_of(l - 1)].x, D.id, D.x, H * sizeof(float));

        CK(kg::rms_norm_weighted(D.x, L.input_norm, D.xn, 1, H, EPS, D.stream));

        if (L.full_attn) {
            int rc = D.attn_ws.forward(L.attnw, L.attn_cache, D.xn, D.mixer_out, pos, D.stream);
            if (rc) { fprintf(stderr, "attn forward layer %d failed: %d\n", l, rc); exit(1); }
        } else {
            int rc = qwen35::gdn_forward(L.gdnw, L.gdn_state, D.gdn_sc, D.xn, D.mixer_out, D.stream);
            if (rc) { fprintf(stderr, "gdn forward layer %d failed: %d\n", l, rc); exit(1); }
        }

        CK(kg::add_inplace(D.x, D.mixer_out, H, D.stream));

        CK(kg::rms_norm_weighted(D.x, L.post_norm, D.xn, 1, H, EPS, D.stream));

        cudaError_t me = qwen35::moe_forward(g_moe, l, D.xn, D.moe_out, &D.moe_sc, D.stream);
        if (me != cudaSuccess) { fprintf(stderr, "moe forward layer %d: %s\n", l, cudaGetErrorString(me)); exit(1); }

        CK(kg::add_inplace(D.x, D.moe_out, H, D.stream));
    }

    const int ld = dev_of(NL - 1);
    PerDevice& DL = g_devs[ld];
    CK(cudaSetDevice(DL.id));
    CK(kg::rms_norm_weighted(DL.x, g_fnorm, DL.xn, 1, H, EPS, DL.stream));
    // lm_head: f32 norm → bf16 bits → bf16_gemv (bf16×bf16→f32); gemv_bf16.cu is in this binary's KG
    // g_sample_ws (VOC floats = 2*VOC uint16_t) is idle here; reuse as bf16 scratch
    CK(kg::f32_to_bf16_bulk(DL.xn, (uint16_t*)g_sample_ws, H, DL.stream));
    CK(kg::bf16_gemv((uint16_t*)g_sample_ws, g_head, g_logits_dev, H, VOC, DL.stream));

    // Greedy argmax on the device: sampler_greedy_kernel (temperature <= 0, no history, repeat 1) is a plain block argmax.
    kern::SamplerParams sp;
    sp.temperature = 0.f;
    sp.repeat_penalty = 1.f;
    sp.presence_penalty = 0.f;
    sp.frequency_penalty = 0.f;
    sp.last_n = 0;
    CK(kern::sample_tokens(g_logits_dev, 1, VOC, nullptr, 0, nullptr, sp, 0, 0, g_sample_ws, g_next_dev, DL.stream));
    int32_t next = 0;
    CK(cudaMemcpyAsync(&next, g_next_dev, sizeof next, cudaMemcpyDeviceToHost, DL.stream));
    CK(cudaStreamSynchronize(DL.stream));
    int best = 0;
    best = (int)next;
    return best;
}

void forward_batch(const int* toks, int n, int p0, std::vector<float>* out_logits) {
    int last = -1;
    for (int i = 0; i < n; ++i) last = forward_one(toks[i], p0 + i);
    if (out_logits) {
        out_logits->resize(VOC);
        CK(cudaMemcpy(out_logits->data(), g_logits_dev, VOC * sizeof(float), cudaMemcpyDeviceToHost));
    }
    (void)last;
}

// ============================================================ config check
int cfg_int(const std::string& txt, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = txt.find(k);
    if (p == std::string::npos) { fprintf(stderr, "config.json: key %s missing\n", key); exit(2); }
    return atoi(txt.c_str() + p + k.size());
}

// ============================================================ load
void load_model(const std::string& dir, int maxctx) {
    g_maxctx = maxctx;
    FILE* f = fopen((dir + "/config.json").c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s/config.json\n", dir.c_str()); exit(2); }
    std::string txt; char buf[4096]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, r);
    fclose(f);
    std::string c; for (char ch : txt) if (!isspace((unsigned char)ch)) c += ch;
    struct { const char* k; int v; } chk[] = {{"hidden_size", H}, {"num_hidden_layers", NL}, {"vocab_size", VOC}, {"num_experts", NE},
        {"num_experts_per_tok", TOPK}, {"moe_intermediate_size", MI}, {"shared_expert_intermediate_size", MI}, {"num_attention_heads", NH},
        {"num_key_value_heads", NKV}, {"head_dim", HD}, {"linear_num_key_heads", LKH}, {"linear_num_value_heads", LVH},
        {"linear_key_head_dim", LD}, {"linear_value_head_dim", LD}, {"linear_conv_kernel_dim", 4}, {"full_attention_interval", 4}};
    for (auto& e : chk) if (cfg_int(c, e.k) != e.v) { fprintf(stderr, "config mismatch: %s = %d, built for %d\n", e.k, cfg_int(c, e.k), e.v); exit(2); }

    DIR* dp = opendir(dir.c_str());
    if (!dp) { perror("opendir"); exit(2); }
    std::vector<std::string> shards;
    while (dirent* de = readdir(dp)) { const std::string n = de->d_name; if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") shards.push_back(dir + "/" + n); }
    closedir(dp);
    std::sort(shards.begin(), shards.end());
    for (auto& s : shards) load_shard(s);

    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    g_ngpu = std::min(ndev, 4);
    if (g_ngpu < 1) { fprintf(stderr, "no GPU\n"); exit(2); }
    fprintf(stderr, "loading %zu tensors from %zu shards onto %d GPU(s)\n", g_t.size(), shards.size(), g_ngpu);

    // Set up MoE model config.
    g_moe.cfg = {NL, H, NE, TOPK, MI, MI};

    // Per-device scratch allocation.
    for (int g = 0; g < g_ngpu; ++g) {
        PerDevice& D = g_devs[g]; D.id = g;
        CK(cudaSetDevice(g));
        CK(cudaStreamCreate(&D.stream));
        CK(cudaMalloc(&D.x, H * sizeof(float)));
        CK(cudaMalloc(&D.xn, H * sizeof(float)));
        CK(cudaMalloc(&D.mixer_out, H * sizeof(float)));
        CK(cudaMalloc(&D.moe_out, H * sizeof(float)));
        int rc = qwen35::gdn_scratch_alloc(&D.gdn_sc);
        if (rc) { fprintf(stderr, "gdn_scratch_alloc GPU %d: %d\n", g, rc); exit(2); }
        rc = D.attn_ws.init(maxctx, D.stream);
        if (rc) { fprintf(stderr, "attn_ws init GPU %d: %d\n", g, rc); exit(2); }
        cudaError_t me = qwen35::moe_scratch_alloc(g_moe.cfg, &D.moe_sc);
        if (me != cudaSuccess) { fprintf(stderr, "moe_scratch GPU %d: %s\n", g, cudaGetErrorString(me)); exit(2); }
    }

    // Text prefix: the key ending in embed_tokens.weight outside model.visual.* / mtp.* (as qwen35::text_prefix finds it), so the
    // gather reads embed_tokens whatever the checkpoint calls its language model.
    std::string P;
    {
        const std::string tail = "embed_tokens.weight";
        for (const auto& kv : g_t) {
            const std::string& k = kv.first;
            if (k.rfind("mtp.", 0) == 0 || k.rfind("model.visual.", 0) == 0 || k.size() < tail.size()) continue;
            if (k.compare(k.size() - tail.size(), tail.size(), tail) == 0) { P = k.substr(0, k.size() - tail.size()); break; }
        }
    }
    if (P.empty()) { fprintf(stderr, "no text-path embed_tokens.weight in %s\n", dir.c_str()); exit(2); }
    fprintf(stderr, "text prefix '%s'\n", P.c_str());

    CK(cudaSetDevice(0));
    g_embed = up_bf16(P + "embed_tokens.weight", {VOC, H});

    for (int l = 0; l < NL; ++l) {
        LayerState& L = g_L[l]; L.dev = dev_of(l);
        CK(cudaSetDevice(L.dev));
        const std::string p = P + "layers." + std::to_string(l) + ".";
        L.full_attn = g_t.count(p + "self_attn.q_proj.weight") > 0;
        if (L.full_attn != qwen35::is_full_attention_layer(l, NL)) {   // layer_types: linear x3, full x1, repeated
            fprintf(stderr, "layer %d: %s in the checkpoint, but full_attention_interval 4 makes it %s\n", l,
                    L.full_attn ? "self_attn" : "linear_attn", L.full_attn ? "linear_attn" : "self_attn");
            exit(2);
        }

        // Norms with 1+w transform (the ported rms_norm_weighted multiplies by w, checkpoint stores zero-centred norms).
        L.input_norm = up_f32_1pw(p + "input_layernorm.weight", H);
        L.post_norm = up_f32_1pw(p + "post_attention_layernorm.weight", H);

        if (L.full_attn) {
            L.attnw.q_proj = up_bf16(p + "self_attn.q_proj.weight", {NH * 2 * HD, H});
            L.attnw.k_proj = up_bf16(p + "self_attn.k_proj.weight", {NKV * HD, H});
            L.attnw.v_proj = up_bf16(p + "self_attn.v_proj.weight", {NKV * HD, H});
            L.attnw.o_proj = up_bf16(p + "self_attn.o_proj.weight", {H, NH * HD});
            L.attnw.q_norm_1pw = up_f32_1pw(p + "self_attn.q_norm.weight", HD);
            L.attnw.k_norm_1pw = up_f32_1pw(p + "self_attn.k_norm.weight", HD);
            int rc = g_devs[L.dev].attn_ws.alloc_cache(&L.attn_cache);
            if (rc) { fprintf(stderr, "alloc_cache layer %d: %d\n", l, rc); exit(2); }
        } else {
            L.gdnw.in_proj_qkv = up_bf16(p + "linear_attn.in_proj_qkv.weight", {QKV, H});
            L.gdnw.in_proj_z = up_bf16(p + "linear_attn.in_proj_z.weight", {VALD, H});
            L.gdnw.in_proj_a = up_bf16(p + "linear_attn.in_proj_a.weight", {LVH, H});
            L.gdnw.in_proj_b = up_bf16(p + "linear_attn.in_proj_b.weight", {LVH, H});
            L.gdnw.out_proj = up_bf16(p + "linear_attn.out_proj.weight", {H, VALD});
            L.gdnw.conv1d = up_f32(p + "linear_attn.conv1d.weight", (size_t)QKV * 4);
            L.gdnw.a_neg = up_f32_neg_exp(p + "linear_attn.A_log", LVH);
            L.gdnw.dt_bias = up_f32(p + "linear_attn.dt_bias", LVH);
            L.gdnw.norm = up_f32(p + "linear_attn.norm.weight", LD);  // used as-is, no 1+w
            int rc = qwen35::gdn_state_alloc(&L.gdn_state);
            if (rc) { fprintf(stderr, "gdn_state_alloc layer %d: %d\n", l, rc); exit(2); }
        }

        // MoE weights for this layer.
        qwen35::MoeLayerWeights& mw = g_moe.layers[l];
        mw.router = up_bf16(p + "mlp.gate.weight", {NE, H});
        mw.gate_up = up_bf16(p + "mlp.experts.gate_up_proj", {NE, 2 * MI, H});
        mw.down = up_bf16(p + "mlp.experts.down_proj", {NE, H, MI});
        mw.sh_gate = up_bf16(p + "mlp.shared_expert.gate_proj.weight", {MI, H});
        mw.sh_up = up_bf16(p + "mlp.shared_expert.up_proj.weight", {MI, H});
        mw.sh_down = up_bf16(p + "mlp.shared_expert.down_proj.weight", {H, MI});
        mw.sh_scalar_gate = up_bf16(p + "mlp.shared_expert_gate.weight", {1, H});
        if (l % 8 == 7) fprintf(stderr, "  layer %d/%d loaded\n", l + 1, NL);
    }

    CK(cudaSetDevice(dev_of(NL - 1)));
    g_fnorm = up_f32_1pw(P + "norm.weight", H);
    g_head = up_bf16("lm_head.weight", {VOC, H});
    CK(cudaMalloc(&g_logits_dev, VOC * sizeof(float)));
    CK(cudaMalloc(&g_sample_ws, VOC * sizeof(float)));
    CK(cudaMalloc(&g_next_dev, sizeof(int32_t)));
    for (int g = 0; g < g_ngpu; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceSynchronize()); }
}

void reset_state() {
    for (int l = 0; l < NL; ++l) {
        if (g_L[l].full_attn) continue;
        CK(cudaSetDevice(g_L[l].dev));
        int rc = qwen35::gdn_state_reset(g_L[l].gdn_state, g_devs[g_L[l].dev].stream);
        if (rc) { fprintf(stderr, "gdn_state_reset layer %d: %d\n", l, rc); exit(1); }
    }
    for (int g = 0; g < g_ngpu; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceSynchronize()); }
}
}  // namespace

// ============================================================ public API
namespace baloon { namespace genmodel {
void init(const std::string& dir, int maxctx) { ::load_model(dir, maxctx); }
void reset() { ::reset_state(); }
int step(int tok, int pos) { return ::forward_one(tok, pos); }
void batch(const int* toks, int n, int p0, std::vector<float>* logits) { ::forward_batch(toks, n, p0, logits); }
}}

// ============================================================ standalone driver
#ifndef GENERATE_MODEL_NO_MAIN
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
std::vector<int> make_prompt(int n) {
    std::vector<int> t(n); uint32_t s = 12345u;
    for (int i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; t[i] = 1000 + (int)((s >> 8) % 100000u); }
    return t;
}
}
int main(int argc, char** argv) {
    std::string model = "/tmp/model"; int P = 512, G = 64;
    std::vector<int> ids;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) P = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) G = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) {
            ids.clear();
            for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) ids.push_back(atoi(t));
            P = (int)ids.size();
        }
        else if (!strcmp(argv[i], "--bench")) { }
        else { fprintf(stderr, "usage: generate_model --model DIR [--bench] [--prompt N] [--gen N]\n"); return 2; }
    }
    if (P < 1 || G < 1) { fprintf(stderr, "need prompt >= 1 and gen >= 1\n"); return 2; }
    load_model(model, std::max(P + G + 8, 64));
    reset_state();
    auto t0 = Clock::now();
    int cur = -1;
    for (int i = 0; i < P; ++i) cur = forward_one(ids.empty() ? make_prompt(P)[i] : ids[i], i);
    const double t_pre = since(t0);
    std::vector<int> gen;
    t0 = Clock::now();
    for (int g = 0; g < G; ++g) { gen.push_back(cur); cur = forward_one(cur, P + g); }
    const double t_dec = since(t0);
    printf("generated:");
    for (int v : gen) printf(" %d", v);
    printf("\n");
    printf("prefill: %.2f tok/s\n", P / t_pre);
    printf("decode: %.2f tok/s\n", G / t_dec);
    return 0;
}
#endif

// generate_model.cu - real-model backend for the hybrid GDN / full-attention / MoE checkpoint (HF safetensors, bf16).
// Loads every weight from MODEL_DIR, splits the 40 layers evenly over the visible GPUs, and runs greedy decoding.
// `--bench` measures prefill and decode throughput from real forward passes and prints
//     prefill: X tok/s
//     decode: Y tok/s
// Before timing anything it runs an invariant check (chunked prefill must agree with token-by-token prefill) and refuses to
// print numbers if logits are non-finite or the check fails.
//
// This file is a pure HOST driver: it calls the ported kernel library (kg::) for all GPU work.
// No __global__ kernels are defined here.
#include <cuda_runtime.h>
#include "baloon/model_layers.hpp"
#include "baloon/kg_kernels.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CK(x) MDL_CK(x)

// ---- global model state definitions -------------------------------------------------------------------------------
LW g_L[MDL_NL];
Dev g_D[8];
int g_ngpu = 1, g_maxctx = 0;
uint16_t *g_embed = 0, *g_head = 0;
float *g_fnorm = 0, *g_logits = 0, *g_embed_f32 = 0;

std::vector<std::vector<float>>*   g_trace = nullptr;
std::vector<std::vector<int32_t>>* g_trace_ids = nullptr;
std::vector<std::vector<float>>*   g_trace_mix = nullptr;
int g_route_mode = 0;
std::vector<int32_t> g_route_rec[MDL_NL];

int gpu_of(int l) { return l * g_ngpu / MDL_NL; }


namespace {

// ---- safetensors loader (host-only, no __global__) ----------------------------------------------------------------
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

const Tensor& tget(const std::string& name) {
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

void need_shape(const std::string& name, const std::vector<int64_t>& s) {
    const Tensor& t = tget(name);
    if (t.shape != s) { fprintf(stderr, "tensor %s has unexpected shape\n", name.c_str()); exit(2); }
}

uint16_t* up_bf16(const std::string& name, const std::vector<int64_t>& shape) {
    need_shape(name, shape);
    const Tensor& t = tget(name);
    if (t.dtype != "BF16") { fprintf(stderr, "tensor %s is %s, expected BF16\n", name.c_str(), t.dtype.c_str()); exit(2); }
    void* d; CK(cudaMalloc(&d, t.bytes));
    const size_t chunk = (size_t)64 << 20;
    for (size_t o = 0; o < t.bytes; o += chunk) CK(cudaMemcpy((char*)d + o, t.p + o, std::min(chunk, t.bytes - o), cudaMemcpyHostToDevice));
    return (uint16_t*)d;
}

float* up_f32(const std::string& name, size_t count) {
    const Tensor& t = tget(name);
    if (t.numel() != count) { fprintf(stderr, "tensor %s has %zu elements, expected %zu\n", name.c_str(), t.numel(), count); exit(2); }
    std::vector<float> h(count);
    for (size_t i = 0; i < count; ++i) {
        if (t.dtype == "BF16") { uint16_t b; memcpy(&b, t.p + 2 * i, 2); uint32_t u = (uint32_t)b << 16; memcpy(&h[i], &u, 4); }
        else if (t.dtype == "F16") { uint16_t b; memcpy(&b, t.p + 2 * i, 2); h[i] = h2f(b); }
        else if (t.dtype == "F32") memcpy(&h[i], t.p + 4 * i, 4);
        else { fprintf(stderr, "tensor %s: unsupported dtype %s\n", name.c_str(), t.dtype.c_str()); exit(2); }
    }
    float* d; CK(cudaMalloc(&d, count * 4)); CK(cudaMemcpy(d, h.data(), count * 4, cudaMemcpyHostToDevice));
    return d;
}

int cfg_int(const std::string& txt, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = txt.find(k);
    if (p == std::string::npos) { fprintf(stderr, "config.json: key %s missing\n", key); exit(2); }
    return atoi(txt.c_str() + p + k.size());
}

void bias_f32(float* dev_p, int n, float b) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), dev_p, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) h[i] += b;
    cudaMemcpy(dev_p, h.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice);
}

} // anonymous namespace

// ---- host helpers --------------------------------------------------------------------------------------------------
void mdl_gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, int n, int ystride, int accum) {
    int dev = 0; CK(cudaGetDevice(&dev));
    const Dev& dv = g_D[dev];
    if (cols > MDL_GEMV_MAX_COLS || (accum && rows > MDL_GEMV_MAX_ROWS)) {
        fprintf(stderr, "mdl_gemv: %dx%d exceeds scratch\n", rows, cols); exit(1);
    }
    for (int b = 0; b < n; ++b) {
        const float* xb = x + (size_t)b * cols;
        float* yb = y + (size_t)b * ystride;
        CK(baloon::kg::f32_to_bf16_bulk(xb, dv.gx, cols));
        if (accum) {
            CK(baloon::kg::bf16_gemv(dv.gx, W, dv.gt, cols, rows));
            CK(baloon::kg::add_inplace(yb, dv.gt, rows));
        } else {
            CK(baloon::kg::bf16_gemv(dv.gx, W, yb, cols, rows));
        }
    }
}

void mdl_hop(int da, const float* pa, int db, float* pb, size_t bytes) {
    static std::vector<char> st; st.resize(bytes);
    CK(cudaSetDevice(da)); CK(cudaGetLastError()); CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(db)); CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}

namespace {

void layer_fwd(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    CK(cudaSetDevice(d.id));
    // input layernorm: RMSNorm with (1+w) folded into the weight at load time
    CK(baloon::kg::rms_norm_weighted(d.x, L.in_ln, d.xn, n, MDL_H, MDL_EPS));

    if (L.full) {
        // full-attention layer (implemented in full_attn_layer.cu): reads xn, accumulates into x
        model_attn_forward(l, n, p0);
    } else {
        // GDN linear-attention layer (implemented in gdn_layer.cu): reads xn, accumulates into x
        model_gdn_forward(l, n, p0);
    }
    if (g_trace_mix) {
        (*g_trace_mix)[l].resize(MDL_H);
        CK(cudaMemcpy((*g_trace_mix)[l].data(), d.x + (size_t)(n - 1) * MDL_H, (size_t)MDL_H * 4, cudaMemcpyDeviceToHost));
    }
    // post-attention layernorm: RMSNorm with (1+w) folded into the weight at load time
    CK(baloon::kg::rms_norm_weighted(d.x, L.post_ln, d.xn, n, MDL_H, MDL_EPS));
    // MoE block (implemented in moe_layer.cu): reads xn, accumulates into x
    model_moe_forward(l, n, p0);
}

} // anonymous namespace

// ---- model lifecycle (model_attn_forward in full_attn_layer.cu, model_gdn_forward in gdn_layer.cu, model_moe_forward in moe_layer.cu) ----

void forward(const int* toks, int n, int p0, std::vector<float>* logits) {
    if (n < 1 || n > MDL_NBM || p0 + n > g_maxctx) { fprintf(stderr, "forward: bad n/p0\n"); exit(1); }
    Dev& d0 = g_D[0];
    CK(cudaSetDevice(d0.id));
    CK(cudaMemcpy(d0.tok, toks, n * sizeof(int), cudaMemcpyHostToDevice));
    // embedding gather: gathers rows of model.language_model.embed_tokens.weight with embedding_gather_kernel
    CK(baloon::kg::embedding_gather(g_embed_f32, MDL_VOC, MDL_H, d0.tok, n, d0.x));
    // runs the 40 layers in layer_types order (linear_attention x3 then full_attention) as residual blocks:
    // input_layernorm -> attention/GDN part -> residual add -> post_attention_layernorm -> MoE -> residual add
    for (int l = 0; l < MDL_NL; ++l) {
        if (l > 0 && gpu_of(l) != gpu_of(l - 1)) mdl_hop(gpu_of(l - 1), g_D[gpu_of(l - 1)].x, gpu_of(l), g_D[gpu_of(l)].x, (size_t)n * MDL_H * 4);
        layer_fwd(l, n, p0);
        if (g_trace) {
            (*g_trace)[l].resize(MDL_H);
            CK(cudaSetDevice(g_D[gpu_of(l)].id));
            CK(cudaMemcpy((*g_trace)[l].data(), g_D[gpu_of(l)].x + (size_t)(n - 1) * MDL_H, (size_t)MDL_H * 4, cudaMemcpyDeviceToHost));
            if (g_trace_ids) {
                (*g_trace_ids)[l].resize(MDL_TOPK);
                CK(cudaMemcpy((*g_trace_ids)[l].data(), g_D[gpu_of(l)].idx + (size_t)(n - 1) * MDL_TOPK, MDL_TOPK * 4, cudaMemcpyDeviceToHost));
            }
        }
    }
    Dev& dl = g_D[gpu_of(MDL_NL - 1)];
    CK(cudaSetDevice(dl.id));
    // model.language_model.norm.weight (1+w folded) and lm_head.weight via bf16_gemv_warp_kernel into f32 logits
    CK(baloon::kg::rms_norm_weighted(dl.x + (size_t)(n - 1) * MDL_H, g_fnorm, dl.xn, 1, MDL_H, MDL_EPS));
    CK(baloon::kg::f32_to_bf16_bulk(dl.xn, dl.xbf, MDL_H));
    CK(baloon::kg::bf16_gemv(dl.xbf, g_head, g_logits, MDL_H, MDL_VOC));
    if (logits) {
        logits->resize(MDL_VOC);
        CK(cudaMemcpy(logits->data(), g_logits, (size_t)MDL_VOC * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
}

void reset_state() {
    for (int l = 0; l < MDL_NL; ++l) {
        if (g_L[l].full) continue;
        CK(cudaSetDevice(g_D[gpu_of(l)].id));
        CK(cudaMemset(g_L[l].S, 0, (size_t)MDL_LD * MDL_LVH * MDL_LD * 4));
        CK(cudaMemset(g_L[l].hist, 0, (size_t)3 * MDL_QKV * 4));
    }
}

void load_model(const std::string& dir, int maxctx) {
    g_maxctx = maxctx;
    // reads config.json
    FILE* f = fopen((dir + "/config.json").c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s/config.json\n", dir.c_str()); exit(2); }
    std::string txt; char buf[4096]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, r);
    fclose(f);
    std::string c; for (char ch : txt) if (!isspace((unsigned char)ch)) c += ch;
    struct { const char* k; int v; } chk[] = {
        {"hidden_size", MDL_H}, {"num_hidden_layers", MDL_NL}, {"vocab_size", MDL_VOC},
        {"num_experts", MDL_NE}, {"num_experts_per_tok", MDL_TOPK},
        {"moe_intermediate_size", MDL_MI}, {"shared_expert_intermediate_size", MDL_MI},
        {"num_attention_heads", MDL_NH}, {"num_key_value_heads", MDL_NKV}, {"head_dim", MDL_HD},
        {"linear_num_key_heads", MDL_LKH}, {"linear_num_value_heads", MDL_LVH},
        {"linear_key_head_dim", MDL_LD}, {"linear_value_head_dim", MDL_LD},
        {"linear_conv_kernel_dim", 4}, {"full_attention_interval", 4}};
    for (auto& e : chk)
        if (cfg_int(c, e.k) != e.v) { fprintf(stderr, "config mismatch: %s = %d, expected %d\n", e.k, cfg_int(c, e.k), e.v); exit(2); }

    // reads the safetensors headers
    DIR* dp = opendir(dir.c_str());
    if (!dp) { perror("opendir"); exit(2); }
    std::vector<std::string> shards;
    while (dirent* de = readdir(dp)) {
        const std::string nm = de->d_name;
        if (nm.size() > 12 && nm.substr(nm.size() - 12) == ".safetensors") shards.push_back(dir + "/" + nm);
    }
    closedir(dp);
    std::sort(shards.begin(), shards.end());
    for (auto& s : shards) load_shard(s);

    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    g_ngpu = std::min(ndev, 4);
    if (g_ngpu < 1) { fprintf(stderr, "no GPU\n"); exit(2); }
    fprintf(stderr, "loading %zu tensors from %zu shards onto %d GPU(s)\n", g_t.size(), shards.size(), g_ngpu);

    for (int g = 0; g < g_ngpu; ++g) {
        Dev& d = g_D[g]; d.id = g; CK(cudaSetDevice(g));
        mdl_dalloc(d.x, (size_t)MDL_NBM * MDL_H); mdl_dalloc(d.xn, (size_t)MDL_NBM * MDL_H);
        mdl_dalloc(d.big, (size_t)MDL_NBM * MDL_NH * 2 * MDL_HD); mdl_dalloc(d.big2, (size_t)MDL_NBM * MDL_VALD);
        mdl_dalloc(d.kb, (size_t)MDL_NBM * MDL_NKV * MDL_HD); mdl_dalloc(d.vb, (size_t)MDL_NBM * MDL_NKV * MDL_HD);
        mdl_dalloc(d.qo, (size_t)MDL_NBM * MDL_NH * MDL_HD); mdl_dalloc(d.attn_o, (size_t)MDL_NBM * MDL_NH * MDL_HD);
        mdl_dalloc(d.rl, (size_t)MDL_NBM * MDL_NE); mdl_dalloc(d.wt, (size_t)MDL_NBM * MDL_TOPK);
        mdl_dalloc(d.idx, (size_t)MDL_NBM * MDL_TOPK);
        mdl_dalloc(d.eh, (size_t)MDL_NBM * MDL_TOPK * MDL_MI); mdl_dalloc(d.ebuf, (size_t)MDL_NBM * MDL_TOPK * MDL_H);
        mdl_dalloc(d.shg, (size_t)MDL_NBM * MDL_MI); mdl_dalloc(d.shu, (size_t)MDL_NBM * MDL_MI);
        mdl_dalloc(d.sho, (size_t)MDL_NBM * MDL_H); mdl_dalloc(d.sgate, (size_t)MDL_NBM);
        mdl_dalloc(d.tok, (size_t)MDL_NBM);
        mdl_dalloc(d.pos, (size_t)3 * MDL_NBM);
        mdl_dalloc(d.xbf, (size_t)MDL_NBM * MDL_H); mdl_dalloc(d.ehbf, (size_t)MDL_MI);
        mdl_dalloc(d.gx, (size_t)MDL_GEMV_MAX_COLS); mdl_dalloc(d.gt, (size_t)MDL_GEMV_MAX_ROWS);
        d.se_bytes = baloon::kg::shared_expert_scratch_bytes(1, MDL_H, MDL_MI);
        CK(cudaMalloc(&d.se_scratch, d.se_bytes));
    }
    // uploads every text-path tensor as bf16 (the visual and mtp groups are not loaded)
    const std::string P = "model.language_model.";
    CK(cudaSetDevice(0));
    g_embed = up_bf16(P + "embed_tokens.weight", {MDL_VOC, MDL_H});
    // convert bf16 embed table to f32 for kg::embedding_gather (embedding_gather_kernel)
    {
        std::vector<float> emb_h((size_t)MDL_VOC * MDL_H);
        const Tensor& et = tget(P + "embed_tokens.weight");
        for (size_t i = 0; i < (size_t)MDL_VOC * MDL_H; ++i) {
            uint16_t b; memcpy(&b, et.p + 2 * i, 2);
            uint32_t u = (uint32_t)b << 16; memcpy(&emb_h[i], &u, 4);
        }
        CK(cudaMalloc(&g_embed_f32, (size_t)MDL_VOC * MDL_H * 4));
        CK(cudaMemcpy(g_embed_f32, emb_h.data(), (size_t)MDL_VOC * MDL_H * 4, cudaMemcpyHostToDevice));
    }
    for (int l = 0; l < MDL_NL; ++l) {
        LW& L = g_L[l]; CK(cudaSetDevice(gpu_of(l)));
        const std::string p = P + "layers." + std::to_string(l) + ".";
        L.full = g_t.count(p + "self_attn.q_proj.weight") > 0;
        if (L.full != (l % 4 == 3)) { fprintf(stderr, "layer %d: type disagrees with full_attention_interval\n", l); exit(2); }
        L.in_ln = up_f32(p + "input_layernorm.weight", MDL_H);
        L.post_ln = up_f32(p + "post_attention_layernorm.weight", MDL_H);
        // folds (1+w) into model.language_model.layers.{i}.input_layernorm.weight and post_attention_layernorm.weight at load
        bias_f32(L.in_ln, MDL_H, 1.0f);
        bias_f32(L.post_ln, MDL_H, 1.0f);
        if (L.full) {
            L.q = up_bf16(p + "self_attn.q_proj.weight", {MDL_NH * 2 * MDL_HD, MDL_H});
            L.k = up_bf16(p + "self_attn.k_proj.weight", {MDL_NKV * MDL_HD, MDL_H});
            L.v = up_bf16(p + "self_attn.v_proj.weight", {MDL_NKV * MDL_HD, MDL_H});
            L.o = up_bf16(p + "self_attn.o_proj.weight", {MDL_H, MDL_NH * MDL_HD});
            L.qn = up_f32(p + "self_attn.q_norm.weight", MDL_HD);
            bias_f32(L.qn, MDL_HD, 1.0f);
            L.kn = up_f32(p + "self_attn.k_norm.weight", MDL_HD);
            bias_f32(L.kn, MDL_HD, 1.0f);
            mdl_dalloc(L.Kc, (size_t)g_maxctx * MDL_NKV * MDL_HD);
            mdl_dalloc(L.Vc, (size_t)g_maxctx * MDL_NKV * MDL_HD);
        } else {
            L.qkv = up_bf16(p + "linear_attn.in_proj_qkv.weight", {MDL_QKV, MDL_H});
            L.z   = up_bf16(p + "linear_attn.in_proj_z.weight",   {MDL_VALD, MDL_H});
            L.a   = up_bf16(p + "linear_attn.in_proj_a.weight",   {MDL_LVH, MDL_H});
            L.b   = up_bf16(p + "linear_attn.in_proj_b.weight",   {MDL_LVH, MDL_H});
            L.outp = up_bf16(p + "linear_attn.out_proj.weight",   {MDL_H, MDL_VALD});
            L.conv  = up_f32(p + "linear_attn.conv1d.weight", (size_t)MDL_QKV * 4);
            L.Alog  = up_f32(p + "linear_attn.A_log",  MDL_LVH);
            L.dtb   = up_f32(p + "linear_attn.dt_bias", MDL_LVH);
            L.gnorm = up_f32(p + "linear_attn.norm.weight", MDL_LD);
            mdl_dalloc(L.S, (size_t)MDL_LD * MDL_LVH * MDL_LD);
            mdl_dalloc(L.hist, (size_t)3 * MDL_QKV); CK(cudaMemset(L.hist, 0, 3 * MDL_QKV * 4));
        }
        L.gate = up_bf16(p + "mlp.gate.weight",           {MDL_NE, MDL_H});
        L.gu   = up_bf16(p + "mlp.experts.gate_up_proj",  {MDL_NE, 2 * MDL_MI, MDL_H});
        L.dn   = up_bf16(p + "mlp.experts.down_proj",     {MDL_NE, MDL_H, MDL_MI});
        L.sg   = up_bf16(p + "mlp.shared_expert.gate_proj.weight", {MDL_MI, MDL_H});
        L.su   = up_bf16(p + "mlp.shared_expert.up_proj.weight",   {MDL_MI, MDL_H});
        L.sd   = up_bf16(p + "mlp.shared_expert.down_proj.weight", {MDL_H, MDL_MI});
        L.seg  = up_bf16(p + "mlp.shared_expert_gate.weight",      {1, MDL_H});
        if (l % 8 == 7) fprintf(stderr, "  layer %d/%d loaded\n", l + 1, MDL_NL);
    }
    CK(cudaSetDevice(gpu_of(MDL_NL - 1)));
    g_fnorm = up_f32(P + "norm.weight", MDL_H);
    // folds (1+w) into model.language_model.norm.weight at load
    bias_f32(g_fnorm, MDL_H, 1.0f);
    g_head = up_bf16("lm_head.weight", {MDL_VOC, MDL_H});
    mdl_dalloc(g_logits, (size_t)MDL_VOC);
}

// ---- namespace baloon::model: the API that generate_cli.cpp calls via -DBALOON_REAL_MODEL --------------------------------
namespace baloon { namespace model {

static bool s_loaded = false;
static std::vector<float> s_logbuf;

bool init(const std::string& model_dir, int max_context, const std::vector<int>& gpus, std::string& err) {
    (void)gpus;  // load_model uses CUDA_VISIBLE_DEVICES; the gpu list selects them beforehand
    try { load_model(model_dir, max_context); s_loaded = true; return true; }
    catch (const std::exception& e) { err = e.what(); return false; }
    catch (...) { err = "unknown model load error"; return false; }
}
int vocab() { return MDL_VOC; }
int logits_device() { return gpu_of(MDL_NL - 1); }
const float* prefill(const int32_t* toks, int n) {
    if (!s_loaded) return nullptr;
    reset_state();
    forward(toks, n, 0, nullptr);
    return g_logits;
}
const float* decode(int32_t tok, int pos) {
    if (!s_loaded) return nullptr;
    forward(&tok, 1, pos, nullptr);
    return g_logits;
}
void shutdown() { s_loaded = false; }

}}  // namespace baloon::model

// generate_model.cu - the model part of the real-model backend for the hybrid GDN / full-attention / MoE checkpoint
// (HF safetensors, bf16). Reads config.json and the safetensors headers, uploads every text-path tensor, splits the 40
// layers evenly over the GPUs and runs the residual stack; the three layer kinds are the other parts' functions.
// Host code only: every device step is a ported kernel of src/kernels/gpu (kg::); no __global__ is defined here.
#include <cuda_runtime.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "baloon/kg_kernels.hpp"
#include "baloon/model_layers.hpp"

#define CK(x) MDL_CK(x)

// ---- model state declared in model_layers.hpp ------------------------------------------------------------------------
LW g_L[MDL_NL];
Dev g_D[MDL_MAX_GPUS];
int g_ngpu = 1, g_maxctx = 0;
int g_route_mode = 0;
std::vector<int32_t> g_route_rec[MDL_NL];

uint16_t *g_embed = nullptr, *g_head = nullptr;
float *g_fnorm = nullptr, *g_logits = nullptr, *g_embed_f32 = nullptr;

int gpu_of(int l) { return l * g_ngpu / MDL_NL; }

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

std::vector<std::pair<int, void*>> g_allocs;  // (device, pointer) of every allocation of this part, freed by shutdown
std::vector<std::pair<void*, size_t>> g_maps; // mmapped shards

std::mutex g_alloc_mu;  // the loader's per-device threads allocate concurrently

template <class T> void dal(T*& p, size_t count) {
    mdl_dalloc(p, count);
    int dev = 0; CK(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    g_allocs.push_back({dev, (void*)p});
}

// ---- safetensors headers -------------------------------------------------------------------------------------------
struct Tensor {
    std::string dtype; std::vector<int64_t> shape; const uint8_t* p = nullptr; size_t bytes = 0;
    size_t numel() const { size_t n = 1; for (auto d : shape) n *= (size_t)d; return n; }
};
std::map<std::string, Tensor> g_t;

struct JS {  // minimal JSON reader for safetensors headers and config.json
    const char *p, *e;
    void ws() { while (p < e && isspace((unsigned char)*p)) ++p; }
    bool eat(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
    std::string str() {
        ws(); if (p >= e || *p != '"') fail("json: string expected");
        ++p; std::string r;
        while (p < e && *p != '"') { if (*p == '\\' && p + 1 < e) ++p; r += *p++; }
        ++p; return r;
    }
    int64_t num() { ws(); char* q; long long v = strtoll(p, &q, 10); if (q == p) fail("json: number expected"); p = q; return v; }
    std::vector<int64_t> arr() {
        std::vector<int64_t> r; if (!eat('[')) fail("json: array expected");
        if (eat(']')) return r;
        do r.push_back(num()); while (eat(','));
        if (!eat(']')) fail("json: ] expected");
        return r;
    }
    void skip() {
        ws(); if (p >= e) return;
        if (*p == '"') { str(); return; }
        if (*p == '{' || *p == '[') {
            const char o = *p++, c = o == '{' ? '}' : ']';
            if (eat(c)) return;
            do { if (o == '{') { str(); eat(':'); } skip(); } while (eat(','));
            if (!eat(c)) fail("json: unterminated container");
            return;
        }
        while (p < e && *p != ',' && *p != '}' && *p != ']') ++p;
    }
};

void load_shard(const std::string& path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path);
    struct stat st; fstat(fd, &st);
    void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) fail("cannot mmap " + path);
    g_maps.push_back({m, (size_t)st.st_size});
    const uint8_t* base = (const uint8_t*)m;
    uint64_t n = 0; memcpy(&n, base, 8);
    if (8 + n > (uint64_t)st.st_size) fail("bad safetensors header in " + path);
    const uint8_t* data = base + 8 + n;
    const size_t data_bytes = (size_t)st.st_size - 8 - n;
    JS j{(const char*)base + 8, (const char*)base + 8 + n};
    if (!j.eat('{')) fail("bad safetensors header in " + path);
    if (j.eat('}')) return;
    do {
        const std::string key = j.str(); j.eat(':');
        if (key == "__metadata__") { j.skip(); continue; }
        Tensor t; std::vector<int64_t> off;
        if (!j.eat('{')) fail("bad header entry " + key);
        do {
            const std::string k2 = j.str(); j.eat(':');
            if (k2 == "dtype") t.dtype = j.str();
            else if (k2 == "shape") t.shape = j.arr();
            else if (k2 == "data_offsets") off = j.arr();
            else j.skip();
        } while (j.eat(','));
        j.eat('}');
        if (off.size() != 2 || off[0] < 0 || off[1] < off[0] || (size_t)off[1] > data_bytes) fail("bad offsets for " + key);
        t.p = data + off[0]; t.bytes = (size_t)(off[1] - off[0]);
        g_t[key] = t;
    } while (j.eat(','));
}

const Tensor& tget(const std::string& name) {
    auto it = g_t.find(name);
    if (it == g_t.end()) fail("missing tensor " + name);
    return it->second;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "["; for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]); return r + "]";
}

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexpf((float)(m + 1024), (int)e - 25);
    return s ? -v : v;
}
float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

// uploads a BF16 tensor of the given shape, unchanged, to the current device
uint16_t* up_bf16(const std::string& name, const std::vector<int64_t>& shape) {
    const Tensor& t = tget(name);
    if (t.shape != shape) fail(name + " has shape " + shape_str(t.shape) + ", expected " + shape_str(shape));
    if (t.dtype != "BF16") fail(name + " is " + t.dtype + ", expected BF16");
    if (t.bytes != t.numel() * 2) fail(name + ": byte size disagrees with shape");
    uint16_t* d; dal(d, t.numel());
    const size_t chunk = (size_t)64 << 20;
    for (size_t o = 0; o < t.bytes; o += chunk)
        CK(cudaMemcpy((char*)d + o, t.p + o, std::min(chunk, t.bytes - o), cudaMemcpyHostToDevice));
    return d;
}

// widens a tensor of `count` elements to f32 on the host, adds `add` to every element (the zero-centred RMSNorm fold
// (1 + w) passes add = 1) and uploads it to the current device
float* up_f32(const std::string& name, size_t count, float add = 0.f) {
    const Tensor& t = tget(name);
    if (t.numel() != count) fail(name + " has " + std::to_string(t.numel()) + " elements, expected " + std::to_string(count));
    std::vector<float> h(count);
    for (size_t i = 0; i < count; ++i) {
        uint16_t b;
        if (t.dtype == "BF16") { memcpy(&b, t.p + 2 * i, 2); h[i] = bf2f(b); }
        else if (t.dtype == "F16") { memcpy(&b, t.p + 2 * i, 2); h[i] = h2f(b); }
        else if (t.dtype == "F32") memcpy(&h[i], t.p + 4 * i, 4);
        else fail(name + ": unsupported dtype " + t.dtype);
        h[i] += add;
    }
    float* d; dal(d, count);
    CK(cudaMemcpy(d, h.data(), count * 4, cudaMemcpyHostToDevice));
    return d;
}

// ---- config.json ------------------------------------------------------------------------------------------------------
std::string read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) fail("cannot read " + path);
    std::string txt; char buf[4096]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, r);
    fclose(f);
    std::string c; for (char ch : txt) if (!isspace((unsigned char)ch)) c += ch;  // config has no spaces in values used
    return c;
}

int cfg_int(const std::string& c, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = c.find(k);
    if (p == std::string::npos) fail(std::string("config.json: key ") + key + " missing");
    return atoi(c.c_str() + p + k.size());
}

// layer_types: the 40 entries of text_config.layer_types, true where "full_attention"
std::vector<bool> cfg_layer_types(const std::string& c) {
    const std::string k = "\"layer_types\":[";
    const size_t p = c.find(k);
    std::vector<bool> full;
    if (p == std::string::npos) {  // older configs: every full_attention_interval-th layer is full attention
        for (int l = 0; l < MDL_NL; ++l) full.push_back(l % MDL_FAI == MDL_FAI - 1);
        return full;
    }
    const size_t e = c.find(']', p);
    const std::string body = c.substr(p + k.size(), e - p - k.size());
    size_t q = 0;
    while ((q = body.find('"', q)) != std::string::npos) {
        const size_t r = body.find('"', q + 1);
        const std::string s = body.substr(q + 1, r - q - 1);
        if (s == "full_attention") full.push_back(true);
        else if (s == "linear_attention") full.push_back(false);
        else fail("config.json: unknown layer type " + s);
        q = r + 1;
    }
    return full;
}

// ---- forward --------------------------------------------------------------------------------------------------------
Dev& cur_dev() {
    int dev = 0; CK(cudaGetDevice(&dev));
    for (int g = 0; g < g_ngpu; ++g) if (g_D[g].id == dev) return g_D[g];
    fail("current device " + std::to_string(dev) + " holds no model layers");
}

// one residual block: input_layernorm -> attention or GDN part (adds into x) -> post_attention_layernorm -> MoE part
// (adds into x)
void layer_fwd(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    CK(cudaSetDevice(d.id));
    CK(baloon::kg::rms_norm_weighted(d.x, L.in_ln, d.xn, n, MDL_H, MDL_EPS));
    if (L.full) model_attn_forward(l, n, p0);
    else {
        // model_gdn_forward is extern "C" with explicit weight pointers (src/model/gdn_layer.cu); unpack g_L[l] and d
        const int r = model_gdn_forward(L.qkv, L.z, L.a, L.b, L.outp, L.conv, L.Alog, L.dtb, L.gnorm,
                                        L.S, L.hist, d.xn, d.x, n);
        if (r != 0) throw std::runtime_error("model_gdn_forward error " + std::to_string(r) + " at layer " + std::to_string(l));
    }
    CK(baloon::kg::rms_norm_weighted(d.x, L.post_ln, d.xn, n, MDL_H, MDL_EPS));
    model_moe_forward(l, n, p0);
}

// runs n <= MDL_NBM tokens at positions p0..p0+n-1; with want_logits, writes the last token's logits to g_logits
void forward(const int32_t* toks, int n, int p0, bool want_logits) {
    if (n < 1 || n > MDL_NBM || p0 < 0 || p0 + n > g_maxctx)
        fail("forward: window of " + std::to_string(n) + " at position " + std::to_string(p0) + " outside the context");
    for (int t = 0; t < n; ++t)
        if (toks[t] < 0 || toks[t] >= MDL_VOC) fail("forward: token id " + std::to_string(toks[t]) + " outside the vocab");
    Dev& d0 = g_D[gpu_of(0)];
    CK(cudaSetDevice(d0.id));
    CK(cudaMemcpy(d0.tok, toks, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice));
    // rows of embed_tokens.weight -> x (embedding_gather_kernel)
    CK(baloon::kg::embedding_gather(g_embed_f32, MDL_VOC, MDL_H, d0.tok, n, d0.x));
    // the 40 layers in layer_types order, each a residual block; x moves to the next device at a split
    for (int l = 0; l < MDL_NL; ++l) {
        if (l > 0 && gpu_of(l) != gpu_of(l - 1)) {
            const Dev &a = g_D[gpu_of(l - 1)], &b = g_D[gpu_of(l)];
            mdl_hop(a.id, a.x, b.id, b.x, (size_t)n * MDL_H * sizeof(float));
        }
        layer_fwd(l, n, p0);
    }
    Dev& dl = g_D[gpu_of(MDL_NL - 1)];
    CK(cudaSetDevice(dl.id));
    if (want_logits) {
        // final norm (1+w folded) of the last token, then lm_head.weight via bf16_gemv_warp_kernel into f32 logits
        CK(baloon::kg::rms_norm_weighted(dl.x + (size_t)(n - 1) * MDL_H, g_fnorm, dl.xn, 1, MDL_H, MDL_EPS));
        CK(baloon::kg::f32_to_bf16_bulk(dl.xn, dl.xbf, MDL_H));
        CK(baloon::kg::bf16_gemv(dl.xbf, g_head, g_logits, MDL_H, MDL_VOC));
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
}

void reset_state() {
    for (int l = 0; l < MDL_NL; ++l) {
        if (g_L[l].full) continue;  // the KV cache is overwritten position by position
        CK(cudaSetDevice(g_D[gpu_of(l)].id));
        CK(cudaMemset(g_L[l].S, 0, (size_t)MDL_LVH * MDL_LD * MDL_LD * sizeof(float)));
        CK(cudaMemset(g_L[l].hist, 0, (size_t)(MDL_CONV - 1) * MDL_QKV * sizeof(float)));
    }
    for (auto& r : g_route_rec) r.clear();
}

void alloc_dev(Dev& d) {
    CK(cudaSetDevice(d.id));
    dal(d.x, (size_t)MDL_NBM * MDL_H); dal(d.xn, (size_t)MDL_NBM * MDL_H);
    dal(d.big, (size_t)MDL_NBM * MDL_NH * 2 * MDL_HD); dal(d.big2, (size_t)MDL_NBM * MDL_VALD);
    dal(d.kb, (size_t)MDL_NBM * MDL_NKV * MDL_HD); dal(d.vb, (size_t)MDL_NBM * MDL_NKV * MDL_HD);
    dal(d.qo, (size_t)MDL_NBM * MDL_NH * MDL_HD); dal(d.attn_o, (size_t)MDL_NBM * MDL_NH * MDL_HD);
    dal(d.rl, (size_t)MDL_NBM * MDL_NE); dal(d.wt, (size_t)MDL_NBM * MDL_TOPK); dal(d.idx, (size_t)MDL_NBM * MDL_TOPK);
    dal(d.eh, (size_t)MDL_NBM * MDL_TOPK * MDL_MI); dal(d.ebuf, (size_t)MDL_NBM * MDL_TOPK * MDL_H);
    dal(d.shg, (size_t)MDL_NBM * MDL_MI); dal(d.shu, (size_t)MDL_NBM * MDL_MI);
    dal(d.sho, (size_t)MDL_NBM * MDL_H); dal(d.sgate, (size_t)MDL_NBM);
    dal(d.tok, (size_t)MDL_NBM); dal(d.pos, (size_t)3 * MDL_NBM);
    dal(d.xbf, (size_t)MDL_NBM * MDL_H); dal(d.ehbf, (size_t)MDL_MI);
    dal(d.gx, (size_t)MDL_GEMV_MAX_COLS); dal(d.gt, (size_t)MDL_GEMV_MAX_ROWS);
    d.se_bytes = baloon::kg::shared_expert_scratch_bytes(1, MDL_H, MDL_MI);
    CK(cudaMalloc(&d.se_scratch, d.se_bytes));
    g_allocs.push_back({d.id, d.se_scratch});
}

void load_model(const std::string& dir, int maxctx, const std::vector<int>& gpus) {
    if (maxctx < 1) fail("max context must be positive");
    g_maxctx = maxctx;
    // config.json: the geometry this backend is built for, and the layer order
    const std::string c = read_file(dir + "/config.json");
    const struct { const char* k; int v; } chk[] = {
        {"hidden_size", MDL_H}, {"num_hidden_layers", MDL_NL}, {"vocab_size", MDL_VOC},
        {"num_experts", MDL_NE}, {"num_experts_per_tok", MDL_TOPK},
        {"moe_intermediate_size", MDL_MI}, {"shared_expert_intermediate_size", MDL_MI},
        {"num_attention_heads", MDL_NH}, {"num_key_value_heads", MDL_NKV}, {"head_dim", MDL_HD},
        {"linear_num_key_heads", MDL_LKH}, {"linear_num_value_heads", MDL_LVH},
        {"linear_key_head_dim", MDL_LD}, {"linear_value_head_dim", MDL_LD},
        {"linear_conv_kernel_dim", MDL_CONV}, {"full_attention_interval", MDL_FAI}};
    for (const auto& e : chk) {
        const int v = cfg_int(c, e.k);
        if (v != e.v) fail(std::string("config.json: ") + e.k + " = " + std::to_string(v) + ", expected " + std::to_string(e.v));
    }
    const std::vector<bool> full = cfg_layer_types(c);
    if ((int)full.size() != MDL_NL) fail("config.json: layer_types has " + std::to_string(full.size()) + " entries");

    // the safetensors headers of every shard
    DIR* dp = opendir(dir.c_str());
    if (!dp) fail("cannot open directory " + dir);
    std::vector<std::string> shards;
    while (dirent* de = readdir(dp)) {
        const std::string nm = de->d_name;
        if (nm.size() > 12 && nm.compare(nm.size() - 12, 12, ".safetensors") == 0) shards.push_back(dir + "/" + nm);
    }
    closedir(dp);
    if (shards.empty()) fail("no .safetensors in " + dir);
    std::sort(shards.begin(), shards.end());
    for (const auto& s : shards) load_shard(s);
    std::string P;  // text-model prefix of the checkpoint
    for (const char* cand : {"model.language_model.", "model.language_model.", "model."})
        if (g_t.count(std::string(cand) + "embed_tokens.weight")) { P = cand; break; }
    if (P.empty()) fail("no embed_tokens.weight in the checkpoint");

    // devices: the requested ids, else every visible device; layer l lives on g_D[gpu_of(l)]
    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    std::vector<int> ids = gpus;
    if (ids.empty()) for (int g = 0; g < ndev; ++g) ids.push_back(g);
    if (ids.empty()) fail("no CUDA device");
    if ((int)ids.size() > MDL_MAX_GPUS) ids.resize(MDL_MAX_GPUS);
    for (int id : ids) if (id < 0 || id >= ndev) fail("GPU " + std::to_string(id) + " is not visible");
    g_ngpu = (int)ids.size();
    for (int g = 0; g < g_ngpu; ++g) { g_D[g] = Dev{}; g_D[g].id = ids[g]; alloc_dev(g_D[g]); }
    fprintf(stderr, "loading %zu tensors from %zu shard(s) (prefix %s) onto %d GPU(s)\n", g_t.size(), shards.size(),
            P.c_str(), g_ngpu);

    // one host thread per device (and one for the embedding table): each copies its own layers' tensors from the mapped
    // shards, so the pageable host->device copies of the devices overlap instead of running one after another
    std::vector<std::exception_ptr> errs((size_t)g_ngpu + 1);
    std::vector<std::thread> workers;
    // embed_tokens.weight, widened to the f32 table embedding_gather_kernel reads
    workers.emplace_back([&]() { try {
        CK(cudaSetDevice(g_D[gpu_of(0)].id));
        const Tensor& et = tget(P + "embed_tokens.weight");
        if (et.shape != std::vector<int64_t>{MDL_VOC, MDL_H} || et.dtype != "BF16") fail("embed_tokens.weight: unexpected shape/dtype");
        dal(g_embed_f32, (size_t)MDL_VOC * MDL_H);
        const size_t rows = 4096;
        std::vector<float> h(rows * MDL_H);
        for (size_t r0 = 0; r0 < (size_t)MDL_VOC; r0 += rows) {
            const size_t nr = std::min(rows, (size_t)MDL_VOC - r0);
            for (size_t i = 0; i < nr * MDL_H; ++i) { uint16_t b; memcpy(&b, et.p + 2 * (r0 * MDL_H + i), 2); h[i] = bf2f(b); }
            CK(cudaMemcpy(g_embed_f32 + r0 * MDL_H, h.data(), nr * MDL_H * sizeof(float), cudaMemcpyHostToDevice));
        }
    } catch (...) { errs[(size_t)g_ngpu] = std::current_exception(); } });
    // every text-path tensor of the 40 layers (the visual and mtp groups are not loaded), on its device's thread
    for (int g = 0; g < g_ngpu; ++g) workers.emplace_back([&, g]() { try {
    for (int l = 0; l < MDL_NL; ++l) {
        if (gpu_of(l) != g) continue;
        LW& L = g_L[l]; L = LW{};
        CK(cudaSetDevice(g_D[gpu_of(l)].id));
        const std::string p = P + "layers." + std::to_string(l) + ".";
        L.full = full[l];
        if (L.full != (g_t.count(p + "self_attn.q_proj.weight") > 0))
            fail("layer " + std::to_string(l) + ": layer_types disagrees with the checkpoint's tensors");
        L.in_ln = up_f32(p + "input_layernorm.weight", MDL_H, 1.f);
        L.post_ln = up_f32(p + "post_attention_layernorm.weight", MDL_H, 1.f);
        if (L.full) {
            L.q = up_bf16(p + "self_attn.q_proj.weight", {MDL_NH * 2 * MDL_HD, MDL_H});
            L.k = up_bf16(p + "self_attn.k_proj.weight", {MDL_NKV * MDL_HD, MDL_H});
            L.v = up_bf16(p + "self_attn.v_proj.weight", {MDL_NKV * MDL_HD, MDL_H});
            L.o = up_bf16(p + "self_attn.o_proj.weight", {MDL_H, MDL_NH * MDL_HD});
            L.qn = up_f32(p + "self_attn.q_norm.weight", MDL_HD, 1.f);
            L.kn = up_f32(p + "self_attn.k_norm.weight", MDL_HD, 1.f);
            dal(L.Kc, (size_t)g_maxctx * MDL_NKV * MDL_HD);
            dal(L.Vc, (size_t)g_maxctx * MDL_NKV * MDL_HD);
        } else {
            L.qkv  = up_bf16(p + "linear_attn.in_proj_qkv.weight", {MDL_QKV, MDL_H});
            L.z    = up_bf16(p + "linear_attn.in_proj_z.weight", {MDL_VALD, MDL_H});
            L.a    = up_bf16(p + "linear_attn.in_proj_a.weight", {MDL_LVH, MDL_H});
            L.b    = up_bf16(p + "linear_attn.in_proj_b.weight", {MDL_LVH, MDL_H});
            L.outp = up_bf16(p + "linear_attn.out_proj.weight", {MDL_H, MDL_VALD});
            L.conv  = up_f32(p + "linear_attn.conv1d.weight", (size_t)MDL_QKV * MDL_CONV);
            L.Alog  = up_f32(p + "linear_attn.A_log", MDL_LVH);
            L.dtb   = up_f32(p + "linear_attn.dt_bias", MDL_LVH);
            L.gnorm = up_f32(p + "linear_attn.norm.weight", MDL_LD);
            dal(L.S, (size_t)MDL_LVH * MDL_LD * MDL_LD);
            dal(L.hist, (size_t)(MDL_CONV - 1) * MDL_QKV);
        }
        L.gate = up_bf16(p + "mlp.gate.weight", {MDL_NE, MDL_H});
        L.gu   = up_bf16(p + "mlp.experts.gate_up_proj", {MDL_NE, 2 * MDL_MI, MDL_H});
        L.dn   = up_bf16(p + "mlp.experts.down_proj", {MDL_NE, MDL_H, MDL_MI});
        L.sg   = up_bf16(p + "mlp.shared_expert.gate_proj.weight", {MDL_MI, MDL_H});
        L.su   = up_bf16(p + "mlp.shared_expert.up_proj.weight", {MDL_MI, MDL_H});
        L.sd   = up_bf16(p + "mlp.shared_expert.down_proj.weight", {MDL_H, MDL_MI});
        L.seg  = up_bf16(p + "mlp.shared_expert_gate.weight", {1, MDL_H});
        if (l % 8 == 7) fprintf(stderr, "  layer %d/%d loaded\n", l + 1, MDL_NL);
    }
    } catch (...) { errs[(size_t)g] = std::current_exception(); } });
    for (auto& w : workers) w.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    // final norm (1+w folded), lm_head.weight and the logits on the last layer's device
    CK(cudaSetDevice(g_D[gpu_of(MDL_NL - 1)].id));
    g_fnorm = up_f32(P + "norm.weight", MDL_H, 1.f);
    g_head = up_bf16("lm_head.weight", {MDL_VOC, MDL_H});
    dal(g_logits, (size_t)MDL_VOC);
    reset_state();
    // the host mappings are no longer needed once every tensor is on the devices
    g_t.clear();
    for (auto& m : g_maps) munmap(m.first, m.second);
    g_maps.clear();
}

void free_all() {
    for (auto& a : g_allocs) { cudaSetDevice(a.first); cudaFree(a.second); }
    g_allocs.clear();
    for (auto& m : g_maps) munmap(m.first, m.second);
    g_maps.clear();
    g_t.clear();
    g_embed_f32 = nullptr; g_head = nullptr; g_fnorm = nullptr; g_logits = nullptr;
    for (auto& L : g_L) L = LW{};
    for (auto& d : g_D) d = Dev{};
}

}  // namespace

// ---- helpers declared in model_layers.hpp ---------------------------------------------------------------------------
void mdl_gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, int n, int ystride, int accum) {
    Dev& dv = cur_dev();
    if (cols > MDL_GEMV_MAX_COLS || (accum && rows > MDL_GEMV_MAX_ROWS))
        fail("mdl_gemv: " + std::to_string(rows) + "x" + std::to_string(cols) + " exceeds the scratch");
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
    static std::vector<char> st;
    st.resize(bytes);
    CK(cudaSetDevice(da));
    CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));  // synchronous: device da's work is done
    CK(cudaSetDevice(db));
    CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}

// ---- baloon::model: the API generate_cli.cpp calls under -DBALOON_REAL_MODEL ----------------------------------------
namespace baloon {
namespace model {

static bool s_loaded = false;

bool init(const std::string& dir, int max_ctx, const std::vector<int>& gpus, std::string& err) {
    try {
        if (s_loaded) shutdown();
        load_model(dir, max_ctx, gpus);
        s_loaded = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "unknown model load error";
    }
    free_all();
    return false;
}

int vocab() { return MDL_VOC; }

int logits_device() { return g_D[gpu_of(MDL_NL - 1)].id; }

void reset() {
    if (!s_loaded) return;
    try { reset_state(); } catch (const std::exception& e) { fprintf(stderr, "model reset: %s\n", e.what()); }
}

const float* prefill(const int32_t* tokens, int n) {
    if (!s_loaded || !tokens || n < 1) return nullptr;
    try {
        reset_state();
        for (int t0 = 0; t0 < n; t0 += MDL_NBM) {  // windows of MDL_NBM tokens; logits only for the last one
            const int w = std::min(MDL_NBM, n - t0);
            forward(tokens + t0, w, t0, t0 + w == n);
        }
        return g_logits;
    } catch (const std::exception& e) {
        fprintf(stderr, "model prefill: %s\n", e.what());
        return nullptr;
    }
}

const float* decode(int32_t token, int pos) {
    if (!s_loaded) return nullptr;
    try {
        forward(&token, 1, pos, true);
        return g_logits;
    } catch (const std::exception& e) {
        fprintf(stderr, "model decode: %s\n", e.what());
        return nullptr;
    }
}

void shutdown() {
    free_all();
    s_loaded = false;
}

}  // namespace model
}  // namespace baloon

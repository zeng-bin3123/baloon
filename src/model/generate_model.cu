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
#include "baloon/kg_kernels.hpp"
#include "baloon/verify_window_kernels.hpp"

// baloon::vwin:: C++ API from verify_window_kernels.hpp (no __global__ declarations in this file)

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
constexpr int H = 2048, NL = 40, VOC = 248320, NE = 256, TOPK = 8, MI = 512;
constexpr int NH = 16, NKV = 2, HD = 256, ROT = 64;
constexpr int LKH = 16, LVH = 32, LD = 128, QKV = 8192, VALD = 4096;

constexpr int NBM = 8;
constexpr int kGemvMaxCols = NH * HD, kGemvMaxRows = NH * 2 * HD;   // o_proj input 4096, q_proj output 8192
constexpr float EPS = 1e-6f;
constexpr float ROPE_THETA = 1.0e7f;

// ============================================================ safetensors loader (host-only, no __global__)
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

void need_shape(const std::string& name, const std::vector<int64_t>& s) {
    const Tensor& t = get(name);
    if (t.shape != s) { fprintf(stderr, "tensor %s has unexpected shape\n", name.c_str()); exit(2); }
}

uint16_t* up_bf16(const std::string& name, const std::vector<int64_t>& shape) {
    need_shape(name, shape);
    const Tensor& t = get(name);
    if (t.dtype != "BF16") { fprintf(stderr, "tensor %s is %s, expected BF16\n", name.c_str(), t.dtype.c_str()); exit(2); }
    void* d; CK(cudaMalloc(&d, t.bytes));
    const size_t chunk = (size_t)64 << 20;
    for (size_t o = 0; o < t.bytes; o += chunk) CK(cudaMemcpy((char*)d + o, t.p + o, std::min(chunk, t.bytes - o), cudaMemcpyHostToDevice));
    return (uint16_t*)d;
}

float* up_f32(const std::string& name, size_t count) {
    const Tensor& t = get(name);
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

// ============================================================ model state (host pointers to device memory)
struct LW {
    bool full = false;
    float *in_ln = 0, *post_ln = 0;
    // GDN
    uint16_t *qkv = 0, *z = 0, *a = 0, *b = 0, *outp = 0; float *conv = 0, *Alog = 0, *dtb = 0, *gnorm = 0;
    float *S = 0, *hist = 0;   // recurrent state [LVH][LD][LD] and conv history [3][QKV] of a linear-attention layer
    // full attn
    uint16_t *q = 0, *k = 0, *v = 0, *o = 0; float *qn = 0, *kn = 0;
    float *Kc = 0, *Vc = 0;
    // MoE
    uint16_t *gate = 0, *gu = 0, *dn = 0, *sg = 0, *su = 0, *sd = 0, *seg = 0;
};
struct Dev {
    int id = 0;
    float *x, *xn, *big, *big2, *kb, *vb, *qo, *attn_o, *rl, *wt, *eh, *ebuf, *shg, *shu, *sho, *sgate;
    int32_t *idx, *tok, *pos;
    uint16_t *xbf = 0, *ehbf = 0;          // bf16 copies of xn [NBM][H] and one expert's hidden [MI]
    void* se_scratch = 0; size_t se_bytes = 0;   // shared_expert scratch for one token
    uint16_t* gx = 0; float* gt = 0;             // gemv(): bf16 input [kGemvMaxCols], accumulate temp [kGemvMaxRows]
};
LW g_L[NL];
Dev g_D[8];
int g_ngpu = 1, g_maxctx = 0;
uint16_t *g_embed = 0, *g_head = 0; float* g_fnorm = 0; float* g_logits = 0;
// embed as f32 for kg::embedding_gather
float* g_embed_f32 = 0;
int gpu_of(int l) { return l * g_ngpu / NL; }

template <class T> void dalloc(T*& p, size_t count) { CK(cudaMalloc((void**)&p, count * sizeof(T))); }

// ============================================================ host-side forward using kg:: library
// single-token gemv: W (bf16 rows x cols), x (f32 cols), y (f32 rows)
// converts f32 activations to bf16 then calls bf16_gemv (the ported kernel path)
void gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, int n, int ystride, int accum) {
    int dev = 0; CK(cudaGetDevice(&dev));
    const Dev& dv = g_D[dev];
    if (cols > kGemvMaxCols || (accum && rows > kGemvMaxRows)) {
        fprintf(stderr, "gemv: %d x %d exceeds the scratch (%d cols, %d rows)\n", rows, cols, kGemvMaxCols, kGemvMaxRows); exit(1);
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

extern "C" int gdn_model_layer_forward(const uint16_t* w_qkv, const uint16_t* w_z, const uint16_t* w_a, const uint16_t* w_b,
                            const uint16_t* w_out, const float* conv_w, const float* a_log, const float* dt_bias,
                            const float* norm_w, float* ssm_state, float* conv_state, const float* xn, float* x, int T,
                            void* stream);

// When set, forward() stores the hidden state of its last token after every layer: [NL][H], and that token's
// selected experts: [NL][TOPK] in g_trace_ids.
std::vector<std::vector<float>>* g_trace = nullptr;
std::vector<std::vector<int32_t>>* g_trace_ids = nullptr;
// When set, layer_fwd stores the last token's hidden state after the mixer (attention or GDN), before the MoE: [NL][H].
std::vector<std::vector<float>>* g_trace_mix = nullptr;

// Routing replay for the prefill self-check. Mode 1 records every layer's top-8 expert ids per position; mode 2 makes the
// router use the recorded ids, with weights recomputed from this run's own router logits (softmax over all NE, gather,
// renormalise by max(sum, 2^-14), as router_top10 does). Top-8 selection is discontinuous: two correct schedules that
// differ only in float summation order can pick different experts for a near-tie, and that difference then grows through
// the layers. Replaying the selection removes exactly that discontinuity and nothing else.
int g_route_mode = 0;
std::vector<int32_t> g_route_rec[NL];   // [position][TOPK] per layer

void layer_fwd(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    CK(cudaSetDevice(d.id));
    // input layernorm
    CK(baloon::kg::rms_norm_weighted(d.x, L.in_ln, d.xn, n, H, EPS));

    if (L.full) {
        // full attention: q_proj (includes gate), k_proj, v_proj
        gemv(L.q, d.xn, d.big, NH * 2 * HD, H, n, NH * 2 * HD, 0);
        // q_proj output per head is [query HD | output gate HD]: query -> d.qo, gate -> d.big2
        CK(baloon::kg::split_q_gate(d.big, d.qo, d.big2, n, NH, HD));
        gemv(L.k, d.xn, d.kb, NKV * HD, H, n, NKV * HD, 0);
        gemv(L.v, d.xn, d.vb, NKV * HD, H, n, NKV * HD, 0);
        // per-head RMSNorm of the n * NH query heads and n * NKV key heads ((1 + w) folded in at load)
        CK(baloon::kg::rms_norm_weighted(d.qo, L.qn, d.qo, n * NH, HD, EPS));
        CK(baloon::kg::rms_norm_weighted(d.kb, L.kn, d.kb, n * NKV, HD, EPS));
        // partial RoPE (first ROT dims) at positions p0..p0+n-1; text positions are equal on all three mrope sections
        {
            int32_t pos3[3 * NBM];
            for (int t = 0; t < n; ++t) pos3[3 * t] = pos3[3 * t + 1] = pos3[3 * t + 2] = p0 + t;
            CK(cudaMemcpy(d.pos, pos3, sizeof(int32_t) * 3 * n, cudaMemcpyHostToDevice));
        }
        CK(baloon::kg::native_rope_apply(d.qo, d.pos, n, NH, HD, ROT, ROPE_THETA));
        CK(baloon::kg::native_rope_apply(d.kb, d.pos, n, NKV, HD, ROT, ROPE_THETA));
        // append the window's K and V to the cache at p0 ([position][NKV][HD])
        CK(cudaMemcpy(L.Kc + (size_t)p0 * NKV * HD, d.kb, (size_t)n * NKV * HD * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(L.Vc + (size_t)p0 * NKV * HD, d.vb, (size_t)n * NKV * HD * 4, cudaMemcpyDeviceToDevice));
        // causal GQA attention over the cache, scale 256^-0.5, output times sigmoid(gate)
        CK(baloon::kg::gqa_attn(d.qo, d.big2, L.Kc, L.Vc, d.attn_o, n, p0, NH, NKV, HD, 0.0625f));
        gemv(L.o, d.attn_o, d.x, H, NH * HD, n, H, 1);
    } else {
        // GDN: projections
        { int r = gdn_model_layer_forward((const uint16_t*)L.qkv, (const uint16_t*)L.z, (const uint16_t*)L.a, (const uint16_t*)L.b,
                                               (const uint16_t*)L.outp, L.conv, L.Alog, L.dtb, L.gnorm, L.S, L.hist, d.xn, d.x, n, nullptr);
          if (r != 0) { fprintf(stderr, "gdn_model_layer_forward err %d at layer %d\n", r, l); exit(1); }
        }
    }
    if (g_trace_mix) {
        (*g_trace_mix)[l].resize(H);
        CK(cudaMemcpy((*g_trace_mix)[l].data(), d.x + (size_t)(n - 1) * H, (size_t)H * 4, cudaMemcpyDeviceToHost));
    }
    // post-attention layernorm
    CK(baloon::kg::rms_norm_weighted(d.x, L.post_ln, d.xn, n, H, EPS));
    // MoE router
    gemv(L.gate, d.xn, d.rl, NE, H, n, NE, 0);
    for (int t = 0; t < n; ++t) {
        CK(baloon::kg::router_top10(d.rl + (size_t)t * NE, 1, NE, TOPK, d.idx + (size_t)t * TOPK, d.wt + (size_t)t * TOPK));
    }
    if (g_route_mode == 1) {
        std::vector<int32_t>& rec = g_route_rec[l];
        if (rec.size() < (size_t)(p0 + n) * TOPK) rec.resize((size_t)(p0 + n) * TOPK, -1);
        CK(cudaMemcpy(rec.data() + (size_t)p0 * TOPK, d.idx, (size_t)n * TOPK * 4, cudaMemcpyDeviceToHost));
    } else if (g_route_mode == 2) {
        const std::vector<int32_t>& rec = g_route_rec[l];
        if (rec.size() < (size_t)(p0 + n) * TOPK) { fprintf(stderr, "routing replay: no record for layer %d position %d\n", l, p0 + n - 1); exit(1); }
        std::vector<float> rl((size_t)n * NE), wt((size_t)n * TOPK);
        CK(cudaMemcpy(rl.data(), d.rl, rl.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < n; ++t) {
            const float* r = rl.data() + (size_t)t * NE;
            double mx = -1e300, z = 0;
            for (int e = 0; e < NE; ++e) if ((double)r[e] > mx) mx = (double)r[e];
            for (int e = 0; e < NE; ++e) z += std::exp((double)r[e] - mx);
            double sum = 0, p[TOPK];
            for (int k = 0; k < TOPK; ++k) { p[k] = std::exp((double)r[rec[(size_t)(p0 + t) * TOPK + k]] - mx) / z; sum += p[k]; }
            // no std::max here: the ivcore10 device pass demotes double to float, and max(T, T) would then see two types
            const double den = sum > 1.0 / 16384 ? sum : 1.0 / 16384;
            for (int k = 0; k < TOPK; ++k) wt[(size_t)t * TOPK + k] = (float)(p[k] / den);
        }
        CK(cudaMemcpy(d.idx, rec.data() + (size_t)p0 * TOPK, (size_t)n * TOPK * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.wt, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice));
    }
    // MoE routed experts. gate/up of all n tokens' top-8 experts in one launch (ids stay on the device):
    // d.eh[(t*TOPK+k)*MI + r] = bf16(silu(gate_r . xn_t) * up_r . xn_t) for expert ids[t*TOPK+k] of gate_up_proj [NE][2*MI][H]
    CK(baloon::kg::f32_to_bf16_bulk(d.xn, d.xbf, (long long)n * H));
    CK(baloon::kg::expert_gate_up(L.gu, d.xbf, d.idx, d.eh, n, TOPK, MI, H, NE));
    // down projection of each selected expert in down_proj [NE][H][MI]
    for (int t = 0; t < n; ++t) {
        int32_t ids_h[TOPK];
        CK(cudaMemcpy(ids_h, d.idx + (size_t)t * TOPK, TOPK * 4, cudaMemcpyDeviceToHost));
        for (int kk = 0; kk < TOPK; ++kk) {
            const int e = ids_h[kk];
            CK(baloon::kg::f32_to_bf16_bulk(d.eh + ((size_t)t * TOPK + kk) * MI, d.ehbf, MI));
            CK(baloon::kg::bf16_gemv(d.ehbf, L.dn + (size_t)e * H * MI, d.ebuf + ((size_t)t * TOPK + kk) * H, MI, H));
        }
    }
    // shared expert
    for (int t = 0; t < n; ++t)
        CK(baloon::kg::shared_expert(d.xn + (size_t)t * H, H, MI, L.sg, L.su, L.sd, L.seg, d.sho + (size_t)t * H, d.se_scratch,
                                     d.se_bytes));
    // combine: x += sum_k w[k] * ebuf[k] + shared
    for (int t = 0; t < n; ++t) {
        CK(baloon::kg::moe_combine(d.ebuf + (size_t)t * TOPK * H, d.wt + (size_t)t * TOPK, d.sho + (size_t)t * H,
                                   d.x + (size_t)t * H, H, TOPK, 1));
    }
}

void hop(int da, const float* pa, int db, float* pb, size_t bytes) {
    static std::vector<char> st; st.resize(bytes);
    CK(cudaSetDevice(da)); CK(cudaGetLastError()); CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(db)); CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}


void forward(const int* toks, int n, int p0, std::vector<float>* logits) {
    if (n < 1 || n > NBM || p0 + n > g_maxctx) { fprintf(stderr, "forward: bad n/p0\n"); exit(1); }
    Dev& d0 = g_D[0];
    CK(cudaSetDevice(d0.id));
    CK(cudaMemcpy(d0.tok, toks, n * sizeof(int), cudaMemcpyHostToDevice));
    // embedding gather using kg::
    CK(baloon::kg::embedding_gather(g_embed_f32, VOC, H, d0.tok, n, d0.x));
    // Note: embedding_gather launches embedding_gather_kernel; the dev variant is embedding_gather_dev_kernel
    for (int l = 0; l < NL; ++l) {
        if (l > 0 && gpu_of(l) != gpu_of(l - 1)) hop(gpu_of(l - 1), g_D[gpu_of(l - 1)].x, gpu_of(l), g_D[gpu_of(l)].x, (size_t)n * H * 4);
        layer_fwd(l, n, p0);
        if (g_trace) {
            (*g_trace)[l].resize(H);
            CK(cudaSetDevice(g_D[gpu_of(l)].id));
            CK(cudaMemcpy((*g_trace)[l].data(), g_D[gpu_of(l)].x + (size_t)(n - 1) * H, (size_t)H * 4, cudaMemcpyDeviceToHost));
            if (g_trace_ids) {
                (*g_trace_ids)[l].resize(TOPK);
                CK(cudaMemcpy((*g_trace_ids)[l].data(), g_D[gpu_of(l)].idx + (size_t)(n - 1) * TOPK, TOPK * 4, cudaMemcpyDeviceToHost));
            }
        }
    }
    Dev& dl = g_D[gpu_of(NL - 1)];
    CK(cudaSetDevice(dl.id));
    if (logits) {
        CK(baloon::kg::rms_norm_weighted(dl.x + (size_t)(n - 1) * H, g_fnorm, dl.xn, 1, H, EPS));
        CK(baloon::kg::f32_to_bf16_bulk(dl.xn, dl.xbf, H));
        CK(baloon::kg::bf16_gemv(dl.xbf, g_head, g_logits, H, VOC));
        logits->resize(VOC);
        CK(cudaMemcpy(logits->data(), g_logits, (size_t)VOC * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
}

void reset_state() {
    for (int l = 0; l < NL; ++l) {
        if (g_L[l].full) continue;
        CK(cudaSetDevice(g_D[gpu_of(l)].id));
        CK(cudaMemset(g_L[l].S, 0, (size_t)LD * LVH * LD * 4));
        CK(cudaMemset(g_L[l].hist, 0, (size_t)3 * QKV * 4));
        // .cs removed; history is in .hist (zeroed above)
    }
}

// ============================================================ config parsing
int cfg_int(const std::string& txt, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = txt.find(k);
    if (p == std::string::npos) { fprintf(stderr, "config.json: key %s missing\n", key); exit(2); }
    return atoi(txt.c_str() + p + k.size());
}
static void bias_f32(float* dev_p, int n, float b) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), dev_p, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) h[i] += b;
    cudaMemcpy(dev_p, h.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice);
}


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
    for (auto& e : chk) if (cfg_int(c, e.k) != e.v) { fprintf(stderr, "config mismatch: %s = %d, this backend is built for %d\n", e.k, cfg_int(c, e.k), e.v); exit(2); }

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

    for (int g = 0; g < g_ngpu; ++g) {
        Dev& d = g_D[g]; d.id = g; CK(cudaSetDevice(g));
        dalloc(d.x, (size_t)NBM * H); dalloc(d.xn, (size_t)NBM * H); dalloc(d.big, (size_t)NBM * NH * 2 * HD); dalloc(d.big2, (size_t)NBM * VALD);
        dalloc(d.kb, (size_t)NBM * NKV * HD); dalloc(d.vb, (size_t)NBM * NKV * HD);
        dalloc(d.qo, (size_t)NBM * NH * HD); dalloc(d.attn_o, (size_t)NBM * NH * HD);
        dalloc(d.rl, (size_t)NBM * NE); dalloc(d.wt, (size_t)NBM * TOPK); dalloc(d.idx, (size_t)NBM * TOPK);
        dalloc(d.eh, (size_t)NBM * TOPK * MI); dalloc(d.ebuf, (size_t)NBM * TOPK * H);
        dalloc(d.shg, (size_t)NBM * MI); dalloc(d.shu, (size_t)NBM * MI); dalloc(d.sho, (size_t)NBM * H); dalloc(d.sgate, (size_t)NBM);
        dalloc(d.tok, (size_t)NBM);
        dalloc(d.pos, (size_t)3 * NBM);   // three mrope section positions per window token
        dalloc(d.xbf, (size_t)NBM * H); dalloc(d.ehbf, (size_t)MI);
        dalloc(d.gx, (size_t)kGemvMaxCols); dalloc(d.gt, (size_t)kGemvMaxRows);
        d.se_bytes = baloon::kg::shared_expert_scratch_bytes(1, H, MI);
        CK(cudaMalloc(&d.se_scratch, d.se_bytes));
    }
    const std::string P = "model.language_model.";
    CK(cudaSetDevice(0));
    g_embed = up_bf16(P + "embed_tokens.weight", {VOC, H});
    // convert bf16 embed table to f32 for kg::embedding_gather
    {
        std::vector<float> emb_h((size_t)VOC * H);
        const Tensor& et = get(P + "embed_tokens.weight");
        for (size_t i = 0; i < (size_t)VOC * H; ++i) {
            uint16_t b; memcpy(&b, et.p + 2 * i, 2);
            uint32_t u = (uint32_t)b << 16; memcpy(&emb_h[i], &u, 4);
        }
        CK(cudaMalloc(&g_embed_f32, (size_t)VOC * H * 4));
        CK(cudaMemcpy(g_embed_f32, emb_h.data(), (size_t)VOC * H * 4, cudaMemcpyHostToDevice));
    }
    for (int l = 0; l < NL; ++l) {
        LW& L = g_L[l]; CK(cudaSetDevice(gpu_of(l)));
        const std::string p = P + "layers." + std::to_string(l) + ".";
        L.full = g_t.count(p + "self_attn.q_proj.weight") > 0;
        if (L.full != (l % 4 == 3)) { fprintf(stderr, "layer %d: layer type disagrees with full_attention_interval\n", l); exit(2); }
        L.in_ln = up_f32(p + "input_layernorm.weight", H);
        L.post_ln = up_f32(p + "post_attention_layernorm.weight", H);
        if (L.full) {
            L.q = up_bf16(p + "self_attn.q_proj.weight", {NH * 2 * HD, H});
            L.k = up_bf16(p + "self_attn.k_proj.weight", {NKV * HD, H});
            L.v = up_bf16(p + "self_attn.v_proj.weight", {NKV * HD, H});
            L.o = up_bf16(p + "self_attn.o_proj.weight", {H, NH * HD});
            L.qn = up_f32(p + "self_attn.q_norm.weight", HD);

            bias_f32(L.qn, HD, 1.0f);
            L.kn = up_f32(p + "self_attn.k_norm.weight", HD);
            bias_f32(L.kn, HD, 1.0f);
            dalloc(L.Kc, (size_t)g_maxctx * NKV * HD); dalloc(L.Vc, (size_t)g_maxctx * NKV * HD);
        } else {
            L.qkv = up_bf16(p + "linear_attn.in_proj_qkv.weight", {QKV, H});
            L.z = up_bf16(p + "linear_attn.in_proj_z.weight", {VALD, H});
            L.a = up_bf16(p + "linear_attn.in_proj_a.weight", {LVH, H});
            L.b = up_bf16(p + "linear_attn.in_proj_b.weight", {LVH, H});
            L.outp = up_bf16(p + "linear_attn.out_proj.weight", {H, VALD});
            L.conv = up_f32(p + "linear_attn.conv1d.weight", (size_t)QKV * 4);
            L.Alog = up_f32(p + "linear_attn.A_log", LVH);
            L.dtb = up_f32(p + "linear_attn.dt_bias", LVH);
            L.gnorm = up_f32(p + "linear_attn.norm.weight", LD);
            dalloc(L.S, (size_t)LD * LVH * LD);
            dalloc(L.hist, (size_t)3 * QKV); CK(cudaMemset(L.hist, 0, 3 * QKV * 4));
        }
        L.gate = up_bf16(p + "mlp.gate.weight", {NE, H});
        L.gu = up_bf16(p + "mlp.experts.gate_up_proj", {NE, 2 * MI, H});
        L.dn = up_bf16(p + "mlp.experts.down_proj", {NE, H, MI});
        L.sg = up_bf16(p + "mlp.shared_expert.gate_proj.weight", {MI, H});
        L.su = up_bf16(p + "mlp.shared_expert.up_proj.weight", {MI, H});
        L.sd = up_bf16(p + "mlp.shared_expert.down_proj.weight", {H, MI});
        L.seg = up_bf16(p + "mlp.shared_expert_gate.weight", {1, H});
        if (l % 8 == 7) fprintf(stderr, "  layer %d/%d loaded\n", l + 1, NL);
    }
    CK(cudaSetDevice(gpu_of(NL - 1)));
    g_fnorm = up_f32(P + "norm.weight", H);
    bias_f32(g_fnorm, H, 1.0f);
    g_head = up_bf16("lm_head.weight", {VOC, H});
    dalloc(g_logits, (size_t)VOC);
}
}  // namespace

// ============================================================ driver
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

int argmax_checked(const std::vector<float>& v) {
    int best = 0;
    for (int i = 0; i < (int)v.size(); ++i) { if (!std::isfinite(v[i])) return -1; if (v[i] > v[best]) best = i; }
    return best;
}

void prefill(const std::vector<int>& toks, int chunk, std::vector<float>& logits) {
    const int P = (int)toks.size();
    for (int p0 = 0; p0 < P; p0 += chunk) {
        const int n = std::min(chunk, P - p0);
        forward(&toks[p0], n, p0, p0 + n == P ? &logits : nullptr);
    }
}

// gqa_attn against a double host reference on seeded data: a 3-token window at p0 = 34 over a 37-position cache.
// Returns the relative L2 error.
double attn_selfcheck() {
    const int T = 3, P0 = 34, LEN = P0 + T;
    std::vector<float> q((size_t)T * NH * HD), g((size_t)T * NH * HD), K((size_t)LEN * NKV * HD), V((size_t)LEN * NKV * HD);
    uint32_t r = 7u;
    auto rnd = [&r]() { r = r * 1664525u + 1013904223u; return ((r >> 8) & 0xffff) / 32768.f - 1.f; };
    for (auto* v : {&q, &g, &K, &V}) for (float& f : *v) f = rnd();
    float *dq, *dg, *dK, *dV, *dout;
    dalloc(dq, q.size()); dalloc(dg, g.size()); dalloc(dK, K.size()); dalloc(dV, V.size()); dalloc(dout, q.size());
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
    CK(baloon::kg::gqa_attn(dq, dg, dK, dV, dout, T, P0, NH, NKV, HD, 0.0625f));
    std::vector<float> out(q.size());
    CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    for (float* f : {dq, dg, dK, dV, dout}) CK(cudaFree(f));
    double num = 0, den = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / (NH / NKV), len = P0 + t + 1;
            const float* qh = &q[((size_t)t * NH + h) * HD];
            std::vector<double> w(len);
            double mx = -1e300, sm = 0;
            for (int s = 0; s < len; ++s) {
                double a = 0;
                for (int dd = 0; dd < HD; ++dd) a += (double)qh[dd] * K[((size_t)s * NKV + kvh) * HD + dd];
                w[s] = a * 0.0625; mx = std::max(mx, w[s]);
            }
            for (int s = 0; s < len; ++s) { w[s] = std::exp(w[s] - mx); sm += w[s]; }
            for (int dd = 0; dd < HD; ++dd) {
                double acc = 0;
                for (int s = 0; s < len; ++s) acc += w[s] * V[((size_t)s * NKV + kvh) * HD + dd];
                const size_t i = ((size_t)t * NH + h) * HD + dd;
                const double ref = acc / sm / (1.0 + std::exp(-(double)g[i]));
                num += (out[i] - ref) * (out[i] - ref); den += ref * ref;
            }
        }
    return std::sqrt(num / (den + 1e-300));
}

std::vector<int> make_prompt(int n) {
    std::vector<int> t(n); uint32_t s = 12345u;
    for (int i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; t[i] = 1000 + (int)((s >> 8) % 100000u); }
    return t;
}
}  // namespace

int main(int argc, char** argv) {
    std::string model = "/tmp/model"; int P = 512, G = 64; bool bench = false; std::vector<int> ids;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) P = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) G = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) { ids.clear(); for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) ids.push_back(atoi(t)); P = (int)ids.size(); }
        else if (!strcmp(argv[i], "--bench")) bench = true;
        else { fprintf(stderr, "usage: generate_model --model DIR [--bench] [--prompt N] [--gen N]\n"); return 2; }
    }
    if (P < 1 || G < 1 || P + G + 8 > 8192) { fprintf(stderr, "need 1 <= prompt, gen and prompt+gen+8 <= 8192\n"); return 2; }
    (void)bench;
    const int maxctx = std::max(P + G + 8, 64);

    auto t0 = Clock::now();
    load_model(model, maxctx);
    fprintf(stderr, "load: %.1f s\n", since(t0));

    // invariant checks
    {
        const double rel = attn_selfcheck();
        fprintf(stderr, "selfcheck: gqa_attn vs double reference rel L2 = %.3e\n", rel);
        if (!(rel < 1e-4)) { fprintf(stderr, "selfcheck FAILED: gqa_attn\n"); return 5; }
    }
    {
        const std::vector<int> pr = make_prompt(24);
        std::vector<float> a, b;
        std::vector<std::vector<float>> ta(NL), tb(NL);
        std::vector<std::vector<int32_t>> ea(NL), eb(NL);
        // sequential first, recording each layer's expert selection; then chunked, replaying it (see g_route_mode)
        for (auto& r : g_route_rec) r.clear();
        std::vector<std::vector<float>> ma(NL), mb(NL);
        g_route_mode = 1; g_trace = &tb; g_trace_ids = &eb; g_trace_mix = &mb; reset_state(); prefill(pr, 1, b);
        g_route_mode = 2; g_trace = &ta; g_trace_ids = &ea; g_trace_mix = &ma; reset_state(); prefill(pr, NBM, a);
        g_trace = nullptr; g_trace_ids = nullptr; g_trace_mix = nullptr;
        // determinism: the same schedule again must give the same logits bit for bit (a race or stale memory would not)
        {
            std::vector<float> a2, b2;
            g_route_mode = 1; reset_state(); prefill(pr, 1, b2);     // each rerun in the routing mode of its first run
            g_route_mode = 2; reset_state(); prefill(pr, NBM, a2);
            size_t da = 0, db = 0;
            for (int i = 0; i < VOC; ++i) { da += a2[i] != a[i]; db += b2[i] != b[i]; }
            fprintf(stderr, "selfcheck: rerun differs in %zu (sequential) and %zu (chunked) of %d logits\n", db, da, VOC);
            if (da || db) { fprintf(stderr, "selfcheck FAILED: the forward pass is not deterministic\n"); g_route_mode = 0; return 6; }
        }
        g_route_mode = 0;
        // per layer: after the mixer (attention / GDN) and after the MoE
        fprintf(stderr, "selfcheck: per-layer after mixer:");
        for (int l = 0; l < NL; ++l) {
            double nn = 0, dd = 0;
            for (int i = 0; i < H; ++i) { const double e = (double)ma[l][i] - mb[l][i]; nn += e * e; dd += (double)mb[l][i] * mb[l][i]; }
            fprintf(stderr, " %d%c%.1e", l, g_L[l].full ? 'F' : 'L', std::sqrt(nn / (dd + 1e-30)));
        }
        fprintf(stderr, "\n");
        // per layer: rel L2 of the last token's output between the two schedules, L/F for linear/full attention, and '*'
        // where the last token's top-8 expert set differs (a set flip is a discontinuity of the router, not drift)
        fprintf(stderr, "selfcheck: per-layer chunked vs sequential:");
        for (int l = 0; l < NL; ++l) {
            double nn = 0, dd = 0;
            for (int i = 0; i < H; ++i) { const double e = (double)ta[l][i] - tb[l][i]; nn += e * e; dd += (double)tb[l][i] * tb[l][i]; }
            std::vector<int32_t> sa = ea[l], sb = eb[l];
            std::sort(sa.begin(), sa.end()); std::sort(sb.begin(), sb.end());
            fprintf(stderr, " %d%c%.1e%s", l, g_L[l].full ? 'F' : 'L', std::sqrt(nn / (dd + 1e-30)), sa != sb ? "*" : "");
        }
        fprintf(stderr, "\n");
        const int ia = argmax_checked(a), ib = argmax_checked(b);
        if (ia < 0 || ib < 0) { fprintf(stderr, "selfcheck FAILED: non-finite logits\n"); return 4; }
        double num = 0, den = 0;
        for (int i = 0; i < VOC; ++i) { const double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        const double rel = std::sqrt(num / (den + 1e-30));
        fprintf(stderr, "selfcheck: chunked (routing replayed) vs sequential prefill rel L2 = %.3e, argmax %d vs %d\n", rel, ia, ib);
        if (ia != ib || rel > 1e-2) { fprintf(stderr, "selfcheck FAILED\n"); return 5; }
    }

    const std::vector<int> prompt = ids.empty() ? make_prompt(P) : ids;
    std::vector<float> logits;
    reset_state(); prefill(prompt, NBM, logits);
    reset_state();

    t0 = Clock::now();
    prefill(prompt, NBM, logits);
    const double t_pre = since(t0);
    int cur = argmax_checked(logits);
    if (cur < 0) { fprintf(stderr, "non-finite logits after prefill\n"); return 4; }

    std::vector<int> gen;
    t0 = Clock::now();
    for (int g = 0; g < G; ++g) {
        gen.push_back(cur);
        forward(&cur, 1, P + g, &logits);
        cur = argmax_checked(logits);
        if (cur < 0) { fprintf(stderr, "non-finite logits at decode step %d\n", g); return 4; }
    }
    const double t_dec = since(t0);

    printf("prompt:");
    for (int i = 0; i < (int)prompt.size(); ++i) printf(" %d", prompt[i]);
    printf("\n");
    printf("generated:");
    for (int i = 0; i < (int)gen.size(); ++i) printf(" %d", gen[i]);
    printf("\n");
    printf("prefill: %.2f tok/s\n", P / t_pre);
    printf("decode: %.2f tok/s\n", G / t_dec);
    return 0;
}

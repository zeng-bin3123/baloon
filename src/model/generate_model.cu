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
    float *S = 0, *hist = 0, *wab_f32 = 0, *neg_exp_Alog = 0; int32_t* n_keep_dev = 0;
    // full attn
    uint16_t *q = 0, *k = 0, *v = 0, *o = 0; float *qn = 0, *kn = 0;
    float *Kc = 0, *Vc = 0;
    // MoE
    uint16_t *gate = 0, *gu = 0, *dn = 0, *sg = 0, *su = 0, *sd = 0, *seg = 0;
};
struct Dev {
    int id = 0;
    float *x, *xn, *big, *big2, *kb, *vb, *ab, *bb, *gdn_o, *qo, *attn_o, *rl, *wt, *eh, *ebuf, *shg, *shu, *sho, *sgate;
    int32_t *idx, *tok, *pos;
    float *gdn_q = 0, *gdn_k = 0, *gdn_v = 0, *qkv_conv = 0;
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
    uint16_t* xbf; dalloc(xbf, cols);
    for (int b = 0; b < n; ++b) {
        const float* xb = x + (size_t)b * cols;
        float* yb = y + (size_t)b * ystride;
        CK(baloon::kg::f32_to_bf16_bulk(xb, xbf, cols));
        if (accum) {
            float* tmp; dalloc(tmp, rows);
            CK(baloon::kg::bf16_gemv(xbf, W, tmp, cols, rows));
            CK(baloon::kg::add_inplace(yb, tmp, rows));
            CK(cudaFree(tmp));
        } else {
            CK(baloon::kg::bf16_gemv(xbf, W, yb, cols, rows));
        }
    }
    CK(cudaFree(xbf));
}

void layer_fwd(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    CK(cudaSetDevice(d.id));
    // input layernorm
    CK(baloon::kg::rms_norm_weighted(d.x, L.in_ln, d.xn, n, H, EPS));

    if (L.full) {
        // full attention: q_proj (includes gate), k_proj, v_proj
        gemv(L.q, d.xn, d.big, NH * 2 * HD, H, n, NH * 2 * HD, 0);
        gemv(L.k, d.xn, d.kb, NKV * HD, H, n, NKV * HD, 0);
        gemv(L.v, d.xn, d.vb, NKV * HD, H, n, NKV * HD, 0);
        // q/k norm, RoPE, KV cache, attention, gating — done token by token on host with kg:: primitives
        for (int t = 0; t < n; ++t) {
            int pos = p0 + t;
            // q norm
            CK(baloon::kg::rms_norm_weighted(d.big + (size_t)t * NH * 2 * HD, L.qn, d.qo + (size_t)t * NH * HD, NH, HD, EPS));
            // k norm
            CK(baloon::kg::rms_norm_weighted(d.kb + (size_t)t * NKV * HD, L.kn, d.kb + (size_t)t * NKV * HD, NKV, HD, EPS));
            // RoPE on q (first ROT dims of each head)
            CK(cudaMemcpy(d.pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(baloon::kg::native_rope_apply(d.qo + (size_t)t * NH * HD, d.pos, 1, NH, HD, ROT, ROPE_THETA));
            // RoPE on k
            CK(baloon::kg::native_rope_apply(d.kb + (size_t)t * NKV * HD, d.pos, 1, NKV, HD, ROT, ROPE_THETA));
            // store k,v to cache
            CK(cudaMemcpy(L.Kc + (size_t)pos * NKV * HD, d.kb + (size_t)t * NKV * HD, (size_t)NKV * HD * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(L.Vc + (size_t)pos * NKV * HD, d.vb + (size_t)t * NKV * HD, (size_t)NKV * HD * 4, cudaMemcpyDeviceToDevice));
        }
        // naive attention on host (download q, K, V, compute, upload)
        for (int t = 0; t < n; ++t) {
            int pos = p0 + t;
            std::vector<float> q_h(NH * HD), attn_h(NH * HD);
            CK(cudaMemcpy(q_h.data(), d.qo + (size_t)t * NH * HD, NH * HD * 4, cudaMemcpyDeviceToHost));
            std::vector<float> Kall((size_t)(pos + 1) * NKV * HD), Vall((size_t)(pos + 1) * NKV * HD);
            CK(cudaMemcpy(Kall.data(), L.Kc, (size_t)(pos + 1) * NKV * HD * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Vall.data(), L.Vc, (size_t)(pos + 1) * NKV * HD * 4, cudaMemcpyDeviceToHost));
            // gate values from d.big
            std::vector<float> gate_h(NH * HD);
            CK(cudaMemcpy(gate_h.data(), d.big + (size_t)t * NH * 2 * HD + NH * HD, NH * HD * 4, cudaMemcpyDeviceToHost));
            for (int h = 0; h < NH; ++h) {
                int kvh = h / (NH / NKV);
                // compute scores
                std::vector<float> sc(pos + 1);
                for (int s = 0; s <= pos; ++s) {
                    float a = 0.f;
                    for (int dd = 0; dd < HD; ++dd) a += q_h[h * HD + dd] * Kall[s * NKV * HD + kvh * HD + dd];
                    sc[s] = a * 0.0625f; // 256^-0.5
                }
                float mx = -1e30f;
                for (int s = 0; s <= pos; ++s) mx = std::max(mx, sc[s]);
                float sm = 0.f;
                for (int s = 0; s <= pos; ++s) { sc[s] = expf(sc[s] - mx); sm += sc[s]; }
                for (int dd = 0; dd < HD; ++dd) {
                    float acc = 0.f;
                    for (int s = 0; s <= pos; ++s) acc += sc[s] * Vall[s * NKV * HD + kvh * HD + dd];
                    acc /= sm;
                    float g = gate_h[h * HD + dd];
                    attn_h[h * HD + dd] = acc / (1.f + expf(-g));
                }
            }
            CK(cudaMemcpy(d.attn_o + (size_t)t * NH * HD, attn_h.data(), NH * HD * 4, cudaMemcpyHostToDevice));
        }
        gemv(L.o, d.attn_o, d.x, H, NH * HD, n, H, 1);
    } else {
        // GDN: projections
        gemv(L.qkv, d.xn, d.big, QKV, H, n, QKV, 0);
        gemv(L.z, d.xn, d.big2, VALD, H, n, VALD, 0);
        gemv(L.a, d.xn, d.ab, LVH, H, n, LVH, 0);
        gemv(L.b, d.xn, d.bb, LVH, H, n, LVH, 0);
        // GDN: multi-token path using ported kernels from src/kernels/gpu/verify_window_kernels.cu
        // Step 1a: conv to SEPARATE buffer (in-place unsafe for T>1: later tokens read earlier tokens as history)
        { int r = baloon::vwin::gdn_conv_l2_multi(d.big, L.hist, L.conv, d.qkv_conv, n, QKV, LKH, LVH, EPS, (void*)0);
          if (r < 0) { fprintf(stderr, "gdn_conv_l2_multi err %d\n", r); exit(1); }
          CK(cudaGetLastError()); }
        // Step 1b: commit history from ORIGINAL d.big (before conv) — gdn_conv_commit_kernel (ported by u25c78c49e6)
        { int32_t nv = n; CK(cudaMemcpy(L.n_keep_dev, &nv, 4, cudaMemcpyHostToDevice));
          int r = baloon::vwin::gdn_conv_commit(d.big, L.hist, L.n_keep_dev, n, QKV, (void*)0);
          if (r < 0) { fprintf(stderr, "gdn_conv_commit err %d\n", r); exit(1); }
          CK(cudaGetLastError()); }
        // Step 1c: now replace d.big with the conv output for use as q,k,v
        CK(cudaMemcpy(d.big, d.qkv_conv, (size_t)n * QKV * 4, cudaMemcpyDeviceToDevice));
        // Step 2: L2 norm q,k heads (first 2*LKH*LD of each token)
        for (int t = 0; t < n; ++t)
            CK(baloon::kg::gdn_l2_norm(d.big + (size_t)t * QKV, 2 * LKH, LD, EPS));
        // Step 3: alpha/beta projections via C++ API (uses neg_exp_Alog = -exp(A_log) for correct decay)
        { int r = baloon::vwin::gdn_ab_multi(d.xn, L.wab_f32, L.dtb, L.neg_exp_Alog, d.ab, d.bb, n, H, LVH, (void*)0);
          if (r < 0) { fprintf(stderr, "gdn_ab_multi err %d\n", r); exit(1); }
          CK(cudaGetLastError()); }
        // Step 4: copy q,k,v from interleaved d.big [T][QKV] to separate [T][h][S] buffers
        for (int t = 0; t < n; ++t) {
            CK(cudaMemcpy(d.gdn_q + (size_t)t * LKH * LD, d.big + (size_t)t * QKV, LKH * LD * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d.gdn_k + (size_t)t * LKH * LD, d.big + (size_t)t * QKV + LKH * LD, LKH * LD * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d.gdn_v + (size_t)t * LVH * LD, d.big + (size_t)t * QKV + 2 * LKH * LD, LVH * LD * 4, cudaMemcpyDeviceToDevice));
        }
        // Step 5: state step + output norm via C++ API (gdn_conv_commit below launches gdn_conv_commit_kernel, ported)
        {
            const float gdn_scale = 0.08838834764831845f; // 128^-0.5
            int32_t n_val = n; CK(cudaMemcpy(L.n_keep_dev, &n_val, 4, cudaMemcpyHostToDevice));
            int r = baloon::vwin::gdn_step_norm_multi(L.S, d.gdn_q, d.gdn_k, d.gdn_v, d.ab, d.bb, L.gnorm, d.gdn_o, n, LKH, LVH, gdn_scale, EPS, L.n_keep_dev, 0, (void*)0);
            if (r < 0) { fprintf(stderr, "gdn_step_norm_multi err %d\n", r); exit(1); }
            CK(cudaGetLastError());
        }
        // Step 6: apply silu(z) gate on d.gdn_o element-wise
        {
            CK(baloon::kg::silu_inplace(d.big2, (long long)n * VALD));
            std::vector<float> go(n * VALD), gz(n * VALD);
            CK(cudaMemcpy(go.data(), d.gdn_o, (size_t)n * VALD * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gz.data(), d.big2, (size_t)n * VALD * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < (size_t)n * VALD; ++i) go[i] *= gz[i];
            CK(cudaMemcpy(d.gdn_o, go.data(), (size_t)n * VALD * 4, cudaMemcpyHostToDevice));
        }
        // Step 7: update conv history — gdn_conv_commit_kernel (ported by u25c78c49e6)
        {
            int32_t n_val = n; CK(cudaMemcpy(L.n_keep_dev, &n_val, 4, cudaMemcpyHostToDevice));
            baloon::vwin::gdn_conv_commit(d.big, L.hist, L.n_keep_dev, n, QKV, (void*)0);
            CK(cudaGetLastError());
        }
        gemv(L.outp, d.gdn_o, d.x, H, VALD, n, H, 1);
    }
    // post-attention layernorm
    CK(baloon::kg::rms_norm_weighted(d.x, L.post_ln, d.xn, n, H, EPS));
    // MoE router
    gemv(L.gate, d.xn, d.rl, NE, H, n, NE, 0);
    for (int t = 0; t < n; ++t) {
        CK(baloon::kg::router_top10(d.rl + (size_t)t * NE, 1, NE, TOPK, d.idx + (size_t)t * TOPK, d.wt + (size_t)t * TOPK));
    }
    // MoE expert gate_up and down — per token, per expert
    for (int t = 0; t < n; ++t) {
        std::vector<int32_t> ids_h(TOPK);
        CK(cudaMemcpy(ids_h.data(), d.idx + (size_t)t * TOPK, TOPK * 4, cudaMemcpyDeviceToHost));
        for (int kk = 0; kk < TOPK; ++kk) {
            int e = ids_h[kk];
            // gate_up: gu[e] is at offset e * 2 * MI * H in bf16 flat array
            {
            uint16_t* xnbf; dalloc(xnbf, H);
            CK(baloon::kg::f32_to_bf16_bulk(d.xn + (size_t)t * H, xnbf, H));
            CK(baloon::kg::bf16_gemv(xnbf, L.gu + (size_t)e * 2 * MI * H, d.eh + ((size_t)t * TOPK + kk) * MI, H, MI));
            CK(baloon::kg::bf16_gemv(xnbf, L.gu + (size_t)e * 2 * MI * H + (size_t)MI * H, d.shu, H, MI)); // temp for up
            // silu(gate) * up
            CK(baloon::kg::silu_inplace(d.eh + ((size_t)t * TOPK + kk) * MI, MI));
            // element-wise multiply: eh *= shu -- use a host copy for simplicity
            {
                std::vector<float> eh_h(MI), u_h(MI);
                CK(cudaMemcpy(eh_h.data(), d.eh + ((size_t)t * TOPK + kk) * MI, MI * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(u_h.data(), d.shu, MI * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < MI; ++i) eh_h[i] *= u_h[i];
                CK(cudaMemcpy(d.eh + ((size_t)t * TOPK + kk) * MI, eh_h.data(), MI * 4, cudaMemcpyHostToDevice));
            }
            // down projection
            uint16_t* ehbf; dalloc(ehbf, MI);
            CK(baloon::kg::f32_to_bf16_bulk(d.eh + ((size_t)t * TOPK + kk) * MI, ehbf, MI));
            CK(baloon::kg::bf16_gemv(ehbf, L.dn + (size_t)e * H * MI, d.ebuf + ((size_t)t * TOPK + kk) * H, MI, H));
            CK(cudaFree(ehbf));
            CK(cudaFree(xnbf));
            }
        }
    }
    // shared expert
    for (int t = 0; t < n; ++t) {
        size_t se_scratch_sz = baloon::kg::shared_expert_scratch_bytes(1, H, MI);
        void* scratch; CK(cudaMalloc(&scratch, se_scratch_sz));
        CK(baloon::kg::shared_expert(d.xn + (size_t)t * H, H, MI, L.sg, L.su, L.sd, L.seg, d.sho + (size_t)t * H, scratch, se_scratch_sz));
        CK(cudaFree(scratch));
    }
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
    }
    Dev& dl = g_D[gpu_of(NL - 1)];
    CK(cudaSetDevice(dl.id));
    if (logits) {
        CK(baloon::kg::rms_norm_weighted(dl.x + (size_t)(n - 1) * H, g_fnorm, dl.xn, 1, H, EPS));
        { uint16_t* xnbf; dalloc(xnbf, H); CK(baloon::kg::f32_to_bf16_bulk(dl.xn, xnbf, H)); CK(baloon::kg::bf16_gemv(xnbf, g_head, g_logits, H, VOC)); CK(cudaFree(xnbf)); }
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
        dalloc(d.kb, (size_t)NBM * NKV * HD); dalloc(d.vb, (size_t)NBM * NKV * HD); dalloc(d.ab, (size_t)NBM * LVH); dalloc(d.bb, (size_t)NBM * LVH);
        dalloc(d.gdn_o, (size_t)NBM * VALD); dalloc(d.qo, (size_t)NBM * NH * HD); dalloc(d.attn_o, (size_t)NBM * NH * HD);
        dalloc(d.rl, (size_t)NBM * NE); dalloc(d.wt, (size_t)NBM * TOPK); dalloc(d.idx, (size_t)NBM * TOPK);
        dalloc(d.eh, (size_t)NBM * TOPK * MI); dalloc(d.ebuf, (size_t)NBM * TOPK * H);
        dalloc(d.shg, (size_t)NBM * MI); dalloc(d.shu, (size_t)NBM * MI); dalloc(d.sho, (size_t)NBM * H); dalloc(d.sgate, (size_t)NBM);
        dalloc(d.tok, (size_t)NBM);
        dalloc(d.pos, 1);
        dalloc(d.qkv_conv, (size_t)NBM * QKV);
        dalloc(d.gdn_q, (size_t)NBM * LKH * LD);
        dalloc(d.gdn_k, (size_t)NBM * LKH * LD);
        dalloc(d.gdn_v, (size_t)NBM * LVH * LD);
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
            L.kn = up_f32(p + "self_attn.k_norm.weight", HD);
            dalloc(L.Kc, (size_t)g_maxctx * NKV * HD); dalloc(L.Vc, (size_t)g_maxctx * NKV * HD);
        } else {
            L.qkv = up_bf16(p + "linear_attn.in_proj_qkv.weight", {QKV, H});
            L.z = up_bf16(p + "linear_attn.in_proj_z.weight", {VALD, H});
            L.a = up_bf16(p + "linear_attn.in_proj_a.weight", {LVH, H});
            L.b = up_bf16(p + "linear_attn.in_proj_b.weight", {LVH, H});
            L.outp = up_bf16(p + "linear_attn.out_proj.weight", {H, VALD});
            L.conv = up_f32(p + "linear_attn.conv1d.weight", (size_t)QKV * 4);
            L.Alog = up_f32(p + "linear_attn.A_log", LVH);
            // neg_exp_Alog = -exp(A_log): decay = exp(-exp(A_log) * softplus(acc + dt))
            dalloc(L.neg_exp_Alog, LVH);
            {
                std::vector<float> alog_h(LVH), neg_exp_h(LVH);
                CK(cudaMemcpy(alog_h.data(), L.Alog, LVH * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < LVH; ++i) neg_exp_h[i] = -expf(alog_h[i]);
                CK(cudaMemcpy(L.neg_exp_Alog, neg_exp_h.data(), LVH * 4, cudaMemcpyHostToDevice));
            }
            L.dtb = up_f32(p + "linear_attn.dt_bias", LVH);
            L.gnorm = up_f32(p + "linear_attn.norm.weight", LD);
            dalloc(L.S, (size_t)LD * LVH * LD);
            dalloc(L.hist, (size_t)3 * QKV); CK(cudaMemset(L.hist, 0, 3 * QKV * 4));
            dalloc(L.n_keep_dev, 1); CK(cudaMemset(L.n_keep_dev, 0, 4));
            // wab_f32: concatenate in_proj_a and in_proj_b weights as f32 [2*LVH][H]
            {
                dalloc(L.wab_f32, (size_t)2 * LVH * H);
                const Tensor& ta = get(p + "linear_attn.in_proj_a.weight");
                const Tensor& tb = get(p + "linear_attn.in_proj_b.weight");
                std::vector<float> wab_h((size_t)2 * LVH * H);
                for (size_t i = 0; i < (size_t)LVH * H; ++i) {
                    uint16_t ba; memcpy(&ba, ta.p + 2*i, 2); uint32_t ua = (uint32_t)ba << 16; memcpy(&wab_h[i], &ua, 4);
                    uint16_t bb; memcpy(&bb, tb.p + 2*i, 2); uint32_t ub = (uint32_t)bb << 16; memcpy(&wab_h[LVH*H+i], &ub, 4);
                }
                CK(cudaMemcpy(L.wab_f32, wab_h.data(), (size_t)2 * LVH * H * 4, cudaMemcpyHostToDevice));
            }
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

    // invariant check
    {
        const std::vector<int> pr = make_prompt(24);
        std::vector<float> a, b;
        reset_state(); prefill(pr, NBM, a);
        reset_state(); prefill(pr, 1, b);
        const int ia = argmax_checked(a), ib = argmax_checked(b);
        if (ia < 0 || ib < 0) { fprintf(stderr, "selfcheck FAILED: non-finite logits\n"); return 4; }
        double num = 0, den = 0;
        for (int i = 0; i < VOC; ++i) { const double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        const double rel = std::sqrt(num / (den + 1e-30));
        fprintf(stderr, "selfcheck: chunked vs sequential prefill rel L2 = %.3e, argmax %d vs %d\n", rel, ia, ib);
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

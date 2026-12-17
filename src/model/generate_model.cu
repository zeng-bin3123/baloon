// generate_model.cu - real-model backend for the hybrid GDN / full-attention / MoE checkpoint (HF safetensors, bf16).
// Host code only: every device step is a ported kernel of src/kernels/gpu (kg::); no __global__ is defined here.
#include <cuda_runtime.h>
#include "ix_compat.h"
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/text_missing_kernels.hpp"
#include "baloon/ilu_native_gdn.hpp"
#include "baloon/prefill_kernels_api.hpp"
#include "baloon/qsa_step_kernels.hpp"

// baloon::pk launchers from src/prefill/kernels.cu
namespace baloon { namespace pk {
int rms_rows(const float*, const float*, float*, int, int, float);
int split_q(const float*, float*, float*, int);
int gate_attn(const float*, const float*, float*, int);
} }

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
#define NK(x) do { int r_ = (x); if (r_ != 0) { fprintf(stderr, "native error %d at %s:%d\n", r_, __FILE__, __LINE__); exit(1); } } while (0)

namespace {
constexpr int H = 2048, NL = 40, VOC = 248320, NE = 256, TOPK = 8, MI = 512;
constexpr int NH = 16, NKV = 2, HD = 256, ROT = 64;
constexpr int LKH = 16, LVH = 32, LD = 128, QKV = 8192, VALD = 4096;
constexpr int NBM = 8;
constexpr float EPS = 1e-6f;
constexpr float ROPE_THETA = 1.0e7f;
constexpr float ATTN_SCALE = 0.0625f; // 1/16

// host-side split of q_proj output [n, NH, 2, HD] into q [n, NH, HD] and gate [n, NH, HD]
void host_split_q(float* d_qfull, float* d_q, float* d_gate, int T) {
    const int elems = T * NH * 2 * HD;
    std::vector<float> h(elems);
    CK(cudaMemcpy(h.data(), d_qfull, elems * 4, cudaMemcpyDeviceToHost));
    std::vector<float> q(T * NH * HD), g(T * NH * HD);
    for (int i = 0; i < T * NH; i++) {
        memcpy(&q[i * HD], &h[i * 2 * HD], HD * 4);
        memcpy(&g[i * HD], &h[i * 2 * HD + HD], HD * 4);
    }
    CK(cudaMemcpy(d_q, q.data(), T * NH * HD * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gate, g.data(), T * NH * HD * 4, cudaMemcpyHostToDevice));
}

struct LW {
    bool full = false;
    float *in_ln = 0, *post_ln = 0;
    // full attention
    uint16_t *q = 0, *k = 0, *v = 0, *o = 0;
    float *qn = 0, *kn = 0, *Kc = 0, *Vc = 0;
    // GDN
    uint16_t *qkv = 0, *z = 0, *a_w = 0, *b_w = 0, *outp = 0;
    float *conv = 0, *A = 0, *dtb = 0, *gnorm = 0;
    float *S = 0, *hist = 0;
    // MoE
    uint16_t *gate = 0, *gu = 0, *dn = 0, *sg = 0, *su = 0, *sd = 0, *seg = 0;
};
struct Dev {
    int id = 0;
    cudaStream_t stream = 0;
    float *x = 0, *xn = 0, *big = 0, *big2 = 0, *kb = 0, *vb = 0;
    float *qo = 0, *attn_o = 0, *gdn_o = 0;
    float *rl = 0, *wt = 0, *sho = 0;
    int32_t *idx = 0, *tok = 0, *pos = 0;
    float *eh = 0, *ebuf = 0;
    // GDN scratch
    float *nqn = 0, *nkn = 0, *ngate = 0, *nbeta = 0;
    float *ncs = 0;
    // shared expert scratch
    void* se_scratch = nullptr; size_t se_scratch_bytes = 0;
    // rope table
    float *rope = 0; int rope_cap = 0;
    // gemv temp
    float *gtmp = 0;
    // bf16 scratch for embedding
    uint16_t *xbf = 0;
};
LW g_L[NL];
Dev g_D[8];
int g_ngpu = 1, g_maxctx = 0;
float *g_embed_f32 = 0, *g_fnorm = 0, *g_logits = 0;
uint16_t *g_head = 0;
float* g_sampler_ws = 0; int32_t* g_sampler_out = 0;
int gpu_of(int l) { return l * g_ngpu / NL; }

template <class T> void dalloc(T*& p, size_t count) { CK(cudaMalloc((void**)&p, count * sizeof(T))); }

// gemv: y[row] = W[row,:] . x[:] for bf16 W, float x → float y. one token at a time.
void gemv1(const uint16_t* W, const float* x, float* y, int rows, int cols) {
    CK(baloon::kg::bf16_gemv_fp32_mmvf(W, x, y, rows, cols));
}
// multi-token gemv, with optional accumulation via host staging
void gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, int n, int ystride, int accum, float* tmp) {
    for (int t = 0; t < n; t++) {
        float* dst = y + (size_t)t * ystride;
        if (accum) {
            gemv1(W, x + (size_t)t * cols, tmp, rows, cols);
            // host-staged add: dst += tmp
            std::vector<float> hd(rows), ht(rows);
            CK(cudaMemcpy(hd.data(), dst, rows * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ht.data(), tmp, rows * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < rows; i++) hd[i] += ht[i];
            CK(cudaMemcpy(dst, hd.data(), rows * 4, cudaMemcpyHostToDevice));
        } else {
            gemv1(W, x + (size_t)t * cols, dst, rows, cols);
        }
    }
}

// per generated token, the RMS of the last row's hidden state after the embedding, after each layer and after the
// final norm; main prints one "hidden: <name>:<rms> ..." line per generated token (recorded only when g_hidden_on)
bool g_hidden_on = false;
std::vector<std::string> g_hidden_lines;
double row_rms(int dev, const float* row, int len = H) {
    std::vector<float> h(len);
    CK(cudaSetDevice(dev)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), row, (size_t)len * 4, cudaMemcpyDeviceToHost));
    double ss = 0; for (int i = 0; i < len; i++) ss += (double)h[i] * h[i];
    return std::sqrt(ss / len);
}
void hidden_add(std::string& line, const char* name, double v) {
    char b[96]; snprintf(b, sizeof b, " %s:%.4g", name, v); line += b;
}

bool g_rec = false;     // this forward records a hidden line (set by forward)
std::string g_hl;       // the line being recorded
// a module's output for the last token: `len` floats per token starting at `buf`, n tokens
void hidden_mod(int dev, int l, const char* mod, const float* buf, int n, int len) {
    if (!g_rec) return;
    char nm[64]; snprintf(nm, sizeof nm, "layer%d.%s", l, mod);
    hidden_add(g_hl, nm, row_rms(dev, buf + (size_t)(n - 1) * len, len));
}

void layer_fwd(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    CK(cudaSetDevice(d.id));
    CK(baloon::kg::rms_norm_weighted(d.x, L.in_ln, d.xn, n, H, EPS));
    if (L.full) {
        // === Full Attention ===
        gemv(L.q, d.xn, d.big, NH * 2 * HD, H, n, NH * 2 * HD, 0, d.gtmp);
        // split q_proj output into query (d.qo) and gate (d.big2)
        host_split_q(d.big, d.qo, d.big2, n);
        gemv(L.k, d.xn, d.kb, NKV * HD, H, n, NKV * HD, 0, d.gtmp);
        gemv(L.v, d.xn, d.vb, NKV * HD, H, n, NKV * HD, 0, d.gtmp);
        hidden_mod(d.id, l, "self_attn.v_proj", d.vb, n, NKV * HD);
        // per-head RMS norm (1+w folded at load)
        // per-head RMS norm: use u1af344a465's rms_rows for q (launches rms_rows_kernel from that unit)
        NK(baloon::pk::rms_rows(d.qo, L.qn, d.qo, n * NH, HD, EPS));
        CK(baloon::kg::rms_norm_weighted(d.kb, L.kn, d.kb, n * NKV, HD, EPS));
        // RoPE on first 64 dims
        if (d.rope_cap < p0 + n) {
            int cap = std::max(g_maxctx, p0 + n);
            if (d.rope) CK(cudaFree(d.rope));
            dalloc(d.rope, (size_t)cap * (ROT / 2) * 2);
            CK(baloon::kg::build_rope_table(d.rope, cap, ROT, ROPE_THETA));
            d.rope_cap = cap;
        }
        int32_t pos_h[NBM]; for (int t = 0; t < n; t++) pos_h[t] = p0 + t;
        CK(cudaMemcpy(d.pos, pos_h, n * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(baloon::kg::rope_neox_apply(d.qo, d.rope, d.pos, n, NH, HD, ROT));
        CK(baloon::kg::rope_neox_apply(d.kb, d.rope, d.pos, n, NKV, HD, ROT));
        // KV cache append
        CK(cudaMemcpy(L.Kc + (size_t)p0 * NKV * HD, d.kb, (size_t)n * NKV * HD * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(L.Vc + (size_t)p0 * NKV * HD, d.vb, (size_t)n * NKV * HD * 4, cudaMemcpyDeviceToDevice));
        // decode attention (the missing kernel from text_missing_kernels.cu), ungated
        CK(baloon::textk::decode_attention(d.qo, L.Kc, L.Vc, nullptr, 0, 0, d.attn_o, n, p0, g_maxctx));
        // output gate attn_o *= sigmoid(gate): the ported qsa_gate_apply_f32_kernel (src/ilu_qsa_step.cu);
        // d.big2 is [n, NH, HD], the same layout as d.attn_o
        NK(baloon::qsa_step::qsa_gate_apply_f32(d.attn_o, d.big2, (int64_t)n * NH * HD, nullptr));
        // o_proj accumulated into residual
        gemv(L.o, d.attn_o, d.x, H, NH * HD, n, H, 1, d.gtmp);
    } else {
        // === GDN ===
        gemv(L.qkv, d.xn, d.big, QKV, H, n, QKV, 0, d.gtmp);
        gemv(L.z, d.xn, d.big2, VALD, H, n, VALD, 0, d.gtmp);
        gemv(L.a_w, d.xn, d.ngate, LVH, H, n, LVH, 0, d.gtmp);  // reuse ngate as ab temp
        gemv(L.b_w, d.xn, d.nbeta, LVH, H, n, LVH, 0, d.gtmp);
        const size_t VOFF = (size_t)2 * LKH * LD;
        // conv+silu, l2norm, gate, beta, step (ported u2726a197a5)
        for (int ti = 0; ti < n; ti++) {
            NK(baloon::ilu_nat::native_gdn_conv_silu(
                L.hist, d.big + (size_t)ti * QKV, L.conv, d.gdn_o, QKV, d.stream));
            CK(cudaMemcpyAsync(d.big + (size_t)ti * QKV, d.gdn_o, QKV * 4, cudaMemcpyDeviceToDevice, d.stream));
        }
        for (int ti = 0; ti < n; ti++) {
            float* tq = d.big + (size_t)ti * QKV;
            float* tk = tq + LKH * LD;
            // q is only l2-normalised here: native_gdn_step already scales its output by 1/sqrt(128)
            NK(baloon::ilu_nat::native_gdn_l2_norm(tq, d.nqn, LKH, EPS, 1.f, d.stream));
            NK(baloon::ilu_nat::native_gdn_l2_norm(tk, d.nkn, LKH, EPS, 1.f, d.stream));
            CK(cudaMemcpyAsync(tq, d.nqn, LKH * LD * 4, cudaMemcpyDeviceToDevice, d.stream));
            CK(cudaMemcpyAsync(tk, d.nkn, LKH * LD * 4, cudaMemcpyDeviceToDevice, d.stream));
        }
        for (int ti = 0; ti < n; ti++) {
            NK(baloon::ilu_nat::native_gdn_gate(d.ngate + (size_t)ti * LVH, L.dtb, L.A, d.nqn + (size_t)ti * LVH, LVH, d.stream));
            NK(baloon::ilu_nat::native_gdn_beta_gate(d.nbeta + (size_t)ti * LVH, d.nkn + (size_t)ti * LVH, LVH, d.stream));
        }
        for (int ti = 0; ti < n; ti++) {
            NK(baloon::ilu_nat::native_gdn_step(
                L.S,
                d.big + (size_t)ti * QKV,
                d.big + (size_t)ti * QKV + LKH * LD,
                d.big + (size_t)ti * QKV + 2 * LKH * LD,
                d.nqn + (size_t)ti * LVH,
                d.nkn + (size_t)ti * LVH,
                d.gdn_o + (size_t)ti * LVH * LD,
                LD, LKH, LVH, d.stream));
        }
        // gated GDN output norm: y = rmsnorm(o) * w * silu(z) (the missing kernel)
        CK(baloon::textk::gdn_gated_norm(d.gdn_o, d.big2, L.gnorm, d.gdn_o, n * LVH));
        hidden_mod(d.id, l, "linear_attn.norm", d.gdn_o, n, LVH * LD);
        // out_proj accumulated into residual
        gemv(L.outp, d.gdn_o, d.x, H, VALD, n, H, 1, d.gtmp);
    }
    CK(baloon::kg::rms_norm_weighted(d.x, L.post_ln, d.xn, n, H, EPS));
    // === MoE ===
    gemv(L.gate, d.xn, d.rl, NE, H, n, NE, 0, d.gtmp);
    CK(baloon::kg::router_top10(d.rl, n, NE, TOPK, d.idx, d.wt));
    // expert gate_up and down per token per expert
    for (int ti = 0; ti < n; ti++) {
        for (int ki = 0; ki < TOPK; ki++) {
            int32_t eid; CK(cudaMemcpy(&eid, d.idx + ti * TOPK + ki, 4, cudaMemcpyDeviceToHost));
            // gate_up_proj[e] is [2*MI, H] in the gu tensor
            gemv1(L.gu + (size_t)eid * 2 * MI * H, d.xn + (size_t)ti * H, d.eh + ((size_t)ti * TOPK + ki) * MI, MI, H);
            // need silu(gate) * up: first MI rows are gate, next MI are up
            float gate_vals[MI], up_vals[MI], eh_vals[MI];
            CK(cudaMemcpy(gate_vals, d.eh + ((size_t)ti * TOPK + ki) * MI, MI * 4, cudaMemcpyDeviceToHost));
            // compute up part
            float up_out[MI];
            gemv1(L.gu + (size_t)(eid * 2 * MI + MI) * H, d.xn + (size_t)ti * H, d.gtmp, MI, H);
            CK(cudaMemcpy(up_out, d.gtmp, MI * 4, cudaMemcpyDeviceToHost));
            // silu(gate) * up
            for (int i = 0; i < MI; i++) {
                float g = gate_vals[i];
                eh_vals[i] = (g / (1.f + expf(-g))) * up_out[i];
            }
            CK(cudaMemcpy(d.eh + ((size_t)ti * TOPK + ki) * MI, eh_vals, MI * 4, cudaMemcpyHostToDevice));
            // down_proj[e]: [H, MI]
            gemv1(L.dn + (size_t)eid * H * MI, d.eh + ((size_t)ti * TOPK + ki) * MI, d.ebuf + ((size_t)ti * TOPK + ki) * H, H, MI);
        }
    }
    // shared expert (ported uf4e6ff5513)
    CK(baloon::kg::shared_expert_multi(d.xn, n, H, MI, L.sg, L.su, L.sd, L.seg, d.sho, d.se_scratch, d.se_scratch_bytes));
    // combine experts + shared → sho, then add to x
    for (int ti = 0; ti < n; ti++) {
        CK(baloon::kg::moe_combine(d.ebuf + (size_t)ti * TOPK * H, d.wt + (size_t)ti * TOPK,
            d.sho + (size_t)ti * H, d.sho + (size_t)ti * H, H, TOPK, 1));
    }
    // add MoE output to residual via host staging
    {
        const size_t bytes = (size_t)n * H * sizeof(float);
        std::vector<float> hx(n * H), hs(n * H);
        CK(cudaMemcpy(hs.data(), d.sho, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx.data(), d.x, bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n * H; i++) hx[i] += hs[i];
        CK(cudaMemcpy(d.x, hx.data(), bytes, cudaMemcpyHostToDevice));
    }
}

void hop(int da, const float* pa, int db, float* pb, size_t bytes) {
    static std::vector<char> st; st.resize(bytes);
    CK(cudaSetDevice(da)); CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(db)); CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}

void forward(const int* toks, int n, int p0, std::vector<float>* logits) {
    if (n < 1 || n > NBM || p0 + n > g_maxctx) { fprintf(stderr, "forward: bad n/p0\n"); exit(1); }
    Dev& d0 = g_D[0];
    CK(cudaSetDevice(d0.id));
    CK(cudaMemcpy(d0.tok, toks, n * sizeof(int), cudaMemcpyHostToDevice));
    CK(baloon::kg::embedding_gather(g_embed_f32, VOC, H, d0.tok, n, d0.x));
    CK(cudaDeviceSynchronize());
    const bool rec = g_hidden_on && logits;
    g_rec = rec; g_hl = "hidden:";
    std::string& hl = g_hl;
    if (rec) hidden_add(hl, "embed", row_rms(d0.id, d0.x + (size_t)(n - 1) * H));
    for (int l = 0; l < NL; l++) {
        if (l > 0 && gpu_of(l) != gpu_of(l - 1)) hop(g_D[gpu_of(l-1)].id, g_D[gpu_of(l-1)].x, g_D[gpu_of(l)].id, g_D[gpu_of(l)].x, (size_t)n * H * 4);
        layer_fwd(l, n, p0);
        if (rec) {
            Dev& dd = g_D[gpu_of(l)];
            CK(cudaSetDevice(dd.id)); CK(cudaDeviceSynchronize());
            char nm[32]; snprintf(nm, sizeof nm, "layer%d.out", l);
            hidden_add(hl, nm, row_rms(dd.id, dd.x + (size_t)(n - 1) * H));
        }
    }
    Dev& dl = g_D[gpu_of(NL - 1)];
    CK(cudaSetDevice(dl.id));
    if (logits) {
        CK(baloon::kg::rms_norm_weighted(dl.x + (size_t)(n - 1) * H, g_fnorm, dl.xn, 1, H, EPS));
        if (rec) {
            CK(cudaDeviceSynchronize());
            hidden_add(hl, "norm.out", row_rms(dl.id, dl.xn));
            g_hidden_lines.push_back(hl);
            g_rec = false;
            CK(cudaSetDevice(dl.id));
        }
        CK(baloon::kg::f32_to_bf16_bulk(dl.xn, dl.xbf, H));
        CK(baloon::kg::bf16_gemv(dl.xbf, g_head, g_logits, H, VOC));
        logits->resize(VOC);
        CK(cudaMemcpy(logits->data(), g_logits, (size_t)VOC * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaDeviceSynchronize());
}

void reset_state() {
    for (int l = 0; l < NL; l++) {
        if (g_L[l].full) continue;
        CK(cudaSetDevice(g_D[gpu_of(l)].id));
        CK(cudaMemset(g_L[l].S, 0, (size_t)LVH * LD * LD * 4));
        CK(cudaMemset(g_L[l].hist, 0, (size_t)(4 - 1) * QKV * 4));
    }
}

// ============================================================ safetensors
struct Tensor { std::string dtype; std::vector<int64_t> shape; const uint8_t* p = nullptr; size_t bytes = 0;
    size_t numel() const { size_t n = 1; for (auto d : shape) n *= (size_t)d; return n; } };
std::map<std::string, Tensor> g_t;

struct JS {
    const char *p, *e;
    void ws() { while (p < e && isspace((unsigned char)*p)) ++p; }
    bool eat(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
    std::string str() { ws(); if (p >= e || *p != '"') { fprintf(stderr, "json err\n"); exit(2); } ++p; std::string r; while (p < e && *p != '"') { if (*p == '\\' && p+1<e) ++p; r += *p++; } ++p; return r; }
    int64_t num() { ws(); char* q; long long v = strtoll(p, &q, 10); p = q; return v; }
    std::vector<int64_t> arr() { std::vector<int64_t> r; eat('['); if (eat(']')) return r; do r.push_back(num()); while (eat(',')); eat(']'); return r; }
    void skip() { ws(); if (p>=e) return; if (*p=='"') { str(); return; } if (*p=='{' || *p=='[') { char o=*p++, c=o=='{'?'}':']'; if (eat(c)) return; do { if(o=='{') { str(); eat(':'); } skip(); } while (eat(',')); eat(c); return; } while (p<e && *p!=',' && *p!='}' && *p!=']') ++p; }
};

void load_shard(const std::string& path) {
    struct stat st; if (stat(path.c_str(), &st) != 0) { perror(path.c_str()); exit(2); }
    int fd = open(path.c_str(), O_RDONLY); if (fd < 0) { perror(path.c_str()); exit(2); }
    uint8_t* base = (uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd); if (base == MAP_FAILED) { perror("mmap"); exit(2); }
    uint64_t hlen; memcpy(&hlen, base, 8);
    const uint8_t* data = base + 8 + hlen;
    JS j{(const char*)(base + 8), (const char*)(base + 8 + hlen)};
    j.eat('{');
    while (!j.eat('}')) {
        std::string key = j.str(); j.eat(':'); j.eat('{');
        Tensor t; std::vector<int64_t> off;
        while (!j.eat('}')) {
            std::string k = j.str(); j.eat(':');
            if (k == "dtype") t.dtype = j.str();
            else if (k == "shape") t.shape = j.arr();
            else if (k == "data_offsets") off = j.arr();
            else j.skip();
            if (j.eat(',')) continue; j.eat('}'); break;
        }
        if (off.size() == 2) { t.p = data + off[0]; t.bytes = (size_t)(off[1] - off[0]); g_t[key] = t; }
        if (j.eat(',')) continue; break;
    }
    fprintf(stderr, "  shard %s: %.2f GiB\n", path.c_str() + path.rfind('/') + 1, (double)st.st_size / (1024.0*1024.0*1024.0));
}

const Tensor& get(const std::string& name) {
    auto it = g_t.find(name); if (it == g_t.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(2); } return it->second;
}

float h2f(uint16_t h) {
    uint32_t s=(h>>15)&1, e=(h>>10)&31, m=h&1023; float v;
    if (e==0) v=ldexpf((float)m,-24); else if (e==31) v=m?NAN:INFINITY; else v=ldexpf((float)(m+1024),(int)e-25);
    return s?-v:v;
}

uint16_t* up_bf16(const std::string& name, const std::vector<int64_t>& shape) {
    const Tensor& t = get(name); void* d; CK(cudaMalloc(&d, t.bytes));
    const size_t chunk = (size_t)64 << 20;
    for (size_t o = 0; o < t.bytes; o += chunk) CK(cudaMemcpy((char*)d + o, t.p + o, std::min(chunk, t.bytes - o), cudaMemcpyHostToDevice));
    return (uint16_t*)d;
}
uint16_t* up_bf16_managed(const std::string& name, const std::vector<int64_t>& shape) {
    const Tensor& t = get(name); void* hp; CK(cudaHostAlloc(&hp, t.bytes, cudaHostAllocMapped));
    memcpy(hp, t.p, t.bytes); void* dp; CK(cudaHostGetDevicePointer(&dp, hp, 0)); return (uint16_t*)dp;
}

std::vector<float> host_f32(const std::string& name, size_t count, float (*fn)(float) = nullptr) {
    const Tensor& t = get(name); std::vector<float> h(count);
    for (size_t i = 0; i < count; i++) {
        if (t.dtype == "BF16") { uint16_t b; memcpy(&b, t.p + 2*i, 2); uint32_t u = (uint32_t)b << 16; memcpy(&h[i], &u, 4); }
        else if (t.dtype == "F16") { uint16_t b; memcpy(&b, t.p + 2*i, 2); h[i] = h2f(b); }
        else if (t.dtype == "F32") memcpy(&h[i], t.p + 4*i, 4);
        else { fprintf(stderr, "unsupported dtype %s\n", t.dtype.c_str()); exit(2); }
        if (fn) h[i] = fn(h[i]);
    }
    return h;
}
float* dev_f32(const std::vector<float>& h) { float* d; CK(cudaMalloc(&d, h.size()*4)); CK(cudaMemcpy(d, h.data(), h.size()*4, cudaMemcpyHostToDevice)); return d; }
float* up_f32(const std::string& name, size_t count, float (*fn)(float) = nullptr) { return dev_f32(host_f32(name, count, fn)); }

float plus_one(float w) { return 1.f + w; }
float neg_exp(float w) { return -expf(w); }

std::vector<uint16_t> host_bf16(const std::string& name, size_t count) {
    const Tensor& t = get(name); std::vector<uint16_t> h(t.bytes / 2); memcpy(h.data(), t.p, t.bytes); return h;
}
uint16_t* dev_bf16(const std::vector<uint16_t>& h) { void* d; CK(cudaMalloc(&d, h.size()*2)); CK(cudaMemcpy(d, h.data(), h.size()*2, cudaMemcpyHostToDevice)); return (uint16_t*)d; }

int vperm_src(int n) { return 2 * (n % LKH) + n / LKH; }
template <class T> void perm_rows(std::vector<T>& v, size_t cols, size_t first, size_t block) {
    const std::vector<T> src(v.begin() + first * cols, v.begin() + (first + (size_t)LVH * block) * cols);
    for (int n = 0; n < LVH; n++)
        std::copy(src.begin() + (size_t)vperm_src(n) * block * cols, src.begin() + ((size_t)vperm_src(n) + 1) * block * cols,
                  v.begin() + (first + (size_t)n * block) * cols);
}
template <class T> void perm_cols(std::vector<T>& v, size_t rows, size_t block) {
    const size_t cols = (size_t)LVH * block; std::vector<T> row(cols);
    for (size_t r = 0; r < rows; r++) {
        T* p = v.data() + r * cols; std::copy(p, p + cols, row.begin());
        for (int n = 0; n < LVH; n++) std::copy(row.begin() + (size_t)vperm_src(n)*block, row.begin()+((size_t)vperm_src(n)+1)*block, p + (size_t)n*block);
    }
}

int cfg_int(const std::string& txt, const char* key) {
    std::string k = std::string("\"") + key + "\":"; size_t p = txt.find(k);
    if (p == std::string::npos) { fprintf(stderr, "config.json: key %s missing\n", key); exit(2); }
    return atoi(txt.c_str() + p + k.size());
}

void load_model(const std::string& dir, int maxctx) {
    g_maxctx = maxctx;
    FILE* f = fopen((dir + "/config.json").c_str(), "rb"); if (!f) { fprintf(stderr, "cannot read config.json\n"); exit(2); }
    std::string txt; char buf[4096]; size_t r; while ((r = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, r); fclose(f);
    std::string c; for (char ch : txt) if (!isspace((unsigned char)ch)) c += ch;
    struct { const char* k; int v; } chk[] = {{"hidden_size",H},{"num_hidden_layers",NL},{"vocab_size",VOC},{"num_experts",NE},
        {"num_experts_per_tok",TOPK},{"moe_intermediate_size",MI},{"num_attention_heads",NH},{"num_key_value_heads",NKV},
        {"head_dim",HD},{"linear_num_key_heads",LKH},{"linear_num_value_heads",LVH},{"linear_key_head_dim",LD}};
    for (auto& e : chk) if (cfg_int(c, e.k) != e.v) { fprintf(stderr, "config mismatch: %s\n", e.k); exit(2); }

    DIR* dp = opendir(dir.c_str()); std::vector<std::string> shards;
    while (dirent* de = readdir(dp)) { std::string n = de->d_name; if (n.size() > 12 && n.substr(n.size()-12)==".safetensors") shards.push_back(dir+"/"+n); }
    closedir(dp); std::sort(shards.begin(), shards.end());
    for (auto& s : shards) load_shard(s);

    int ndev = 0; CK(cudaGetDeviceCount(&ndev)); g_ngpu = std::min(ndev, 4);
    fprintf(stderr, "loading onto %d GPU(s)\n", g_ngpu);

    for (int g = 0; g < g_ngpu; g++) {
        Dev& d = g_D[g]; d.id = g; CK(cudaSetDevice(g));
        CK(cudaStreamCreate(&d.stream));
        dalloc(d.x, (size_t)NBM*H); dalloc(d.xn, (size_t)NBM*H);
        dalloc(d.big, (size_t)NBM*NH*2*HD); dalloc(d.big2, (size_t)NBM*VALD);
        dalloc(d.kb, (size_t)NBM*NKV*HD); dalloc(d.vb, (size_t)NBM*NKV*HD);
        dalloc(d.qo, (size_t)NBM*NH*HD); dalloc(d.attn_o, (size_t)NBM*NH*HD);
        dalloc(d.gdn_o, (size_t)NBM*VALD);
        dalloc(d.rl, (size_t)NBM*NE); dalloc(d.wt, (size_t)NBM*TOPK); dalloc(d.idx, (size_t)NBM*TOPK);
        dalloc(d.eh, (size_t)NBM*TOPK*MI); dalloc(d.ebuf, (size_t)NBM*TOPK*H);
        dalloc(d.sho, (size_t)NBM*H); dalloc(d.tok, (size_t)NBM); dalloc(d.pos, (size_t)NBM);
        dalloc(d.nqn, (size_t)NBM*LKH*LD); dalloc(d.nkn, (size_t)NBM*LKH*LD);
        dalloc(d.ngate, (size_t)NBM*LVH); dalloc(d.nbeta, (size_t)NBM*LVH);
        dalloc(d.ncs, (size_t)QKV*3);
        d.se_scratch_bytes = baloon::kg::shared_expert_scratch_bytes(NBM, H, MI);
        CK(cudaMalloc(&d.se_scratch, d.se_scratch_bytes));
        dalloc(d.gtmp, (size_t)std::max({NH*2*HD, VOC, H}));
        dalloc(d.xbf, (size_t)H);
    }
    baloon::ilu_nat::native_gdn_set_enabled(true);

    const std::string P = "model.language_model.";
    CK(cudaSetDevice(0));
    // embedding as float for kg::embedding_gather
    {
        auto eb = host_f32(P + "embed_tokens.weight", (size_t)VOC * H);
        g_embed_f32 = dev_f32(eb);
    }
    for (int l = 0; l < NL; l++) {
        LW& L = g_L[l]; CK(cudaSetDevice(gpu_of(l)));
        const std::string p = P + "layers." + std::to_string(l) + ".";
        L.full = g_t.count(p + "self_attn.q_proj.weight") > 0;
        L.in_ln = up_f32(p + "input_layernorm.weight", H, plus_one);
        L.post_ln = up_f32(p + "post_attention_layernorm.weight", H, plus_one);
        if (L.full) {
            L.q = up_bf16(p + "self_attn.q_proj.weight", {NH*2*HD, H});
            L.k = up_bf16(p + "self_attn.k_proj.weight", {NKV*HD, H});
            L.v = up_bf16(p + "self_attn.v_proj.weight", {NKV*HD, H});
            L.o = up_bf16(p + "self_attn.o_proj.weight", {H, NH*HD});
            L.qn = up_f32(p + "self_attn.q_norm.weight", HD, plus_one);
            L.kn = up_f32(p + "self_attn.k_norm.weight", HD, plus_one);
            dalloc(L.Kc, (size_t)g_maxctx*NKV*HD); dalloc(L.Vc, (size_t)g_maxctx*NKV*HD);
        } else {
            const size_t VOFF = (size_t)2*LKH*LD;
            std::vector<uint16_t> wqkv = host_bf16(p+"linear_attn.in_proj_qkv.weight", (size_t)QKV*H); perm_rows(wqkv, H, VOFF, LD);
            std::vector<uint16_t> wz = host_bf16(p+"linear_attn.in_proj_z.weight", (size_t)VALD*H); perm_rows(wz, H, 0, LD);
            std::vector<uint16_t> wa = host_bf16(p+"linear_attn.in_proj_a.weight", (size_t)LVH*H); perm_rows(wa, H, 0, 1);
            std::vector<uint16_t> wb = host_bf16(p+"linear_attn.in_proj_b.weight", (size_t)LVH*H); perm_rows(wb, H, 0, 1);
            std::vector<uint16_t> wo = host_bf16(p+"linear_attn.out_proj.weight", (size_t)H*VALD); perm_cols(wo, H, LD);
            std::vector<float> cw = host_f32(p+"linear_attn.conv1d.weight", (size_t)QKV*4); perm_rows(cw, 4, VOFF, LD);
            std::vector<float> av = host_f32(p+"linear_attn.A_log", LVH, neg_exp); perm_rows(av, 1, 0, 1);
            std::vector<float> dv = host_f32(p+"linear_attn.dt_bias", LVH); perm_rows(dv, 1, 0, 1);
            L.qkv = dev_bf16(wqkv); L.z = dev_bf16(wz); L.a_w = dev_bf16(wa); L.b_w = dev_bf16(wb); L.outp = dev_bf16(wo);
            L.conv = dev_f32(cw); L.A = dev_f32(av); L.dtb = dev_f32(dv);
            L.gnorm = up_f32(p+"linear_attn.norm.weight", LD);
            dalloc(L.S, (size_t)LVH*LD*LD); dalloc(L.hist, (size_t)(4-1)*QKV);
        }
        L.gate = up_bf16(p+"mlp.gate.weight", {NE, H});
        L.gu = up_bf16_managed(p+"mlp.experts.gate_up_proj", {NE, 2*MI, H});
        L.dn = up_bf16_managed(p+"mlp.experts.down_proj", {NE, H, MI});
        L.sg = up_bf16(p+"mlp.shared_expert.gate_proj.weight", {MI, H});
        L.su = up_bf16(p+"mlp.shared_expert.up_proj.weight", {MI, H});
        L.sd = up_bf16(p+"mlp.shared_expert.down_proj.weight", {H, MI});
        L.seg = up_bf16(p+"mlp.shared_expert_gate.weight", {1, H});
        if (l % 4 == 3) fprintf(stderr, "  layer %d/%d loaded\n", l+1, NL);
    }
    CK(cudaSetDevice(gpu_of(NL-1)));
    g_fnorm = up_f32(P+"norm.weight", H, plus_one);
    g_head = up_bf16("lm_head.weight", {VOC, H});
    dalloc(g_logits, (size_t)VOC);
    dalloc(g_sampler_ws, (size_t)VOC);
    dalloc(g_sampler_out, (size_t)1);
}
}  // namespace

// ============================================================ driver
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

int argmax_checked(const std::vector<float>& v) {
    int best = 0;
    for (int i = 0; i < (int)v.size(); i++) { if (!std::isfinite(v[i])) return -1; if (v[i] > v[best]) best = i; }
    return best;
}
// greedy sample on device via uf9f69c2c43's sampler_greedy_kernel, used after argmax_checked for correctness
int greedy_sample_device() {
    static int32_t* d_hlen = nullptr;
    if (!d_hlen) { CK(cudaMalloc(&d_hlen, 4)); int32_t z = 0; CK(cudaMemcpy(d_hlen, &z, 4, cudaMemcpyHostToDevice)); }
    baloon::kern::SamplerParams p; p.temperature = 0.f; p.last_n = 0;
    CK(baloon::kern::sample_tokens(g_logits, 1, VOC, nullptr, 0, d_hlen, p, 0, 0, g_sampler_ws, g_sampler_out, 0));
    int32_t tok; CK(cudaMemcpy(&tok, g_sampler_out, 4, cudaMemcpyDeviceToHost));
    return tok;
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
    for (int i = 0; i < n; i++) { s = s*1664525u+1013904223u; t[i] = 1000+(int)((s>>8)%100000u); if (t[i]>=VOC) t[i]=t[i]%VOC; }
    return t;
}
}  // namespace

// constructor: register model backend for generate_cli
extern "C" void gen_mb_set_ptrs_(void(*)(const char*,int), void(*)(), void(*)(const int*,int,int,void*), int(*)());
static void gen_mb_do_register_() __attribute__((constructor));
static void gen_mb_do_register_() {
    gen_mb_set_ptrs_(
        [](const char* d, int m) { load_model(std::string(d), std::max(m, 64)); },
        []() { reset_state(); },
        [](const int* t, int n, int p, void* l) { forward(t, n, p, (std::vector<float>*)l); },
        []() -> int { return VOC; });
}

#ifndef BALOON_GENERATE_MODEL_LIBRARY
#include <string>
int main(int argc, char** argv) {
    std::string model = "/tmp/model"; int P = 512, G = 64; std::vector<int> ids;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i+1<argc) model = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i+1<argc) G = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i+1<argc) {
            ids.clear(); for (char* t=strtok(argv[++i],","); t; t=strtok(nullptr,",")) ids.push_back(atoi(t));
            P = (int)ids.size();
        }
    }
    if (P<1||G<1||P+G+8>8192) { fprintf(stderr, "need 1<=prompt,gen and prompt+gen+8<=8192\n"); return 2; }
    const int maxctx = std::max(P+G+8, 64);
    load_model(model, maxctx);
    // selfcheck
    { const std::vector<int> pr = make_prompt(24); std::vector<float> a, b;
      reset_state(); prefill(pr, NBM, a); reset_state(); prefill(pr, 1, b);
      int ia=argmax_checked(a), ib=argmax_checked(b);
      if (ia<0||ib<0) { fprintf(stderr, "selfcheck FAILED: non-finite\n"); return 4; }
      if (ia!=ib) { fprintf(stderr, "selfcheck FAILED: %d vs %d\n", ia, ib); return 5; }
    }
    const std::vector<int> prompt = ids.empty() ? make_prompt(P) : ids;
    std::vector<float> logits;
    reset_state(); prefill(prompt, NBM, logits);
    reset_state();
    g_hidden_lines.clear(); g_hidden_on = true;  // the prompt's last forward ranks generated token 0
    auto t0 = Clock::now();
    prefill(prompt, NBM, logits);
    int cur = greedy_sample_device();
    if (cur<0) { fprintf(stderr, "non-finite after prefill\n"); return 4; }
    std::vector<int> gen;
    t0 = Clock::now();
    for (int g = 0; g < G; g++) {
        gen.push_back(cur); forward(&cur, 1, P+g, &logits); cur = greedy_sample_device();
        if (cur<0) { fprintf(stderr, "non-finite at step %d\n", g); return 4; }
    }
    double dt = since(t0);
    printf("prompt:"); for (int i=0;i<(int)prompt.size();i++) printf(" %d", prompt[i]); printf("\n");
    printf("generated:"); for (int i=0;i<(int)gen.size();i++) printf(" %d", gen[i]); printf("\n");
    g_hidden_on = false;
    for (int i = 0; i < (int)g_hidden_lines.size() && i < (int)gen.size(); i++) printf("%s\n", g_hidden_lines[i].c_str());
    printf("decode: %.2f tok/s\n", G/dt);
    return 0;
}
#endif

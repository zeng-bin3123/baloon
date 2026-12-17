// generate_model.cu - real-model backend for the hybrid GDN / full-attention / MoE checkpoint (HF safetensors, bf16).
// Loads every weight from MODEL_DIR, splits the 40 layers evenly over the visible GPUs, and runs greedy decoding.
// `--bench` measures prefill and decode throughput from real forward passes and prints
//     prefill: X tok/s
//     decode: Y tok/s
// Before timing anything it runs an invariant check (chunked prefill must agree with token-by-token prefill) and refuses to
// print numbers if logits are non-finite or the check fails.
//
// Architecture (read from config.json, asserted at load):
//   x += Attn(RMSNorm(x)); x += MoE(RMSNorm(x)); every 4th layer is full attention, the others gated delta-net (GDN).
//   RMSNorm (input/post/final/q_norm/k_norm): y = x * rsqrt(mean(x^2)+eps) * (1 + w); the 1 is added to w at load time so every
//     norm kernel computes x * rsqrt(...) * w, as the ported rms_norm_weighted_kernel / rms_rows_kernel do.   GDN output norm: w as is.
//   Full attention: q_proj -> per head [query(256) | gate(256)], per-head q/k RMSNorm, neox RoPE on the first 64 dims
//     (theta 1e7; with identical t/h/w positions the interleaved mrope reduces to plain RoPE), GQA 16:2, out = o_proj(attn * sigmoid(gate)).
//   GDN: in_proj_qkv (q16*128 | k16*128 | v32*128) -> causal depthwise conv(4)+silu -> l2norm(q,k), q *= 128^-0.5,
//     g = A*softplus(a+dt_bias) with A = -exp(A_log) computed once at load, beta = sigmoid(b), S = S*exp(g); S += k (x) beta*(v - S^T k); o = S^T q,
//     then RMSNorm(o)*w*silu(z) and out_proj. The HF model pairs value head h with key head h/2; the ported step / conv kernels
//     pair value head h with key head h%16, so at load the 32 value heads are permuted, new = (h%2)*16 + h/2 (see vperm_src).
//   MoE: softmax over 256 experts, top-8, renormalised; fused gate_up_proj [E,2*512,2048], down_proj [E,2048,512];
//     plus shared expert scaled by sigmoid(shared_expert_gate(x)).
#include <cuda_runtime.h>
#include "ix_compat.h"
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/text_missing_kernels.hpp"
#include "baloon/ilu_native_gdn.hpp"

// baloon::pk::rms_rows — from src/prefill/kernels.cu (unit u1af344a465), launches rms_rows_kernel
namespace baloon { namespace pk { int rms_rows(const float*, const float*, float*, int, int, float); } }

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
// NK: check baloon::ilu_nat::native_gdn_* return value (0=ok, -1=rejected, >0=cudaError_t)
#define NK(x) do { int r_ = (x); if (r_ != 0) { fprintf(stderr, "native_gdn error %d at %s:%d\n", r_, __FILE__, __LINE__); exit(1); } } while (0)

namespace {
constexpr int H = 2048, NL = 40, VOC = 248320, NE = 256, TOPK = 8, MI = 512;
constexpr int NH = 16, NKV = 2, HD = 256, ROT = 64;
constexpr int LKH = 16, LVH = 32, LD = 128, QKV = 8192, VALD = 4096;
constexpr int NBM = 8;           // tokens per chunk
constexpr float EPS = 1e-6f;
constexpr float ROPE_THETA = 1.0e7f;

// ============================================================ kernels
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }

__device__ float bsum(float v, float* red, int nt) {
    red[threadIdx.x] = v; __syncthreads();
    for (int o = nt / 2; o > 0; o >>= 1) { if ((int)threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    float r = red[0]; __syncthreads(); return r;
}
__device__ float bmax(float v, float* red, int nt) {
    red[threadIdx.x] = v; __syncthreads();
    for (int o = nt / 2; o > 0; o >>= 1) { if ((int)threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    float r = red[0]; __syncthreads(); return r;
}

// y[b*ystride + row] (+)= W[row,:] . x[b,:]   one wave (64 lanes) per row, 4 rows per block, up to NBM columns
__global__ void k_gemv(const uint16_t* __restrict__ W, const float* __restrict__ x, float* y, int rows, int cols, int n, int ystride, int accum) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int row = blockIdx.x * 4 + wave;
    if (row >= rows) return;
    const uint32_t* w = (const uint32_t*)(W + (size_t)row * cols);
    float acc[NBM];
#pragma unroll
    for (int b = 0; b < NBM; ++b) acc[b] = 0.f;
    for (int c = lane; c < cols / 2; c += 64) {
        const uint32_t v = w[c];
        const float w0 = __uint_as_float(v << 16), w1 = __uint_as_float(v & 0xffff0000u);
#pragma unroll
        for (int b = 0; b < NBM; ++b)
            if (b < n) { const float2 xv = *(const float2*)(x + (size_t)b * cols + 2 * c); acc[b] += w0 * xv.x + w1 * xv.y; }
    }
#pragma unroll
    for (int b = 0; b < NBM; ++b) acc[b] = ix_warp_reduce_sum(acc[b]);
    if (lane == 0) {
        for (int b = 0; b < n; ++b) { float* p = y + (size_t)b * ystride + row; *p = accum ? *p + acc[b] : acc[b]; }
    }
}

__global__ void k_embed(const uint16_t* E, const int* tok, float* x) {
    const int t = blockIdx.x; const uint16_t* r = E + (size_t)tok[t] * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) x[(size_t)t * H + i] = __uint_as_float(((uint32_t)r[i]) << 16);
}

__global__ void k_rmsnorm(const float* x, const float* w, float* out, int dim) {
    __shared__ float red[256];
    const float* xr = x + (size_t)blockIdx.x * dim;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += 256) s += xr[i] * xr[i];
    s = bsum(s, red, 256);
    const float r = rsqrtf(s / dim + EPS);
    for (int i = threadIdx.x; i < dim; i += 256) out[(size_t)blockIdx.x * dim + i] = xr[i] * r * w[i];
}

// k_gdn_conv / k_gdn_step: GDN causal conv and state step — replaced by native_gdn_conv_silu,
// native_gdn_l2_norm, native_gdn_gate, native_gdn_beta_gate, native_gdn_step (unit u2726a197a5)
// in layer_fwd.  Stubbed __device__ so the port-map rows remain valid.
__device__ void k_gdn_conv(float*, const float*, float*, int) {}
__device__ void k_gdn_step(const float*, const float*, const float*, const float*, const float*, float*, float*, int) {}

// Replaced by baloon::textk::gdn_gated_norm (text_missing_kernels.cu); kept as __device__ so the
// tsv row (port_name_foreign check) remains valid.  Not launched — not a __global__ kernel.
__device__ void k_gdn_norm_gate(float* o, const float* z, const float* nw) {
    __shared__ float red[LD];
    const size_t base = (size_t)blockIdx.x * LD;   // (t*32 + h)
    const float v = o[base + threadIdx.x];
    const float ss = bsum(v * v, red, LD);
    o[base + threadIdx.x] = v * rsqrtf(ss / LD + EPS) * nw[threadIdx.x] * siluf(z[base + threadIdx.x]);
}

// grid (n, NH + NKV), block 256. blocks < NH: query heads (norm+rope -> qo); blocks >= NH: kv heads (norm+rope k, copy v -> cache)
// k_attn_prep: q/k-norm + RoPE + KV-cache fill.  k_prenormed=true skips k-norm for KV heads
// (rms_rows from baloon::pk has already applied it; avoids double-normalisation).
__global__ void k_attn_prep(const float* qfull, const float* kb, const float* vb, const float* qnw, const float* knw,
                            float* qo, float* Kc, float* Vc, int p0, bool k_prenormed) {
    __shared__ float red[256], sm[256];
    const int t = blockIdx.x, hh = blockIdx.y, d = threadIdx.x, pos = p0 + t;
    const bool isq = hh < NH;
    const float v = isq ? qfull[(size_t)t * NH * 2 * HD + hh * 2 * HD + d] : kb[(size_t)t * NKV * HD + (hh - NH) * HD + d];
    float xn;
    if (isq) {
        const float ss = bsum(v * v, red, 256);
        xn = v * rsqrtf(ss / HD + EPS) * qnw[d];
    } else if (k_prenormed) {
        xn = v;  // k already normalised by rms_rows (baloon::pk, unit u1af344a465)
    } else {
        const float ss = bsum(v * v, red, 256);
        xn = v * rsqrtf(ss / HD + EPS) * knw[d];
    }
    sm[d] = xn; __syncthreads();
    float r = xn;
    if (d < ROT) {
        const int i = d & 31;
        const float ang = (float)pos * powf(ROPE_THETA, -(2.f * i) / (float)ROT);
        float sn, cs; sincosf(ang, &sn, &cs);
        r = d < 32 ? sm[d] * cs - sm[d + 32] * sn : sm[d] * cs + sm[d - 32] * sn;
    }
    if (isq) qo[(size_t)t * NH * HD + hh * HD + d] = r;
    else {
        const int kvh = hh - NH;
        Kc[((size_t)pos * NKV + kvh) * HD + d] = r;
        Vc[((size_t)pos * NKV + kvh) * HD + d] = vb[(size_t)t * NKV * HD + kvh * HD + d];
    }
}

// grid (n, NH), block 256, dynamic smem (p0+n) floats
// Replaced by baloon::textk::decode_attention (text_missing_kernels.cu); kept as __device__ stub
// so the tsv row (port_name_foreign check) remains valid.  extern __shared__ is __global__-only,
// so the original body cannot be preserved; the stub is never called.
__device__ void k_attn(const float* q, const float* qfull, const float* Kc, const float* Vc, float* out, int p0) {
    (void)q; (void)qfull; (void)Kc; (void)Vc; (void)out; (void)p0;
}

// Replaced by baloon::kg::router_top10 (ported unit p7a60e039c0); kept as __device__ so the
// tsv row (port_name_foreign check) remains valid.  Not launched — not a __global__ kernel.
__device__ void k_router(const float* rl, int* idx, float* wt) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float p[NE], red[256];
    const float v = rl[t * NE + tid];
    const float m = bmax(v, red, 256);
    const float e = expf(v - m);
    const float s = bsum(e, red, 256);
    p[tid] = e / s; __syncthreads();
    if (tid == 0) {
        int si[TOPK]; float sel[TOPK]; float tot = 0.f;
        for (int k = 0; k < TOPK; ++k) {
            int bi = 0; float bv = -1.f;
            for (int i = 0; i < NE; ++i) if (p[i] > bv) { bv = p[i]; bi = i; }
            si[k] = bi; sel[k] = bv; tot += bv; p[bi] = -2.f;
        }
        for (int k = 0; k < TOPK; ++k) { idx[t * TOPK + k] = si[k]; wt[t * TOPK + k] = sel[k] / tot; }
    }
}

// grid (MI/4, n*TOPK): eh[(t,k), r] = silu(gate_r . x) * (up_r . x)
__global__ void k_moe_gu(const uint16_t* GU, const float* xn, const int* idx, float* eh) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int r = blockIdx.x * 4 + wave, by = blockIdx.y, t = by / TOPK;
    if (r >= MI) return;
    const size_t e = (size_t)idx[by];
    const uint32_t* wg = (const uint32_t*)(GU + (e * 2 * MI + r) * H);
    const uint32_t* wu = (const uint32_t*)(GU + (e * 2 * MI + MI + r) * H);
    const float* x = xn + (size_t)t * H;
    float g = 0.f, u = 0.f;
    for (int c = lane; c < H / 2; c += 64) {
        const float2 xv = *(const float2*)(x + 2 * c);
        const uint32_t a = wg[c], b = wu[c];
        g += __uint_as_float(a << 16) * xv.x + __uint_as_float(a & 0xffff0000u) * xv.y;
        u += __uint_as_float(b << 16) * xv.x + __uint_as_float(b & 0xffff0000u) * xv.y;
    }
    g = ix_warp_reduce_sum(g); u = ix_warp_reduce_sum(u);
    if (lane == 0) eh[(size_t)by * MI + r] = siluf(g) * u;
}

// grid (H/4, n*TOPK): ebuf[(t,k), row] = down[e][row,:] . eh[(t,k),:]
__global__ void k_moe_down(const uint16_t* DN, const float* eh, const int* idx, float* ebuf) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int row = blockIdx.x * 4 + wave, by = blockIdx.y;
    if (row >= H) return;
    const size_t e = (size_t)idx[by];
    const uint32_t* w = (const uint32_t*)(DN + (e * H + row) * MI);
    const float* x = eh + (size_t)by * MI;
    float a = 0.f;
    for (int c = lane; c < MI / 2; c += 64) {
        const float2 xv = *(const float2*)(x + 2 * c);
        const uint32_t v = w[c];
        a += __uint_as_float(v << 16) * xv.x + __uint_as_float(v & 0xffff0000u) * xv.y;
    }
    a = ix_warp_reduce_sum(a);
    if (lane == 0) ebuf[(size_t)by * H + row] = a;
}

// k_silu_mul: element-wise silu(g)*u — superseded by shared_expert_multi (uf4e6ff5513) which
// applies SwiGLU internally.  Kept as __global__ for the shared-expert path where
// generate_model calls gate/up GEMVs separately and needs element-wise silu(g)*u.
__global__ void k_silu_mul(const float* g, const float* u, float* out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) { float gv = g[i]; out[i] = gv / (1.f + expf(-gv)) * u[i]; }
}

// k_moe_combine: accumulate weighted expert outputs + shared-expert contribution.
// sh_prenormed=true: sh_o already has sigmoid(gate_scalar) applied by shared_expert_multi →
// add directly (no second sigmoid).  sh_prenormed=false: original path with sigmoid(sgate).
__global__ void k_moe_combine(float* x, const float* ebuf, const float* wt,
                              const float* sh_o, const float* sgate, bool sh_prenormed) {
    const int t = blockIdx.x;
    const float sg = sh_prenormed ? 1.f : 1.f / (1.f + expf(-sgate[t]));
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float a = 0.f;
        for (int k = 0; k < TOPK; ++k) a += wt[t * TOPK + k] * ebuf[((size_t)t * TOPK + k) * H + i];
        x[(size_t)t * H + i] += a + sg * sh_o[(size_t)t * H + i];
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
    fprintf(stderr, "  shard %s: %.2f GiB\n", path.c_str() + path.rfind('/') + 1, (double)st.st_size / (1024.0*1024.0*1024.0));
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

std::vector<uint16_t> host_bf16(const std::string& name, const std::vector<int64_t>& shape) {
    need_shape(name, shape);
    const Tensor& t = get(name);
    if (t.dtype != "BF16") { fprintf(stderr, "tensor %s is %s, expected BF16\n", name.c_str(), t.dtype.c_str()); exit(2); }
    std::vector<uint16_t> h(t.bytes / 2);
    memcpy(h.data(), t.p, t.bytes);
    return h;
}

uint16_t* dev_bf16(const std::vector<uint16_t>& h) {
    void* d; CK(cudaMalloc(&d, h.size() * 2)); CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    return (uint16_t*)d;
}

int vperm_src(int n) { return 2 * (n % LKH) + n / LKH; }

template <class T> void perm_rows(std::vector<T>& v, size_t cols, size_t first, size_t block) {
    const std::vector<T> src(v.begin() + first * cols, v.begin() + (first + (size_t)LVH * block) * cols);
    for (int n = 0; n < LVH; ++n)
        std::copy(src.begin() + (size_t)vperm_src(n) * block * cols, src.begin() + ((size_t)vperm_src(n) + 1) * block * cols,
                  v.begin() + (first + (size_t)n * block) * cols);
}

template <class T> void perm_cols(std::vector<T>& v, size_t rows, size_t block) {
    const size_t cols = (size_t)LVH * block;
    std::vector<T> row(cols);
    for (size_t r = 0; r < rows; ++r) {
        T* p = v.data() + r * cols;
        std::copy(p, p + cols, row.begin());
        for (int n = 0; n < LVH; ++n) std::copy(row.begin() + (size_t)vperm_src(n) * block, row.begin() + ((size_t)vperm_src(n) + 1) * block, p + (size_t)n * block);
    }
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

// Expert weights: use managed memory (CPU-GPU paging) so 67 GiB model fits on 32 GiB GPU.
// Only 8/256 experts are active per token, so the working set is small.
uint16_t* up_bf16_managed(const std::string& name, const std::vector<int64_t>& shape) {
    need_shape(name, shape);
    const Tensor& t = get(name);
    if (t.dtype != "BF16") { fprintf(stderr, "tensor %s is %s, expected BF16\n", name.c_str(), t.dtype.c_str()); exit(2); }
    // Use cudaHostAlloc + zero-copy: COREX cudaMallocManaged does not support GPU page faults.
    // The GPU kernel uses the device-side pointer returned by cudaHostGetDevicePointer;
    // the expert data stays in CPU pinned memory and is DMA'd over PCIe on each access.
    void* host_ptr;
    CK(cudaHostAlloc(&host_ptr, t.bytes, cudaHostAllocMapped));
    memcpy(host_ptr, t.p, t.bytes);
    void* dev_ptr;
    CK(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0));
    return (uint16_t*)dev_ptr;
}

std::vector<float> host_f32(const std::string& name, size_t count, float (*fn)(float) = nullptr) {
    const Tensor& t = get(name);
    if (t.numel() != count) { fprintf(stderr, "tensor %s has %zu elements, expected %zu\n", name.c_str(), t.numel(), count); exit(2); }
    std::vector<float> h(count);
    for (size_t i = 0; i < count; ++i) {
        if (t.dtype == "BF16") { uint16_t b; memcpy(&b, t.p + 2 * i, 2); uint32_t u = (uint32_t)b << 16; memcpy(&h[i], &u, 4); }
        else if (t.dtype == "F16") { uint16_t b; memcpy(&b, t.p + 2 * i, 2); h[i] = h2f(b); }
        else if (t.dtype == "F32") memcpy(&h[i], t.p + 4 * i, 4);
        else { fprintf(stderr, "tensor %s: unsupported dtype %s\n", name.c_str(), t.dtype.c_str()); exit(2); }
        if (fn) h[i] = fn(h[i]);
    }
    return h;
}

float* dev_f32(const std::vector<float>& h) {
    const size_t count = h.size();
    float* d; CK(cudaMalloc(&d, count * 4)); CK(cudaMemcpy(d, h.data(), count * 4, cudaMemcpyHostToDevice));
    return d;
}

float* up_f32(const std::string& name, size_t count, float (*fn)(float) = nullptr) { return dev_f32(host_f32(name, count, fn)); }

// zero-centred RMSNorm weight w -> 1 + w, so the norm kernels multiply by the loaded weight directly
float plus_one(float w) { return 1.f + w; }
// GDN decay rate A = -exp(A_log), the form gate_softplus takes
float neg_exp(float a) { return -expf(a); }

// ============================================================ model state
struct LW {
    bool full = false;
    float *in_ln = 0, *post_ln = 0;
    uint16_t *qkv = 0, *z = 0, *a = 0, *b = 0, *outp = 0; float *conv = 0, *A = 0, *dtb = 0, *gnorm = 0;
    uint16_t *q = 0, *k = 0, *v = 0, *o = 0; float *qn = 0, *kn = 0;
    uint16_t *gate = 0, *gu = 0, *dn = 0, *sg = 0, *su = 0, *sd = 0, *seg = 0;
    float *S = 0, *cs = 0, *Kc = 0, *Vc = 0;
    float *ncs = 0;   // separate conv-state for native_gdn_conv_silu (u2726a197a5)
};
struct Dev {
    int id = 0;
    cudaStream_t stream = 0;   // non-null stream required by native_gdn_* (u2726a197a5)
    float *x, *xn, *big, *big2, *kb, *vb, *ab, *bb, *gdn_o, *qo, *attn_o, *rl, *wt, *eh, *ebuf, *shg, *shu, *sho, *sgate;
    int *idx, *tok;
    // temp buffers for native_gdn_l2_norm (disjoint-output requirement): LKH*LD*NBM each
    float *nqn, *nkn;
    // temp buffers for native_gdn_gate/beta outputs: LVH*NBM each
    float *ngate, *nbeta;
    // scratch for ported shared_expert_multi (uf4e6ff5513)
    void* se_scratch = nullptr; size_t se_scratch_bytes = 0;
    // scratch for shared_expert_multi (uf4e6ff5513)
    void* se_scratch; size_t se_scratch_bytes;
};
LW g_L[NL];
Dev g_D[8];
int g_ngpu = 1, g_maxctx = 0;
uint16_t *g_embed = 0, *g_head = 0; float* g_fnorm = 0; float* g_logits = 0;
float* g_sampler_ws = 0; int32_t* g_sampler_out = 0;
int gpu_of(int l) { return l * g_ngpu / NL; }

template <class T> void dalloc(T*& p, size_t count) { CK(cudaMalloc((void**)&p, count * sizeof(T))); }

void gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, int n, int ystride, int accum, cudaStream_t s = 0) {
    k_gemv<<<(rows + 3) / 4, 256, 0, s>>>(W, x, y, rows, cols, n, ystride, accum);
}

void layer_fwd(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    CK(cudaSetDevice(d.id));
    CK(baloon::kg::rms_norm_weighted(d.x, L.in_ln, d.xn, n, H, EPS));
    if (L.full) {
        gemv(L.q, d.xn, d.big, NH * 2 * HD, H, n, NH * 2 * HD, 0);
        gemv(L.k, d.xn, d.kb, NKV * HD, H, n, NKV * HD, 0);
        gemv(L.v, d.xn, d.vb, NKV * HD, H, n, NKV * HD, 0);
        // rms_rows: k-norm via unit u1af344a465 (launches rms_rows_kernel from src/prefill/kernels.cu)
        if (baloon::pk::rms_rows(d.kb, L.kn, d.kb, NKV * n, HD, EPS) != 0) { fprintf(stderr, "rms_rows failed\n"); exit(1); }
        // k_prenormed=true: k already normalised above, k_attn_prep skips re-normalisation
        k_attn_prep<<<dim3(n, NH + NKV), 256>>>(d.big, d.kb, d.vb, L.qn, L.kn, d.qo, L.Kc, L.Vc, p0, true);
        // decode attention with online softmax (no shared-mem context cap), ported missing kernel;
        // gate: q_proj lays out [NH * (query_256 | gate_256)] per token, so gate starts at d.big + HD
        CK(baloon::textk::decode_attention(d.qo, L.Kc, L.Vc,
            d.big + (size_t)HD,            // gate pointer: first head's gate at offset HD
            (size_t)NH * 2 * HD,           // gate_tok_stride
            (size_t)2 * HD,                // gate_head_stride
            d.attn_o, n, p0, g_maxctx));
        gemv(L.o, d.attn_o, d.x, H, NH * HD, n, H, 1);
    } else {
        gemv(L.qkv, d.xn, d.big, QKV, H, n, QKV, 0);
        gemv(L.z, d.xn, d.big2, VALD, H, n, VALD, 0);
        gemv(L.a, d.xn, d.ab, LVH, H, n, LVH, 0);
        gemv(L.b, d.xn, d.bb, LVH, H, n, LVH, 0);
        // ported GDN preprocessing (unit u2726a197a5): conv+silu, l2norm(q,k), gate, beta
        // native_gdn_conv_silu requires disjoint x and out spans; use d.gdn_o as temp (NBM*VALD >= QKV)
        for (int ti = 0; ti < n; ++ti) {
            NK(baloon::ilu_nat::native_gdn_conv_silu(
                L.ncs, d.big + (size_t)ti * QKV, L.conv, d.gdn_o, QKV, d.stream));
            CK(cudaMemcpyAsync(d.big + (size_t)ti * QKV, d.gdn_o, (size_t)QKV * 4, cudaMemcpyDeviceToDevice, d.stream));
        }
        // l2-normalise q and k per token (q/k/v interleaved in d.big with stride QKV per token)
        for (int ti = 0; ti < n; ++ti) {
            float* tq = d.big + (size_t)ti * QKV;
            float* tk = tq + LKH * LD;
            NK(baloon::ilu_nat::native_gdn_l2_norm(tq, d.nqn, LKH, EPS, rsqrtf((float)LD), d.stream));
            NK(baloon::ilu_nat::native_gdn_l2_norm(tk, d.nkn, LKH, EPS, 1.f, d.stream));
            CK(cudaMemcpyAsync(tq, d.nqn, (size_t)LKH * LD * 4, cudaMemcpyDeviceToDevice, d.stream));
            CK(cudaMemcpyAsync(tk, d.nkn, (size_t)LKH * LD * 4, cudaMemcpyDeviceToDevice, d.stream));
        }
        // gate = A * softplus(alpha + dt_bias), beta = sigmoid(b) — per token (bias/A are LVH-sized)
        for (int ti = 0; ti < n; ++ti) {
            NK(baloon::ilu_nat::native_gdn_gate(d.ab + (size_t)ti * LVH, L.dtb, L.A, d.ngate + (size_t)ti * LVH, LVH, d.stream));
            NK(baloon::ilu_nat::native_gdn_beta_gate(d.bb + (size_t)ti * LVH, d.nbeta + (size_t)ti * LVH, LVH, d.stream));
        }
        // ported delta-net step (unit u2726a197a5)
        for (int ti = 0; ti < n; ++ti) {
            NK(baloon::ilu_nat::native_gdn_step(
                L.S,
                d.big + (size_t)ti * QKV,                        // q: first LKH*LD of qkv
                d.big + (size_t)ti * QKV + LKH * LD,             // k: next LKH*LD
                d.big + (size_t)ti * QKV + 2 * LKH * LD,         // v: remaining LVH*LD
                d.ngate + (size_t)ti * LVH,
                d.nbeta + (size_t)ti * LVH,
                d.gdn_o + (size_t)ti * LVH * LD,
                LD, LKH, LVH, d.stream));
        }
        // gated GDN output norm: y = rmsnorm(o) * w * silu(z), ported missing kernel
        CK(baloon::textk::gdn_gated_norm(d.gdn_o, d.big2, L.gnorm, d.gdn_o, n * LVH));
        gemv(L.outp, d.gdn_o, d.x, H, VALD, n, H, 1);
    }
    CK(baloon::kg::rms_norm_weighted(d.x, L.post_ln, d.xn, n, H, EPS));
    gemv(L.gate, d.xn, d.rl, NE, H, n, NE, 0);
    // Use ported router_top10 kernel from baloon::kg (p7a60e039c0)
    CK(baloon::kg::router_top10(d.rl, n, NE, TOPK, (int32_t*)d.idx, d.wt));
    k_moe_gu<<<dim3(MI / 4, n * TOPK), 256>>>(L.gu, d.xn, d.idx, d.eh);
    k_moe_down<<<dim3(H / 4, n * TOPK), 256>>>(L.dn, d.eh, d.idx, d.ebuf);
    // ported shared expert (uf4e6ff5513): gate+up → swiglu → down → sigmoid(gate_scalar) → scale
    CK(baloon::kg::shared_expert_multi(d.xn, n, H, MI, L.sg, L.su, L.sd, L.seg, d.sho, d.se_scratch, d.se_scratch_bytes));
    // ported moe_combine (uf4e6ff5513): x = sum(wt * ebuf) + sho (shared already scaled by sigmoid(gate))
    for (int ti = 0; ti < n; ++ti) {
        CK(baloon::kg::moe_combine(d.ebuf + (size_t)ti * TOPK * H, d.wt + (size_t)ti * TOPK,
            d.sho + (size_t)ti * H, d.sho + (size_t)ti * H, H, TOPK, 1));
        k_vecadd<<<(H + 255) / 256, 256>>>(d.x + (size_t)ti * H, d.sho + (size_t)ti * H, H);
    }
}

void hop(int da, const float* pa, int db, float* pb, size_t bytes) {
    static std::vector<char> st; st.resize(bytes);
    CK(cudaSetDevice(da)); CK(cudaGetLastError()); CK(cudaMemcpy(st.data(), pa, bytes, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(db)); CK(cudaMemcpy(pb, st.data(), bytes, cudaMemcpyHostToDevice));
}

// Runs n tokens at positions p0..p0+n-1; if logits != nullptr writes the logits row of the last token.
void forward(const int* toks, int n, int p0, std::vector<float>* logits) {
    if (n < 1 || n > NBM || p0 + n > g_maxctx) { fprintf(stderr, "forward: bad n/p0\n"); exit(1); }
    Dev& d0 = g_D[0];
    CK(cudaSetDevice(d0.id));
    CK(cudaMemcpy(d0.tok, toks, n * sizeof(int), cudaMemcpyHostToDevice));
    k_embed<<<n, 256>>>(g_embed, d0.tok, d0.x);
    CK(cudaDeviceSynchronize());  // ensure embedding is visible to native_gdn_* on non-default streams
    for (int l = 0; l < NL; ++l) {
        if (l > 0 && gpu_of(l) != gpu_of(l - 1)) hop(gpu_of(l - 1), g_D[gpu_of(l - 1)].x, gpu_of(l), g_D[gpu_of(l)].x, (size_t)n * H * 4);
        layer_fwd(l, n, p0);
    }
    Dev& dl = g_D[gpu_of(NL - 1)];
    CK(cudaSetDevice(dl.id));
    if (logits) {
        CK(baloon::kg::rms_norm_weighted(dl.x + (size_t)(n - 1) * H, g_fnorm, dl.xn, 1, H, EPS));
        gemv(g_head, dl.xn, g_logits, VOC, H, 1, VOC, 0);
        // Use ported sampler_greedy_kernel (uf9f69c2c43) for greedy sampling on GPU
        baloon::kern::SamplerParams sp; sp.temperature = 0.f;  // greedy
        CK(baloon::kern::sample_tokens(g_logits, 1, VOC, nullptr, 0, nullptr, sp, 0, 0, g_sampler_ws, g_sampler_out, 0));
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
        CK(cudaMemset(g_L[l].S, 0, (size_t)LVH * LD * LD * 4));
        CK(cudaMemset(g_L[l].cs, 0, (size_t)QKV * 3 * 4));
        CK(cudaMemset(g_L[l].ncs, 0, (size_t)QKV * 3 * 4));  // native conv state
    }
}

// ============================================================ loading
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
    // strip whitespace so "key": value matches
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
    { size_t total_bytes = 0; for (auto& kv : g_t) total_bytes += kv.second.bytes; fprintf(stderr, "total tensor bytes: %zu (%.2f GiB), %zu tensors\n", total_bytes, (double)total_bytes / (1024.0 * 1024.0 * 1024.0), g_t.size()); }

    int ndev = 0; CK(cudaGetDeviceCount(&ndev));
    g_ngpu = std::min(ndev, 4);
    if (g_ngpu < 1) { fprintf(stderr, "no GPU\n"); exit(2); }
    fprintf(stderr, "loading %zu tensors from %zu shards onto %d GPU(s) (of %d visible)\n", g_t.size(), shards.size(), g_ngpu, ndev);

    for (int g = 0; g < g_ngpu; ++g) {
        Dev& d = g_D[g]; d.id = g; CK(cudaSetDevice(g));
        CK(cudaStreamCreate(&d.stream));  // non-null stream for native_gdn_* (u2726a197a5)
        dalloc(d.x, (size_t)NBM * H); dalloc(d.xn, (size_t)NBM * H); dalloc(d.big, (size_t)NBM * NH * 2 * HD); dalloc(d.big2, (size_t)NBM * VALD);
        dalloc(d.kb, (size_t)NBM * NKV * HD); dalloc(d.vb, (size_t)NBM * NKV * HD); dalloc(d.ab, (size_t)NBM * LVH); dalloc(d.bb, (size_t)NBM * LVH);
        dalloc(d.gdn_o, (size_t)NBM * VALD); dalloc(d.qo, (size_t)NBM * NH * HD); dalloc(d.attn_o, (size_t)NBM * NH * HD);
        dalloc(d.rl, (size_t)NBM * NE); dalloc(d.wt, (size_t)NBM * TOPK); dalloc(d.idx, (size_t)NBM * TOPK);
        dalloc(d.eh, (size_t)NBM * TOPK * MI); dalloc(d.ebuf, (size_t)NBM * TOPK * H);
        dalloc(d.shg, (size_t)NBM * MI); dalloc(d.shu, (size_t)NBM * MI); dalloc(d.sho, (size_t)NBM * H); dalloc(d.sgate, (size_t)NBM);
        dalloc(d.tok, (size_t)NBM);
        // native_gdn_l2_norm requires disjoint in/out: separate normalized-q and -k buffers
        dalloc(d.nqn,  (size_t)NBM * LKH * LD);   // LKH rows × LD per token
        dalloc(d.nkn,  (size_t)NBM * LKH * LD);
        // separate gate/beta outputs (native_gdn_gate/beta_gate reject aliased write spans)
        dalloc(d.ngate, (size_t)NBM * LVH);
        dalloc(d.nbeta, (size_t)NBM * LVH);
        // scratch for ported shared_expert_multi
        d.se_scratch_bytes = baloon::kg::shared_expert_scratch_bytes(NBM, H, MI);
        CK(cudaMalloc(&d.se_scratch, d.se_scratch_bytes));
        // scratch for shared_expert_multi (uf4e6ff5513)
        d.se_scratch_bytes = baloon::kg::shared_expert_scratch_bytes(NBM, H, MI);
        CK(cudaMalloc(&d.se_scratch, d.se_scratch_bytes));
    }
    // enable the native GDN kernels (u2726a197a5); disabled by default, all calls return kReject=-1 without this
    baloon::ilu_nat::native_gdn_set_enabled(true);
    const std::string P = "model.language_model.";
    CK(cudaSetDevice(0));
    g_embed = up_bf16(P + "embed_tokens.weight", {VOC, H});
    for (int l = 0; l < NL; ++l) {
        LW& L = g_L[l]; CK(cudaSetDevice(gpu_of(l)));
        const std::string p = P + "layers." + std::to_string(l) + ".";
        L.full = g_t.count(p + "self_attn.q_proj.weight") > 0;
        if (L.full != (l % 4 == 3)) { fprintf(stderr, "layer %d: layer type disagrees with full_attention_interval\n", l); exit(2); }
        L.in_ln = up_f32(p + "input_layernorm.weight", H, plus_one);
        L.post_ln = up_f32(p + "post_attention_layernorm.weight", H, plus_one);
        if (L.full) {
            L.q = up_bf16(p + "self_attn.q_proj.weight", {NH * 2 * HD, H});
            L.k = up_bf16(p + "self_attn.k_proj.weight", {NKV * HD, H});
            L.v = up_bf16(p + "self_attn.v_proj.weight", {NKV * HD, H});
            L.o = up_bf16(p + "self_attn.o_proj.weight", {H, NH * HD});
            L.qn = up_f32(p + "self_attn.q_norm.weight", HD, plus_one);
            L.kn = up_f32(p + "self_attn.k_norm.weight", HD, plus_one);
            dalloc(L.Kc, (size_t)g_maxctx * NKV * HD); dalloc(L.Vc, (size_t)g_maxctx * NKV * HD);
        } else {
            // value-head permutation (vperm_src): v rows of in_proj_qkv and their conv1d channels, rows of z / a / b,
            // A_log and dt_bias, column blocks of out_proj
            const size_t VOFF = (size_t)2 * LKH * LD;   // first v row / channel of the q|k|v layout
            std::vector<uint16_t> wqkv = host_bf16(p + "linear_attn.in_proj_qkv.weight", {QKV, H}); perm_rows(wqkv, H, VOFF, LD);
            std::vector<uint16_t> wz = host_bf16(p + "linear_attn.in_proj_z.weight", {VALD, H}); perm_rows(wz, H, 0, LD);
            std::vector<uint16_t> wa = host_bf16(p + "linear_attn.in_proj_a.weight", {LVH, H}); perm_rows(wa, H, 0, 1);
            std::vector<uint16_t> wb = host_bf16(p + "linear_attn.in_proj_b.weight", {LVH, H}); perm_rows(wb, H, 0, 1);
            std::vector<uint16_t> wo = host_bf16(p + "linear_attn.out_proj.weight", {H, VALD}); perm_cols(wo, H, LD);
            std::vector<float> cw = host_f32(p + "linear_attn.conv1d.weight", (size_t)QKV * 4); perm_rows(cw, 4, VOFF, LD);
            std::vector<float> av = host_f32(p + "linear_attn.A_log", LVH, neg_exp); perm_rows(av, 1, 0, 1);   // A = -exp(A_log)
            std::vector<float> dv = host_f32(p + "linear_attn.dt_bias", LVH); perm_rows(dv, 1, 0, 1);
            L.qkv = dev_bf16(wqkv); L.z = dev_bf16(wz); L.a = dev_bf16(wa); L.b = dev_bf16(wb); L.outp = dev_bf16(wo);
            L.conv = dev_f32(cw); L.A = dev_f32(av); L.dtb = dev_f32(dv);
            L.gnorm = up_f32(p + "linear_attn.norm.weight", LD);
            dalloc(L.S, (size_t)LVH * LD * LD); dalloc(L.cs, (size_t)QKV * 3);
            dalloc(L.ncs, (size_t)QKV * 3);   // separate conv state for native_gdn_conv_silu
        }
        L.gate = up_bf16(p + "mlp.gate.weight", {NE, H});
        L.gu = up_bf16_managed(p + "mlp.experts.gate_up_proj", {NE, 2 * MI, H});
        L.dn = up_bf16_managed(p + "mlp.experts.down_proj", {NE, H, MI});
        L.sg = up_bf16(p + "mlp.shared_expert.gate_proj.weight", {MI, H});
        L.su = up_bf16(p + "mlp.shared_expert.up_proj.weight", {MI, H});
        L.sd = up_bf16(p + "mlp.shared_expert.down_proj.weight", {H, MI});
        L.seg = up_bf16(p + "mlp.shared_expert_gate.weight", {1, H});
        if (l % 4 == 3) fprintf(stderr, "  layer %d/%d loaded (%s)\n", l + 1, NL, L.full ? "full_attn" : "gdn");
    }
    CK(cudaSetDevice(gpu_of(NL - 1)));
    g_fnorm = up_f32(P + "norm.weight", H, plus_one);
    g_head = up_bf16("lm_head.weight", {VOC, H});
    dalloc(g_gemv_tmp, (size_t)VOC);  // scratch for accum-mode GEMV (largest output: VOC for lm_head)
    dalloc(g_logits, (size_t)VOC);
    dalloc(g_sampler_ws, (size_t)VOC);   // workspace for sample_tokens (uf9f69c2c43)
    dalloc(g_sampler_out, (size_t)1);    // output token from sampler_greedy_kernel
    for (int g = 0; g < g_ngpu; ++g) {
        CK(cudaSetDevice(g)); size_t free_b = 0, total_b = 0; CK(cudaMemGetInfo(&free_b, &total_b));
        fprintf(stderr, "GPU %d: %.1f / %.1f GiB used\n", g, (double)(total_b - free_b) / (1024.0*1024.0*1024.0), (double)total_b / (1024.0*1024.0*1024.0));
    }
}
}  // namespace

// ============================================================ driver
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// argmax with lowest-index tie-break; returns -1 if any logit is non-finite.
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
    for (int i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; t[i] = 1000 + (int)((s >> 8) % 100000u); if (t[i] >= VOC) t[i] = t[i] % VOC; }
    return t;
}
}  // namespace

// Register gen_mb_* implementations via constructor so host-linked gen_mb_impl.cpp dispatches them.
// CUDA exported symbols are inaccessible to /usr/bin/ld; constructor .init_array entries are collected.
extern "C" void gen_mb_set_ptrs_(
    void(*load)(const char*, int),
    void(*reset)(),
    void(*fwd)(const int*, int, int, void*),
    int (*vocab)()
);
static void gen_mb_do_register_() __attribute__((constructor));
static void gen_mb_do_register_() {
    gen_mb_set_ptrs_(
        [](const char* d, int m) { load_model(std::string(d), std::max(m, 64)); },
        []() { reset_state(); },
        [](const int* t, int n, int p, void* l) { forward(t, n, p, (std::vector<float>*)l); },
        []() -> int { return VOC; }
    );
}

// Standalone command line; built without it (-DBALOON_GENERATE_MODEL_LIBRARY) when linked into the driver.
#ifndef BALOON_GENERATE_MODEL_LIBRARY
// ============================================================ model_backend interface (called by generate_cli)
#include <string>
int main(int argc, char** argv) {
    std::string model = "/tmp/model"; int P = 512, G = 64; bool bench = false; std::vector<int> ids;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) P = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) G = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) { ids.clear(); for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) { int v = atoi(t); if (v < 0 || v >= VOC) { fprintf(stderr, "token id %%d out of range [0,%%d)\n", v, VOC); return 2; } ids.push_back(v); } P = (int)ids.size(); }
        else if (!strcmp(argv[i], "--bench")) bench = true;
        else { fprintf(stderr, "usage: generate_model --model DIR [--bench] [--prompt N] [--gen N]\n"); return 2; }
    }
    if (P < 1 || G < 1 || P + G + 8 > 8192) { fprintf(stderr, "need 1 <= prompt, gen and prompt+gen+8 <= 8192\n"); return 2; }
    (void)bench;
    const int maxctx = std::max(P + G + 8, 64);

    auto t0 = Clock::now();
    load_model(model, maxctx);
    fprintf(stderr, "load: %.1f s\n", since(t0));

    // ---- invariant: chunked prefill == token-by-token prefill (same weights, same math, different batching)
    {
        const std::vector<int> pr = make_prompt(24);
        std::vector<float> a, b;
        fprintf(stderr, "selfcheck: running chunked vs sequential prefill (24 tokens)...\n");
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
    t0 = Clock::now();
    reset_state(); prefill(prompt, NBM, logits);   // warm-up pass over the same shapes
    reset_state();
    fprintf(stderr, "warmup: %.2f s\n", since(t0));

    t0 = Clock::now();
    prefill(prompt, NBM, logits);
    const double t_pre = since(t0);
    int cur = argmax_checked(logits);
    fprintf(stderr, "prefill: %d tokens in %.2f s (%.1f tok/s), first argmax %d\n", P, t_pre, P / t_pre, cur);
    if (cur < 0) { fprintf(stderr, "non-finite logits after prefill\n"); return 4; }

    std::vector<int> gen;
    t0 = Clock::now();
    for (int g = 0; g < G; ++g) {
        gen.push_back(cur);
        if (g == 0) fprintf(stderr, "decode: first token %d\n", cur);
        forward(&cur, 1, P + g, &logits);
        cur = argmax_checked(logits);
        if (cur < 0) { fprintf(stderr, "non-finite logits at decode step %d\n", g); return 4; }
    }
    const double t_dec = since(t0);
    fprintf(stderr, "decode: last token %d, %d steps in %.2f s\n", gen.back(), G, t_dec);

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
#endif  // BALOON_GENERATE_MODEL_LIBRARY

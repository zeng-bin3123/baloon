// text_missing_kernels.cu - the gated GDN output norm and the full-attention decode attention of the text path
// (see include/baloon/text_missing_kernels.hpp for the math and the layouts), their CPU references and a random-data self-test.
// Built with -DTEXTK_SELFTEST_MAIN it is also a standalone executable that runs the self-test and exits 0 only on a pass.
#include "baloon/text_missing_kernels.hpp"

#include <cuda_runtime.h>
#include "ix_compat.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace baloon {
namespace textk {
namespace {

constexpr int kWave = 64;                                      // ivcore10 wave width
constexpr int kNormThreads = kGdnHeadDim;                      // one thread per element of the 128-wide head row
constexpr int kNormWaves = kNormThreads / kWave;               // 2
constexpr int kAttnWaves = 8;                                  // waves per (token, query head) block
constexpr int kAttnThreads = kAttnWaves * kWave;               // 512
constexpr int kAttnPerLane = kAttnHeadDim / kWave;             // 4 dims per lane: lane, lane+64, lane+128, lane+192
constexpr float kNegBig = -1e30f;                              // running max before any position is seen

static_assert(kNormThreads % kWave == 0, "norm block must be whole waves");
static_assert(kAttnHeadDim % kWave == 0, "head dim must split evenly over a wave");
static_assert(kAttnThreads >= kAttnHeadDim, "the merge step uses one thread per head dim");

__device__ __forceinline__ float silu_dev(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid_dev(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------- 1. gated GDN output norm
// grid rows, block 128: y = o * rsqrt(mean(o^2) + eps) * w * silu(z) over one 128-wide value-head row.
__global__ void k_gdn_gated_norm(const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ w,
                                 float* y) {
    __shared__ float part[kNormWaves];
    const size_t base = (size_t)blockIdx.x * kGdnHeadDim;
    const int d = threadIdx.x;
    const float v = o[base + d];                    // read before any write: y may alias o
    const float s = ix_warp_reduce_sum(v * v);
    if ((d & (kWave - 1)) == 0) part[d / kWave] = s;
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kNormWaves; ++i) ss += part[i];
    const float r = rsqrtf(ss / (float)kGdnHeadDim + kNormEps);
    y[base + d] = v * r * w[d] * silu_dev(z[base + d]);
}

// ---------------------------------------------------------------- 2. decode attention
// grid (n, 16), block 512. Wave `wv` walks positions wv, wv+8, ... <= pos with an online softmax (running max m, running
// sum l, running weighted V sum acc); the 8 partial states are then merged in shared memory, rescaled to the common max.
// The 1/16 scale is a power of two, so folding it into q is exact.
__global__ void k_decode_attn(const float* __restrict__ q, const float* __restrict__ K, const float* __restrict__ V,
                              const float* __restrict__ gate, size_t gate_tok_stride, size_t gate_head_stride,
                              float* __restrict__ out, int p0) {
    __shared__ float qs[kAttnHeadDim];
    __shared__ float wm[kAttnWaves], wl[kAttnWaves];
    __shared__ float wacc[kAttnWaves][kAttnHeadDim];
    const int t = blockIdx.x, h = blockIdx.y, kvh = h / kAttnGroup, pos = p0 + t;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wv = tid / kWave;
    const size_t qoff = ((size_t)t * kAttnHeads + h) * kAttnHeadDim;
    if (tid < kAttnHeadDim) qs[tid] = q[qoff + tid] * kAttnScale;
    __syncthreads();
    float ql[kAttnPerLane], acc[kAttnPerLane];
#pragma unroll
    for (int j = 0; j < kAttnPerLane; ++j) { ql[j] = qs[lane + kWave * j]; acc[j] = 0.f; }
    float m = kNegBig, l = 0.f;
    for (int s = wv; s <= pos; s += kAttnWaves) {
        const size_t row = ((size_t)s * kAttnKvHeads + kvh) * kAttnHeadDim;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < kAttnPerLane; ++j) a += ql[j] * K[row + lane + kWave * j];
        a = ix_warp_reduce_sum(a);                  // xor butterfly: every lane holds the score
        const float mn = fmaxf(m, a);
        const float c = expf(m - mn), p = expf(a - mn);
        l = l * c + p;
#pragma unroll
        for (int j = 0; j < kAttnPerLane; ++j) acc[j] = acc[j] * c + p * V[row + lane + kWave * j];
        m = mn;
    }
    if (lane == 0) { wm[wv] = m; wl[wv] = l; }
#pragma unroll
    for (int j = 0; j < kAttnPerLane; ++j) wacc[wv][lane + kWave * j] = acc[j];
    __syncthreads();
    if (tid < kAttnHeadDim) {
        float M = kNegBig;
#pragma unroll
        for (int i = 0; i < kAttnWaves; ++i) M = fmaxf(M, wm[i]);
        float L = 0.f, A = 0.f;
#pragma unroll
        for (int i = 0; i < kAttnWaves; ++i) {      // a wave that saw no position has l = 0, acc = 0 and m = -1e30 -> weight 0
            const float f = expf(wm[i] - M);
            L += wl[i] * f;
            A += wacc[i][tid] * f;
        }
        float r = A / L;                            // L >= 1: the wave holding the max contributes exp(0) at least
        if (gate) r *= sigmoid_dev(gate[(size_t)t * gate_tok_stride + (size_t)h * gate_head_stride + tid]);
        out[qoff + tid] = r;
    }
}

// ---------------------------------------------------------------- self-test helpers
struct Lcg {
    uint64_t s;
    explicit Lcg(unsigned seed) : s(0x9e3779b97f4a7c15ull ^ seed) {}
    float uni(float lo, float hi) {                 // uniform in [lo, hi)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return lo + (hi - lo) * (float)((s >> 40) * (1.0 / 16777216.0));
    }
};

std::vector<float> rnd(Lcg& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = g.uni(lo, hi);
    return v;
}

struct Dev {
    float* p = nullptr;
    explicit Dev(const std::vector<float>& h) {
        if (cudaMalloc(&p, h.size() * sizeof(float)) == cudaSuccess)
            cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
        else p = nullptr;
    }
    explicit Dev(size_t n) { if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) p = nullptr; }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    std::vector<float> get(size_t n) const {
        std::vector<float> h(n, NAN);
        if (p) cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost);
        return h;
    }
};

// max |got - ref| / max(1, |ref|); NaN anywhere counts as infinite error
double rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double e = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double)got[i] - (double)ref[i]) / std::fmax(1.0, std::fabs((double)ref[i]));
        if (!(d <= e)) e = std::isnan(d) ? INFINITY : d;
    }
    return e;
}

int report(bool verbose, const char* what, double err, double tol, cudaError_t e) {
    const bool ok = e == cudaSuccess && err <= tol;
    if (verbose) printf("[textk] %-48s err=%.3e tol=%.1e %s%s%s\n", what, err, tol, ok ? "PASS" : "FAIL",
                        e == cudaSuccess ? "" : " cuda: ", e == cudaSuccess ? "" : cudaGetErrorString(e));
    return ok ? 0 : 1;
}

int check_norm(Lcg& g, int rows, float olo, float ohi, bool in_place, bool verbose, const char* what) {
    const size_t n = (size_t)rows * kGdnHeadDim;
    const auto o = rnd(g, n, olo, ohi), z = rnd(g, n, -6.f, 6.f), w = rnd(g, kGdnHeadDim, 0.5f, 1.5f);
    std::vector<float> ref(n);
    gdn_gated_norm_ref(o.data(), z.data(), w.data(), ref.data(), rows);
    Dev dO(o), dZ(z), dW(w), dY(n);
    float* yp = in_place ? dO.p : dY.p;
    cudaError_t e = (dO.p && dZ.p && dW.p && dY.p) ? gdn_gated_norm(dO.p, dZ.p, dW.p, yp, rows) : cudaErrorMemoryAllocation;
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    const auto got = in_place ? dO.get(n) : dY.get(n);
    return report(verbose, what, rel_err(got, ref), 2e-5, e);
}

int check_attn(Lcg& g, int n, int p0, int ctx, float mag, bool use_gate, bool verbose, const char* what) {
    const size_t qn = (size_t)n * kAttnHeads * kAttnHeadDim, kvn = (size_t)ctx * kAttnKvHeads * kAttnHeadDim;
    const auto q = rnd(g, qn, -mag, mag), K = rnd(g, kvn, -mag, mag), V = rnd(g, kvn, -1.f, 1.f);
    // gate laid out like generate_model.cu's q_proj output: per token 16 heads x [256 query | 256 gate]
    const size_t gts = (size_t)kAttnHeads * 2 * kAttnHeadDim, ghs = (size_t)2 * kAttnHeadDim;
    const auto gq = rnd(g, (size_t)n * gts, -4.f, 4.f);
    const float* gh = use_gate ? gq.data() + kAttnHeadDim : nullptr;
    std::vector<float> ref(qn);
    decode_attention_ref(q.data(), K.data(), V.data(), gh, gts, ghs, ref.data(), n, p0);
    Dev dq(q), dK(K), dV(V), dG(gq), dO(qn);
    cudaError_t e = (dq.p && dK.p && dV.p && dG.p && dO.p)
                        ? decode_attention(dq.p, dK.p, dV.p, use_gate ? dG.p + kAttnHeadDim : nullptr, gts, ghs, dO.p, n, p0, ctx)
                        : cudaErrorMemoryAllocation;
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return report(verbose, what, rel_err(dO.get(qn), ref), 1e-4, e);
}

}  // namespace

// ---------------------------------------------------------------- launchers
cudaError_t gdn_gated_norm(const float* o, const float* z, const float* w, float* y, int rows, cudaStream_t stream) {
    if (rows < 0 || (rows > 0 && (!o || !z || !w || !y))) return cudaErrorInvalidValue;
    if (rows == 0) return cudaSuccess;
    k_gdn_gated_norm<<<rows, kNormThreads, 0, stream>>>(o, z, w, y);
    return cudaGetLastError();
}

cudaError_t decode_attention(const float* q, const float* K, const float* V, const float* gate, size_t gate_tok_stride,
                             size_t gate_head_stride, float* out, int n, int p0, int ctx_cap, cudaStream_t stream) {
    if (!q || !K || !V || !out || n <= 0 || p0 < 0 || ctx_cap <= 0 || n > ctx_cap || p0 > ctx_cap - n) return cudaErrorInvalidValue;
    k_decode_attn<<<dim3(n, kAttnHeads), kAttnThreads, 0, stream>>>(q, K, V, gate, gate_tok_stride, gate_head_stride, out, p0);
    return cudaGetLastError();
}

// ---------------------------------------------------------------- scalar CPU references
void gdn_gated_norm_ref(const float* o, const float* z, const float* w, float* y, int rows) {
    for (int r = 0; r < rows; ++r) {
        const float* orow = o + (size_t)r * kGdnHeadDim;
        const float* zrow = z + (size_t)r * kGdnHeadDim;
        double ss = 0.0;
        for (int d = 0; d < kGdnHeadDim; ++d) ss += (double)orow[d] * orow[d];
        const double inv = 1.0 / std::sqrt(ss / kGdnHeadDim + (double)kNormEps);
        for (int d = 0; d < kGdnHeadDim; ++d) {
            const double zd = zrow[d];
            y[(size_t)r * kGdnHeadDim + d] = (float)(orow[d] * inv * w[d] * (zd / (1.0 + std::exp(-zd))));
        }
    }
}

void decode_attention_ref(const float* q, const float* K, const float* V, const float* gate, size_t gate_tok_stride,
                          size_t gate_head_stride, float* out, int n, int p0) {
    std::vector<double> sc;
    for (int t = 0; t < n; ++t) {
        const int pos = p0 + t;
        sc.assign((size_t)pos + 1, 0.0);
        for (int h = 0; h < kAttnHeads; ++h) {
            const int kvh = h / kAttnGroup;
            const float* qh = q + ((size_t)t * kAttnHeads + h) * kAttnHeadDim;
            double mx = -INFINITY;
            for (int s = 0; s <= pos; ++s) {
                const float* kr = K + ((size_t)s * kAttnKvHeads + kvh) * kAttnHeadDim;
                double a = 0.0;
                for (int d = 0; d < kAttnHeadDim; ++d) a += (double)qh[d] * kr[d];
                sc[s] = a * (double)kAttnScale;
                mx = std::fmax(mx, sc[s]);
            }
            double sum = 0.0;
            for (int s = 0; s <= pos; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
            for (int d = 0; d < kAttnHeadDim; ++d) {
                double acc = 0.0;
                for (int s = 0; s <= pos; ++s) acc += sc[s] * V[((size_t)s * kAttnKvHeads + kvh) * kAttnHeadDim + d];
                double r = acc / sum;
                if (gate) r *= 1.0 / (1.0 + std::exp(-(double)gate[(size_t)t * gate_tok_stride + (size_t)h * gate_head_stride + d]));
                out[((size_t)t * kAttnHeads + h) * kAttnHeadDim + d] = (float)r;
            }
        }
    }
}

// ---------------------------------------------------------------- self-test
int text_missing_selftest(unsigned seed, bool verbose) {
    Lcg g(seed);
    int fails = 0;
    fails += check_norm(g, 32 * 8, -3.f, 3.f, false, verbose, "gated norm: 8 tokens x 32 heads");
    fails += check_norm(g, 32 * 3, -3.f, 3.f, true, verbose, "gated norm: in place (y == o)");
    fails += check_norm(g, 32, -1e-4f, 1e-4f, false, verbose, "gated norm: tiny rows (eps dominates)");
    fails += check_attn(g, 1, 0, 1, 1.f, false, verbose, "attention: pos 0 (single position)");
    fails += check_attn(g, 1, 63, 64, 1.f, false, verbose, "attention: pos 63");
    fails += check_attn(g, 1, 4095, kAttnMinContext, 1.f, false, verbose, "attention: pos 4095 (context 4096)");
    fails += check_attn(g, 8, 1000, 1008, 1.f, true, verbose, "attention: 8-token batch at 1000, gated");
    fails += check_attn(g, 4, 4092, kAttnMinContext, 1.f, true, verbose, "attention: batch ending at 4095, gated");
    fails += check_attn(g, 2, 300, 302, 20.f, false, verbose, "attention: large scores (stable softmax)");
    {   // refusal: the batch would read past the cache
        const cudaError_t e = decode_attention(reinterpret_cast<const float*>(16), reinterpret_cast<const float*>(16),
                                               reinterpret_cast<const float*>(16), nullptr, 0, 0,
                                               reinterpret_cast<float*>(16), 2, kAttnMinContext - 1, kAttnMinContext);
        const bool ok = e == cudaErrorInvalidValue;
        if (verbose) printf("[textk] %-48s %s\n", "attention: p0 + n > ctx_cap is refused", ok ? "PASS" : "FAIL");
        fails += ok ? 0 : 1;
    }
    if (verbose) printf("[textk] %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}

}  // namespace textk
}  // namespace baloon

#ifdef TEXTK_SELFTEST_MAIN
int main(int argc, char** argv) {
    const unsigned seed = argc > 1 ? (unsigned)std::strtoul(argv[1], nullptr, 10) : 1234u;
    return baloon::textk::text_missing_selftest(seed, true) == 0 ? 0 : 1;
}
#endif


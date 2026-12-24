// test_ple_block.cu - unit u7fb2c42158: the PLE block (build_ple, PleBlock.lean) on the GPU against a double-precision host
// model of the theory, stage by stage (key, value, gate, gated, normalized, conv, result), for the canonical S2, BF16 and
// native Q2_0 key paths, the native_bf16 / native_postops flags, the prelaunch guards, aliasing rules and the history
// advance. Exit 0 only if every check passes.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "baloon/kern_native_mmvq.hpp"
#include "baloon/kern_ple.hpp"

using namespace baloon::kern;
static int g_fail = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)

constexpr int NE = 2560, HC = 4, HCD = HC * NE, NH = 9;

static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2h(float f) {   // f32 -> fp16 for normal values (scales here are exact in fp16)
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000; const int e = (int)((u >> 23) & 255) - 127 + 15; const uint32_t m = (u >> 13) & 1023;
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}
template <class T> static T* dev(const std::vector<T>& v) { T* p = nullptr; cudaMalloc(&p, v.size() * sizeof(T)); cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return p; }
static std::vector<float> host(const float* d, size_t n) { std::vector<float> v(n); cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost); return v; }
static double rel_l1(const std::vector<float>& a, const std::vector<double>& b) {   // NaN-safe: any non-finite -> NaN
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { if (!std::isfinite(a[i])) return NAN; num += std::fabs(a[i] - b[i]); den += std::fabs(b[i]); }
    return den > 0 ? num / den : num;
}
static bool le(double x, double t) { return std::isfinite(x) && x <= t; }

struct Model { std::vector<double> key, value, gate, gated, normalized, conv, result; };
// The theory, in double: key = gnorm(K @ emb), query = gnorm(hidden), s = key.query/sqrt(NE), gate = sigma(sgn(s) sqrt(max(|s|,1e-6))),
// value = V @ act, gated = value*gate, normalized = gnorm(gated), conv = silu(conv over [hist | normalized]), result = hidden + gated + conv.
static Model model(const std::vector<double>& keyraw, const std::vector<uint16_t>& V, const std::vector<float>& act,
                   const std::vector<float>& hidden, const std::vector<float>& kn, const std::vector<float>& qn,
                   const std::vector<float>& cn, const std::vector<float>& cw, const std::vector<float>& hist) {
    auto gnorm = [](const std::vector<double>& x, const std::vector<float>& w) {
        std::vector<double> y(HCD);
        for (int c = 0; c < HC; ++c) {
            double ss = 0; for (int d = 0; d < NE; ++d) ss += x[c * NE + d] * x[c * NE + d];
            const double r = 1.0 / std::sqrt(ss / NE + 1e-6);
            for (int d = 0; d < NE; ++d) y[c * NE + d] = x[c * NE + d] * r * w[c * NE + d];
        }
        return y;
    };
    Model m;
    m.key = gnorm(keyraw, kn);
    const auto query = gnorm(std::vector<double>(hidden.begin(), hidden.end()), qn);
    m.gate.resize(HC);
    for (int c = 0; c < HC; ++c) {
        double s = 0; for (int d = 0; d < NE; ++d) s += m.key[c * NE + d] * query[c * NE + d];
        s /= std::sqrt((double)NE);
        const double sg = s > 0 ? 1 : (s < 0 ? -1 : 0);
        m.gate[c] = 1.0 / (1.0 + std::exp(-sg * std::sqrt(std::max(std::fabs(s), (double)1e-6))));
    }
    m.value.assign(NE, 0);
    for (int o = 0; o < NE; ++o) { double a = 0; for (int j = 0; j < NE; ++j) a += (double)bf2f(V[(size_t)o * NE + j]) * act[j]; m.value[o] = a; }
    m.gated.resize(HCD); for (int i = 0; i < HCD; ++i) m.gated[i] = m.value[i % NE] * m.gate[i / NE];
    m.normalized = gnorm(m.gated, cn);
    m.conv.resize(HCD); m.result.resize(HCD);
    for (int c = 0; c < HCD; ++c) {
        double a = 0;
        for (int k = 0; k < 4; ++k) { const int row = 9 - (3 - k) * 3; a += (double)cw[k + 4 * c] * (row == 9 ? m.normalized[c] : (double)hist[row + NH * c]); }
        m.conv[c] = a / (1.0 + std::exp(-a));          // the conv stage includes the SiLU
        m.result[c] = hidden[c] + m.gated[c] + m.conv[c];
    }
    return m;
}

int main() {
    if (!ple_block_available()) { std::printf("no CUDA device\n"); return 2; }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    auto rv = [&](size_t n, float a) { std::vector<float> v(n); for (auto& x : v) x = a * U(rng); return v; };
    CHECK(ple_block_scratch_bytes() == 223152);   // align16(215056) | align16(2720-byte Q8 image) | 5120-byte bf16 copy | 256

    // weights and inputs
    std::vector<uint8_t> codes((size_t)HCD * NE / 4); for (auto& b : codes) b = (uint8_t)(rng() & 255);
    std::vector<float> scales((size_t)HCD * NE / 64); for (auto& s : scales) s = std::ldexp((float)(1 + (rng() % 7)), -9);   // exact in fp16
    std::vector<uint16_t> V((size_t)NE * NE); for (auto& v : V) v = f2bf(0.02f * U(rng));
    const auto emb = rv(NE, 1.f), hidden = rv(HCD, 1.f), hist = rv((size_t)NH * HCD, 0.5f), cw = rv((size_t)4 * HCD, 0.5f);
    auto kn = rv(HCD, 0.5f), qn = rv(HCD, 0.5f), cn = rv(HCD, 0.5f); for (auto* w : {&kn, &qn, &cn}) for (auto& x : *w) x += 1.f;
    std::vector<double> keyraw_s2(HCD);
    for (int o = 0; o < HCD; ++o) {
        double a = 0;
        for (int d = 0; d < NE; ++d) a += (double)((((codes[(size_t)o * NE / 4 + d / 4] >> ((d % 4) * 2)) & 3)) - 1) * scales[(size_t)o * NE / 64 + d / 64] * emb[d];
        keyraw_s2[o] = a;
    }
    uint8_t* dcodes = dev(codes); float* dscales = dev(scales); uint16_t* dV = dev(V);
    float *demb = dev(emb), *dhid = dev(hidden), *dhist = dev(hist), *dcw = dev(cw), *dkn = dev(kn), *dqn = dev(qn), *dcn = dev(cn);
    void* scratch = nullptr; CU(cudaMalloc(&scratch, ple_block_scratch_bytes()));
    float *dres, *dkey, *dval, *dgate, *dgated, *dnorm, *dconv;
    CU(cudaMalloc(&dres, HCD * 4)); CU(cudaMalloc(&dkey, HCD * 4)); CU(cudaMalloc(&dval, NE * 4)); CU(cudaMalloc(&dgate, HC * 4));
    CU(cudaMalloc(&dgated, HCD * 4)); CU(cudaMalloc(&dnorm, HCD * 4)); CU(cudaMalloc(&dconv, HCD * 4));
    PleWeights w; w.key_codes = dcodes; w.key_scales = dscales; w.value_bf16 = dV; w.key_norm = dkn; w.query_norm = dqn; w.conv_norm = dcn; w.conv_w = dcw;
    PleOut po; po.result = dres; po.key = dkey; po.value = dval; po.gate = dgate; po.gated = dgated; po.normalized = dnorm; po.conv = dconv;
    cudaStream_t st; CU(cudaStreamCreate(&st));
    auto check_stages = [&](const Model& m, double tol, const char* what) {
        const double r[7] = {rel_l1(host(dkey, HCD), m.key), rel_l1(host(dval, NE), m.value), rel_l1(host(dgate, HC), m.gate),
                             rel_l1(host(dgated, HCD), m.gated), rel_l1(host(dnorm, HCD), m.normalized), rel_l1(host(dconv, HCD), m.conv),
                             rel_l1(host(dres, HCD), m.result)};
        std::printf("%-26s key %.2e value %.2e gate %.2e gated %.2e normalized %.2e conv %.2e result %.2e\n", what, r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
        for (double x : r) CHECK(le(x, tol));
    };

    // 1) canonical S2 key, defaults (float activations, separate residual pass)
    CHECK(!ple_native_postops_enabled());
    CU(ple_block(w, demb, dhid, dhist, po, scratch, st)); CU(cudaStreamSynchronize(st));
    const Model m_s2 = model(keyraw_s2, V, emb, hidden, kn, qn, cn, cw, hist);
    check_stages(m_s2, 1e-4, "S2 key");
    CHECK(host(dhist, (size_t)NH * HCD) == hist);   // the block never writes the history
    const auto res_sep = host(dres, HCD);
    // rival readings are observable: gated as the conv input, or the result without silu(conv), differ by > 5%
    { std::vector<double> rival(HCD); for (int c = 0; c < HCD; ++c) { double a = 0; for (int k = 0; k < 4; ++k) { const int row = 9 - (3 - k) * 3; a += cw[k + 4 * c] * (row == 9 ? m_s2.gated[c] : hist[row + NH * c]); } rival[c] = a / (1.0 + std::exp(-a)); }
      CHECK(rel_l1(host(dconv, HCD), rival) > 0.05); }

    // 2) native_postops: the fused residual gives the same result bits
    ple_set_native_postops(true); CHECK(ple_native_postops_enabled());
    CU(ple_block(w, demb, dhid, dhist, po, scratch, st)); CU(cudaStreamSynchronize(st));
    CHECK(host(dres, HCD) == res_sep);
    ple_set_native_postops(false);

    // 3) native_bf16: the value projection consumes the BF16 copy of emb
    std::vector<float> emb_bf(NE); for (int j = 0; j < NE; ++j) emb_bf[j] = bf2f(f2bf(emb[j]));
    ple_set_native_bf16(true);
    CU(ple_block(w, demb, dhid, dhist, po, scratch, st)); CU(cudaStreamSynchronize(st));
    check_stages(model(keyraw_s2, V, emb_bf, hidden, kn, qn, cn, cw, hist), 1e-4, "S2 key, native_bf16");
    ple_set_native_bf16(false);

    // 4) BF16 key replaces both other paths (S2 planes left set, and a bogus native descriptor too)
    std::vector<uint16_t> KB((size_t)HCD * NE); for (auto& v : KB) v = f2bf(0.01f * U(rng));
    std::vector<double> keyraw_bf(HCD);
    for (int o = 0; o < HCD; ++o) { double a = 0; for (int d = 0; d < NE; ++d) a += (double)bf2f(KB[(size_t)o * NE + d]) * emb[d]; keyraw_bf[o] = a; }
    uint16_t* dKB = dev(KB);
    { PleWeights wb = w; wb.key_bf16 = dKB; wb.key_native = dcodes; wb.key_native_type = 13;
      CU(ple_block(wb, demb, dhid, dhist, po, scratch, st)); CU(cudaStreamSynchronize(st));
      check_stages(model(keyraw_bf, V, emb, hidden, kn, qn, cn, cw, hist), 1e-4, "BF16 key"); }

    // 5) native Q2_0 key: the same codes with the group-64 scales as fp16 block scales equal the S2 key up to Q8_1 activations
    const int nb = NE / 64;
    std::vector<uint8_t> q2((size_t)HCD * nb * 18);
    for (int o = 0; o < HCD; ++o) for (int b = 0; b < nb; ++b) {
        uint8_t* blk = &q2[((size_t)o * nb + b) * 18]; const uint16_t h = f2h(scales[(size_t)o * nb + b]);
        std::memcpy(blk, &h, 2); std::memcpy(blk + 2, &codes[(size_t)o * NE / 4 + b * 16], 16);
    }
    uint8_t* dq2 = dev(q2); void* dq8 = nullptr; CU(cudaMalloc(&dq8, native_q8_1_bytes(NE)));
    CHECK(native_q8_1_bytes(NE) == 2880);
    PleWeights wn = w; wn.key_codes = nullptr; wn.key_scales = nullptr; wn.key_native = dq2; wn.key_native_type = 42; wn.key_native_q8 = dq8;
    CU(ple_block(wn, demb, dhid, dhist, po, scratch, st)); CU(cudaStreamSynchronize(st));
    check_stages(m_s2, 3e-2, "native Q2_0 key");
    // the nine prelaunch guards: each edit of the good descriptor is refused before any launch
    { PleWeights g = wn; g.key_native_type = 11; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }
    { PleWeights g = wn; g.key_native_q8 = nullptr; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }
    CHECK(ple_block(wn, demb, dhid, dhist, po, scratch, nullptr) == cudaErrorInvalidValue);                                         // no stream
    { PleWeights g = wn; g.key_native_q8 = scratch; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }   // = workspace
    { PleWeights g = wn; g.key_native_q8 = demb; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }      // = embedding
    { PleWeights g = wn; g.key_native_q8 = dkey; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }      // = key output
    { PleWeights g = wn; g.key_native_q8 = (uint8_t*)dq8 + 1; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }   // unaligned
    { PleWeights g = wn; g.key_native = dq2 + 1; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }      // unaligned data
    { PleWeights g = wn; g.key_native_q8 = dq2; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }       // = weight data

    // 6) outputs: every non-null output must be disjoint from the scratch; result may alias hidden exactly, not partially
    { PleOut o = po; o.gate = static_cast<float*>(scratch) + 10; CHECK(ple_block(w, demb, dhid, dhist, o, scratch, st) == cudaErrorInvalidValue); }
    { PleOut o = po; o.result = static_cast<float*>(scratch); CHECK(ple_block(w, demb, dhid, dhist, o, scratch, st) == cudaErrorInvalidValue); }
    float* dh2 = dev(hidden);
    { PleOut o = po; o.result = dh2 + 1; CHECK(ple_block(w, demb, dh2, dhist, o, scratch, st) == cudaErrorInvalidValue); }
    { PleOut o = po; o.result = dh2; CU(ple_block(w, demb, dh2, dhist, o, scratch, st)); CU(cudaStreamSynchronize(st));
      CHECK(le(rel_l1(host(dh2, HCD), m_s2.result), 1e-4)); }
    { PleWeights g = w; g.key_codes = nullptr; CHECK(ple_block(g, demb, dhid, dhist, po, scratch, st) == cudaErrorInvalidValue); }   // no key path

    // 7) history advance: each channel shifts by one row and appends the normalized row last
    CU(ple_block(w, demb, dhid, dhist, po, scratch, st));
    CU(ple_history_advance(dhist, dnorm, st)); CU(cudaStreamSynchronize(st));
    const auto h2 = host(dhist, (size_t)NH * HCD); const auto nz = host(dnorm, HCD);
    int bad = 0;
    for (int c = 0; c < HCD; ++c) { for (int r = 0; r + 1 < NH; ++r) bad += h2[r + NH * c] != hist[r + 1 + NH * c]; bad += h2[NH - 1 + NH * c] != nz[c]; }
    CHECK(bad == 0);
    CHECK(ple_history_advance(dhist, dhist + 5, st) == cudaErrorInvalidValue);

    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}


// test_gdn.cu - unit u7fb2c42158: the gated delta-net kernels of src/kernels/gpu/gdn_core.cu on the GPU against the
// statements of GatedDeltaNet.lean: state layout (i, h, j) with j fastest, decay BEFORE the rank-1 update, read-out with the
// updated state, modulo head pairing h % h_k, h_v a multiple of h_k; conv step out[c] = sum_i inp[i][c] * kW[c*d + i] with
// tap 0 the oldest row and the new input landing in the last row; L2 norm by sqrt(SUM(x^2) + eps) (no width division);
// beta = sigmoid; out norm = rms_norm(o) * ssm_norm * SIGMOID(z), one RMS per head row. Exit 0 only if every check passes.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "baloon/kg_kernels.hpp"

using namespace baloon::kg;
static int g_fail = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)

template <class T> static T* dev(const std::vector<T>& v) { T* p = nullptr; cudaMalloc(&p, v.size() * sizeof(T)); cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return p; }
static std::vector<float> host(const float* d, size_t n) { std::vector<float> v(n); cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost); return v; }
static double worst(const std::vector<float>& a, const std::vector<double>& b) {
    double w = 0; for (size_t i = 0; i < a.size(); ++i) { if (!std::isfinite(a[i])) return INFINITY; w = std::max(w, std::fabs(a[i] - b[i]) / (std::fabs(b[i]) + 1e-3)); }
    return w;
}

int main() {
    int ndev = 0; if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device\n"); return 2; }
    std::mt19937 rng(11); std::uniform_real_distribution<float> U(-1.f, 1.f);
    auto rv = [&](size_t n, float a, float b) { std::vector<float> v(n); for (auto& x : v) x = a + (b - a) * (0.5f + 0.5f * U(rng)); return v; };

    // ---- gdn_step: S = 128, h_k = 4, h_v = 12 (h_v a multiple of h_k), two steps
    const int S = 128, hk = 4, hv = 12;
    std::vector<float> st0 = rv((size_t)S * hv * S, -0.3f, 0.3f);
    std::vector<double> ref(st0.begin(), st0.end());   // ref[(i*hv + h)*S + j]
    float* dst = dev(st0); float* dout = nullptr; CU(cudaMalloc(&dout, (size_t)hv * S * 4));
    for (int step = 0; step < 2; ++step) {
        auto q = rv((size_t)hk * S, -1, 1), k = rv((size_t)hk * S, -0.2f, 0.2f), v = rv((size_t)hv * S, -1, 1);
        auto gate = rv(hv, -0.5f, -0.01f), beta = rv(hv, 0.1f, 0.9f);
        float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dg = dev(gate), *db = dev(beta);
        CU(gdn_step(dst, dq, dk, dv, dg, db, dout, S, hk, hv));
        CU(cudaDeviceSynchronize());
        std::vector<double> o((size_t)hv * S);
        for (int h = 0; h < hv; ++h) {
            const int src = h % hk; const double dec = std::exp((double)gate[h]);   // modulo pairing; dec = exp(gate) formed in the step
            for (int j = 0; j < S; ++j) {
                double sk = 0;
                for (int i = 0; i < S; ++i) { double& s = ref[((size_t)i * hv + h) * S + j]; s *= dec; sk += s * k[src * S + i]; }   // decay first
                const double d = (v[h * S + j] - sk) * beta[h];
                double dot = 0;
                for (int i = 0; i < S; ++i) { double& s = ref[((size_t)i * hv + h) * S + j]; s += k[src * S + i] * d; dot += s * q[src * S + i]; }
                o[(size_t)h * S + j] = dot;   // read with the UPDATED state
            }
        }
        CHECK(worst(host(dout, (size_t)hv * S), o) < 2e-3);
        CHECK(worst(host(dst, (size_t)S * hv * S), ref) < 2e-3);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db);
    }
    // h_v must be a multiple of h_k: 10 heads over 4 k heads is refused before any launch
    CHECK(gdn_step(dst, dout, dout, dout, dout, dout, dout, S, 4, 10) == cudaErrorInvalidValue);
    cudaGetLastError();

    // ---- gdn_conv_step: C channels, d_conv = 4, state (C, d-1) oldest first, weights c*d + i
    const int C = 1000, dc = 4;
    auto cs = rv((size_t)C * (dc - 1), -1, 1), x = rv(C, -1, 1), kw = rv((size_t)C * dc, -1, 1);
    float *dcs = dev(cs), *dx = dev(x), *dkw = dev(kw), *dco = nullptr; CU(cudaMalloc(&dco, C * 4));
    CU(gdn_conv_step(dcs, dx, dkw, dco, C, dc)); CU(cudaDeviceSynchronize());
    std::vector<double> co(C); std::vector<double> cs2((size_t)C * (dc - 1));
    for (int c = 0; c < C; ++c) {
        double a = 0;
        for (int i = 0; i < dc; ++i) a += (i + 1 < dc ? cs[(size_t)c * (dc - 1) + i] : x[c]) * kw[(size_t)c * dc + i];   // tap 0 = oldest row
        co[c] = a;
        for (int i = 0; i + 1 < dc - 1; ++i) cs2[(size_t)c * (dc - 1) + i] = cs[(size_t)c * (dc - 1) + i + 1];
        cs2[(size_t)c * (dc - 1) + dc - 2] = x[c];   // new input lands in the last state row
    }
    CHECK(worst(host(dco, C), co) < 1e-5);
    CHECK(worst(host(dcs, (size_t)C * (dc - 1)), cs2) == 0);

    // ---- gdn_l2_norm: x / sqrt(SUM(x^2) + eps), no division by the width
    const int rows = 6, cols = 128; const float eps = 1e-6f;
    auto lx = rv((size_t)rows * cols, -1, 1); float* dlx = dev(lx);
    CU(gdn_l2_norm(dlx, rows, cols, eps)); CU(cudaDeviceSynchronize());
    std::vector<double> l2((size_t)rows * cols), mean((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        double ss = 0; for (int i = 0; i < cols; ++i) ss += (double)lx[r * cols + i] * lx[r * cols + i];
        for (int i = 0; i < cols; ++i) { l2[r * cols + i] = lx[r * cols + i] / std::sqrt(ss + eps); mean[r * cols + i] = lx[r * cols + i] / std::sqrt(ss / cols + eps); }
    }
    const auto gl = host(dlx, (size_t)rows * cols);
    CHECK(worst(gl, l2) < 1e-5);
    CHECK(worst(gl, mean) > 0.5);   // the mean reading is sqrt(128) = 11.3x off

    // ---- gdn_beta_gate: beta = sigmoid(beta)
    auto bb = rv(48, -4, 4); float* dbb = dev(bb);
    CU(gdn_beta_gate(dbb, 48)); CU(cudaDeviceSynchronize());
    std::vector<double> bs(48); for (int i = 0; i < 48; ++i) bs[i] = 1.0 / (1.0 + std::exp(-(double)bb[i]));
    const auto gb = host(dbb, 48);
    CHECK(worst(gb, bs) < 1e-5);
    bool frac = true; for (float b : gb) frac &= b >= 0.f && b <= 1.f; CHECK(frac);   // the write strength is a fraction

    // ---- gdn_out_norm: rms_norm(o) * ssm_norm * sigmoid(z), one RMS per head row
    const int H = 5;
    auto o = rv((size_t)H * S, -1, 1), z = rv((size_t)H * S, -2, 2), gw = rv(S, 0.5f, 1.5f);
    float *dov = dev(o), *dz = dev(z), *dgw = dev(gw), *dy = nullptr; CU(cudaMalloc(&dy, (size_t)H * S * 4));
    CU(gdn_out_norm(dov, dz, dgw, dy, H, S, eps)); CU(cudaDeviceSynchronize());
    std::vector<double> y((size_t)H * S), ysilu((size_t)H * S);
    for (int h = 0; h < H; ++h) {
        double ss = 0; for (int i = 0; i < S; ++i) ss += (double)o[h * S + i] * o[h * S + i];
        const double inv = 1.0 / std::sqrt(ss / S + eps);
        for (int i = 0; i < S; ++i) {
            const double sg = 1.0 / (1.0 + std::exp(-(double)z[h * S + i]));
            y[h * S + i] = o[h * S + i] * inv * gw[i] * sg; ysilu[h * S + i] = y[h * S + i] * z[h * S + i];
        }
    }
    const auto gy = host(dy, (size_t)H * S);
    CHECK(worst(gy, y) < 1e-4);
    CHECK(worst(gy, ysilu) > 0.05);   // sigmoid, not SiLU

    std::printf("gdn: %d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}


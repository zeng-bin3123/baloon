// test_native_qsa_gpu.cu - unit ua1c077067b (NativeQsaBufferContracts): the attention-side element operators of the QSA
// path checked against CPU references on the device, plus their buffer contracts.
//   kg::native_qsa_gate_apply        out[i] *= sigmoid(gate[i])
//   kg::native_qsa_rms_norm_weighted x[r][c] = x[r][c] * rsqrt(mean_c(x[r]^2) + eps) * w[c]   (in place)
//   qsa_step::qsa_gate_apply(_f32)   the same gate with fp16-bit / float gates (src/ilu_qsa_step.cu)
// A kernel that does nothing, zeroes its output, drops the weight or the eps, or ignores the gate fails these checks.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "baloon/f16_bits.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/qsa_step_kernels.hpp"

namespace {
long g_checks = 0, g_fail = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; if (g_fail < 60) std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)
#define CUOK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

float sigm(float g) { return 1.0f / (1.0f + std::exp(-g)); }

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr; CUOK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUOK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n); CUOK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h;
}
bool close(float a, float b, float rel = 2e-5f, float abs_ = 1e-6f) { return std::fabs(a - b) <= abs_ + rel * std::fabs(b); }

void test_native_gate(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 3.f);
    for (long long n : {1LL, 63LL, 64LL, 255LL, 256LL, 257LL, 24LL * 256LL, 100003LL}) {
        std::vector<float> out(n), gate(n);
        for (auto& v : out) v = nd(rng);
        for (auto& v : gate) v = nd(rng);
        float* d_out = up(out); float* d_g = up(gate);
        CHECK(baloon::kg::native_qsa_gate_apply(d_out, d_g, n, 0) == cudaSuccess);
        CUOK(cudaDeviceSynchronize());
        const auto got = down(d_out, (size_t)n);
        long bad = 0;
        for (long long i = 0; i < n; ++i) bad += !close(got[i], out[i] * sigm(gate[i]));
        CHECK(bad == 0);
        // contract: gate untouched
        CHECK(down(d_g, (size_t)n) == gate);
        // contract: rejected calls leave the output untouched
        const auto before = down(d_out, (size_t)n);
        CHECK(baloon::kg::native_qsa_gate_apply(d_out, d_g, 0, 0) == cudaErrorInvalidValue);
        CHECK(baloon::kg::native_qsa_gate_apply(nullptr, d_g, n, 0) == cudaErrorInvalidValue);
        CHECK(baloon::kg::native_qsa_gate_apply(d_out, nullptr, n, 0) == cudaErrorInvalidValue);
        if (n > 1) CHECK(baloon::kg::native_qsa_gate_apply(d_out + 1, d_out, n - 1, 0) == cudaErrorInvalidValue);  // partial overlap
        CUOK(cudaDeviceSynchronize());
        CHECK(down(d_out, (size_t)n) == before);
        // contract: an EXACT alias is an in-place gate, out[i] = x[i] * sigmoid(x[i])
        CHECK(baloon::kg::native_qsa_gate_apply(d_out, d_out, n, 0) == cudaSuccess);
        CUOK(cudaDeviceSynchronize());
        const auto self = down(d_out, (size_t)n);
        long bad_self = 0;
        for (long long i = 0; i < n; ++i) bad_self += !close(self[i], before[i] * sigm(before[i]));
        CHECK(bad_self == 0);
        cudaFree(d_out); cudaFree(d_g);
    }
}

void test_native_rms(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 2.f);
    struct Case { int rows, cols; float eps; };
    for (Case c : {Case{1, 64, 1e-6f}, Case{24, 256, 1e-6f}, Case{4, 128, 1e-6f}, Case{5, 130, 1e-5f}, Case{9, 1000, 1e-6f},
                   Case{3, 256, 0.5f}}) {
        std::vector<float> x((size_t)c.rows * c.cols), w(c.cols);
        for (auto& v : x) v = nd(rng);
        for (auto& v : w) v = nd(rng);
        if (c.rows > 2) for (int j = 0; j < c.cols; ++j) x[(size_t)2 * c.cols + j] = 0.f;   // all-zero row: eps keeps it finite
        std::vector<float> ref(x.size());
        for (int r = 0; r < c.rows; ++r) {
            double ss = 0; for (int j = 0; j < c.cols; ++j) ss += (double)x[(size_t)r * c.cols + j] * x[(size_t)r * c.cols + j];
            const double inv = 1.0 / std::sqrt(ss / c.cols + c.eps);
            for (int j = 0; j < c.cols; ++j) ref[(size_t)r * c.cols + j] = (float)(x[(size_t)r * c.cols + j] * inv * w[j]);
        }
        float* d_x = up(x); float* d_w = up(w);
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(d_x, d_w, c.rows, c.cols, c.eps, 0) == cudaSuccess);
        CUOK(cudaDeviceSynchronize());
        const auto got = down(d_x, x.size());
        long bad = 0, nonfinite = 0;
        for (size_t i = 0; i < got.size(); ++i) { bad += !close(got[i], ref[i], 1e-4f, 1e-5f); nonfinite += !std::isfinite(got[i]); }
        if (bad) std::printf("  rms rows=%d cols=%d eps=%g: %ld mismatches\n", c.rows, c.cols, c.eps, bad);
        CHECK(bad == 0);
        CHECK(nonfinite == 0);
        CHECK(down(d_w, w.size()) == w);
        // contract: rejected calls leave x untouched
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(d_x, d_w, 0, c.cols, c.eps, 0) == cudaErrorInvalidValue);
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(d_x, d_w, c.rows, 0, c.eps, 0) == cudaErrorInvalidValue);
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(d_x, d_w, 65536, 65536, c.eps, 0) == cudaErrorInvalidValue);  // rows*cols > INT_MAX
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(nullptr, d_w, c.rows, c.cols, c.eps, 0) == cudaErrorInvalidValue);
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(d_x, nullptr, c.rows, c.cols, c.eps, 0) == cudaErrorInvalidValue);
        CHECK(baloon::kg::native_qsa_rms_norm_weighted(d_x, d_x, c.rows, c.cols, c.eps, 0) == cudaErrorInvalidValue);  // w inside x
        CUOK(cudaDeviceSynchronize());
        CHECK(down(d_x, x.size()) == got);
        cudaFree(d_x); cudaFree(d_w);
    }
}

void test_step_gate(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 3.f);
    for (int64_t n : {(int64_t)1, (int64_t)255, (int64_t)256, (int64_t)6144, (int64_t)70001}) {
        std::vector<float> out(n), gf(n);
        std::vector<uint16_t> gh(n);
        for (auto& v : out) v = nd(rng);
        for (int64_t i = 0; i < n; ++i) { gh[i] = baloon::f16bits::f16_from_f32(nd(rng)); gf[i] = nd(rng); }
        float* d_a = up(out); float* d_b = up(out); uint16_t* d_gh = up(gh); float* d_gf = up(gf);
        CHECK(baloon::qsa_step::qsa_gate_apply(d_a, d_gh, n, nullptr) == 0);
        CHECK(baloon::qsa_step::qsa_gate_apply_f32(d_b, d_gf, n, nullptr) == 0);
        CUOK(cudaDeviceSynchronize());
        const auto a = down(d_a, (size_t)n), b = down(d_b, (size_t)n);
        long bad_a = 0, bad_b = 0;
        for (int64_t i = 0; i < n; ++i) {
            bad_a += !close(a[i], out[i] * sigm(baloon::f16bits::f32_from_f16(gh[i])));
            bad_b += !close(b[i], out[i] * sigm(gf[i]));
        }
        CHECK(bad_a == 0);
        CHECK(bad_b == 0);
        CHECK(baloon::qsa_step::qsa_gate_apply(d_a, d_gh, 0, nullptr) == -1);
        CHECK(baloon::qsa_step::qsa_gate_apply(nullptr, d_gh, n, nullptr) == -1);
        CHECK(baloon::qsa_step::qsa_gate_apply_f32(d_b, nullptr, n, nullptr) == -1);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_gh); cudaFree(d_gf);
    }
}

void test_enable_switch() {
    const bool was = baloon::kg::native_qsa_enabled();
    baloon::kg::native_qsa_set_enabled(false); CHECK(!baloon::kg::native_qsa_enabled());
    baloon::kg::native_qsa_set_enabled(true); CHECK(baloon::kg::native_qsa_enabled());
    baloon::kg::native_qsa_set_enabled(was);
}
}  // namespace

int main() {
    int ndev = 0;
    CUOK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) { std::printf("no GPU device\n"); return 1; }
    CUOK(cudaSetDevice(0));
    cudaDeviceProp p; CUOK(cudaGetDeviceProperties(&p, 0));
    std::printf("device 0: %s (%d devices)\n", p.name, ndev);
    std::mt19937 rng(0xa1c077u);
    test_enable_switch();
    test_native_gate(rng);
    test_native_rms(rng);
    test_step_gate(rng);
    std::printf("%ld checks, %ld failures\n", g_checks, g_fail);
    if (g_fail) { std::printf("UA1C NATIVE QSA GPU TESTS FAILED\n"); return 1; }
    std::printf("UA1C NATIVE QSA GPU TESTS PASSED\n");
    return 0;
}


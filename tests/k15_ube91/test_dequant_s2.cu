// GPU test for unit ube91486083: dequant_bf16.cu (dequant_kernel) and dequant_s2.cu (dequant_s2_kernel).
// Allocates Q2_0 blocks, runs both GPU kernels, compares with a host reference.
#include "../k14gpu_common.h"
#include "baloon/kern_cuda_misc.hpp"

using namespace baloon::kern;

namespace baloon { namespace kern {
cudaError_t dequant_s2(const void* src, float* dst, int64_t n_blocks, cudaStream_t stream);
}}

static void host_dequant_q2_0(const uint8_t* blk, float* out) {
    float d = f_of((uint16_t)(blk[0] | (blk[1] << 8)));
    for (int i = 0; i < 64; ++i) {
        int code = (blk[2 + i / 4] >> (2 * (i % 4))) & 3;
        out[i] = d * (float)(code - 1);
    }
}

static void test_dequant_kernel() {
    Rng r(42);
    const int nb = 7;
    const int64_t n = (int64_t)nb * 64;
    std::vector<uint8_t> w(nb * 18);
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < 18; ++i) w[b * 18 + i] = (uint8_t)r.next();
        uint16_t h = h_of(0.01f + (float)r.uni() * 0.05f);
        w[b * 18 + 0] = (uint8_t)(h & 0xFF);
        w[b * 18 + 1] = (uint8_t)(h >> 8);
    }
    std::vector<float> want(n);
    for (int b = 0; b < nb; ++b) host_dequant_q2_0(&w[b * 18], &want[b * 64]);
    uint8_t* dw = dup(w);
    float* d32 = dalloc<float>(n);
    CHECK(dequant_f32(42, dw, d32, n, 0) == cudaSuccess);
    sync();
    auto got = fetch(d32, (size_t)n);
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) ok &= near_tol(got[i], want[i], 1e-6, 2e-5);
    CHECK(ok);
    if (!ok) std::printf("  dequant_kernel Q2_0 mismatch\n");
    cudaFree(dw); cudaFree(d32);
}

static void test_dequant_s2_kernel() {
    Rng r(99);
    const int nb = 5;
    const int64_t n = (int64_t)nb * 64;
    std::vector<uint8_t> w(nb * 18);
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < 18; ++i) w[b * 18 + i] = (uint8_t)r.next();
        uint16_t h = h_of(0.02f + (float)r.uni() * 0.04f);
        w[b * 18 + 0] = (uint8_t)(h & 0xFF);
        w[b * 18 + 1] = (uint8_t)(h >> 8);
    }
    std::vector<float> want(n);
    for (int b = 0; b < nb; ++b) host_dequant_q2_0(&w[b * 18], &want[b * 64]);
    uint8_t* dw = dup(w);
    float* d32 = dalloc<float>(n);
    CHECK(dequant_s2(dw, d32, nb, 0) == cudaSuccess);
    sync();
    auto got = fetch(d32, (size_t)n);
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) ok &= near_tol(got[i], want[i], 1e-6, 2e-5);
    CHECK(ok);
    if (!ok) std::printf("  dequant_s2_kernel mismatch\n");
    cudaFree(dw); cudaFree(d32);
}

int main() {
    test_dequant_kernel();
    test_dequant_s2_kernel();
    std::printf("%ld checks, %ld failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

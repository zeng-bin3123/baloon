// [unit u30ab07cd05 — S2GemvNaive] implements baloon::kg::s2_gemv (naive wave64, one row per wave)
// s2_gemv.cu - Q2_0 (S2) GEMV with float activations: y[r] = sum_i decode(w[r][i]) * x[i].
// Block layout: 18 bytes per 64 elements (fp16 d + 16 code bytes, value = d * (2-bit code - 1)).
// One wave (64 lanes) per output row; lane l accumulates every 64th element starting at l.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {
constexpr int QK = 64;  // elements per weight block

__global__ void s2_gemv_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= n_out) return;
    const int lane = threadIdx.x & 63;
    const int nb = n_in / QK;
    const uint8_t* rp = w + (size_t)row * nb * 18;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = rp + (size_t)b * 18;
        const float d = kgc::f16_to_f((uint16_t)(p[0] | (p[1] << 8)));
        // 2-bit code for element (b*64 + lane): byte (lane/4), shift 2*(lane%4)
        const int code = (p[2 + lane / 4] >> (2 * (lane % 4))) & 3;
        acc += d * (float)(code - 1) * x[b * QK + lane];
    }
    acc = kgc::wave_sum(acc);
    if (lane == 0) y[row] = acc;
}
}  // namespace

cudaError_t s2_gemv(const uint8_t* w, const float* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (!w || !x || !y || n_in <= 0 || n_in % QK || n_out <= 0) return cudaErrorInvalidValue;
    s2_gemv_kernel<<<(n_out + 3) / 4, 256, 0, s>>>(w, x, y, n_in, n_out);
    return cudaGetLastError();
}
}  // namespace kg
}  // namespace baloon


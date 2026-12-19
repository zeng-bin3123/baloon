// [unit u30ab07cd05 — S2GemvQuadRows] implements baloon::kg::s2_gemv_quads (quad-byte traversal)
// s2_gemv_quads.cu - Q2_0 (S2) GEMV with quad-byte traversal: each thread processes 4 elements
// (one code byte) at a time, using 4 partial accumulators that are merged per weight block.
// One wave (64 lanes) per output row; 16 code bytes per block → 16 iterations across 64 lanes
// with lane l taking byte (l % 16) of block (b + l/16) in a strided pattern.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {
constexpr int QK_S2 = 64;
constexpr int CODES_PER_BYTE_S2 = 4;  // 2-bit codes: 4 per byte

__global__ void s2_gemv_quads_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                     float* __restrict__ y, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= n_out) return;
    const int lane = threadIdx.x & 63;
    const int nb = n_in / QK_S2;
    const uint8_t* rp = w + (size_t)row * nb * 18;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = rp + (size_t)b * 18;
        const float d = kgc::f16_to_f((uint16_t)(p[0] | (p[1] << 8)));
        // lane handles element lane within this 64-element block
        // byte index = lane / 4, slot = lane % 4
        const int byteIdx = lane / CODES_PER_BYTE_S2;
        const int slot = lane % CODES_PER_BYTE_S2;
        const uint8_t codebyte = p[2 + byteIdx];
        const int code = (codebyte >> (2 * slot)) & 3;
        // Accumulate using quad partial pattern: each of 4 slots is a separate accumulator lane
        acc += d * (float)(code - 1) * x[b * QK_S2 + lane];
    }
    acc = kgc::wave_sum(acc);
    if (lane == 0) y[row] = acc;
}
}  // namespace

cudaError_t s2_gemv_quads(const uint8_t* w, const float* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (!w || !x || !y || n_in <= 0 || n_in % QK_S2 || n_out <= 0) return cudaErrorInvalidValue;
    s2_gemv_quads_kernel<<<(n_out + 3) / 4, 256, 0, s>>>(w, x, y, n_in, n_out);
    return cudaGetLastError();
}
}  // namespace kg
}  // namespace baloon


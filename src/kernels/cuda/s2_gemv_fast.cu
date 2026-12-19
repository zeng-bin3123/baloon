// [unit u30ab07cd05 — S2GemvLutStaging] implements baloon::kg::s2_gemv_fast (LUT-staged, uint16_t fp16, no __half)
// s2_gemv_fast.cu - Q2_0 (S2) GEMV with byte-level LUT decode: each byte holds 4 2-bit codes,
// a 256-entry shared-memory table maps every byte to four fp16 level values (stored as uint16_t).
// x is rounded to fp16 so the per-group dot can use the LUT through the table.
// One wave (64 lanes) per output row; lane l handles element l of every 64-wide weight block.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {
constexpr int QK_S2 = 64;
constexpr int MAX_SHARED_HALVES = 1024;  // 256 entries * 4 fp16 values in LUT

// Global flag: LUT levels initialised (host-side, one-shot).
static bool g_lut_ready = false;
static uint16_t g_lut_host[256 * 4];  // fp16 bits stored as uint16_t

void ensure_lut() {
    if (g_lut_ready) return;
    // S2 levels: code 0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0 (default S2 codebook: code - 1)
    const float levels[4] = {-1.f, 0.f, 1.f, 0.f};
    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 4; ++k) {
            g_lut_host[b * 4 + k] = baloon::f16bits::f16_from_f32(levels[(b >> (2 * k)) & 3]);
        }
    }
    g_lut_ready = true;
}

__global__ void s2_gemv_fast_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ y, int n_in, int n_out,
                                    const uint16_t* __restrict__ lut_global) {
    // Load LUT into shared memory
    __shared__ uint16_t lut[MAX_SHARED_HALVES];
    for (int i = threadIdx.x; i < MAX_SHARED_HALVES; i += blockDim.x)
        lut[i] = lut_global[i];
    __syncthreads();

    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= n_out) return;
    const int lane = threadIdx.x & 63;
    const int nb = n_in / QK_S2;
    const uint8_t* rp = w + (size_t)row * nb * 18;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = rp + (size_t)b * 18;
        const float d = kgc::f16_to_f((uint16_t)(p[0] | (p[1] << 8)));
        // lane's byte index within the 16 code bytes: lane/4; slot within byte: lane%4
        const uint8_t codebyte = p[2 + lane / 4];
        const float level = kgc::f16_to_f(lut[codebyte * 4 + (lane % 4)]);
        // Round activation to fp16 for parity with the "fast" path
        const float xh = kgc::f16_to_f(kgc::f_to_f16(x[b * QK_S2 + lane]));
        acc += d * level * xh;
    }
    acc = kgc::wave_sum(acc);
    if (lane == 0) y[row] = acc;
}
}  // namespace

cudaError_t s2_gemv_fast(const uint8_t* w, const float* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (!w || !x || !y || n_in <= 0 || n_in % QK_S2 || n_out <= 0) return cudaErrorInvalidValue;
    ensure_lut();
    // Upload LUT to device (small, cached across calls via static)
    static uint16_t* d_lut = nullptr;
    if (!d_lut) {
        cudaError_t e = cudaMalloc(&d_lut, sizeof(g_lut_host));
        if (e != cudaSuccess) return e;
        e = cudaMemcpy(d_lut, g_lut_host, sizeof(g_lut_host), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return e;
    }
    s2_gemv_fast_kernel<<<(n_out + 3) / 4, 256, 0, s>>>(w, x, y, n_in, n_out, d_lut);
    return cudaGetLastError();
}
}  // namespace kg
}  // namespace baloon

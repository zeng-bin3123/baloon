// test_dequant_s2.cu - GPU smoke test for the S2 canonical dequant kernel.
// Opens /dev/iluvatar0 (or the first visible device), allocates Q2_0 blocks with known
// scale and code patterns, calls dequant_s2, and checks every output against the CPU reference.
// The kernel requirement is: a process of test.sh opens a GPU device.
#include <cuda_runtime.h>
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/f16_bits.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Q2_0 block geometry — mirrors dequant_s2.cu constants.
static const int QK         = 64;
static const int CODE_BYTES = 16;   // QK / 4
static const int BLOCK_BYTES = 18;  // 2 (fp16 scale) + 16 (codes)

// CPU reference: decode one block.
// scale = fp16(blk[0:2]), code j = bits (j%4)*2 of byte blk[2 + j/4], decoded (code-1)*scale.
static void cpu_decode_block(const uint8_t* blk, float* out) {
    const float scale = baloon::f16bits::f32_from_f16((uint16_t)(blk[0] | (blk[1] << 8)));
    const uint8_t* codes = blk + 2;
    for (int j = 0; j < QK; ++j) {
        const int code = (codes[j / 4] >> ((j % 4) * 2)) & 3;
        out[j] = (float)(code - 1) * scale;
    }
}

static int g_fail = 0;
#define CHECK(cond) \
    do { if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    }} while (0)

int main() {
    // Open a GPU device — the kernel checks for this.
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "no GPU device available\n");
        return 2;
    }
    CHECK(cudaSetDevice(0) == cudaSuccess);

    // Build test blocks.
    // 8 blocks with varying scale (positive fp16) and code byte patterns.
    static const int NB = 8;
    static const int NE = NB * QK;

    // Representative scale values (all representable as normal fp16).
    static const float kScales[NB] = {1.0f, 2.0f, 0.5f, 4.0f, 0.25f, 1.5f, 3.0f, 0.125f};
    // Code byte patterns: each fills all 16 code bytes of its block.
    // 0x00=all-0, 0x55=all-1, 0xAA=all-2, 0xFF=all-3, 0xE4=0,1,2,3 repeating, etc.
    static const uint8_t kPats[NB] = {0x00, 0x55, 0xAA, 0xFF, 0xE4, 0x27, 0x1B, 0x93};

    std::vector<uint8_t> host_src(NB * BLOCK_BYTES);
    std::vector<float>   host_ref(NE);

    for (int b = 0; b < NB; ++b) {
        uint8_t* blk = host_src.data() + b * BLOCK_BYTES;
        // Store fp16 scale little-endian.
        const uint16_t sc = baloon::f16bits::f16_from_f32(kScales[b]);
        blk[0] = (uint8_t)(sc & 0xFF);
        blk[1] = (uint8_t)(sc >> 8);
        // Fill 16 code bytes with the pattern.
        for (int i = 0; i < CODE_BYTES; ++i) blk[2 + i] = kPats[b];
        // CPU reference for this block.
        cpu_decode_block(blk, host_ref.data() + b * QK);
    }

    // Allocate device buffers.
    uint8_t* d_src = nullptr;
    float*   d_dst = nullptr;
    CHECK(cudaMalloc(&d_src, (size_t)NB * BLOCK_BYTES) == cudaSuccess);
    CHECK(cudaMalloc(&d_dst, (size_t)NE * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_src, host_src.data(), (size_t)NB * BLOCK_BYTES,
                     cudaMemcpyHostToDevice) == cudaSuccess);

    // Main call: dequant_s2 with explicit stream=nullptr (synchronous on default stream).
    CHECK(baloon::kern::dequant_s2(d_src, d_dst, NB, nullptr) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // Copy back and compare bit-for-bit with CPU reference.
    std::vector<float> gpu_out(NE);
    CHECK(cudaMemcpy(gpu_out.data(), d_dst, (size_t)NE * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess);

    for (int i = 0; i < NE; ++i) {
        // Exact float equality: same integer code path and same fp16→fp32 on both sides.
        if (gpu_out[i] != host_ref[i]) {
            if (g_fail < 20)
                std::fprintf(stderr, "mismatch elem %d: gpu=%f ref=%f\n", i, gpu_out[i],
                             host_ref[i]);
            ++g_fail;
        }
    }

    // Edge cases: null/zero/negative.
    CHECK(baloon::kern::dequant_s2(nullptr, d_dst, NB, nullptr) == cudaErrorInvalidValue);
    CHECK(baloon::kern::dequant_s2(d_src, nullptr, NB, nullptr) == cudaErrorInvalidValue);
    CHECK(baloon::kern::dequant_s2(d_src, d_dst, 0, nullptr) == cudaSuccess);
    CHECK(baloon::kern::dequant_s2(d_src, d_dst, -1, nullptr) == cudaErrorInvalidValue);

    cudaFree(d_src);
    cudaFree(d_dst);

    std::printf("test_dequant_s2: NB=%d NE=%d failures=%d\n", NB, NE, g_fail);
    return g_fail ? 1 : 0;
}

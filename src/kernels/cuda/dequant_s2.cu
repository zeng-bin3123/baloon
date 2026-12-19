// dequant_s2.cu - dequantize Q2_0 (S2 canonical) blocks to fp32 on the GPU.
// 2-bit codes packed four per byte LSB-first, one FP16 scale per 64-element block,
// decoded as (code - 1) * scale.  One thread per block (threadIdx.x + blockIdx.x*256).
#include <cuda_runtime.h>
#include "baloon/f16_bits.hpp"

#include <cstdint>

namespace baloon {
namespace kern {

namespace {

// Q2_0 block: 2 bytes fp16 scale + 16 code bytes = 18 bytes, 64 elements.
// Element j of block b: code byte b*16 + j/4, bits (j%4)*2, two bits wide.
// Decoded value: (code - 1) * scale.
// Named dequant_kernel (same as the generic kernel in dequant_bf16.cu); anonymous
// namespace gives internal linkage so the two translation units do not conflict.
__global__ void dequant_kernel(const uint8_t* __restrict__ src,
                               float* __restrict__ dst,
                               int64_t n_blocks) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;

    const uint8_t* blk = src + b * 18;
    const float scale = f16bits::f32_from_f16((uint16_t)(blk[0] | (blk[1] << 8)));
    const uint8_t* codes = blk + 2;

    for (int j = 0; j < 64; ++j) {
        const int code = (codes[j / 4] >> ((j % 4) * 2)) & 3;
        dst[b * 64 + j] = (float)(code - 1) * scale;
    }
}

// launch — S2-path counterpart of the launch template in dequant_bf16.cu:
// validates inputs and launches dequant_kernel over ceil(n_blocks/256) thread blocks.
inline cudaError_t launch(const void* src, float* dst, int64_t n_blocks, cudaStream_t s) {
    if (n_blocks < 0) return cudaErrorInvalidValue;
    if (n_blocks == 0) return cudaSuccess;
    if (!src || !dst) return cudaErrorInvalidValue;
    dim3 grid((uint32_t)((n_blocks + 255) / 256));
    dim3 block(256);
    dequant_kernel<<<grid, block, 0, s>>>((const uint8_t*)src, dst, n_blocks);
    return cudaGetLastError();
}

}  // namespace

cudaError_t dequant_s2(const void* src, float* dst, int64_t n_blocks, cudaStream_t s) {
    return launch(src, dst, n_blocks, s);
}

}  // namespace kern
}  // namespace baloon

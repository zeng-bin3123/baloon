// bf16_bits.hpp - reference bf16/fp32 bit-level conversions used by parity tests.
// REF_BF16_HD: host+device annotation for CUDA/HIP build targets.
// bf16_from_f32(uint32_t bits): round f32 bit pattern to bf16 bits (round-to-nearest-even).
// f32_from_bf16(uint16_t h):   exact widening of a bf16 bit pattern to f32 bits (h << 16).
#pragma once
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIP__) || defined(__CUDA__)
#define REF_BF16_HD __host__ __device__
#else
#define REF_BF16_HD
#endif

namespace ref {
namespace kernels {

// bf16_from_f32: round f32 bit pattern to bf16 (round-to-nearest-even).
REF_BF16_HD inline uint16_t bf16_from_f32(uint32_t bits) {
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u);
}

// f32_from_bf16: exact widening (bf16 is the top 16 bits of f32).
REF_BF16_HD inline uint32_t f32_from_bf16(uint16_t h) {
    return static_cast<uint32_t>(h) << 16u;
}

}  // namespace kernels
}  // namespace ref

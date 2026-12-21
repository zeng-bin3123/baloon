// qwen35_bf16.hpp - the bf16 rounding of a projection's input. The implementation (Qwen3_5MoeForCausalLM in bf16) holds
// every Linear's input as a bf16 tensor; the port keeps f32 activations and rounds the input of each projection the same
// way: to_bf16_kernel (kg::f32_to_bf16_bulk, ties to even, as torch's f32 -> bf16) then dequant_kernel (kern::dequant_f32,
// BF16 type 30) back to f32, whose values are then exactly the bf16 ones.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "baloon/kern_cuda_misc.hpp"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace qwen35 {
// x[0..n) = bf16(x[0..n)), held as f32; bits holds n uint16 of scratch.
inline cudaError_t round_bf16_inplace(float* x, uint16_t* bits, long long n, cudaStream_t s) {
    cudaError_t e = kg::f32_to_bf16_bulk(x, bits, n, s);
    if (e == cudaSuccess) e = kern::dequant_f32(30, bits, x, n, s);
    return e;
}
}  // namespace qwen35
}  // namespace baloon

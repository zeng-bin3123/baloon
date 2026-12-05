// q35_moe.cu — definitions of moe_scratch_bytes() and moe_step() declared in
// include/baloon/q35_moe.hpp (moe conversation 5bd7e7a8).
// Uses the fixed Qwen3.5-MoE dimensions and bf16_moe_block from moe_bf16.hpp.
#define QSA_NO_GLOBAL_CONSTS 1
#include <cuda_runtime.h>
#include "baloon/q35_moe.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/moe_bf16.hpp"

namespace baloon {
namespace q35 {

static constexpr baloon::kg::MoeBf16Dims kMoeDims{
    kMoeHidden, kMoeNExpert, kMoeTopK, kMoeFF, kMoeSharedFF
};

size_t moe_scratch_bytes() {
    return baloon::kg::bf16_moe_block_scratch_bytes(kMoeDims);
}

cudaError_t moe_step(const baloon::kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s) {
    return baloon::kg::bf16_moe_block(w, kMoeDims, xn_dev, out_dev,
                                     scratch.buf, scratch.bytes, s);
}

}  // namespace q35
}  // namespace baloon

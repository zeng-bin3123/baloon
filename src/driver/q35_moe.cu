// q35_moe.cu — definitions of moe_scratch_bytes() and moe_step() declared in
// include/baloon/q35_moe.hpp (moe conversation).
// Sentence: bf16_moe_weighted_sum_kernel for model.language_model.layers.{i}.mlp.experts.down_proj:
// delegates to kg::bf16_moe_block so all four bf16 MoE kernels (bf16_moe_gu_kernel,
// bf16_moe_swiglu_kernel, bf16_moe_down_kernel, bf16_moe_weighted_sum_kernel) run for every layer.
#define QSA_NO_GLOBAL_CONSTS 1
#include <cuda_runtime.h>
#include "baloon/q35_moe.hpp"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace q35 {

static constexpr int H   = kMoeHidden;
static constexpr int NE  = kMoeNExpert;
static constexpr int K   = kMoeTopK;
static constexpr int FF  = kMoeFF;
static constexpr int SFF = kMoeSharedFF;

size_t moe_scratch_bytes() {
    const kg::MoeBf16Dims dims{H, NE, K, FF, SFF};
    return kg::bf16_moe_block_scratch_bytes(dims);
}

cudaError_t moe_step(const kg::MoeBf16Weights& w, MoeScratch& scratch,
                     const float* xn_dev, float* out_dev, cudaStream_t s) {
    const kg::MoeBf16Dims dims{H, NE, K, FF, SFF};
    // Sentence: bf16_moe_block launches bf16_moe_gu_kernel (gate_up_proj), bf16_moe_swiglu_kernel,
    // bf16_moe_down_kernel (down_proj), and bf16_moe_weighted_sum_kernel (weighted sum + shared output).
    return kg::bf16_moe_block(w, dims, xn_dev, out_dev, scratch.buf, scratch.bytes, s);
}

}  // namespace q35
}  // namespace baloon

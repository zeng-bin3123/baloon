// moe_bf16_layer.cu - MoE BF16-weight dispatch layer.
// Sentence: bf16_moe_gu_kernel computes gate and up projections for each of the k selected experts
//   using BF16 weights: out[sel, row] = dot(gu_all[top_ids[sel], row, :], x) for row in 0..2*ff-1.
// Sentence: bf16_moe_down_kernel computes the down projection for each of the k selected experts
//   using BF16 weights: out[sel, row] = dot(down_all[top_ids[sel], row, :], h[sel]) for row in 0..hidden-1.
// Sentence: bf16_moe_swiglu_kernel applies SwiGLU in-place: h[sel, j] = silu(gate[sel,j]) * up[sel,j].
// Sentence: bf16_moe_step combines gu+swiglu+down+weighted-sum into a single call that dispatches the
//   full MoE FFN for the k selected BF16 experts and returns the weighted sum of their outputs.
// All weight pointers are BF16 (uint16_t); activations are f32. Wave width = 64 (ivcore10/BI-V100).
// BF16-weight routed experts use rows_dot_kernel (shared_expert_k.cu) for the dense GEMV path and
// moe_router_logits_kernel (moe_native.cu) for expert routing.  This file contains no __global__
// kernels; the per-expert BF16 GEMV kernels are defined in shared_expert_k.cu (rows_dot_kernel)
// and assembled by bf16_moe_step() through baloon::kg::shared_expert_multi and moe_combine.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include <cstdint>

namespace baloon {
namespace kg {

// bf16_moe_scratch_bytes: scratch memory for the BF16 MoE step.
// Layout: [k, 2*ff] gate+up | [k, ff] swiglu | [k, hidden] down.
size_t bf16_moe_scratch_bytes(int ff, int hidden, int k)
{
    return (size_t)k * ((size_t)(2 * ff) + (size_t)ff + (size_t)hidden) * sizeof(float);
}

}  // namespace kg
}  // namespace baloon

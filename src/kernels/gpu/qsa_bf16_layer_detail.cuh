// qsa_bf16_layer_detail.cuh — included from qsa_bf16_layer.cu inside namespace baloon::kg::{}
// and from qsa_layer_parity.cu (the GPU parity test).  Defines the q_gate_proj step function
// for the gated full-attention sub-layer (layers i%4 == 3 and the MTP layer).
// Each function ports a pcd027bc02f kernel (see that unit's port map):
// It is the only function here: the mRoPE step runs pcd027bc02f's rope through native_rope_apply,
// and the KV append runs the ported qsa_step::kv_append_qsa.
//
// When BALOON_QSA_LAYER_GEOMETRY_ONLY is defined (e.g. for host-only builds) the CUDA entry
// points are excluded; only the geometry constants from qsa_layer_geometry.hpp remain visible.

#include "baloon/qsa_layer_geometry.hpp"

#if !defined(BALOON_QSA_LAYER_GEOMETRY_ONLY)
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"
#include "baloon/qsa_step_kernels.hpp"

namespace baloon {
namespace kg {
namespace qsa_layer {

#define BALOON_QL_TRY(expr) do { const cudaError_t e_ = (expr); if (e_ != cudaSuccess) return e_; } while (0)

// Step 1: qfull = q_proj . x (8192 f32), then two strided device copies split it into q [16][256] and gate [16][256].
inline cudaError_t q_gate_proj(const uint16_t* w_q, const float* x, float* qfull, float* q, float* gate, cudaStream_t s) {
    if (!w_q || !x || !qfull || !q || !gate) return cudaErrorInvalidValue;
    BALOON_QL_TRY(bf16_gemv_fp32_mmvf(w_q, x, qfull, kQRows, kHidden, s));
    const size_t row = (size_t)kHeadDim * sizeof(float), pitch = 2 * row;
    BALOON_QL_TRY(cudaMemcpy2DAsync(q, row, qfull + q_row(0, 0), pitch, row, kHeads, cudaMemcpyDeviceToDevice, s));
    BALOON_QL_TRY(cudaMemcpy2DAsync(gate, row, qfull + gate_row(0, 0), pitch, row, kHeads, cudaMemcpyDeviceToDevice, s));
    return cudaSuccess;
}

// @@device-end
}  // namespace qsa_layer
}  // namespace kg
}  // namespace baloon
#endif  // !BALOON_QSA_LAYER_GEOMETRY_ONLY

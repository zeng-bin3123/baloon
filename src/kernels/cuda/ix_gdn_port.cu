// ix_gdn_port.cu — file-scope port entry points for the gated-delta-net kernels.
// Port of Ref src/kernels/cuda/gdn.cu: gdn_step, gdn_l2_norm, gdn_beta_gate, gdn_out_norm.
// Each entry point launches the kernel the GDN units ported into src/kernels/gpu/gdn_core.cu (baloon::kg::gdn_step,
// gdn_l2_norm, gdn_beta_gate, gdn_out_norm) on the caller's stream rather than a second copy of it, and returns its result.
#include <cuda_runtime.h>
#include "baloon/kg_kernels.hpp"

cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
                     const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s = 0) {
    if (S <= 0 || h_k <= 0 || h_v <= 0 || S > 128) return cudaErrorInvalidValue;
    return baloon::kg::gdn_step(state, q, k, v, gate, beta, o, S, h_k, h_v, s);
}
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s = 0) {
    if (rows <= 0 || cols <= 0 || cols > 1024) return cudaErrorInvalidValue;
    return baloon::kg::gdn_l2_norm(x, rows, cols, eps, s);
}
cudaError_t gdn_beta_gate(float* beta, int h_v, cudaStream_t s = 0) {
    if (beta == nullptr || h_v <= 0) return cudaErrorInvalidValue;
    return baloon::kg::gdn_beta_gate(beta, h_v, s);
}
cudaError_t gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int h_v, int S,
                         float eps, cudaStream_t s = 0) {
    if (h_v <= 0 || S <= 0) return cudaErrorInvalidValue;
    return baloon::kg::gdn_out_norm(o, z, ssm_norm, y, h_v, S, eps, s);
}

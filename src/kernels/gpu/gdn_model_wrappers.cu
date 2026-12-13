// gdn_model_wrappers.cu - host-side C launchers that call the ported multi-token GDN kernels.
// Called from src/model/generate_model.cu without exposing __global__ declarations there.
// The actual kernel bodies are defined in src/kernels/gpu/verify_window_kernels.cu.
#include <cuda_runtime.h>
#include <cstdint>

namespace baloon { namespace vwin {
// Forward declarations of the ported public-name kernels
__global__ void gdn_conv_l2_multi_kernel(const float* x, const float* hist, const float* w, float* out,
                                          int T, int C, int hk, float eps);
__global__ void gdn_ab_multi_kernel(const float* xin, const float* wab, const float* dt, const float* a,
                                     float* gate, float* beta, int D, int hv);
__global__ void gdn_step_norm_multi_kernel(float* state, const float* q, const float* k, const float* v,
                                           const float* gate, const float* beta, const float* nw,
                                           float* out, int T, int hk, int hv, float scale, float eps,
                                           const int32_t* n_keep, int t_out_begin);
}} // namespace baloon::vwin

extern "C" {

void gdn_conv_l2_multi_launch(const float* x, const float* hist, const float* w, float* out,
                               int T, int C, int hk, float eps) {
    int blocks = (int)(((long long)T * C + 255) / 256);
    baloon::vwin::gdn_conv_l2_multi_kernel<<<blocks, 256>>>(x, hist, w, out, T, C, hk, eps);
}

void gdn_ab_multi_launch(const float* xin, const float* wab, const float* dt, const float* a,
                          float* gate, float* beta, int T, int D, int hv) {
    int ab_x = (2 * hv + 7) / 8;
    baloon::vwin::gdn_ab_multi_kernel<<<dim3(ab_x, T), 256>>>(xin, wab, dt, a, gate, beta, D, hv);
}

void gdn_step_norm_multi_launch(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, const float* nw, float* out,
                                 int T, int hk, int hv, float scale, float eps,
                                 const int32_t* n_keep, int t_out_begin) {
    baloon::vwin::gdn_step_norm_multi_kernel<<<hv, 4 * 128>>>(
        state, q, k, v, gate, beta, nw, out, T, hk, hv, scale, eps, n_keep, t_out_begin);
}

} // extern "C"

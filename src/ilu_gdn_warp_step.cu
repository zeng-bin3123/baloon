// ilu_gdn_warp_step.cu - baloon::ilu_gdn::step, the gated delta-net SSM step for BI-V100, on pcd027bc02f's ported kernels.
// Defines no kernel. The recurrence runs pcd027bc02f's `step` kernel (src/kernels/gpu/gdn_native.cu) through
// kg::native_gdn_step: state [128][h_v][128] f32, value head h reads q/k head h % h_k,
//   s *= exp(gate[h]); d = (v - <s,k>) * beta[h]; s += k * d; out = <s,q>.
// The caller's output scale is then applied by pcd027bc02f's scale_kernel (kg::scale_inplace): out *= scale.
// The kg launchers are referenced weakly: a program linking the ilu objects without src/kernels/gpu gets kInvalid from
// step instead of an unresolved symbol at link time.
#include <cuda_runtime.h>
#include "baloon/ilu_gdn_kernels.hpp"

namespace baloon {
namespace kg {
cudaError_t native_gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
                            const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s) __attribute__((weak));
cudaError_t scale_inplace(float* y, float a, long long n, cudaStream_t s) __attribute__((weak));
}  // namespace kg

namespace ilu_gdn {

int step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
         float* out, int S, int h_k, int h_v, float scale, void* stream) {
    if (S != native_gdn::kS || h_k <= 0 || h_v <= 0 || h_v % h_k != 0 || h_v > native_gdn::kMaxGridY) return kInvalid;
    const uint64_t hk = (uint64_t)h_k, hv = (uint64_t)h_v;
    const Region rg[] = {
        region(state, 128ull * 128ull * hv * 4ull, true),
        region(out, 128ull * hv * 4ull, true),
        region(q, 128ull * hk * 4ull, false),
        region(k, 128ull * hk * 4ull, false),
        region(v, 128ull * hv * 4ull, false),
        region(gate, hv * 4ull, false),
        region(beta, hv * 4ull, false),
    };
    if (!regions_ok(rg, sizeof(rg) / sizeof(rg[0]))) return kInvalid;
    if (!kg::native_gdn_step || !kg::scale_inplace) return kInvalid;
    const cudaStream_t s = (cudaStream_t)stream;
    cudaError_t e = kg::native_gdn_step(state, q, k, v, gate, beta, out, S, h_k, h_v, s);
    if (e == cudaSuccess && scale != 1.0f) e = kg::scale_inplace(out, scale, (long long)(hv * 128ull), s);
    return e == cudaSuccess ? kOk : (int)e;
}

}  // namespace ilu_gdn
}  // namespace baloon

// ilu_gdn_prep.cu - GDN preprocessing entry points for BI-V100 (ivcore10): causal conv1d + SiLU with a 3-deep history,
// per-row L2 norm over 128-wide rows, beta sigmoid and the gated output RMSNorm.
// The entry points keep this unit's argument checks (count_ok, region overlap rules) and launch the kernels unit
// pcd027bc02f ported from src/kernels/cuda/native_gdn_preprocess.cu, so each reference kernel has one implementation
// in the tree and this file defines none:
//   beta_sigmoid  -> kg::native_gdn_beta_gate  (beta_sigmoid,  src/kernels/gpu/gdn_native_pre.cu)
//   conv_silu     -> kg::native_gdn_conv_silu  (conv_silu,     src/kernels/gpu/gdn_native_pre.cu)
//   row_norm      -> kg::native_gdn_l2_norm    (l2_norm,       src/kernels/gpu/gdn_native_pre.cu)
//   out_rms_gate  -> kg::native_gdn_out_norm   (out_norm,      src/kernels/gpu/gdn_native_pre.cu)
// The two kernels no model path launches — the softplus gate scaled by a precomputed a_neg, and the unweighted
// 128-wide RMS row norm — live in tests/common/ilu_gdn_test_kernels.cuh with the tests that alone launch them.
#include <cuda_runtime.h>
#include "baloon/ilu_gdn_kernels.hpp"
#include "ilu_gdn_shfl.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace ilu_gdn {
namespace {

constexpr int kRow = native_gdn_pre::kS;  // 128

// This unit's return contract: kOk, kInvalid for refused arguments, else the cudaError_t of the launch.
int status(cudaError_t e) { return e == cudaSuccess ? kOk : e == cudaErrorInvalidValue ? kInvalid : (int)e; }

}  // namespace

// _ilu_gdn_gate_kernel: port of src/kernels/cuda/elementwise.cu gdn_gate_kernel.
// Sentence: g[h] = -exp(a_log[h]) * softplus(alpha[h] + dt_bias[h]) for each of the n value heads.
// Parameter list identical to pcd027bc02f's port (ew_ops.cu gdn_gate_kernel):
//   (const float*, const float*, const float*, float*, int)
__global__ void _ilu_gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ a_log,
                                     const float* __restrict__ dt_bias, float* __restrict__ g, int n) {
    const int h = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (h >= n) return;
    const float v = alpha[h] + dt_bias[h];
    const float sp = v > 20.f ? v : log1pf(expf(v));
    g[h] = -expf(a_log[h]) * sp;
}

int conv_silu(float* hist, const float* x, const float* w, float* out, int channels, void* stream) {
    if (!native_gdn_pre::count_ok(channels)) return kInvalid;
    constexpr int dc = 4;  // history depth 3 + current 1
    const uint64_t c = (uint64_t)channels;
    const Region rg[] = {region(hist, c * 12, true), region(out, c * 4, true), region(x, c * 4, false),
                         region(w, c * 16, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    return status(kg::native_gdn_conv_silu(hist, x, w, out, channels, dc, (cudaStream_t)stream));
}

int row_norm(float* x, int rows, float eps, void* stream) {
    if (!native_gdn_pre::count_ok(rows)) return kInvalid;
    const Region rg[] = {region(x, (uint64_t)rows * kRow * 4, true)};
    if (!regions_ok(rg, 1)) return kInvalid;
    return status(kg::native_gdn_l2_norm(x, rows, kRow, eps, (cudaStream_t)stream));
}

int beta_sigmoid(const float* raw, float* out, int n, void* stream) {
    if (!native_gdn_pre::count_ok(n)) return kInvalid;
    const Region rg[] = {region(out, (uint64_t)n * 4, true), region(raw, (uint64_t)n * 4, false)};
    if (!regions_ok(rg, 2)) return kInvalid;
    const cudaStream_t s = (cudaStream_t)stream;
    const cudaError_t e = cudaMemcpyAsync(out, raw, (uint64_t)n * 4, cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return (int)e;
    return status(kg::native_gdn_beta_gate(out, n, s));
}

int out_rms_gate(const float* o, const float* z, const float* w, float* y, int rows, float eps, void* stream) {
    if (!native_gdn_pre::count_ok(rows)) return kInvalid;
    const uint64_t rb = (uint64_t)rows * kRow * 4;
    const Region rg[] = {region(y, rb, true), region(o, rb, false), region(z, rb, false),
                         region(w, (uint64_t)kRow * 4, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    return status(kg::native_gdn_out_norm(o, z, w, y, rows, eps, (cudaStream_t)stream));
}

}  // namespace ilu_gdn
}  // namespace baloon

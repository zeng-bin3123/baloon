// ilu_gdn_prep.cu - GDN preprocessing entry points for BI-V100 (ivcore10): causal conv1d + SiLU with a 3-deep history,
// per-row L2 / RMS norms over 128-wide rows, beta sigmoid, softplus gate and the gated output RMSNorm.
// The entry points keep this unit's argument checks (count_ok, region overlap rules) and launch the kernels unit
// pcd027bc02f ported from src/kernels/cuda/native_gdn_preprocess.cu and src/kernels/cuda/elementwise.cu, so each
// reference kernel has one implementation in the tree:
//   beta_sigmoid  -> kg::native_gdn_beta_gate  (beta_sigmoid,  src/kernels/gpu/gdn_native_pre.cu)
//   conv_silu     -> kg::native_gdn_conv_silu  (conv_silu,     src/kernels/gpu/gdn_native_pre.cu)
//   row_norm L2   -> kg::native_gdn_l2_norm    (l2_norm,       src/kernels/gpu/gdn_native_pre.cu)
//   row_norm RMS  -> kg::rms_norm_weighted     (rms_norm_weighted_kernel with unit weights, src/kernels/gpu/ew_ops.cu)
//   out_rms_gate  -> kg::native_gdn_out_norm   (out_norm,      src/kernels/gpu/gdn_native_pre.cu)
// gdn_gate_kernel (out = softplus(alpha + bias) * a_neg) stays here: pcd027bc02f's gdn_gate_kernel takes A_log, not
// a_neg = -exp(A_log), so its parameter list cannot be reused for this entry point.
#include <cuda_runtime.h>
#include "baloon/ilu_gdn_kernels.hpp"
#include "ilu_gdn_shfl.cuh"
#include "baloon/kg_kernels.hpp"

#include <map>
#include <mutex>

namespace baloon {
namespace ilu_gdn {
namespace {

constexpr int kThreads = native_gdn_pre::kThreads;  // 256
constexpr int kRow = native_gdn_pre::kS;            // 128

inline int blocks_for(int n) { return (n + kThreads - 1) / kThreads; }

// 128 unit weights on the current device (the RMS row norm is rms_norm_weighted with w = 1); nullptr on failure.
const float* unit_weights() {
    static std::mutex mu;
    static std::map<int, float*> per_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    float*& w = per_dev[dev];
    if (!w) {
        float h[kRow];
        for (int i = 0; i < kRow; ++i) h[i] = 1.0f;
        float* d = nullptr;
        if (cudaMalloc(&d, sizeof h) != cudaSuccess) return nullptr;
        if (cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); return nullptr; }
        w = d;
    }
    return w;
}

// This unit's return contract: kOk, kInvalid for refused arguments, else the cudaError_t of the launch.
int status(cudaError_t e) { return e == cudaSuccess ? kOk : e == cudaErrorInvalidValue ? kInvalid : (int)e; }

}  // namespace

int conv_silu(float* hist, const float* x, const float* w, float* out, int channels, void* stream) {
    if (!native_gdn_pre::count_ok(channels)) return kInvalid;
    constexpr int dc = 4;  // history depth 3 + current 1
    const uint64_t c = (uint64_t)channels;
    const Region rg[] = {region(hist, c * 12, true), region(out, c * 4, true), region(x, c * 4, false),
                         region(w, c * 16, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    return status(kg::native_gdn_conv_silu(hist, x, w, out, channels, dc, (cudaStream_t)stream));
}

int row_norm(float* x, int rows, float eps, bool rms, void* stream) {
    if (!native_gdn_pre::count_ok(rows)) return kInvalid;
    const Region rg[] = {region(x, (uint64_t)rows * kRow * 4, true)};
    if (!regions_ok(rg, 1)) return kInvalid;
    const cudaStream_t s = (cudaStream_t)stream;
    if (!rms) return status(kg::native_gdn_l2_norm(x, rows, kRow, eps, s));
    const float* ones = unit_weights();
    if (!ones) return (int)cudaErrorMemoryAllocation;
    return status(kg::rms_norm_weighted(x, ones, x, rows, kRow, eps, s));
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

// ilu_gdn_test_kernels.cuh - kernels only the GDN tests launch: the softplus gate scaled by a per-head negative
// multiplier, and the unweighted 128-wide RMS row norm. The model's decode path computes the gate from A_log
// (kg::native_gdn_gate) and normalises rows with kg::native_gdn_l2_norm, so these two stay with the tests that
// check them (tests/gpu_unit6/test_ilu_gdn.cu, tests/k39_integration/elementwise_parity.cu).
#pragma once
#include <cuda_runtime.h>
#include "baloon/ilu_gdn_kernels.hpp"

namespace ilu_gdn_test {
using baloon::ilu_gdn::kInvalid;
using baloon::ilu_gdn::kSoftplusThreshold;
using baloon::ilu_gdn::Region;
using baloon::ilu_gdn::region;
using baloon::ilu_gdn::regions_ok;
namespace npre = baloon::native_gdn_pre;

static __global__ void gate_from_alpha_kernel(const float* __restrict__ alpha, const float* __restrict__ bias,
                                              const float* __restrict__ a_neg, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = alpha[i] + bias[i];
    out[i] = (v > kSoftplusThreshold ? v : log1pf(expf(v))) * a_neg[i];
}

// One block of 128 threads per 128-wide row; the block sum goes through shared memory in lane order 0..127.
static __global__ void rms_row_norm_kernel(float* __restrict__ x, float eps) {
    __shared__ float sq[npre::kS];
    float* row = x + (size_t)blockIdx.x * npre::kS;
    const int c = threadIdx.x;
    const float v = row[c];
    sq[c] = v * v;
    __syncthreads();
    if (c == 0) { float s = 0.f; for (int i = 0; i < npre::kS; ++i) s += sq[i]; sq[0] = s; }
    __syncthreads();
    row[c] = v * rsqrtf(sq[0] / (float)npre::kS + eps);
}

// out = softplus_sel(alpha + bias) * a_neg.
static inline int gate_from_alpha(const float* alpha, const float* bias, const float* a_neg, float* out, int n,
                                  void* stream) {
    if (!npre::count_ok(n)) return kInvalid;
    const uint64_t b = (uint64_t)n * 4;
    const Region rg[] = {region(out, b, true), region(alpha, b, false), region(bias, b, false), region(a_neg, b, false)};
    if (!regions_ok(rg, 4)) return kInvalid;
    gate_from_alpha_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(alpha, bias, a_neg, out, n);
    return (int)cudaGetLastError();
}

// In place: x * rsqrt(sum x^2 / 128 + eps), rows of width 128.
static inline int rms_row_norm(float* x, int rows, float eps, void* stream) {
    if (!npre::count_ok(rows)) return kInvalid;
    const Region rg[] = {region(x, (uint64_t)rows * npre::kS * 4, true)};
    if (!regions_ok(rg, 1)) return kInvalid;
    rms_row_norm_kernel<<<rows, npre::kS, 0, (cudaStream_t)stream>>>(x, eps);
    return (int)cudaGetLastError();
}
}  // namespace ilu_gdn_test

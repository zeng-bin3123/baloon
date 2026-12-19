// native_gr_norm.hpp — reference specification: weighted RMS norm for the native GR path.
// One block per row, block size 256 or 1024, out = rsqrt(mean(x^2) + eps) * x * gamma.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace baloon {
namespace native_gr_norm_ref {

// Host entry point: RMS-normalise rows of x using per-element weight gamma.
cudaError_t native_gr_rms_norm_weighted(const float* x, const float* gamma, float* out,
                                        int n_rows, int n_cols, float eps, cudaStream_t s = 0);

}  // namespace native_gr_norm_ref
}  // namespace baloon

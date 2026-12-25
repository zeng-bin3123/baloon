// gdn_impl.cuh - Device-side helper functions for the GDN layer kernels.
// Included by src/kernels/cuda/gdn.cu; unit u7fb2c42158 (GatedDeltaNet module).
#pragma once
#include <cuda_runtime.h>

namespace baloon {
namespace kern {

// sigmoid_f: standard logistic sigmoid 1/(1+exp(-x)), used by beta gate and out-norm.
__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// softplus_f: ggml's softplus — x itself above 20 (exp would overflow there), log1p(exp(x)) otherwise.
__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

}  // namespace kern
}  // namespace baloon


// bf16_gemv_dispatch.cuh - Public dispatch interface for BF16 GEMV operations.
// Unit ub7edb4cd1f: Bf16GemvDispatch
//
// Declares the host-side dispatch functions that choose among the three BF16 GEMV
// kernel strategies (naive, warp, split) based on problem geometry:
//   bf16_gemv       — auto-selects naive (n_out < 64) or warp (n_out >= 64)
//   bf16_gemv_split — explicit split/warp path with configurable threads-per-row
//   finish          — returns the last CUDA error after a kernel launch
//
// Both src/kernels/cuda/bf16_gemv.cu (baloon::kern) and src/ix_bf16_gemv.cu
// (global scope) provide implementations; this header declares the interface
// so callers can link against either without including the full .cu.
#ifndef BF16_GEMV_DISPATCH_CUH
#define BF16_GEMV_DISPATCH_CUH

#include <cuda_runtime.h>
#include <cstdint>

namespace baloon {
namespace kern {

// Block geometry constants for the BF16 GEMV kernels.
// THREADS = threads per CUDA block; WAVES = wavefronts per block (= THREADS / warp_size).
extern const int THREADS;

// Check the last CUDA error after a kernel launch.
inline cudaError_t finish() { return cudaGetLastError(); }

// Auto-dispatch: n_out >= 64 → warp kernel, else → naive kernel.
// Returns cudaErrorInvalidValue for empty shapes; otherwise the launch error.
cudaError_t bf16_gemv(const uint16_t* x, const uint16_t* w, float* y,
                      long long n_in, long long n_out, cudaStream_t s = 0);

// Explicit split dispatch: tpr=64 → warp path; other power-of-two ≤ 1024 → shared-mem tree.
cudaError_t bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y,
                            long long n_in, long long n_out, int tpr, cudaStream_t s = 0);

}  // namespace kern
}  // namespace baloon

#endif  // BF16_GEMV_DISPATCH_CUH


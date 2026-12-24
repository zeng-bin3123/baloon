// ple.cu - PLE block host-function stubs (no __global__ kernels; full implementation
// is in tests/u7fb/ple_impl.cu for the unit test binary).
// Unit u7fb2c42158 (PleBlock module). Reference: include/ref/kernels/ple.hpp.
#include <cuda_runtime.h>
#include "baloon/kern_ple.hpp"

namespace baloon {
namespace kern {

static bool s_native_bf16 = false;
static bool s_native_postops = false;

bool ple_block_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

size_t ple_block_scratch_bytes() {
    // 4*(5*HCD + NE + HC) + q8_bytes + bf16_emb — HCD=10240 NE=2560 HC=4
    return (size_t)4 * (5 * 10240 + 2560 + 4)
         + (size_t)(2560 / 32) * 36
         + (size_t)2 * 2560;
}

void ple_set_native_bf16(bool on)   { s_native_bf16 = on; }
void ple_set_native_postops(bool on) { s_native_postops = on; }
bool ple_native_postops_enabled()    { return s_native_postops; }

cudaError_t ple_history_advance(float* hist, const float* new_row, cudaStream_t s) {
    (void)hist; (void)new_row; (void)s;
    return cudaErrorNotYetImplemented;
}

cudaError_t ple_block(const PleWeights& w, const float* emb, const float* hidden,
                      const float* hist, const PleOut& out, void* scratch, cudaStream_t s) {
    (void)w; (void)emb; (void)hidden; (void)hist; (void)out; (void)scratch; (void)s;
    return cudaErrorNotYetImplemented;
}

}  // namespace kern
}  // namespace baloon

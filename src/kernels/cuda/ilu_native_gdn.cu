// ilu_native_gdn.cu - warp-per-(head,column) gated-delta-net step for BI-V100 (ivcore10, wave64).
// Host validation of the native step (spans non-null, 4-aligned, no wrap, writes disjoint), then the ported kg::native_gdn_step.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include "baloon/ilu_native_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "ilu_gdn_shfl.cuh"

namespace baloon {
namespace ilu_nat {
namespace {

constexpr int S = 128;
std::atomic<bool> g_enabled{true};

__device__ __forceinline__ float warp_sum(float v) { return ilu_gdn::lane_reduce(v); }

struct Rg { uint64_t addr, bytes; bool write; };

}  // namespace

namespace step_impl {
bool valid_span(uint64_t addr, uint64_t bytes) {
    return addr != 0 && addr % 4 == 0 && bytes <= UINT64_MAX - addr;
}
bool overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) { return a < b + bn && b < a + an; }
}  // namespace step_impl

bool native_gdn_enabled() { return g_enabled.load(); }
void native_gdn_set_enabled(bool on) { g_enabled.store(on); }

int native_gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
                    float* o, int S_, int h_k, int h_v, void* stream) {
    if (stream == nullptr) return kReject;
    if (S_ != S || h_k <= 0 || h_v <= 0 || h_v % h_k != 0 || h_v > 65535) return kReject;
    const uint64_t hk = (uint64_t)h_k, hv = (uint64_t)h_v;
    const Rg rg[] = {
        {(uint64_t)(uintptr_t)state, 128ull * 128ull * hv * 4ull, true},
        {(uint64_t)(uintptr_t)o, 128ull * hv * 4ull, true},
        {(uint64_t)(uintptr_t)q, 128ull * hk * 4ull, false},
        {(uint64_t)(uintptr_t)k, 128ull * hk * 4ull, false},
        {(uint64_t)(uintptr_t)v, 128ull * hv * 4ull, false},
        {(uint64_t)(uintptr_t)gate, hv * 4ull, false},
        {(uint64_t)(uintptr_t)beta, hv * 4ull, false},
    };
    const int n = (int)(sizeof(rg) / sizeof(rg[0]));
    for (int i = 0; i < n; ++i)
        if (!step_impl::valid_span(rg[i].addr, rg[i].bytes)) return kReject;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if ((rg[i].write || rg[j].write) && step_impl::overlap(rg[i].addr, rg[i].bytes, rg[j].addr, rg[j].bytes))
                return kReject;
    // the step itself is the ported kernel of src/kernels/gpu/gdn_native.cu (kg::native_gdn_step:
    // decay, error term, update and read-out on the same [128][h_v][128] state), not a second copy of it here; its read-out is
    // unscaled, so o is then scaled by 1/sqrt(128) with the ported scale_inplace.
    cudaStream_t s = (cudaStream_t)stream;
    cudaError_t e = kg::native_gdn_step(state, q, k, v, gate, beta, o, S, h_k, h_v, s);
    if (e == cudaSuccess) e = kg::scale_inplace(o, 1.0f / sqrtf((float)S), (long long)S * h_v, s);
    return (int)e;
}

}  // namespace ilu_nat
}  // namespace baloon

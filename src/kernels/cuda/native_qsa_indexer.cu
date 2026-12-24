// native_qsa_indexer.cu — QSA key-cache indexer: append one normalised key (D = 128).
// Port of src/kernels/gpu/qsa_native_idx.cu (wave64, ivcore10 / BI-V100):
//   append: lane writes cache[pos*D + lane] = key[lane] * inv_norm;
//           norms[pos] = sqrt(sum(key^2)); one block of 64 threads.
// All four spans validated and pairwise non-overlapping.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {

constexpr int D = 128;  // QSA key dimension (fixed)
static bool g_enabled = true;

struct Span { const void* p; size_t bytes; };
bool validate(const Span& s) { return s.p != nullptr && s.bytes > 0; }
bool overlaps(const Span& a, const Span& b) {
    const char* pa = (const char*)a.p; const char* pb = (const char*)b.p;
    return pa < pb + b.bytes && pb < pa + a.bytes;
}

// warp_sum: 64-lane butterfly reduction on wave64 hardware.
__device__ __forceinline__ float warp_sum(float v) { return kgc::wave_sum(v); }

// append: one 64-lane wave writes two columns (lane, lane+64) of cache row pos.
// Computes L2 norm, normalises and stores; norms[pos] = unnormalised L2 norm.
__global__ void append(float* __restrict__ cache, float* __restrict__ norms,
                       const float* __restrict__ key, int pos) {
    const int lane = threadIdx.x;
    const float a = key[lane], b = key[lane + 64];
    const float ss = warp_sum(a * a + b * b);
    const float nrm = sqrtf(ss);
    const float inv = nrm > 0.f ? 1.0f / nrm : 0.f;
    cache[(size_t)pos * D + lane]      = a * inv;
    cache[(size_t)pos * D + lane + 64] = b * inv;
    if (lane == 0) norms[pos] = nrm;
}

}  // namespace

bool native_qsa_indexer_enabled()           { return g_enabled; }
void native_qsa_indexer_set_enabled(bool on) { g_enabled = on; }

cudaError_t native_qsa_indexer_append(float* cache, float* norms, const float* key,
                                      int pos, int capacity, cudaStream_t s) {
    if (pos < 0 || capacity <= 0 || pos >= capacity) return cudaErrorInvalidValue;
    const Span c{cache, (size_t)capacity * D * 4};
    const Span n{norms, (size_t)capacity * 4};
    const Span k{key,   (size_t)D * 4};
    if (!validate(c) || !validate(n) || !validate(k)) return cudaErrorInvalidValue;
    if (overlaps(c, n) || overlaps(c, k) || overlaps(n, k)) return cudaErrorInvalidValue;
    append<<<1, 64, 0, s>>>(cache, norms, key, pos);
    return cudaGetLastError();
}

}  // namespace kg
}  // namespace baloon

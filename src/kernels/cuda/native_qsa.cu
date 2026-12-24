// native_qsa.cu — attention-side element operators of the quantized-sparse-attention path.
// Port of src/kernels/gpu/qsa_native.cu (wave64, ivcore10 / BI-V100):
//   native_qsa_gate_apply         : out[i] *= sigmoid(gate_v[i])
//   native_qsa_rms_norm_weighted  : in-place per-row RMS norm × w, 4 rows per block (one wave each)
// Buffer rules: non-null, counts consistent, gate and out disjoint or exactly aliased.
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"

namespace baloon {
namespace kg {
namespace {

static bool g_enabled = true;

// valid: non-null, non-empty span.
bool valid(const void* p, size_t bytes) { return p != nullptr && bytes > 0; }
// overlap: true when byte ranges [a, a+an) and [b, b+bn) share any byte.
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const char* pa = (const char*)a; const char* pb = (const char*)b;
    return pa < pb + bn && pb < pa + an;
}
// elements: both counts positive and rows*cols fits a 32-bit element index.
bool elements(long long rows, long long cols) {
    return rows > 0 && cols > 0 && rows <= 2147483647ll / cols;
}
// buffers: disjoint spans, or the EXACT same span (in-place).
bool buffers(const void* a, const void* b, size_t bytes) {
    return valid(a, bytes) && valid(b, bytes) && (a == b || !overlap(a, bytes, b, bytes));
}
cudaError_t check_launch() { return cudaGetLastError(); }

// warp_sum: 64-lane butterfly reduction on wave64 hardware.
__device__ __forceinline__ float warp_sum(float v) { return kgc::wave_sum(v); }

// gate: out[i] *= sigmoid(gate_v[i]), one thread per element.
__global__ void gate(float* __restrict__ out, const float* __restrict__ g, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= kgc::sigmoid(g[i]);
}

// norm: 4 rows per block, one 64-lane wave per row; in-place RMS norm * w.
// y[r][c] = x[r][c] * rsqrt(mean(x[r]^2) + eps) * w[c]
__global__ void norm(float* __restrict__ x, const float* __restrict__ w,
                     int rows, int cols, float eps) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (r >= rows) return;
    const int lane = threadIdx.x & 63;
    float* p = x + (size_t)r * cols;
    float a = 0.f;
    for (int i = lane; i < cols; i += 64) a += p[i] * p[i];
    a = warp_sum(a);
    const float inv = 1.0f / sqrtf(a / (float)cols + eps);
    for (int i = lane; i < cols; i += 64) p[i] = p[i] * inv * w[i];
}

}  // namespace

bool native_qsa_enabled()           { return g_enabled; }
void native_qsa_set_enabled(bool on) { g_enabled = on; }

cudaError_t native_qsa_gate_apply(float* out, const float* gate_v, long long n, cudaStream_t s) {
    if (n <= 0) return cudaErrorInvalidValue;
    if (!buffers(out, gate_v, (size_t)n * 4)) return cudaErrorInvalidValue;
    gate<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(out, gate_v, n);
    return check_launch();
}

cudaError_t native_qsa_rms_norm_weighted(float* x, const float* w, int rows, int cols,
                                          float eps, cudaStream_t s) {
    if (!elements(rows, cols))                                     return cudaErrorInvalidValue;
    if (!valid(x, (size_t)rows * cols * 4) || !valid(w, (size_t)cols * 4))
                                                                   return cudaErrorInvalidValue;
    if (overlap(x, (size_t)rows * cols * 4, w, (size_t)cols * 4)) return cudaErrorInvalidValue;
    norm<<<(rows + 3) / 4, 256, 0, s>>>(x, w, rows, cols, eps);
    return check_launch();
}

}  // namespace kg
}  // namespace baloon

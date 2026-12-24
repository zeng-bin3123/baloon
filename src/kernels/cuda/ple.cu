// ple.cu - the PLE block's GPU half (PleBlock theory): key = grouped_norm(ple_key @ emb), query = grouped_norm(hidden),
// a per-stream gate sigmoid(sgn(s)*sqrt(max(|s|,1e-6))) with s = key.query/sqrt(n_embd), the value projection broadcast
// across the 4 streams, a depthwise causal dilated conv (kernel 4, dilation 3, 9 history rows) + SiLU on the normalized
// gated value, and result = hidden + gated + conv, in a caller-owned 16-byte-carved scratch; plus the history advance.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "baloon/kern_geometry.hpp"
#include "baloon/kern_mmvq_types.hpp"
#include "baloon/kern_ple.hpp"
#include "ix_compat.h"

namespace baloon {
namespace kern {

namespace {

constexpr int THREADS = 256;
constexpr uint32_t NH = plegeo::NG_HIST, NE = plegeo::NG_EMBD, NHC = plegeo::NG_HC, HCD = plegeo::NG_HC_DIM;
constexpr uint32_t KERN = plegeo::CONV_KERNEL, DIL = plegeo::CONV_DIL;
static_assert(NE * NHC == HCD && HCD == 10240, "the native key path is pinned to n_embd 2560 x 4 streams");
constexpr int Q2_0_TYPE = 42;   // GGML_TYPE_Q2_0, the only native key type

bool native_bf16 = false;      // projection consumes bf16-rounded activations
bool native_postops = false;   // the residual add is fused into the conv epilogue

// bf16 round-to-nearest-even on the f32 bit pattern: (i + ((i >> 16) & 1) + 0x7FFF) & 0xFFFF0000, then >> 16.
__host__ __device__ __forceinline__ uint16_t bf16_bits(float f) {
    uint32_t i; __builtin_memcpy(&i, &f, 4);
    return (uint16_t)((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
// bf16 -> f32 is h << 16.
__host__ __device__ __forceinline__ float bf16_float(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }

// Block-wide sum (shared-memory halving tree, correct for any wavefront size); every thread gets the total.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

// Canonical S2 key row: 2-bit codes (value code-1), group-64 fp32 scales; one block per output row.
__global__ void s2_key_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales, const float* __restrict__ emb,
                              float* __restrict__ out) {
    __shared__ float sh[THREADS];
    const uint32_t o = blockIdx.x;
    float acc = 0.f;
    for (uint32_t d = threadIdx.x; d < NE; d += blockDim.x) {
        const int code = (codes[(size_t)o * (NE / 4) + d / 4] >> ((d % 4) * 2)) & 3;
        acc += (float)(code - 1) * scales[(size_t)o * (NE / 64) + d / 64] * emb[d];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) out[o] = acc;
}

// out[o] = sum_j bf16(pw[o][j]) * act[j], act taken from its bf16 copy when use_bf; one block per output row.
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ pw, const float* __restrict__ act, const uint16_t* __restrict__ act_bf,
                                 int use_bf, float* __restrict__ out) {
    __shared__ float sh[THREADS];
    const uint32_t o = blockIdx.x;
    float acc = 0.f;
    for (uint32_t j = threadIdx.x; j < NE; j += blockDim.x) {
        const float a = use_bf ? bf16_float(act_bf[j]) : act[j];
        acc += bf16_float(pw[(size_t)o * NE + j]) * a;
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) out[o] = acc;
}

// The bf16 copy of the embedding (native_bf16 projection input).
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ xb, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xb[i] = bf16_bits(x[i]);
}

// grouped_norm: stream c occupies [c*n_embd, (c+1)*n_embd); rms-normalised per stream, times the hc_dim weight.
__global__ void gnorm_kernel(const float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ out) {
    __shared__ float sh[THREADS];
    const uint32_t c = blockIdx.x;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < NE; d += blockDim.x) { const float v = x[c * NE + d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / (float)NE + 1e-6f);
    for (uint32_t d = threadIdx.x; d < NE; d += blockDim.x) out[c * NE + d] = x[c * NE + d] * r * nw[c * NE + d];
}

// gate[c] = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6))), s = key[c].query[c] / sqrt(n_embd); one block per stream.
__global__ void gate_kernel(const float* __restrict__ key, const float* __restrict__ query, float* __restrict__ gate) {
    __shared__ float sh[THREADS];
    const uint32_t c = blockIdx.x;
    float acc = 0.f;
    for (uint32_t d = threadIdx.x; d < NE; d += blockDim.x) acc += key[c * NE + d] * query[c * NE + d];
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) {
        const float s = acc / sqrtf((float)NE);
        const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
        gate[c] = 1.f / (1.f + expf(-sg * sqrtf(fmaxf(fabsf(s), 1e-6f))));
    }
}

// gated[c*n + d] = value[d] * gate[c]: the value broadcast across the streams.
__global__ void bcast_kernel(const float* __restrict__ value, const float* __restrict__ gate, float* __restrict__ gated) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HCD) gated[i] = value[i % NE] * gate[i / NE];
}

// Depthwise causal dilated conv + SiLU: tap k reads row nhist - (kern-1-k)*dil of [history | new] (rows 0, 3, 6, 9); only
// row 9, the new normalized row, is outside the history, so no terms buffer is built. History is row-fastest
// (row + nhist*channel), the weight ggml-native kW[k + kern*c]. With native_postops the residual is fused here:
// res[c] = (hidden[c] + gated[c]) + conv[c], the same bits add3_kernel produces.
__global__ void conv_kernel(const float* __restrict__ kw, const float* __restrict__ hist, const float* __restrict__ norm,
                            float* __restrict__ conv, const float* __restrict__ hidden, const float* __restrict__ gated,
                            float* __restrict__ res) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float acc = 0.f;
    for (uint32_t k = 0; k < KERN; ++k) {
        const uint32_t row = NH - (KERN - 1 - k) * DIL;
        const float v = row == NH ? norm[c] : hist[plegeo::state_index(row, c)];
        acc += kw[k + KERN * c] * v;
    }
    const float y = silu_f(acc);
    conv[c] = y;
    if (res) res[c] = (hidden[c] + gated[c]) + y;
}

// result = hidden + gated + conv.
__global__ void add3_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                            float* __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (a[i] + b[i]) + c[i];
}

// history_advance: column[row] = column[row+1] for row < 8, column[8] = the new normalized row.
__global__ void history_advance_kernel(float* __restrict__ hist, const float* __restrict__ new_row) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float* col = hist + plegeo::state_index(0, c);
    for (uint32_t r = 0; r + 1 < NH; ++r) col[r] = col[r + 1];
    col[NH - 1] = new_row[c];
}

cudaError_t ck(cudaError_t e) { return e != cudaSuccess ? e : cudaGetLastError(); }

// Half-open interval intersection: symmetric, false for empty ranges.
bool overlap(const void* a, size_t ab, const void* b, size_t bb) {
    if (ab == 0 || bb == 0) return false;
    return plegeo::overlap((uint64_t)(uintptr_t)a, ab, (uint64_t)(uintptr_t)b, bb);
}

constexpr size_t align16(size_t x) { return (x + 15) & ~(size_t)15; }

}  // namespace

bool ple_block_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

// floats | Q8 image | bf16 embedding | 256, each 16-byte carved: 223152 bytes at the model geometry.
size_t ple_block_scratch_bytes() {
    return align16((size_t)(5 * HCD + NE + NHC) * 4) + align16((size_t)NE / 32 * 34) + (size_t)NE * 2 + 256;
}
static_assert((5 * HCD + NE + NHC) * 4 == 215056, "PLE float scratch");

void ple_set_native_bf16(bool on) { native_bf16 = on; }
void ple_set_native_postops(bool on) { native_postops = on; }
bool ple_native_postops_enabled() { return native_postops; }

cudaError_t ple_history_advance(float* history, const float* new_row, cudaStream_t s) {
    if (history == nullptr || new_row == nullptr) return cudaErrorInvalidValue;
    if (overlap(history, (size_t)NH * HCD * 4, new_row, (size_t)HCD * 4)) return cudaErrorInvalidValue;
    history_advance_kernel<<<(HCD + THREADS - 1) / THREADS, THREADS, 0, s>>>(history, new_row);
    return ck(cudaSuccess);
}

cudaError_t ple_block(const PleWeights& w, const float* emb, const float* hidden, const float* hist, const PleOut& out,
                      void* scratch, cudaStream_t s) {
    if (!s || !emb || !hidden || !hist || !scratch) return cudaErrorInvalidValue;
    const bool bf16_key = w.key_bf16 != nullptr;
    const bool native_key = !bf16_key && w.key_native != nullptr;
    if (!bf16_key && !native_key && (!w.key_codes || !w.key_scales)) return cudaErrorInvalidValue;
    if (!w.conv_w || !w.value_bf16 || !w.key_norm || !w.query_norm || !w.conv_norm) return cudaErrorInvalidValue;

    const size_t sb = ple_block_scratch_bytes();
    if (native_key) {   // Q2_0 and 4-byte-aligned buffers only
        if (w.key_native_type != Q2_0_TYPE || !w.key_native_q8) return cudaErrorInvalidValue;
        if ((uintptr_t)w.key_native % 4 != 0 || (uintptr_t)w.key_native_q8 % 4 != 0) return cudaErrorInvalidValue;
        const size_t q8 = (size_t)NE / 32 * 36, keyb = (size_t)HCD * (NE / 64) * 18;
        if (overlap(w.key_native_q8, q8, scratch, sb) || overlap(w.key_native_q8, q8, emb, (size_t)NE * 4) ||
            overlap(w.key_native_q8, q8, w.key_native, keyb) || (out.key && overlap(w.key_native_q8, q8, out.key, (size_t)HCD * 4)))
            return cudaErrorInvalidValue;
    }
    float* res = out.result ? out.result : out.out;
    const struct { const void* p; size_t n; } outs[] = {{res, (size_t)HCD * 4},       {out.key, (size_t)HCD * 4},
                                                        {out.value, (size_t)NE * 4},  {out.gate, (size_t)NHC * 4},
                                                        {out.gated, (size_t)HCD * 4}, {out.normalized, (size_t)HCD * 4},
                                                        {out.conv, (size_t)HCD * 4}};
    for (const auto& o : outs)
        if (o.p && overlap(o.p, o.n, scratch, sb)) return cudaErrorInvalidValue;
    if (res && res != hidden && overlap(res, (size_t)HCD * 4, hidden, (size_t)HCD * 4)) return cudaErrorInvalidValue;

    // carve: key 0, query hc_dim, norm 2hc_dim, gated 3hc_dim, conv 4hc_dim, value 5hc_dim, gate 5hc_dim + n_embd
    float* f = static_cast<float*>(scratch);
    float *key = f, *query = f + HCD, *norm = f + 2 * HCD, *gated = f + 3 * HCD, *conv = f + 4 * HCD;
    float *value = f + 5 * HCD, *gate = f + 5 * HCD + NE;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t fbytes = align16((size_t)(5 * HCD + NE + NHC) * 4);
    uint16_t* emb16 = reinterpret_cast<uint16_t*>(base + fbytes + align16((size_t)NE / 32 * 34));

    const unsigned gb = (HCD + THREADS - 1) / THREADS, nb = (NE + THREADS - 1) / THREADS;
    if (bf16_key) {
        bf16_gemv_kernel<<<HCD, THREADS, 0, s>>>(w.key_bf16, emb, nullptr, 0, key);
    } else if (native_key) {
        const cudaError_t e = native_q2_0_f32(w.key_native, emb, key, (int)NE, (int)HCD, 1, w.key_native_q8, s);
        if (e != cudaSuccess) return e;
    } else {
        s2_key_kernel<<<HCD, THREADS, 0, s>>>(w.key_codes, w.key_scales, emb, key);
    }
    gnorm_kernel<<<NHC, THREADS, 0, s>>>(key, w.key_norm, key);
    gnorm_kernel<<<NHC, THREADS, 0, s>>>(hidden, w.query_norm, query);
    gate_kernel<<<NHC, THREADS, 0, s>>>(key, query, gate);
    if (native_bf16) to_bf16_kernel<<<nb, THREADS, 0, s>>>(emb, emb16, NE);
    bf16_gemv_kernel<<<NE, THREADS, 0, s>>>(w.value_bf16, emb, emb16, native_bf16 ? 1 : 0, value);
    bcast_kernel<<<gb, THREADS, 0, s>>>(value, gate, gated);
    gnorm_kernel<<<NHC, THREADS, 0, s>>>(gated, w.conv_norm, norm);
    const bool fused = native_postops && res != nullptr;
    conv_kernel<<<gb, THREADS, 0, s>>>(w.conv_w, hist, norm, conv, hidden, gated, fused ? res : nullptr);
    if (res && !fused) add3_kernel<<<gb, THREADS, 0, s>>>(hidden, gated, conv, res, HCD);
    cudaError_t e = ck(cudaSuccess);
    if (e != cudaSuccess) return e;

    const struct { float* dst; const float* src; size_t n; } dbg[] = {
        {out.key, key, HCD}, {out.value, value, NE}, {out.gate, gate, NHC}, {out.gated, gated, HCD},
        {out.normalized, norm, HCD}, {out.conv, conv, HCD}};
    for (const auto& d : dbg)
        if (d.dst && (e = cudaMemcpyAsync(d.dst, d.src, d.n * 4, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    return cudaSuccess;
}

}  // namespace kern
}  // namespace baloon

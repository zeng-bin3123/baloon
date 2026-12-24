// ple_impl.cu - Full PLE block implementation (test binary only); unit u7fb2c42158.: S2/BF16/native-Q2_0 key paths, per-stream gnorm, sigmoid-sqrt gate,
// value projection, gated broadcast, gnorm conv input, dilated causal conv, residual+silu.
// Unit u7fb2c42158 (PleBlock module).  Writes per-stage debug outputs when non-null.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "baloon/kern_ple.hpp"
#include "baloon/kern_native_mmvq.hpp"

namespace baloon { namespace kern {

namespace {

static constexpr int THREADS = 256;
static constexpr int NE = 2560, HC = 4, HCD = HC * NE, NH = 9;
static bool native_bf16 = false;
static bool native_postops = false;

__device__ __forceinline__ float bf16f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ uint16_t fbf16(float f) {
    uint32_t u; __builtin_memcpy(&u, &f, 4); return (uint16_t)((u + ((u >> 16) & 1) + 0x7FFF) >> 16);
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

// Block-wide float sum (256 threads, shared memory)
__device__ float bsum(float v, float* sh) {
    sh[threadIdx.x] = v; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float r = sh[0]; __syncthreads(); return r;
}

// S2 key GEMV: for each of HCD output rows, dot product over NE inputs using 2-bit codes + scales
__global__ __launch_bounds__(THREADS)
void s2_key_kernel(const uint8_t* codes, const float* scales, const float* emb, float* out) {
    const int o = blockIdx.x;
    float acc = 0.f;
    for (int d = threadIdx.x; d < NE; d += blockDim.x) {
        const int code = (codes[(size_t)o * (NE / 4) + d / 4] >> ((d % 4) * 2)) & 3;
        acc += (float)(code - 1) * scales[(size_t)o * (NE / 64) + d / 64] * emb[d];
    }
    __shared__ float sh[THREADS];
    if (threadIdx.x == 0) out[o] = bsum(acc, sh); else bsum(acc, sh);
}

// BF16 key GEMV: HCD outputs × NE inputs
__global__ __launch_bounds__(THREADS)
void bf16_key_kernel(const uint16_t* w, const float* emb, float* out) {
    const int o = blockIdx.x;
    float acc = 0.f;
    for (int d = threadIdx.x; d < NE; d += blockDim.x) acc += bf16f(w[(size_t)o * NE + d]) * emb[d];
    __shared__ float sh[THREADS];
    if (threadIdx.x == 0) out[o] = bsum(acc, sh); else bsum(acc, sh);
}

// BF16 value GEMV: NE outputs × NE inputs
__global__ __launch_bounds__(THREADS)
void bf16_val_kernel(const uint16_t* w, const float* emb, float* out) {
    const int o = blockIdx.x;
    float acc = 0.f;
    for (int d = threadIdx.x; d < NE; d += blockDim.x) acc += bf16f(w[(size_t)o * NE + d]) * emb[d];
    __shared__ float sh[THREADS];
    if (threadIdx.x == 0) out[o] = bsum(acc, sh); else bsum(acc, sh);
}

// Per-stream grouped RMS norm: HC blocks, each normalizes NE elements of x with weights w
__global__ __launch_bounds__(THREADS)
void gnorm_kernel(const float* x, const float* w, float* out) {
    const int c = blockIdx.x;
    float ss = 0.f;
    for (int d = threadIdx.x; d < NE; d += blockDim.x) { float v = x[c * NE + d]; ss += v * v; }
    __shared__ float sh[THREADS];
    ss = bsum(ss, sh);
    const float inv = rsqrtf(ss / (float)NE + 1e-6f);
    for (int d = threadIdx.x; d < NE; d += blockDim.x)
        out[c * NE + d] = x[c * NE + d] * inv * w[c * NE + d];
}

// Gate: HC blocks, compute score = dot(key[c], query[c])/sqrt(NE), gate = sigmoid(sgn(s)*sqrt(max(|s|,eps)))
__global__ __launch_bounds__(THREADS)
void gate_kernel(const float* key_nrm, const float* qry_nrm, float* gate_out) {
    const int c = blockIdx.x;
    float acc = 0.f;
    for (int d = threadIdx.x; d < NE; d += blockDim.x)
        acc += key_nrm[c * NE + d] * qry_nrm[c * NE + d];
    __shared__ float sh[THREADS];
    acc = bsum(acc, sh);
    if (threadIdx.x == 0) {
        const float s = acc * rsqrtf((float)NE);
        const float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
        gate_out[c] = 1.f / (1.f + __expf(-sg * sqrtf(fmaxf(fabsf(s), 1e-6f))));
    }
}

// Gated broadcast: gated[c*NE+d] = value[d] * gate[c]
__global__ __launch_bounds__(THREADS)
void gated_kernel(const float* value, const float* gate, float* gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HCD) gated[i] = value[i % NE] * gate[i / NE];
}

// Dilated conv: tap k reads row [NH-(3-k)*3] of [hist | normalized] (rows 0,3,6,9; row 9 = normalized)
__global__ __launch_bounds__(THREADS)
void conv_kernel(const float* conv_w, const float* hist, const float* nrm, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float acc = 0.f;
    for (int k = 0; k < 4; ++k) {
        const int row = NH - (3 - k) * 3;
        const float v = (row == NH) ? nrm[c] : hist[row + NH * c];
        acc += conv_w[k + 4 * c] * v;
    }
    out[c] = acc;
}

// Round-trip emb through BF16 (native_bf16 mode)
__global__ __launch_bounds__(THREADS)
void round_bf16_kernel(const float* emb, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < NE) out[i] = bf16f(fbf16(emb[i]));
}

// Residual: result = hidden + gated + silu(conv)
__global__ __launch_bounds__(THREADS)
void residual_kernel(const float* hidden, const float* gated, const float* conv, float* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HCD) result[i] = hidden[i] + gated[i] + silu_f(conv[i]);
}

// History advance: shift left by 1, append new_row as last row of each channel
__global__ __launch_bounds__(THREADS)
void advance_kernel(float* hist, const float* new_row) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    for (int r = 0; r + 1 < NH; ++r) hist[r + NH * c] = hist[r + 1 + NH * c];
    hist[(NH - 1) + NH * c] = new_row[c];
}

static bool overlap(const void* a, size_t ab, const void* b, size_t bb) {
    if (!a || !b || !ab || !bb) return false;
    const char* pa = (const char*)a; const char* pb = (const char*)b;
    return pa < pb + bb && pb < pa + ab;
}

}  // anonymous namespace

bool ple_block_available() { int n = 0; return cudaGetDeviceCount(&n) == cudaSuccess && n > 0; }

size_t ple_block_scratch_bytes() {
    // 5 hc_dim + n_embd + hc (float32) + Q8_1 image (n_embd/32*36) + BF16 emb copy (2*n_embd bytes)
    return (size_t)4 * (5 * HCD + NE + HC)
         + (size_t)(NE / 32) * 36
         + (size_t)2 * NE;
}

void ple_set_native_bf16(bool on) { native_bf16 = on; }
void ple_set_native_postops(bool on) { native_postops = on; }
bool ple_native_postops_enabled() { return native_postops; }

cudaError_t ple_history_advance(float* hist, const float* new_row, cudaStream_t s) {
    if (!hist || !new_row) return cudaErrorInvalidValue;
    if (overlap(hist, (size_t)NH * HCD * 4, new_row, (size_t)HCD * 4)) return cudaErrorInvalidValue;
    advance_kernel<<<(HCD + THREADS - 1) / THREADS, THREADS, 0, s>>>(hist, new_row);
    return cudaGetLastError();
}

cudaError_t ple_block(const PleWeights& w, const float* emb, const float* hidden,
                      const float* hist, const PleOut& out, void* scratch, cudaStream_t s) {
    if (!s) return cudaErrorInvalidValue;
    if (!emb || !hidden || !hist || !scratch) return cudaErrorInvalidValue;

    // ---- key path selection ----
    const bool bf16_key  = (w.key_bf16  != nullptr);
    const bool native_key = (!bf16_key && w.key_native != nullptr);
    const bool s2_key    = (!bf16_key && !native_key);
    if (s2_key && (!w.key_codes || !w.key_scales)) return cudaErrorInvalidValue;
    if (!w.conv_w || !w.value_bf16 || !w.key_norm || !w.query_norm || !w.conv_norm)
        return cudaErrorInvalidValue;

    // ---- native key guards ----
    if (native_key) {
        if (w.key_native_type != 42) return cudaErrorInvalidValue;
        if (!w.key_native_q8) return cudaErrorInvalidValue;
        const uint64_t nq = (uint64_t)(uintptr_t)w.key_native_q8;
        const uint64_t nd = (uint64_t)(uintptr_t)w.key_native;
        if (nq % 16 != 0 || nd % 16 != 0) return cudaErrorInvalidValue;
        const size_t sb = ple_block_scratch_bytes();
        const size_t q8sz = (size_t)(NE / 32) * 36;
        const size_t keysz = (size_t)HCD * (NE / 64) * 18;
        if (overlap(w.key_native_q8, q8sz, scratch, sb)) return cudaErrorInvalidValue;
        if (overlap(w.key_native_q8, q8sz, emb, (size_t)NE * 4)) return cudaErrorInvalidValue;
        if (out.key && overlap(w.key_native_q8, q8sz, out.key, (size_t)HCD * 4)) return cudaErrorInvalidValue;
        if (overlap(w.key_native_q8, q8sz, w.key_native, keysz)) return cudaErrorInvalidValue;
    }

    // ---- output disjointness from scratch ----
    const size_t sb = ple_block_scratch_bytes();
    auto chk = [&](const void* p, size_t n) { return p && overlap(p, n, scratch, sb); };
    if (chk(out.result, (size_t)HCD * 4) || chk(out.key, (size_t)HCD * 4) ||
        chk(out.value, (size_t)NE * 4)   || chk(out.gate, (size_t)HC * 4) ||
        chk(out.gated, (size_t)HCD * 4)  || chk(out.normalized, (size_t)HCD * 4) ||
        chk(out.conv, (size_t)HCD * 4))  return cudaErrorInvalidValue;
    // result may alias hidden exactly, not partially
    float* res_ptr = out.result ? out.result : out.out;
    if (res_ptr && res_ptr != hidden &&
        overlap(res_ptr, (size_t)HCD * 4, hidden, (size_t)HCD * 4)) return cudaErrorInvalidValue;

    // ---- carve scratch ----
    float* f = static_cast<float*>(scratch);
    float* key_buf  = f;
    float* qry_buf  = f + HCD;
    float* gat_buf  = f + 2 * HCD;
    float* nrm_buf  = f + 3 * HCD;
    float* cov_buf  = f + 4 * HCD;
    float* val_buf  = f + 5 * HCD;
    float* gate_buf = f + 5 * HCD + NE;         // HC floats
    uint8_t* base   = static_cast<uint8_t*>(scratch);
    const size_t f_bytes = (size_t)4 * (5 * HCD + NE + HC);
    void* q8_buf    = base + f_bytes;
    float* bf16emb  = reinterpret_cast<float*>(base + f_bytes + (size_t)(NE / 32) * 36);

    const int gb = (HCD + THREADS - 1) / THREADS;
    const int nb = (NE  + THREADS - 1) / THREADS;

    // ---- step 1: compute raw key ----
    if (bf16_key) {
        bf16_key_kernel<<<HCD, THREADS, 0, s>>>(w.key_bf16, emb, key_buf);
    } else if (native_key) {
        cudaError_t e = native_q2_0_f32(w.key_native, emb, key_buf, NE, HCD, 1, w.key_native_q8, s);
        if (e != cudaSuccess) return e;
    } else {
        s2_key_kernel<<<HCD, THREADS, 0, s>>>(w.key_codes, w.key_scales, emb, key_buf);
    }

    // ---- step 2: query = gnorm(hidden, query_norm) ----
    gnorm_kernel<<<HC, THREADS, 0, s>>>(hidden, w.query_norm, qry_buf);

    // ---- step 3: key_nrm = gnorm(key_raw, key_norm) ----
    gnorm_kernel<<<HC, THREADS, 0, s>>>(key_buf, w.key_norm, key_buf);

    // ---- step 4: gate = sigmoid(sgn(score)*sqrt(max(|score|,eps))) ----
    gate_kernel<<<HC, THREADS, 0, s>>>(key_buf, qry_buf, gate_buf);

    // ---- step 5: value = value_bf16 @ emb ----
    const float* emb_v = emb;
    if (native_bf16) {
        round_bf16_kernel<<<nb, THREADS, 0, s>>>(emb, bf16emb);
        emb_v = bf16emb;
    }
    bf16_val_kernel<<<NE, THREADS, 0, s>>>(w.value_bf16, emb_v, val_buf);

    // ---- step 6: gated[c*NE+d] = value[d] * gate[c] ----
    gated_kernel<<<gb, THREADS, 0, s>>>(val_buf, gate_buf, gat_buf);

    // ---- step 7: normalized = gnorm(gated, conv_norm) ----
    gnorm_kernel<<<HC, THREADS, 0, s>>>(gat_buf, w.conv_norm, nrm_buf);

    // ---- step 8: dilated conv ----
    conv_kernel<<<gb, THREADS, 0, s>>>(w.conv_w, hist, nrm_buf, cov_buf);

    // ---- step 9: result = hidden + gated + silu(conv) ----
    if (res_ptr) residual_kernel<<<gb, THREADS, 0, s>>>(hidden, gat_buf, cov_buf, res_ptr);

    // ---- optional debug outputs ----
    if (out.key)        cudaMemcpyAsync(out.key,        key_buf,  (size_t)HCD * 4, cudaMemcpyDeviceToDevice, s);
    if (out.value)      cudaMemcpyAsync(out.value,      val_buf,  (size_t)NE  * 4, cudaMemcpyDeviceToDevice, s);
    if (out.gate)       cudaMemcpyAsync(out.gate,       gate_buf, (size_t)HC  * 4, cudaMemcpyDeviceToDevice, s);
    if (out.gated)      cudaMemcpyAsync(out.gated,      gat_buf,  (size_t)HCD * 4, cudaMemcpyDeviceToDevice, s);
    if (out.normalized) cudaMemcpyAsync(out.normalized, nrm_buf,  (size_t)HCD * 4, cudaMemcpyDeviceToDevice, s);
    if (out.conv)       cudaMemcpyAsync(out.conv,       cov_buf,  (size_t)HCD * 4, cudaMemcpyDeviceToDevice, s);

    return cudaGetLastError();
}

} // namespace kern
} // namespace baloon

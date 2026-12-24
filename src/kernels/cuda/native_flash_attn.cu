// native_flash_attn.cu - short-context (<= 256 cells) flash-attention decode, reference-layout port.
// 24 query heads x 256 dims, 2 fp16 KV heads. 128 threads per block, 2 passes of 128 cells, online softmax.
// Every symbol required by the port spec is defined in this file: Span, warp_max, warp_sum, attend,
// validate_spans, native_flash_attn_short_step.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "baloon/decode_attn_kernels.hpp"   // FlashArgs, kFlash*, Span (declared here too in attn_kernels)
#include "ix_compat.h"

namespace baloon {
namespace attn_kernels {

namespace {

// warp_sum: sum across the 8 lanes of one K.Q group, using xor-shifts that fit inside a width-8 sub-wave.
__device__ __forceinline__ float warp_sum(float v) {
    v += ix_shfl_xor(v, 4);
    v += ix_shfl_xor(v, 2);
    v += ix_shfl_xor(v, 1);
    return v;
}

// warp_max: max across the 8 lanes of one K.Q group.
__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, ix_shfl_xor(v, 4));
    v = fmaxf(v, ix_shfl_xor(v, 2));
    v = fmaxf(v, ix_shfl_xor(v, 1));
    return v;
}

// attend: one block of 128 threads per query head.  Each thread tid owns output dims tid and tid+128.
// A step is valid iff 1<=width<=max_ctx, n_kv==width, pos==width-1, n_bid==width/4; otherwise writes
// quiet NaN (0x7fc00000) to both output planes and sets *status=1.  On a valid step *status=0.
__global__ void __launch_bounds__(128)
attend(const float* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
       float* __restrict__ out, int32_t* __restrict__ status,
       int width, int n_kv, int pos, int n_bid, int max_ctx) {
    __shared__ float sq[256], red[128], es[128];
    const int head = blockIdx.x, tid = threadIdx.x;
    const bool valid = width >= 1 && width <= max_ctx && width <= kFlashMaxCtx
                       && n_kv == width && pos == width - 1 && n_bid == width / 4;
    if (!valid) {
        out[head * 256 + tid]       = __int_as_float(0x7fc00000);
        out[head * 256 + tid + 128] = __int_as_float(0x7fc00000);
        if (head == 0 && tid == 0) *status = 1;
        return;
    }
    if (head == 0 && tid == 0) *status = 0;
    const int kvh = head / (kFlashHeads / kFlashKvHeads);
    sq[tid]       = q[head * 256 + tid]       * 0.0625f;
    sq[tid + 128] = q[head * 256 + tid + 128] * 0.0625f;
    __syncthreads();

    float m = -INFINITY, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        const int cell = pass * 128 + tid;
        float s = -INFINITY;
        if (cell < width) {
            const __half* kp = k + ((size_t)cell * kFlashKvHeads + kvh) * 256;
            float d = 0.f;
            for (int i = 0; i < 256; ++i) d += sq[i] * __half2float(kp[i]);
            s = d;
        }
        red[tid] = s;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
            __syncthreads();
        }
        const float mnew = fmaxf(m, red[0]);
        __syncthreads();
        const float rescale = expf(m - mnew);
        const float e = (cell < width) ? expf(s - mnew) : 0.f;
        es[tid] = e;
        red[tid] = e;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        l = l * rescale + red[0];
        acc0 *= rescale;
        acc1 *= rescale;
        for (int c = 0; c < 128; ++c) {
            if (pass * 128 + c >= width) break;
            const __half* vp = v + ((size_t)(pass * 128 + c) * kFlashKvHeads + kvh) * 256;
            acc0 += es[c] * __half2float(vp[tid]);
            acc1 += es[c] * __half2float(vp[tid + 128]);
        }
        m = mnew;
        __syncthreads();
    }
    out[head * 256 + tid]       = acc0 / l;
    out[head * 256 + tid + 128] = acc1 / l;
}

}  // namespace

// validate_spans: every span non-null, non-empty, aligned to `align`; no out/out or out/in overlap.
bool validate_spans(const Span* ins, int n_in, const Span* outs, int n_out, uint64_t align) {
    if (align == 0 || (align & (align - 1)) != 0) return false;
    auto ok = [&](const Span& s) {
        return s.addr != 0 && s.bytes != 0 && (s.addr & (align - 1)) == 0 && s.addr + s.bytes > s.addr;
    };
    auto overlaps = [](const Span& x, const Span& y) {
        return x.addr < y.addr + y.bytes && y.addr < x.addr + x.bytes;
    };
    for (int i = 0; i < n_in;  ++i) if (!ok(ins[i]))  return false;
    for (int i = 0; i < n_out; ++i) {
        if (!ok(outs[i])) return false;
        for (int j = 0; j < i;    ++j) if (overlaps(outs[i], outs[j])) return false;
        for (int j = 0; j < n_in; ++j) if (overlaps(outs[i], ins[j]))  return false;
    }
    return true;
}

// native_flash_attn_short_step: validates launch facts and span alignment/overlap before launching attend.
int native_flash_attn_short_step(const FlashArgs& a, void* stream) {
    if (!stream) return -1;
    if (a.max_ctx < 1 || a.max_ctx > kFlashMaxCtx) return -1;
    if (!a.q || !a.k || !a.v || !a.out || !a.status) return -1;
    const uint64_t kv_bytes = (uint64_t)kFlashMaxCtx * kFlashKvHeads * 256 * sizeof(__half);
    const Span ins[3] = {
        {(uint64_t)(uintptr_t)a.q,      (uint64_t)kFlashHeads  * 256 * 4},
        {(uint64_t)(uintptr_t)a.k,      kv_bytes},
        {(uint64_t)(uintptr_t)a.v,      kv_bytes},
    };
    const Span outs[2] = {
        {(uint64_t)(uintptr_t)a.out,    (uint64_t)kFlashHeads  * 256 * 4},
        {(uint64_t)(uintptr_t)a.status, 4},
    };
    if (!validate_spans(ins, 3, outs, 2, 4)) return -1;
    attend<<<kFlashHeads, kFlashThreads, 0, (cudaStream_t)stream>>>(
        a.q, static_cast<const __half*>(a.k), static_cast<const __half*>(a.v),
        a.out, a.status, a.width, a.n_kv, a.pos, a.n_bid, a.max_ctx);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : (int)e;
}

}  // namespace attn_kernels
}  // namespace baloon

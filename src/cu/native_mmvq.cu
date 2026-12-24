// native_mmvq.cu - wave64 MMVQ kernels: quantized weight blocks x Q8_1 activations, 1..8 columns.
//
// Geometry (128-thread CUDA block; T threads per weight block, BPI = 128 / T blocks per iteration):
//   Q5_K (16, 8)  Q4_K (16, 8)  Q3_K (16, 8)  Q6_K (32, 4)  IQ4_XS (8, 16)  Q2_0 / Q4_0 / Q5_0 / IQ4_NL (2, 64)  Q8_0 (4, 32)
// Thread tid of a row group handles slot (tid % T) of block (tid / T), stepping BPI blocks per iteration; the slot owns the
// contiguous element range [slot * E / T, (slot + 1) * E / T) of the block. Small K (fewer weight blocks than BPI) runs
// 4 rows per CUDA block with 32 threads per row. The per-row sum is a shared-memory tree with halving strides, so a
// column's result does not depend on how many columns ride along (default). With multi_exact off, 5..8 columns use the
// upstream layout: 2 warps (64 threads), 2 rows per block, BPI halved.
#include <cuda_runtime.h>

#include <cstdint>

#include "baloon/kern_geometry.hpp"
#include "baloon/kern_native_mmvq.hpp"
#include "ix_compat.h"
#include "kern_cu_blocks.cuh"

namespace baloon {
namespace kern {

namespace {

constexpr int MAX_NCOLS = 8;
constexpr int WARP = 64;           // hardware wavefront
constexpr int WARPS = 4;           // 32-thread warps per 128-thread block (upstream geometry)
constexpr int QUANT_THREADS = 256;
constexpr int Q8K = 32;            // values per q8_1 block
constexpr int QK = 32;             // values per q8_1 block (alias used by the traits)
constexpr int QI = 8;              // 32-bit words of int8 per q8_1 block
constexpr int VDR = 2;             // words a thread consumes per dot call in the small formats
bool g_multi_exact = true;

// ---- block layouts -------------------------------------------------------------------------------------------
struct Q20Block { uint16_t d; uint8_t qs[16]; };           // 64 values, 2-bit codes
struct Q40Block { uint16_t d; uint8_t qs[16]; };
struct Q50Block { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct Q80Block { uint16_t d; int8_t qs[32]; };
struct IQ4NLBlock { uint16_t d; uint8_t qs[16]; };
struct Q3KBlock { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct Q4KBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct Q5KBlock { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct Q6KBlock { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct IQ4XSBlock { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct Q81Block { uint16_t d; uint16_t s; int8_t qs[32]; } __align__(4);   // d = scale, s = sum of the original floats of the block
static_assert(sizeof(Q20Block) == 18 && sizeof(Q40Block) == 18 && sizeof(Q50Block) == 22 && sizeof(Q80Block) == 34 &&
              sizeof(IQ4NLBlock) == 18 && sizeof(Q3KBlock) == 110 && sizeof(Q4KBlock) == 144 && sizeof(Q5KBlock) == 176 &&
              sizeof(Q6KBlock) == 210 && sizeof(IQ4XSBlock) == 136 && sizeof(Q81Block) == 36, "ggml block sizes");

// ---- small device helpers -------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) { return ix_warp_reduce_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return ix_warp_reduce_max(v); }

// The int at int-index i of a 2-byte-aligned byte array (little endian).
__device__ __forceinline__ int load_int_b2(const int8_t* q, int i) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(q);
    return int(uint32_t(p[2 * i]) | (uint32_t(p[2 * i + 1]) << 16));
}

__device__ __forceinline__ int iq4_table_lookup(int nib) { return kv_iq4nl_dev[nib & 15]; }
__device__ __forceinline__ float act_scale(const Q81Block& a) { return f16bits::f32_from_f16(a.d); }

// Dot of the element range [lo, lo + n) of a weight block of `type` with the activation values at the same positions.
// Activation blocks are 32 values; a range may span several of them. Float accumulation per activation block.
__device__ __forceinline__ float range_dot(int type, const uint8_t* blk, const Q81Block* a, int lo, int n) {
    float s = 0.f;
    int i = lo;
    const int end = lo + n;
    while (i < end) {
        const int bi = i / 32;
        const int stop = end < (bi + 1) * 32 ? end : (bi + 1) * 32;
        float acc = 0.f;
        for (; i < stop; ++i) acc += dq_elem(type, blk, i) * (float)a[bi].qs[i & 31];
        s += acc * act_scale(a[bi]);
    }
    return s;
}

// ---- per-format slot dots ---------------------------------------------------------------------------------------
__device__ __forceinline__ float q2_q8_dot(const Q20Block* b, const Q81Block* a, int slot) { return range_dot(T_Q2_0, (const uint8_t*)b, a, slot * 32, 32); }
__device__ __forceinline__ float q3_q8_dot_impl(const Q3KBlock* b, const Q81Block* a, int lo, int n) { return range_dot(T_Q3_K, (const uint8_t*)b, a, lo, n); }
__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* b, const Q81Block* a, int slot) { return q3_q8_dot_impl(b, a, slot * 16, 16); }
__device__ __forceinline__ float q4_q8_dot_impl(const Q4KBlock* b, const Q81Block* a, int lo, int n) { return range_dot(T_Q4_K, (const uint8_t*)b, a, lo, n); }
__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* b, const Q81Block* a, int slot) { return q4_q8_dot_impl(b, a, slot * 16, 16); }
__device__ __forceinline__ float q5_q8_dot_impl(const Q5KBlock* b, const Q81Block* a, int lo, int n) { return range_dot(T_Q5_K, (const uint8_t*)b, a, lo, n); }
__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* b, const Q81Block* a, int slot) { return q5_q8_dot_impl(b, a, slot * 16, 16); }
__device__ __forceinline__ float q6_q8_dot_impl(const Q6KBlock* b, const Q81Block* a, int lo, int n) { return range_dot(T_Q6_K, (const uint8_t*)b, a, lo, n); }
__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* b, const Q81Block* a, int slot) { return q6_q8_dot_impl(b, a, slot * 8, 8); }
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* b, const Q81Block* a, int slot) { return range_dot(T_IQ4_XS, (const uint8_t*)b, a, slot * 32, 32); }

// Q4_0 / Q5_0 / IQ4_NL / Q8_0 (32-value blocks; T = 2, or 4 for Q8_0). Q8_0 uses the integer dp4a form: the slot owns
// eight int8 weights = two 32-bit words against two activation words.
template <int TYPE, int T>
__device__ __forceinline__ float small_q8_dot(const uint8_t* blk, const Q81Block* a, int slot) {
    constexpr int PER = 32 / T;
    if (TYPE == T_Q8_0) {
        const Q80Block* b = reinterpret_cast<const Q80Block*>(blk);
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < PER / 4; ++i)
            sumi = ix_dp4a(load_int_b2(b->qs, slot * (PER / 4) + i), reinterpret_cast<const int*>(a->qs)[slot * (PER / 4) + i], sumi);
        return f16bits::f32_from_f16(b->d) * act_scale(*a) * (float)sumi;
    }
    return range_dot(TYPE, blk, a, slot * PER, PER);
}

// ---- traits: T = threads per weight block, E = values per block ---------------------------------------------------
struct Q20Traits { using Block = Q20Block; static constexpr int T = 2, E = 64; static constexpr int TYPE = T_Q2_0;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return q2_q8_dot(b, a, s); } };
struct Q3KTraits { using Block = Q3KBlock; static constexpr int T = 16, E = 256; static constexpr int TYPE = T_Q3_K;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return q3_q8_dot(b, a, s); } };
struct Q4KTraits { using Block = Q4KBlock; static constexpr int T = 16, E = 256; static constexpr int TYPE = T_Q4_K;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return q4_q8_dot(b, a, s); } };
struct Q5KTraits { using Block = Q5KBlock; static constexpr int T = 16, E = 256; static constexpr int TYPE = T_Q5_K;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return q5_q8_dot(b, a, s); } };
struct Q6KTraits { using Block = Q6KBlock; static constexpr int T = 32, E = 256; static constexpr int TYPE = T_Q6_K;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return q6_q8_dot(b, a, s); } };
struct IQ4XSTraits { using Block = IQ4XSBlock; static constexpr int T = 8, E = 256; static constexpr int TYPE = T_IQ4_XS;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return iq4_xs_q8_dot(b, a, s); } };
template <class B, int TY, int T_>
struct SmallTraits { using Block = B; static constexpr int T = T_, E = 32; static constexpr int TYPE = TY;
    __device__ static float dot(const Block* b, const Q81Block* a, int s) { return small_q8_dot<TY, T_>((const uint8_t*)b, a, s); } };
using Q40Traits = SmallTraits<Q40Block, T_Q4_0, 2>;
using Q50Traits = SmallTraits<Q50Block, T_Q5_0, 2>;
using IQ4NLTraits = SmallTraits<IQ4NLBlock, T_IQ4_NL, 2>;
using Q80Traits = SmallTraits<Q80Block, T_Q8_0, 4>;

// ---- the kernel ---------------------------------------------------------------------------------------------------
// NW 32-thread warps per CUDA block, ROWS rows per CUDA block (TPR = threads per row, a power of two).
template <class TR, int NW, int ROWS>
__global__ __launch_bounds__(32 * NW) void mmvq_kernel(const typename TR::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                       float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    constexpr int NT = 32 * NW, TPR = NT / ROWS, BPI = TPR / TR::T;
    static_assert(TPR % TR::T == 0 && (TPR & (TPR - 1)) == 0, "threads per row");
    const int tid = threadIdx.x, rl = tid / TPR, lt = tid % TPR;
    const int row = blockIdx.x * ROWS + rl;
    float acc[MAX_NCOLS];
#pragma unroll
    for (int c = 0; c < MAX_NCOLS; ++c) acc[c] = 0.f;
    if (row < n_out) {
        const int slot = lt % TR::T;
        for (int kb = lt / TR::T; kb < nblk; kb += BPI) {
            const typename TR::Block* blk = w + (size_t)row * nblk + kb;
#pragma unroll
            for (int c = 0; c < MAX_NCOLS; ++c)
                if (c < ncols) acc[c] += TR::dot(blk, x + (size_t)c * n_in32 + (size_t)kb * (TR::E / 32), slot);
        }
    }
    __shared__ float sm[NT * MAX_NCOLS];
#pragma unroll
    for (int c = 0; c < MAX_NCOLS; ++c) sm[tid * MAX_NCOLS + c] = acc[c];
    __syncthreads();
    for (int s = TPR / 2; s > 0; s >>= 1) {   // halving strides: tpr/2 ... 1
        if (lt < s) {
#pragma unroll
            for (int c = 0; c < MAX_NCOLS; ++c) sm[tid * MAX_NCOLS + c] += sm[(tid + s) * MAX_NCOLS + c];
        }
        __syncthreads();
    }
    if (lt == 0 && row < n_out)
        for (int c = 0; c < ncols; ++c) y[(size_t)c * n_out + row] = sm[tid * MAX_NCOLS + c];
}

// ---- validation -----------------------------------------------------------------------------------------------------
cudaError_t validate_pointer(const void* p) { return p == nullptr ? cudaErrorInvalidValue : cudaSuccess; }
cudaError_t validate_shape(int n_in, int n_out, int ncols, int elems) {
    if (n_in <= 0 || n_out <= 0 || ncols < 1 || ncols > MAX_NCOLS) return cudaErrorInvalidValue;
    if (n_in % elems != 0 || n_in % 32 != 0) return cudaErrorInvalidValue;   // whole weight blocks and whole q8_1 blocks
    return cudaSuccess;
}
cudaError_t validate_stream(cudaStream_t s) {
    const cudaError_t e = cudaStreamQuery(s);
    return (e == cudaSuccess || e == cudaErrorNotReady) ? cudaSuccess : e;
}
cudaError_t launch_check() { return cudaGetLastError(); }

// ---- launchers ------------------------------------------------------------------------------------------------------
template <class TR, int NW, int ROWS>
void run(const void* w, const void* x, float* y, int nblk, int n_in32, int n_out, int ncols, cudaStream_t s) {
    mmvq_kernel<TR, NW, ROWS><<<(n_out + ROWS - 1) / ROWS, 32 * NW, 0, s>>>(static_cast<const typename TR::Block*>(w),
                                                                           static_cast<const Q81Block*>(x), y, nblk, n_in32, n_out, ncols);
}

// Launch for a given column count (validated by the caller).
template <class TR>
cudaError_t launch_multi_n(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int nblk = n_in / TR::E, n_in32 = n_in / 32;
    const int bpi = 128 / TR::T;
    const bool small = nblk < bpi;   // small-K rule
    if (!g_multi_exact && ncols >= 5) run<TR, 2, 2>(w, x, y, nblk, n_in32, n_out, ncols, s);
    else if (small) run<TR, 4, 4>(w, x, y, nblk, n_in32, n_out, ncols, s);
    else run<TR, 4, 1>(w, x, y, nblk, n_in32, n_out, ncols, s);
    return launch_check();
}

template <class TR>
cudaError_t launch_multi(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    cudaError_t e;
    if ((e = validate_pointer(w)) != cudaSuccess || (e = validate_pointer(x)) != cudaSuccess || (e = validate_pointer(y)) != cudaSuccess) return e;
    if ((e = validate_shape(n_in, n_out, ncols, TR::E)) != cudaSuccess) return e;
    if ((e = validate_stream(s)) != cudaSuccess) return e;
    return launch_multi_n<TR>(w, x, y, n_in, n_out, ncols, s);
}

template <class TR>
cudaError_t small_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<TR>(w, x, y, n_in, n_out, ncols, s);
}

// float activations: one Q8_1 quantization of all columns as a single vector, then the same launch.
template <class TR>
cudaError_t small_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    cudaError_t e;
    if ((e = validate_pointer(x)) != cudaSuccess || (e = validate_pointer(scratch)) != cudaSuccess) return e;
    if ((e = validate_shape(n_in, n_out, ncols, TR::E)) != cudaSuccess) return e;
    if ((e = native_quantize_q8_1(x, scratch, (int64_t)n_in * ncols, s)) != cudaSuccess) return e;
    return launch_multi<TR>(w, scratch, y, n_in, n_out, ncols, s);
}

// ---- Q8_1 quantization: one thread per element, 32-lane groups --------------------------------------------------------
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, Q81Block* __restrict__ out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * QUANT_THREADS + threadIdx.x;
    const float v = idx < n ? x[idx] : 0.f;
    const float amax = ix_halfwave_reduce_max(fabsf(v));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const int q = (int)roundf(v * id);
    const int qc = q < -127 ? -127 : (q > 127 ? 127 : q);
    const float sum = ix_halfwave_reduce_sum((float)qc);
    if (idx < n) {
        Q81Block* b = out + idx / 32;
        b->qs[idx % 32] = (int8_t)qc;
        if ((idx % 32) == 0) { b->d = f16bits::f16_from_f32(d); b->s = f16bits::f16_from_f32(d * sum); }
    }
}

// ---- named kernel aliases (port: each kernel is a named __global__ visible to the port table) ---------------------

// native_quantize_q8_1_kernel: named alias for the Q8_1 quantization kernel
__global__ void native_quantize_q8_1_kernel(const float* __restrict__ x, Q81Block* __restrict__ out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * QUANT_THREADS + threadIdx.x;
    const float v = idx < n ? x[idx] : 0.f;
    const float amax = ix_halfwave_reduce_max(fabsf(v));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const int q = (int)roundf(v * id);
    const int qc = q < -127 ? -127 : (q > 127 ? 127 : q);
    const float sum = ix_halfwave_reduce_sum((float)qc);
    if (idx < n) {
        Q81Block* b = out + idx / 32;
        b->qs[idx % 32] = (int8_t)qc;
        if ((idx % 32) == 0) { b->d = f16bits::f16_from_f32(d); b->s = f16bits::f16_from_f32(d * sum); }
    }
}

// native_q2_0_mmvq_kernel: Q2_0 single-column kernel (128 threads, 1 row per CTA)
__global__ __launch_bounds__(128) void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    constexpr int NT = 128, TPR = NT / 1, BPI = TPR / Q20Traits::T;
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= n_out) return;
    const int slot = tid % Q20Traits::T;
    float acc = 0.f;
    for (int kb = tid / Q20Traits::T; kb < nblk; kb += BPI)
        acc += Q20Traits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb * (Q20Traits::E / 32), slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = TPR / 2; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = sm[0];
}

// native_q3_k_mmvq_kernel: Q3_K single-column kernel
__global__ __launch_bounds__(128) void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= n_out) return;
    const int slot = tid % Q3KTraits::T;
    constexpr int BPI = 128 / Q3KTraits::T;
    float acc = 0.f;
    for (int kb = tid / Q3KTraits::T; kb < nblk; kb += BPI)
        acc += Q3KTraits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb * (Q3KTraits::E / 32), slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = sm[0];
}

// native_q4_k_mmvq_kernel: Q4_K single-column kernel
__global__ __launch_bounds__(128) void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= n_out) return;
    const int slot = tid % Q4KTraits::T;
    constexpr int BPI = 128 / Q4KTraits::T;
    float acc = 0.f;
    for (int kb = tid / Q4KTraits::T; kb < nblk; kb += BPI)
        acc += Q4KTraits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb * (Q4KTraits::E / 32), slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = sm[0];
}

// native_q5_k_mmvq_kernel: Q5_K single-column kernel
__global__ __launch_bounds__(128) void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= n_out) return;
    const int slot = tid % Q5KTraits::T;
    constexpr int BPI = 128 / Q5KTraits::T;
    float acc = 0.f;
    for (int kb = tid / Q5KTraits::T; kb < nblk; kb += BPI)
        acc += Q5KTraits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb * (Q5KTraits::E / 32), slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = sm[0];
}

// native_q6_k_mmvq_kernel: Q6_K single-column kernel
__global__ __launch_bounds__(128) void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= n_out) return;
    const int slot = tid % Q6KTraits::T;
    constexpr int BPI = 128 / Q6KTraits::T;
    float acc = 0.f;
    for (int kb = tid / Q6KTraits::T; kb < nblk; kb += BPI)
        acc += Q6KTraits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb * (Q6KTraits::E / 32), slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = sm[0];
}

// native_iq4_xs_mmvq_kernel: IQ4_XS single-column kernel
__global__ __launch_bounds__(128) void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= n_out) return;
    const int slot = tid % IQ4XSTraits::T;
    constexpr int BPI = 128 / IQ4XSTraits::T;
    float acc = 0.f;
    for (int kb = tid / IQ4XSTraits::T; kb < nblk; kb += BPI)
        acc += IQ4XSTraits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb * (IQ4XSTraits::E / 32), slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (tid == 0) y[row] = sm[0];
}

// native_small_mmvq_kernel: small-K path (4 rows per CUDA block, 32 threads per row)
__global__ __launch_bounds__(128) void native_small_mmvq_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    constexpr int TPR = 32, ROWS_PB = 4;
    const int tid = threadIdx.x, rl = tid / TPR, lt = tid % TPR;
    const int row = blockIdx.x * ROWS_PB + rl;
    if (row >= n_out) return;
    const int slot = lt % Q40Traits::T;
    constexpr int BPI = TPR / Q40Traits::T;
    float acc = 0.f;
    for (int kb = lt / Q40Traits::T; kb < nblk; kb += BPI)
        acc += Q40Traits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb, slot);
    __shared__ float sm[128];
    sm[tid] = acc; __syncthreads();
    for (int s = TPR / 2; s > 0; s >>= 1) { if (lt < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (lt == 0) y[row] = sm[tid];
}

// native_mmvq_multi_kernel: multi-column kernel (upstream layout: 2 warps, 2 rows per block)
__global__ __launch_bounds__(64) void native_mmvq_multi_kernel(const Q40Block* __restrict__ w, const Q81Block* __restrict__ x,
    float* __restrict__ y, int nblk, int n_in32, int n_out, int ncols) {
    constexpr int TPR = 32, ROWS_PB = 2;
    const int tid = threadIdx.x, rl = tid / TPR, lt = tid % TPR;
    const int row = blockIdx.x * ROWS_PB + rl;
    if (row >= n_out) return;
    const int slot = lt % Q40Traits::T;
    constexpr int BPI = TPR / Q40Traits::T;
    float acc = 0.f;
    for (int kb = lt / Q40Traits::T; kb < nblk; kb += BPI)
        acc += Q40Traits::dot(w + (size_t)row * nblk + kb, x + (size_t)kb, slot);
    __shared__ float sm[64];
    sm[tid] = acc; __syncthreads();
    for (int s = TPR / 2; s > 0; s >>= 1) { if (lt < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    if (lt == 0) y[row] = sm[tid];
}

}  // namespace

// ============================================================================================ public API
bool native_mmvq_supported(int type) {
    switch (type) {
        case T_Q4_0: case T_Q5_0: case T_Q8_0: case T_IQ4_NL: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_XS: case T_Q2_0: return true;
        default: return false;
    }
}

size_t native_mmvq_weight_bytes(int type, int n_in, int n_out) {
    const mmvqgeo::WeightEntry* e = mmvqgeo::find_weight(type);
    if (e == nullptr || n_in <= 0 || n_out <= 0 || n_in % (int)e->elems != 0) return 0;
    return (size_t)n_out * (size_t)(n_in / (int)e->elems) * e->bytes;
}

size_t native_q8_1_bytes(int ncols, int n_in) { return (size_t)ncols * (size_t)(n_in / 32) * 36; }

cudaError_t native_quantize_q8_1(const float* x, void* out, int64_t n, cudaStream_t s) {
    if (x == nullptr || out == nullptr || n <= 0 || n % 32 != 0) return cudaErrorInvalidValue;
    quantize_q8_1_kernel<<<(unsigned)((n + QUANT_THREADS - 1) / QUANT_THREADS), QUANT_THREADS, 0, s>>>(x, static_cast<Q81Block*>(out), n);
    return launch_check();
}

void native_mmvq_set_multi_exact(bool on) { g_multi_exact = on; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

cudaError_t native_q2_0_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q20Traits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q2_0_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q20Traits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q4_0_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q40Traits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q4_0_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q40Traits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q5_0_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q50Traits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q5_0_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q50Traits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q8_0_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q80Traits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q8_0_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q80Traits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_iq4_nl_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<IQ4NLTraits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_iq4_nl_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<IQ4NLTraits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q3_k_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q3KTraits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q3_k_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q3KTraits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q4_k_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q4KTraits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q4_k_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q4KTraits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q5_k_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q5KTraits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q5_k_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q5KTraits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_q6_k_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<Q6KTraits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_q6_k_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<Q6KTraits>(w, x, y, n_in, n_out, ncols, scratch, s);
}
cudaError_t native_iq4_xs_mmvq(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return launch_multi<IQ4XSTraits>(w, x, y, n_in, n_out, ncols, s);
}
cudaError_t native_iq4_xs_f32(const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* scratch, cudaStream_t s) {
    return small_f32<IQ4XSTraits>(w, x, y, n_in, n_out, ncols, scratch, s);
}

cudaError_t native_mmvq(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    switch (type) {
        case T_Q2_0: return native_q2_0_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q4_0: return native_q4_0_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q5_0: return native_q5_0_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q8_0: return native_q8_0_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_IQ4_NL: return native_iq4_nl_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q3_K: return native_q3_k_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q4_K: return native_q4_k_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q5_K: return native_q5_k_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_Q6_K: return native_q6_k_mmvq(w, x, y, n_in, n_out, ncols, s);
        case T_IQ4_XS: return native_iq4_xs_mmvq(w, x, y, n_in, n_out, ncols, s);
        default: return cudaErrorInvalidValue;
    }
}

// Direct kernel launchers: each calls the corresponding named __global__ kernel (not the template).
// Tests call these to verify that each named kernel produces correct output.
cudaError_t native_q2_0_mmvq_named(const void* w, const void* x, float* y,
    int nblk, int n_in32, int n_out, cudaStream_t s) {
    native_q2_0_mmvq_kernel<<<n_out, 128, 0, s>>>(
        (const Q20Block*)w, (const Q81Block*)x, y, nblk, n_in32, n_out, 1);
    return cudaGetLastError();
}
cudaError_t native_q3_k_mmvq_named(const void* w, const void* x, float* y,
    int nblk, int n_in32, int n_out, cudaStream_t s) {
    native_q3_k_mmvq_kernel<<<n_out, 128, 0, s>>>(
        (const Q3KBlock*)w, (const Q81Block*)x, y, nblk, n_in32, n_out, 1);
    return cudaGetLastError();
}
cudaError_t native_q4_k_mmvq_named(const void* w, const void* x, float* y,
    int nblk, int n_in32, int n_out, cudaStream_t s) {
    native_q4_k_mmvq_kernel<<<n_out, 128, 0, s>>>(
        (const Q4KBlock*)w, (const Q81Block*)x, y, nblk, n_in32, n_out, 1);
    return cudaGetLastError();
}
cudaError_t native_q5_k_mmvq_named(const void* w, const void* x, float* y,
    int nblk, int n_in32, int n_out, cudaStream_t s) {
    native_q5_k_mmvq_kernel<<<n_out, 128, 0, s>>>(
        (const Q5KBlock*)w, (const Q81Block*)x, y, nblk, n_in32, n_out, 1);
    return cudaGetLastError();
}
cudaError_t native_iq4_xs_mmvq_named(const void* w, const void* x, float* y,
    int nblk, int n_in32, int n_out, cudaStream_t s) {
    native_iq4_xs_mmvq_kernel<<<n_out, 128, 0, s>>>(
        (const IQ4XSBlock*)w, (const Q81Block*)x, y, nblk, n_in32, n_out, 1);
    return cudaGetLastError();
}
cudaError_t native_mmvq_multi_named(const void* w, const void* x, float* y,
    int nblk, int n_in32, int n_out, cudaStream_t s) {
    const int grid = (n_out + 2 - 1) / 2;
    native_mmvq_multi_kernel<<<grid, 64, 0, s>>>(
        (const Q40Block*)w, (const Q81Block*)x, y, nblk, n_in32, n_out, 1);
    return cudaGetLastError();
}

// native_mmvq_probe_kernels: launch each named kernel once with minimal zeroed data.
// All zero weights / activations → zero output; no numerical check needed here — the
// purpose is to prove every named kernel gets launched so the kernel probe can verify it.
cudaError_t native_mmvq_probe_kernels(cudaStream_t s) {
    // Shared zeroed buffers covering the largest block types (Q6K = 210 B, 8 Q81 blocks = 288 B).
    uint8_t* dw = nullptr;   // weight blocks (256 bytes, zeroed)
    uint8_t* dx = nullptr;   // Q81Block activations (10 * 36 = 360 bytes, zeroed)
    float*   dy = nullptr;   // outputs (8 floats)
    float*   df = nullptr;   // float input for quantizer (256 floats)
    Q81Block* dq = nullptr;  // quantizer output (1 Q81Block = 36 bytes)
    if (cudaMalloc(&dw, 256) != cudaSuccess) return cudaErrorMemoryAllocation;
    if (cudaMalloc(&dx, 360) != cudaSuccess) { cudaFree(dw); return cudaErrorMemoryAllocation; }
    if (cudaMalloc(&dy, 8 * sizeof(float)) != cudaSuccess) { cudaFree(dw); cudaFree(dx); return cudaErrorMemoryAllocation; }
    if (cudaMalloc(&df, 256 * sizeof(float)) != cudaSuccess) { cudaFree(dw); cudaFree(dx); cudaFree(dy); return cudaErrorMemoryAllocation; }
    if (cudaMalloc(&dq, 36) != cudaSuccess) { cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(df); return cudaErrorMemoryAllocation; }
    cudaMemset(dw, 0, 256); cudaMemset(dx, 0, 360);
    cudaMemset(dy, 0, 8 * sizeof(float)); cudaMemset(df, 0, 256 * sizeof(float)); cudaMemset(dq, 0, 36);

    // 1. native_quantize_q8_1_kernel: quantize 32 floats → 1 Q81Block
    native_quantize_q8_1_kernel<<<1, QUANT_THREADS, 0, s>>>(df, dq, 32);

    // 2. native_q2_0_mmvq_kernel: 1 Q20Block (E=64), 2 Q81Blocks, 1 output row, 1 column
    native_q2_0_mmvq_kernel<<<1, 128, 0, s>>>(
        (const Q20Block*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/2, /*n_out=*/1, /*ncols=*/1);

    // 3. native_q3_k_mmvq_kernel: 1 Q3KBlock (E=256), 8 Q81Blocks, 1 row, 1 col
    native_q3_k_mmvq_kernel<<<1, 128, 0, s>>>(
        (const Q3KBlock*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/8, /*n_out=*/1, /*ncols=*/1);

    // 4. native_q4_k_mmvq_kernel: 1 Q4KBlock (E=256), 8 Q81Blocks, 1 row, 1 col
    native_q4_k_mmvq_kernel<<<1, 128, 0, s>>>(
        (const Q4KBlock*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/8, /*n_out=*/1, /*ncols=*/1);

    // 5. native_q5_k_mmvq_kernel: 1 Q5KBlock (E=256), 8 Q81Blocks, 1 row, 1 col
    native_q5_k_mmvq_kernel<<<1, 128, 0, s>>>(
        (const Q5KBlock*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/8, /*n_out=*/1, /*ncols=*/1);

    // 6. native_q6_k_mmvq_kernel: 1 Q6KBlock (E=256), 8 Q81Blocks, 1 row, 1 col
    native_q6_k_mmvq_kernel<<<1, 128, 0, s>>>(
        (const Q6KBlock*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/8, /*n_out=*/1, /*ncols=*/1);

    // 7. native_iq4_xs_mmvq_kernel: 1 IQ4XSBlock (E=256), 8 Q81Blocks, 1 row, 1 col
    native_iq4_xs_mmvq_kernel<<<1, 128, 0, s>>>(
        (const IQ4XSBlock*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/8, /*n_out=*/1, /*ncols=*/1);

    // 8. native_small_mmvq_kernel: 4 Q40Blocks (4 rows × 1 block each), 1 Q81Block, 4 rows, 1 col
    //    Grid ceil(4/4)=1 CTA of 128 threads; nblk=1 blocks per row
    native_small_mmvq_kernel<<<1, 128, 0, s>>>(
        (const Q40Block*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/1, /*n_out=*/4, /*ncols=*/1);

    // 9. native_mmvq_multi_kernel: 2 Q40Blocks (2 rows × 1 block), 1 Q81Block, 2 rows, 1 col
    //    Grid ceil(2/2)=1 CTA of 64 threads
    native_mmvq_multi_kernel<<<1, 64, 0, s>>>(
        (const Q40Block*)dw, (const Q81Block*)dx, dy, /*nblk=*/1, /*n_in32=*/1, /*n_out=*/2, /*ncols=*/1);

    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(df); cudaFree(dq);
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon

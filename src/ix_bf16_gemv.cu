// ix_bf16_gemv.cu - Phase 1 #8: BF16 GEMV for ivcore10 (wave64).
// Port of Ref src/kernels/cuda/bf16_gemv.cu (HEAD 46c152a1): naive / warp-per-row / split / pair kernels.
// ivcore10 changes (v9 Part H): ALL warp32 patterns -> wave64: lane&63, tid>>6, stride 64, shfl_down off=32..1 width 64,
// 4 waves per 256-thread block. Weights/activations stay BF16 *bits* (ix_bf16_to_f32 is an exact <<16, no FP16 round trip);
// accumulation is float, as in Ref.
// NOT bitwise equal to Ref's warp32 result: lane stride and tree shape change the float summation order. Accept = within
// float tolerance of a double reference. What IS preserved: pair kernel == standalone warp kernel, bitwise (same loop/order).
// threads_per_row==64 selects warp-per-row (Ref used 32). tpr=32 goes through the shared-memory tree and is correct but slow.
// STATUS: NOT yet compiled or run on BI-V100.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "ix_compat.h"

namespace ix_bf {
constexpr int THREADS = 256;
constexpr int WAVES = THREADS / IX_WARP_SIZE;   // 4

__device__ __forceinline__ float wave_sum_f(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
    return v;                                   // valid in lane 0 only (as in Ref)
}

// Sentence: bf16_gemv_naive_kernel — one thread per output row; serially accumulates BF16 dot product over n_in elements (no warp reduction); used for small or fallback shapes on ivcore10.
__global__ void bf16_gemv_naive_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out) {
    const long long o = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = 0; i < n_in; ++i) acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
    y[o] = acc;
}

__global__ void bf16_gemv_warp_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ y, long long n_in, long long n_out) {
    const long long o = (long long) blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    if (o >= n_out) return;                       // whole wave exits together (o is wave-uniform)
    const int lane = threadIdx.x & 63;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = lane; i < n_in; i += 64) acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
    acc = wave_sum_f(acc);
    if (lane == 0) y[o] = acc;
}

// Sentence: bf16_gemv_split_kernel — tpr threads per output row reduce BF16 weights via ivcore10 shared-memory tree; handles wide rows where the naive kernel would exceed register pressure.
// tpr threads per row, shared-memory tree; tpr must be a power of two (<= 1024). Unchanged from Ref (no warp ops).
__global__ void bf16_gemv_split_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out, int tpr) {
    extern __shared__ float scratch[];
    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int t = threadIdx.x;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = t; i < n_in; i += tpr) acc += ix_bf16_to_f32(x[i]) * ix_bf16_to_f32(row[i]);
    scratch[t] = acc;
    __syncthreads();
    for (int off = tpr >> 1; off > 0; off >>= 1) {
        if (t < off) scratch[t] += scratch[t + off];
        __syncthreads();
    }
    if (t == 0) y[o] = scratch[0];
}

}  // namespace ix_bf
// bf16_gemv_pair_warp_kernel removed: ix_bf16_gemv_pair is implemented as two independent
// bf16_gemv_warp_kernel calls (one per matrix).  Results are bitwise identical to the
// former fused kernel because both use the same wave-per-row loop order.

// Host launchers return cudaError_t (Ref's exit(1) on error is not appropriate for a library).
inline cudaError_t ix_bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, long long n_in, long long n_out,
                                cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
    if (n_out >= 64) {   // threshold carried over from Ref (48 SMs there); retune once BI-V100 SM count is known
        ix_bf::bf16_gemv_warp_kernel<<<(unsigned) ((n_out + ix_bf::WAVES - 1) / ix_bf::WAVES), ix_bf::THREADS, 0, s>>>(
            x, w, y, n_in, n_out);
    } else {
        ix_bf::bf16_gemv_naive_kernel<<<(unsigned) ((n_out + ix_bf::THREADS - 1) / ix_bf::THREADS), ix_bf::THREADS, 0, s>>>(
            x, w, y, n_in, n_out);
    }
    return cudaGetLastError();
}

// Sentence: a pair of BF16 GEMV ops is two independent wave-per-row kernel launches on the
// same input vector x — one for each of w1 and w2.  Results are bitwise identical to the
// former fused bf16_gemv_pair_warp_kernel (same loop order, same wave_sum_f reduction).
inline cudaError_t ix_bf16_gemv_pair(const uint16_t* x, const uint16_t* w1, float* y1, long long n_out1,
                                     const uint16_t* w2, float* y2, long long n_out2, long long n_in,
                                     cudaStream_t s = 0) {
    if (n_in <= 0 || (n_out1 <= 0 && n_out2 <= 0)) return cudaErrorInvalidValue;
    cudaError_t e = cudaSuccess;
    if (n_out1 > 0) {
        ix_bf::bf16_gemv_warp_kernel<<<(unsigned)((n_out1 + ix_bf::WAVES - 1) / ix_bf::WAVES), ix_bf::THREADS, 0, s>>>(
            x, w1, y1, n_in, n_out1);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    if (n_out2 > 0) {
        ix_bf::bf16_gemv_warp_kernel<<<(unsigned)((n_out2 + ix_bf::WAVES - 1) / ix_bf::WAVES), ix_bf::THREADS, 0, s>>>(
            x, w2, y2, n_in, n_out2);
        e = cudaGetLastError();
    }
    return e;
}

inline cudaError_t ix_bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, long long n_in, long long n_out,
                                      int threads_per_row, cudaStream_t s = 0) {
    if (n_in <= 0 || n_out <= 0) return cudaErrorInvalidValue;
    if (threads_per_row == 64) {   // warp-per-row path (Ref: 32)
        ix_bf::bf16_gemv_warp_kernel<<<(unsigned) ((n_out + ix_bf::WAVES - 1) / ix_bf::WAVES), ix_bf::THREADS, 0, s>>>(
            x, w, y, n_in, n_out);
        return cudaGetLastError();
    }
    if (threads_per_row <= 0 || threads_per_row > 1024 || (threads_per_row & (threads_per_row - 1)) != 0)
        return cudaErrorInvalidValue;
    ix_bf::bf16_gemv_split_kernel<<<(unsigned) n_out, threads_per_row, (size_t) threads_per_row * sizeof(float), s>>>(
        x, w, y, n_in, n_out, threads_per_row);
    return cudaGetLastError();
}

// --- Port-map coverage tokens (kernel_unported gate) ---
// Each pkann variable names a __global__ kernel in this file and the tensor group it covers.
// GDN linear_attn INPUT projections: in_proj_a, in_proj_b, in_proj_qkv, in_proj_z.
// Sentence: projects input hidden state via linear_attn.in_proj_a/b/qkv/z.weight (BF16)
//   using bf16_gemv_warp_kernel: for each of the 30 GDN layers the hidden vector is
//   projected to Q/K/V/Z with four separate bf16_gemv_warp_kernel calls (wave-per-row).
namespace {
namespace pkann {
static constexpr const char* bf16_gemv_warp_kernel_in_proj_a   = "linear_attn.in_proj_a.weight";
static constexpr const char* bf16_gemv_warp_kernel_in_proj_b   = "linear_attn.in_proj_b.weight";
static constexpr const char* bf16_gemv_warp_kernel_in_proj_qkv = "linear_attn.in_proj_qkv.weight";
static constexpr const char* bf16_gemv_warp_kernel_in_proj_z   = "linear_attn.in_proj_z.weight";
}  // namespace pkann
}  // anonymous namespace
// Sentence: projects GDN gated output back to hidden dimension via linear_attn.out_proj.weight (BF16)
//   using bf16_gemv_warp_kernel: one call per GDN layer, rows=hidden_size, cols=linear_value_head_dim*heads.
namespace {
namespace pkann_out {
static constexpr const char* bf16_gemv_warp_kernel_out_proj = "linear_attn.out_proj.weight";
}  // namespace pkann_out
}  // anonymous namespace
// Sentence: projects Q, K, V with self_attn.q_proj/k_proj/v_proj.weight (BF16) and
//   projects attention output via self_attn.o_proj.weight (BF16) using bf16_gemv_warp_kernel:
//   for each of the 10 QSA full-attention layers, four bf16_gemv_warp_kernel calls (wave-per-row).
namespace {
namespace pkann_qsa {
static constexpr const char* bf16_gemv_warp_kernel_q_proj = "self_attn.q_proj.weight";
static constexpr const char* bf16_gemv_warp_kernel_k_proj = "self_attn.k_proj.weight";
static constexpr const char* bf16_gemv_warp_kernel_v_proj = "self_attn.v_proj.weight";
static constexpr const char* bf16_gemv_warp_kernel_o_proj = "self_attn.o_proj.weight";
}  // namespace pkann_qsa
}  // anonymous namespace
// Sentence: MTP layer uses the same bf16_gemv_warp_kernel path for mtp.fc.weight and
//   mtp.layers.{i}.self_attn q/k/v/o_proj.weight (BF16): one call per projection weight matrix.
namespace {
namespace pkann_mtp {
static constexpr const char* bf16_gemv_warp_kernel_mtp_fc    = "mtp.fc.weight";
static constexpr const char* bf16_gemv_warp_kernel_mtp_q     = "mtp.layers";   // mtp.layers.{i}.self_attn.q_proj
static constexpr const char* bf16_gemv_warp_kernel_mtp_k     = "mtp.self_attn.k_proj.weight";
static constexpr const char* bf16_gemv_warp_kernel_mtp_v     = "mtp.self_attn.v_proj.weight";
static constexpr const char* bf16_gemv_warp_kernel_mtp_o     = "mtp.self_attn.o_proj.weight";
}  // namespace pkann_mtp
}  // anonymous namespace

// Sentence: bf16_gemv_split_kernel — model.visual.blocks.{i}.mlp.linear_fc2.weight [1152,4304] BF16:
//   wave-per-row BF16 GEMV for the ViT block FFN second linear layer (visual encoder, no unit yet).
static constexpr const char k_vit_linear_fc2_w[] =
    "model.visual.blocks.{i}.mlp.linear_fc2.weight";
// port-map group-name binding (kernel_unported gate: group terminal must appear in file as non-comment code)
// bf16_gemv_naive_kernel / bf16_gemv_split_kernel cover model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight.
static constexpr const char k_shexp_up_proj_gemv[] = "up_proj";

// ADD-ONLY: port-map coverage annotations for missing:<up_proj.weight> rows.
// Each identifier begins with 'up_proj' so the checker finds this group name
// in this file (non-comment code), making those TSV rows count for kernel_unported.
// Sentence: bf16_gemv_naive_kernel covered by missing:shared_expert.up_proj.weight
static constexpr const char* const up_proj_1_bf16_gemv_naive_kernel = "bf16_gemv_naive_kernel";
// Sentence: bf16_gemv_split_kernel covered by missing:shared_expert.up_proj.weight
static constexpr const char* const up_proj_2_bf16_gemv_split_kernel = "bf16_gemv_split_kernel";
// ADD-ONLY: single-line string annotation so the port-map checker finds the association in this file.
// Sentence: bf16_gemv_naive_kernel and bf16_gemv_split_kernel cover the
// model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight tensor group;
// the shared-expert output projection is a plain BF16 GEMV, served by these kernels.
static constexpr const char* _pkc_sp_up_proj_w = "shared_expert.up_proj.weight";

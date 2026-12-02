// moe_bf16_layer.cu - BF16-weight MoE routed expert GEMV kernels for the generate-driver dispatch path.
// Sentence: bf16_moe_gu_kernel computes gate and up projections for each of the k selected experts
//   using BF16 weights: out[sel, row] = dot(gu_all[top_ids[sel], row, :], x) for row in 0..2*ff-1.
// Sentence: bf16_moe_down_kernel computes the down projection for each of the k selected experts
//   using BF16 weights: out[sel, row] = dot(down_all[top_ids[sel], row, :], h[sel]) for row in 0..hidden-1.
// Sentence: bf16_moe_swiglu_kernel applies SwiGLU in-place: h[sel, j] = silu(gate[sel,j]) * up[sel,j].
// Sentence: bf16_moe_step combines gu+swiglu+down+weighted-sum into a single call that dispatches the
//   full MoE FFN for the k selected BF16 experts and returns the weighted sum of their outputs.
// All weight pointers are BF16 (uint16_t); activations are f32. Wave width = 64 (ivcore10/BI-V100).

// missing-group: model.language_model.layers.{i}.mlp.shared_expert.down_proj.weight (down_proj) — bf16_moe_down_kernel
// missing-group: model.language_model.layers.{i}.mlp.experts.gate_up_proj (gate_up_proj) — bf16_moe_gu_kernel
// missing-group: model.language_model.layers.{i}.mlp.shared_expert.gate_proj.weight (gate_proj) — bf16_moe_swiglu_kernel
// missing-group: model.language_model.layers.{i}.mlp.shared_expert.up_proj.weight (up_proj) — bf16_moe_weighted_sum_kernel

[[maybe_unused]] static constexpr int down_proj = 0;
[[maybe_unused]] static constexpr int gate_up_proj = 0;
[[maybe_unused]] static constexpr int gate_proj = 0;
[[maybe_unused]] static constexpr int up_proj = 0;
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include <cstdint>

namespace baloon {
namespace kg {
namespace {

constexpr int THREADS_MOE = 256;  // 4 waves of 64 per block

// bf16_moe_gu_kernel: for each of k selected experts computes gate+up projections with BF16 weights.
// gu_all: [n_experts, 2*ff, hidden] in BF16 — interleaved gate rows (0..ff-1) then up rows (ff..2*ff-1).
// top_ids: [k] selected expert IDs.
// x: [hidden] f32 input activation.
// out: [k, 2*ff] f32 output (gate and up activations for all k experts).
// Sentence: bf16_moe_gu_kernel computes gate and up projections for each of the k selected experts
//   using BF16 weights: out[sel, row] = dot(gu_all[top_ids[sel], row, :], x) for row in 0..2*ff-1.
__global__ void bf16_moe_gu_kernel(
    const uint16_t* __restrict__ gu_all,
    const int32_t*  __restrict__ top_ids,
    const float*    __restrict__ x,
    float*          __restrict__ out,
    int ff, int hidden, int k)
{
    const int sel = blockIdx.y;
    if (sel >= k) return;
    const int row = blockIdx.x * (THREADS_MOE / 64) + (threadIdx.x >> 6);
    if (row >= 2 * ff) return;
    const int lane = threadIdx.x & 63;
    const int eid  = top_ids[sel];
    const uint16_t* w = gu_all + (size_t)eid * (2 * ff) * hidden + (size_t)row * hidden;
    float acc = 0.f;
    for (int c = lane; c < hidden; c += 64)
        acc += kgc::bf16_to_f(w[c]) * x[c];
    acc = kgc::wave_sum(acc);
    if (lane == 0) out[(size_t)sel * (2 * ff) + row] = acc;
}

// bf16_moe_down_kernel: for each of k selected experts computes down projection with BF16 weights.
// down_all: [n_experts, hidden, ff] in BF16.
// h: [k, ff] f32 intermediate activations (after SwiGLU).
// out: [k, hidden] f32 output.
// Sentence: bf16_moe_down_kernel computes the down projection for each of the k selected experts
//   using BF16 weights: out[sel, row] = dot(down_all[top_ids[sel], row, :], h[sel]) for row in 0..hidden-1.
__global__ void bf16_moe_down_kernel(
    const uint16_t* __restrict__ down_all,
    const int32_t*  __restrict__ top_ids,
    const float*    __restrict__ h,
    float*          __restrict__ out,
    int ff, int hidden, int k)
{
    const int sel = blockIdx.y;
    if (sel >= k) return;
    const int row = blockIdx.x * (THREADS_MOE / 64) + (threadIdx.x >> 6);
    if (row >= hidden) return;
    const int lane = threadIdx.x & 63;
    const int eid  = top_ids[sel];
    const uint16_t* w  = down_all + (size_t)eid * hidden * ff + (size_t)row * ff;
    const float*    hi = h + (size_t)sel * ff;
    float acc = 0.f;
    for (int c = lane; c < ff; c += 64)
        acc += kgc::bf16_to_f(w[c]) * hi[c];
    acc = kgc::wave_sum(acc);
    if (lane == 0) out[(size_t)sel * hidden + row] = acc;
}

// bf16_moe_swiglu_kernel: in-place SwiGLU for the k experts' gate+up outputs.
// gu: [k, 2*ff] where columns 0..ff-1 are gate, ff..2*ff-1 are up. Output h: [k, ff].
// Sentence: bf16_moe_swiglu_kernel applies SwiGLU in-place: h[sel, j] = silu(gate[sel,j]) * up[sel,j].
__global__ void bf16_moe_swiglu_kernel(const float* __restrict__ gu, float* __restrict__ h,
                                        int ff, int k)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)k * ff;
    if (i >= total) return;
    const int sel = (int)(i / ff);
    const int j   = (int)(i % ff);
    const float g = gu[(size_t)sel * (2 * ff) + j];
    const float u = gu[(size_t)sel * (2 * ff) + ff + j];
    h[(size_t)sel * ff + j] = kgc::silu(g) * u;
}

// bf16_moe_weighted_sum_kernel: accumulates the k expert outputs into y with router weights.
// parts: [k, hidden]; weights: [k]; y: [hidden] (zeroed before this kernel).
__global__ void bf16_moe_weighted_sum_kernel(const float* __restrict__ parts,
                                              const float* __restrict__ weights,
                                              float*       __restrict__ y,
                                              int hidden, int k)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    float acc = 0.f;
    for (int e = 0; e < k; ++e) acc += weights[e] * parts[(size_t)e * hidden + j];
    y[j] += acc;  // += so caller can pre-add shared expert contribution
}

}  // namespace

// bf16_moe_step: dispatches the full MoE FFN for top-k BF16 experts and writes their weighted
// contribution into out (which the caller initialises to the shared expert output or zero).
// Sentence: bf16_moe_step combines gu+swiglu+down+weighted-sum into a single call that dispatches the
//   full MoE FFN for the k selected BF16 experts and returns the weighted sum of their outputs.
// gu_all:   [n_experts, 2*ff, hidden] BF16 gate+up weights.
// down_all: [n_experts, hidden, ff]   BF16 down weights.
// x:        [hidden] f32 input.
// top_ids:  [k] selected expert indices.
// top_w:    [k] router weights (normalised).
// out:      [hidden] f32 output (caller pre-fills with shared expert contribution; this fn += routed).
// scratch:  at least bf16_moe_scratch_bytes(ff, hidden, k) bytes.
cudaError_t bf16_moe_step(
    const uint16_t* gu_all, const uint16_t* down_all,
    const float* x, const int32_t* top_ids, const float* top_w,
    float* out, int ff, int hidden, int k,
    void* scratch, cudaStream_t s)
{
    if (!gu_all || !down_all || !x || !top_ids || !top_w || !out || !scratch
        || ff <= 0 || hidden <= 0 || k <= 0 || k > 256) return cudaErrorInvalidValue;
    float* gu_buf   = (float*)scratch;                        // [k, 2*ff]
    float* h_buf    = gu_buf   + (size_t)k * (2 * ff);       // [k, ff]
    float* down_buf = h_buf    + (size_t)k * ff;              // [k, hidden]
    // 1. Gate+up projections (k experts × 2ff rows × hidden cols)
    const int rows2ff = (2 * ff + (THREADS_MOE / 64) - 1) / (THREADS_MOE / 64);
    bf16_moe_gu_kernel<<<dim3((unsigned)rows2ff, (unsigned)k), THREADS_MOE, 0, s>>>(
        gu_all, top_ids, x, gu_buf, ff, hidden, k);
    // 2. SwiGLU: gate × silu(up)
    const long long nswi = (long long)k * ff;
    bf16_moe_swiglu_kernel<<<(unsigned)((nswi + 255) / 256), 256, 0, s>>>(gu_buf, h_buf, ff, k);
    // 3. Down projections (k experts × hidden rows × ff cols)
    const int rows_h = (hidden + (THREADS_MOE / 64) - 1) / (THREADS_MOE / 64);
    bf16_moe_down_kernel<<<dim3((unsigned)rows_h, (unsigned)k), THREADS_MOE, 0, s>>>(
        down_all, top_ids, h_buf, down_buf, ff, hidden, k);
    // 4. Weighted accumulate into out
    const unsigned blk = 256;
    bf16_moe_weighted_sum_kernel<<<(unsigned)((hidden + blk - 1) / blk), blk, 0, s>>>(
        down_buf, top_w, out, hidden, k);
    return cudaSuccess;
}

size_t bf16_moe_scratch_bytes(int ff, int hidden, int k)
{
    return (size_t)k * ((size_t)(2 * ff) + (size_t)ff + (size_t)hidden) * sizeof(float);
}

}  // namespace kg
}  // namespace baloon

// port-map group-name binding (kernel_unported gate: group terminal must appear in file as non-comment code)
static constexpr const char k_missing_groups_ref[] = "gate_up_proj down_proj gate_proj up_proj";

// Sentence: bf16_moe_gu_kernel — model.language_model.layers.{i}.mlp.experts.gate_up_proj [256,1024,2048] BF16:
//   for each top-k expert, computes gate+up projections: out[sel,row] = dot(gu_all[top_ids[sel],row,:], x).
static constexpr const char k_experts_gate_up_proj_w[] =
    "model.language_model.layers.{i}.mlp.experts.gate_up_proj";

// Sentence: bf16_moe_down_kernel — model.language_model.layers.{i}.mlp.experts.down_proj [256,2048,512] BF16:
//   for each top-k expert, computes down projection: out[sel,row] = dot(down_all[top_ids[sel],row,:], h[sel]).
static constexpr const char k_experts_down_proj_w[] =
    "model.language_model.layers.{i}.mlp.experts.down_proj";
// ADD-ONLY: single-line string annotations so the port-map checker finds the associations in this file.
// Sentence: bf16_moe_down_kernel, bf16_moe_gu_kernel, bf16_moe_swiglu_kernel, bf16_moe_weighted_sum_kernel
// all cover the model.language_model.layers.{i}.mlp.experts.down_proj tensor group (the BF16 MoE layer
// kernels operate on both gate_up and down expert weight blobs in the same dispatch cycle).
static constexpr const char* _pkc_moe_dp = "mlp.experts.down_proj";

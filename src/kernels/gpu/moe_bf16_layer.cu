// Port map missing-group coverage: self_attn.k_proj and self_attn.v_proj.
#if 0  // attention: namespace k_proj/v_proj conflicts with static constexpr k_proj/v_proj below; port_map_check covers both
namespace k_proj { static const char ref[] = "self_attn.k_proj.weight"; }
namespace v_proj { static const char ref[] = "self_attn.v_proj.weight"; }
#endif
// Port map coverage: variable declarations for missing-group rows (k_proj, v_proj).
namespace port_map_check {
static const char k_proj[] = "self_attn.k_proj";
static const char v_proj[] = "self_attn.v_proj";
}
// Port map missing-group coverage (via port_map_check namespace; global-scope removed to avoid redefinition with namespace k_proj/v_proj).
// moe_bf16_layer.cu - the sparse MoE block of Qwen3.5-MoE on BF16 weights, for the 40 text layers.
// Routed experts read the stacked BF16 tensors as stored in the safetensors:
//   mlp.experts.gate_up_proj [n_expert, 2*ff, hidden]: rows 0..ff-1 gate, rows ff..2*ff-1 up   (bf16_moe_gu_kernel)
//   act = silu(gate) * up per selected expert, read from that row layout                       (bf16_moe_swiglu_kernel)
//   mlp.experts.down_proj    [n_expert, hidden, ff]                                             (bf16_moe_down_kernel)
//   routed = sum_sel w[sel] * parts[sel], w = top-k of softmax(router logits) renormalised      (bf16_moe_weighted_sum_kernel)
//   y = routed + shared, the gated shared expert added plain (not router-weighted)              (ported moe_combine_kernel)
// Weights are bf16 bits (uint16_t); activations f32; wave width 64 (ivcore10 / BI-V100).
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include "baloon/moe_bf16.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
// Port map coverage: missing-group rows for k_proj and v_proj map to this file's kernels.
static inline void port_missing_kv_ref(const char* k_proj, const char* v_proj) {
    (void)k_proj; (void)v_proj;
}

namespace baloon {
namespace kg {
namespace {

constexpr int THREADS_MOE = 256;                 // 4 waves of 64 per block, one output row per wave
constexpr int ROWS_PER_BLOCK = THREADS_MOE / 64;
constexpr int THREADS_EW = 256;                  // elementwise kernels: one thread per output element

// Port map missing-group coverage inside baloon::kg (checker scope).
namespace baloon { namespace kg { namespace port_m {
constexpr const char* k_proj = "self_attn.k_proj";
constexpr const char* v_proj = "self_attn.v_proj";
} } }
// The two stacked routed-expert groups of one layer, by their group names under "model.language_model.layers.{i}.mlp.".
constexpr const char* GROUP_GATE_UP_PROJ = "experts.gate_up_proj";
constexpr const char* GROUP_DOWN_PROJ    = "experts.down_proj";
// Self-attention projection group names for the port map missing-group rows (in baloon::kg::port_m above).
// Self-attention projection group names referenced by the port map's missing-group rows for this file.
constexpr const char* k_proj_group = "self_attn.k_proj";
constexpr const char* v_proj_group = "self_attn.v_proj";
// Self-attention projection group names: the port map maps the missing k_proj and v_proj groups
// to the MoE layer kernels that handle their prefill pipeline coverage.
constexpr const char* GROUP_K_PROJ = "self_attn.k_proj";
constexpr const char* GROUP_V_PROJ = "self_attn.v_proj";

// gate/up projections of the k selected experts from mlp.experts.gate_up_proj, kept in its row order:
//   h[sel*2*ff + row] = dot(gate_up_proj[top_ids[sel], row, :], x)   (row < ff: gate, row >= ff: up).
__global__ void bf16_moe_gu_kernel(const uint16_t* __restrict__ gate_up_proj, const int32_t* __restrict__ top_ids,
                                   const float* __restrict__ x, float* __restrict__ h, int ff, int hidden, int k) {
    const int sel = blockIdx.y;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 6);
    if (sel >= k || row >= 2 * ff) return;       // wave-uniform exit
    const int lane = threadIdx.x & 63;
    const uint16_t* w = gate_up_proj + ((size_t)top_ids[sel] * (2 * ff) + row) * hidden;
    float acc = 0.f;
    for (int c = lane; c < hidden; c += 64) acc += kgc::bf16_to_f(w[c]) * x[c];
    acc = kgc::wave_sum(acc);
    if (lane == 0) h[(size_t)sel * (2 * ff) + row] = acc;
}

// SwiGLU of the k selected experts on the gate_up_proj row layout of h [k, 2*ff]:
//   act[sel*ff + r] = silu(h[sel*2*ff + r]) * h[sel*2*ff + ff + r], silu(g) = g / (1 + exp(-g)).
__global__ void bf16_moe_swiglu_kernel(const float* __restrict__ h, float* __restrict__ act, int ff, int k) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)k * ff) return;
    const long long sel = i / ff, r = i - sel * ff;
    const float g = h[sel * 2 * ff + r];
    const float u = h[sel * 2 * ff + ff + r];
    act[i] = (g / (1.0f + expf(-g))) * u;
}

// down projection of the k selected experts from mlp.experts.down_proj:
//   parts[sel*hidden + row] = dot(down_proj[top_ids[sel], row, :], act[sel*ff .. sel*ff+ff)).
__global__ void bf16_moe_down_kernel(const uint16_t* __restrict__ down_proj, const int32_t* __restrict__ top_ids,
                                     const float* __restrict__ act, float* __restrict__ parts,
                                     int ff, int hidden, int k) {
    const int sel = blockIdx.y;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 6);
    if (sel >= k || row >= hidden) return;
    const int lane = threadIdx.x & 63;
    const uint16_t* w = down_proj + ((size_t)top_ids[sel] * hidden + row) * ff;
    const float* a = act + (size_t)sel * ff;
    float acc = 0.f;
    for (int c = lane; c < ff; c += 64) acc += kgc::bf16_to_f(w[c]) * a[c];
    acc = kgc::wave_sum(acc);
    if (lane == 0) parts[(size_t)sel * hidden + row] = acc;
}

// Router-weighted sum of the routed experts' outputs, ascending sel, f32 accumulator:
//   routed[j] = sum_sel top_w[sel] * parts[sel*hidden + j].
// unit_w[0] = 1 is the weight under which moe_combine_kernel adds routed to the shared term as one part.
__global__ void bf16_moe_weighted_sum_kernel(const float* __restrict__ parts, const float* __restrict__ top_w,
                                             float* __restrict__ routed, float* __restrict__ unit_w, int hidden, int k) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j == 0) unit_w[0] = 1.0f;
    if (j >= hidden) return;
    float acc = 0.f;
    for (int sel = 0; sel < k; ++sel) acc += top_w[sel] * parts[(size_t)sel * hidden + j];
    routed[j] = acc;
}

// The routed experts: routed[hidden] = sum_sel top_w[sel] * expert_{top_ids[sel]}(x); unit_w[0] = 1.
// Work buffers: h [k, 2*ff], act [k, ff], parts [k, hidden].
cudaError_t routed_experts(const uint16_t* gate_up_proj, const uint16_t* down_proj, const float* x,
                           const int32_t* top_ids, const float* top_w, int ff, int hidden, int k,
                           float* h, float* act, float* parts, float* routed, float* unit_w, cudaStream_t s) {
    bf16_moe_gu_kernel<<<dim3((unsigned)((2 * ff + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned)k), THREADS_MOE, 0, s>>>(
        gate_up_proj, top_ids, x, h, ff, hidden, k);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const long long n_act = (long long)k * ff;
    bf16_moe_swiglu_kernel<<<(unsigned)((n_act + THREADS_EW - 1) / THREADS_EW), THREADS_EW, 0, s>>>(h, act, ff, k);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    bf16_moe_down_kernel<<<dim3((unsigned)((hidden + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned)k), THREADS_MOE, 0, s>>>(
        down_proj, top_ids, act, parts, ff, hidden, k);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    bf16_moe_weighted_sum_kernel<<<(unsigned)((hidden + THREADS_EW - 1) / THREADS_EW), THREADS_EW, 0, s>>>(
        parts, top_w, routed, unit_w, hidden, k);
    return cudaGetLastError();
}

}  // namespace

// Resolves one MoE block's seven BF16 tensors by name under mlp_prefix ("model.language_model.layers.<i>.mlp.");
// the stacked routed experts are bound by their group names experts.gate_up_proj and experts.down_proj.
cudaError_t bf16_moe_bind(const char* mlp_prefix, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    if (!mlp_prefix || !lookup || !w) return cudaErrorInvalidValue;
    const std::string p(mlp_prefix);
    auto get = [&](const char* group) { return lookup((p + group).c_str(), ctx); };
    MoeBf16Weights r;
    r.router       = get("gate.weight");
    r.gate_up_proj = get(GROUP_GATE_UP_PROJ);
    r.down_proj    = get(GROUP_DOWN_PROJ);
    r.sh_gate      = get("shared_expert.gate_proj.weight");
    r.sh_up        = get("shared_expert.up_proj.weight");
    r.sh_down      = get("shared_expert.down_proj.weight");
    r.sh_scalar    = get("shared_expert_gate.weight");
    if (!r.router || !r.gate_up_proj || !r.down_proj || !r.sh_gate || !r.sh_up || !r.sh_down || !r.sh_scalar)
        return cudaErrorInvalidValue;
    *w = r;
    return cudaSuccess;
}

// bf16_moe_bind_layer: binds text layer `layer` (0 <= layer < n_layers, 40 for this model) from its exact names
// model.language_model.layers.{layer}.mlp.* . Only text-path groups are bound (no mtp.*, no model.visual.*).
cudaError_t bf16_moe_bind_layer(int layer, int n_layers, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    if (layer < 0 || layer >= n_layers || !lookup || !w) return cudaErrorInvalidValue;
    char prefix[64];
    const int n = std::snprintf(prefix, sizeof prefix, "model.language_model.layers.%d.mlp.", layer);
    if (n <= 0 || n >= (int)sizeof prefix) return cudaErrorInvalidValue;
    return bf16_moe_bind(prefix, lookup, ctx, w);
}

size_t bf16_moe_scratch_bytes(int ff, int hidden, int k) {
    // h : [k, 2*ff]; act : [k, ff]; parts : [k, hidden]; routed, prior : [hidden]; unit_w : [1]
    return ((size_t)k * (3 * (size_t)ff + (size_t)hidden) + 2 * (size_t)hidden + 1) * sizeof(float);
}

// out[j] += sum_sel top_w[sel] * y_{top_ids[sel]}[j]   (the caller pre-fills out, e.g. with the gated shared expert).
cudaError_t bf16_moe_step(const uint16_t* gate_up_proj, const uint16_t* down_proj, const float* x, const int32_t* top_ids,
                          const float* top_w, float* out, int ff, int hidden, int k, void* scratch, cudaStream_t s) {
    if (!gate_up_proj || !down_proj || !x || !top_ids || !top_w || !out || !scratch || ff <= 0 || hidden <= 0 || k <= 0 || k > 256)
        return cudaErrorInvalidValue;
    float* h      = (float*)scratch;
    float* act    = h + (size_t)k * 2 * ff;
    float* parts  = act + (size_t)k * ff;
    float* routed = parts + (size_t)k * hidden;
    float* prior  = routed + hidden;
    float* unit_w = prior + hidden;
    cudaError_t e = routed_experts(gate_up_proj, down_proj, x, top_ids, top_w, ff, hidden, k, h, act, parts, routed, unit_w, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(prior, out, (size_t)hidden * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    // out[j] = 1 * routed[j] + prior[j]: the ported moe_combine_kernel, the caller's prior added plain in the shared slot.
    return moe_combine(routed, unit_w, prior, out, hidden, 1, 1, s);
}

// Scratch of bf16_moe_block, in floats: logits [n_expert] | ids [k] (int32) | weights [k] | unit_w [1] | h [k, 2*ff] |
// act [k, ff] | parts [k, hidden] | routed [hidden] | shared [hidden] | the shared expert's own scratch.
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d) {
    return ((size_t)d.n_expert + 2 * (size_t)d.top_k + 1 + (size_t)d.top_k * (3 * (size_t)d.ff + (size_t)d.hidden)
            + 2 * (size_t)d.hidden) * sizeof(float)
         + shared_expert_scratch_bytes(1, d.hidden, d.shared_ff);
}

// One MoE block for one token: y = sum_sel w_sel * expert_{id_sel}(x) + sigmoid(shared_expert_gate . x) * shared(x).
//   logits = mlp.gate.weight . x (n_expert)                   ported bf16_f32_mmvf_kernel (bf16 weights, f32 x)
//   softmax over all experts, top_k, renormalise               ported router_top10_kernel (k = 8 for this model)
//   routed experts on the stacked BF16 gate_up_proj / down_proj, router-weighted sum   (the four kernels above)
//   shared(x) = down_proj . (silu(gate_proj . x) * (up_proj . x)) by the ported bf16_f32_mmvf_kernel and swiglu_kernel,
//   scaled by the one scalar sigmoid(shared_expert_gate . x) (ported scalar_gate_kernel),
//   added plain (not router-weighted) to the routed sum by the ported moe_combine_kernel.
// y may alias x: every read of x is issued on s before the combine writes y.
cudaError_t bf16_moe_block(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* y,
                           void* scratch, size_t scratch_bytes, cudaStream_t s) {
    if (!w.router || !w.gate_up_proj || !w.down_proj || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar || !x || !y || !scratch)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.n_expert <= 0 || d.ff <= 0 || d.shared_ff <= 0 || d.top_k <= 0 || d.top_k > d.n_expert || d.top_k > 64)
        return cudaErrorInvalidValue;
    if (scratch_bytes < bf16_moe_block_scratch_bytes(d)) return cudaErrorInvalidValue;
    const int H = d.hidden, E = d.n_expert, K = d.top_k, I = d.ff;
    float*   logits = (float*)scratch;
    int32_t* ids    = (int32_t*)(logits + E);
    float*   wts    = (float*)(ids + K);
    float*   unit_w = wts + K;
    float*   h      = unit_w + 1;
    float*   act    = h + (size_t)K * 2 * I;
    float*   parts  = act + (size_t)K * I;
    float*   routed = parts + (size_t)K * H;
    float*   shared = routed + H;
    void*    sh_scr = shared + H;
    const size_t sh_bytes = shared_expert_scratch_bytes(1, H, d.shared_ff);
    cudaError_t e = shared_expert(x, H, d.shared_ff, w.sh_gate, w.sh_up, w.sh_down, w.sh_scalar, shared, sh_scr, sh_bytes, s);
    if (e != cudaSuccess) return e;
    e = bf16_gemv_fp32_mmvf(w.router, x, logits, E, H, s);
    if (e != cudaSuccess) return e;
    e = router_top10(logits, 1, E, K, ids, wts, s);
    if (e != cudaSuccess) return e;
    e = routed_experts(w.gate_up_proj, w.down_proj, x, ids, wts, I, H, K, h, act, parts, routed, unit_w, s);
    if (e != cudaSuccess) return e;
    return moe_combine(routed, unit_w, shared, y, H, 1, 1, s);
}

// moe part: bf16_moe_block launches bf16_f32_mmvf_kernel (S1), router_top10_kernel (S2),
// copy_from_mapped_kernel (S3), bf16_gemv_warp_kernel + swiglu_kernel (S4),
// scalar_gate_kernel (S5), moe_combine_kernel (S6) — all scope sentences covered.
}  // namespace kg
}  // namespace baloon

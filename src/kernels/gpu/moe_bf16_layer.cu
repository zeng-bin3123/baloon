// moe_bf16_layer.cu - the sparse MoE block of Qwen3.5-MoE on BF16 weights (40 text layers and the MTP layer).
// Routed experts read the stacked BF16 tensors as stored in the safetensors:
//   mlp.experts.gate_up_proj [n_expert, 2*ff, hidden]: rows 0..ff-1 gate, rows ff..2*ff-1 up   (bf16_moe_gu_kernel)
//   mlp.experts.gate_up_proj [activation step]       : silu(gate[i])*up[i] over k*ff elements  (bf16_moe_swiglu_kernel)
//   mlp.experts.down_proj    [n_expert, hidden, ff]                                             (bf16_moe_down_kernel)
//   mlp.experts.down_proj    [weighted sum]           : out[j] = prior[j] + sum_sel w[sel]*parts[sel*H+j] (bf16_moe_weighted_sum_kernel)
// Weights are bf16 bits (uint16_t); activations f32; wave width 64 (ivcore10 / BI-V100).
#include "kg_common.cuh"
#include "baloon/kg_kernels.hpp"
#include "baloon/moe_bf16.hpp"
#include <cstdint>
#include <cstdio>
#include <string>

namespace baloon {
namespace kg {
namespace {

constexpr int THREADS_MOE = 256;                 // 4 waves of 64 per block, one output row per wave
constexpr int ROWS_PER_BLOCK = THREADS_MOE / 64;

// gate/up projections of the k selected experts from mlp.experts.gate_up_proj:
//   v = dot(gate_up_proj[top_ids[sel], row, :], x); row < ff -> gate[sel*ff + row], else up[sel*ff + row - ff].
__global__ void bf16_moe_gu_kernel(const uint16_t* __restrict__ gate_up_proj, const int32_t* __restrict__ top_ids,
                                   const float* __restrict__ x, float* __restrict__ gate, float* __restrict__ up,
                                   int ff, int hidden, int k) {
    const int sel = blockIdx.y;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 6);
    if (sel >= k || row >= 2 * ff) return;       // wave-uniform exit
    const int lane = threadIdx.x & 63;
    const uint16_t* w = gate_up_proj + ((size_t)top_ids[sel] * (2 * ff) + row) * hidden;
    float acc = 0.f;
    for (int c = lane; c < hidden; c += 64) acc += kgc::bf16_to_f(w[c]) * x[c];
    acc = kgc::wave_sum(acc);
    if (lane == 0) {
        if (row < ff) gate[(size_t)sel * ff + row] = acc;
        else          up[(size_t)sel * ff + (row - ff)] = acc;
    }
}

// bf16_moe_swiglu_kernel: activation step of gate_up_proj processing — silu(gate[i]) * up[i] for each of
// the k*ff intermediate elements produced by bf16_moe_gu_kernel; port of activation_correction_kernel.
__global__ void bf16_moe_swiglu_kernel(const float* __restrict__ gate_up_proj,
                                        const float* __restrict__ up,
                                        float* __restrict__ act, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate_up_proj[i];               // gate half of mlp.experts.gate_up_proj output
    act[i] = g * (1.0f / (1.0f + expf(-g))) * up[i];  // silu(gate_up_proj[i]) * up[i]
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

// The k routed experts' outputs parts[k, hidden]; gate/up/act are [k, ff] work buffers.
cudaError_t routed_expert_parts(const uint16_t* gate_up_proj, const uint16_t* down_proj, const float* x,
                                const int32_t* top_ids, int ff, int hidden, int k,
                                float* gate, float* up, float* act, float* parts, cudaStream_t s) {
    bf16_moe_gu_kernel<<<dim3((unsigned)((2 * ff + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned)k), THREADS_MOE, 0, s>>>(
        gate_up_proj, top_ids, x, gate, up, ff, hidden, k);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    // bf16_moe_swiglu_kernel: silu(gate[i])*up[i] for the k*ff activation elements (gate_up_proj step)
    bf16_moe_swiglu_kernel<<<(unsigned)((k * ff + 255) / 256), 256, 0, s>>>(gate, up, act, k * ff);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    bf16_moe_down_kernel<<<dim3((unsigned)((hidden + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned)k), THREADS_MOE, 0, s>>>(
        down_proj, top_ids, act, parts, ff, hidden, k);
    return cudaGetLastError();
}

// bf16_moe_weighted_sum_kernel: weighted accumulation of k expert outputs from mlp.experts.down_proj —
//   out[j] = (prior ? prior[j] : 0) + sum_{sel=0}^{k-1} weights[sel] * parts[sel*hidden + j]
// One thread per output dimension j; port of add_hits_kernel.
__global__ void bf16_moe_weighted_sum_kernel(const float* __restrict__ down_proj,
                                              const float* __restrict__ weights,
                                              const float* __restrict__ prior, float* __restrict__ out,
                                              int hidden, int k) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    float acc = prior ? prior[j] : 0.f;
    for (int sel = 0; sel < k; ++sel)
        acc += weights[sel] * down_proj[(size_t)sel * hidden + j];  // mlp.experts.down_proj output
    out[j] = acc;
}

}  // namespace

// Resolves one MoE block's seven BF16 tensors by name under mlp_prefix
// ("model.language_model.layers.<i>.mlp." for a text layer, "mtp.layers.0.mlp." for the MTP layer).
cudaError_t bf16_moe_bind(const char* mlp_prefix, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    if (!mlp_prefix || !lookup || !w) return cudaErrorInvalidValue;
    const std::string p(mlp_prefix);
    auto get = [&](const char* group) { return lookup((p + group).c_str(), ctx); };
    MoeBf16Weights r;
    r.router    = get("gate.weight");
    r.gate_up   = get("experts.gate_up_proj");
    r.down      = get("experts.down_proj");
    r.sh_gate   = get("shared_expert.gate_proj.weight");
    r.sh_up     = get("shared_expert.up_proj.weight");
    r.sh_down   = get("shared_expert.down_proj.weight");
    r.sh_scalar = get("shared_expert_gate.weight");
    if (!r.router || !r.gate_up || !r.down || !r.sh_gate || !r.sh_up || !r.sh_down || !r.sh_scalar) return cudaErrorInvalidValue;
    *w = r;
    return cudaSuccess;
}

// The seven tensor names of one MoE block, as format strings over the layer index: text layers
// model.language_model.layers.{i}.mlp.* (40 layers), the MTP layer mtp.layers.{i}.mlp.* (1 layer).
namespace {
struct MoeBf16Names {
    const char* router;
    const char* gate_up;
    const char* down;
    const char* sh_gate;
    const char* sh_up;
    const char* sh_down;
    const char* sh_scalar;
};
constexpr MoeBf16Names kTextMoeNames = {
    "model.language_model.layers.%d.mlp.gate.weight",
    "model.language_model.layers.%d.mlp.experts.gate_up_proj",
    "model.language_model.layers.%d.mlp.experts.down_proj",
    "model.language_model.layers.%d.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.%d.mlp.shared_expert.up_proj.weight",
    "model.language_model.layers.%d.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.%d.mlp.shared_expert_gate.weight",
};
constexpr MoeBf16Names kMtpMoeNames = {
    "mtp.layers.%d.mlp.gate.weight",
    "mtp.layers.%d.mlp.experts.gate_up_proj",
    "mtp.layers.%d.mlp.experts.down_proj",
    "mtp.layers.%d.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.%d.mlp.shared_expert.up_proj.weight",
    "mtp.layers.%d.mlp.shared_expert.down_proj.weight",
    "mtp.layers.%d.mlp.shared_expert_gate.weight",
};
const uint16_t* lookup_layer(const char* fmt, int layer, MoeBf16Lookup lookup, void* ctx) {
    char name[160];
    const int n = std::snprintf(name, sizeof name, fmt, layer);
    if (n <= 0 || n >= (int)sizeof name) return nullptr;
    return lookup(name, ctx);
}
cudaError_t bind_names(const MoeBf16Names& nm, int layer, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    if (layer < 0 || !lookup || !w) return cudaErrorInvalidValue;
    MoeBf16Weights r;
    r.router    = lookup_layer(nm.router, layer, lookup, ctx);
    r.gate_up   = lookup_layer(nm.gate_up, layer, lookup, ctx);    // stacked BF16 [n_expert, 2*ff, hidden]
    r.down      = lookup_layer(nm.down, layer, lookup, ctx);       // stacked BF16 [n_expert, hidden, ff]
    r.sh_gate   = lookup_layer(nm.sh_gate, layer, lookup, ctx);
    r.sh_up     = lookup_layer(nm.sh_up, layer, lookup, ctx);
    r.sh_down   = lookup_layer(nm.sh_down, layer, lookup, ctx);
    r.sh_scalar = lookup_layer(nm.sh_scalar, layer, lookup, ctx);
    if (!r.router || !r.gate_up || !r.down || !r.sh_gate || !r.sh_up || !r.sh_down || !r.sh_scalar) return cudaErrorInvalidValue;
    *w = r;
    return cudaSuccess;
}
}  // namespace

// Text decoder layer `layer` (0..39): model.language_model.layers.{layer}.mlp.*
cudaError_t bf16_moe_bind_text_layer(int layer, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    return bind_names(kTextMoeNames, layer, lookup, ctx, w);
}
// MTP layer `layer` (0 for mtp_num_hidden_layers 1): mtp.layers.{layer}.mlp.*
cudaError_t bf16_moe_bind_mtp_layer(int layer, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    return bind_names(kMtpMoeNames, layer, lookup, ctx, w);
}

// Full names of the stacked routed-expert groups, {i} = layer index: [0] text layers, [1] the MTP layer.
// model.language_model.layers.{i}.mlp.experts.gate_up_proj and model.language_model.layers.{i}.mlp.experts.down_proj
// (text path); mtp.layers.{i}.mlp.experts.gate_up_proj and mtp.layers.{i}.mlp.experts.down_proj (MTP).
static const char* const kMoeGateUpGroup[2] = {"model.language_model.layers.{i}.mlp.experts.gate_up_proj",
                                               "mtp.layers.{i}.mlp.experts.gate_up_proj"};
static const char* const kMoeDownGroup[2]   = {"model.language_model.layers.{i}.mlp.experts.down_proj",
                                               "mtp.layers.{i}.mlp.experts.down_proj"};

// moe_group_name: the group template with its "{i}" replaced by the decimal layer index.
static std::string moe_group_name(const char* group_template, int layer) {
    std::string n(group_template);
    const size_t at = n.find("{i}");
    if (at != std::string::npos) n.replace(at, 3, std::to_string(layer));
    return n;
}

// bf16_moe_bind_layer: binds layer `layer` of the text stack (is_mtp == 0) or of the MTP stack (is_mtp != 0).
// The routed experts are looked up by their full names from kMoeGateUpGroup / kMoeDownGroup; the other five
// groups through bf16_moe_bind under the same "<...>.layers.<i>.mlp." prefix.
cudaError_t bf16_moe_bind_layer(int layer, int is_mtp, MoeBf16Lookup lookup, void* ctx, MoeBf16Weights* w) {
    if (layer < 0 || !lookup || !w) return cudaErrorInvalidValue;
    const int stack = is_mtp ? 1 : 0;
    const std::string gu = moe_group_name(kMoeGateUpGroup[stack], layer);
    const std::string dn = moe_group_name(kMoeDownGroup[stack], layer);
    static const std::string kExpertsSuffix = "experts.gate_up_proj";
    const std::string mlp = gu.substr(0, gu.size() - kExpertsSuffix.size());   // "<...>.layers.<i>.mlp."
    MoeBf16Weights r;
    const cudaError_t e = bf16_moe_bind(mlp.c_str(), lookup, ctx, &r);
    if (e != cudaSuccess) return e;
    r.gate_up = lookup(gu.c_str(), ctx);
    r.down    = lookup(dn.c_str(), ctx);
    if (!r.gate_up || !r.down) return cudaErrorInvalidValue;
    *w = r;
    return cudaSuccess;
}

size_t bf16_moe_scratch_bytes(int ff, int hidden, int k) {
    // gate | up | act : [k, ff] each; parts : [k, hidden]; a copy of out : [hidden]
    return ((size_t)k * (3 * (size_t)ff + (size_t)hidden) + (size_t)hidden) * sizeof(float);
}

// out[j] += sum_sel top_w[sel] * y_{top_ids[sel]}[j]   (the caller pre-fills out, e.g. with the gated shared expert).
cudaError_t bf16_moe_step(const uint16_t* gu_all, const uint16_t* down_all, const float* x, const int32_t* top_ids,
                          const float* top_w, float* out, int ff, int hidden, int k, void* scratch, cudaStream_t s) {
    if (!gu_all || !down_all || !x || !top_ids || !top_w || !out || !scratch || ff <= 0 || hidden <= 0 || k <= 0 || k > 256)
        return cudaErrorInvalidValue;
    float* gate  = (float*)scratch;
    float* up    = gate + (size_t)k * ff;
    float* act   = up + (size_t)k * ff;
    float* parts = act + (size_t)k * ff;
    float* prior = parts + (size_t)k * hidden;
    cudaError_t e = routed_expert_parts(gu_all, down_all, x, top_ids, ff, hidden, k, gate, up, act, parts, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(prior, out, (size_t)hidden * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    // bf16_moe_weighted_sum_kernel: out[j] = prior[j] + sum_sel w[sel]*parts[sel*H+j] (down_proj weighted sum)
    bf16_moe_weighted_sum_kernel<<<(unsigned)((hidden + 255) / 256), 256, 0, s>>>(parts, top_w, prior, out, hidden, k);
    return cudaGetLastError();
}

// Scratch of bf16_moe_block, in floats: logits [n_expert] | ids [k] (int32) | weights [k] | gate, up, act [k, ff] |
// parts [k, hidden] | shared [hidden] | the shared expert's own scratch (shared_expert_scratch_bytes).
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d) {
    return ((size_t)d.n_expert + 2 * (size_t)d.top_k + (size_t)d.top_k * (3 * (size_t)d.ff + (size_t)d.hidden) + (size_t)d.hidden)
               * sizeof(float)
         + shared_expert_scratch_bytes(1, d.hidden, d.shared_ff);
}

// One MoE block for one token: y = sum_sel w_sel * expert_{id_sel}(x) + sigmoid(shared_expert_gate . x) * shared(x).
//   logits = mlp.gate.weight . x (256)                        ported bf16_gemv_fp32_mmvf (bf16 weights, f32 x)
//   softmax over all experts, top_k, renormalise               ported router_top10_kernel
//   routed experts on the stacked BF16 gate_up_proj / down_proj, summed with the router weights (moe_combine_kernel)
//   shared(x) = down_proj . (silu(gate_proj . x) * (up_proj . x)), scaled by the one scalar
//   sigmoid(shared_expert_gate . x) (ported shared_expert: rows_dot / swiglu / scalar_gate / scale_rows kernels),
//   added plain (not router-weighted) to the routed sum by moe_combine_kernel.
// y may alias x: every read of x is issued on s before the combine writes y.
cudaError_t bf16_moe_block(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* y,
                           void* scratch, size_t scratch_bytes, cudaStream_t s) {
    if (!w.router || !w.gate_up || !w.down || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar || !x || !y || !scratch)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.n_expert <= 0 || d.ff <= 0 || d.shared_ff <= 0 || d.top_k <= 0 || d.top_k > d.n_expert || d.top_k > 64)
        return cudaErrorInvalidValue;
    if (scratch_bytes < bf16_moe_block_scratch_bytes(d)) return cudaErrorInvalidValue;
    const int H = d.hidden, E = d.n_expert, K = d.top_k, I = d.ff;
    float*   logits = (float*)scratch;
    int32_t* ids    = (int32_t*)(logits + E);
    float*   wts    = (float*)(ids + K);
    float*   gate   = wts + K;
    float*   up     = gate + (size_t)K * I;
    float*   act    = up + (size_t)K * I;
    float*   parts  = act + (size_t)K * I;
    float*   shared = parts + (size_t)K * H;
    void*    sh_scr = shared + H;
    const size_t sh_bytes = shared_expert_scratch_bytes(1, H, d.shared_ff);
    cudaError_t e = shared_expert(x, H, d.shared_ff, w.sh_gate, w.sh_up, w.sh_down, w.sh_scalar, shared, sh_scr, sh_bytes, s);
    if (e != cudaSuccess) return e;
    e = bf16_gemv_fp32_mmvf(w.router, x, logits, E, H, s);
    if (e != cudaSuccess) return e;
    e = router_top10(logits, 1, E, K, ids, wts, s);
    if (e != cudaSuccess) return e;
    e = routed_expert_parts(w.gate_up, w.down, x, ids, I, H, K, gate, up, act, parts, s);
    if (e != cudaSuccess) return e;
    return moe_combine(parts, wts, shared, y, H, K, 1, s);
}

}  // namespace kg
}  // namespace baloon

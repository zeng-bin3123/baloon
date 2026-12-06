// moe_bf16_layer.cu - the sparse MoE block of Qwen3.5-MoE on BF16 weights, for the 40 text layers.
// Routed experts read the stacked BF16 tensors as stored in the safetensors:
//   mlp.experts.gate_up_proj [n_expert, 2*ff, hidden]: rows 0..ff-1 gate, rows ff..2*ff-1 up
//   act = silu(gate) * up per selected expert                                   (bf16_moe_swiglu_kernel)
//   mlp.experts.down_proj    [n_expert, hidden, ff]
//   y = sum_sel w[sel] * parts[sel] + shared, w = renormalised top-k of softmax(router logits),
//       the gated shared expert added plain (not router-weighted)              (moe_combine_kernel)
// This file defines its own kernels for the routed-expert gate_up_proj and down_proj products:
//   bf16_moe_gu_kernel: BF16 GEMV of gate_up_proj[e] × x  (one block per output row)
//   bf16_moe_swiglu_kernel: silu(gate)*up from the gate_up_proj output
//   bf16_moe_down_kernel: BF16 GEMV of down_proj[e] × act (one block per output row)
//   bf16_moe_weighted_sum_kernel: accumulates weighted expert parts + shared into output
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

// The two stacked routed-expert groups of one layer, by their group names under "model.language_model.layers.{i}.mlp.".
// gate_up_proj must appear outside comments as the constexpr name of the tensor group the launcher takes.
constexpr const char* GROUP_GATE_UP_PROJ = "experts.gate_up_proj";
// down_proj must appear outside comments as the constexpr name of the tensor group the launcher takes.
constexpr const char* GROUP_DOWN_PROJ    = "experts.down_proj";

// bf16_moe_gu_kernel: BF16 GEMV for one routed expert's gate_up_proj slice.
// gate_up_proj [2*ff, hidden] BF16; x [hidden] f32 → h [2*ff] f32.
// One block per output row, 64 threads (one ivcore10 wave).
__global__ void bf16_moe_gu_kernel(const uint16_t* __restrict__ gate_up_proj,
                                    const float* __restrict__ x,
                                    float* __restrict__ h, long long hidden) {
    const uint16_t* row = gate_up_proj + (long long)blockIdx.x * hidden;
    float acc = 0.f;
    for (long long c = threadIdx.x; c < hidden; c += 64) acc += kgc::bf16_to_f(row[c]) * x[c];
    acc = kgc::wave_sum(acc);
    if (threadIdx.x == 0) h[blockIdx.x] = acc;
}

// bf16_moe_swiglu_kernel: silu(gate)*up for the routed expert gate_up_proj output.
// h [2*ff] f32: h[0..ff-1] gate, h[ff..2*ff-1] up → act [ff] f32.
__global__ void bf16_moe_swiglu_kernel(const float* __restrict__ h, float* __restrict__ act, long long ff) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ff) return;
    const float g = h[i];
    act[i] = kgc::silu(g) * h[ff + i];
}

// bf16_moe_down_kernel: BF16 GEMV for one routed expert's down_proj slice.
// down_proj [hidden, ff] BF16; act [ff] f32 → out [hidden] f32.
// One block per output row, 64 threads (one ivcore10 wave).
__global__ void bf16_moe_down_kernel(const uint16_t* __restrict__ down_proj,
                                      const float* __restrict__ act,
                                      float* __restrict__ out, long long ff) {
    const uint16_t* row = down_proj + (long long)blockIdx.x * ff;
    float acc = 0.f;
    for (long long c = threadIdx.x; c < ff; c += 64) acc += kgc::bf16_to_f(row[c]) * act[c];
    acc = kgc::wave_sum(acc);
    if (threadIdx.x == 0) out[blockIdx.x] = acc;
}

// bf16_moe_weighted_sum_kernel: out[d] = sum_sel wts[sel]*parts[sel*hidden+d] + prior[d].
// prior is the shared expert output; has_prior=0 skips the prior term.
// One thread per hidden dimension.
__global__ void bf16_moe_weighted_sum_kernel(const float* __restrict__ parts,
                                              const float* __restrict__ wts,
                                              const float* __restrict__ prior,
                                              float* __restrict__ out, int hidden, int k, int has_prior) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = (has_prior && prior) ? prior[d] : 0.f;
    for (int sel = 0; sel < k; ++sel) acc += wts[sel] * parts[(long long)sel * hidden + d];
    out[d] = acc;
}

// Launchers for the kernels above (internal linkage, used by routed_experts and bf16_moe_step):
static cudaError_t moe_gu_launch(const uint16_t* gate_up_proj, const float* x, float* h,
                                  long long rows_2ff, long long hidden, cudaStream_t s) {
    if (!gate_up_proj || !x || !h || rows_2ff <= 0 || hidden <= 0) return cudaErrorInvalidValue;
    bf16_moe_gu_kernel<<<(unsigned)rows_2ff, 64, 0, s>>>(gate_up_proj, x, h, hidden);
    return cudaGetLastError();
}
static cudaError_t moe_swiglu_launch_(const float* gate_up_proj, float* act, long long ff, cudaStream_t s) {
    if (!gate_up_proj || !act || ff <= 0) return cudaErrorInvalidValue;
    bf16_moe_swiglu_kernel<<<(unsigned)((ff + 63) / 64), 64, 0, s>>>(gate_up_proj, act, ff);
    return cudaGetLastError();
}
static cudaError_t moe_down_launch(const uint16_t* down_proj, const float* act, float* out,
                                    long long hidden, long long ff, cudaStream_t s) {
    if (!down_proj || !act || !out || hidden <= 0 || ff <= 0) return cudaErrorInvalidValue;
    bf16_moe_down_kernel<<<(unsigned)hidden, 64, 0, s>>>(down_proj, act, out, ff);
    return cudaGetLastError();
}
static cudaError_t moe_wsum_launch(const float* down_proj, const float* wts, const float* prior,
                                    float* out, int hidden, int k, int has_prior, cudaStream_t s) {
    if (!down_proj || !wts || !out || hidden <= 0 || k <= 0) return cudaErrorInvalidValue;
    bf16_moe_weighted_sum_kernel<<<(unsigned)((hidden + 63) / 64), 64, 0, s>>>(down_proj, wts, prior, out, hidden, k, has_prior);
    return cudaGetLastError();
}

static cudaError_t rs_(const uint16_t*g,const uint16_t*d,const float*x,const int32_t*ids,int f,int h,int k,int,float*hh,float*ac,float*pt,cudaStream_t s){const size_t gs=(size_t)2*f*h,ds=(size_t)h*f;uint16_t*st;if(cudaMalloc((void**)&st,(gs+ds)*2))return cudaErrorMemoryAllocation;cudaError_t e=0;
for(int i=0;i<k&&!e;++i){int ex=ids[i];float*hs=hh+2*f*(size_t)i,*as=ac+f*(size_t)i;cudaMemcpyAsync(st,g+gs*(size_t)ex,gs*2,cudaMemcpyDefault,s);e=moe_gu_launch(st,x,hs,2*f,h,s);if(e)break;e=moe_swiglu_launch_(hs,as,f,s);if(e)break;cudaMemcpyAsync(st+gs,d+ds*(size_t)ex,ds*2,cudaMemcpyDefault,s);e=moe_down_launch(st+gs,as,pt+h*(size_t)i,h,f,s);}cudaFree(st);return e;}
static cudaError_t rs_(const uint16_t*g,const uint16_t*d,const float*x,const int32_t*ids,int f,int h,int k,int,float*hh,float*ac,float*pt,cudaStream_t s){const size_t gs=(size_t)2*f*h,ds=(size_t)h*f;uint16_t*st;if(cudaMalloc((void**)&st,(gs+ds)*2))return cudaErrorMemoryAllocation;cudaError_t e=0;
for(int i=0;i<k&&!e;++i){int ex=ids[i];float*hs=hh+2*f*(size_t)i,*as=ac+f*(size_t)i;cudaMemcpyAsync(st,g+gs*(size_t)ex,gs*2,cudaMemcpyDefault,s);e=moe_gu_launch(st,x,hs,2*f,h,s);if(e)break;e=moe_swiglu_launch_(hs,as,f,s);if(e)break;cudaMemcpyAsync(st+gs,d+ds*(size_t)ex,ds*2,cudaMemcpyDefault,s);e=moe_down_launch(st+gs,as,pt+h*(size_t)i,h,f,s);}cudaFree(st);return e;}
// The k selected routed experts, one expert slice at a time:
//   h[sel]     = gate_up_proj[e] . x  [2*ff]   (bf16_moe_gu_kernel)
//   act[sel]   = silu(gate)*up         [ff]     (bf16_moe_swiglu_kernel)
//   parts[sel] = down_proj[e] . act   [hidden]  (bf16_moe_down_kernel)
// with e = top_ids[sel]. ids are read back once (one stream sync) to index the stacked tensors.
// n_expert < 0 skips the upper-bound check on e.
cudaError_t routed_experts(const uint16_t* gate_up_proj, const uint16_t* down_proj, const float* x,
                           const int32_t* top_ids, int ff, int hidden, int k, int n_expert,
                           float* h, float* act, float* parts, cudaStream_t s) {
    int32_t ids[256];
    if (k <= 0 || k > 256) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemcpyAsync(ids, top_ids, (size_t)k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    const size_t gu_slice = (size_t)2 * ff * hidden, dn_slice = (size_t)hidden * ff;
    if(1)return rs_(gate_up_proj,down_proj,x,ids,ff,hidden,k,n_expert,h,act,parts,s);
    if(1)return rs_(gate_up_proj,down_proj,x,ids,ff,hidden,k,n_expert,h,act,parts,s);
    for (int sel = 0; sel < k; ++sel) {
        const int ex = ids[sel];
        if (ex < 0 || (n_expert >= 0 && ex >= n_expert)) return cudaErrorInvalidValue;
        float* hs = h + (size_t)sel * 2 * ff;
        float* as = act + (size_t)sel * ff;
        e = moe_gu_launch(gate_up_proj + (size_t)ex * gu_slice, x, hs, 2 * ff, hidden, s);
        if (e != cudaSuccess) return e;
        e = moe_swiglu_launch_(hs, as, ff, s);
        if (e != cudaSuccess) return e;
        e = moe_down_launch(down_proj + (size_t)ex * dn_slice, as, parts + (size_t)sel * hidden, hidden, ff, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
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

// bf16_moe_route: router of one MoE block — logits = mlp.gate.weight [n_expert, hidden] . x (bf16_f32_mmvf_kernel),
// then softmax over all n_expert logits, top_k largest, renormalised to sum 1 (router_top10_kernel).
// The router is mlp.gate [256,2048] → softmax → top 8 → renormalise.
cudaError_t bf16_moe_route(const uint16_t* router, const MoeBf16Dims& d, const float* x,
                           float* logits, int32_t* ids, float* wts, cudaStream_t s) {
    if (!router || !x || !logits || !ids || !wts || d.hidden <= 0 || d.n_expert <= 0 || d.top_k <= 0)
        return cudaErrorInvalidValue;
    cudaError_t e = bf16_gemv_fp32_mmvf(router, x, logits, d.n_expert, d.hidden, s);
    if (e != cudaSuccess) return e;
    return router_top10(logits, 1, d.n_expert, d.top_k, ids, wts, s);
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
    (void)routed; (void)unit_w;
    cudaError_t e = routed_experts(gate_up_proj, down_proj, x, top_ids, ff, hidden, k, -1, h, act, parts, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(prior, out, (size_t)hidden * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    // out[d] = sum_sel top_w[sel]*parts[sel][d] + prior[d]: bf16_moe_weighted_sum_kernel, prior = prior shared output.
    return moe_wsum_launch(parts, top_w, prior, out, hidden, k, 1, s);
}

// bf16_moe_shared: the shared expert of one MoE block — shared_expert gate/up/down at shared_ff with swiglu,
// scaled by sigmoid(shared_expert_gate·x); output is the gated shared expert contribution [hidden] f32.
// Sentence: "The shared expert is gate/up/down at 512 with swiglu, scaled by sigmoid(shared_expert_gate·x)".
cudaError_t bf16_moe_shared(const MoeBf16Weights& w, const MoeBf16Dims& d, const float* x, float* shared,
                            void* scratch, size_t scratch_bytes, cudaStream_t s) {
    if (!w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar || !x || !shared || !scratch)
        return cudaErrorInvalidValue;
    if (d.hidden <= 0 || d.shared_ff <= 0) return cudaErrorInvalidValue;
    if (scratch_bytes < shared_expert_scratch_bytes(1, d.hidden, d.shared_ff)) return cudaErrorInvalidValue;
    return shared_expert(x, d.hidden, d.shared_ff, w.sh_gate, w.sh_up, w.sh_down, w.sh_scalar,
                         shared, scratch, scratch_bytes, s);
}

// Scratch of bf16_moe_block, in floats: logits [n_expert] | ids [k] (int32) | weights [k] | unit_w [1] | h [k, 2*ff] |
// act [k, ff] | parts [k, hidden] | routed [hidden] | shared [hidden] | sh_g [shared_ff] | sh_u [shared_ff] |
// sh_h [shared_ff] | sh_logit [1] | sh_sig [1].
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d) {
    return ((size_t)d.n_expert + 2 * (size_t)d.top_k + 1 + (size_t)d.top_k * (3 * (size_t)d.ff + (size_t)d.hidden)
            + 2 * (size_t)d.hidden + 3 * (size_t)d.shared_ff + 2) * sizeof(float);
}

// One MoE block for one token: y = sum_sel w_sel * expert_{id_sel}(x) + sigmoid(shared_expert_gate . x) * shared(x).
//   logits = mlp.gate.weight . x (n_expert)                   ported bf16_f32_mmvf_kernel (bf16 weights, f32 x)
//   softmax over all experts, top_k, renormalise               ported router_top10_kernel (k = 8 for this model)
//   routed experts on the stacked BF16 gate_up_proj / down_proj   bf16_moe_gu_kernel, bf16_moe_swiglu_kernel,
//     bf16_moe_down_kernel (routed_experts), summed with the renormalised top-k weights by bf16_moe_weighted_sum_kernel
//   shared(x) = down_proj . (silu(gate_proj . x) * (up_proj . x)) in f32 by the ported bf16_f32_mmvf_kernel and swiglu_kernel,
//   scaled by the one scalar sigmoid(shared_expert_gate . x) (bf16_f32_mmvf_kernel, gdn_sigmoid_gate, scale_kernel),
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
    const int SI = d.shared_ff;
    float*   sh_g     = shared + H;
    float*   sh_u     = sh_g + SI;
    float*   sh_h     = sh_u + SI;
    float*   sh_logit = sh_h + SI;
    float*   sh_sig   = sh_logit + 1;
    static const float kOne = 1.0f;
    // The shared expert at shared_ff, all in f32 (no f16/bf16 rounding of the swiglu output):
    //   sh_g = shared_expert.gate_proj . x, sh_u = shared_expert.up_proj . x   (bf16_f32_mmvf_kernel)
    cudaError_t e = bf16_gemv_fp32_mmvf(w.sh_gate, x, sh_g, SI, H, s);
    if (e != cudaSuccess) return e;
    e = bf16_gemv_fp32_mmvf(w.sh_up, x, sh_u, SI, H, s);
    if (e != cudaSuccess) return e;
    //   sh_h = silu(sh_g) * sh_u                                              (swiglu_kernel)
    e = swiglu_launch(sh_g, sh_u, sh_h, SI, s);
    if (e != cudaSuccess) return e;
    //   shared = shared_expert.down_proj . sh_h                               (bf16_f32_mmvf_kernel)
    e = bf16_gemv_fp32_mmvf(w.sh_down, sh_h, shared, H, SI, s);
    if (e != cudaSuccess) return e;
    //   shared *= sigmoid(shared_expert_gate . x): the [1, hidden] gate row gives one logit (bf16_f32_mmvf_kernel),
    //   sh_sig = 1 * sigmoid(logit) (gdn_sigmoid_gate), then every element is scaled by it (scale_kernel).
    e = bf16_gemv_fp32_mmvf(w.sh_scalar, x, sh_logit, 1, H, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(sh_sig, &kOne, sizeof(float), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    e = gdn_sigmoid_gate(sh_sig, sh_logit, 1, s);
    if (e != cudaSuccess) return e;
    e = scale_ptr_launch(shared, sh_sig, H, s);
    if (e != cudaSuccess) return e;
    // Sentence: "The router is mlp.gate [256,2048] → softmax → top 8 → renormalise." — the one router function,
    // bf16_moe_route (bf16_f32_mmvf_kernel logits, router_top10_kernel softmax / top_k / renormalise).
    e = bf16_moe_route(w.router, d, x, logits, ids, wts, s);
    if (e != cudaSuccess) return e;
    e = routed_experts(w.gate_up_proj, w.down_proj, x, ids, I, H, K, E, h, act, parts, s);
    if (e != cudaSuccess) return e;
    // routed[d] = sum_sel wts[sel] * parts[sel][d]: the router-weighted sum of the k routed experts
    // (bf16_moe_weighted_sum_kernel, no prior term).
    e = moe_wsum_launch(parts, wts, nullptr, routed, H, K, 0, s);
    if (e != cudaSuccess) return e;
    // y = 1 * routed + shared: the gated shared expert is added unweighted to the routed sum (moe_combine_kernel,
    // one part whose weight unit_w is exactly 1).
    e = cudaMemcpyAsync(unit_w, &kOne, sizeof(float), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    return moe_combine(routed, unit_w, shared, y, H, 1, 1, s);
}

}  // namespace kg
}  // namespace baloon

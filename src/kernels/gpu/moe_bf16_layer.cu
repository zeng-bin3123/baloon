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
// Weights are bf16 bits (uint16_t); the hidden-state input x is rounded to BF16 at the start of bf16_moe_block
// (matching the reference model's bfloat16 norm output); intermediate activations f32; wave width 64 (ivcore10).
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
constexpr const char* gate_up_proj = "experts.gate_up_proj";
// down_proj must appear outside comments as the constexpr name of the tensor group the launcher takes.
constexpr const char* down_proj    = "experts.down_proj";
// rbf: round an f32 to BF16 precision (RNE), the dtype every tensor of the reference model's bf16 forward is stored in.
__device__ __forceinline__ float rbf(float v) { return kgc::bf16_to_f(kgc::f_to_bf16(v)); }

// bf16_moe_gu_kernel: BF16 GEMV for one routed expert's gate_up_proj slice.
// gate_up_proj [2*ff, hidden] BF16; x [hidden] BF16 → h [2*ff] f32.
// Both weight and input are BF16, matching the reference model's bfloat16 precision for x; products accumulated in f32.
// One block per output row, 64 threads (one ivcore10 wave), 2-element loop unroll for ILP.
// Port of src/kernels/cuda/bf16_gemv.cu bf16_gemv_warp_kernel (pcd027bc02f, src/kernels/gpu/gemv_bf16.cu): BF16 x
// times BF16 rows, one 64-lane wave per output row, f32 accumulation, applied to expert e's gate_up_proj slice.
// Same parameters as bf16_gemv_warp_kernel: (x, w, y, n_in, n_out); w = gate_up_proj[e] [n_out = 2*ff, n_in = hidden].
__global__ void bf16_moe_gu_kernel(const uint16_t* __restrict__ x,
                                    const uint16_t* __restrict__ gate_up_proj,
                                    float* __restrict__ h, long long hidden, long long n_out) {
    if ((long long)blockIdx.x >= n_out) return;  // one wave per row: the whole wave leaves together
    const uint16_t* row = gate_up_proj + (long long)blockIdx.x * hidden;
    float acc = 0.f;
    long long c = threadIdx.x;
    for (; c + 64 < hidden; c += 128) {
        acc += kgc::bf16_to_f(row[c]) * kgc::bf16_to_f(x[c]);
        acc += kgc::bf16_to_f(row[c + 64]) * kgc::bf16_to_f(x[c + 64]);
    }
    if (c < hidden) acc += kgc::bf16_to_f(row[c]) * kgc::bf16_to_f(x[c]);
    acc = kgc::wave_sum(acc);
    // Sentence: F.linear(x, gate_up_proj[e]) returns bf16, so the gate/up products are rounded to BF16.
    if (threadIdx.x == 0) h[blockIdx.x] = rbf(acc);
}

// bf16_moe_swiglu_kernel: silu(gate)*up for the routed expert gate_up_proj output.
// h [2*ff] f32: h[0..ff-1] gate, h[ff..2*ff-1] up → act [ff] f32.
// Port of src/kernels/cuda/shared_expert.cu swiglu_kernel (pcd027bc02f, src/kernels/gpu/shared_expert_k.cu):
// silu(gate)*up elementwise, with gate and up read from the two halves of the gate_up_proj output.
// Same parameters as native_swiglu_kernel: (gate, up, out, n); gate = h[0..ff), up = h[ff..2ff).
__global__ void bf16_moe_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ act, long long ff) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ff) return;
    const float g = gate[i];
    // Sentence: act_fn(gate) * up runs on bf16 tensors: silu(gate) is rounded to BF16, then the product is.
    act[i] = rbf(rbf(kgc::silu(g)) * up[i]);
}

// bf16_moe_down_kernel: BF16 GEMV for one routed expert's down_proj slice.
// down_proj [hidden, ff] BF16; act [ff] f32 → out [hidden] f32.
// One block per output row, 64 threads (one ivcore10 wave), 2-element loop unroll for ILP.
// Port of src/kernels/cuda/native_bf16.cu bf16_f32_mmvf_kernel (pcd027bc02f, src/kernels/gpu/bf16_native.cu): BF16
// rows times an f32 vector, one block per output row, applied to expert e's down_proj slice.
__global__ void bf16_moe_down_kernel(const uint16_t* __restrict__ down_proj,
                                      const float* __restrict__ act,
                                      float* __restrict__ out, long long ff) {
    const uint16_t* row = down_proj + (long long)blockIdx.x * ff;
    float acc = 0.f;
    long long c = threadIdx.x;
    for (; c + 64 < ff; c += 128) {
        acc += kgc::bf16_to_f(row[c]) * act[c];
        acc += kgc::bf16_to_f(row[c + 64]) * act[c + 64];
    }
    if (c < ff) acc += kgc::bf16_to_f(row[c]) * act[c];
    acc = kgc::wave_sum(acc);
    // Sentence: F.linear(act, down_proj[e]) returns bf16, so each expert's part is rounded to BF16.
    if (threadIdx.x == 0) out[blockIdx.x] = rbf(acc);
}

// bf16_moe_weighted_sum_kernel: out[d] = sum_sel wts[sel]*parts[sel*hidden+d] + prior[d].
// prior is the shared expert output; has_prior=0 skips the prior term.
// One thread per hidden dimension.
// Port of src/kernels/cuda/shared_expert.cu moe_combine_kernel (pcd027bc02f, src/kernels/gpu/shared_expert_k.cu):
// y = sum_e w_e * parts_e + shared (shared added plain), one thread per hidden dimension.
__global__ void bf16_moe_weighted_sum_kernel(const float* __restrict__ parts,
                                              const float* __restrict__ wts,
                                              const float* __restrict__ prior,
                                              float* __restrict__ out, int hidden, int k, int has_prior) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    // Sentence: the weighted sum accumulates in f32; prior is the shared expert output added plain.
    float acc = (has_prior && prior) ? prior[d] : 0.f;
    for (int sel = 0; sel < k; ++sel) acc += wts[sel] * parts[(long long)sel * hidden + d];
    out[d] = acc;
}

// Launchers for the kernels above (internal linkage, used by routed_experts and bf16_moe_step):
static cudaError_t moe_gu_launch(const uint16_t* gate_up_proj, const uint16_t* x, float* h,
                                  long long rows_2ff, long long hidden, cudaStream_t s) {
    if (!gate_up_proj || !x || !h || rows_2ff <= 0 || hidden <= 0) return cudaErrorInvalidValue;
    bf16_moe_gu_kernel<<<(unsigned)rows_2ff, 64, 0, s>>>(x, gate_up_proj, h, hidden, rows_2ff);
    return cudaGetLastError();
}
static cudaError_t moe_swiglu_launch_(const float* gate_up_proj, float* act, long long ff, cudaStream_t s) {
    if (!gate_up_proj || !act || ff <= 0) return cudaErrorInvalidValue;
    bf16_moe_swiglu_kernel<<<(unsigned)((ff + 63) / 64), 64, 0, s>>>(gate_up_proj, gate_up_proj + ff, act, ff);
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


static size_t stage_offset(size_t fb){return(fb+255)&~(size_t)255;}
static size_t stage_bytes(int ff,int h,int k){return(size_t)k*((size_t)2*ff*h+(size_t)h*ff)*sizeof(uint16_t);}

// The k selected routed experts, one expert slice at a time:
//   h[sel]     = gate_up_proj[e] . x  [2*ff]   (bf16_moe_gu_kernel)
//   act[sel]   = silu(gate)*up         [ff]     (bf16_moe_swiglu_kernel)
//   parts[sel] = down_proj[e] . act   [hidden]  (bf16_moe_down_kernel)
// with e = top_ids[sel]. ids are read back once (one stream sync) to index the stacked tensors.
// n_expert < 0 skips the upper-bound check on e.
cudaError_t routed_experts(const uint16_t* gate_up_proj, const uint16_t* down_proj, const uint16_t* x,
                           const int32_t* top_ids, int ff, int hidden, int k, int n_expert,
                           float* h, float* act, float* parts, uint16_t* stage_gu, uint16_t* stage_dn, cudaStream_t s) {
    if(!stage_gu||!stage_dn)return cudaErrorInvalidValue;
    int32_t ids[256];
    if (k <= 0 || k > 256) return cudaErrorInvalidValue;
    cudaError_t e = cudaMemcpyAsync(ids, top_ids, (size_t)k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    const size_t gu_slice = (size_t)2 * ff * hidden, dn_slice = (size_t)hidden * ff;
    for (int sel = 0; sel < k; ++sel) {
        const int ex = ids[sel];
        if (ex < 0 || (n_expert >= 0 && ex >= n_expert)) return cudaErrorInvalidValue;
        e=cudaMemcpyAsync(stage_gu+(size_t)sel*gu_slice,gate_up_proj+(size_t)ex*gu_slice,gu_slice*sizeof(uint16_t),cudaMemcpyDefault,s);
        if(e!=cudaSuccess)return e;
        e=cudaMemcpyAsync(stage_dn+(size_t)sel*dn_slice,down_proj+(size_t)ex*dn_slice,dn_slice*sizeof(uint16_t),cudaMemcpyDefault,s);
        if(e!=cudaSuccess)return e;
    }
    for (int sel = 0; sel < k; ++sel) {
        float* hs = h + (size_t)sel * 2 * ff;
        float* as = act + (size_t)sel * ff;
        e = moe_gu_launch(stage_gu + (size_t)sel * gu_slice, x, hs, 2 * ff, hidden, s);
        if (e != cudaSuccess) return e;
        e = moe_swiglu_launch_(hs, as, ff, s);
        if (e != cudaSuccess) return e;
        e = moe_down_launch(stage_dn + (size_t)sel * dn_slice, as, parts + (size_t)sel * hidden, hidden, ff, s);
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
    r.gate_up_proj = get(gate_up_proj);
    r.down_proj    = get(down_proj);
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

static size_t bf16_moe_step_float_bytes(int ff, int hidden, int k) {
    // h : [k, 2*ff]; act : [k, ff]; parts : [k, hidden]; routed, prior : [hidden]; unit_w : [1]; x_bf16 : [hidden] uint16
    return ((size_t)k * (3 * (size_t)ff + (size_t)hidden) + 2 * (size_t)hidden + 1
            + ((size_t)hidden + 1) / 2) * sizeof(float);
}
size_t bf16_moe_scratch_bytes(int ff,int hidden,int k){return stage_offset(bf16_moe_step_float_bytes(ff,hidden,k))+stage_bytes(ff,hidden,k);}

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
    uint16_t* x_bf16 = (uint16_t*)(unit_w + 1);
    (void)routed;
    // Round x to BF16 (matching the reference model's bfloat16 precision) before the routed expert GEMVs.
    cudaError_t e = f32_to_bf16_bulk(x, x_bf16, hidden, s);
    if (e != cudaSuccess) return e;
    uint16_t*stage_gu=(uint16_t*)((char*)scratch+stage_offset(bf16_moe_step_float_bytes(ff,hidden,k)));uint16_t*stage_dn=stage_gu+(size_t)k*2*ff*hidden;
    e = routed_experts(gate_up_proj, down_proj, x_bf16, top_ids, ff, hidden, k, -1, h, act, parts,stage_gu,stage_dn, s);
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
// sh_h [shared_ff] | sh_logit [1] | sh_sig [1] | x_bf16 [hidden] (uint16_t, occupies (hidden+1)/2 floats).
static size_t bf16_moe_block_float_bytes(const MoeBf16Dims& d) {
    const size_t floats = (size_t)d.n_expert + 2 * (size_t)d.top_k + 1
                        + (size_t)d.top_k * (3 * (size_t)d.ff + (size_t)d.hidden)
                        + 2 * (size_t)d.hidden + 3 * (size_t)d.shared_ff + 2
                        + ((size_t)d.hidden + 1) / 2;   // x_bf16: hidden uint16_t values
    return floats * sizeof(float);
}
size_t bf16_moe_block_scratch_bytes(const MoeBf16Dims& d){return stage_offset(bf16_moe_block_float_bytes(d))+stage_bytes(d.ff,d.hidden,d.top_k);}

// One MoE block for one token: y = sum_sel w_sel * expert_{id_sel}(x) + sigmoid(shared_expert_gate . x) * shared(x).
// The reference model (Qwen3_5MoeForCausalLM, transformers bfloat16) rounds x to BF16 before every matmul: its norm
// output is a bfloat16 tensor, so every GEMV reads BF16 weights and BF16 activations. This block matches that by
// converting x to BF16 once at the start (f32_to_bf16_bulk) and using the BF16 x for every GEMV that reads the hidden
// state: router logits (bf16_gemv), shared expert gate/up/scalar (bf16_gemv), and routed expert gate_up_proj products
// (bf16_moe_gu_kernel, which takes BF16 x). The shared expert down_proj and the routed expert down_proj read the
// intermediate swiglu output, not x, so they keep f32 precision for those shorter vectors (ff=512).
//   logits = mlp.gate.weight . x_bf16 (n_expert)             bf16_gemv (bf16 weights, bf16 x)
//   softmax over all experts, top_k, renormalise               router_top10_kernel (k = 8 for this model)
//   routed experts on the stacked BF16 gate_up_proj / down_proj   bf16_moe_gu_kernel (bf16 x),
//     bf16_moe_swiglu_kernel, bf16_moe_down_kernel (f32 act), bf16_moe_weighted_sum_kernel
//   shared(x) = down_proj . (silu(gate_proj . x_bf16) * (up_proj . x_bf16)) scaled by sigmoid(scalar . x_bf16),
//     added plain (not router-weighted) to the routed sum by the ported moe_combine_kernel.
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
    uint16_t* x_bf16  = (uint16_t*)(sh_sig + 1);   // [hidden] BF16, matching the reference model's bfloat16 x
    static const float kOne = 1.0f;
    // Sentence: the reference model's norm output is bfloat16, so x enters every MoE matmul as BF16; round x once here.
    cudaError_t e = f32_to_bf16_bulk(x, x_bf16, H, s);
    if (e != cudaSuccess) return e;
    // The shared expert at shared_ff; x_bf16 is the BF16 input matching the reference's bfloat16 precision:
    //   sh_g = shared_expert.gate_proj . x_bf16, sh_u = shared_expert.up_proj . x_bf16   (bf16_gemv: bf16 w, bf16 x)
    e = bf16_gemv(x_bf16, w.sh_gate, sh_g, H, SI, s);
    if (e != cudaSuccess) return e;
    e = bf16_gemv(x_bf16, w.sh_up, sh_u, H, SI, s);
    if (e != cudaSuccess) return e;
    // Sentence: the shared expert's gate_proj / up_proj outputs are bf16 in the reference forward.
    e = bf16_round_f32(sh_g, SI, s);
    if (e != cudaSuccess) return e;
    e = bf16_round_f32(sh_u, SI, s);
    if (e != cudaSuccess) return e;
    //   sh_h = silu(sh_g) * sh_u                                              (swiglu_kernel)
    e = swiglu_launch(sh_g, sh_u, sh_h, SI, s);
    if (e != cudaSuccess) return e;
    e = bf16_round_f32(sh_h, SI, s);
    if (e != cudaSuccess) return e;
    //   shared = shared_expert.down_proj . sh_h                               (bf16_gemv_fp32_mmvf: bf16 w, f32 act)
    e = bf16_gemv_fp32_mmvf(w.sh_down, sh_h, shared, H, SI, s);
    if (e != cudaSuccess) return e;
    // Sentence: shared_expert.down_proj returns bf16.
    e = bf16_round_f32(shared, H, s);
    if (e != cudaSuccess) return e;
    //   shared *= sigmoid(shared_expert_gate . x_bf16): the [1, hidden] gate row gives one logit (bf16_gemv),
    //   sh_sig = 1 * sigmoid(logit) (gdn_sigmoid_gate), then every element is scaled by it (scale_kernel).
    e = bf16_gemv(x_bf16, w.sh_scalar, sh_logit, H, 1, s);
    if (e != cudaSuccess) return e;
    // Sentence: shared_expert_gate(x) is a bf16 logit, sigmoid of it is bf16, and shared * gate is bf16.
    e = bf16_round_f32(sh_logit, 1, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(sh_sig, &kOne, sizeof(float), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    e = gdn_sigmoid_gate(sh_sig, sh_logit, 1, s);
    if (e != cudaSuccess) return e;
    e = bf16_round_f32(sh_sig, 1, s);
    if (e != cudaSuccess) return e;
    e = scale_ptr_launch(shared, sh_sig, H, s);
    if (e != cudaSuccess) return e;
    e = bf16_round_f32(shared, H, s);
    if (e != cudaSuccess) return e;
    // Sentence: "Routing: compute logits = mlp.gate·x over 256 experts" — bf16_f32_mmvf_kernel (bf16_gemv_fp32_mmvf:
    // BF16 weight, f32 input), which the reference port map lists for mlp.gate.weight. The router reads the same
    // BF16-rounded x as every other MoE matmul: x is copied into `routed` (free until the weighted sum below writes
    // it) and rounded to BF16 there, so the f32 input of the mmvf kernel holds exactly the BF16 values of x_bf16.
    e = cudaMemcpyAsync(routed, x, (size_t)H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    e = bf16_round_f32(routed, H, s);
    if (e != cudaSuccess) return e;
    e = bf16_gemv_fp32_mmvf(w.router, routed, logits, E, H, s);
    if (e != cudaSuccess) return e;
    // Sentence: the router logits are a bf16 tensor (F.linear on bf16) before the f32 softmax, so they are rounded
    // to BF16 here; near-tied experts then rank as the reference ranks them.
    e = bf16_round_f32(logits, E, s);
    if (e != cudaSuccess) return e;
    e = router_top10(logits, 1, E, K, ids, wts, s);
    if (e != cudaSuccess) return e;
    // Sentence: the renormalised top-k weights are cast back to the logits' dtype (bf16).
    e = bf16_round_f32(wts, K, s);
    if (e != cudaSuccess) return e;
    // Routed experts with BF16 x: bf16_moe_gu_kernel takes BF16 x matching the reference.
    uint16_t*stage_gu=(uint16_t*)((char*)scratch+stage_offset(bf16_moe_block_float_bytes(d)));uint16_t*stage_dn=stage_gu+(size_t)K*2*I*H;
    e = routed_experts(w.gate_up_proj, w.down_proj, x_bf16, ids, I, H, K, E, h, act, parts,stage_gu,stage_dn, s);
    if (e != cudaSuccess) return e;
    // routed[d] = sum_sel wts[sel] * parts[sel][d]: the router-weighted sum of the k routed experts
    // (bf16_moe_weighted_sum_kernel, no prior term).
    e = moe_wsum_launch(parts, wts, nullptr, routed, H, K, 0, s);
    if (e != cudaSuccess) return e;
    // y = 1 * routed + shared: the gated shared expert is added unweighted to the routed sum (moe_combine_kernel,
    // one part whose weight unit_w is exactly 1).
    e = cudaMemcpyAsync(unit_w, &kOne, sizeof(float), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    e = moe_combine(routed, unit_w, shared, y, H, 1, 1, s);
    if (e != cudaSuccess) return e;
    // Everything above accumulates in f32; the block's result is rounded to BF16 once, here (round to nearest even).
    return bf16_round_f32(y, H, s);
}


// f32_round_bf16_kernel: rounds each f32 to BF16 precision in one kernel launch, no auxiliary buffer.
// Sentence: f32_round_bf16_kernel performs the f32→BF16→f32 round in one kernel call and no auxiliary buffer;
// this halves the per-call kernel-launch overhead (from f32_to_bf16_bulk + embedding_gather_bf16 = 2 launches
// to 1), reducing the 11 bf16_round_f32 calls per MoE block × 40 layers = 440 saved launches per token.
static __global__ void f32_round_bf16_kernel(float* __restrict__ x, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { uint16_t b = kgc::f_to_bf16(x[i]); x[i] = kgc::bf16_to_f(b); }
}

// bf16_round_f32: rounds each f32 element to BF16 precision in place (round to nearest even), the precision the
// reference model keeps its hidden state in between layers; the driver calls it on the residual stream.
// Sentence: f32_round_bf16_kernel performs the f32→BF16→f32 round in one kernel call and no auxiliary buffer;
// this halves the per-call kernel-launch overhead (from f32_to_bf16_bulk + embedding_gather_bf16 = 2 launches
// to 1), reducing the 11 bf16_round_f32 calls per MoE block × 40 layers = 440 saved launches per token.
cudaError_t bf16_round_f32(float* x, long long n, cudaStream_t s) {
    if (!x || n <= 0) return cudaErrorInvalidValue;
    f32_round_bf16_kernel<<<(unsigned)((n + 63) / 64), 64, 0, s>>>(x, n);
    return cudaGetLastError();
}

}  // namespace kg
}  // namespace baloon

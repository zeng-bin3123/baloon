// expert_bf16.cu - multi-token (prompt-path) routed-expert BF16 products of the Qwen3.5-MoE MoE block.
// Tensor groups (per text layer i < 40, stacked over the 256 experts, row-major BF16 as stored in the safetensors):
//   model.language_model.layers.{i}.mlp.experts.gate_up_proj [n_expert, 2*ff, hidden]  rows 0..ff-1 gate, ff..2*ff-1 up
//   model.language_model.layers.{i}.mlp.experts.down_proj    [n_expert, hidden, ff]
// Kernels:
//   expert_gu_bf16_kernel   act[t*k+r, j] = silu(gate_up_proj[e] row j . x[t]) * (gate_up_proj[e] row ff+j . x[t])
//   expert_down_bf16_kernel y[t, row]     = sum_r wts[t*k+r] * (down_proj[e] row `row` . act[t*k+r])
// with e = ids[t*k+r], the router's top-k ids (softmax over all n_expert logits, top k, renormalised to sum 1 in wts).
// All accumulation is f32. The reduction is a shared-memory tree over the block, so it does not depend on the
// hardware warp width (64 lanes on ivcore10, 32 elsewhere).
//
// This file does not touch src/prefill/kernels.cu (u7991572426): its kernels of the same names live there in an
// anonymous namespace, and everything here is in baloon::pfexp, so the two translation units link side by side.
// When the driver feeds the prompt one token at a time through the decode layers, T = 1 and these launchers are the
// prompt-path entry points only; nothing else in the tree is required to call them.
// PFEXP_GLOBAL defaults to the CUDA device-entry attribute; q35_moe.cu and pfexp_smoke both compile this file
// as CUDA and get the device entry points through the default.
#ifndef PFEXP_GLOBAL
#define PFEXP_PASTE_(a,b) a ## b
#define PFEXP_PASTE(a,b) PFEXP_PASTE_(a,b)
#define PFEXP_GLOBAL PFEXP_PASTE(__global, __)
#endif
#include "baloon/moe_bf16.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// Sentence: q35_moe.cu #includes this file without QSA_NO_GLOBAL_CONSTS, so the namespace
// body below is compiled only into q35_moe.o (build.sh compiles q35_moe.cu at line ~131,
// before CUFLAGS gains -DQSA_NO_GLOBAL_CONSTS); this file is never compiled on its own,
// so q35_moe.o is the single definer of every baloon::pfexp symbol.
#ifndef QSA_NO_GLOBAL_CONSTS
namespace baloon {
namespace pfexp {

// The tensor groups the launchers take, by the exact names of the model's safetensors (suffix after the layer prefix).
constexpr const char* gate_up_proj = "mlp.experts.gate_up_proj";
constexpr const char* down_proj = "mlp.experts.down_proj";

// Qwen3.5-MoE geometry from config.json (text_config).
constexpr int kHidden = 2048;   // hidden_size
constexpr int kFf = 512;        // moe_intermediate_size
constexpr int kExperts = 256;   // num_experts
constexpr int kTopK = 8;        // num_experts_per_tok
constexpr int kThreads = 128;   // power of two; the tree reduction relies on it

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__device__ __forceinline__ float silu_f32(float v) { return v / (1.f + expf(-v)); }

// block_sum: sum of v over the kThreads threads of the block; the result is valid in thread 0.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}

// expert_gu_bf16_kernel: grid (T*k, ff), kThreads threads. Block (tk, j), tk = t*k + r: the gate row j and the up row
// ff + j of expert ids[tk]'s gate_up_proj slice (element offset e*2*ff*hidden), each dotted with x[t]; writes
// act[tk, j] = silu(gate) * up. An id outside [0, n_expert) writes NaN rather than reading outside the tensor.
PFEXP_GLOBAL void expert_gu_bf16_kernel(const uint16_t* __restrict__ gate_up_w, const int32_t* __restrict__ ids,
                                      const float* __restrict__ x, float* __restrict__ act, int hidden, int ff,
                                      int k, int n_expert, int only_e) {
    __shared__ float sh[kThreads];
    const int64_t tk = blockIdx.x;
    const int j = blockIdx.y;
    const int64_t t = tk / k;
    const int e = ids[tk];
    // Staged form (only_e >= 0): gate_up_w is expert only_e's staged slice; other slots are left for their expert.
    if (only_e >= 0 && e != only_e) return;
    if (e < 0 || e >= n_expert) {
        if (threadIdx.x == 0) act[tk * ff + j] = __uint_as_float(0x7fc00000u);
        return;
    }
    const uint16_t* slice = only_e >= 0 ? gate_up_w : gate_up_w + (int64_t)e * 2 * ff * hidden;
    const uint16_t* g_row = slice + (int64_t)j * hidden;
    const uint16_t* u_row = slice + (int64_t)(ff + j) * hidden;
    const float* xt = x + t * hidden;
    float g = 0.f, u = 0.f;
    for (int c = threadIdx.x; c < hidden; c += kThreads) {
        const float xv = xt[c];
        g += bf16_to_f32(g_row[c]) * xv;
        u += bf16_to_f32(u_row[c]) * xv;
    }
    g = block_sum(g, sh);
    __syncthreads();
    u = block_sum(u, sh);
    if (threadIdx.x == 0) act[tk * ff + j] = silu_f32(g) * u;
}

// expert_down_bf16_kernel: grid (T, hidden), kThreads threads. Block (t, row): for each slot r < k, the down_proj row
// `row` of expert ids[t*k+r] (slice offset e*hidden*ff) dotted with act[t*k+r]; the k dots are summed in slot order
// weighted by wts[t*k+r]. y[t, row] = that sum, plus prior[t, row] when prior is not null (y may alias prior).
// Any slot with an id outside [0, n_expert) makes y[t, row] NaN.
PFEXP_GLOBAL void expert_down_bf16_kernel(const uint16_t* __restrict__ down_w, const int32_t* __restrict__ ids,
                                        const float* __restrict__ wts, const float* __restrict__ act,
                                        const float* prior, float* y, int ff, int hidden, int k, int n_expert,
                                        int only_e, int accumulate) {
    __shared__ float sh[kThreads];
    const int64_t t = blockIdx.x;
    const int row = blockIdx.y;
    float total = 0.f;
    bool bad = false;
    for (int r = 0; r < k; ++r) {
        const int64_t tk = t * k + r;
        const int e = ids[tk];
        if (only_e >= 0 && e != only_e) continue;              // staged form: only expert only_e's slots
        if (e < 0 || e >= n_expert) { bad = true; continue; }  // uniform across the block: same e for every thread
        const uint16_t* w_row = (only_e >= 0 ? down_w : down_w + (int64_t)e * hidden * ff) + (int64_t)row * ff;
        const float* at = act + tk * ff;
        float d = 0.f;
        for (int c = threadIdx.x; c < ff; c += kThreads) d += bf16_to_f32(w_row[c]) * at[c];
        d = block_sum(d, sh);
        __syncthreads();
        total += wts[tk] * d;
    }
    if (threadIdx.x == 0) {
        // accumulate: y already holds the earlier staged experts' sum (and the prior), so add to it.
        const float base = accumulate ? y[t * hidden + row] : prior ? prior[t * hidden + row] : 0.f;
        y[t * hidden + row] = bad ? __uint_as_float(0x7fc00000u) : base + total;
    }
}

static int status() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : (int)e;
}

// expert_gu_bf16_launch: the routed experts' gate+up and SwiGLU over T tokens with k slots each, one launch.
// gate_up_w is layer i's stacked group `gate_up_proj` [n_expert, 2*ff, hidden] BF16; ids[T*k]; x[T, hidden] f32;
// act[T*k, ff] f32. Returns 0, a CUDA error code, or -1 on invalid arguments (nothing launched).
int expert_gu_bf16_launch(const uint16_t* gate_up_w, const int32_t* ids, const float* x, float* act, int ff,
                          int hidden, int T, int k, int n_expert, cudaStream_t s) {
    if (!gate_up_w || !ids || !x || !act || ff <= 0 || hidden <= 0 || T <= 0 || k <= 0 || n_expert <= 0) return -1;
    if ((int64_t)T * k > 0x7fffffffLL || ff > 65535) return -1;
    expert_gu_bf16_kernel<<<dim3((unsigned)(T * k), (unsigned)ff), kThreads, 0, s>>>(gate_up_w, ids, x, act, hidden,
                                                                                     ff, k, n_expert, -1);
    return status();
}

// expert_down_bf16_launch: the routed experts' down product and router-weighted sum over T tokens, one launch.
// down_w is layer i's stacked group `down_proj` [n_expert, hidden, ff] BF16; ids, wts[T*k]; act[T*k, ff] f32;
// prior (may be null) and y [T, hidden] f32.
int expert_down_bf16_launch(const uint16_t* down_w, const int32_t* ids, const float* wts, const float* act,
                            const float* prior, float* y, int ff, int hidden, int T, int k, int n_expert,
                            cudaStream_t s) {
    if (!down_w || !ids || !wts || !act || !y || ff <= 0 || hidden <= 0 || T <= 0 || k <= 0 || n_expert <= 0) return -1;
    if (T > 0x7fffffff || hidden > 65535) return -1;
    expert_down_bf16_kernel<<<dim3((unsigned)T, (unsigned)hidden), kThreads, 0, s>>>(down_w, ids, wts, act, prior, y,
                                                                                    ff, hidden, k, n_expert, -1, 0);
    return status();
}

// expert_gu_bf16_staged_launch: the gate+up and SwiGLU of every (token, slot) routed to expert `expert`, reading
// that expert's gate_up_proj slice [2*ff, hidden] from the device staging buffer (gate_up_slice) instead of the
// host-resident stack. Slots routed elsewhere are left untouched.
int expert_gu_bf16_staged_launch(const uint16_t* gate_up_slice, int expert, const int32_t* ids, const float* x,
                                 float* act, int ff, int hidden, int T, int k, int n_expert, cudaStream_t s) {
    if (!gate_up_slice || expert < 0 || expert >= n_expert || !ids || !x || !act || ff <= 0 || hidden <= 0 || T <= 0
        || k <= 0) return -1;
    if ((int64_t)T * k > 0x7fffffffLL || ff > 65535) return -1;
    expert_gu_bf16_kernel<<<dim3((unsigned)(T * k), (unsigned)ff), kThreads, 0, s>>>(gate_up_slice, ids, x, act, hidden,
                                                                                     ff, k, n_expert, expert);
    return status();
}

// expert_down_bf16_staged_launch: adds wts * (down_proj slice of `expert` . act) for every slot routed to `expert`
// into y, reading the staged down_proj slice [hidden, ff]. The first staged expert of a layer passes first = 1 and
// starts y from prior (may be null); later ones accumulate onto y.
int expert_down_bf16_staged_launch(const uint16_t* down_slice, int expert, const int32_t* ids, const float* wts,
                                   const float* act, const float* prior, float* y, int ff, int hidden, int T, int k,
                                   int n_expert, int first, cudaStream_t s) {
    if (!down_slice || expert < 0 || expert >= n_expert || !ids || !wts || !act || !y || ff <= 0 || hidden <= 0
        || T <= 0 || k <= 0) return -1;
    if (hidden > 65535) return -1;
    expert_down_bf16_kernel<<<dim3((unsigned)T, (unsigned)hidden), kThreads, 0, s>>>(down_slice, ids, wts, act, prior, y,
                                                                                    ff, hidden, k, n_expert, expert,
                                                                                    first ? 0 : 1);
    return status();
}

// RoutedExpertsBf16 and TensorLookup are declared in baloon/moe_bf16.hpp.

// bind_routed_experts: looks up mlp_prefix + gate_up_proj and mlp_prefix + down_proj
// (mlp_prefix = "model.language_model.layers.{i}."). -1 when either is missing or the prefix is too long.
int bind_routed_experts(const char* mlp_prefix, TensorLookup lookup, void* ctx, RoutedExpertsBf16* out) {
    if (!mlp_prefix || !lookup || !out) return -1;
    char name[256];
    auto join = [&](const char* group) -> const char* {
        size_t n = 0;
        for (const char* p = mlp_prefix; *p; ++p) { if (n + 1 >= sizeof name) return nullptr; name[n++] = *p; }
        for (const char* p = group; *p; ++p) { if (n + 1 >= sizeof name) return nullptr; name[n++] = *p; }
        name[n] = '\0';
        return name;
    };
    const char* gu_name = join(gate_up_proj);
    out->gate_up = gu_name ? lookup(gu_name, ctx) : nullptr;
    const char* dn_name = join(down_proj);
    out->down = dn_name ? lookup(dn_name, ctx) : nullptr;
    return (out->gate_up && out->down) ? 0 : -1;
}

// routed_experts_bf16: the routed half of the MoE block over T prompt tokens with the model's geometry:
// act scratch [T*kTopK, kFf] f32, then y[t] = prior[t] + sum_r wts[t*kTopK+r] * down(e_r, swiglu(gate_up(e_r, x[t]))).
// For a driver that feeds the prompt one token at a time, T = 1.
int routed_experts_bf16(const RoutedExpertsBf16& w, const int32_t* ids, const float* wts, const float* x,
                        float* act_scratch, const float* prior, float* y, int T, cudaStream_t s) {
    int rc = expert_gu_bf16_launch(w.gate_up, ids, x, act_scratch, kFf, kHidden, T, kTopK, kExperts, s);
    if (rc != 0) return rc;
    return expert_down_bf16_launch(w.down, ids, wts, act_scratch, prior, y, kFf, kHidden, T, kTopK, kExperts, s);
}

}  // namespace pfexp
}  // namespace baloon
#endif  // QSA_NO_GLOBAL_CONSTS


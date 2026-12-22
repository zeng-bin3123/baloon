// qwen35_moe.cu - the sparse MoE block of the qwen3_5_moe text model (see qwen35_moe.hpp).
#include "qwen35_moe.hpp"

#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "qwen35_router_host.hpp"
#include "qwen35_bf16.hpp"

#include <algorithm>
#include <cstring>
#include <vector>
#include "qwen35_router_host.hpp"

namespace baloon {
namespace qwen35 {
bool moe_config_valid(const MoeConfig& c) {
    if (c.n_layers <= 0 || c.n_layers > MoeModel::kMaxLayers) return false;
    if (c.n_embd <= 0 || c.n_ff <= 0 || c.n_ff_shared <= 0) return false;
    if (c.n_expert <= 0 || c.n_expert > 512) return false;
    if (c.n_used <= 0 || c.n_used > c.n_expert || c.n_used > 64) return false;
    return true;
}

bool moe_model_valid(const MoeModel& m) {
    if (!moe_config_valid(m.cfg)) return false;
    for (int l = 0; l < m.cfg.n_layers; ++l) {
        const MoeLayerWeights& w = m.layers[l];
        if (!w.router || !w.gate_up || !w.down || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar_gate) return false;
    }
    return true;
}

void moe_scratch_free(MoeScratch* sc) {
    if (!sc) return;
    cudaFree(sc->logits); cudaFree(sc->ids); cudaFree(sc->weights); cudaFree(sc->gu); cudaFree(sc->swiglu_slot); cudaFree(sc->xr); cudaFree(sc->bf); cudaFree(sc->parts);
    cudaFree(sc->shared); cudaFree(sc->sh_scratch); cudaFree(sc->emu);
    if (sc->ids_host) cudaFreeHost(sc->ids_host);
    if (sc->logits_host) cudaFreeHost(sc->logits_host);
    if (sc->weights_host) cudaFreeHost(sc->weights_host);
    *sc = MoeScratch{};
}

cudaError_t moe_scratch_alloc(const MoeConfig& cfg, MoeScratch* sc) {
    if (!sc || !moe_config_valid(cfg)) return cudaErrorInvalidValue;
    *sc = MoeScratch{};
    sc->cfg = cfg;
    sc->sh_scratch_bytes = kg::shared_expert_scratch_bytes(1, cfg.n_embd, cfg.n_ff_shared);
    cudaError_t e = cudaSuccess;
    if (e == cudaSuccess) e = cudaMalloc(&sc->logits, sizeof(float) * cfg.n_expert);
    if (e == cudaSuccess) e = cudaMalloc(&sc->ids, sizeof(int32_t) * cfg.n_used);
    if (e == cudaSuccess) e = cudaMalloc(&sc->weights, sizeof(float) * cfg.n_used);
    if (e == cudaSuccess) e = cudaMallocHost(&sc->ids_host, sizeof(int32_t) * cfg.n_used);
    if (e == cudaSuccess) e = cudaMallocHost(&sc->logits_host, sizeof(float) * cfg.n_expert);
    if (e == cudaSuccess) e = cudaMallocHost(&sc->weights_host, sizeof(float) * cfg.n_used);
    const int ff = kern::moe_swiglu_ff();
    // One pair per expert (FF-stride layout): gate of expert i at gu[i*FF], up at gu[N + i*FF].
    // The FF-stride is what swiglu_kernel (from u1de28c5d58/ube4f27df84) expects.  Positions
    // [n_ff, FF) within each pair are zero-padded: silu(0)*0 = 0, harmlessly.
    sc->swiglu_pairs = cfg.n_used;
    if (e == cudaSuccess) e = cudaMalloc(&sc->gu, sizeof(float) * 2 * (size_t)sc->swiglu_pairs * ff);
    if (e == cudaSuccess) e = cudaMemset(sc->gu, 0, sizeof(float) * 2 * (size_t)sc->swiglu_pairs * ff);
    if (e == cudaSuccess) e = cudaMalloc(&sc->swiglu_slot, sizeof(int32_t) * sc->swiglu_pairs);
    if (e == cudaSuccess) e = cudaMalloc(&sc->xr, sizeof(float) * cfg.n_embd);
    if (e == cudaSuccess) e = cudaMalloc(&sc->bf, sizeof(uint16_t) * (size_t)std::max(cfg.n_embd, cfg.n_used * ff));
    if (e == cudaSuccess) e = cudaMemset(sc->swiglu_slot, 0, sizeof(int32_t) * sc->swiglu_pairs);
    if (e == cudaSuccess) e = cudaMalloc(&sc->parts, sizeof(float) * (size_t)cfg.n_used * cfg.n_embd);
    if (e == cudaSuccess) e = cudaMalloc(&sc->shared, sizeof(float) * cfg.n_embd);
    if (e == cudaSuccess) e = cudaMalloc(&sc->sh_scratch, sc->sh_scratch_bytes);   // cudaMalloc is 256-byte aligned
    {
        const size_t ne = (size_t)cfg.n_embd, nf = (size_t)cfg.n_ff_shared;
        const size_t total = (size_t)cfg.n_used * ne + 3 * ne + 3 * nf + 2;
        if (e == cudaSuccess) e = cudaMalloc(&sc->emu, sizeof(float) * total);
        if (e == cudaSuccess) {
            float* p = sc->emu;
            sc->sp = p;      p += (size_t)cfg.n_used * ne;
            sc->acc[0] = p;  p += ne;
            sc->acc[1] = p;  p += ne;
            sc->sh_d = p;    p += ne;
            sc->sh_g = p;    p += nf;
            sc->sh_u = p;    p += nf;
            sc->sh_h = p;    p += nf;
            sc->sh_gl = p;   p += 1;
            sc->one = p;
            const float one = 1.0f;
            e = cudaMemcpy(sc->one, &one, sizeof one, cudaMemcpyHostToDevice);
        }
    }
    if (e != cudaSuccess) moe_scratch_free(sc);
    return e;
}

cudaError_t moe_route(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !sc->logits || !sc->logits_host || !sc->weights_host || !x || !w.router) return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    cudaError_t e = kg::bf16_gemv_fp32_mmvf(w.router, x, sc->logits, c.n_expert, c.n_embd, s);
    // the router logits are a bf16 tensor; softmax(dtype=float) then reads them as bf16 values
    if (e == cudaSuccess) e = qwen35::round_bf16_inplace(sc->logits, sc->bf, c.n_expert, s);
    if (e != cudaSuccess) return e;
    e = kg::router_top10(sc->logits, 1, c.n_expert, c.n_used, sc->ids, sc->weights, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(sc->ids_host, sc->ids, sizeof(int32_t) * c.n_used, cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(sc->logits_host, sc->logits, sizeof(float) * c.n_expert, cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return e;
    // the implementation's selection: torch.topk's nth_element over the same bf16 values decides among tied experts
    if (!torch_topk_route(sc->logits_host, c.n_expert, c.n_used, sc->ids_host, sc->weights_host)) return cudaErrorInvalidValue;
    e = cudaMemcpyAsync(sc->ids, sc->ids_host, sizeof(int32_t) * c.n_used, cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(sc->weights, sc->weights_host, sizeof(float) * c.n_used, cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    for (int i = 0; i < c.n_used; ++i)
        if (sc->ids_host[i] < 0 || sc->ids_host[i] >= c.n_expert) return cudaErrorIllegalAddress;
    return cudaSuccess;
}

// y = bf16(x) held as f32: f32_to_bf16_bulk (to_bf16_kernel, ties to even) then dequant_f32 of BF16 (type 30).
static cudaError_t round_bf16(const float* x, uint16_t* bits, float* y, long long n, cudaStream_t s) {
    cudaError_t e = kg::f32_to_bf16_bulk(x, bits, n, s);
    if (e == cudaSuccess) e = kern::dequant_f32(30, bits, y, n, s);
    return e;
}

cudaError_t moe_experts(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !sc->gu || !sc->swiglu_slot || !sc->xr || !sc->bf || !sc->parts || !sc->ids_host || !x || !w.gate_up || !w.down)
        return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    const int ff = kern::moe_swiglu_ff();                                // FF=640, the swiglu_kernel's tile width
    const size_t N = (size_t)sc->swiglu_pairs * ff;                      // the up half starts at gu + N
    // the experts read the post_attention_layernorm output as the implementation's bf16 hidden state holds it
    cudaError_t e = round_bf16(x, sc->bf, sc->xr, c.n_embd, s);
    x = sc->xr;
    // gate rows 0..n_ff-1 and up rows n_ff..2*n_ff-1 of expert ex's gate_up_proj.
    // FF-stride layout: gate of expert i at gu[i*FF], up at gu[N + i*FF]; [n_ff, FF) is zero-padded.
    for (int i = 0; i < c.n_used && e == cudaSuccess; ++i) {
        const int ex = sc->ids_host[i];
        if (ex < 0 || ex >= c.n_expert) return cudaErrorInvalidValue;
        const uint16_t* gw = moe_expert_gate_up(c, w.gate_up, ex);
        e = kg::bf16_gemv_fp32_mmvf(gw, x, sc->gu + (size_t)i * (size_t)ff, c.n_ff, c.n_embd, s);
        if (e == cudaSuccess)
            e = kg::bf16_gemv_fp32_mmvf(gw + (size_t)c.n_ff * c.n_embd, x, sc->gu + N + (size_t)i * (size_t)ff, c.n_ff, c.n_embd, s);
        // round gate_i and up_i to bf16 (linear(...).chunk(2) on a bf16 tensor gives bf16 outputs)
        if (e == cudaSuccess) e = round_bf16(sc->gu + (size_t)i * (size_t)ff, sc->bf, sc->gu + (size_t)i * (size_t)ff, c.n_ff, s);
        if (e == cudaSuccess) e = round_bf16(sc->gu + N + (size_t)i * (size_t)ff, sc->bf, sc->gu + N + (size_t)i * (size_t)ff, c.n_ff, s);
    }
    if (e != cudaSuccess) return e;
    // h = silu(gate) * up via the ported swiglu_kernel (u1de28c5d58/ube4f27df84, FF=640 stride).
    // The [n_ff, FF) tail of each pair is 0 (zeroed at alloc), so silu(0)*0=0 and is never read downstream.
    // act_fn(gate) is its own bf16 tensor before "* up" (two roundings, not one): the up half is kept aside in parts
    // (free until down_proj writes it) and set to ones, so swiglu_kernel gives silu(gate) * 1 = silu(gate) exactly.
    const long long hn = (long long)c.n_used * ff;
    e = cudaMemcpyAsync(sc->parts, sc->gu + N, sizeof(float) * (size_t)hn, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess) e = fill_f32(sc->gu + N, 1.0f, (int)hn, s);
    if (e != cudaSuccess) return e;
    e = kern::moe_swiglu_gate_major(sc->gu, sc->swiglu_slot, sc->swiglu_pairs, s);
    if (e != cudaSuccess) return e;
    // round h (the act_fn(gate)*up bf16 tensor) to bf16 and read by down_proj; sc->bf fits FF*n_used.
    e = round_bf16(sc->gu, sc->bf, sc->gu, (long long)c.n_used * ff, s);
    // gu now holds bf16(silu(gate)); h = bf16(bf16(silu(gate)) * up), up being the bf16 half kept in parts
    if (e == cudaSuccess) e = mul_bf16(sc->gu, sc->parts, (int)hn, s);
    for (int i = 0; i < c.n_used && e == cudaSuccess; ++i) {
        const int ex = sc->ids_host[i];
        e = kg::bf16_gemv_fp32_mmvf(moe_expert_down(c, w.down, ex), sc->gu + (size_t)i * (size_t)ff, sc->parts + (size_t)i * c.n_embd,
                                    c.n_embd, c.n_ff, s);
    }
    return e;
}

cudaError_t moe_shared(const MoeLayerWeights& w, const float* x, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !sc->shared || !sc->sh_scratch || !x || !w.sh_gate || !w.sh_up || !w.sh_down || !w.sh_scalar_gate)
        return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    // the implementation's shared_expert(x) and sigmoid(shared_expert_gate(x)) on bf16 tensors: gate_proj and up_proj
    // outputs bf16, h = bf16(bf16(silu(g)) * u), down_proj output bf16, the gate logit bf16, its sigmoid bf16, product bf16
    const int nf = c.n_ff_shared;
    cudaError_t e = kg::bf16_gemv_fp32_mmvf(w.sh_gate, x, sc->sh_g, nf, c.n_embd, s);
    if (e == cudaSuccess) e = kg::bf16_gemv_fp32_mmvf(w.sh_up, x, sc->sh_u, nf, c.n_embd, s);
    if (e == cudaSuccess) e = round_bf16(sc->sh_g, sc->bf, sc->sh_g, nf, s);
    if (e == cudaSuccess) e = round_bf16(sc->sh_u, sc->bf, sc->sh_u, nf, s);
    if (e == cudaSuccess) e = silu_mul_bf16(sc->sh_g, sc->sh_u, sc->sh_h, nf, s);
    if (e == cudaSuccess) e = kg::bf16_gemv_fp32_mmvf(w.sh_down, sc->sh_h, sc->sh_d, c.n_embd, nf, s);
    if (e == cudaSuccess) e = kg::bf16_gemv_fp32_mmvf(w.sh_scalar_gate, x, sc->sh_gl, 1, c.n_embd, s);
    if (e == cudaSuccess) e = shared_scale_bf16(sc->sh_gl, sc->sh_d, sc->shared, c.n_embd, s);
    return e;
}

cudaError_t moe_combine(MoeScratch* sc, float* y, cudaStream_t s) {
    if (!sc || !sc->parts || !sc->weights || !sc->shared || !sc->emu || !sc->ids_host || !y) return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    const int n = c.n_embd, k = c.n_used;
    if (k <= 0 || k > 64) return cudaErrorInvalidValue;
    // transformers 5.20.2 runs the experts through grouped_mm_experts_forward (the default experts implementation; its
    // dispatch check always passes): weighted_out = bf16(bf16(down_i) * bf16(w_i)) per selected expert, then
    // weighted_out.view(tokens, top_k, hidden).sum(dim=1) - one reduction accumulated in f32 and rounded to bf16 once,
    // not index_add_'s per-expert bf16 adds.  The sparse block then adds the shared expert: bf16(experts + shared).
    cudaError_t e = scale_parts_bf16(sc->parts, sc->weights, sc->sp, n, k, s);
    if (e == cudaSuccess) e = fill_f32(sc->acc[0], 0.0f, n, s);
    int cur = 0;
    for (int j = 0; j < k && e == cudaSuccess; ++j) {
        e = kg::moe_combine(sc->sp + (size_t)j * n, sc->one, sc->acc[cur], sc->acc[cur ^ 1], n, 1, 1, s);   // f32 sum
        cur ^= 1;
    }
    if (e == cudaSuccess) e = round_bf16(sc->acc[cur], sc->bf, sc->acc[cur], n, s);          // .sum(dim=1) -> bf16
    if (e == cudaSuccess) e = kg::moe_combine(sc->shared, sc->one, sc->acc[cur], y, n, 1, 1, s);   // + shared_expert_output
    if (e == cudaSuccess) e = round_bf16(y, sc->bf, y, n, s);                                   // the bf16 add
    return e;
}

cudaError_t moe_forward(const MoeModel& m, int layer, const float* x, float* y, MoeScratch* sc, cudaStream_t s) {
    if (!sc || !x || !y || layer < 0 || layer >= m.cfg.n_layers) return cudaErrorInvalidValue;
    const MoeConfig& c = sc->cfg;
    if (c.n_layers != m.cfg.n_layers || c.n_embd != m.cfg.n_embd || c.n_expert != m.cfg.n_expert || c.n_used != m.cfg.n_used ||
        c.n_ff != m.cfg.n_ff || c.n_ff_shared != m.cfg.n_ff_shared)
        return cudaErrorInvalidValue;                       // scratch sized for another model
    const MoeLayerWeights& w = m.layers[layer];
    cudaError_t e = moe_shared(w, x, sc, s);              // queued first: it runs while the host waits for the router
    if (e == cudaSuccess) e = moe_route(w, x, sc, s);
    if (e == cudaSuccess) e = moe_experts(w, x, sc, s);
    if (e == cudaSuccess) e = moe_combine(sc, y, s);
    return e;
}

}  // namespace qwen35
}  // namespace baloon

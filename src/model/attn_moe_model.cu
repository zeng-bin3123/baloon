// attn_moe_model.cu - batched attention and MoE layer forward for the Qwen3.5-MoE hybrid model.
//
// Full-attention forward (the 10 layers where layer_types[l] == full_attention, i.e. layers 3,7,11,...,39):
//   q_proj [NH*2*HD][H]: per head, rows 0..HD-1 are the query, HD..2*HD-1 the output gate
//   split_q_gate_kernel -> q [T][NH][HD], gate [T][NH][HD]
//   k_proj, v_proj [NKV*HD][H]
//   per-head RMSNorm with (1 + w) on q (NH=16 heads) and k (NKV=2 heads), head_dim 256
//   rope_neox_kernel on the first 64 of 256 dims (partial_rotary_factor 0.25), theta 1e7
//   f32 K/V cache append at positions p0..p0+n-1: Kc[pos][NKV][HD], Vc[pos][NKV][HD]
//   gqa_attn_kernel: 16 query heads over 2 KV heads (8 per KV head), head_dim 256, scale 1/16,
//     softmax over cached positions 0..p0+t, multiplied by sigmoid(output gate)
//   o_proj [H][NH*HD] accumulated into the residual stream x
//
// MoE forward (all 40 layers, after post_attention_layernorm):
//   router GEMV: logits = mlp.gate.weight [256][2048] . xn
//   router_top10_kernel: softmax over 256 experts, top-8, renormalised weights (2^-14 floor)
//   expert_gate_up_kernel: single launch for all tokens' all selected experts' gate+up+SwiGLU
//     gate_up_proj [NE][2*MI][H]: rows 0..MI-1 gate, MI..2MI-1 up (not interleaved)
//     h[slot][r] = bf16(silu(gate_r . x) * (up_r . x))
//   down_proj [NE][H][MI]: bf16_gemv_fp32_mmvf per token per expert (f32 input from expert_gate_up)
//   shared_expert_multi: batched gate_proj/up_proj/SwiGLU/down_proj/sigmoid(scalar_gate)*output
//   moe_combine_kernel: y = sum_k w_k * part_k, then x += y + shared_output (residual add)
//
// Every device step is a ported kernel of src/kernels/gpu (baloon::kg); no __global__ is defined here.
// The two functions are called by generate_model.cu's layer_fwd.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

#include "baloon/kg_kernels.hpp"
#include "baloon/model_layers.hpp"

// ----- full attention forward (layers 3, 7, 11, ..., 39) ----------------------------------------------------------

namespace {

constexpr int kQRaw = MDL_NH * 2 * MDL_HD;  // 8192: q_proj output rows (query + output gate per head)
constexpr int kQ    = MDL_NH * MDL_HD;       // 4096: query / gate / attn-output width per token
constexpr int kKV   = MDL_NKV * MDL_HD;      // 512:  k_proj / v_proj / KV-cache row width

// Per-device attention scratch: out-of-place buffers for RMSNorm and the RoPE cos/sin table.
struct AttnScratchAM {
    float* qn = nullptr;   // normed query  [NBM][NH][HD]
    float* kn = nullptr;   // normed key    [NBM][NKV][HD]
    float* rope = nullptr; // cos/sin table [cap][ROT/2][cos,sin]
    int rope_cap = 0;
};
AttnScratchAM g_ams[MDL_MAX_GPUS];

void ensure_attn_scratch(Dev& d, int n_pos) {
    if (d.id < 0 || d.id >= MDL_MAX_GPUS)
        throw std::runtime_error("attn_moe_model: device id " + std::to_string(d.id) + " out of range");
    AttnScratchAM& s = g_ams[d.id];
    if (!s.qn) mdl_dalloc(s.qn, (size_t)MDL_NBM * kQ);
    if (!s.kn) mdl_dalloc(s.kn, (size_t)MDL_NBM * kKV);
    if (n_pos > s.rope_cap) {
        const int cap = g_maxctx >= n_pos ? g_maxctx : n_pos;
        float* t = nullptr;
        mdl_dalloc(t, (size_t)cap * (MDL_ROT / 2) * 2);
        MDL_CK(baloon::kg::build_rope_table(t, cap, MDL_ROT, MDL_ROPE_THETA));
        if (s.rope) { MDL_CK(cudaDeviceSynchronize()); MDL_CK(cudaFree(s.rope)); }
        s.rope = t;
        s.rope_cap = cap;
    }
}

}  // namespace

// Full-attention layer forward: reads g_D[gpu_of(l)].xn, adds the attention output into g_D[gpu_of(l)].x.
void attn_moe_full_attn(int l, int n, int p0) {
    namespace kg = baloon::kg;
    if (l < 0 || l >= MDL_NL || !g_L[l].full)
        throw std::runtime_error("attn_moe_full_attn: layer " + std::to_string(l) + " is not full-attention");
    if (n < 1 || n > MDL_NBM || p0 < 0 || p0 + n > g_maxctx)
        throw std::runtime_error("attn_moe_full_attn: window p0=" + std::to_string(p0) + " n=" + std::to_string(n) + " outside KV cache");

    const LW& L = g_L[l];
    Dev& d = g_D[gpu_of(l)];
    MDL_CK(cudaSetDevice(d.id));
    ensure_attn_scratch(d, p0 + n);
    AttnScratchAM& s = g_ams[d.id];

    // q_proj [NH*2*HD][H]: output to d.big [n][NH*2*HD]
    mdl_gemv(L.q, d.xn, d.big, kQRaw, MDL_H, n, kQRaw, 0);

    // split each head's 512 raw rows into query 256 (d.qo) and output gate 256 (d.big2)
    MDL_CK(kg::split_q_gate(d.big, d.qo, d.big2, n, MDL_NH, MDL_HD));

    // k_proj and v_proj: 2 KV heads x 256 each
    mdl_gemv(L.k, d.xn, d.kb, kKV, MDL_H, n, kKV, 0);
    mdl_gemv(L.v, d.xn, d.vb, kKV, MDL_H, n, kKV, 0);

    // per-head RMSNorm with (1 + w) already folded: 16 query heads and 2 key heads, head_dim 256
    MDL_CK(kg::rms_norm_weighted(d.qo, L.qn, s.qn, n * MDL_NH,  MDL_HD, MDL_EPS));
    MDL_CK(kg::rms_norm_weighted(d.kb, L.kn, s.kn, n * MDL_NKV, MDL_HD, MDL_EPS));

    // NeoX RoPE on the first 64 of 256 dims, theta 1e7; text positions are equal across the
    // three interleaved M-RoPE sections, so a single int32 per token suffices
    int32_t pos_h[MDL_NBM];
    for (int t = 0; t < n; ++t) pos_h[t] = p0 + t;
    MDL_CK(cudaMemcpy(d.pos, pos_h, sizeof(int32_t) * (size_t)n, cudaMemcpyHostToDevice));
    MDL_CK(kg::rope_neox_apply(s.qn, s.rope, d.pos, n, MDL_NH,  MDL_HD, MDL_ROT));
    MDL_CK(kg::rope_neox_apply(s.kn, s.rope, d.pos, n, MDL_NKV, MDL_HD, MDL_ROT));

    // append the normed, rotated K and V to the f32 cache at positions p0..p0+n-1
    const size_t kv_row = (size_t)kKV * sizeof(float);
    MDL_CK(cudaMemcpy(L.Kc + (size_t)p0 * kKV, s.kn, (size_t)n * kv_row, cudaMemcpyDeviceToDevice));
    MDL_CK(cudaMemcpy(L.Vc + (size_t)p0 * kKV, d.vb, (size_t)n * kv_row, cudaMemcpyDeviceToDevice));

    // gqa_attn_kernel: 16 query heads over 2 KV heads (8 per KV head), head_dim 256, scale 1/16,
    // softmax over cached positions 0..p0+t, multiplied by sigmoid(output gate)
    MDL_CK(kg::gqa_attn(s.qn, d.big2, L.Kc, L.Vc, d.attn_o, n, p0, MDL_NH, MDL_NKV, MDL_HD, MDL_ATTN_SCALE));

    // o_proj [H][NH*HD] accumulated into the residual stream x
    mdl_gemv(L.o, d.attn_o, d.x, MDL_H, kQ, n, MDL_H, 1);
}

// ----- MoE forward (all 40 layers) -------------------------------------------------------------------------------

namespace {

// Per-device scratch for shared_expert_multi (the Dev struct's se_scratch covers 1 token only;
// shared_expert_multi with n > 1 needs a larger buffer that scales with the token count).
struct MoeScratchAM {
    void* se_multi = nullptr;
    size_t se_multi_bytes = 0;
};
MoeScratchAM g_moe_am[MDL_MAX_GPUS];

void ensure_moe_scratch(Dev& d, int n) {
    if (d.id < 0 || d.id >= MDL_MAX_GPUS)
        throw std::runtime_error("attn_moe_model: device id " + std::to_string(d.id) + " out of range");
    MoeScratchAM& ms = g_moe_am[d.id];
    const size_t need = baloon::kg::shared_expert_scratch_bytes(n, MDL_H, MDL_MI);
    if (need > ms.se_multi_bytes) {
        const size_t cap = baloon::kg::shared_expert_scratch_bytes(MDL_NBM, MDL_H, MDL_MI);
        if (ms.se_multi) { MDL_CK(cudaDeviceSynchronize()); MDL_CK(cudaFree(ms.se_multi)); }
        MDL_CK(cudaMalloc(&ms.se_multi, cap));
        ms.se_multi_bytes = cap;
    }
}

// routing replay: mode 1 records the selected expert ids per position, mode 2 replays them
// with weights recomputed from the fresh router logits
void moe_route_replay_am(int l, int n, int p0, Dev& d) {
    if (g_route_mode == 1) {
        std::vector<int32_t>& rec = g_route_rec[l];
        if (rec.size() < (size_t)(p0 + n) * MDL_TOPK) rec.resize((size_t)(p0 + n) * MDL_TOPK, -1);
        MDL_CK(cudaMemcpy(rec.data() + (size_t)p0 * MDL_TOPK, d.idx, (size_t)n * MDL_TOPK * 4, cudaMemcpyDeviceToHost));
    } else if (g_route_mode == 2) {
        const std::vector<int32_t>& rec = g_route_rec[l];
        if (rec.size() < (size_t)(p0 + n) * MDL_TOPK) {
            fprintf(stderr, "routing replay: no record for layer %d pos %d\n", l, p0 + n - 1);
            exit(1);
        }
        std::vector<float> rl_h((size_t)n * MDL_NE), wt_h((size_t)n * MDL_TOPK);
        MDL_CK(cudaMemcpy(rl_h.data(), d.rl, rl_h.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < n; ++t) {
            const float* r = rl_h.data() + (size_t)t * MDL_NE;
            double mx = -1e300, z = 0;
            for (int e = 0; e < MDL_NE; ++e) if ((double)r[e] > mx) mx = (double)r[e];
            for (int e = 0; e < MDL_NE; ++e) z += std::exp((double)r[e] - mx);
            double sum = 0, p[MDL_TOPK];
            for (int k = 0; k < MDL_TOPK; ++k) {
                p[k] = std::exp((double)r[rec[(size_t)(p0 + t) * MDL_TOPK + k]] - mx) / z;
                sum += p[k];
            }
            const double den = sum > 1.0 / 16384 ? sum : 1.0 / 16384;
            for (int k = 0; k < MDL_TOPK; ++k) wt_h[(size_t)t * MDL_TOPK + k] = (float)(p[k] / den);
        }
        MDL_CK(cudaMemcpy(d.idx, rec.data() + (size_t)p0 * MDL_TOPK, (size_t)n * MDL_TOPK * 4, cudaMemcpyHostToDevice));
        MDL_CK(cudaMemcpy(d.wt, wt_h.data(), wt_h.size() * 4, cudaMemcpyHostToDevice));
    }
}

}  // namespace

// MoE layer forward with batched expert_gate_up kernel: reads d.xn, accumulates into d.x.
void attn_moe_moe(int l, int n, int p0) {
    namespace kg = baloon::kg;
    const LW& L = g_L[l];
    Dev& d = g_D[gpu_of(l)];
    if (n < 1 || n > MDL_NBM) {
        fprintf(stderr, "attn_moe_moe: n=%d outside 1..%d\n", n, MDL_NBM);
        exit(1);
    }

    // router logits [n][NE] = mlp.gate.weight [NE][H] . xn
    mdl_gemv(L.gate, d.xn, d.rl, MDL_NE, MDL_H, n, MDL_NE, 0);

    // softmax over all 256 experts, top-8, renormalised weights (2^-14 floor)
    MDL_CK(kg::router_top10(d.rl, n, MDL_NE, MDL_TOPK, d.idx, d.wt));
    moe_route_replay_am(l, n, p0, d);

    // convert xn to bf16 for the batched expert gate+up+SwiGLU kernel
    MDL_CK(kg::f32_to_bf16_bulk(d.xn, d.xbf, (long long)n * MDL_H));

    // expert_gate_up_kernel: single launch for all n tokens, all 8 selected experts
    // gate_up_proj [NE][2*MI][H]: rows 0..MI-1 gate, MI..2MI-1 up
    // h[(t*TOPK+k)*MI+r] = bf16(silu(gate_r . x_t) * (up_r . x_t))
    MDL_CK(kg::expert_gate_up(L.gu, d.xbf, d.idx, d.eh, n, MDL_TOPK, MDL_MI, MDL_H, MDL_NE));

    // down_proj [NE][H][MI]: per token per expert, using f32 input from expert_gate_up
    // expert ids are needed on the host for weight-slice addressing
    std::vector<int32_t> ids_h((size_t)n * MDL_TOPK);
    MDL_CK(cudaMemcpy(ids_h.data(), d.idx, ids_h.size() * 4, cudaMemcpyDeviceToHost));

    for (int t = 0; t < n; ++t) {
        for (int kk = 0; kk < MDL_TOPK; ++kk) {
            const int e = ids_h[(size_t)t * MDL_TOPK + kk];
            const size_t slot = (size_t)t * MDL_TOPK + kk;
            float* part = d.ebuf + slot * MDL_H;
            if (e < 0 || e >= MDL_NE) {
                MDL_CK(cudaMemset(part, 0, (size_t)MDL_H * 4));
                continue;
            }
            // down_proj[e] bf16 [H][MI] . eh[slot] f32 [MI] -> part f32 [H]
            const uint16_t* wd = L.dn + (size_t)e * MDL_H * MDL_MI;
            MDL_CK(kg::bf16_gemv_fp32_mmvf(wd, d.eh + slot * MDL_MI, part, MDL_H, MDL_MI));
        }
    }

    // shared expert: batched gate_proj/up_proj/SwiGLU/down_proj scaled by sigmoid(shared_expert_gate . xn)
    ensure_moe_scratch(d, n);
    MoeScratchAM& ms = g_moe_am[d.id];
    MDL_CK(kg::shared_expert_multi(d.xn, n, MDL_H, MDL_MI, L.sg, L.su, L.sd, L.seg,
                                   d.sho, ms.se_multi, ms.se_multi_bytes));

    // combine: y = sum_k w_k * part_k + shared, then x += y
    static_assert(MDL_NBM * MDL_MI >= MDL_H, "d.shg too small for one combined row");
    for (int t = 0; t < n; ++t) {
        MDL_CK(kg::moe_combine(d.ebuf + (size_t)t * MDL_TOPK * MDL_H,
                                d.wt + (size_t)t * MDL_TOPK,
                                d.sho + (size_t)t * MDL_H,
                                d.shg, MDL_H, MDL_TOPK, 1));
        MDL_CK(kg::add_inplace(d.x + (size_t)t * MDL_H, d.shg, MDL_H));
    }
}


// moe_layer.cu - the MoE block for all 40 layers of the hybrid model.
// Host launchers only: every device step is a ported kernel of src/kernels/gpu (kg::), no __global__ is defined here.
// model_moe_forward: called by generate_model.cu (layer_fwd) after the post-attention layernorm of every layer.
//
// Per token t (n <= MDL_NBM tokens per call), with xn the post-attention-layernormed input and x the residual:
//   router   : logits = mlp.gate.weight [256][2048] . xn                                     (bf16_gemv_warp_kernel)
//              softmax over all 256 experts, top-8, weights renormalised over the 8            (router_top10_kernel, k=8)
//   experts  : for each selected e, gate = gate_up_proj[e][0..511] . xn, up = gate_up_proj[e][512..1023] . xn
//                                                                                          (bf16_gemv_warp_kernel)
//              h = silu(gate) * up, rounded to bf16                                          (native_swiglu_kernel)
//              part_k = down_proj[e] [2048][512] . h                                         (bf16_gemv_warp_kernel)
//   shared   : s = shared_expert.down . (silu(gate_proj . xn) * up_proj . xn),
//              s *= sigmoid(shared_expert_gate.weight . xn)                       (scalar_gate_kernel, scale_rows_kernel)
//   combine  : x += sum_k w_k * part_k + s                                                   (moe_combine_kernel)
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "baloon/model_layers.hpp"
#include "baloon/kg_kernels.hpp"

// defined in src/kernels/gpu/shared_expert_k.cu (launches native_swiglu_kernel); not declared in kg_kernels.hpp
namespace baloon { namespace kg {
cudaError_t swiglu_bf16(float* gate, const float* up, long long n, cudaStream_t s);
}}

#define MOE_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace {

// routing replay: mode 1 records the selected ids per position, mode 2 replays them with weights recomputed from the
// fresh router logits (softmax over all 256 experts, renormalised over the replayed 8 with the 2^-14 floor of
// router_top10_kernel).
void moe_route_replay(int l, int n, int p0, Dev& d) {
    if (g_route_mode == 1) {
        std::vector<int32_t>& rec = g_route_rec[l];
        if (rec.size() < (size_t)(p0 + n) * MDL_TOPK) rec.resize((size_t)(p0 + n) * MDL_TOPK, -1);
        MOE_CK(cudaMemcpy(rec.data() + (size_t)p0 * MDL_TOPK, d.idx, (size_t)n * MDL_TOPK * 4, cudaMemcpyDeviceToHost));
    } else if (g_route_mode == 2) {
        const std::vector<int32_t>& rec = g_route_rec[l];
        if (rec.size() < (size_t)(p0 + n) * MDL_TOPK) { fprintf(stderr, "routing replay: no record for layer %d pos %d\n", l, p0 + n - 1); exit(1); }
        std::vector<float> rl_h((size_t)n * MDL_NE), wt_h((size_t)n * MDL_TOPK);
        MOE_CK(cudaMemcpy(rl_h.data(), d.rl, rl_h.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < n; ++t) {
            const float* r = rl_h.data() + (size_t)t * MDL_NE;
            double mx = -1e300, z = 0;
            for (int e = 0; e < MDL_NE; ++e) if ((double)r[e] > mx) mx = (double)r[e];
            for (int e = 0; e < MDL_NE; ++e) z += std::exp((double)r[e] - mx);
            double sum = 0, p[MDL_TOPK];
            for (int k = 0; k < MDL_TOPK; ++k) { p[k] = std::exp((double)r[rec[(size_t)(p0 + t) * MDL_TOPK + k]] - mx) / z; sum += p[k]; }
            const double den = sum > 1.0 / 16384 ? sum : 1.0 / 16384;
            for (int k = 0; k < MDL_TOPK; ++k) wt_h[(size_t)t * MDL_TOPK + k] = (float)(p[k] / den);
        }
        MOE_CK(cudaMemcpy(d.idx, rec.data() + (size_t)p0 * MDL_TOPK, (size_t)n * MDL_TOPK * 4, cudaMemcpyHostToDevice));
        MOE_CK(cudaMemcpy(d.wt, wt_h.data(), wt_h.size() * 4, cudaMemcpyHostToDevice));
    }
}

}  // namespace

// model_moe_forward — called by generate_model.cu for every layer's MoE block. Reads d.xn (post-attention layernorm),
// accumulates the block's output into d.x (residual).
void model_moe_forward(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    if (n < 1 || n > MDL_NBM) { fprintf(stderr, "model_moe_forward: n=%d outside 1..%d\n", n, MDL_NBM); exit(1); }

    // router logits [n][NE] = mlp.gate.weight [NE][H] . xn
    mdl_gemv(L.gate, d.xn, d.rl, MDL_NE, MDL_H, n, MDL_NE, 0);
    // softmax over all NE experts, top-TOPK, renormalised: k=8 <= 64 and NE=256 fit router_top10_kernel, one block per token
    MOE_CK(baloon::kg::router_top10(d.rl, n, MDL_NE, MDL_TOPK, d.idx, d.wt));
    moe_route_replay(l, n, p0, d);

    // the selected ids drive the per-expert weight addressing on the host
    std::vector<int32_t> ids_h((size_t)n * MDL_TOPK);
    MOE_CK(cudaMemcpy(ids_h.data(), d.idx, ids_h.size() * 4, cudaMemcpyDeviceToHost));

    // bf16 copy of xn: the input of every expert gemv
    MOE_CK(baloon::kg::f32_to_bf16_bulk(d.xn, d.xbf, (long long)n * MDL_H));

    for (int t = 0; t < n; ++t) {
        const uint16_t* xt = d.xbf + (size_t)t * MDL_H;
        for (int kk = 0; kk < MDL_TOPK; ++kk) {
            const int e = ids_h[(size_t)t * MDL_TOPK + kk];
            const size_t slot = (size_t)t * MDL_TOPK + kk;
            float* part = d.ebuf + slot * MDL_H;
            if (e < 0 || e >= MDL_NE) { MOE_CK(cudaMemset(part, 0, (size_t)MDL_H * 4)); continue; }
            // gate_up_proj [NE][2*MI][H]: rows 0..MI-1 of expert e are its gate rows, rows MI..2MI-1 its up rows
            const uint16_t* wgate = L.gu + (size_t)e * 2 * MDL_MI * MDL_H;
            const uint16_t* wup   = wgate + (size_t)MDL_MI * MDL_H;
            float* h = d.eh + slot * MDL_MI;
            MOE_CK(baloon::kg::bf16_gemv(xt, wgate, h, MDL_H, MDL_MI));
            MOE_CK(baloon::kg::bf16_gemv(xt, wup, d.shu, MDL_H, MDL_MI));
            // h = silu(gate) * up, rounded to bf16 precision
            MOE_CK(baloon::kg::swiglu_bf16(h, d.shu, MDL_MI, 0));
            // down_proj [NE][H][MI]: part = down_proj[e] . h
            MOE_CK(baloon::kg::f32_to_bf16_bulk(h, d.ehbf, MDL_MI));
            MOE_CK(baloon::kg::bf16_gemv(d.ehbf, L.dn + (size_t)e * MDL_H * MDL_MI, part, MDL_MI, MDL_H));
        }
    }

    // shared expert: gate_proj / up_proj / swiglu / down_proj, scaled by sigmoid(shared_expert_gate . xn)
    for (int t = 0; t < n; ++t)
        MOE_CK(baloon::kg::shared_expert(d.xn + (size_t)t * MDL_H, MDL_H, MDL_MI, L.sg, L.su, L.sd, L.seg,
                                         d.sho + (size_t)t * MDL_H, d.se_scratch, d.se_bytes));

    // combine: moe_combine_kernel OVERWRITES y (y = sum_k w_k * part_k + s), so it writes a scratch row (d.shg holds
    // NBM*MI = 4096 >= H floats) and the residual add is a separate step: x += y
    static_assert(MDL_NBM * MDL_MI >= MDL_H, "d.shg too small for one combined row");
    for (int t = 0; t < n; ++t) {
        MOE_CK(baloon::kg::moe_combine(d.ebuf + (size_t)t * MDL_TOPK * MDL_H, d.wt + (size_t)t * MDL_TOPK,
                                       d.sho + (size_t)t * MDL_H, d.shg, MDL_H, MDL_TOPK, 1));
        MOE_CK(baloon::kg::add_inplace(d.x + (size_t)t * MDL_H, d.shg, MDL_H));
    }
}

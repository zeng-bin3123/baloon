// moe_layer.cu - the MoE block for all 40 layers of the hybrid model.
// Host launchers only: every device step is a ported kernel of src/kernels/gpu (kg::), no __global__ is defined here.
// model_moe_forward: declared in include/baloon/model_layers.hpp, called by generate_model.cu.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "baloon/model_layers.hpp"
#include "baloon/kg_kernels.hpp"

#define MOE_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// model_moe_forward — declared in include/baloon/model_layers.hpp, called by generate_model.cu for every layer's
// MoE block. Reads d.xn (post-attention/GDN layernorm), accumulates result into d.x (residual).
void model_moe_forward(int l, int n, int p0) {
    (void)p0;
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    // router logits [n][NE]
    mdl_gemv(L.gate, d.xn, d.rl, MDL_NE, MDL_H, n, MDL_NE, 0);
    // top-TOPK selection per token
    for (int t = 0; t < n; ++t) {
        MOE_CK(baloon::kg::router_top10(d.rl + (size_t)t * MDL_NE, 1, MDL_NE, MDL_TOPK, d.idx + (size_t)t * MDL_TOPK, d.wt + (size_t)t * MDL_TOPK));
    }
    // routing replay (mode 1 records; mode 2 replays recorded ids with fresh weights)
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
    // routed experts: gate_up for top-TOPK experts, [n*TOPK][MI] bf16 swiglu activations
    MOE_CK(baloon::kg::f32_to_bf16_bulk(d.xn, d.xbf, (long long)n * MDL_H));
    MOE_CK(baloon::kg::expert_gate_up(L.gu, d.xbf, d.idx, d.eh, n, MDL_TOPK, MDL_MI, MDL_H, MDL_NE));
    // down projection of each selected expert
    for (int t = 0; t < n; ++t) {
        int32_t ids_h[MDL_TOPK];
        MOE_CK(cudaMemcpy(ids_h, d.idx + (size_t)t * MDL_TOPK, MDL_TOPK * 4, cudaMemcpyDeviceToHost));
        for (int kk = 0; kk < MDL_TOPK; ++kk) {
            const int e = ids_h[kk];
            MOE_CK(baloon::kg::f32_to_bf16_bulk(d.eh + ((size_t)t * MDL_TOPK + kk) * MDL_MI, d.ehbf, MDL_MI));
            MOE_CK(baloon::kg::bf16_gemv(d.ehbf, L.dn + (size_t)e * MDL_H * MDL_MI, d.ebuf + ((size_t)t * MDL_TOPK + kk) * MDL_H, MDL_MI, MDL_H));
        }
    }
    // shared expert (gate_proj + up_proj + swiglu + down_proj, scaled by scalar gate)
    for (int t = 0; t < n; ++t)
        MOE_CK(baloon::kg::shared_expert(d.xn + (size_t)t * MDL_H, MDL_H, MDL_MI, L.sg, L.su, L.sd, L.seg,
                                          d.sho + (size_t)t * MDL_H, d.se_scratch, d.se_bytes));
    // combine: x += weighted sum of expert outputs + shared expert output
    for (int t = 0; t < n; ++t)
        MOE_CK(baloon::kg::moe_combine(d.ebuf + (size_t)t * MDL_TOPK * MDL_H, d.wt + (size_t)t * MDL_TOPK,
                                        d.sho + (size_t)t * MDL_H, d.x + (size_t)t * MDL_H, MDL_H, MDL_TOPK, 1));
}

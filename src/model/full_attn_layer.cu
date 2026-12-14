// full_attn_layer.cu - the full-attention layer (layers 3, 7, ..., 39) of the hybrid model.
// Host launchers only: every device step is a ported kernel of src/kernels/gpu (kg::), no __global__ is defined here.
// model_attn_forward: declared in include/baloon/model_layers.hpp, called by generate_model.cu.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "baloon/model_layers.hpp"
#include "baloon/kg_kernels.hpp"

#define FAL_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// model_attn_forward — declared in include/baloon/model_layers.hpp, called by generate_model.cu for every
// full-attention layer (L.full == true). Reads d.xn (post-layernorm), accumulates result into d.x (residual).
void model_attn_forward(int l, int n, int p0) {
    const LW& L = g_L[l]; Dev& d = g_D[gpu_of(l)];
    // q_proj [NH * 2 * HD, H]: per head = query 256 | output gate 256
    mdl_gemv(L.q, d.xn, d.big, MDL_NH * 2 * MDL_HD, MDL_H, n, MDL_NH * 2 * MDL_HD, 0);
    // split query | gate: big -> qo (query), big2 (output gate)
    FAL_CK(baloon::kg::split_q_gate(d.big, d.qo, d.big2, n, MDL_NH, MDL_HD));
    // k_proj [NKV * HD, H]
    mdl_gemv(L.k, d.xn, d.kb, MDL_NKV * MDL_HD, MDL_H, n, MDL_NKV * MDL_HD, 0);
    // v_proj [NKV * HD, H]
    mdl_gemv(L.v, d.xn, d.vb, MDL_NKV * MDL_HD, MDL_H, n, MDL_NKV * MDL_HD, 0);
    // per-head RMSNorm for query and key heads ((1+w) folded into qn/kn at load)
    FAL_CK(baloon::kg::rms_norm_weighted(d.qo, L.qn, d.qo, n * MDL_NH, MDL_HD, MDL_EPS));
    FAL_CK(baloon::kg::rms_norm_weighted(d.kb, L.kn, d.kb, n * MDL_NKV, MDL_HD, MDL_EPS));
    // partial RoPE on first MDL_ROT dims; mrope positions are equal across all 3 sections for text
    {
        int32_t pos3[3 * MDL_NBM];
        for (int t = 0; t < n; ++t) pos3[3 * t] = pos3[3 * t + 1] = pos3[3 * t + 2] = p0 + t;
        FAL_CK(cudaMemcpy(d.pos, pos3, sizeof(int32_t) * 3 * n, cudaMemcpyHostToDevice));
    }
    FAL_CK(baloon::kg::native_rope_apply(d.qo, d.pos, n, MDL_NH, MDL_HD, MDL_ROT, MDL_ROPE_THETA));
    FAL_CK(baloon::kg::native_rope_apply(d.kb, d.pos, n, MDL_NKV, MDL_HD, MDL_ROT, MDL_ROPE_THETA));
    // append K and V to the per-layer cache ([position][NKV][HD])
    FAL_CK(cudaMemcpy(L.Kc + (size_t)p0 * MDL_NKV * MDL_HD, d.kb, (size_t)n * MDL_NKV * MDL_HD * 4, cudaMemcpyDeviceToDevice));
    FAL_CK(cudaMemcpy(L.Vc + (size_t)p0 * MDL_NKV * MDL_HD, d.vb, (size_t)n * MDL_NKV * MDL_HD * 4, cudaMemcpyDeviceToDevice));
    // causal GQA attention over all cached positions, scale 1/16, output multiplied by sigmoid(gate) inside gqa_attn
    FAL_CK(baloon::kg::gqa_attn(d.qo, d.big2, L.Kc, L.Vc, d.attn_o, n, p0, MDL_NH, MDL_NKV, MDL_HD, 0.0625f));
    // o_proj [H, NH * HD]: accumulate result into x (residual)
    mdl_gemv(L.o, d.attn_o, d.x, MDL_H, MDL_NH * MDL_HD, n, MDL_H, 1);
}

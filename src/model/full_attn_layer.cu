// full_attn_layer.cu - the full-attention layer (layers 3, 7, ..., 39) of the Qwen3.5-MoE hybrid checkpoint.
// Host launchers only: every device step is a ported kernel of src/kernels/gpu (baloon::kg), no __global__ is defined here.
// model_attn_forward is declared in include/baloon/model_layers.hpp and called by generate_model.cu for every layer with
// LW::full set. It reads g_D[gpu_of(l)].xn (input_layernorm output) and adds the attention output into g_D[gpu_of(l)].x.
// Every launch goes to the legacy default stream of the layer's device, so the steps run in issue order.
//
// Window of n <= MDL_NBM tokens at positions p0 .. p0+n-1:
//   q_proj  [NH*2*HD][H]: per head rows 0..HD-1 are the query, HD..2*HD-1 the output gate; split_q_gate -> d.qo, d.big2
//   k_proj, v_proj [NKV*HD][H] -> d.kb, d.vb
//   per-head RMSNorm with (1 + w) of q_norm (NH heads) and k_norm (NKV heads), written out of place (rms_norm_weighted
//   has __restrict__ on x and y)
//   rope_neox_kernel on the first MDL_ROT = 64 of 256 dims, theta 1e7, one position p0+t per token (text: the three
//   M-RoPE sections carry equal position values, so one scalar suffices)
//   f32 K/V cache append: L.Kc[p0..p0+n-1][NKV][HD], L.Vc[p0..p0+n-1][NKV][HD]
//   gqa_attn: 16 query heads over 2 KV heads (8 per KV head), head_dim 256, scale 1/16, softmax over all cached
//   positions 0..p0+t, multiplied by sigmoid(gate)
//   o_proj [H][NH*HD] via bf16_gemv_warp_kernel, accumulated (accum=1) into d.x (residual)
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "baloon/kg_kernels.hpp"
#include "baloon/model_layers.hpp"

namespace {

constexpr int kQRaw = MDL_NH * 2 * MDL_HD;  // 8192: q_proj output rows
constexpr int kQ    = MDL_NH * MDL_HD;      // 4096: query / gate / attn-output width per token
constexpr int kKV   = MDL_NKV * MDL_HD;     // 512:  k_proj / v_proj / KV-cache row width

// Per-device scratch of this part: the out-of-place buffers for RMSNorm and the RoPE cos/sin table.
// Indexed by CUDA device id; allocated on the first call for that device.
struct AttnScratch {
    float* qn = nullptr;  // normed query    [NBM][NH][HD]
    float* kn = nullptr;  // normed key      [NBM][NKV][HD]
    float* rope = nullptr; // cos/sin table  [cap][ROT/2][cos,sin]
    int rope_cap = 0;
};
AttnScratch g_as[MDL_MAX_GPUS];  // one entry per possible CUDA device id

// Ensures qn, kn and the RoPE table are allocated on the current device and cover n_pos positions.
void ensure_scratch(Dev& d, int n_pos) {
    if (d.id < 0 || d.id >= MDL_MAX_GPUS)
        throw std::runtime_error("full_attn_layer: device id " + std::to_string(d.id) + " out of range");
    AttnScratch& s = g_as[d.id];
    if (!s.qn) mdl_dalloc(s.qn, (size_t)MDL_NBM * kQ);
    if (!s.kn) mdl_dalloc(s.kn, (size_t)MDL_NBM * kKV);
    if (n_pos > s.rope_cap) {
        // Build a table that covers all g_maxctx positions so it is never rebuilt during a sequence.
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

// Called by generate_model.cu for every layer l where g_L[l].full is true (layers 3, 7, 11, ..., 39).
void model_attn_forward(int l, int n, int p0) {
    namespace kg = baloon::kg;
    if (l < 0 || l >= MDL_NL || !g_L[l].full)
        throw std::runtime_error("model_attn_forward: layer " + std::to_string(l) + " is not full-attention");
    if (n < 1 || n > MDL_NBM || p0 < 0 || p0 + n > g_maxctx)
        throw std::runtime_error("model_attn_forward: window p0=" + std::to_string(p0) + " n=" + std::to_string(n) + " outside KV cache");

    const LW& L = g_L[l];
    Dev& d = g_D[gpu_of(l)];
    MDL_CK(cudaSetDevice(d.id));
    ensure_scratch(d, p0 + n);
    AttnScratch& s = g_as[d.id];

    // q_proj [NH*2*HD][H]: bf16_gemv_warp_kernel row-by-row via mdl_gemv, output written to d.big [n][NH*2*HD]
    mdl_gemv(L.q, d.xn, d.big, kQRaw, MDL_H, n, kQRaw, 0);

    // split each head's 512 raw rows into query 256 (d.qo) | output gate 256 (d.big2)
    MDL_CK(kg::split_q_gate(d.big, d.qo, d.big2, n, MDL_NH, MDL_HD));

    // k_proj and v_proj: 2 KV heads x 256 each, output to d.kb, d.vb
    mdl_gemv(L.k, d.xn, d.kb, kKV, MDL_H, n, kKV, 0);
    mdl_gemv(L.v, d.xn, d.vb, kKV, MDL_H, n, kKV, 0);

    // per-head RMSNorm with (1 + w) already folded: 16 query heads and 2 key heads, head_dim 256
    // rms_norm_weighted_kernel uses __restrict__ on x and y, so the output goes to separate buffers s.qn / s.kn
    MDL_CK(kg::rms_norm_weighted(d.qo, L.qn, s.qn, n * MDL_NH,  MDL_HD, MDL_EPS));
    MDL_CK(kg::rms_norm_weighted(d.kb, L.kn, s.kn, n * MDL_NKV, MDL_HD, MDL_EPS));

    // rope_neox_kernel on the first 64 of 256 dims, theta 1e7; one position p0+t per token (text: 3 mrope sections
    // carry the same scalar position, so a single int32 per token is equivalent to a 3-vector of equal values)
    int32_t pos_h[MDL_NBM];
    for (int t = 0; t < n; ++t) pos_h[t] = p0 + t;
    MDL_CK(cudaMemcpy(d.pos, pos_h, sizeof(int32_t) * (size_t)n, cudaMemcpyHostToDevice));
    MDL_CK(kg::rope_neox_apply(s.qn, s.rope, d.pos, n, MDL_NH,  MDL_HD, MDL_ROT));
    MDL_CK(kg::rope_neox_apply(s.kn, s.rope, d.pos, n, MDL_NKV, MDL_HD, MDL_ROT));

    // append the normed, rotated K and V to the f32 cache at positions p0 .. p0+n-1
    const size_t kv_row = (size_t)kKV * sizeof(float);
    MDL_CK(cudaMemcpy(L.Kc + (size_t)p0 * kKV, s.kn, (size_t)n * kv_row, cudaMemcpyDeviceToDevice));
    MDL_CK(cudaMemcpy(L.Vc + (size_t)p0 * kKV, d.vb, (size_t)n * kv_row, cudaMemcpyDeviceToDevice));

    // gqa_attn_kernel: for each token t and query head h, softmax(q[t][h] . K[0..p0+t][kvh] * 1/16) V[..][kvh]
    // times sigmoid(gate[t][h]); 8 query heads per KV head (16 / 2)
    MDL_CK(kg::gqa_attn(s.qn, d.big2, L.Kc, L.Vc, d.attn_o, n, p0, MDL_NH, MDL_NKV, MDL_HD, MDL_ATTN_SCALE));

    // o_proj [H][NH*HD] via bf16_gemv_warp_kernel, accumulated into the residual stream x
    mdl_gemv(L.o, d.attn_o, d.x, MDL_H, kQ, n, MDL_H, 1);
}

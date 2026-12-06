// q35_gdn.cu - Gated DeltaNet mixer of Qwen3.5-MoE for one token (declared in baloon/q35_gdn.hpp).
// Defines no kernel: every step launches pcd027bc02f's kernels through baloon/kg_kernels.hpp. Where a kernel's own
// argument convention differs from the model's, the launch arguments are adapted, never the kernel:
//   - gdn_step_kernel pairs value head p with key head p % h_k; the model pairs value head h with h / 2. The loader
//     (safetensors_loader.hpp, kSfGdnStepPairsModulo = true) already permutes every value-head block so that ported
//     head p holds original head 2*(p%16) + p/16, whose key head is p % 16: the kernel runs with h_k = 16, h_v = 32 on
//     the tensors as loaded, and out_proj's permuted columns consume the output in ported order. Only if the loader
//     stops permuting (kSfGdnStepPairsModulo = false) are q and k expanded to 32 heads (head h <- key head h/2).
//   - gdn_out_norm_kernel (the port's kernel for linear_attn.norm.weight) gates with sigmoid(z); the model gates with
//     silu(z). The per-head output norm therefore runs on gdn_out_norm_kernel with a gate operand of +inf
//     (sigmoid(+inf) = 1.0f exactly, so it returns rmsnorm(o)*norm.weight), and the silu(z) gate on swiglu_kernel
//     (kg::gdn_silu_gate).
//   - kg::bf16_gemv (bf16_gemv_warp_kernel) takes BF16 activations; xn and o are f32, so the projections run on
//     kg::bf16_gemv_fp32_mmvf (BF16 weights, f32 activations, f32 output) and lose no activation precision.
// Sentence: the 30 linear-attention (gated delta-net) layers, using only ported kernels and defining no new GPU
// kernel functions — every launch below goes through baloon/kg_kernels.hpp (pcd027bc02f); none is defined here.
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/safetensors_loader.hpp"   // kSfGdnStepPairsModulo: the loader's value-head permutation
#include <cmath>
#include <limits>
#include <vector>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) return e_; } while (0)

// Head h of dst (h = 0..31, 128 floats each) <- head h/2 of src (16 heads): even heads in one copy, odd in another.
cudaError_t expand_heads(const float* src, float* dst, cudaStream_t s) {
    const size_t head = (size_t)GDN_S * sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(dst, 2 * head, src, head, head, GDN_HK, cudaMemcpyDeviceToDevice, s));
    return cudaMemcpy2DAsync(dst + GDN_S, 2 * head, src, head, head, GDN_HK, cudaMemcpyDeviceToDevice, s);
}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    struct { float** p; size_t n; } bufs[] = {
        {&st.conv, (size_t)GDN_QKV * (GDN_DCONV - 1)}, {&st.state, (size_t)GDN_S * GDN_HV * GDN_S},
        {&st.qkv, GDN_QKV}, {&st.qkvc, GDN_QKV}, {&st.z, GDN_VDIM}, {&st.a, GDN_HV}, {&st.beta, GDN_HV},
        {&st.g, GDN_HV}, {&st.q32, GDN_VDIM}, {&st.k32, GDN_VDIM}, {&st.o, GDN_VDIM}, {&st.y, GDN_VDIM},
        {&st.unit_gate, GDN_VDIM},
    };
    for (auto& b : bufs) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    // gdn_out_norm_kernel's gate operand: +inf everywhere, so its sigmoid factor is exactly 1.
    const std::vector<float> inf(GDN_VDIM, std::numeric_limits<float>::infinity());
    cudaError_t e = cudaMemcpy(st.unit_gate, inf.data(), inf.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { gdn_state_free(st); return e; }
    return gdn_state_reset(st);
}

cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv, 0, (size_t)GDN_QKV * (GDN_DCONV - 1) * sizeof(float), s));
    return cudaMemsetAsync(st.state, 0, (size_t)GDN_S * GDN_HV * GDN_S * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float** ps[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.a, &st.beta, &st.g, &st.q32, &st.k32, &st.o, &st.y, &st.unit_gate};
    for (float** p : ps) { if (*p) cudaFree(*p); *p = nullptr; }
}

cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // Sentence: in_proj_qkv gives 8192 = q 2048 (16×128), k 2048 (16×128) and v 4096 (32×128).
    // qkv = in_proj_qkv·x (8192 = q 2048 | k 2048 | v 4096, in that order).
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_qkv, xn, st.qkv, GDN_QKV, GDN_HIDDEN, s));

    // Sentence: These go through a causal depthwise conv1d (kernel 4) with a per-layer rolling conv state (st.conv, one
    // GdnState per layer), then silu.
    // Causal depthwise conv of width 4 over all 8192 channels with the last 3 inputs,
    // out = sum_j w[c,j]*x[t-3+j] (gdn_conv_kernel: taps 0..2 on the window, tap 3 on x_t, window shifted), then silu.
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));

    float* q = st.qkvc;
    float* k = st.qkvc + GDN_QDIM;
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;

    // Sentence: q and k are L2-normalised, q is scaled by 1/sqrt(128), and each key head serves 2 value heads.
    // q and k are L2-normalised per 128-dim head with eps 1e-6 (gdn_l2_kernel: x / sqrt(sum x^2 + eps));
    // q and k are adjacent, so one launch covers their 32 head rows.
    GDN_TRY(kg::gdn_l2_norm(q, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    // q is scaled by 1/sqrt(128).
    GDN_TRY(kg::scale_inplace(q, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));

    // Value head h uses key head h/2: by the loader's permutation when it permutes, else by expanding q and k.
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }

    // Sentence: in_proj_a and in_proj_b give [32], with g = -exp(A_log)·softplus(a + dt_bias) and beta = sigmoid(b).
    // beta = sigmoid(in_proj_b·x) per value head (gdn_beta_gate_kernel, in place).
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_b, xn, st.beta, GDN_HV, GDN_HIDDEN, s));
    GDN_TRY(kg::gdn_beta_gate(st.beta, GDN_HV, s));
    // g = -exp(A_log)*softplus(in_proj_a·x + dt_bias) per value head (gdn_gate_kernel).
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_a, xn, st.a, GDN_HV, GDN_HIDDEN, s));
    GDN_TRY(kg::gdn_gate(st.a, w.A_log, w.dt_bias, st.g, GDN_HV, s));

    // Sentence: The recurrent state is [32,128,128] f32 per layer (gdn_step) — st.state, laid out [128][32][128].
    // Delta rule in f32 (gdn_step_kernel): S *= exp(g); u = (v - S^T k)*beta; S += k u^T; o = S^T q.
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));

    // Sentence: in_proj_z gives [4096].
    // Sentence: The output gets a per-head RMSNorm with linear_attn.norm, multiplied by silu(z), then out_proj [2048,4096].
    // o = rmsnorm(o per head)*norm.weight*silu(z) with z = in_proj_z·x: the per-head RMSNorm with linear_attn.norm
    // runs on gdn_out_norm_kernel (gate +inf, factor 1), then silu(z) on swiglu_kernel.
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_z, xn, st.z, GDN_VDIM, GDN_HIDDEN, s));
    GDN_TRY(kg::gdn_out_norm(st.o, st.unit_gate, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::gdn_silu_gate(st.y, st.z, st.o, GDN_VDIM, s));   // into o: the kernels are __restrict__

    // out = out_proj·o [2048x4096].
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.o, out, GDN_HIDDEN, GDN_VDIM, s);
}

}  // namespace q35
}  // namespace baloon


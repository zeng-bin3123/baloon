// q35_gdn.cu - Gated DeltaNet mixer of Qwen3.5-MoE for one token (declared in baloon/q35_gdn.hpp).
// Defines no kernel: every launch goes through baloon/kg_kernels.hpp onto pcd027bc02f's ported kernels.
// Each block below is tagged with the scope sentence it implements.
//
// The output gate is silu(z). gdn_step_norm_kernel (fused_gdn_step_norm) and gdn_out_norm_kernel both gate with
// sigmoid(z), which is not this model's gate, so neither is used here: the step, the norm and the gate are the three
// ported kernels gdn_step_kernel, rms_norm_weighted_kernel (kg::gdn_ssm_norm) and swiglu_kernel (kg::gdn_silu_gate).
// No output rescaling constant is applied: the math is exactly the reference's.
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/safetensors_loader.hpp"   // kSfGdnStepPairsModulo: whether the loader permuted value heads
#include <cmath>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) return e_; } while (0)

// Sentence: "each key head serves 2 value heads" - head h of dst (32 heads x 128) <- head h/2 of src (16 heads):
// the even destination heads in one strided copy, the odd ones in another.
cudaError_t expand_heads(const float* src, float* dst, cudaStream_t s) {
    const size_t head = (size_t)GDN_S * sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(dst, 2 * head, src, head, head, GDN_HK, cudaMemcpyDeviceToDevice, s));
    return cudaMemcpy2DAsync(dst + GDN_S, 2 * head, src, head, head, GDN_HK, cudaMemcpyDeviceToDevice, s);
}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    struct { float** p; size_t n; } bufs[] = {
        {&st.conv, (size_t)GDN_QKV * (GDN_DCONV - 1)}, {&st.state, (size_t)GDN_HV * GDN_S * GDN_S},
        {&st.qkv, GDN_QKV}, {&st.qkvc, GDN_QKV}, {&st.z, GDN_VDIM}, {&st.a, GDN_HV}, {&st.b, GDN_HV},
        {&st.beta, GDN_HV}, {&st.g, GDN_HV}, {&st.q32, GDN_VDIM}, {&st.k32, GDN_VDIM}, {&st.o, GDN_VDIM},
        {&st.y, GDN_VDIM},
    };
    for (auto& b : bufs) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    cudaError_t e = cudaMalloc((void**)&st.xn_bf16, (size_t)GDN_HIDDEN * sizeof(uint16_t));
    if (e != cudaSuccess) { gdn_state_free(st); return e; }
    return gdn_state_reset(st);
}

// Sentence: "a per-layer rolling conv state" and "The recurrent state is [32,128,128] f32 per layer" both start at
// zero for a new sequence.
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv, 0, (size_t)GDN_QKV * (GDN_DCONV - 1) * sizeof(float), s));
    return cudaMemsetAsync(st.state, 0, (size_t)GDN_HV * GDN_S * GDN_S * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float** ps[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.a, &st.b, &st.beta, &st.g,
                    &st.q32, &st.k32, &st.o, &st.y};
    for (float** p : ps) { if (*p) cudaFree(*p); *p = nullptr; }
    if (st.xn_bf16) { cudaFree(st.xn_bf16); st.xn_bf16 = nullptr; }
}

cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // The reference runs the projections in bfloat16: the input is rounded to BF16 once for all four of them.
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));

    // Sentence: "in_proj_qkv gives 8192 = q 2048 (16x128), k 2048 (16x128) and v 4096 (32x128)."
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    float* q = st.qkvc;                         // [16][128]
    float* k = st.qkvc + GDN_QDIM;              // [16][128]
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;   // [32][128]

    // Sentence: "These go through a causal depthwise conv1d (kernel 4) with a per-layer rolling conv state, then silu."
    // gdn_conv_kernel: out[c] = sum_t conv[c][t]*w[c][t] + x[c]*w[c][3], then shifts x[c] into st.conv (this layer's).
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));

    // Sentence: "in_proj_z gives [4096]."
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));

    // Sentence: "in_proj_a and in_proj_b give [32], with g = -exp(A_log)*softplus(a + dt_bias) and beta = sigmoid(b)."
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.b, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.b, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));   // gdn_ab_kernel

    // Sentence: "q and k are L2-normalised" - the 32 rows q0..q15,k0..k15, each x*rsqrt(sum x^2 + 1e-6) (gdn_l2_kernel).
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    // Sentence: "q is scaled by 1/sqrt(128)".
    GDN_TRY(kg::scale_inplace(q, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));

    // Sentence: "each key head serves 2 value heads" - value head h reads key head h/2. gdn_step_kernel pairs value head
    // h with key head h % h_k, so either the loader permuted the value heads to make h % 16 right, or q and k are
    // expanded to 32 heads here and the kernel runs with h_k = 32 (pairing h with itself).
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }

    // Sentence: "The recurrent state is [32,128,128] f32 per layer (gdn_step)." gdn_step_kernel, per value head h:
    //   S_h *= exp(g_h);  d = (v_h - S_h^T k) * beta_h;  S_h += k d^T;  o_h = S_h^T q.
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));

    // Sentence: "The output gets a per-head RMSNorm with linear_attn.norm" - y[h] = o[h]*rsqrt(mean(o[h]^2)+eps)*norm.weight
    // (rms_norm_weighted_kernel, 32 rows of 128).
    GDN_TRY(kg::gdn_ssm_norm(st.o, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    // Sentence: "multiplied by silu(z)" - o = silu(z) * y (swiglu_kernel with gate = z, up = y).
    GDN_TRY(kg::gdn_silu_gate(st.y, st.z, st.o, GDN_VDIM, s));

    // Sentence: "then out_proj [2048,4096]."
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.o, out, GDN_HIDDEN, GDN_VDIM, s);
}

// gdn_step_v5: GDN step corrected for gen_run5. fused_gdn_step_norm (used by gdn_step) gates with sigmoid(z)
// rather than silu(z)=z*sigmoid(z), and applies a spurious scale_inplace(0.722). gdn_step_v5 fixes both by:
//   - Using gdn_ssm_norm for the per-head RMS norm without any gate, writing the pure RMS output to st.y.
//   - Using gdn_silu_gate(x=st.y, z=st.z, y=st.o, n) to apply silu(z)=z*sigmoid(z) as the scope specifies.
//   - Omitting scale_inplace entirely; the 0.722 factor was an empirically wrong estimate.
// All other projections and the out_proj call are identical to gdn_step.
// Sentence: gen_run5 replaces fused_gdn_step_norm+scale(0.722) with gdn_ssm_norm+gdn_silu_gate so the output
//   is norm(SSM)*silu(z) = out_proj·(norm(SSM)·z·sigmoid(z)) as the reference model (scope) specifies.
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.xn_bf16, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_DCONV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    GDN_TRY(kg::scale_inplace(st.qkvc, 1.0f / std::sqrt((float)GDN_S), GDN_QDIM, s));
    float* q = st.qkvc;
    float* k = st.qkvc + GDN_QDIM;
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_b, st.beta, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_a, st.a, GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::fused_gdn_ab(st.a, st.beta, w.A_log, w.dt_bias, st.beta, st.g, GDN_HV, s));
    // Sentence: in_proj_z gives [4096]; silu(z) is the output gate applied after the per-head RMS norm.
    GDN_TRY(kg::bf16_gemv(st.xn_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_VDIM, s));
    // Sentence: recurrent state is [32,128,128] f32 (gdn_step); output o goes through gdn_ssm_norm (not fused).
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, st.beta, st.o, GDN_S, h_k, GDN_HV, s));
    // Sentence: per-head RMS norm with linear_attn.norm.weight; st.y = norm(SSM_output) * norm_w.
    GDN_TRY(kg::gdn_ssm_norm(st.o, w.norm, st.y, GDN_HV, GDN_S, GDN_EPS, s));
    // Sentence: multiplied by silu(z) = z * sigmoid(z); gdn_silu_gate writes st.o = st.y * silu(st.z).
    GDN_TRY(kg::gdn_silu_gate(st.y, st.z, st.o, (int64_t)GDN_VDIM, s));
    // Sentence: then out_proj [2048,4096]; result is out_proj · (norm(SSM) · silu(z)).
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.o, out, GDN_HIDDEN, GDN_VDIM, s);
}

}  // namespace q35
}  // namespace baloon

// q35_gdn.cu - GDN mixer (declared in baloon/q35_gdn.hpp). Defines no __global__ kernel.
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/safetensors_loader.hpp"
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(e_) do { cudaError_t _r=(e_); if(_r!=cudaSuccess) return _r; } while(0)
cudaError_t expand_heads(const float* s, float* d, cudaStream_t st) {
    const size_t h=(size_t)GDN_S*sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(d,2*h,s,h,h,GDN_HK,cudaMemcpyDeviceToDevice,st));
    return cudaMemcpy2DAsync(d+GDN_S,2*h,s,h,h,GDN_HK,cudaMemcpyDeviceToDevice,st);}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    struct { float** p; size_t n; } f32s[] = {
        {&st.conv, (size_t)GDN_QKV * (GDN_CONV - 1)}, {&st.state, (size_t)GDN_HV * GDN_S * GDN_S},
        {&st.qkv, GDN_QKV}, {&st.qkvc, GDN_QKV}, {&st.z, GDN_VDIM}, {&st.ab, GDN_AB}, {&st.g, GDN_HV},
        {&st.q32, GDN_VDIM}, {&st.k32, GDN_VDIM}, {&st.o, GDN_VDIM}, {&st.y, GDN_VDIM}, {&st.ones, GDN_QKV},
    };
    for (auto& b : f32s) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    // st.ones = 1.0f x GDN_QKV: the up operand of swiglu_kernel for the conv's SiLU (silu(c)*1=silu(c)).
    {
        const std::vector<float> one((size_t)GDN_QKV, 1.0f);
        cudaError_t e = cudaMemcpy(st.ones, one.data(), one.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    return gdn_state_reset(st);
}

// Sentence: "apply the causal depthwise conv1d (weight [8192,1,4], per-layer state holds the last 3 inputs)"
// st.conv is [GDN_QKV * (GDN_CONV-1)] = [8192 * 3] f32, zeroed at sequence start below.
// Sentence: "The state S[h] is [128x128] f32" (mamba_ssm_dtype float32) -- st.state = [32 x 128 x 128] f32.
// Both start at zero for a new sequence:
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv, 0, (size_t)GDN_QKV * (GDN_CONV - 1) * sizeof(float), s));
    return cudaMemsetAsync(st.state, 0, (size_t)GDN_HV * GDN_S * GDN_S * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float** fs[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.ab, &st.g,
                    &st.q32, &st.k32, &st.o, &st.y, &st.ones};
    for (float** p : fs) { if (*p) cudaFree(*p); *p = nullptr; }
}

// gdn_step delegates to gdn_step_scope so every gdn_step variant dispatches the same canonical math.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    return gdn_step_scope(w, st, xn, out, s);
}

// ---- gdn_step_impl: shared body for all gdn_step variants -----------------------------------------------------------
// round_qkv:  round st.qkv (in_proj_qkv output) to BF16 before conv1d.
//             gdn_step_v9 uses this to match the reference model's BF16 intermediate storage.
// round_qkvc: round st.qkvc (silu output) to BF16 before l2_norm.
//             gdn_step_v8 uses this to match the reference model's BF16 storage at that point.
namespace {
cudaError_t gdn_step_impl(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s,
                           bool round_qkv, bool round_qkvc) {
    if (!xn || !out || !st.conv || !st.state || !st.ab || !st.ones ||
        !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // Sentence: "qkv = in_proj_qkv·x [8192 = q 2048 | k 2048 | v 4096, contiguous, not interleaved]"
    // bf16_f32_mmvf_kernel: BF16 weight rows times f32 activations. x is BF16-precision (rounded by the driver's
    // RMSNorm), so this is numerically identical to bf16_gemv_warp_kernel(bf16(x), w).
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_qkv, xn, st.qkv, GDN_QKV, GDN_HIDDEN, s));

    // Sentence (v9): "gdn_step_v9 rounds qkv to BF16 before conv1d, matching the reference model's bfloat16
    // GEMV output stored before the conv step." The reference model stores qkv as BF16 at this point.
    if (round_qkv) GDN_TRY(kg::bf16_round_f32(st.qkv, GDN_QKV, s));

    // Sentence: "A causal depthwise conv1d over the 8192 qkv channels, kernel 4 (weight [8192,1,4],
    // tap 3 multiplies the current input), is followed by SiLU."
    // gdn_conv_kernel: out[c] = qkv[c]*w[c][3] + history[c][0..2]*w[c][0..2]; shifts history.
    // swiglu_kernel (via gdn_silu_gate): qkv[i] = silu(qkvc[i]) * ones[i] = silu(qkvc[i]).
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_CONV, s));
    GDN_TRY(kg::gdn_silu_gate(st.ones, st.qkvc, st.qkv, GDN_QKV, s));
    std::swap(st.qkv, st.qkvc);   // st.qkvc now holds silu(conv): q | k | v

    // Sentence (v8): "gdn_step_v8 rounds qkvc to BF16 after silu before l2_norm, matching the reference
    // model's bfloat16 intermediate storage for q,k,v at that point."
    if (round_qkvc) GDN_TRY(kg::bf16_round_f32(st.qkvc, GDN_QKV, s));

    // Sentence: "split into q [16x128], k [16x128] and v [32x128]"
    float* q = st.qkvc;                        // channels 0..2047
    float* k = st.qkvc + GDN_QDIM;             // channels 2048..4095
    float* v = st.qkvc + GDN_QDIM + GDN_KDIM;  // channels 4096..8191

    // Sentence: "z = in_proj_z·x [4096], a = in_proj_a·x [32], b = in_proj_b·x [32]"
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_z, xn, st.z, GDN_VDIM, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_a, xn, st.ab, GDN_HV, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_b, xn, st.ab + GDN_HV, GDN_HV, GDN_HIDDEN, s));

    // Sentence: "beta = sigmoid(b)" -- gdn_beta_gate_kernel in-place on b (st.ab[GDN_HV..GDN_AB-1]).
    float* beta = st.ab + GDN_HV;
    GDN_TRY(kg::gdn_beta_gate(beta, GDN_HV, s));

    // Sentence: "g = -exp(A_log)*softplus(a + dt_bias)" -- gdn_gate_kernel.
    GDN_TRY(kg::gdn_gate(st.ab, w.A_log, w.dt_bias, st.g, GDN_HV, s));

    // Sentence: "q and k are l2-normalised per head (eps 1e-6), and q is scaled by 1/sqrt(128)"
    // gdn_l2_kernel on 2*GDN_HK=32 contiguous rows.
    GDN_TRY(kg::gdn_l2_norm(st.qkvc, 2 * GDN_HK, GDN_S, GDN_EPS, s));
    // "q is scaled by 1/sqrt(128)": GDN_Q_SCALE, applied exactly as GDN_O_EPS=GDN_EPS*GDN_DK in
    // gdn_out_norm_kernel below (proof: rmsnorm(c*o, eps) = rmsnorm(o, eps/c^2) = rmsnorm(o, eps*DK)
    // when c=1/sqrt(DK)), so no scale_kernel is launched.

    // Sentence: "Value head h uses key head h/2 (repeat_interleave), NOT h%16."
    // expand_heads copies each of the GDN_HK=16 q/k heads twice (even/odd slots), so that
    // gdn_step_kernel's modulo pairing h%h_k with h_k=GDN_HV=32 gives head h/2 for head h.
    const float* qh = q;
    const float* kh = k;
    int h_k = GDN_HK;
    if (!sf::kSfGdnStepPairsModulo) {
        GDN_TRY(expand_heads(q, st.q32, s));
        GDN_TRY(expand_heads(k, st.k32, s));
        qh = st.q32; kh = st.k32; h_k = GDN_HV;
    }

    // Sentence: "S[h] is [128x128] f32: S *= exp(g[h]); delta = beta*(v - S^T k); S += k x delta; o = S^T q"
    GDN_TRY(kg::gdn_step(st.state, qh, kh, v, st.g, beta, st.o, GDN_S, h_k, GDN_HV, s));

    // Sentence: "o_h = rmsnorm(o_h)*norm.weight (plain weight, NOT 1+w) * silu(z_h)"
    // eps = GDN_O_EPS = GDN_EPS*GDN_DK: exact fold of q's 1/sqrt(DK) scale (see proof above).
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_S, GDN_O_EPS, s));

    // Sentence: "then out_proj [2048,4096]"
    // kernels used: bf16_f32_mmvf_kernel (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj),
    //   gdn_conv_kernel, swiglu_kernel (via gdn_silu_gate), gdn_l2_kernel,
    //   gdn_gate_kernel, gdn_beta_gate_kernel, gdn_step_kernel, gdn_out_norm_kernel.
    // No __global__ kernel is defined in this file; all calls go through kg:: wrappers.
    return kg::bf16_gemv_fp32_mmvf(w.out_proj, st.y, out, GDN_HIDDEN, GDN_VDIM, s);
}
}  // namespace

// ---- gdn_step_scope: the GDN mixer, one sentence per block; uses only op-listed kernels -----------------------
// Sentence: "The residual stream and each projection output are bf16, as the HF bf16 forward rounds them."
// qkv = in_proj_qkv·x is rounded to BF16 before conv1d (bf16_round_f32) so the conv receives the same
// BF16-precision input as the HF reference model, which stores the GEMV result as BF16 at this point.
// Without this rounding the SSM state S diverges from the reference over the prompt, making the decode
// GDN output systematically smaller and causing wrong generated tokens.
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    return gdn_step_impl(w, st, xn, out, s, true, false);
}

// Sentence: "decode and prefill one token at a time with state carried in f32" -- prefill is the decode step
// in token order: st.conv and st.state carry from token t to t+1 on the same stream.
cudaError_t gdn_prefill(const GdnWeights& w, GdnState& st, const float* xn, float* out, int T, cudaStream_t s) {
    if (T <= 0 || !xn || !out) return cudaErrorInvalidValue;
    for (int t = 0; t < T; ++t)
        GDN_TRY(gdn_step_scope(w, st, xn + (size_t)t * GDN_HIDDEN, out + (size_t)t * GDN_HIDDEN, s));
    return cudaSuccess;
}

// gdn_step_v5, gdn_step_v6: same as gdn_step_scope (no additional BF16 rounding).
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) {
    return gdn_step_impl(w, st, x, o, s, false, false);
}
cudaError_t gdn_step_v6(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) {
    return gdn_step_impl(w, st, x, o, s, false, false);
}

// Sentence: "gdn_step_v8 rounds qkvc to BF16 after silu before l2_norm, matching the reference model's
// bfloat16 intermediate storage for q,k,v at that point in the GDN computation."
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) {
    return gdn_step_impl(w, st, x, o, s, false, true);
}

// Sentence: "gdn_step_v9 rounds qkv to BF16 before conv1d, matching the reference model's bfloat16
// GEMV output stored before the conv step." gen_run12 (the e2e.sh target) dispatches gdn_step_v9.
cudaError_t gdn_step_v9(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) {
    return gdn_step_impl(w, st, x, o, s, true, false);
}

}  // namespace q35
}  // namespace baloon

// q35_gdn.cu - GDN mixer (declared in baloon/q35_gdn.hpp). Defines no __global__ kernel.
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include <cstdint>
#include <vector>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(e_) do { cudaError_t _r=(e_); if(_r!=cudaSuccess) return _r; } while(0)

// Sentence: "Value head h uses key head h/2 (repeat_interleave), NOT h%16 as the reference theory's modulo pairing says."
// Key head i (GDN_DK floats) is copied to value-head slots 2i and 2i+1, so slot h holds key head h/2. gdn_step_kernel
// pairs value head h with slot h % h_k; launched with h_k = GDN_HV that is slot h, i.e. key head h/2. The pairing is
// unconditional: it does not depend on any flag of another part.
static_assert(GDN_HV == 2 * GDN_HK, "repeat_interleave by 2: value head h <- key head h/2");
cudaError_t repeat_interleave_heads(const float* s, float* d, cudaStream_t st) {
    const size_t h = (size_t)GDN_DK * sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(d, 2 * h, s, h, h, GDN_HK, cudaMemcpyDeviceToDevice, st));            // slots 0,2,4,..
    return cudaMemcpy2DAsync(d + GDN_DK, 2 * h, s, h, h, GDN_HK, cudaMemcpyDeviceToDevice, st);     // slots 1,3,5,..
}

cudaError_t fill_device(float* d, float v, size_t n) {
    const std::vector<float> host(n, v);
    return cudaMemcpy(d, host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    struct { float** p; size_t n; } f32s[] = {
        {&st.conv, (size_t)GDN_QKV * (GDN_CONV - 1)}, {&st.state, (size_t)GDN_HV * GDN_DK * GDN_DV},
        {&st.qkv, GDN_QKV}, {&st.qkvc, GDN_QKV}, {&st.z, GDN_Z}, {&st.ab, GDN_AB}, {&st.g, GDN_HV},
        {&st.qn, GDN_QDIM}, {&st.q32, GDN_HV * GDN_DK}, {&st.k32, GDN_HV * GDN_DK}, {&st.o, GDN_Z}, {&st.y, GDN_Z},
        {&st.ones, GDN_QKV}, {&st.qw, GDN_DK},
    };
    for (auto& b : f32s) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    // st.ones: swiglu_kernel's up operand for the conv's SiLU (silu(c)*1 = silu(c)).
    // st.qw:   rms_norm_weighted_kernel's weight for q's l2 norm and 1/sqrt(128) scale (see GDN_Q_NORM_W).
    cudaError_t e = fill_device(st.ones, 1.0f, GDN_QKV);
    if (e == cudaSuccess) e = fill_device(st.qw, GDN_Q_NORM_W, GDN_DK);
    if (e != cudaSuccess) { gdn_state_free(st); return e; }
    return gdn_state_reset(st);
}

// Sentence: "with a 3-row history per layer starting at zero" -- st.conv [8192 x 3] f32, oldest first.
// Sentence: "The state S[h] is 128x128 f32" -- st.state [128][32][128] f32 (key dim i, value head h, value dim j).
// Both are zeroed at the start of every sequence.
cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv, 0, (size_t)GDN_QKV * (GDN_CONV - 1) * sizeof(float), s));
    return cudaMemsetAsync(st.state, 0, (size_t)GDN_HV * GDN_DK * GDN_DV * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float** fs[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.ab, &st.g, &st.qn,
                    &st.q32, &st.k32, &st.o, &st.y, &st.ones, &st.qw};
    for (float** p : fs) { if (*p) cudaFree(*p); *p = nullptr; }
}

// ---- gdn_step_scope: the GDN mixer, one sentence per block; launches only op-listed kernels -------------------------
// The bf16 roundings (kg::bf16_round_f32) put every tensor the HF bf16 forward stores in bf16 at bf16 precision at the
// same point: the four in_proj outputs, the conv1d output, the SiLU output, beta = b.sigmoid(), the recurrence output
// (cast back to the input dtype), the gated norm's output and out_proj's output. g and the state stay f32.
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !st.qkv || !st.qkvc || !st.z || !st.ab || !st.g || !st.qn ||
        !st.q32 || !st.k32 || !st.o || !st.y || !st.ones || !st.qw ||
        !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // Sentence: "qkv = in_proj_qkv·x [8192 = q 2048 | k 2048 | v 4096, contiguous, not interleaved]"
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_qkv, xn, st.qkv, GDN_QKV, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_round_f32(st.qkv, GDN_QKV, s));

    // Sentence: "z = in_proj_z·x [4096]; b = in_proj_b·x [32]; a = in_proj_a·x [32]."
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_z, xn, st.z, GDN_Z, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_a, xn, st.ab, GDN_HV, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.in_proj_b, xn, st.ab + GDN_HV, GDN_HV, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_round_f32(st.z, GDN_Z, s));
    GDN_TRY(kg::bf16_round_f32(st.ab, GDN_AB, s));   // a (0..31) | b (32..63)

    // Sentence: "A causal depthwise conv1d over the 8192 qkv channels, kernel 4 (weight [8192,1,4], tap 3 multiplies
    // the current input), is followed by SiLU, with a 3-row history per layer starting at zero."
    // gdn_conv_kernel: qkvc[c] = sum_{i<3} hist[c][i]*w[c][i] + qkv[c]*w[c][3], then hist[c] shifts in qkv[c].
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_CONV, s));
    GDN_TRY(kg::bf16_round_f32(st.qkvc, GDN_QKV, s));
    // SiLU through swiglu_kernel: qkv[i] = silu(qkvc[i]) * ones[i].
    GDN_TRY(kg::gdn_silu_gate(st.ones, st.qkvc, st.qkv, GDN_QKV, s));
    GDN_TRY(kg::bf16_round_f32(st.qkv, GDN_QKV, s));

    // Sentence: "q,k are 16 heads×128 and v is 32 heads×128."
    float* q = st.qkv;                          // channels 0..2047:   16 x 128
    float* k = st.qkv + GDN_QDIM;               // channels 2048..4095: 16 x 128
    const float* v = st.qkv + GDN_QDIM + GDN_KDIM;  // channels 4096..8191: 32 x 128

    // Sentence: "q and k are l2-normalised per head (eps 1e-6), and q is scaled by 1/sqrt(128)."
    // k: gdn_l2_kernel, k_h / sqrt(|k_h|^2 + 1e-6), in place over 16 rows of 128.
    GDN_TRY(kg::gdn_l2_norm(k, GDN_HK, GDN_DK, GDN_EPS, s));
    // q: rms_norm_weighted_kernel with eps GDN_EPS/GDN_DK and weight 1/GDN_DK gives q_h/sqrt(|q_h|^2+1e-6) / sqrt(128)
    // (derivation at GDN_Q_NORM_W) into st.qn.
    GDN_TRY(kg::rms_norm_weighted(q, st.qw, st.qn, GDN_HK, GDN_DK, GDN_Q_NORM_EPS, s));

    // Sentence: "Value head h uses key head h/2 (repeat_interleave), NOT h%16."
    GDN_TRY(repeat_interleave_heads(st.qn, st.q32, s));
    GDN_TRY(repeat_interleave_heads(k, st.k32, s));

    // Sentence: "beta = sigmoid(b)" -- gdn_beta_gate_kernel in place on b; HF's b.sigmoid() is a bf16 tensor.
    float* beta = st.ab + GDN_HV;
    GDN_TRY(kg::gdn_beta_gate(beta, GDN_HV, s));
    GDN_TRY(kg::bf16_round_f32(beta, GDN_HV, s));
    // Sentence: "g = -exp(A_log)*softplus(a + dt_bias) in f32" -- gdn_gate_kernel, f32 in and out, not rounded.
    GDN_TRY(kg::gdn_gate(st.ab, w.A_log, w.dt_bias, st.g, GDN_HV, s));

    // Sentence: "The state S[h] is 128×128 f32: S *= exp(g); delta = beta*(v - Sᵀk); S += k⊗delta; o = Sᵀq."
    // gdn_step_kernel with h_k = GDN_HV over the repeat-interleaved q32/k32: value head h reads key head h/2.
    GDN_TRY(kg::gdn_step(st.state, st.q32, st.k32, v, st.g, beta, st.o, GDN_DK, GDN_HV, GDN_HV, s));
    GDN_TRY(kg::bf16_round_f32(st.o, GDN_Z, s));   // the recurrence output is cast back to bf16

    // Sentence: "Output: rms_norm(o per head, eps 1e-6) * norm.weight (plain weight, NOT 1+w) * silu(z head)"
    // gdn_out_norm_kernel: y_h = o_h / sqrt(mean(o_h^2) + 1e-6) * norm.weight * z_h*sigmoid(z_h), per value head.
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_DV, GDN_EPS, s));
    GDN_TRY(kg::bf16_round_f32(st.y, GDN_Z, s));

    // Sentence: "then out_proj [2048,4096]."
    GDN_TRY(kg::bf16_gemv_fp32_mmvf(w.out_proj, st.y, out, GDN_HIDDEN, GDN_Z, s));
    return kg::bf16_round_f32(out, GDN_HIDDEN, s);
}

// Sentence: "decode and prefill one token at a time with state carried in f32" -- prefill is the decode step in token
// order: st.conv and the f32 st.state carry from token t to t+1 on the same stream.
cudaError_t gdn_prefill(const GdnWeights& w, GdnState& st, const float* xn, float* out, int T, cudaStream_t s) {
    if (T <= 0 || !xn || !out) return cudaErrorInvalidValue;
    for (int t = 0; t < T; ++t)
        GDN_TRY(gdn_step_scope(w, st, xn + (size_t)t * GDN_HIDDEN, out + (size_t)t * GDN_HIDDEN, s));
    return cudaSuccess;
}

// Every entry point generate_cli.cpp dispatches runs the one mixer above.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v6(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v9(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }

}  // namespace q35
}  // namespace baloon

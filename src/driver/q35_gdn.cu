// q35_gdn.cu - GDN mixer, the single definition of what baloon/q35_gdn.hpp declares. Defines no __global__ kernel.
// Uses bf16_gemv_warp_kernel (via kg::bf16_gemv) for all projection GEMVs: this is the kernel
// the port map lists for the linear_attn in_proj weights and matches the numerical path of the
// reference model (HF stores these as bf16 and uses bf16 matmul internally).
#include "baloon/q35_gdn.hpp"
#include "baloon/kg_kernels.hpp"
#include <cstdint>

namespace baloon {
namespace q35 {
namespace {
#define GDN_TRY(e_) do { cudaError_t _r=(e_); if(_r!=cudaSuccess) return _r; } while(0)

// Sentence: "q and k are L2-normalised and q is scaled by 1/sqrt(128); each key head serves 2 value heads."
// Key head i (GDN_DK floats) is copied to value-head slots 2i and 2i+1, so slot h holds key head h/2
// (the reference's repeat_interleave). gdn_step_kernel pairs value head h with slot h % h_k; it is
// launched with h_k = GDN_HV = 32, so value head h reads slot h, i.e. key head h/2.
static_assert(GDN_HV / GDN_HK == 2 && GDN_HV % GDN_HK == 0, "each key head serves 2 value heads");
static_assert(GDN_Q_SCALE * GDN_Q_SCALE * GDN_DK > 0.99999f && GDN_Q_SCALE * GDN_Q_SCALE * GDN_DK < 1.00001f,
              "q is scaled by 1/sqrt(128)");
static_assert(GDN_QDIM == 16 * 128 && GDN_KDIM == 16 * 128 && GDN_VDIM == 32 * 128 &&
              GDN_QDIM + GDN_KDIM + GDN_VDIM == GDN_QKV && GDN_QKV == 8192, "[q 16x128 | k 16x128 | v 32x128] = 8192");
static_assert(GDN_CONV == 4 && GDN_CONV - 1 == 3, "conv1d kernel 4, kept state of the last 3 inputs");
static_assert(GDN_HV == 2 * GDN_HK, "repeat_interleave by 2: value head h <- key head h/2");
cudaError_t repeat_interleave_heads(const float* s, float* d, cudaStream_t st) {
    const size_t h = (size_t)GDN_DK * sizeof(float);
    GDN_TRY(cudaMemcpy2DAsync(d,       2*h, s, h, h, GDN_HK, cudaMemcpyDeviceToDevice, st));  // slots 0,2,4,..
    return   cudaMemcpy2DAsync(d+GDN_DK, 2*h, s, h, h, GDN_HK, cudaMemcpyDeviceToDevice, st); // slots 1,3,5,..
}
}  // namespace

cudaError_t gdn_state_alloc(GdnState& st) {
    // st.conv [8192 x 3] f32: the last 3 conv inputs per channel, zero at reset.
    // st.state [dk=128, h_v=32, dv=128] f32: the per-head state S[128x128], zero at reset.
    struct { float** p; size_t n; } f32s[] = {
        {&st.conv,  (size_t)GDN_QKV * (GDN_CONV - 1)},
        {&st.state, (size_t)GDN_HV * GDN_DK * GDN_DV},
        {&st.qkv,  GDN_QKV}, {&st.qkvc, GDN_QKV},
        {&st.z,    GDN_Z},   {&st.ab,   GDN_AB},  {&st.g, GDN_HV},
        {&st.q32,  (size_t)GDN_HV * GDN_DK},
        {&st.k32,  (size_t)GDN_HV * GDN_DK},
        {&st.o,    GDN_Z},   {&st.y,    GDN_Z},
    };
    for (auto& b : f32s) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(float));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    // x_bf16: xn rounded to bf16 once (bf16_gemv_warp_kernel takes bf16 input);
    // y_bf16: gdn_out_norm output rounded to bf16 for the out_proj bf16_gemv_warp_kernel.
    struct { uint16_t** p; size_t n; } u16s[] = {
        {&st.x_bf16, GDN_HIDDEN},
        {&st.y_bf16, GDN_Z},
    };
    for (auto& b : u16s) {
        cudaError_t e = cudaMalloc((void**)b.p, b.n * sizeof(uint16_t));
        if (e != cudaSuccess) { gdn_state_free(st); return e; }
    }
    return gdn_state_reset(st);
}

cudaError_t gdn_state_reset(GdnState& st, cudaStream_t s) {
    GDN_TRY(cudaMemsetAsync(st.conv,  0, (size_t)GDN_QKV * (GDN_CONV - 1) * sizeof(float), s));
    return   cudaMemsetAsync(st.state, 0, (size_t)GDN_HV * GDN_DK * GDN_DV * sizeof(float), s);
}

void gdn_state_free(GdnState& st) {
    float**    fs[] = {&st.conv, &st.state, &st.qkv, &st.qkvc, &st.z, &st.ab, &st.g,
                       &st.q32, &st.k32, &st.o, &st.y};
    for (float** p : fs)    { if (*p) cudaFree(*p);    *p = nullptr; }
    uint16_t** us[] = {&st.x_bf16, &st.y_bf16};
    for (uint16_t** p : us) { if (*p) cudaFree(*p);    *p = nullptr; }
}

// ---- gdn_step_scope ------------------------------------------------------------------------------------
// Every sentence of the scope has a code block below. Only op-listed kernels are launched.
// bf16_gemv_warp_kernel (the port map's kernel for linear_attn in_proj weights) is called via
// kg::bf16_gemv(x_bf16, weight, out). f32_to_bf16_bulk converts the f32 input / norm output to bf16.
cudaError_t gdn_step_scope(const GdnWeights& w, GdnState& st, const float* xn, float* out, cudaStream_t s) {
    if (!xn || !out || !st.conv || !st.state || !st.qkv || !st.qkvc ||
        !st.z || !st.ab || !st.g || !st.q32 || !st.k32 || !st.o || !st.y ||
        !st.x_bf16 || !st.y_bf16 ||
        !w.in_proj_qkv || !w.in_proj_z || !w.in_proj_a || !w.in_proj_b ||
        !w.conv1d || !w.A_log || !w.dt_bias || !w.norm || !w.out_proj)
        return cudaErrorInvalidValue;

    // Sentence: "in_proj_qkv gives [q 16×128 | k 16×128 | v 32×128] = 8192, passed through a causal depthwise
    // conv1d (kernel 4, kept state of the last 3 inputs), then SiLU."
    // f32_to_bf16_bulk converts xn to bf16 once for all four projections; bf16_gemv_warp_kernel is the
    // op-listed kernel for linear_attn.in_proj_qkv.weight [8192,2048].
    GDN_TRY(kg::f32_to_bf16_bulk(xn, st.x_bf16, GDN_HIDDEN, s));
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_qkv, st.qkv, GDN_HIDDEN, GDN_QKV, s));
    GDN_TRY(kg::bf16_round_f32(st.qkv, GDN_QKV, s));

    // z = in_proj_z·x [4096]; a = in_proj_a·x [32] -> ab[0..31]; b = in_proj_b·x [32] -> ab[32..63].
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_z, st.z, GDN_HIDDEN, GDN_Z, s));
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_a, st.ab,           GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_gemv(st.x_bf16, w.in_proj_b, st.ab + GDN_HV,  GDN_HIDDEN, GDN_HV, s));
    GDN_TRY(kg::bf16_round_f32(st.z,  GDN_Z,  s));
    GDN_TRY(kg::bf16_round_f32(st.ab, GDN_AB, s));

    // causal depthwise conv1d, kernel 4: gdn_conv_kernel computes
    // qkvc[c] = sum_{i<3} hist[c][i]*w[c][i] + qkv[c]*w[c][3] (tap 3 = current input) and shifts qkv[c]
    // into hist, so st.conv keeps the last GDN_CONV-1 = 3 inputs per channel (zero at reset); then SiLU.
    GDN_TRY(kg::gdn_conv_step(st.conv, st.qkv, w.conv1d, st.qkvc, GDN_QKV, GDN_CONV, s));
    GDN_TRY(kg::bf16_round_f32(st.qkvc, GDN_QKV, s));
    GDN_TRY(kg::silu_inplace(st.qkvc, GDN_QKV, s));
    GDN_TRY(kg::bf16_round_f32(st.qkvc, GDN_QKV, s));  // HF stores silu(conv) as bf16

    // the [q 16×128 | k 16×128 | v 32×128] split of the 8192 conv/SiLU outputs, contiguous in that order.
    float*       q = st.qkvc;                           // channels    0..2047:  16 x 128
    float*       k = st.qkvc + GDN_QDIM;                // channels 2048..4095:  16 x 128
    const float* v = st.qkvc + GDN_QDIM + GDN_KDIM;    // channels 4096..8191:  32 x 128

    // q and k L2-normalised per head (x / sqrt(sum x^2 + 1e-6)): gdn_l2_kernel on q (rows 0-15) and
    // k (rows 16-31) jointly, 32 contiguous rows of 128; then q *= 1/sqrt(128).
    GDN_TRY(kg::gdn_l2_norm(q, 2 * GDN_HK, GDN_DK, GDN_EPS, s));
    // HF runs l2norm on the bf16 q/k (use_qk_l2norm_in_kernel) and only then casts to f32 for the
    // recurrence, so the normalised q|k (contiguous, 2*16*128) are rounded to bf16 before q is scaled in f32.
    static_assert(GDN_KDIM == GDN_QDIM, "q and k blocks are both 16x128, contiguous");
    GDN_TRY(kg::bf16_round_f32(q, GDN_QDIM + GDN_KDIM, s));
    GDN_TRY(kg::scale_inplace(q, GDN_Q_SCALE, GDN_QDIM, s));

    // each key head serves 2 value heads: key head i -> value-head slots 2i, 2i+1.
    GDN_TRY(repeat_interleave_heads(q, st.q32, s));
    GDN_TRY(repeat_interleave_heads(k, st.k32, s));

    // Sentence: "g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b), with a and b from in_proj_a and
    // in_proj_b, 32 heads."  st.ab = [a 32 | b 32]; beta = sigmoid(b) in place (gdn_beta_gate_kernel).
    static_assert(GDN_AB == 2 * 32 && GDN_HV == 32, "a and b: 32 heads each");
    float* beta = st.ab + GDN_HV;
    GDN_TRY(kg::gdn_beta_gate(beta, GDN_HV, s));
    GDN_TRY(kg::bf16_round_f32(beta, GDN_HV, s));
    // g = -exp(A_log) * softplus(a + dt_bias) in f32 (gdn_gate_kernel), one per head, not rounded.
    GDN_TRY(kg::gdn_gate(st.ab, w.A_log, w.dt_bias, st.g, GDN_HV, s));

    // Sentence: "Per head the f32 state S[128×128] follows S *= exp(g); delta = beta*(v - S^T k); S += k ⊗ delta;
    // o = S^T q."  gdn_step_kernel, state layout [dk i, h_v, dv j]: for each column j it decays S[:,j] by
    // exp(g[h]), forms (S^T k)[j], delta[j] = beta[h]*(v[j] - (S^T k)[j]), adds k[i]*delta[j], then reads
    // o[j] = (S^T q)[j] from the updated state.
    static_assert((size_t)GDN_HV * GDN_DK * GDN_DV == 32u * 128u * 128u, "32 heads of S[128x128] f32");
    GDN_TRY(kg::gdn_step(st.state, st.q32, st.k32, v, st.g, beta, st.o, GDN_DK, GDN_HV, GDN_HV, s));
    GDN_TRY(kg::bf16_round_f32(st.o, GDN_Z, s));

    // Sentence: "The output is RMSNorm over 128 (eps 1e-6, plain weight linear_attn.norm) times silu(z), z from
    // in_proj_z, and then out_proj [2048,4096]."
    // gdn_out_norm_kernel per value head h: y_h = o_h / sqrt(mean(o_h^2) + 1e-6) * norm[i] * z_h[i]*sigmoid(z_h[i]).
    static_assert(GDN_DV == 128 && GDN_EPS == Qwen35Config::kRmsNormEps, "RMSNorm over 128, eps 1e-6");
    static_assert(GDN_HIDDEN == Qwen35Config::kHiddenSize && GDN_Z == 4096, "out_proj [2048,4096]");
    // gdn_out_norm_kernel (pcd027bc02f, the port map's kernel for linear_attn.norm.weight and in_proj_z.weight):
    // per value head h, y_h = o_h * rsqrt(mean(o_h^2) + 1e-6) * norm.weight * silu(z_h).
    GDN_TRY(kg::gdn_out_norm(st.o, st.z, w.norm, st.y, GDN_HV, GDN_DV, GDN_EPS, s));

    // out_proj [2048,4096]: out[2048] = out_proj · y[4096].
    // y is converted to bf16 for bf16_gemv_warp_kernel (op-listed for linear_attn.out_proj.weight).
    GDN_TRY(kg::f32_to_bf16_bulk(st.y, st.y_bf16, GDN_Z, s));
    GDN_TRY(kg::bf16_gemv(st.y_bf16, w.out_proj, out, GDN_Z, GDN_HIDDEN, s));
    return kg::bf16_round_f32(out, GDN_HIDDEN, s);
}

// Prefill: one token at a time, the state carried in f32.
cudaError_t gdn_prefill(const GdnWeights& w, GdnState& st, const float* xn, float* out, int T, cudaStream_t s) {
    if (T <= 0 || !xn || !out) return cudaErrorInvalidValue;
    for (int t = 0; t < T; ++t)
        GDN_TRY(gdn_step_scope(w, st, xn + (size_t)t * GDN_HIDDEN, out + (size_t)t * GDN_HIDDEN, s));
    return cudaSuccess;
}

// Every entry point runs the one mixer above.
cudaError_t gdn_step(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v5(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v6(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v8(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }
cudaError_t gdn_step_v9(const GdnWeights& w, GdnState& st, const float* x, float* o, cudaStream_t s) { return gdn_step_scope(w, st, x, o, s); }

}  // namespace q35
}  // namespace baloon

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
    // Sentence: "g = -exp(A_log)*softplus(in_proj_a*x + dt_bias) and beta = sigmoid(in_proj_b*x), per v head."
    // a = in_proj_a*x and b = in_proj_b*x are GEMV outputs accumulated in f32; the scope feeds them
    // directly into softplus/sigmoid without an intermediate bf16 round.  The reference keeps both in f32
    // at this point (bf16 rounding here caused the first divergence: layer34.linear_attn.in_proj_a 2.3% off).
    GDN_TRY(kg::bf16_round_f32(st.z,  GDN_Z,  s));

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

// ---- gdn_selfcheck: gdn_step_scope against gdn_step_ref (q35_gdn.hpp), every scope sentence on both sides ----
// Sentence: "The recurrent state S [32,128,128] in f32 is updated by the delta rule" — verified here against the
// double-precision reference; expect *max_rel_err < GDN_SELFCHECK_TOL (2e-2) for seeded random inputs.
namespace {
struct GdnLcg {
    uint64_t s;
    double next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (double)(s >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0; }
};
uint16_t gdn_to_bf16(float f) {  // round to nearest even
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
template <class T> cudaError_t gdn_upload(const std::vector<T>& h, T** d) {
    GDN_TRY(cudaMalloc((void**)d, h.size() * sizeof(T)));
    return cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
}
}  // namespace

// GdnRefState: double-precision CPU state for the selfcheck reference.
// conv_hist [8192 x 3]: the last 3 conv inputs per channel (zero at init).
// S [32 x 128 x 128]: per-value-head recurrent state (zero at init).
struct GdnRefState {
    double conv_hist[GDN_QKV * (GDN_CONV - 1)] = {};
    double S[GDN_HV * GDN_DK * GDN_DV] = {};
};

// bf16 -> double helper
static double gdn_bf16_to_d(uint16_t b) {
    uint32_t u32 = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u32, 4);
    return (double)f;
}
// round double to bf16 precision
static double gdn_round_bf16(double x) {
    float f = (float)x;
    uint32_t u; std::memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return (double)f;
}
// bf16 GEMV in double: out[M] = weight[M x N] bf16 · x[N] double, f32-accumulated then cast
static void gdn_ref_gemv(const uint16_t* w, const double* x, double* out, int N, int M) {
    for (int r = 0; r < M; ++r) {
        double acc = 0.0;
        for (int c = 0; c < N; ++c)
            acc += gdn_bf16_to_d(w[(size_t)r * N + c]) * gdn_round_bf16(x[c]);
        out[r] = acc;
    }
}
// bf16-round an array in place
static void gdn_ref_bf16_round(double* v, int n) {
    for (int i = 0; i < n; ++i) v[i] = gdn_round_bf16(v[i]);
}

// gdn_step_ref: one GDN decode step in double precision, mirroring the GPU path's bf16 checkpoints.
static void gdn_step_ref(const GdnWeights& hw, GdnRefState& rs, const float* xn_f32, double* out) {
    // Convert input to double, then bf16-round it (the GPU converts xn to bf16 once for all GEMVs).
    double xd[GDN_HIDDEN];
    for (int i = 0; i < GDN_HIDDEN; ++i) xd[i] = (double)xn_f32[i];
    double xbf[GDN_HIDDEN];
    for (int i = 0; i < GDN_HIDDEN; ++i) xbf[i] = gdn_round_bf16(xd[i]);

    // qkv = in_proj_qkv·x [8192], bf16-rounded
    double qkv[GDN_QKV];
    gdn_ref_gemv(hw.in_proj_qkv, xbf, qkv, GDN_HIDDEN, GDN_QKV);
    gdn_ref_bf16_round(qkv, GDN_QKV);

    // z = in_proj_z·x [4096], bf16-rounded
    double z[GDN_Z];
    gdn_ref_gemv(hw.in_proj_z, xbf, z, GDN_HIDDEN, GDN_Z);
    gdn_ref_bf16_round(z, GDN_Z);

    // a = in_proj_a·x [32], b = in_proj_b·x [32], bf16-rounded
    double ab[GDN_AB];
    gdn_ref_gemv(hw.in_proj_a, xbf, ab, GDN_HIDDEN, GDN_HV);
    gdn_ref_gemv(hw.in_proj_b, xbf, ab + GDN_HV, GDN_HIDDEN, GDN_HV);
    // Sentence: "g = -exp(A_log)*softplus(in_proj_a*x + dt_bias) and beta = sigmoid(in_proj_b*x), per v head."
    // The scope does not round a and b to bf16 before gate/beta; device path (gdn_step_scope) keeps them in f32
    // after removing bf16_round_f32(st.ab, GDN_AB) in 9d273811.  The reference must match: no round here either.

    // causal depthwise conv1d, kernel 4: out[c] = sum_{i<3} hist[c][i]*w[c][i] + qkv[c]*w[c][3]
    double qkvc[GDN_QKV];
    for (int c = 0; c < GDN_QKV; ++c) {
        double acc = 0.0;
        for (int i = 0; i < GDN_CONV - 1; ++i)
            acc += rs.conv_hist[c * (GDN_CONV - 1) + i] * (double)hw.conv1d[c * GDN_CONV + i];
        acc += qkv[c] * (double)hw.conv1d[c * GDN_CONV + (GDN_CONV - 1)];
        qkvc[c] = acc;
        // shift history: drop oldest, push qkv[c]
        for (int i = 0; i < GDN_CONV - 2; ++i)
            rs.conv_hist[c * (GDN_CONV - 1) + i] = rs.conv_hist[c * (GDN_CONV - 1) + i + 1];
        rs.conv_hist[c * (GDN_CONV - 1) + (GDN_CONV - 2)] = qkv[c];
    }
    gdn_ref_bf16_round(qkvc, GDN_QKV);

    // silu, bf16-rounded
    for (int c = 0; c < GDN_QKV; ++c) {
        double x_ = qkvc[c];
        qkvc[c] = x_ / (1.0 + std::exp(-x_));  // silu = x * sigmoid(x)
    }
    gdn_ref_bf16_round(qkvc, GDN_QKV);

    // split: q [16x128], k [16x128], v [32x128]
    double* q = qkvc;
    double* k = qkvc + GDN_QDIM;
    const double* v = qkvc + GDN_QDIM + GDN_KDIM;

    // L2-normalise q and k per head (32 rows of 128 jointly = q's 16 heads + k's 16 heads)
    for (int h = 0; h < 2 * GDN_HK; ++h) {
        double* row = q + h * GDN_DK;
        double ss = 0.0;
        for (int d = 0; d < GDN_DK; ++d) ss += row[d] * row[d];
        double inv = 1.0 / std::sqrt(ss + (double)GDN_EPS);
        for (int d = 0; d < GDN_DK; ++d) row[d] *= inv;
    }
    // bf16-round the normalised q|k block
    gdn_ref_bf16_round(q, GDN_QDIM + GDN_KDIM);
    // scale q by 1/sqrt(128)
    for (int i = 0; i < GDN_QDIM; ++i) q[i] *= (double)GDN_Q_SCALE;

    // repeat-interleave q and k: key head i -> value-head slots 2i, 2i+1
    double q32[GDN_HV * GDN_DK], k32[GDN_HV * GDN_DK];
    for (int h = 0; h < GDN_HK; ++h) {
        std::memcpy(q32 + (2 * h)     * GDN_DK, q + h * GDN_DK, GDN_DK * sizeof(double));
        std::memcpy(q32 + (2 * h + 1) * GDN_DK, q + h * GDN_DK, GDN_DK * sizeof(double));
        std::memcpy(k32 + (2 * h)     * GDN_DK, k + h * GDN_DK, GDN_DK * sizeof(double));
        std::memcpy(k32 + (2 * h + 1) * GDN_DK, k + h * GDN_DK, GDN_DK * sizeof(double));
    }

    // beta = sigmoid(b), bf16-rounded
    double beta[GDN_HV];
    for (int h = 0; h < GDN_HV; ++h)
        beta[h] = gdn_round_bf16(1.0 / (1.0 + std::exp(-(double)ab[GDN_HV + h])));

    // g = -exp(A_log) * softplus(a + dt_bias), not rounded
    double g[GDN_HV];
    for (int h = 0; h < GDN_HV; ++h) {
        double a_val = ab[h];
        double sp = std::log1p(std::exp(a_val + (double)hw.dt_bias[h]));
        g[h] = -std::exp((double)hw.A_log[h]) * sp;
    }

    // delta-rule recurrence per value head h: S[h] layout [dk_i * GDN_HV * GDN_DV + h * GDN_DV + dv_j]
    // = S[dk_i, h, dv_j]
    double o_buf[GDN_Z];  // 4096 = 32 x 128
    for (int h = 0; h < GDN_HV; ++h) {
        double eg = std::exp(g[h]);
        const double* qh = q32 + h * GDN_DK;
        const double* kh = k32 + h * GDN_DK;
        const double* vh = v + h * GDN_DV;
        // S *= exp(g)
        for (int i = 0; i < GDN_DK; ++i)
            for (int j = 0; j < GDN_DV; ++j)
                rs.S[i * GDN_HV * GDN_DV + h * GDN_DV + j] *= eg;
        // kv = S^T k: kv[j] = sum_i S[i,h,j] * k[i]
        double kv[GDN_DV];
        for (int j = 0; j < GDN_DV; ++j) {
            double acc = 0.0;
            for (int i = 0; i < GDN_DK; ++i)
                acc += rs.S[i * GDN_HV * GDN_DV + h * GDN_DV + j] * kh[i];
            kv[j] = acc;
        }
        // delta = beta * (v - kv); S += k ⊗ delta
        for (int j = 0; j < GDN_DV; ++j) {
            double delta = beta[h] * (vh[j] - kv[j]);
            for (int i = 0; i < GDN_DK; ++i)
                rs.S[i * GDN_HV * GDN_DV + h * GDN_DV + j] += kh[i] * delta;
        }
        // o = S^T q: o[j] = sum_i S[i,h,j] * q[i]
        for (int j = 0; j < GDN_DV; ++j) {
            double acc = 0.0;
            for (int i = 0; i < GDN_DK; ++i)
                acc += rs.S[i * GDN_HV * GDN_DV + h * GDN_DV + j] * qh[i];
            o_buf[h * GDN_DV + j] = acc;
        }
    }
    gdn_ref_bf16_round(o_buf, GDN_Z);

    // RMSNorm(o) per head * norm.weight (plain w) * silu(z), then out_proj [2048,4096]
    double y[GDN_Z];
    for (int h = 0; h < GDN_HV; ++h) {
        double ss = 0.0;
        for (int d = 0; d < GDN_DV; ++d) ss += o_buf[h * GDN_DV + d] * o_buf[h * GDN_DV + d];
        double inv = 1.0 / std::sqrt(ss / (double)GDN_DV + (double)GDN_EPS);
        for (int d = 0; d < GDN_DV; ++d) {
            double normed = o_buf[h * GDN_DV + d] * inv * (double)hw.norm[d];
            double zi = z[h * GDN_DV + d];
            double silu_z = zi / (1.0 + std::exp(-zi));  // silu(z)
            y[h * GDN_DV + d] = normed * silu_z;
        }
    }

    // out_proj [2048,4096]: bf16-round y, then GEMV
    gdn_ref_bf16_round(y, GDN_Z);
    gdn_ref_gemv(hw.out_proj, y, out, GDN_Z, GDN_HIDDEN);
    gdn_ref_bf16_round(out, GDN_HIDDEN);
}

cudaError_t gdn_selfcheck(int steps, uint64_t seed, double* max_rel_err) {
    if (steps <= 0 || !max_rel_err) return cudaErrorInvalidValue;
    GdnLcg r{seed};
    auto bf = [&](size_t n, double sc) { std::vector<uint16_t> v(n); for (auto& e : v) e = gdn_to_bf16((float)(r.next() * sc)); return v; };
    auto f32 = [&](size_t n, double c, double sc) { std::vector<float> v(n); for (auto& e : v) e = (float)(c + r.next() * sc); return v; };
    const double sh = 1.0 / std::sqrt((double)GDN_HIDDEN), sz = 1.0 / std::sqrt((double)GDN_Z);
    std::vector<uint16_t> qkv = bf((size_t)GDN_QKV * GDN_HIDDEN, sh), zw = bf((size_t)GDN_Z * GDN_HIDDEN, sh),
                          aw = bf((size_t)GDN_HV * GDN_HIDDEN, sh), bw = bf((size_t)GDN_HV * GDN_HIDDEN, sh),
                          ow = bf((size_t)GDN_HIDDEN * GDN_Z, sz);
    std::vector<float> cw = f32((size_t)GDN_QKV * GDN_CONV, 0.0, 0.5), alog = f32(GDN_HV, 0.0, 1.0),
                       dtb = f32(GDN_HV, 0.0, 1.0), nw = f32(GDN_DV, 1.0, 0.1);
    std::vector<float> xs = f32((size_t)steps * GDN_HIDDEN, 0.0, 1.0);

    GdnWeights hw;
    hw.in_proj_qkv = qkv.data(); hw.in_proj_z = zw.data(); hw.in_proj_a = aw.data(); hw.in_proj_b = bw.data();
    hw.out_proj = ow.data(); hw.conv1d = cw.data(); hw.A_log = alog.data(); hw.dt_bias = dtb.data(); hw.norm = nw.data();

    uint16_t *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr, *d_o = nullptr;
    float *d_cw = nullptr, *d_alog = nullptr, *d_dtb = nullptr, *d_nw = nullptr, *d_x = nullptr, *d_out = nullptr;
    GdnState st;
    cudaError_t e = cudaSuccess;
    double worst = 0.0;
    std::vector<float> got(GDN_HIDDEN);
    std::vector<double> ref(GDN_HIDDEN);
    GdnRefState rs;
    GdnWeights dw;
    do {
        if ((e = gdn_upload(qkv, &d_qkv)) || (e = gdn_upload(zw, &d_z)) || (e = gdn_upload(aw, &d_a)) ||
            (e = gdn_upload(bw, &d_b)) || (e = gdn_upload(ow, &d_o)) || (e = gdn_upload(cw, &d_cw)) ||
            (e = gdn_upload(alog, &d_alog)) || (e = gdn_upload(dtb, &d_dtb)) || (e = gdn_upload(nw, &d_nw)))
            break;
        if ((e = cudaMalloc((void**)&d_x, GDN_HIDDEN * sizeof(float))) ||
            (e = cudaMalloc((void**)&d_out, GDN_HIDDEN * sizeof(float))) || (e = gdn_state_alloc(st)))
            break;
        dw.in_proj_qkv = d_qkv; dw.in_proj_z = d_z; dw.in_proj_a = d_a; dw.in_proj_b = d_b; dw.out_proj = d_o;
        dw.conv1d = d_cw; dw.A_log = d_alog; dw.dt_bias = d_dtb; dw.norm = d_nw;
        for (int t = 0; t < steps && e == cudaSuccess; ++t) {
            const float* xt = xs.data() + (size_t)t * GDN_HIDDEN;
            if ((e = cudaMemcpy(d_x, xt, GDN_HIDDEN * sizeof(float), cudaMemcpyHostToDevice))) break;
            if ((e = gdn_step_scope(dw, st, d_x, d_out, 0))) break;
            if ((e = cudaMemcpy(got.data(), d_out, GDN_HIDDEN * sizeof(float), cudaMemcpyDeviceToHost))) break;
            gdn_step_ref(hw, rs, xt, ref.data());
            double dmax = 0.0, rmax = 0.0;
            for (int i = 0; i < GDN_HIDDEN; ++i) {
                dmax = std::fmax(dmax, std::fabs((double)got[i] - ref[i]));
                rmax = std::fmax(rmax, std::fabs(ref[i]));
            }
            if (!std::isfinite(dmax)) dmax = INFINITY;
            worst = std::fmax(worst, dmax / std::fmax(rmax, 1e-30));
        }
    } while (0);
    gdn_state_free(st);
    void* bufs[] = {d_qkv, d_z, d_a, d_b, d_o, d_cw, d_alog, d_dtb, d_nw, d_x, d_out};
    for (void* p : bufs) if (p) cudaFree(p);
    *max_rel_err = worst;
    return e;
}

}  // namespace q35
}  // namespace baloon

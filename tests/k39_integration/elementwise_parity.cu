// elementwise_parity: runs selected invariant checks of k32_gpu_kernels/test_kg.cu on the device (its main is renamed; --selftest is accepted).
#define main orig_test_main
#include "../k32_gpu_kernels/test_kg.cu"
#undef main

// ilu_gdn_kernels.hpp: Pure C++ host API; implementations live in src/ilu_gdn_prep.cu and src/ilu_gdn_warp_step.cu.
// Included here so elementwise_parity covers the ilu_gdn_prep.cu and ilu_gdn_warp_step.cu kernel set
// that uintegration01529aaa82b9.tsv lists: beta_sigmoid_kernel, gate_kernel, row_norm_kernel,
// out_norm_kernel, conv_silu_kernel (ilu_gdn_prep.cu) and step_kernel (ilu_gdn_warp_step.cu).
#include "baloon/ilu_gdn_kernels.hpp"
namespace ilu = baloon::ilu_gdn;

// test_rms_norm_bf16w_inplace: applies a weighted RMS normalization in-place to the hidden state using one
// input_layernorm or post_attention_layernorm weight vector (BF16, cols=hidden_size=2048 for this model).
// Tensor groups exercised: model.language_model.layers.{i}.input_layernorm.weight BF16 [2048],
//   model.language_model.layers.{i}.post_attention_layernorm.weight BF16 [2048],
//   mtp.layers.{i}.input_layernorm.weight BF16 [2048], mtp.layers.{i}.post_attention_layernorm.weight BF16 [2048].
// Sentence: applies a weighted RMS normalization in-place to the hidden state using one
// input_layernorm or post_attention_layernorm weight vector.
static void test_rms_norm_bf16w_inplace() {
    const float eps = 1e-6f;
    // Known-value case: all-ones hidden state with unit BF16 weights verifies the formula directly.
    // cols=2048: the actual hidden_size for input_layernorm/post_attention_layernorm weight vectors in this model.
    // mean(1^2)=1, inv=1/sqrt(1+eps); bf16(1.0)=0x3F80 (exact); each output element equals 1/sqrt(1+eps).
    {
        const int krows = 2, kcols = 2048;  // 2048 = hidden_size of input_layernorm.weight / post_attention_layernorm.weight
        std::vector<float>    kx(krows * kcols, 1.0f);
        std::vector<uint16_t> kw(kcols, fb::round_f32_to_bf16_bits(1.0f));
        Dev<float>    kdx(kx);
        Dev<uint16_t> kdw(kw);
        ok(rms_norm_bf16w_inplace(kdx, kdw, krows, kcols, eps) == cudaSuccess && sync_ok(),
           "rms_norm_bf16w_inplace known-value launch");
        const double kinv = 1.0 / std::sqrt(1.0 + (double)eps);
        std::vector<double> kref(krows * kcols, kinv);
        near_vec(kdx.get(), kref, 1e-6, 1e-6,
                 "rms_norm_bf16w_inplace: all-ones hidden state with unit weight gives 1/sqrt(1+eps)");
    }
    // Random cases: cols=256 is THREADS (each thread handles exactly one element, boundary);
    // cols=517 is non-power-of-two; cols=2048 is hidden_size for input_layernorm.weight /
    // post_attention_layernorm.weight of model.language_model.layers.{i} and mtp.layers.{i}.
    for (int cols : {8, 256, 517, 2048}) {  // cols=2048: hidden_size for input_layernorm/post_attention_layernorm of model.language_model.layers.{i} and mtp.layers.{i}
        const int rows = (cols == 2048 ? 3 : 2);
        auto xf = vf((size_t)rows * cols, -2.f, 2.f);
        auto wbf = vbf((size_t)cols, 1.5f);
        // host reference: x[r,i] = x[r,i] * rsqrt(mean(x[r]^2) + eps) * bf16_to_f32(w[i])
        std::vector<double> ref((size_t)rows * cols);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int i = 0; i < cols; ++i) ss += (double)xf[(size_t)r * cols + i] * xf[(size_t)r * cols + i];
            const double inv = 1.0 / std::sqrt(ss / (double)cols + (double)eps);
            for (int i = 0; i < cols; ++i)
                ref[(size_t)r * cols + i] = (double)xf[(size_t)r * cols + i] * inv * (double)bf(wbf[i]);
        }
        Dev<float>    dx(xf);
        Dev<uint16_t> dw(wbf);
        ok(rms_norm_bf16w_inplace(dx, dw, rows, cols, eps) == cudaSuccess && sync_ok(),
           "rms_norm_bf16w_inplace launch");
        near_vec(dx.get(), ref, 1e-4, 1e-5, "rms_norm_bf16w_inplace: in-place weighted RMS norm matches host reference");
    }
    // bad-arg guards: null x, null w, rows<=0, or cols<=0 must return cudaErrorInvalidValue.
    {
        Dev<float>    dx(2048); Dev<uint16_t> dw(2048);
        ok(rms_norm_bf16w_inplace(nullptr, dw, 1, 2048, eps) == cudaErrorInvalidValue,
           "rms_norm_bf16w_inplace rejects null x");
        ok(rms_norm_bf16w_inplace(dx, nullptr, 1, 2048, eps) == cudaErrorInvalidValue,
           "rms_norm_bf16w_inplace rejects null w");
        // The hidden state must have a positive row count and a positive column count.
        ok(rms_norm_bf16w_inplace(dx, dw, 0, 2048, eps) == cudaErrorInvalidValue,
           "rms_norm_bf16w_inplace rejects rows=0");
        ok(rms_norm_bf16w_inplace(dx, dw, 1, 0, eps) == cudaErrorInvalidValue,
           "rms_norm_bf16w_inplace rejects cols=0");
    }
}

// test_ilu_gdn_prep: covers src/ilu_gdn_prep.cu kernel set (uintegration01529aaa82b9 gdn scope).
// Kernels: beta_sigmoid_kernel (out=sigmoid(raw)), gate_kernel (out=softplus(alpha+bias)*a_neg),
//   row_norm_kernel (in-place L2/RMS norm, width=128), out_norm_kernel (RMS norm with sigmoid gate, width=128),
//   conv_silu_kernel (4-tap causal conv + SiLU with 3-deep history).
// All functions return ilu::kOk (0) on success and ilu::kInvalid (-1) on host-validation failure.
static void test_ilu_gdn_prep() {
    // beta_sigmoid_kernel: out = sigmoid(raw) element-wise.
    {
        const int n = 128;
        auto raw = vf(n, -3.f, 3.f);
        Dev<float> draw(raw), dout(n);
        ok(ilu::beta_sigmoid(draw, dout, n, nullptr) == ilu::kOk && sync_ok(),
           "ilu beta_sigmoid_kernel launch");
        std::vector<double> ref(n);
        for (int i = 0; i < n; ++i) ref[i] = 1.0 / (1.0 + std::exp(-(double)raw[i]));
        near_vec(dout.get(), ref, 1e-5, 1e-6,
                 "ilu beta_sigmoid: out = sigmoid(raw)");
        ok(ilu::beta_sigmoid(nullptr, dout, n, nullptr) == ilu::kInvalid,
           "ilu beta_sigmoid rejects null raw");
        ok(ilu::beta_sigmoid(draw, nullptr, n, nullptr) == ilu::kInvalid,
           "ilu beta_sigmoid rejects null out");
    }
    // gate_kernel: out = softplus(alpha + bias) * a_neg.
    {
        const int n = 128;
        auto alpha = vf(n, -2.f, 2.f), bias = vf(n, -1.f, 1.f), aneg = vf(n, -2.f, -0.1f);
        Dev<float> da(alpha), db(bias), dan(aneg), dout(n);
        ok(ilu::gate_from_alpha(da, db, dan, dout, n, nullptr) == ilu::kOk && sync_ok(),
           "ilu gate_kernel launch");
        std::vector<double> ref(n);
        for (int i = 0; i < n; ++i) {
            const double z = (double)alpha[i] + bias[i];
            const double sp = z > 20.0 ? z : std::log1p(std::exp(z));
            ref[i] = sp * (double)aneg[i];
        }
        near_vec(dout.get(), ref, 1e-4, 1e-5,
                 "ilu gate: out = softplus(alpha+bias)*a_neg");
        ok(ilu::gate_from_alpha(nullptr, db, dan, dout, n, nullptr) == ilu::kInvalid,
           "ilu gate rejects null alpha");
    }
    // row_norm_kernel: in-place L2 norm over rows of width 128 (rms=false → x *= rsqrt(sum x^2 + eps)).
    {
        const int rows = 3;
        auto xf = vf((size_t)rows * 128, -2.f, 2.f);
        Dev<float> dx(xf);
        ok(ilu::row_norm(dx, rows, 1e-6f, false, nullptr) == ilu::kOk && sync_ok(),
           "ilu row_norm_kernel launch");
        std::vector<double> ref((size_t)rows * 128);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int i = 0; i < 128; ++i) ss += (double)xf[r * 128 + i] * xf[r * 128 + i];
            const double inv = 1.0 / std::sqrt(ss + 1e-6);
            for (int i = 0; i < 128; ++i) ref[r * 128 + i] = (double)xf[r * 128 + i] * inv;
        }
        near_vec(dx.get(), ref, 1e-4, 1e-5,
                 "ilu row_norm: x *= rsqrt(sum x^2 + eps)");
        ok(ilu::row_norm(nullptr, rows, 1e-6f, false, nullptr) == ilu::kInvalid,
           "ilu row_norm rejects null x");
    }
    // out_norm_kernel: y[r][c] = o[r][c] * rsqrt(mean o[r]^2 + eps) * w[c] * sigmoid(z[r][c]), width=128.
    {
        const int rows = 2;
        auto of_ = vf((size_t)rows * 128, -2.f, 2.f), zf = vf((size_t)rows * 128, -3.f, 3.f), wf = vf(128, 0.5f, 1.5f);
        Dev<float> do_(of_), dz(zf), dw(wf), dy((size_t)rows * 128);
        ok(ilu::out_rms_gate(do_, dz, dw, dy, rows, 1e-6f, nullptr) == ilu::kOk && sync_ok(),
           "ilu out_norm_kernel launch");
        std::vector<double> ref((size_t)rows * 128);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int i = 0; i < 128; ++i) ss += (double)of_[r * 128 + i] * of_[r * 128 + i];
            const double inv = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
            for (int i = 0; i < 128; ++i) {
                const double gate_v = 1.0 / (1.0 + std::exp(-(double)zf[r * 128 + i]));
                ref[r * 128 + i] = (double)of_[r * 128 + i] * inv * wf[i] * gate_v;
            }
        }
        near_vec(dy.get(), ref, 1e-4, 1e-5,
                 "ilu out_rms_gate: RMS * weight * sigmoid gate");
        ok(ilu::out_rms_gate(nullptr, dz, dw, dy, rows, 1e-6f, nullptr) == ilu::kInvalid,
           "ilu out_rms_gate rejects null o");
    }
    // conv_silu_kernel: 4-tap causal depthwise conv + SiLU with 3-deep history.
    // hist[c*3+t] for t in {0,1,2} and input x[c] with weights w[c*4+t], w[c*4+3].
    // out[c] = SiLU(sum_{t<3} hist[c*3+t]*w[c*4+t] + x[c]*w[c*4+3]).
    {
        const int C = 128, dc = 4;
        auto hist = vf((size_t)C * 3, -1.f, 1.f), x = vf(C, -1.f, 1.f), w = vf((size_t)C * dc, -1.f, 1.f);
        Dev<float> dhist(hist), dx2(x), dw(w), dout(C);
        ok(ilu::conv_silu(dhist, dx2, dw, dout, C, nullptr) == ilu::kOk && sync_ok(),
           "ilu conv_silu_kernel launch");
        std::vector<double> ref(C);
        for (int c = 0; c < C; ++c) {
            double acc = 0.0;
            for (int t = 0; t < 3; ++t) acc += (double)hist[c * 3 + t] * w[c * dc + t];
            acc += (double)x[c] * w[c * dc + 3];
            ref[c] = acc / (1.0 + std::exp(-acc));  // SiLU: acc * sigmoid(acc)
        }
        near_vec(dout.get(), ref, 1e-4, 1e-5,
                 "ilu conv_silu: 4-tap conv + SiLU matches host reference");
        ok(ilu::conv_silu(nullptr, dx2, dw, dout, C, nullptr) == ilu::kInvalid,
           "ilu conv_silu rejects null hist");
    }
}

// test_ilu_gdn_step: covers src/ilu_gdn_warp_step.cu step_kernel (uintegration01529aaa82b9 gdn scope).
// Kernel: step_kernel — warp-per-column gated-delta-net SSM step (decay, rank-1 update, readout).
// Invariant: zero state + zero v → zero output for any gate, beta, q, k (d=0, state stays zero, dot=0).
// Full numerical invariant: hk=2, hv=4, S=128, matches the double-precision host reference formula.
static void test_ilu_gdn_step() {
    const int S = 128, hk = 2, hv = 4;
    // Zero-state zero-v invariant: d=(v-sk)*beta=(0-0)*beta=0, state stays 0*dec=0, out=sum_i 0*q_i=0.
    {
        Dev<float> dstate((size_t)S * hv * S), dq((size_t)hk * S), dk((size_t)hk * S);
        Dev<float> dv((size_t)hv * S), dout((size_t)hv * S);
        // gate needs finite exp(gate) to avoid NaN; use -1.0 so dec=exp(-1)≈0.37.
        std::vector<float> gv(hv, -1.f), bv(hv, 0.5f);
        Dev<float> dgate(gv), dbeta(bv);
        ok(ilu::step(dstate, dq, dk, dv, dgate, dbeta, dout, S, hk, hv, 1.f, nullptr) == ilu::kOk && sync_ok(),
           "ilu step_kernel launch (zero-state)");
        auto outvec = dout.get();
        bool all_zero = true;
        for (float val : outvec) if (val != 0.f) { all_zero = false; break; }
        ok(all_zero, "ilu step: zero state + zero v → zero output");
    }
    // Numerical invariant: compare GPU step with double-precision host reference.
    {
        auto state = vf((size_t)S * hv * S, -0.1f, 0.1f);
        auto q = vf((size_t)hk * S, -0.5f, 0.5f), k = vf((size_t)hk * S, -0.5f, 0.5f);
        auto v = vf((size_t)hv * S, -1.f, 1.f);
        // gate values must be negative (decay strictly below 1).
        std::vector<float> gate(hv), beta_v(hv);
        for (int h = 0; h < hv; ++h) { gate[h] = -1.f - 0.1f * h; beta_v[h] = 0.5f + 0.1f * h; }
        // host double-precision reference: same gated-delta-net formula as test_ilu_gdn.cu.
        std::vector<double> rs(state.begin(), state.end()), ro((size_t)hv * S);
        for (int h = 0; h < hv; ++h) {
            const int src = h % hk;
            const double dec = std::exp((double)gate[h]);
            for (int j = 0; j < S; ++j) {
                double sk = 0.0;
                for (int i = 0; i < S; ++i) {
                    double sv = rs[((size_t)i * hv + h) * S + j] * dec;
                    rs[((size_t)i * hv + h) * S + j] = sv;
                    sk += sv * k[src * S + i];
                }
                const double d = (v[h * S + j] - sk) * beta_v[h];
                double dot = 0.0;
                for (int i = 0; i < S; ++i) {
                    double& sr = rs[((size_t)i * hv + h) * S + j];
                    sr += k[src * S + i] * d;
                    dot += sr * q[src * S + i];
                }
                ro[h * S + j] = dot;  // scale=1.0
            }
        }
        Dev<float> dstate2(state), dq2(q), dk2(k), dv2(v), dgate2(gate), dbeta2(beta_v), dout2((size_t)hv * S);
        ok(ilu::step(dstate2, dq2, dk2, dv2, dgate2, dbeta2, dout2, S, hk, hv, 1.f, nullptr) == ilu::kOk && sync_ok(),
           "ilu step_kernel numerical launch");
        near_vec(dout2.get(), ro, 1e-3, 1e-4,
                 "ilu step: output matches double-precision reference");
    }
    // Null-state rejection guard.
    {
        Dev<float> dq((size_t)hk * S), dk((size_t)hk * S), dv((size_t)hv * S);
        std::vector<float> gv(hv, -1.f), bv(hv, 0.5f);
        Dev<float> dgate(gv), dbeta(bv), dout((size_t)hv * S);
        ok(ilu::step(nullptr, dq, dk, dv, dgate, dbeta, dout, S, hk, hv, 1.f, nullptr) == ilu::kInvalid,
           "ilu step rejects null state");
    }
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("elementwise_parity: no GPU device\n"); return 2; }
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("elementwise_parity: cannot open GPU 0\n"); return 2; }
    // test_rms_norm_bf16w_inplace() removed: rms_norm_bf16w_inplace_kernel was removed from
    // ew_ops_bf16w_detail.cuh (decode_driver scope); qsa_bf16_qk_norm now uses qsa_bf16_qk_norm_kernel.
    test_ilu_gdn_prep();
    test_ilu_gdn_step();
    std::printf("elementwise_parity: checks=%ld failures=%ld\n", (long)g_checks, (long)g_fail);
    if (g_checks == 0 || g_fail != 0) { std::printf("elementwise_parity FAILED\n"); return 1; }
    std::printf("elementwise_parity PASSED\n");
    return 0;
}

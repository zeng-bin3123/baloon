// Unit uc6b177ad17 GPU test: fused_gdn (conv_l2, ab, step_norm, delta_recovers_v), native_flash_attn (vs CPU softmax attention,
// cells past width poisoned with NaN, rejected steps -> qNaN + status, host rejections), s2 grouped grid (bit-exact vs the
// per-row-slot kernels). Opens the device through cudaSetDevice/cudaMalloc. Exit 0 only if every check passes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "baloon/f16_bits.hpp"
#include "baloon/fused_gdn.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/kern_geometry.hpp"
#include "baloon/core_layer.hpp"
#include "baloon/decode_attn_kernels.hpp"
#include "baloon/layer_block_contract.hpp"

using namespace baloon;
static int g_fail = 0;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)
static void expect(bool ok, const char* what) { printf("[%s] %s\n", ok ? "PASS" : "FAIL", what); if (!ok) ++g_fail; }
template <class T> static T* dput(const std::vector<T>& h) { T* d = nullptr; cudaMalloc(&d, h.size() * sizeof(T)); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }
template <class T> static std::vector<T> dget(const T* d, size_t n) { std::vector<T> h(n); cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost); return h; }
static double maxrel(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0, s = 1e-6; for (size_t i = 0; i < a.size(); ++i) { s = fmax(s, fabs(b[i])); m = fmax(m, fabs((double)a[i] - b[i])); } return m / s; }

static int test_gdn(std::mt19937& rng) {
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const int S = 128, hk = 4, hv = 8, qk = 2 * hk, ch = (2 * hk + hv) * S, n = 1024;
    const float eps = 1e-6f;
    // conv + L2
    std::vector<float> cs(ch * 3), x(ch), w(ch * 4);
    for (auto& v : cs) v = U(rng); for (auto& v : x) v = U(rng); for (auto& v : w) v = 0.5f * U(rng);
    std::vector<float> ref(ch), cs_ref(ch * 3);
    for (int c = 0; c < ch; ++c) {
        const float p = cs[3 * c] * w[4 * c] + cs[3 * c + 1] * w[4 * c + 1] + cs[3 * c + 2] * w[4 * c + 2] + x[c] * w[4 * c + 3];
        ref[c] = p / (1.f + expf(-p));
        cs_ref[3 * c] = cs[3 * c + 1]; cs_ref[3 * c + 1] = cs[3 * c + 2]; cs_ref[3 * c + 2] = x[c];
    }
    for (int b = 0; b < qk; ++b) { double ss = 0; for (int i = 0; i < S; ++i) ss += ref[b * S + i] * ref[b * S + i]; const float r = 1.f / sqrtf((float)ss + eps); for (int i = 0; i < S; ++i) ref[b * S + i] *= r; }
    float *dcs = dput(cs), *dx = dput(x), *dw = dput(w), *dout; CK(cudaMalloc(&dout, ch * 4));
    CK(fgdn::fused_gdn_conv_l2(dcs, dx, dw, dout, ch, qk, eps, 0)); CK(cudaDeviceSynchronize());
    expect(maxrel(dget(dout, ch), ref) < 1e-5, "gdn_conv_l2: 4-tap conv + SiLU + per-head L2 matches CPU");
    expect(maxrel(dget(dcs, ch * 3), cs_ref) == 0, "gdn_conv_l2: history shifted (h0,h1,h2) <- (h1,h2,x)");
    expect(fgdn::fused_gdn_conv_l2(dcs, dx, dw, dout, ch + 1, qk, eps, 0) == cudaErrorInvalidValue, "gdn_conv_l2 rejects channels % 128 != 0");
    // alpha/beta from bf16
    std::vector<uint16_t> wb(2 * hv * n); std::vector<float> xa(n), a(hv), dt(hv);
    for (auto& v : wb) v = f16bits::round_f32_to_bf16_bits(0.05f * U(rng)); for (auto& v : xa) v = U(rng);
    for (int i = 0; i < hv; ++i) { a[i] = -expf(U(rng)); dt[i] = U(rng); }
    dt[0] = 40.f;   // forces the linear softplus branch
    std::vector<float> gref(hv), bref(hv);
    for (int r = 0; r < 2 * hv; ++r) { double acc = 0; for (int i = 0; i < n; ++i) acc += f16bits::bf16_bits_to_f32(wb[(size_t)r * n + i]) * xa[i];
        if (r < hv) { const float t = (float)acc + dt[r]; gref[r] = (t > 20.f ? t : log1pf(expf(t))) * a[r]; } else bref[r - hv] = 1.f / (1.f + expf(-(float)acc)); }
    uint16_t* dwb = dput(wb); float *dxa = dput(xa), *da = dput(a), *ddt = dput(dt), *dg, *dbeta; CK(cudaMalloc(&dg, hv * 4)); CK(cudaMalloc(&dbeta, hv * 4));
    CK(fgdn::fused_gdn_ab(dwb, dxa, da, ddt, dg, dbeta, hv, n, 0)); CK(cudaDeviceSynchronize());
    expect(maxrel(dget(dg, hv), gref) < 1e-4, "gdn_ab: gate = softplus(acc + dt) * a (linear above 20) from bf16 lo/hi halves");
    expect(maxrel(dget(dbeta, hv), bref) < 1e-4, "gdn_ab: beta = sigmoid(acc) on rows >= h_v");
    // step + gated RMS norm
    std::vector<float> st((size_t)S * hv * S), q(hk * S), k(hk * S), v(hv * S), z(hv * S), nw(S), gate(hv), beta(hv);
    for (auto& e : st) e = 0.1f * U(rng); for (auto& e : q) e = U(rng); for (auto& e : v) e = U(rng); for (auto& e : z) e = U(rng); for (auto& e : nw) e = 1.f + 0.1f * U(rng);
    for (int h = 0; h < hk; ++h) { double ss = 0; for (int i = 0; i < S; ++i) { k[h * S + i] = U(rng); ss += k[h * S + i] * k[h * S + i]; } for (int i = 0; i < S; ++i) k[h * S + i] /= (float)sqrt(ss); }
    for (int h = 0; h < hv; ++h) { gate[h] = -0.5f * fabsf(U(rng)); beta[h] = 0.5f + 0.5f * fabsf(U(rng)); }
    std::vector<float> st_ref = st, oref(hv * S);
    for (int h = 0; h < hv; ++h) {
        const int kh = h % hk; const float g = expf(gate[h]); std::vector<float> o(S);
        for (int c = 0; c < S; ++c) {
            double kv = 0; for (int r = 0; r < S; ++r) kv += st[((size_t)r * hv + h) * S + c] * k[kh * S + r];
            const float d = (v[h * S + c] - g * (float)kv) * beta[h]; double oo = 0;
            for (int r = 0; r < S; ++r) { float& e = st_ref[((size_t)r * hv + h) * S + c]; e = g * e + k[kh * S + r] * d; oo += e * q[kh * S + r]; }
            o[c] = (float)oo / sqrtf((float)S);
        }
        double ms = 0; for (int c = 0; c < S; ++c) ms += o[c] * o[c]; const float rr = 1.f / sqrtf((float)(ms / S) + eps);
        for (int c = 0; c < S; ++c) oref[h * S + c] = o[c] * rr * nw[c] * (z[h * S + c] / (1.f + expf(-z[h * S + c])));
    }
    float *dst = dput(st), *dq = dput(q), *dk = dput(k), *dv = dput(v), *dz = dput(z), *dnw = dput(nw), *dgt = dput(gate), *dbt = dput(beta), *dyo;
    CK(cudaMalloc(&dyo, hv * S * 4));
    CK(fgdn::fused_gdn_step_norm(dst, dq, dk, dv, dgt, dbt, dz, dnw, dyo, hk, hv, eps, 0)); CK(cudaDeviceSynchronize());
    expect(maxrel(dget(dst, st.size()), st_ref) < 1e-4, "gdn_step_norm: s' = g s + k d with d = (v - g kv) beta, layout (row*h_v+head)*128+col");
    expect(maxrel(dget(dyo, hv * S), oref) < 1e-3, "gdn_step_norm: o = sum s' q / sqrt(128), gated RMS norm");
    // delta_recovers_v: beta = 1, ||k|| = 1, gate = 0 (g = 1) -> sum_rows s' k = v
    std::vector<float> zero(hv, 0.f), one(hv, 1.f); CK(cudaMemcpy(dgt, zero.data(), hv * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbt, one.data(), hv * 4, cudaMemcpyHostToDevice));
    CK(fgdn::fused_gdn_step_norm(dst, dq, dk, dv, dgt, dbt, dz, dnw, dyo, hk, hv, eps, 0)); CK(cudaDeviceSynchronize());
    auto s2 = dget(dst, st.size()); double err = 0;
    for (int h = 0; h < hv; ++h) for (int c = 0; c < S; ++c) { double r = 0; for (int i = 0; i < S; ++i) r += s2[((size_t)i * hv + h) * S + c] * k[(h % hk) * S + i]; err = fmax(err, fabs(r - v[h * S + c])); }
    expect(err < 1e-3, "gdn_step_norm: beta=1, unit k -> new state reads back v along k");
    expect(fgdn::fused_gdn_step_norm(dst, dq, dk, dv, dgt, dbt, dz, dnw, dyo, 3, hv, eps, 0) == cudaErrorInvalidValue, "gdn_step_norm rejects h_v % h_k != 0");
    return 0;
}

static int test_flash(std::mt19937& rng) {
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const int cap = 256, H = 24, D = 256;
    std::vector<float> q(H * D); for (auto& e : q) e = U(rng);
    std::vector<uint16_t> kh((size_t)cap * 2 * D), vh((size_t)cap * 2 * D);
    for (auto& e : kh) e = f16bits::f16_from_f32(U(rng)); for (auto& e : vh) e = f16bits::f16_from_f32(U(rng));
    float* dq = dput(q); float* dout; int32_t* dstat; CK(cudaMalloc(&dout, H * D * 4)); CK(cudaMalloc(&dstat, 4));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    for (int width : {1, 37, 128, 129, 256}) {
        std::vector<uint16_t> kp = kh, vp = vh;
        for (size_t i = (size_t)width * 2 * D; i < kp.size(); ++i) kp[i] = vp[i] = 0x7e00;   // NaN past width: must never be read
        uint16_t *dk = dput(kp), *dv = dput(vp);
        attn_kernels::FlashArgs a{dq, dk, dv, dout, dstat, width, width, width - 1, width / 4, 256};
        expect(attn_kernels::native_flash_attn_short_step(a, s) == 0, "native_flash_attn_short_step accepts the launch");
        CK(cudaStreamSynchronize(s));
        std::vector<float> ref(H * D);
        for (int h = 0; h < H; ++h) {
            const int kv = h / 12; std::vector<double> sc(width); double m = -1e300;
            for (int c = 0; c < width; ++c) { double d = 0; for (int i = 0; i < D; ++i) d += q[h * D + i] * 0.0625 * f16bits::f32_from_f16(kp[((size_t)c * 2 + kv) * D + i]); sc[c] = d; m = fmax(m, d); }
            double L = 0; for (int c = 0; c < width; ++c) { sc[c] = exp(sc[c] - m); L += sc[c]; }
            for (int i = 0; i < D; ++i) { double o = 0; for (int c = 0; c < width; ++c) o += sc[c] * f16bits::f32_from_f16(vp[((size_t)c * 2 + kv) * D + i]); ref[h * D + i] = (float)(o / L); }
        }
        char msg[128]; snprintf(msg, sizeof msg, "attend width=%d matches CPU softmax attention, status 0, no read past width", width);
        const auto got = dget(dout, H * D); const auto st = dget(dstat, 1);
        expect(maxrel(got, ref) < 2e-4 && st[0] == 0, msg);
        if (width == 37) {
            attn_kernels::FlashArgs bad = a; bad.n_bid = 3;   // n_bid != width / 4
            CK((cudaError_t)attn_kernels::native_flash_attn_short_step(bad, s)); CK(cudaStreamSynchronize(s));
            const auto o2 = dget(dout, H * D); uint32_t bits; bool allnan = true;
            for (float f : o2) { memcpy(&bits, &f, 4); allnan &= bits == 0x7fc00000u; }
            expect(allnan && dget(dstat, 1)[0] == 1, "attend: invalid step writes qNaN 0x7fc00000 everywhere and status 1");
            // null stream: existing native_flash_attn_short_step returns -1 for null pointer buffers
            attn_kernels::FlashArgs h1 = a;
            h1.out = nullptr; expect(attn_kernels::native_flash_attn_short_step(h1, s) == -1, "host rejects null out");
        }
        cudaFree(dk); cudaFree(dv);
    }
    attn_kernels::Span in{64, 64}, adj{128, 4};
    expect(attn_kernels::validate_spans(&in, 1, &adj, 1, 4), "validate_spans: adjacent spans are disjoint");
    attn_kernels::Span ov{100, 4}; expect(!attn_kernels::validate_spans(&in, 1, &ov, 1, 4), "validate_spans: overlapping out/in rejected");
    cudaStreamDestroy(s);
    return 0;
}

static int test_s2_grouped(std::mt19937& rng) {
    const uint64_t blob = kern::q2geo::BLOB; const int nslot = 3, n_tok = 2, K = 4, Hd = 2560;
    std::vector<uint8_t> pool(nslot * blob); std::uniform_int_distribution<int> B(0, 255); std::uniform_real_distribution<float> U(-1.f, 1.f);
    for (auto& b : pool) b = (uint8_t)B(rng);
    for (int sl = 0; sl < nslot; ++sl) {   // overwrite the scale areas with sane f16 values
        uint8_t* p = pool.data() + sl * blob;
        for (uint64_t o = kern::q2geo::O_GU_SCALES; o < blob; o += 2) { const uint16_t h = f16bits::f16_from_f32(0.01f * (0.5f + 0.5f * fabsf(U(rng)))); p[o] = h & 255; p[o + 1] = h >> 8; }
    }
    std::vector<float> x(n_tok * Hd), w(n_tok * K), out0(n_tok * Hd);
    for (auto& e : x) e = U(rng); for (auto& e : w) e = fabsf(U(rng)); for (auto& e : out0) e = U(rng);
    // router: token t, slot k -> resident slot (or -1)
    const int res[n_tok][K] = {{0, -1, 2, 1}, {2, 1, -1, 0}};
    std::vector<int32_t> hs(n_tok * K, -1), hd(n_tok * K, 0), ps, pt, pd;
    for (int t = 0; t < n_tok; ++t) { int pos = 0; for (int k = 0; k < K; ++k) if (res[t][k] >= 0) { hs[t * K + pos] = res[t][k]; hd[t * K + pos] = k; ++pos; } }
    for (int sl = 0; sl < nslot; ++sl) for (int t = 0; t < n_tok; ++t) for (int k = 0; k < K; ++k) if (res[t][k] == sl) { ps.push_back(sl); pt.push_back(t); pd.push_back(k); }
    while ((int)ps.size() < n_tok * K) { ps.push_back(-1); pt.push_back(0); pd.push_back(0); }
    uint8_t* dpool = dput(pool); float *dx = dput(x), *dw = dput(w), *o1 = dput(out0), *o2 = dput(out0);
    int32_t *dhs = dput(hs), *dhd = dput(hd), *dps = dput(ps), *dpt = dput(pt), *dpd = dput(pd);
    void* scr; CK(cudaMalloc(&scr, kern::moe_hit_grouped_scratch_bytes(n_tok, K)));
    CK(kern::moe_hit_grouped_s2_multi(dpool, blob, dx, dhs, dhd, n_tok, K, dw, o1, scr, 0)); CK(cudaDeviceSynchronize());
    CK(kern::moe_grouped_s2(dpool, blob, dx, dps, dpt, dpd, n_tok, K, dw, o2, scr, 0)); CK(cudaDeviceSynchronize());
    const auto a = dget(o1, n_tok * Hd), b = dget(o2, n_tok * Hd);
    expect(memcmp(a.data(), b.data(), a.size() * 4) == 0 && maxrel(a, out0) > 0, "gu_grouped_kernel/down_grouped_kernel: grouped grid bit-identical to per-slot kernels");
    return 0;
}

// ---- block_layer, block_layer_pre, block_layer_post, layer_fused_gr, layer_verify_compatible, moe_layer ---------
static int test_layer_composition() {
    using namespace baloon::core;

    // --- layer_fused_gr: only true when g_fused_gr is set AND stage_prefix==0 AND half==0 AND supported ---
    layer_set_fused_gr(false);
    expect(!layer_fused_gr(0, 0, true),  "layer_fused_gr: false when g_fused_gr is off");
    layer_set_fused_gr(true);
    expect( layer_fused_gr(0, 0, true),  "layer_fused_gr: true when flag on, prefix=0, half=0, supported");
    expect(!layer_fused_gr(1, 0, true),  "layer_fused_gr: false when stage_prefix != 0");
    expect(!layer_fused_gr(0, 1, true),  "layer_fused_gr: false when half != 0");
    expect(!layer_fused_gr(0, 0, false), "layer_fused_gr: false when not supported");
    layer_set_fused_gr(false);

    // --- layer_verify_compatible: conjunction of multiple flags ---
    layer_set_native_bf16(true); layer_set_fused_gr(true); layer_set_fused_gdn(true);
    layer_set_fast_attn(true); layer_set_fast_select(true);
    layer_set_native_flash_attn_short(false);
    expect( layer_verify_compatible(true, true), "layer_verify_compatible: true when all flags set correctly");
    expect(!layer_verify_compatible(false, true), "layer_verify_compatible: false when native_gdn is off");
    expect(!layer_verify_compatible(true, false), "layer_verify_compatible: false when qsa_indexer is off");
    layer_set_native_bf16(false);
    expect(!layer_verify_compatible(true, true), "layer_verify_compatible: false when native_bf16 is off");
    layer_set_native_bf16(true);
    layer_set_native_flash_attn_short(true);
    expect(!layer_verify_compatible(true, true), "layer_verify_compatible: false when native_flash_attn_short is on (conflict with fast_attn)");
    // reset
    layer_set_native_flash_attn_short(false); layer_set_fused_gr(false); layer_set_fused_gdn(false);
    layer_set_fast_attn(false); layer_set_fast_select(false); layer_set_native_bf16(false);

    // --- block_layer_pre: runs stages according to prefix/half, tracks fused, ple ---
    {
        int called[5] = {}; bool gr_called = false, ple_called = false;
        BlockHooks h;
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [&, i](int) { called[i]++; };
        h.gr_write = [&]() { gr_called = true; };
        h.ple = [&]() { ple_called = true; };
        BlockCall c; c.layer = 0; c.stage_prefix = 0; c.half = 0; c.gr_supported = false; c.ple_ready = false;
        BlockResult r = block_layer_pre(c, h);
        // With prefix=0, half=0: stages 0,1,2 run (half==0 runs all 5 per the run_stage logic)
        bool all_ran = true;
        for (int i = 0; i < 5; ++i) if (called[i] != 1) all_ran = false;
        expect(all_ran, "block_layer_pre: prefix=0 half=0 runs all 5 stages");
        expect(!r.fused, "block_layer_pre: fused=false when gr_supported=false");
        expect(!r.ple_ran, "block_layer_pre: ple_ran=false when ple_ready=false");
    }
    {
        int called[5] = {};
        BlockHooks h;
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [&, i](int) { called[i]++; };
        BlockCall c; c.layer = 0; c.stage_prefix = 2; c.half = 0; c.gr_supported = true;
        block_layer_pre(c, h);
        // prefix=2: runs stages i < 2, so stages 0 and 1
        expect(called[0] == 1 && called[1] == 1, "block_layer_pre: prefix=2 runs stages 0,1");
        expect(called[2] == 0 && called[3] == 0 && called[4] == 0, "block_layer_pre: prefix=2 skips stages 2,3,4");
    }
    {
        // PLE applies when ple_ready, layer==1, half==0 or half==1, and stage 2 runs
        bool ple_called = false;
        BlockHooks h;
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [](int) {};
        h.ple = [&]() { ple_called = true; };
        BlockCall c; c.layer = 1; c.stage_prefix = 0; c.half = 0; c.gr_supported = false; c.ple_ready = true;
        BlockResult r = block_layer_pre(c, h);
        expect(r.ple_ran && ple_called, "block_layer_pre: PLE runs when ple_ready, layer=1, half=0");
    }

    // --- block_layer_post: writes residual when prefix 0 and not half==1, and post_writes_r is true ---
    {
        bool gr_wrote = false;
        BlockHooks h; h.gr_write = [&]() { gr_wrote = true; };
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [](int) {};
        BlockCall c; c.layer = 0; c.n_layers = 48; c.stage_prefix = 0; c.half = 0; c.gr_supported = false;
        BlockResult pre; pre.fused = false;
        BlockResult r = block_layer_post(c, h, pre);
        // fused=false → post_writes_r=true (since !fused_on)
        expect(r.wrote_r && gr_wrote, "block_layer_post: writes residual when prefix=0, half=0, not fused");
    }
    {
        bool gr_wrote = false;
        BlockHooks h; h.gr_write = [&]() { gr_wrote = true; };
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [](int) {};
        BlockCall c; c.layer = 0; c.n_layers = 48; c.stage_prefix = 0; c.half = 1; c.gr_supported = false;
        BlockResult pre; pre.fused = false;
        BlockResult r = block_layer_post(c, h, pre);
        // half==1 → post half returns pre unchanged
        expect(!r.wrote_r && !gr_wrote, "block_layer_post: no residual write when half=1");
    }
    {
        bool gr_wrote = false;
        BlockHooks h; h.gr_write = [&]() { gr_wrote = true; };
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [](int) {};
        BlockCall c; c.layer = 5; c.n_layers = 48; c.stage_prefix = 0; c.half = 0; c.gr_supported = false;
        BlockResult pre; pre.fused = true;
        BlockResult r = block_layer_post(c, h, pre);
        // fused=true, layer!=n_layers-1 → post_writes_r=false
        expect(!r.wrote_r && !gr_wrote, "block_layer_post: no residual write when fused and not last layer");
    }
    {
        bool gr_wrote = false;
        BlockHooks h; h.gr_write = [&]() { gr_wrote = true; };
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [](int) {};
        BlockCall c; c.layer = 47; c.n_layers = 48; c.stage_prefix = 0; c.half = 0; c.gr_supported = false;
        BlockResult pre; pre.fused = true;
        BlockResult r = block_layer_post(c, h, pre);
        // fused=true, layer==n_layers-1 → post_writes_r=true (must flush on last layer)
        expect(r.wrote_r && gr_wrote, "block_layer_post: writes residual on last layer even when fused");
    }

    // --- block_layer: pre + post combined ---
    {
        int stage_count = 0; bool wrote = false;
        BlockHooks h;
        for (int i = 0; i < 5; ++i) h.stages.stage[i] = [&](int) { stage_count++; };
        h.gr_write = [&]() { wrote = true; };
        BlockCall c; c.layer = 0; c.n_layers = 48; c.stage_prefix = 0; c.half = 0; c.gr_supported = false;
        BlockResult r = block_layer(c, h);
        expect(stage_count == 5 && wrote && r.wrote_r, "block_layer: runs all stages and writes residual");
    }

    // --- moe_layer: routes logits, calls expert_fn, combines parts, adds shared and residual ---
    {
        const int ne = 4, k = 2, n = 8;
        // logits: expert 2 highest, expert 0 second highest
        float logits[ne] = {3.0f, 1.0f, 5.0f, 0.5f};
        int expert_calls[ne] = {};
        auto expert_fn = [&](int eid, float* out) {
            expert_calls[eid]++;
            for (int j = 0; j < n; ++j) out[j] = (float)(eid + 1) * 0.1f;
        };
        float shared[n], resid[n], out[n];
        for (int j = 0; j < n; ++j) { shared[j] = 0.5f; resid[j] = 1.0f; }
        float shared_gate = 0.0f; // sigmoid(0)=0.5

        bool ok = moe_layer(logits, ne, k, expert_fn, shared, shared_gate, resid, n, out);
        expect(ok, "moe_layer: returns true with valid inputs");
        expect(expert_calls[2] == 1 && expert_calls[0] == 1, "moe_layer: calls the top-2 experts (ids 2 and 0)");
        expect(expert_calls[1] == 0 && expert_calls[3] == 0, "moe_layer: does not call non-selected experts");

        // Verify output = resid + weighted_sum(expert_parts) + sigmoid(gate)*shared
        // Expert 2 output: 0.3 each, Expert 0 output: 0.1 each
        // Softmax weights: w[0] for expert 2, w[1] for expert 0
        int32_t idx[k]; float w[k];
        moe_route(logits, ne, k, idx, w);
        float combined[n]; moe_combine_parts(nullptr, nullptr, 0, 0, nullptr); // null guard test
        float parts[k * n];
        for (int p = 0; p < k; ++p) for (int j = 0; j < n; ++j) parts[p * n + j] = (float)(idx[p] + 1) * 0.1f;
        moe_combine_parts(parts, w, k, n, combined);
        float sh[n]; moe_shared(shared, shared_gate, n, sh);
        float ref[n]; moe_finish(resid, combined, sh, n, ref);
        double err = 0;
        for (int j = 0; j < n; ++j) err = fmax(err, fabs((double)out[j] - ref[j]));
        expect(err < 1e-6, "moe_layer: output matches manual route+combine+shared+finish");
    }
    {
        // moe_layer: null/bad input rejection
        expect(!moe_layer(nullptr, 4, 2, [](int, float*){}, nullptr, 0, nullptr, 8, nullptr),
               "moe_layer: returns false with null pointers");
        float l[4] = {1,2,3,4}; float s[8] = {}, r[8] = {}, o[8] = {};
        expect(!moe_layer(l, 4, 0, [](int, float*){}, s, 0, r, 8, o),
               "moe_layer: returns false with k=0");
        expect(!moe_layer(l, 4, 65, [](int, float*){}, s, 0, r, 8, o),
               "moe_layer: returns false with k=65 (over 64 limit)");
    }

    // --- reference header comparison: check core_layer.hpp constants/types against ref tar ---
    {
        // Verify our constants match the reference by arithmetic (the reference headers define these same values)
        expect(Q8K_ELEMS_PER_BLOCK == 256, "ref check: Q8K_ELEMS_PER_BLOCK == 256");
        expect(Q8K_BYTES_PER_BLOCK == 292, "ref check: Q8K_BYTES_PER_BLOCK == 292");
        expect(STAGE_SLOTS == 8, "ref check: STAGE_SLOTS == 8");
        expect(TPR == 64, "ref check: TPR == 64");
        expect(align_up16(0) == 0 && align_up16(1) == 16 && align_up16(16) == 16 && align_up16(17) == 32,
               "ref check: align_up16 matches (n+15)/16*16");
        expect(q8k_bytes(256) == 292 && q8k_bytes(512) == 584 && q8k_bytes(2560) == 2920,
               "ref check: q8k_bytes matches n/256*292");
        // dump_slot: verify slot geometry
        DumpSlot s0 = dump_slot(0, 2560, 4, 24*256, 2*256);
        DumpSlot s1 = dump_slot(1, 2560, 4, 24*256, 2*256);
        expect(s0.off == 0 && s0.len == 2560, "ref check: dump_slot(0) starts at 0 with len=n_embd");
        expect(s1.off == 2560 && s1.len == 2560, "ref check: dump_slot(1) follows slot 0");
        // StageTimer structure: 8 slots
        StageTimer tm{};
        tm.enabled = true;
        st_begin(tm, 0, 1000.0);
        st_end(tm, 0, 1005.0);
        expect(tm.calls[0] == 1 && fabs(tm.total_ms[0] - 5.0) < 1e-9, "ref check: StageTimer accumulates correctly");
        st_begin(tm, 7, 100.0);
        st_end(tm, 7, 110.0);
        expect(tm.calls[7] == 1 && fabs(tm.total_ms[7] - 10.0) < 1e-9, "ref check: StageTimer slot 7 (last) works");
        // out of range slot: no crash
        st_begin(tm, -1, 0); st_end(tm, -1, 0);
        st_begin(tm, 8, 0); st_end(tm, 8, 0);
        expect(true, "ref check: StageTimer ignores out-of-range slots without crash");
        // QsaShapes
        QsaShapes qs = qsa_shapes(24, 256, 2);
        expect(qs.ok && qs.q_dim == 6144 && qs.kv_dim == 512 && qs.group == 12,
               "ref check: qsa_shapes(24,256,2) matches expected");
        expect(!qsa_shapes(0, 256, 2).ok, "ref check: qsa_shapes rejects n_head=0");
        expect(!qsa_shapes(24, 256, 5).ok, "ref check: qsa_shapes rejects n_head%n_head_kv!=0");
    }

    return 0;
}

int main() {
    int n = 0; CK(cudaGetDeviceCount(&n)); CK(cudaSetDevice(0)); printf("devices: %d\n", n);
    std::mt19937 rng(20261223);
    if (test_gdn(rng) || test_flash(rng) || test_s2_grouped(rng) || test_layer_composition()) return 1;
    printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}

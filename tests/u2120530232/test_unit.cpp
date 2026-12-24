// test_unit.cpp - host checks of unit u2120530232: the per-layer expert table, the AVX-512 decision, the Q2_0 kernel's
// quantizer and dispatch, the i-quant rows' token grouping, and the pool's native phases, fallbacks and affinity.
// `--force-avx2` (run with REF_FORCE_AVX2=1) checks that the forced AVX2 path is taken and computes the same rows.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "baloon/cpu_expert_layout.hpp"
#include "baloon/cpu_native_expert.hpp"
#include "baloon/kern_cpu_pool.hpp"
#include "synth_blob.hpp"

using namespace baloon;
using namespace baloon::kern;

static int g_checks = 0, g_fail = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

static u2120530232::Rng rng(99);

// ---------------------------------------------------------------- the expert table
static void test_table() {
    const ExpertTableLayout fb = expert_layout(48, 512);
    CHECK(!fb.native && fb.total == 48ull * 512 * q2geo::BLOB && fb.max_blob == q2geo::BLOB);
    CHECK(fb.expert_off(3, 7) == 3ull * 512 * q2geo::BLOB + 7ull * q2geo::BLOB);
    NativeFmt a, b;
    CHECK(native_fmt(16, 42, 2560, 640, &a) && native_fmt(42, 42, 2560, 640, &b));
    const uint64_t E = 4, A = a.bytes, B = b.bytes;
    auto line = [](int l, int gt, int dt, uint64_t off, uint64_t blob, const std::string& tail = "") {
        return std::to_string(l) + " " + std::to_string(gt) + " " + std::to_string(dt) + " " + std::to_string(off) + " " + std::to_string(blob) + tail + "\n";
    };
    std::string err;
    ExpertTableLayout t;
    // v1, lines out of order are fine: the offsets are checked in layer order
    std::string v1 = "# table\n" + line(1, 42, 42, A * E, B) + line(0, 16, 42, 0, A);
    CHECK(expert_layout_parse(v1, 2, (int64_t)E, 2560, 640, t, err));
    CHECK(t.native && t.version == 1 && t.total == A * E + B * E && t.max_blob == std::max(A, B) && t.gu_type[0] == 16 && t.d_type[0] == 42);
    // v2: GGUF offsets at 3l + k
    std::string v2 = line(0, 16, 42, 0, A, " 10 20 30") + line(1, 42, 42, A * E, B, " 40 50 60");
    CHECK(expert_layout_parse(v2, 2, (int64_t)E, 2560, 640, t, err) && t.version == 2 && t.gguf_off.size() == 6 && t.gguf_off[3 * 1 + 2] == 60 && t.gguf_off[1] == 20);
    // v3: shard file per layer
    std::string v3 = line(0, 16, 42, 0, A, " 1 2 3 s0.gguf") + line(1, 42, 42, A * E, B, " 4 5 6 s1.gguf");
    CHECK(expert_layout_parse(v3, 2, (int64_t)E, 2560, 640, t, err) && t.version == 3 && t.shard[1] == "s1.gguf");
    // refusals
    CHECK(!expert_layout_parse(line(-1, 16, 42, 0, A) + line(1, 42, 42, A * E, B), 2, (int64_t)E, 2560, 640, t, err));   // negative layer
    CHECK(!expert_layout_parse(line(0, 16, 42, 0, A) + line(2, 42, 42, A * E, B), 2, (int64_t)E, 2560, 640, t, err));    // layer == n_layers
    CHECK(!expert_layout_parse(line(0, 16, 42, 0, A + 1) + line(1, 42, 42, (A + 1) * E, B), 2, (int64_t)E, 2560, 640, t, err));   // blob mismatch
    CHECK(!expert_layout_parse(line(0, 16, 42, 0, A) + line(1, 42, 42, A * E + 64, B), 2, (int64_t)E, 2560, 640, t, err));  // gap
    CHECK(!expert_layout_parse(line(0, 16, 42, 0, A), 2, (int64_t)E, 2560, 640, t, err));                                     // missing layer
    CHECK(err.find("missing") != std::string::npos);
    CHECK(!expert_layout_parse(line(0, 16, 42, 0, A) + line(0, 16, 42, 0, A), 1, (int64_t)E, 2560, 640, t, err));            // repeated layer
    CHECK(!expert_layout_parse(line(0, 16, 42, 0, A) + line(1, 42, 42, A * E, B, " 1 2 3"), 2, (int64_t)E, 2560, 640, t, err));   // mixed versions
    CHECK(!t.native && t.n_layers == 0);   // out reset on refusal
    // no table file: the fallback
    CHECK(expert_layout_load("/nonexistent-dir-u2120530232", 2, 512, 2560, 640, t, err) && !t.native && t.total == 2ull * 512 * q2geo::BLOB);
}

// ---------------------------------------------------------------- the AVX-512 decision
static void test_avx512_decision() {
    CHECK(!avx512_decision(true, 7, 1u << 27, 0xE7, true));     // REF_FORCE_AVX2=1
    CHECK(!avx512_decision(false, 7, 1u << 27, 7, true));       // OS saves x87/SSE/AVX only
    CHECK(!avx512_decision(false, 6, 1u << 27, 0xE7, true));    // no leaf 7
    CHECK(!avx512_decision(false, 7, 0, 0xE7, true));           // no OSXSAVE
    CHECK(!avx512_decision(false, 7, 1u << 27, 0xE7, false));   // a feature missing
    CHECK(avx512_decision(false, 7, 1u << 27, 0xE7, true));     // full support
    CHECK(cpu_avx512_ok() == (!force_avx2_env() && cpu_features().usable()));
    CpuFeatures f; f.avx2 = f.avx512f = f.avx512bw = f.avx512vl = f.avx512_vbmi = true; f.avx512_vnni = false;
    CHECK(!f.usable() && std::strstr(f.reason(), "VNNI") != nullptr);   // the missing feature is named
    f.avx512_vnni = true; f.avx512_vbmi = false;
    CHECK(std::strstr(f.reason(), "VBMI") != nullptr);
}

// ---------------------------------------------------------------- Q2_0 rows and the quantizer
static void quant(const float* x, uint32_t n, std::vector<int8_t>& q, std::vector<float>& d, std::vector<int32_t>& hx) {
    q.resize(n); d.resize(n / 32); hx.resize(n / 32);
    act_quant_any(x, n, q.data(), d.data(), hx.data());
}
static void test_q2_rows() {
    // ties go away from zero: amax 127 -> s = 1, 2.5 -> 3, -2.5 -> -3; clamp guard keeps |q| <= 127
    std::vector<float> x(32, 0.f);
    x[0] = 127.f; x[1] = 2.5f; x[2] = -2.5f; x[3] = 1.4f;
    std::vector<int8_t> q, q2(32); std::vector<float> d, d2(1); std::vector<int32_t> hx, hx2(1);
    quant(x.data(), 32, q, d, hx);
    CHECK(q[0] == 127 && q[1] == 3 && q[2] == -3 && q[3] == 1 && d[0] == 1.f && hx[0] == 127 + 3 - 3 + 1);
    act_quant_q8_1_avx2(x.data(), 32, q2.data(), d2.data(), hx2.data());
    CHECK(std::memcmp(q.data(), q2.data(), 32) == 0 && d[0] == d2[0] && hx[0] == hx2[0]);   // AVX2 form bit-identical
    // AVX-512 and AVX2 Q2_0 rows compute the same rows (GGUF blocks: fp16 d + 16 code bytes per 64 weights)
    const uint32_t nb = 2560 / 64, rows = 64, nt = 3;
    std::vector<uint8_t> w((size_t)rows * nb * 18);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)rng.next();
    for (uint32_t r = 0; r < rows; ++r) for (uint32_t b = 0; b < nb; ++b) {
        const uint16_t h = u2120530232::synth_scale(rng.next());
        uint8_t* p = &w[((size_t)r * nb + b) * 18]; p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8);
    }
    std::vector<float> xa((size_t)nt * 2560);
    for (float& v : xa) v = rng.unit();
    std::vector<int8_t> qa((size_t)nt * 2560); std::vector<float> da((size_t)nt * 80); std::vector<int32_t> ha((size_t)nt * 80);
    for (uint32_t t = 0; t < nt; ++t) act_quant_any(&xa[(size_t)t * 2560], 2560, &qa[(size_t)t * 2560], &da[(size_t)t * 80], &ha[(size_t)t * 80]);
    std::vector<float> o1((size_t)nt * rows), o2((size_t)nt * rows), o3((size_t)nt * rows);
    q2_0_gguf_rows_multi_avx2(w.data(), 0, rows, nb, nt, qa.data(), 2560, da.data(), ha.data(), 80, o2.data(), rows);
    CHECK(q2_rows_any(w.data(), 0, rows, nb, nt, qa.data(), 2560, da.data(), ha.data(), 80, o3.data(), rows));
    double num = 0, den = 0;
    if (cpu_features().usable()) {
        q2_0_gguf_rows_multi(w.data(), 0, rows, nb, nt, qa.data(), 2560, da.data(), ha.data(), 80, o1.data(), rows);
        for (size_t i = 0; i < o1.size(); ++i) { num += std::fabs(o1[i] - o2[i]); den += std::fabs(o2[i]); }
        CHECK(num <= 1e-5 * den);
    }
    num = den = 0;
    for (size_t i = 0; i < o3.size(); ++i) { num += std::fabs(o3[i] - o2[i]); den += std::fabs(o2[i]); }
    CHECK(num <= 1e-5 * den);   // the dispatch changes the speed, not the rows
}

// ---------------------------------------------------------------- the S2 kernel: oracle mode and multi-token dispatch
static void test_oracle_multi() {
    if (!cpu_features().usable()) return;
    const auto blob = u2120530232::make_blob(77);
    std::vector<float> x(3 * H), multi(3 * H), one(H);
    for (float& v : x) v = rng.unit();
    auto s = std::make_unique<ExpertScratch>(); auto sm = std::make_unique<ExpertScratchMulti>();
    expert_set_oracle_q8_0(true);
    s2_expert_vnni_multi(blob.data(), x.data(), 3, multi.data(), *sm);   // oracle: falls back to one token at a time
    for (uint32_t t = 0; t < 3; ++t) {
        s2_expert_scalar(blob.data(), x.data() + (size_t)t * H, one.data());
        CHECK(std::memcmp(one.data(), multi.data() + (size_t)t * H, H * 4) == 0);
    }
    expert_set_oracle_q8_0(false);
}

// ---------------------------------------------------------------- synthetic i-quant codebooks
struct Grids {
    std::vector<uint64_t> g2xxs = std::vector<uint64_t>(256), g2xs = std::vector<uint64_t>(512), g2s = std::vector<uint64_t>(1024);
    std::vector<uint32_t> g3xxs = std::vector<uint32_t>(256), g3s = std::vector<uint32_t>(512);
    Grids() {
        const uint8_t m2[3] = {8, 25, 43};
        for (auto* v : {&g2xxs, &g2xs, &g2s})
            for (auto& e : *v) { uint64_t g = 0; for (int k = 0; k < 8; ++k) g |= (uint64_t)m2[rng.next() % 3] << (8 * k); e = g; }
        for (auto* v : {&g3xxs, &g3s})
            for (auto& e : *v) { uint32_t g = 0; for (int k = 0; k < 4; ++k) g |= (uint32_t)(4 + 2 * (rng.next() % 30)) << (8 * k); e = g; }
    }
};

static void test_iq_rows(const Grids& g) {
    (void)g;
    for (uint32_t t : {16u, 17u, 18u, 21u, 22u}) CHECK(iq512_supported(t));
    CHECK(!iq512_supported(29) && !iq512_supported(42));
    if (!cpu_features().usable()) return;
    // dot rows: 5 tokens are computed as 4 + 1, each token exactly as alone
    for (uint32_t ty : {16u, 17u, 18u, 21u, 22u}) {
        NativeFmt f;
        CHECK(native_fmt((int)ty, (int)ty, 2560, 768, &f));
        const uint32_t rows = 16, nb = 2560 / 256;
        std::vector<uint8_t> w((size_t)rows * f.gu_row);
        for (auto& c : w) c = (uint8_t)rng.next();
        for (uint32_t r = 0; r < rows; ++r) for (uint32_t b = 0; b < nb; ++b) {
            const uint16_t h = u2120530232::synth_scale(rng.next());
            uint8_t* p = &w[(size_t)r * f.gu_row + (size_t)b * (f.gu_row / nb)]; p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8);
        }
        std::vector<float> x(5 * 2560);
        for (float& v : x) v = rng.unit();
        std::vector<Q8KBlock> q8(5 * nb);
        for (uint32_t t = 0; t < 5; ++t) iquant512::q8k_quantize(&x[(size_t)t * 2560], 2560, &q8[(size_t)t * nb]);
        std::vector<float> o5(5 * rows), o1(rows);
        iq512_rows(ty, w.data(), f.gu_row, 0, rows, nb, q8.data(), 5, o5.data(), rows);
        for (uint32_t t = 0; t < 5; ++t) {
            iq512_rows(ty, w.data(), f.gu_row, 0, rows, nb, &q8[(size_t)t * nb], 1, o1.data(), rows);
            CHECK(std::memcmp(o1.data(), &o5[(size_t)t * rows], rows * 4) == 0);
        }
    }
}

// ---------------------------------------------------------------- the pool: native phases, fallbacks, affinity
static void test_pool_native_mixed() {
    if (!cpu_features().usable()) return;
    // IQ2_XXS gate/up with a Q2_0 down, the common IQ layer: phase 5 i-quant rows, phase 6 the Q2_0 kernel
    NativeFmt f;
    CHECK(native_fmt(16, 42, 2560, 640, &f));
    CHECK(native_experts_available(16, 42, 2560, 640));
    const uint32_t E = 6, nt = 3;
    std::vector<std::vector<uint8_t>> blob(E, std::vector<uint8_t>(f.bytes));
    for (auto& b : blob) {
        for (auto& c : b) c = (uint8_t)rng.next();
        for (uint64_t r = 0; r < 2ull * f.n_ff; ++r) for (uint64_t k = 0; k < f.n_embd / 256; ++k) {   // IQ2_XXS block d
            const uint16_t h = u2120530232::synth_scale(rng.next()); uint8_t* p = &b[r * f.gu_row + k * 66]; p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8);
        }
        for (uint64_t r = 0; r < f.n_embd; ++r) for (uint64_t k = 0; k < f.n_ff / 64; ++k) {               // Q2_0 block d
            const uint16_t h = u2120530232::synth_scale(rng.next()); uint8_t* p = &b[f.down_off + r * f.d_row + k * 18]; p[0] = (uint8_t)h; p[1] = (uint8_t)(h >> 8);
        }
    }
    std::vector<std::vector<float>> x(E, std::vector<float>((size_t)nt * 2560)), out(E, std::vector<float>((size_t)nt * 2560, -1.f)), ref = out;
    for (auto& v : x) for (float& a : v) a = rng.unit();
    // serial reference: one token at a time through the vec_dot (an independent route for nt = 1)
    for (uint32_t e = 0; e < E; ++e)
        for (uint32_t t = 0; t < nt; ++t) {
            std::vector<uint8_t> xq(f.act_bytes), hq(f.h_bytes); std::vector<float> act(f.n_ff);
            CHECK(native_quant_act(f, &x[e][(size_t)t * 2560], 1, xq.data()));
            CHECK(native_gu_rows(f, blob[e].data(), 0, f.n_ff, xq.data(), 1, act.data(), f.n_ff));
            CHECK(native_quant_h(f, act.data(), 1, hq.data()));
            CHECK(native_down_rows(f, blob[e].data(), 0, f.n_embd, hq.data(), 1, &ref[e][(size_t)t * 2560], f.n_embd));
        }
    ExpertPool pool(2, true, true);   // two workers: the split path is taken on any machine
    std::vector<ExpertJobMulti> jobs(E);
    for (uint32_t e = 0; e < E; ++e) {
        ExpertJobMulti& j = jobs[e];
        j.x = x[e].data(); j.nt = nt; j.out = out[e].data(); j.gu_type = 16; j.d_type = 42;
        j.gu_w = blob[e].data(); j.d_w = blob[e].data() + f.down_off; j.gu_row_bytes = f.gu_row; j.d_row_bytes = f.d_row; j.n_ff = 640; j.n_embd = 2560;
    }
    const bool ran = pool.run_split_multi_native(jobs.data(), E);
    CHECK(ran);
    if (ran) {
        double num = 0, den = 0;
        for (uint32_t e = 0; e < E; ++e) for (size_t i = 0; i < out[e].size(); ++i) { num += std::fabs(out[e][i] - ref[e][i]); den += std::fabs(ref[e][i]); }
        CHECK(den > 0 && num <= 1e-3 * den);
        std::printf("native IQ2_XXS/Q2_0 layer through the pool: rel_l1 %.3g vs serial\n", num / den);
    }
    jobs[E - 1].d_type = 16;   // a batch mixing two native formats is refused
    CHECK(!pool.run_split_multi_native(jobs.data(), E));
}

static void test_pool_flatten_and_affinity() {
    if (!cpu_features().usable()) return;
    const uint32_t E = 20, nt = 2;   // 40 single-token jobs > kMaxSplit
    std::vector<std::vector<uint8_t>> blob;
    for (uint32_t e = 0; e < E; ++e) blob.push_back(u2120530232::make_blob(300 + e));
    std::vector<std::vector<float>> x(E, std::vector<float>(nt * H)), out(E, std::vector<float>(nt * H, -1.f));
    for (auto& v : x) for (float& a : v) a = rng.unit();
    std::vector<ExpertScratchMulti> sm(E);
    std::vector<ExpertJobMulti> jobs(E);
    for (uint32_t e = 0; e < E; ++e) { jobs[e].blob = blob[e].data(); jobs[e].x = x[e].data(); jobs[e].nt = nt; jobs[e].out = out[e].data(); jobs[e].scratch = &sm[e]; }
    ExpertPool pool(0, true, true);
    expert_set_oracle_q8_0(true);   // the split is refused: flattened whole-expert runs
    CHECK(!pool.run_split_multi(jobs.data(), E));
    CHECK(pool.run_multi_any(jobs.data(), E));
    std::vector<float> one(H);
    bool same = true;
    for (uint32_t e = 0; e < E; ++e) for (uint32_t t = 0; t < nt; ++t) {
        s2_expert_scalar(blob[e].data(), &x[e][(size_t)t * H], one.data());
        same &= std::memcmp(one.data(), &out[e][(size_t)t * H], H * 4) == 0;
    }
    CHECK(same);
    expert_set_oracle_q8_0(false);
    // affinity
    const auto all = physical_cores(), skip = physical_cores(true);
    CHECK(skip.size() + 1 == all.size() || all.size() <= 1);
    CHECK(skip.empty() || skip[0] != all[0]);
    CHECK(pin_current_thread_prev(-1) == -1);
    restore_thread_affinity((int64_t)-1);   // ignored
    restore_thread_affinity((int64_t)0);    // ignored
    const int64_t prev = pin_current_thread_prev(all[0]);
    CHECK(prev != 0);
    restore_thread_affinity(prev);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--force-avx2") == 0) {
        CHECK(force_avx2_env() && !cpu_avx512_ok());
        test_q2_rows();
        std::printf("force-avx2 checks: %d, failures: %d\n", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    Grids g;
    IqTables t;
    t.iq2xxs_grid = g.g2xxs.data(); t.iq2xs_grid = g.g2xs.data(); t.iq2s_grid = g.g2s.data(); t.iq3xxs_grid = g.g3xxs.data(); t.iq3s_grid = g.g3s.data();
    iq512_set_tables(t);
    test_table();
    test_avx512_decision();
    test_q2_rows();
    test_oracle_multi();
    test_iq_rows(g);
    test_pool_native_mixed();
    test_pool_flatten_and_affinity();
    if (!cpu_features().usable()) std::printf("note: AVX-512 kernels SKIPPED on this CPU (%s)\n", cpu_features().reason());
    std::printf("unit u2120530232 checks: %d, failures: %d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

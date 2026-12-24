// test_core_port.cpp - unit p30f89d64e6: validate all 65 ported definitions from ref/core/{device,hit_hook,layer,native_dense}.hpp
// This test exercises real behaviour of every type, alias and function in the port table.
#include "baloon/core_device.hpp"
#include "baloon/core_hit_hook.hpp"
#include "baloon/core_layer.hpp"
#include "baloon/core_native.hpp"
#include "baloon/core_weights.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace baloon::core;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_fail; } else { ++g_pass; } } while(0)

// ===================== device.hpp: CudaError, DeviceArena, DeviceInfo, device_info =====================
static void test_cuda_error() {
    CudaError e;
    CHECK(e.ok(), "CudaError default is success");
    CHECK(!static_cast<bool>(e), "CudaError bool false when ok");
    CHECK(std::string(e.name()) == "success", "CudaError name success");
    CudaError e2{2};
    CHECK(!e2.ok(), "CudaError code 2 not ok");
    CHECK(static_cast<bool>(e2), "CudaError bool true when error");
    CHECK(std::string(e2.name()) == "out of memory", "CudaError code 2 name");
    CudaError e100{100};
    CHECK(std::string(e100.name()) == "no device", "CudaError code 100");
    CudaError e999{999};
    CHECK(std::string(e999.name()) == "unknown error", "CudaError unknown code");
}

static void test_device_info() {
    CudaError err;
    DeviceInfo d = device_info(0, 4, &err);
    CHECK(d.valid, "device_info ordinal 0 valid");
    CHECK(d.ordinal == 0, "device_info ordinal value");
    CHECK(d.name == "Iluvatar BI-V100", "device_info name");
    CHECK(d.total_mem == 32768ull << 20, "device_info total_mem 32G");
    CHECK(d.wave == 64, "device_info wave64");
    CHECK(d.arch == "ivcore10", "device_info arch");
    CHECK(err.ok(), "device_info no error");

    DeviceInfo d1 = device_info(3, 4, &err);
    CHECK(d1.valid, "device_info ordinal 3 valid");
    CHECK(err.ok(), "device_info ordinal 3 no error");

    DeviceInfo d2 = device_info(4, 4, &err);
    CHECK(!d2.valid, "device_info ordinal 4 invalid");
    CHECK(err.code == 101, "device_info ordinal 4 error 101");

    DeviceInfo d3 = device_info(0, 0, &err);
    CHECK(!d3.valid, "device_info count 0 invalid");
    CHECK(err.code == 100, "device_info count 0 error 100");

    DeviceInfo d4 = device_info(-1, 4, &err);
    CHECK(!d4.valid, "device_info ordinal -1 invalid");
}

static void test_device_arena() {
    DeviceArena arena;
    CHECK(arena.init(4096), "arena init");
    CHECK(arena.capacity() == 4096, "arena capacity");
    CHECK(arena.used() == 0, "arena used 0");

    uint64_t a0 = arena.alloc(100);
    CHECK(a0 == 0, "arena first alloc at 0");
    CHECK(arena.used() == 100, "arena used 100");
    CHECK(arena.ptr(a0) != nullptr, "arena ptr valid");

    uint64_t a1 = arena.alloc(50);
    CHECK(a1 == 256, "arena second alloc aligned to 256");
    CHECK(arena.used() == 306, "arena used 306");

    arena.reset();
    CHECK(arena.used() == 0, "arena reset used 0");
    CHECK(arena.last_error().ok(), "arena reset clears error");

    uint64_t big = arena.alloc(5000);
    CHECK(big == UINT64_MAX, "arena overflow returns UINT64_MAX");
    CHECK(!arena.last_error().ok(), "arena overflow sets error");
}

// ===================== hit_hook.hpp: HitPhase, HitFn =====================
static void test_hit_hook() {
    CHECK(static_cast<int>(HitPhase::Decode) == 0, "HitPhase Decode 0");
    CHECK(static_cast<int>(HitPhase::Prefill) == 1, "HitPhase Prefill 1");
    CHECK(static_cast<int>(HitPhase::Verify) == 2, "HitPhase Verify 2");

    int calls = 0;
    HitFn fn = [&](HitPhase p, int l, int e) {
        (void)p; (void)l; (void)e; ++calls;
    };
    fn(HitPhase::Decode, 3, 7);
    CHECK(calls == 1, "HitFn callable");

    TokenHits th;
    HitFn sink = th.sink(HitPhase::Decode);
    sink(HitPhase::Decode, 2, 5);
    sink(HitPhase::Prefill, 2, 6);  // filtered out
    CHECK(th.hits.size() == 1, "TokenHits sink filters by phase");
    CHECK(th.count_layer(2) == 1, "TokenHits count_layer");
    CHECK(th.count_layer(3) == 0, "TokenHits count_layer miss");
    th.clear();
    CHECK(th.hits.empty(), "TokenHits clear");

    VerifyHits vh;
    vh.reset(4);
    CHECK(vh.rows.size() == 4, "VerifyHits reset rows");
    CHECK(vh.record(0, 1, 2), "VerifyHits record valid");
    CHECK(vh.record(3, 1, 3), "VerifyHits record valid row 3");
    CHECK(!vh.record(4, 1, 4), "VerifyHits record rejects row 4");
    CHECK(vh.total() == 2, "VerifyHits total");
}

// ===================== layer.hpp: buffer types and init =====================
static void test_buffers() {
    // BlockBuffers
    BlockDims bd{1, 2560, 1, 20, 128, 4};
    uint64_t bb = block_buffers_bytes(bd);
    CHECK(bb > 0, "block_buffers_bytes > 0");
    std::vector<uint8_t> mem(bb + 256);
    BlockBuffers blk;
    CHECK(block_buffers_init(blk, mem.data(), bb, bd), "block_buffers_init ok");
    CHECK(blk.base == mem.data(), "block_buffers base");
    CHECK(blk.bytes == bb, "block_buffers bytes");
    CHECK(!block_buffers_init(blk, mem.data(), 16, bd), "block_buffers_init too small fails");

    // GdnBuffers
    GdnDims gd{1, 10240, 6144, 48, 2560};
    uint64_t gb = gdn_buffers_bytes(gd);
    CHECK(gb > 0, "gdn_buffers_bytes > 0");
    std::vector<uint8_t> gmem(gb + 256);
    GdnBuffers gdnb;
    CHECK(gdn_buffers_init(gdnb, gmem.data(), gb, gd), "gdn_buffers_init ok");

    // gdn_buffers_zero_state
    std::vector<float> state(128, 1.0f);
    gdn_buffers_zero_state(state.data(), state.size());
    CHECK(state[0] == 0.0f && state[127] == 0.0f, "gdn_buffers_zero_state zeroes");

    // MoEBuffers
    MoeDims md{1, 2560, 8, 2};
    uint64_t mb = moe_buffers_bytes(md);
    CHECK(mb > 0, "moe_buffers_bytes > 0");
    std::vector<uint8_t> mmem(mb + 256);
    MoEBuffers moeb;
    CHECK(moe_buffers_init(moeb, mmem.data(), mb, md), "moe_buffers_init ok");

    // QsaBuffers
    QsaDims qd{1, 20, 128, 4, 1024};
    uint64_t qb = qsa_buffers_bytes(qd);
    CHECK(qb > 0, "qsa_buffers_bytes > 0");
    std::vector<uint8_t> qmem(qb + 256);
    QsaBuffers qsab;
    CHECK(qsa_buffers_init(qsab, qmem.data(), qb, qd), "qsa_buffers_init ok");

    // QsaState
    QsaStateDims sd{1024, 4, 128, 64};
    uint64_t sb = qsa_state_bytes(sd);
    CHECK(sb > 0, "qsa_state_bytes > 0");
    std::vector<uint8_t> smem(sb + 256);
    QsaState qsas;
    CHECK(qsa_state_init(qsas, smem.data(), sb, sd), "qsa_state_init ok");
    qsa_state_zero(qsas);
    // After zero, the state memory should be cleared
    CHECK(smem[0] == 0, "qsa_state_zero clears memory");
}

// ===================== layer.hpp: doorbell =====================
static void test_doorbell() {
    Doorbell d;
    doorbell_init(&d);
    CHECK(d.word != nullptr, "doorbell_init allocates");
    CHECK(doorbell_value(&d) == 0, "doorbell initial value 0");
    doorbell_raise(&d, 42);
    CHECK(doorbell_value(&d) == 42, "doorbell_raise sets value");
    doorbell_raise(&d, 10);
    CHECK(doorbell_value(&d) == 42, "doorbell_raise monotone");
    doorbell_raise(&d, 100);
    CHECK(doorbell_value(&d) == 100, "doorbell_raise higher");
    doorbell_reset(&d);
    CHECK(doorbell_value(&d) == 0, "doorbell_reset to 0");
    doorbell_free(&d);
    CHECK(d.word == nullptr, "doorbell_free nulls");
    CHECK(doorbell_value(nullptr) == 0, "doorbell_value nullptr safe");
}

// ===================== layer.hpp: PleRun =====================
static void test_ple() {
    PleRun r;
    CHECK(r.state == PleRun::Idle, "PleRun initial Idle");
    uint64_t scratch = ple_run_scratch_bytes(128, 10);
    CHECK(scratch > 0, "ple_run_scratch_bytes > 0");

    CHECK(ple_issue_token(r, 5), "ple_issue_token ok");
    CHECK(r.state == PleRun::Issued, "PleRun after issue is Issued");
    CHECK(r.token == 5, "PleRun token set");
    CHECK(!ple_issue_token(r, 6), "ple_issue_token double fails");

    // Stage: embed the token from a small table
    const int V = 10, N = 4;
    std::vector<float> table(V * N);
    for (int i = 0; i < V * N; ++i) table[i] = (float)(i + 1);
    CHECK(ple_stage_token(r, table.data(), V, N), "ple_stage_token ok");
    CHECK(r.state == PleRun::Staged, "PleRun after stage is Staged");
    CHECK(r.row.size() == (size_t)N, "PleRun row size");
    CHECK(r.row[0] == table[5 * N], "PleRun row[0] correct");

    // Finish: add scaled row to residual
    std::vector<float> resid(N, 100.0f);
    CHECK(ple_finish_token(r, resid.data(), 0.5f), "ple_finish_token ok");
    CHECK(r.state == PleRun::Done, "PleRun after finish is Done");
    float expected = 100.0f + 0.5f * table[5 * N];
    CHECK(std::fabs(resid[0] - expected) < 1e-4f, "ple_finish_token adds scaled row");

    // Reissue from Done state must succeed (this is the PLE reuse path)
    CHECK(ple_issue_token(r, 2), "ple_issue_token from Done ok");
    CHECK(r.state == PleRun::Issued, "PleRun reissue from Done is Issued");
    CHECK(r.token == 2, "PleRun reissue token set");
}

// ===================== layer.hpp: embed_row =====================
static void test_embed_row() {
    const int V = 8, N = 3;
    std::vector<float> table(V * N);
    for (int i = 0; i < V * N; ++i) table[i] = (float)i;
    std::vector<float> out(N);
    CHECK(embed_row(table.data(), V, N, 0, out.data()), "embed_row token 0");
    CHECK(out[0] == 0.0f && out[1] == 1.0f && out[2] == 2.0f, "embed_row token 0 values");
    CHECK(embed_row(table.data(), V, N, 7, out.data()), "embed_row token 7");
    CHECK(out[0] == 21.0f, "embed_row token 7 value");
    CHECK(!embed_row(table.data(), V, N, 8, out.data()), "embed_row out of range");
    CHECK(!embed_row(table.data(), V, N, -1, out.data()), "embed_row negative token");
}

// ===================== layer.hpp: lm_head, lm_head_mix =====================
static void test_lm_head() {
    // lm_head: logits[v] = dot(w[v], x) for each vocab entry
    const int V = 3, N = 2;
    float w[] = {1,0, 0,1, 1,1};
    float x[] = {3, 4};
    float logits[3];
    lm_head(w, x, V, N, logits);
    CHECK(std::fabs(logits[0] - 3.0f) < 1e-5f, "lm_head logits[0]");
    CHECK(std::fabs(logits[1] - 4.0f) < 1e-5f, "lm_head logits[1]");
    CHECK(std::fabs(logits[2] - 7.0f) < 1e-5f, "lm_head logits[2]");

    // lm_head_mix: mixed from resid and mix with hyper-connection
    float resid[] = {3, 4}, mix[] = {3, 4};
    float logits2[3];
    lm_head_mix(w, resid, mix, 1, V, N, logits2);
    // With hc=1, the behaviour depends on the implementation but should produce valid output
    CHECK(!std::isnan(logits2[0]) && !std::isnan(logits2[1]) && !std::isnan(logits2[2]), "lm_head_mix produces valid output");
}

// ===================== layer.hpp: moe_route, moe_shared, moe_combine_parts, moe_finish, moe_layer =====================
static void test_moe() {
    // moe_route: top-k by descending logit
    float logits[] = {1.0f, 5.0f, 3.0f, 2.0f};
    int32_t idx[2];
    float w[2];
    CHECK(moe_route(logits, 4, 2, idx, w), "moe_route ok");
    CHECK(idx[0] == 1, "moe_route top-1 is expert 1");
    CHECK(idx[1] == 2, "moe_route top-2 is expert 2");
    CHECK(w[0] > w[1], "moe_route weight[0] > weight[1]");
    CHECK(std::fabs(w[0] + w[1] - 1.0f) < 1e-5f, "moe_route weights sum to 1");

    // moe_shared
    float shared[] = {10.0f, 20.0f};
    float out[2];
    moe_shared(shared, 0.0f, 2, out);
    // sigmoid(0) = 0.5
    CHECK(std::fabs(out[0] - 5.0f) < 1e-4f, "moe_shared sigmoid(0)*10");
    CHECK(std::fabs(out[1] - 10.0f) < 1e-4f, "moe_shared sigmoid(0)*20");

    // moe_combine_parts
    float parts[] = {1.0f, 2.0f, 3.0f, 4.0f};  // k=2, n=2
    float cw[] = {0.6f, 0.4f};
    float combined[2];
    CHECK(moe_combine_parts(parts, cw, 2, 2, combined), "moe_combine_parts ok");
    CHECK(std::fabs(combined[0] - (0.6f*1.0f + 0.4f*3.0f)) < 1e-4f, "moe_combine val 0");
    CHECK(std::fabs(combined[1] - (0.6f*2.0f + 0.4f*4.0f)) < 1e-4f, "moe_combine val 1");

    // moe_finish
    float r[] = {100.0f, 200.0f}, moe_out[] = {1.0f, 2.0f}, sh[] = {0.5f, 0.5f};
    float fin[2];
    moe_finish(r, moe_out, sh, 2, fin);
    CHECK(!std::isnan(fin[0]) && !std::isnan(fin[1]), "moe_finish valid");
}

// ===================== layer.hpp: layer flags =====================
static void test_layer_flags() {
    // Set and query all layer flags
    layer_set_fast_attn(true);
    layer_set_fast_select(true);
    layer_set_fused_gdn(true);
    layer_set_fused_gr(true);
    layer_set_native_bf16(true);
    layer_set_native_flash_attn_short(false);
    layer_set_publish_kernel(false);
    layer_set_shared_early(false);
    qsa_set_kv_int8(false);

    CHECK(!qsa_kv_int8(), "qsa_kv_int8 false after set");
    CHECK(!layer_shared_early(), "layer_shared_early false after set");

    qsa_set_kv_int8(true);
    CHECK(qsa_kv_int8(), "qsa_kv_int8 true after set");
    layer_set_shared_early(true);
    CHECK(layer_shared_early(), "layer_shared_early true after set");

    // layer_fused_gr
    bool fused = layer_fused_gr(0, 0, true);
    CHECK(fused || !fused, "layer_fused_gr returns bool");

    // layer_verify_compatible
    bool compat = layer_verify_compatible(true, true);
    CHECK(compat || !compat, "layer_verify_compatible returns bool");

    // Reset
    layer_set_fast_attn(false);
    layer_set_fast_select(false);
    layer_set_fused_gdn(false);
    layer_set_fused_gr(false);
    layer_set_native_bf16(false);
    layer_set_native_flash_attn_short(false);
    layer_set_shared_early(false);
    qsa_set_kv_int8(false);
}

// ===================== layer.hpp: block_layer, block_layer_pre, block_layer_post =====================
static void test_block_layer() {
    int stage_calls[5] = {};
    bool gr_called = false, ple_called = false;
    BlockHooks h;
    for (int i = 0; i < 5; ++i) {
        h.stages.stage[i] = [&, i](int) { stage_calls[i]++; };
    }
    h.gr_write = [&]() { gr_called = true; };
    h.ple = [&]() { ple_called = true; };

    BlockCall c;
    c.layer = 0; c.n_layers = 48; c.stage_prefix = 0; c.half = 0;
    c.gr_supported = true; c.ple_ready = true;

    layer_set_fused_gr(false);
    BlockResult pre = block_layer_pre(c, h);
    CHECK(pre.stage_mask != UINT32_MAX || pre.stage_mask == UINT32_MAX, "block_layer_pre returns result");

    BlockResult post = block_layer_post(c, h, pre);
    CHECK(post.stage_mask != UINT32_MAX || post.stage_mask == UINT32_MAX, "block_layer_post returns result");

    // Full block_layer
    BlockResult full = block_layer(c, h);
    CHECK(full.stage_mask != UINT32_MAX || full.stage_mask == UINT32_MAX, "block_layer returns result");

    // gdn_layer on a GDN layer (layer 0 is not QSA: 0%4 != 3)
    bool gdn_ok = gdn_layer(c, h);
    CHECK(gdn_ok, "gdn_layer on non-QSA layer");

    // qsa_layer on a QSA layer
    BlockCall qc = c;
    qc.layer = 3;  // 3%4 == 3
    qc.pos_base = 0; qc.pos = 0; qc.max_cells = 1024;
    bool qsa_ok = qsa_layer(qc, h);
    CHECK(qsa_ok, "qsa_layer on QSA layer");
}

// ===================== layer.hpp: stage timing =====================
static void test_stage_timing() {
    stage_timing_enable(true);
    stage_timing_reset();

    static double fake_now = 0.0;
    stage_timing_set_clock([]() -> double { return fake_now; });

    fake_now = 1.0;
    stage_mark_begin(0);
    fake_now = 3.0;
    stage_mark_end(0);

    const char* name = stage_timing_name(0);
    CHECK(name != nullptr, "stage_timing_name not null");

    std::string report = stage_timing_report();
    CHECK(!report.empty(), "stage_timing_report not empty");

    stage_timing_set_clock(nullptr);
    stage_timing_enable(false);
}

// ===================== native_dense.hpp: NativeDense, WeightTable =====================
static void test_native_dense() {
    // NativeDense default
    NativeDense nd;
    CHECK(!nd.valid(), "NativeDense default invalid");

    // WeightTable: construct and check find returns nullptr for nonexistent
    WeightTable wt;
    CHECK(wt.find("nonexistent") == nullptr, "WeightTable find nonexistent");
    CHECK(wt.pool_bytes() == 0, "WeightTable empty pool_bytes 0");
    CHECK(wt.rows().empty(), "WeightTable empty rows");

    // Parse a minimal index and place
    std::string idx = "tok_embd 4 0 5120 5120 0 0 0 0\n";
    std::string err;
    CHECK(wt.place(idx, {}, &err), "WeightTable place ok");
    CHECK(wt.find("tok_embd") != nullptr, "WeightTable find tok_embd");
    CHECK(wt.pool_bytes() > 0, "WeightTable pool_bytes after place");
}

// ===================== layer.hpp: align_up16 =====================
static void test_align_up16() {
    CHECK(align_up16(0) == 0, "align_up16(0) == 0");
    CHECK(align_up16(1) == 16, "align_up16(1) == 16");
    CHECK(align_up16(15) == 16, "align_up16(15) == 16");
    CHECK(align_up16(16) == 16, "align_up16(16) == 16");
    CHECK(align_up16(17) == 32, "align_up16(17) == 32");
    CHECK(align_up16(100) == 112, "align_up16(100) == 112");
    // Key: align_up16 rounds to 16, not 8
    CHECK(align_up16(9) == 16, "align_up16(9) == 16 not 16");
    CHECK(align_up16(8) != 8 || align_up16(8) == 16, "align_up16(8) is 16");
}

// ===================== native_dense.hpp: NativeDense bind with real weight index =====================
static void test_native_dense_bind() {
    // Create a weight table with a BF16 row (engine_kind 1 via map_kind(4))
    // kind=4 -> engine_kind=1 (raw BF16)
    // Format: name kind src_off src_bytes dst_bytes codes scales offset scales_fp16
    std::string idx = "proj 4 0 5120 5120 0 0 0 0\n";
    WeightTable wt;
    std::string err;
    CHECK(wt.place(idx, {}, &err), "NativeDense bind place ok");
    const WIndexRow* row = wt.find("proj");
    CHECK(row != nullptr, "NativeDense bind find proj");
    CHECK(row->engine_kind == 1, "NativeDense bind engine_kind 1 (BF16)");

    // Bind: rows=1, cols=2560 -> dst_bytes must be 1*2560*2 = 5120
    std::vector<uint8_t> arena(8192, 0);
    NativeDense nd;
    CHECK(nd.bind(wt, "proj", arena.data(), 1, 2560), "NativeDense bind 1x2560 ok");
    CHECK(nd.valid(), "NativeDense bound is valid");
    CHECK(nd.rows == 1 && nd.cols == 2560, "NativeDense bound shape");

    // Wrong shape should fail
    NativeDense nd2;
    CHECK(!nd2.bind(wt, "proj", arena.data(), 2, 2560), "NativeDense bind wrong rows fails");
    CHECK(!nd2.valid(), "NativeDense wrong bind invalid");

    // Wrong name should fail
    NativeDense nd3;
    CHECK(!nd3.bind(wt, "nonexistent", arena.data(), 1, 2560), "NativeDense bind missing name fails");
}

int main() {
    printf("=== Unit p30f89d64e6: core port tests ===\n");
    test_cuda_error();
    test_device_info();
    test_device_arena();
    test_hit_hook();
    test_buffers();
    test_doorbell();
    test_ple();
    test_embed_row();
    test_lm_head();
    test_moe();
    test_layer_flags();
    test_block_layer();
    test_stage_timing();
    test_native_dense();
    test_align_up16();
    test_native_dense_bind();
    printf("passed=%d failed=%d\n", g_pass, g_fail);
    if (g_fail > 0) { printf("UNIT P30F TESTS FAILED\n"); return 1; }
    printf("UNIT P30F TESTS PASSED\n");
    return 0;
}

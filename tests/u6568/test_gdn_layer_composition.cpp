// Unit u656867c84d - GdnLayerComposition: every theorem of the module checked against src/core/layer.cpp.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "baloon/core_layer.hpp"
#include "baloon/layer_compose.hpp"

using namespace baloon::core;
namespace lc = baloon::layer_compose;

static int g_checks = 0, g_fail = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(uint64_t m) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return m ? rng_state % m : 0; }

// § alignment: align16_ge, align16_mod, align16_lt, align16_of_aligned - through Cursor::take, the carve primitive.
static void t_align16() {
    for (uint64_t n = 0; n < 4096; ++n) {
        Cursor c; const uint64_t at = c.take(n, 1);
        CHECK(at == 0);
        CHECK(n <= c.used);
        CHECK(c.used % 16 == 0);
        CHECK(c.used < n + 16);
        if (n % 16 == 0) CHECK(c.used == n);
        CHECK(c.used == lc::align_up16(n));
    }
}

// q8kBytes_blocks: a multiple of 256 elements holds exactly n/256 blocks of 292 bytes.
static void t_q8k() {
    for (uint64_t m = 0; m < 64; ++m) CHECK(q8k_bytes(256 * m) == 292 * m);
    CHECK(q8k_bytes(255) == 0);
}

// § arena carving + § GDN scratch layout: carveOffsets_length, _aligned, carve_fits, carve_disjoint, gdn_layout_sound.
static void check_gdn(const GdnGeometry& g) {
    uint64_t parts[kGdnArenaRegions]; gdn_arena_sizes(g, parts);
    uint64_t total = 0; for (uint64_t p : parts) total += lc::align_up16(p);
    CHECK(gdn_arena_bytes(g) == total);                                   // carveTotal
    std::vector<uint8_t> mem((size_t)total + 32);
    uint8_t* base = mem.data() + ((16 - (reinterpret_cast<uintptr_t>(mem.data()) & 15)) & 15);
    Regions<kGdnArenaRegions> r;
    CHECK(gdn_arena_init(r, base, total, g) == total);
    for (int i = 0; i < kGdnArenaRegions; ++i) {
        CHECK(r.off[i] % 16 == 0);                                         // aligned
        CHECK(r.size[i] == parts[i]);
        CHECK(r.off[i] + r.size[i] <= total);                              // fits
        if (i + 1 < kGdnArenaRegions) CHECK(r.off[i] + r.size[i] <= r.off[i + 1]);   // disjoint
        CHECK((reinterpret_cast<uintptr_t>(r.at(i)) & 15u) == 0);
    }
    if (total >= 16) CHECK(gdn_arena_init(r, base, total - 1, g) == UINT64_MAX);   // too small an arena is refused
}
static void t_gdn_layout() {
    check_gdn(kRealGdnGeometry);
    uint64_t p[kGdnArenaRegions]; gdn_arena_sizes(kRealGdnGeometry, p);
    const GdnGeometry& g = kRealGdnGeometry;
    const uint64_t expect[kGdnArenaRegions] = {q8k_bytes(g.n_embd), g.n_embd / 32 * 34, g.n_embd * 2, g.conv_channels * 4,
        g.conv_channels * 4, g.conv_channels * 4, g.v_heads * 4, g.v_heads * 4, g.v_heads * 4, g.v_heads * g.state_size * 4,
        g.value_dim * 4, g.value_dim * 4, q8k_bytes(g.value_dim), g.value_dim / 32 * 34,
        g.state_size * g.v_heads * g.state_size * 4, g.conv_channels * (g.d_conv - 1) * 4};
    for (int i = 0; i < kGdnArenaRegions; ++i) CHECK(p[i] == expect[i]);       // gdnParts, carve order
    for (int k = 0; k < 200; ++k) {
        GdnGeometry r{rnd(5000) + 1, rnd(5000) + 1, rnd(5000) + 1, rnd(64) + 1, rnd(200) + 1, rnd(6) + 1};
        check_gdn(r);
    }
}

// § canonical planes: planes_partition, planes_no_offset, fp16_rederived_rejected.
static WeightRef wr(uint64_t c, uint64_t s, uint64_t o, int bits, bool native = false, bool q8k = false) {
    WeightRef w; w.codes = c; w.scales = s; w.offset = o; w.bytes = c + s + o; w.code_bits = bits;
    w.has_offset = o != 0; w.native = native; w.wants_q8k = q8k; return w;
}
static void t_planes() {
    for (int bits : {0, 1, 2, 3, 4, 5, 8, 16})
        for (uint64_t c : {0ull, 1ull, 96ull}) for (uint64_t s : {0ull, 2ull, 40ull}) for (uint64_t o : {0ull, 6ull}) {
            WeightRef w = wr(c, s, o, bits);
            const bool ok = (bits == 2 || bits == 4 || bits == 8) && c && s;
            Planes p = plane_ptrs(w);
            CHECK(p.ok == ok);
            if (!p.ok) continue;
            CHECK(p.codes_start == 0 && p.scales_start == c && p.offset_start == c + s);
            CHECK(p.offset_start + p.offset == w.bytes);                    // partition ends exactly at bytes
            CHECK((p.offset == 0) == !w.has_offset);
            WeightRef bad = w; bad.has_offset = !w.has_offset; CHECK(!plane_ptrs(bad).ok);   // has_offset must agree
            WeightRef wid = w; wid.scales = 2 * s; CHECK(!plane_ptrs(wid).ok);  // the width bug: fp16 re-derived at 4 B/elem
            WeightRef shrt = w; shrt.bytes += 1; CHECK(!plane_ptrs(shrt).ok);
        }
}

// § activation dispatch: s2_never_q8k, legacy_gets_q8_0, kquant_gets_q8k, native_iff, codeBits_insufficient, S2 guard.
static void t_dispatch() {
    for (int bits : {2, 4, 8}) for (int nat = 0; nat < 2; ++nat) for (int q = 0; q < 2; ++q) {
        WeightRef w = wr(64, 8, 0, bits, nat, q);
        const Gemv g = sform_of(w);
        if (bits == 2) CHECK(g != Gemv::Q8k);
        if (!nat && !q) CHECK(g == Gemv::LegacyQ80 || g == Gemv::S2Q80);         // both read the Q8_0 image
        if (!nat && bits != 2 && q) CHECK(g == Gemv::Q8k);
        CHECK((g == Gemv::Native) == (nat == 1));
    }
    WeightRef a = wr(64, 8, 0, 8, false, true), b = a; b.wants_q8k = false;
    CHECK(sform_of(a) != sform_of(b));                                        // code_bits alone cannot decide

    int hits[4] = {0, 0, 0, 0};
    GemvExec ex;
    ex.native = [&](const Planes&) { ++hits[0]; };
    ex.s2q80 = [&](const Planes&) { ++hits[1]; };
    ex.legacy_q80 = [&](const Planes&) { ++hits[2]; };
    ex.q8k = [&](const Planes&) { ++hits[3]; };
    WeightRef s2 = wr(64, 8, 0, 2);
    CHECK(s2_accept(s2));
    Gemv ch = Gemv::Native;
    CHECK(gemv_quantized(s2, ex, &ch) && ch == Gemv::S2Q80 && hits[1] == 1);
    WeightRef s2o = wr(64, 8, 4, 2); CHECK(!s2_accept(s2o)); CHECK(!gemv_quantized(s2o, ex));
    WeightRef s2g = s2; s2g.group_elems = 32; CHECK(!s2_accept(s2g)); CHECK(!gemv_quantized(s2g, ex));
    WeightRef s2b = s2; s2b.code_bias = 0; CHECK(!s2_accept(s2b)); CHECK(!gemv_quantized(s2b, ex));
    CHECK(hits[1] == 1);                                                      // refused S2 tensors never reached the kernel
    WeightRef k4 = wr(64, 8, 4, 4, false, true); k4.group_elems = 32; k4.code_bias = 0;
    CHECK(gemv_quantized(k4, ex, &ch) && ch == Gemv::Q8k && hits[3] == 1);  // guard is S2-only
}

// § stage selection: runStage_prefix, runStage_all, runStage_mixer, runStage_ffn, halves_partition (through block_layer_pre).
static uint32_t mask_of(int pre, int half) {
    int ran[5] = {0, 0, 0, 0, 0};
    BlockHooks h;
    for (int i = 0; i < 5; ++i) h.stages.stage[i] = [&ran, i](int) { ++ran[i]; };
    BlockCall c; c.layer = 0; c.stage_prefix = pre; c.half = half;
    BlockResult r = block_layer_pre(c, h);
    uint32_t m = 0; for (int i = 0; i < 5; ++i) { if (ran[i]) m |= 1u << i; CHECK(ran[i] <= 1); }
    CHECK(m == r.stage_mask);
    return m;
}
static void t_stages() {
    for (int k = 1; k <= 7; ++k) for (int half = 0; half < 3; ++half) {
        const uint32_t m = mask_of(k, half);
        for (int i = 0; i < 5; ++i) CHECK(((m >> i) & 1u) == (i < k ? 1u : 0u));
    }
    CHECK(mask_of(0, 0) == 0x1Fu);
    CHECK(mask_of(0, 1) == 0x07u);
    CHECK(mask_of(0, 2) == 0x18u);
    CHECK((mask_of(0, 1) | mask_of(0, 2)) == 0x1Fu && (mask_of(0, 1) & mask_of(0, 2)) == 0u);
    for (int i = 0; i < 5; ++i) CHECK(stage_runs(0, 1, i) != stage_runs(0, 2, i));
}

// § QSA position guard: ropeRow_in_table, enforced by qsa_layer.
static void t_rope() {
    BlockHooks h;
    const int64_t M = 4096;
    for (int64_t pb : {-1ll, 0ll, 1ll, 4000ll, 4095ll, 4096ll}) for (int64_t p : {-1ll, 0ll, 95ll, 96ll, 4096ll}) {
        BlockCall c; c.layer = 3; c.pos_base = pb; c.pos = p; c.max_cells = M;
        const bool ok = pb >= 0 && p >= 0 && pb + p < M;
        CHECK(rope_row_ok(pb, p, M) == ok);
        CHECK(lc::rope_row_ok(pb, p, M) == ok);
        CHECK(qsa_layer(c, h) == ok);
        if (ok) CHECK(0 <= pb + p && pb + p < M);
    }
    CHECK(!rope_row_ok(INT64_MAX, INT64_MAX, INT64_MAX));                    // no signed overflow
    BlockCall g; g.layer = 2; g.pos_base = -5; CHECK(gdn_layer(g, h));       // the guard is QSA-only
}

// § dump layout: dump_slots_fit, kpool_dump_shadowed.
static void t_dump() {
    for (int k = 0; k < 500; ++k) {
        const uint64_t n = rnd(4096), hc = rnd(8), a = rnd(8192), nvk = rnd(2048);
        const uint64_t s = dump_stride_floats(n, hc, a, nvk);
        CHECK(s == 2 * n + 2 * hc + a + 5 * nvk + 8);
        CHECK(s == lc::dump_stride(n, hc, a, nvk));
        const uint64_t b = dump_kpool_off(n, hc, a, nvk), vs = dump_vs_off(n, hc, a, nvk);
        CHECK(2 * n + 2 * hc <= s && 2 * n + 2 * hc + a <= s && 2 * n + 2 * hc + a + nvk <= s);
        CHECK(vs + nvk / 2 + 8 <= s && b + nvk / 2 + nvk / 2 <= s && b + nvk + nvk <= s && b + 2 * nvk + nvk <= s);
        CHECK(vs <= b && b + nvk / 2 == vs + nvk / 2 + 8);
        CHECK(dump_kpool_shadowed(n, hc, a, nvk));
        DumpSlot last = dump_slot(kDumpSlots - 1, n, hc, a, nvk);
        CHECK(last.off + last.len <= s);
    }
}

// § doorbell: doorbellBytes_ge; § k range: native_router_k, kOk via moe_route / moe_combine_parts.
static void t_doorbell_k() {
    for (uint64_t n : {0ull, 1ull, 2560ull}) for (uint64_t k : {0ull, 1ull, 10ull, 64ull}) {
        CHECK(doorbell_bytes(n, k) == n * 4 + k * 4 + k * 4 + 8);
        CHECK(n * 4 + 8 * k <= doorbell_bytes(n, k));
    }
    Doorbell d; doorbell_init(&d); doorbell_raise(&d, 5); doorbell_raise(&d, 3);
    CHECK(doorbell_value(&d) == 5); doorbell_reset(&d); CHECK(doorbell_value(&d) == 0); doorbell_free(&d);
    CHECK(d.word == nullptr);

    std::vector<float> logits(512); for (int i = 0; i < 512; ++i) logits[(size_t)i] = (float)((i * 37) % 512);
    int32_t idx[128]; float w[128];
    for (int k : {-1, 0, 1, 10, 64, 65, 100}) {
        const bool ok = k >= 1 && k <= 64;
        CHECK(moe_k_ok(k) == ok);
        CHECK(moe_route(logits.data(), 512, k, idx, w) == ok);
        std::vector<float> parts((size_t)(k > 0 ? k : 1) * 4, 1.0f), out(4, -7.0f), ww((size_t)(k > 0 ? k : 1), 0.5f);
        CHECK(moe_combine_parts(parts.data(), ww.data(), k, 4, out.data()) == ok);
        if (ok) CHECK(out[0] == 0.5f * (float)k); else CHECK(out[0] == -7.0f);
    }
    CHECK(moe_k_ok(10));                                                      // the native router's k
}

int main() {
    t_align16(); t_q8k(); t_gdn_layout(); t_planes(); t_dispatch(); t_stages(); t_rope(); t_dump(); t_doorbell_k();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    if (g_fail) return 1;
    std::printf("U6568 GDN LAYER COMPOSITION TESTS PASSED\n");
    return 0;
}


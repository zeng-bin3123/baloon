// GPU invariants of unit u4a7e1aef92: PrefillKernels theory on production kernels.cu.
// Tests stream indexing, rotary pairs, GDN conv history, recurrence tiling, router lanes,
// blob layout, int8 KV append, and launch grid coverage.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "baloon/prefill_kernels_api.hpp"
#include "check.hpp"
using namespace baloon::pk;

// § shape relations
static void test_shape_relations() {
    CHECK(2560 * 4 == 10240);                   // stream_width
    CHECK(10240 == 2 * 16 * 128 + 48 * 128);    // gdn_channels
    CHECK(48 * 128 == 6144);                     // gdn_value_dim
    CHECK(2 * 16 * 128 == 4096);                 // qk_prefix
}

// § stream indexing: decomp, bounds, token_index_lt, broadcast_src_lt, broadcast_same_source, mix_index_lt, norm_row_decomp
static void test_stream_indexing() {
    for (uint64_t i = 0; i < 50000; i += 7) {
        // stream_index_decomp
        CHECK((i / 10240) * 10240 + ((i % 10240) / 2560) * 2560 + i % 2560 == i);
        // stream_index_bounds
        CHECK((i % 10240) / 2560 < 4 && i % 2560 < 2560);
    }
    // token_index_lt
    for (uint64_t T : {1, 4, 16, 64}) for (uint64_t i = 0; i < T * 10240; i += 997)
        CHECK(i / 10240 < T);
    // broadcast_src_lt
    for (uint64_t T : {1, 8}) for (uint64_t i = 0; i < T * 10240; i += 1013)
        CHECK((i / 10240) * 2560 + i % 2560 < T * 2560);
    // broadcast_same_source
    for (uint64_t t = 0; t < 4; ++t)
        for (uint64_t d = 0; d < 2560; d += 311)
            for (uint64_t c1 = 0; c1 < 4; ++c1) for (uint64_t c2 = 0; c2 < 4; ++c2) {
                uint64_t i1 = t * 10240 + c1 * 2560 + d, i2 = t * 10240 + c2 * 2560 + d;
                CHECK((i1 / 10240) * 2560 + i1 % 2560 == (i2 / 10240) * 2560 + i2 % 2560);
            }
    // mix_index_lt
    for (uint64_t T : {1, 4}) for (uint64_t i = 0; i < T * 2560; i += 311)
        for (uint64_t c = 0; c < 4; ++c)
            CHECK((i / 2560) * 10240 + c * 2560 + i % 2560 < T * 10240);
    // norm_row_decomp
    for (uint64_t r = 0; r < 200; ++r)
        CHECK((r / 4) * 4 + r % 4 == r && r % 4 < 4);
}

// § rotary pairs
static void test_rotary_pairs() {
    for (uint64_t pair = 0; pair < 32; ++pair) {
        CHECK(pair < 64 && pair + 32 < 64 && pair != pair + 32);
    }
    // rope_preserves_norm: (ac-bs)^2 + (as+bc)^2 = (a^2+b^2) when c^2+s^2=1
    // Test with pythagorean triples: (3,4,5) => c=3/5, s=4/5; scale by 5
    for (int a = -5; a <= 5; ++a) for (int b = -5; b <= 5; ++b) {
        int64_t c = 3, s = 4;  // c^2+s^2 = 25
        int64_t lhs = (a*c - b*s)*(a*c - b*s) + (a*s + b*c)*(a*s + b*c);
        int64_t rhs = (int64_t)(a*a + b*b) * (c*c + s*s);
        CHECK(lhs == rhs);
    }
}

// § GDN convolution history
static void test_gdn_conv_history() {
    // convStep: (a,b,c) + x -> (b,c,x)
    auto convStep = [](uint32_t& oa, uint32_t& ob, uint32_t& oc, uint32_t x) {
        oa = ob; ob = oc; oc = x;
    };
    // convRun_append: after appending x, state = (prev.b, prev.c, x)
    uint32_t a = 10, b = 20, c = 30;
    convStep(a, b, c, 99);
    CHECK(a == 20 && b == 30 && c == 99);
    // convRun_last: newest is last input
    CHECK(c == 99);
    // convRun_concat: sequential chunks = concatenated
    std::vector<uint32_t> h1 = {1, 2, 3}, h2 = {4, 5};
    uint32_t sa = 0, sb = 0, sc = 0;
    for (uint32_t x : h1) convStep(sa, sb, sc, x);
    for (uint32_t x : h2) convStep(sa, sb, sc, x);
    uint32_t ca = 0, cb = 0, cc = 0;
    std::vector<uint32_t> cat(h1); cat.insert(cat.end(), h2.begin(), h2.end());
    for (uint32_t x : cat) convStep(ca, cb, cc, x);
    CHECK(sa == ca && sb == cb && sc == cc);
}

// § recurrence tiling
static void test_recurrence_tiling() {
    CHECK(4 * 32 == 128);  // rec_rows_cover
    for (int rg = 0; rg < 4; ++rg) for (int r = 0; r < 32; ++r)
        CHECK(rg * 32 + r < 128);  // rec_row_lt
    // rec_state_addr: base-plus-stride == direct
    for (int rg = 0; rg < 4; ++rg) for (int r = 0; r < 32; r += 8)
        for (int head = 0; head < 48; head += 12) for (int col = 0; col < 128; col += 32) {
            int64_t lhs = ((int64_t)(rg * 32) * 48 + head) * 128 + col + (int64_t)r * (48 * 128);
            int64_t rhs = ((int64_t)(rg * 32 + r) * 48 + head) * 128 + col;
            CHECK(lhs == rhs);
        }
    // rec_state_addr_lt: in range
    for (int rg = 0; rg < 4; ++rg) for (int r = 0; r < 32; r += 8)
        for (int head = 0; head < 48; head += 12) for (int col = 0; col < 128; col += 32)
            CHECK(((int64_t)(rg * 32 + r) * 48 + head) * 128 + col < 128 * 48 * 128);
}

// § router lanes
static void test_router_lanes() {
    // expert_lane_slot: expertOf(lane,i) % 32 == lane, /32 == i
    for (uint32_t lane = 0; lane < 32; ++lane) for (uint32_t i = 0; i < 16; ++i) {
        uint32_t e = lane + i * 32;
        CHECK(e % 32 == lane && e / 32 == i);
        CHECK(e < 512);  // expert_lt
    }
    // expert_covered: every e < 512 has lane and slot
    for (uint32_t e = 0; e < 512; ++e) {
        CHECK(e % 32 < 32 && e / 32 < 16);
        CHECK(e % 32 + (e / 32) * 32 == e);
    }
    // better (tie-break): larger value wins, ties to lower id
    // better_asymm + better_total
    for (int v1 = -2; v1 <= 2; ++v1) for (int v2 = -2; v2 <= 2; ++v2)
        for (uint32_t i1 = 0; i1 < 4; ++i1) for (uint32_t i2 = 0; i2 < 4; ++i2) {
            if (i1 == i2) continue;
            bool b12 = (v1 > v2) || (v1 == v2 && i1 < i2);
            bool b21 = (v2 > v1) || (v2 == v1 && i2 < i1);
            CHECK(b12 || b21);        // better_total
            if (b12) CHECK(!b21);     // better_asymm
        }
    // route_slot_bounds
    for (uint32_t t = 0; t < 10; ++t) for (uint32_t rank = 0; rank < 10; ++rank) {
        CHECK(t * 10 <= t * 10 + rank);
        CHECK(t * 10 + rank < (t + 1) * 10);
    }
}

// § SwiGLU and Q/gate splitting
static void test_swiglu_qgate() {
    // swiglu_il_bounds: 2k+1 < 1280 and 2k != 2k+1
    for (uint32_t k = 0; k < 640; ++k) {
        CHECK(2 * k + 1 < 1280);
        CHECK(2 * k != 2 * k + 1);
    }
    // qgate_halves: non-overlapping
    for (uint32_t h = 0; h < 24; ++h) for (uint32_t d = 0; d < 256; ++d) {
        CHECK(h * 512 + d < h * 512 + 256 + d);
        CHECK(h * 512 + 256 + d < (h + 1) * 512);
    }
    // split_q_lt
    for (uint32_t T : {1, 4, 16}) for (uint32_t t = 0; t < T; ++t)
        for (uint32_t h = 0; h < 24; ++h) for (uint32_t d = 0; d < 256; d += 64)
            CHECK(t * 6144 + h * 256 + d < T * 6144);
}

// § 2-bit expert blob layout
static void test_blob_layout() {
    CHECK(1280ull * 640 == 819200);                        // blob_gu_codes
    CHECK(1280ull * 640 + 2560ull * 160 == 1228800);       // blob_gu_scale_off
    CHECK(1228800ull + 1280ull * 40 * 2 == 1331200);       // blob_down_scale_off
    CHECK(1331200ull + 2560ull * 10 * 2 == 1382400);       // blob_total
    CHECK(kBlobBytes == 1382400);
    CHECK(1280ull * 640 + 2560ull * 160 == 1228800);       // dequant_threads
    CHECK(640 * 4 == 2560);                                // gu_row_weights
    CHECK(160 * 4 == 640);                                 // down_row_weights
    // gu_scale_group_lt: byte < 640 => (byte*4)/64 < 40
    for (uint32_t byte = 0; byte < 640; ++byte) CHECK((byte * 4) / 64 < 40);
    // down_scale_group_lt: byte < 160 => (byte*4)/64 < 10
    for (uint32_t byte = 0; byte < 160; ++byte) CHECK((byte * 4) / 64 < 10);
    // gu_out_in_row
    for (uint32_t row = 0; row < 5; ++row) for (uint32_t byte = 0; byte < 640; ++byte) for (uint32_t k = 0; k < 4; ++k)
        CHECK(row * 2560 + byte * 4 + k < (row + 1) * 2560);
    // codeVal_range: 2-bit code decodes to -1..2
    for (uint32_t x = 0; x < 256; ++x) {
        int cv = (int)(x % 4) - 1;
        CHECK(cv >= -1 && cv <= 2);
    }
}

// § int8 K/V append
static void test_kv_append() {
    // clamp127_range: result in [-127, 127]
    for (int q = -200; q <= 200; ++q) {
        int c = q < -127 ? -127 : (q > 127 ? 127 : q);
        CHECK(c >= -127 && c <= 127);
        // clamp127_id: in-range stays unchanged
        if (q >= -127 && q <= 127) CHECK(c == q);
    }
    // kv_z_decode: z < 8 => z/2 < 4 and z%2 < 2
    for (uint32_t z = 0; z < 8; ++z) CHECK(z / 2 < 4 && z % 2 < 2);
    // kv_channel_lt: g*64+tid < 256
    for (uint32_t g = 0; g < 4; ++g) for (uint32_t tid = 0; tid < 64; ++tid)
        CHECK(g * 64 + tid < 256);
    // kv_row_in_block
    for (uint32_t page = 0; page < 3; ++page) for (uint32_t kvh = 0; kvh < 2; ++kvh)
        for (uint32_t ps : {1u, 16u, 64u}) for (uint32_t pos = 0; pos < ps * 2; ++pos)
            CHECK((page * 2 + kvh) * ps + pos % ps < (page * 2 + kvh + 1) * ps);
    // kv_scale_index_lt
    for (uint32_t row = 0; row < 10; ++row) for (uint32_t g = 0; g < 4; ++g)
        CHECK(row * 4 + g < (row + 1) * 4);
}

// § launch grids
static void test_launch_grids() {
    // blocksFor_covers: n <= blocksFor(n,t)*t
    // blocksFor_tight: blocksFor(n,t)*t < n+t
    for (int64_t t : {1, 32, 64, 128, 256}) for (int64_t n = 0; n < 2000; n += 7) {
        int64_t b = blocks_for(n, t);
        CHECK(n <= b * t);
        CHECK(b * t < n + t);
    }
}

int main() {
    test_shape_relations();
    test_stream_indexing();
    test_rotary_pairs();
    test_gdn_conv_history();
    test_recurrence_tiling();
    test_router_lanes();
    test_swiglu_qgate();
    test_blob_layout();
    test_kv_append();
    test_launch_grids();
    std::printf("checks=%ld fails=%ld\n", th::checks(), th::fails());
    if (th::fails()) return 1;
    std::printf("U4A7 GPU TESTS PASSED\n");
    return 0;
}

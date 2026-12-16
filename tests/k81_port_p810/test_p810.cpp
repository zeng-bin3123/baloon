// Unit p81030368e8: invariants of KV-Q8 sizing, fused gated-residual limits,
// IQ4 row/expert geometry and the native-GDN switch, on the real host implementations.
// Port table correctness is verified by the kernel, not by this test.
#include <cstdint>
#include <cstdio>
#include "baloon/port_kernels_ref.hpp"
#include "baloon/port_scalar.hpp"
using namespace baloon::refk;
static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
int main() {
    // KV-Q8: one int8 per value + one fp16 scale per KV_Q8_GROUP values; invalid shapes size to 0
    CHECK(KV_Q8_GROUP == 64);
    for (int h = 1; h <= 8; ++h) for (int d = 64; d <= 512; d += 64)
        CHECK(kv_q8_bytes_per_cell(h, d) == (int64_t)h * d + (int64_t)h * (d / KV_Q8_GROUP) * 2);
    CHECK(kv_q8_bytes_per_cell(2, 100) == 0 && kv_q8_bytes_per_cell(0, 64) == 0 && kv_q8_bytes_per_cell(2, 0) == 0 && kv_q8_bytes_per_cell(-1, 64) == 0);
    // fused gated residual: supported iff 1 <= T <= kFusedGrMaxT and n, hc > 0
    CHECK(kFusedGrMaxT == 8);
    for (int T = -1; T <= kFusedGrMaxT + 3; ++T) CHECK(fused_gr_supported(T, 4, 2) == (T >= 1 && T <= kFusedGrMaxT));
    CHECK(!fused_gr_supported(1, 0, 2) && !fused_gr_supported(1, 4, 0));
    // IQ4 geometry
    CHECK(iq_supported(kTypeIq4Nl) && iq_supported(kTypeIq4Xs) && !iq_supported(0) && !iq_supported(21));
    CHECK(iq_row_bytes(kTypeIq4Nl, 64) == 36 && iq_row_bytes(kTypeIq4Xs, 512) == 272);
    CHECK(iq_row_bytes(kTypeIq4Nl, 33) == 0 && iq_row_bytes(kTypeIq4Xs, 255) == 0 && iq_row_bytes(kTypeIq4Nl, 0) == 0 && iq_row_bytes(7, 64) == 0);
    for (int type : {kTypeIq4Nl, kTypeIq4Xs}) {
        const int E = 512, F = 256; NativeExpertLayout l = native_expert_layout(type, E, F);
        CHECK(l.ok && l.gu_row_bytes == iq_row_bytes(type, E) && l.down_row_bytes == iq_row_bytes(type, F));
        CHECK(l.up_off == (int64_t)F * l.gu_row_bytes && l.down_off == 2 * l.up_off && l.bytes == l.down_off + (int64_t)E * l.down_row_bytes);
        CHECK(!native_expert_layout(type, E, 100).ok && !native_expert_layout(type, 100, F).ok);
    }
    CHECK(!native_expert_layout(3, 512, 256).ok);
    CHECK(native_expert_scratch_bytes(512, 256) == 4ull * (512 + 2 * 256 + 512));
    // native GDN switch: default on, set/get round-trips
    CHECK(native_gdn_enabled()); native_gdn_set_enabled(false); CHECK(!native_gdn_enabled()); native_gdn_set_enabled(true); CHECK(native_gdn_enabled());
    std::printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}

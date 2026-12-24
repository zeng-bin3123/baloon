// test_weights.cpp - unit u24612d87cf, DenseWeightTable theory on the host: WeightKind and its conversions (BF16-in-F32
// high half exact, F16-in-F32 a real RNE conversion), fp16 scale widening, codes|scales|offsets order, quantized() and
// wants_q8k(), the arena-size refusal and skipped tensors that keep their metadata with resident = false.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "baloon/core_layer.hpp"
#include "baloon/core_weights.hpp"
#include "baloon/f16_conversion.hpp"
using namespace baloon::core;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
static void put32(std::vector<uint8_t>& b, float f) { uint8_t t[4]; std::memcpy(t, &f, 4); b.insert(b.end(), t, t + 4); }
static void put16(std::vector<uint8_t>& b, uint16_t h) { b.push_back((uint8_t)h); b.push_back((uint8_t)(h >> 8)); }

int main() {
    CHECK((int)WeightKind::Verbatim == 0 && (int)WeightKind::Bf16InF32 == 1 && (int)WeightKind::F32 == 2 && (int)WeightKind::F16InF32 == 3);
    CHECK(conv_for(false, 1) == WConv::Bf16High && conv_for(false, 3) == WConv::ToF16 && conv_for(false, 2) == WConv::Copy && conv_for(false, 0) == WConv::Copy);
    CHECK(conv_for(true, 4) == WConv::Copy && weight_kind(map_kind(5)) == WeightKind::F16InF32);
    // pack: bf16-in-f32 row (2 values), f16-in-f32 row (2 values), quantized row (codes 8 | fp16 scales 2x2 B | offsets 4)
    std::vector<uint8_t> pack;
    put32(pack, 1.0f); put32(pack, -2.5f);                                   // exact bf16 values
    const float sticky = 1.0f + std::ldexp(1.0f, -11) + std::ldexp(1.0f, -23); // RNE -> 0x3C01, truncation -> 0x3C00
    put32(pack, sticky); put32(pack, 65520.0f);                              // 65520 rounds up to inf (0x7C00)
    for (int i = 0; i < 8; ++i) pack.push_back((uint8_t)(0xA0 + i));
    put16(pack, 0x3C00); put16(pack, 0xC000);                                // fp16 1.0, -2.0
    for (int i = 0; i < 4; ++i) pack.push_back((uint8_t)(0x10 + i));
    const std::string idx =
        "# name kind src_off src_bytes dst_bytes codes scales offset fp16\n"
        "w.bf16 1 0 8 4 0 0 0 0\n"
        "w.f16 3 8 8 4 0 0 0 0\n"
        "w.q 0 16 16 20 8 8 4 1\n";
    auto rd = [&](uint64_t off, uint64_t n, uint8_t* d) { if (off + n > pack.size()) return false; std::memcpy(d, pack.data() + off, n); return true; };
    WeightTable t;
    std::string err;
    CHECK(t.place(idx, {}, &err));
    const uint64_t pool = t.pool_bytes();
    std::vector<uint8_t> small(pool ? pool - 1 : 0), arena(pool + 64, 0xEE);
    CHECK(!t.load_from(idx, rd, small.data(), small.size(), {}, &err) && err == "arena smaller than the weight pool");
    CHECK(t.load_from(idx, rd, arena.data(), arena.size(), {}, &err));
    const WIndexRow* b = t.find("w.bf16"); const WIndexRow* h = t.find("w.f16"); const WIndexRow* q = t.find("w.q");
    CHECK(b && h && q && b->resident() && h->resident() && q->resident() && q->quantized() && !b->quantized());
    uint16_t v[2];
    std::memcpy(v, arena.data() + b->arena_off, 4); CHECK(v[0] == 0x3F80 && v[1] == 0xC020);               // high halves, exact
    std::memcpy(v, arena.data() + h->arena_off, 4); CHECK(v[0] == 0x3C01 && v[1] == 0x7C00);               // real RNE, not truncation
    CHECK(baloon::f16::float_high_half(sticky) != 0x3C01);
    const uint8_t* qa = arena.data() + q->arena_off;
    CHECK(qa[0] == 0xA0 && qa[7] == 0xA7);                                                                 // codes first
    float s0, s1; std::memcpy(&s0, qa + 8, 4); std::memcpy(&s1, qa + 12, 4); CHECK(s0 == 1.0f && s1 == -2.0f); // scales widened, 4 B each
    CHECK(qa[16] == 0x10 && qa[19] == 0x13);                                                               // offsets last
    CHECK(fp16_scale_src_bytes(q->scales) == 4 && widened_scale_bytes(4) == q->scales);
    // skip: metadata kept, no data, resident = false, the arena is compacted
    WeightTable t2;
    std::vector<uint8_t> a2(pool + 64, 0xEE);
    CHECK(t2.load_from(idx, rd, a2.data(), a2.size(), {"w.f16"}, &err));
    const WIndexRow* hs = t2.find("w.f16");
    CHECK(hs && !hs->resident() && hs->src_bytes == 8 && hs->dst_bytes == 4 && t2.pool_bytes() < pool);
    // WeightRef: quantized() <=> code_bits != 0, wants_q8k <=> act_kind = 1
    WeightRef r; CHECK(!r.quantized() && r.act_kind() == 0);
    r.code_bits = 2; r.wants_q8k = true; CHECK(r.quantized() && r.act_kind() == 1);
    if (fails) { std::printf("WEIGHTS TESTS FAILED (%d)\n", fails); return 1; }
    std::printf("WEIGHTS TESTS PASSED\n");
    return 0;
}

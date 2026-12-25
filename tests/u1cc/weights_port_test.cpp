// weights_port_test.cpp - behaviour test of the dense-weight loader port (src/core/weights.cpp) against the
// DenseWeightLoader theory, on real pack files written to a temporary directory.
#include "baloon/core_weights.hpp"
#include "baloon/f16_conversion.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace dn = baloon::core::dense;
using baloon::core::WeightKind;
namespace f16 = baloon::f16;

static int g_fail = 0, g_pass = 0;
#define CHECK(c, what) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, what); } } while (0)

struct Pack {
    std::string dir;
    std::vector<uint8_t> dense;
    std::vector<std::string> rows;
    int align = 256;
    uint64_t pool = 0;
    explicit Pack(const std::string& d) : dir(d) { mkdir(dir.c_str(), 0755); }
    uint64_t add_bytes(const void* p, size_t n) { const uint64_t at = dense.size(); dense.insert(dense.end(), (const uint8_t*)p, (const uint8_t*)p + n); return at; }
    // name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias group codebook has_offset codes scales offset fp16 act
    void row(const std::string& name, int kind, uint64_t so, uint64_t sb, uint64_t db, long long ne0, long long ne1,
             int bits = 0, uint64_t codes = 0, uint64_t scales = 0, uint64_t offset = 0, int fp16 = 0) {
        char b[512];
        std::snprintf(b, sizeof b, "%s 0 %d %llu %llu %llu %llu %lld %lld %d -1 64 0 %d %llu %llu %llu %d 0", name.c_str(), kind,
                      (unsigned long long)so, (unsigned long long)sb, (unsigned long long)pool, (unsigned long long)db, ne0, ne1,
                      bits, offset ? 1 : 0, (unsigned long long)codes, (unsigned long long)scales, (unsigned long long)offset, fp16);
        rows.push_back(b);
        pool += (db + align - 1) / align * align;
    }
    void write(const std::string& extra_row = "") {
        FILE* f = std::fopen((dir + "/index.txt").c_str(), "wb");
        std::fprintf(f, "# align %d pool %llu tensors %zu\n", align, (unsigned long long)pool, rows.size());
        for (auto& r : rows) std::fprintf(f, "%s\n", r.c_str());
        if (!extra_row.empty()) std::fprintf(f, "%s\n", extra_row.c_str());
        std::fclose(f);
        f = std::fopen((dir + "/dense.bin").c_str(), "wb");
        std::fwrite(dense.data(), 1, dense.size(), f);
        std::fclose(f);
    }
};
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main() {
    const std::string root = "/tmp/u1cc_weights_port";
    mkdir(root.c_str(), 0755);
    // ---- the conversions ----
    {
        Pack p(root + "/conv");
        p.align = 512;
        // promoted bf16-in-f32 (kind 1) and f16-in-f32 (kind 3), larger than one CHUNK: 3 Mi elements = 12 MiB in
        const size_t E = 3u << 20;
        std::vector<float> big(E);
        for (size_t i = 0; i < E; ++i) big[i] = (float)std::sin((double)i * 0.001) * 3.0f + (float)(i % 97) * 0.01f;
        const uint64_t o1 = p.add_bytes(big.data(), E * 4);
        p.row("bf16.big", 1, o1, E * 4, E * 2, (long long)E, 1);
        std::vector<float> small(1000);
        for (size_t i = 0; i < small.size(); ++i) small[i] = 0.1f * (float)i - 7.3f;
        const uint64_t o2 = p.add_bytes(small.data(), small.size() * 4);
        p.row("f16.small", 3, o2, 4000, 2000, 1000, 1);
        // raw bf16 (kind 4): already 16-bit, copied
        std::vector<uint16_t> raw(500);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint16_t)(0x3f80 + i);
        const uint64_t o3 = p.add_bytes(raw.data(), 1000);
        p.row("raw.bf16", 4, o3, 1000, 1000, 500, 1);
        // quantized: codes | fp16 scales (half the arena size) | offset, the scale plane larger than one CHUNK
        const size_t NS = (5u << 20) / 2 + 3;            // fp16 scales: 5 MiB + 6 B in the pack, 10 MiB + 12 B in the arena
        std::vector<uint8_t> codes(4096);
        for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t)(i * 7);
        std::vector<uint16_t> sc(NS);
        for (size_t i = 0; i < NS; ++i) sc[i] = (uint16_t)((i * 2654435761u) & 0x7bff);   // finite halves
        std::vector<uint8_t> off(64, 0x5a);
        const uint64_t o4 = p.add_bytes(codes.data(), codes.size());
        p.add_bytes(sc.data(), NS * 2);
        p.add_bytes(off.data(), off.size());
        p.row("quant", 0, o4, codes.size() + NS * 2 + off.size(), codes.size() + NS * 4 + off.size(), 64, 64, 2, codes.size(), NS * 4, off.size(), 1);
        p.write();
        std::vector<uint8_t> arena((size_t)p.pool + 4096, 0xcc);
        dn::WeightTable wt;
        std::string err;
        uint64_t pool = 0;
        CHECK(dn::WeightTable::pool_bytes(p.dir, pool, err) && pool == p.pool, "pool_bytes reads the header's pool");
        const bool ok = wt.load(p.dir, arena.data(), arena.size(), err);
        CHECK(ok, "load");
        if (!ok) std::printf("  err: %s\n", err.c_str());
        const dn::WeightRef* b = wt.find("bf16.big");
        bool hi = b && b->kind == WeightKind::Bf16InF32 && b->bytes == E * 2;
        for (size_t i = 0; hi && i < E; ++i) { uint16_t h; std::memcpy(&h, (const uint8_t*)b->data + 2 * i, 2); hi = h == (uint16_t)(bits(big[i]) >> 16); }
        CHECK(hi, "bf16 = exactly the high 16 bits, across the CHUNK boundaries (each chunk's output after the previous)");
        const dn::WeightRef* s = wt.find("f16.small");
        bool h16 = s && s->kind == WeightKind::F16InF32;
        for (size_t i = 0; h16 && i < small.size(); ++i) { uint16_t h; std::memcpy(&h, (const uint8_t*)s->data + 2 * i, 2); h16 = h == f16::float_to_half(small[i]); }
        CHECK(h16, "f16-in-f32: a real f32 -> f16 rounding, 4 B in, 2 B out");
        const dn::WeightRef* r = wt.find("raw.bf16");
        CHECK(r && r->kind == WeightKind::Bf16InF32 && std::memcmp(r->data, raw.data(), 1000) == 0, "kind 4 -> engine kind 1, copied");
        CHECK(wt.report().re_rounded == 2, "only the two promoted tensors were re-rounded (not the raw16 one)");
        const dn::WeightRef* q = wt.find("quant");
        bool qq = q && std::memcmp(q->data, codes.data(), codes.size()) == 0;
        const uint8_t* sp = q ? (const uint8_t*)q->data + codes.size() : nullptr;
        for (size_t i = 0; qq && i < NS; ++i) { float f; std::memcpy(&f, sp + 4 * i, 4); qq = bits(f) == bits(f16::half_to_float(sc[i])); }
        CHECK(qq, "codes copied; the fp16 scale plane (larger than a CHUNK) widened exactly to f32");
        CHECK(q && std::memcmp(sp + NS * 4, off.data(), off.size()) == 0, "the offset plane follows the widened scales");
        bool aligned = true;
        for (auto& kv : wt.all()) aligned = aligned && ((const uint8_t*)kv.second.data - arena.data()) % 512 == 0;
        CHECK(aligned, "rows placed at the index alignment");
    }
    // ---- the skip set ----
    {
        Pack p(root + "/skip");
        p.align = 1024;
        std::vector<uint16_t> a(300, 1), b(700, 2), c(100, 3);
        const uint64_t oa = p.add_bytes(a.data(), 600), ob = p.add_bytes(b.data(), 1400), oc = p.add_bytes(c.data(), 200);
        p.row("a", 5, oa, 600, 600, 300, 1);
        p.row("b", 5, ob, 1400, 1400, 700, 1);
        p.row("c", 5, oc, 200, 200, 100, 1);
        p.write();
        std::set<std::string> skip = {"b"};
        uint64_t compact = 0;
        std::string err;
        CHECK(dn::WeightTable::pool_bytes(p.dir, compact, err, &skip) && compact == 2048, "pool_bytes with the skip set: kept rows at the alignment");
        std::vector<uint8_t> arena(compact, 0);
        dn::WeightTable wt;
        CHECK(wt.load(p.dir, arena.data(), arena.size(), err, &skip), "a compact arena is enough with the skip set");
        CHECK(wt.report().arena_bytes == compact, "load reports the same compact total");
        const dn::WeightRef* rb = wt.find("b");
        CHECK(rb && rb->data == nullptr && !rb->resident && rb->bytes == 1400 && rb->ne0 == 700, "a skipped row keeps its metadata, gets no bytes");
        CHECK(wt.find("a")->data == arena.data() && wt.find("c")->data == arena.data() + 1024, "kept rows re-placed in index order");
        dn::WeightTable full;
        CHECK(!full.load(p.dir, arena.data(), arena.size(), err) && err.find("needs") != std::string::npos, "without the skip set the compact arena is refused");
    }
    // ---- refusals ----
    {
        Pack p(root + "/bad");
        std::vector<float> v(10, 1.0f);
        const uint64_t o = p.add_bytes(v.data(), 40);
        p.row("ok", 2, o, 40, 40, 10, 1);
        p.write("short 0 2 0 40 0 40 10 1 0 0 64 0 0 0 0 0 0");      // 18 fields
        dn::WeightTable wt; std::string err;
        std::vector<uint8_t> arena(4096);
        CHECK(!wt.load(p.dir, arena.data(), arena.size(), err) && err.find("18 of 19") != std::string::npos, "a row without all 19 fields refuses the load");
        Pack q(root + "/promo");
        const uint64_t o2 = q.add_bytes(v.data(), 40);
        q.row("promo", 1, o2, 40, 40, 10, 1);                         // 4 B/elem in but 4 B/elem out
        q.write();
        CHECK(!wt.load(q.dir, arena.data(), arena.size(), err) && err.find("promoted") != std::string::npos, "a promoted tensor must be 4 B in and 2 B out");
        Pack s(root + "/segs");
        std::vector<uint8_t> blob(300);
        const uint64_t o3 = s.add_bytes(blob.data(), blob.size());
        s.row("quant", 0, o3, 300, 400, 8, 8, 2, 100, 200, 0, 0);    // codes 100 + scales 200 = 300 in, 300 out != 400
        s.write();
        CHECK(!wt.load(s.dir, arena.data(), arena.size(), err) && err.find("segments cover") != std::string::npos, "the segments must cover both recorded totals");
    }
    // ---- fp16 -> f32 widening is exact for every finite half ----
    {
        bool exact = true;
        for (uint32_t h = 0; h < 0x10000; ++h) {
            if ((h & 0x7c00) == 0x7c00) continue;
            exact = exact && f16::float_to_half(f16::half_to_float((uint16_t)h)) == (uint16_t)h;
        }
        CHECK(exact, "widening then narrowing returns every finite half");
    }
    std::printf("weights_port_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

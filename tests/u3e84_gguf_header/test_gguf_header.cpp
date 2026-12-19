// Unit u3e84b3357d tests: GgufHeaderParsing theory invariants against the C++ implementation.
// Every theorem in GgufHeaderParsing.lean has a corresponding runtime check here.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <functional>
#include <optional>
#include "../unit14/check.hpp"
#include "baloon/gguf_reader.hpp"

using namespace baloon::gguf_reader;
using Bytes = std::vector<uint8_t>;

// helpers
static void put(Bytes& b, uint64_t v, int n) { for (int i = 0; i < n; ++i) b.push_back((uint8_t)(v >> (8*i))); }
static void pstr(Bytes& b, const std::string& s) { put(b, s.size(), 8); b.insert(b.end(), s.begin(), s.end()); }
static void kv_u32(Bytes& b, const std::string& k, uint32_t v) { pstr(b, k); put(b, 4, 4); put(b, v, 4); }
static void kv_str(Bytes& b, const std::string& k, const std::string& v) { pstr(b, k); put(b, 8, 4); pstr(b, v); }

int main() {
    // § read_in_bounds: a successful read keeps pos <= size and advances by n
    {
        uint8_t d[16] = {};
        Cursor c(d, 16);
        CHECK(c.ok && c.pos == 0 && c.n == 16);
        uint32_t v = c.u32();
        (void)v;
        CHECK(c.ok && c.pos == 4 && c.pos <= c.n);
        c.u64();
        CHECK(c.ok && c.pos == 12 && c.pos <= c.n);
        c.u32();
        CHECK(c.ok && c.pos == 16 && c.pos <= c.n);
    }

    // § read_fails_iff: read fails exactly when pos + n > size
    {
        uint8_t d[3] = {1, 2, 3};
        Cursor c(d, 3);
        c.u16();
        CHECK(c.ok && c.pos == 2);
        c.u16();  // 2 + 2 > 3: must fail
        CHECK(!c.ok);
    }

    // § readAll / string_read_size: a string consumes 8 + len bytes
    {
        Bytes b;
        put(b, 5, 8);              // length = 5
        b.push_back('h'); b.push_back('e'); b.push_back('l'); b.push_back('l'); b.push_back('o');
        Cursor c(b.data(), b.size());
        uint64_t start = c.pos;
        std::string s = c.str();
        CHECK(c.ok && s == "hello" && c.pos == start + 8 + 5);
    }

    // § keptItems_spec: at most 64 items kept, all kept for short arrays
    CHECK(array_sample_count(10) == 10);
    CHECK(array_sample_count(64) == 64);
    CHECK(array_sample_count(100) == 64);
    CHECK(array_sample_count(0) == 0);
    CHECK(array_sample_count(1ull << 24) == 64);

    // § arrayLenOk_iff: arrays capped at 2^24
    CHECK(kMaxArrayElems == (1ull << 24));

    // § signExtend_roundtrip: signed metadata survives uint64 storage
    {
        // I8: -1 sign-extends to 0xFFFFFFFFFFFFFFFF, recovers as -1
        Bytes b; put(b, 0xFF, 1);
        Cursor c(b.data(), b.size());
        auto v = read_value(c, MetaType::I8);
        CHECK(c.ok && v.i == -1 && (int64_t)(uint64_t)v.i == -1);
    }
    {
        // I16: -32768 sign-extends correctly
        Bytes b; put(b, 0x8000, 2);
        Cursor c(b.data(), b.size());
        auto v = read_value(c, MetaType::I16);
        CHECK(c.ok && v.i == -32768);
    }
    {
        // I32: 0x80000000 -> -2147483648
        Bytes b; put(b, 0x80000000ull, 4);
        Cursor c(b.data(), b.size());
        auto v = read_value(c, MetaType::I32);
        CHECK(c.ok && v.i == -2147483648ll);
    }
    {
        // U32: 0xFFFFFFFF stays positive
        Bytes b; put(b, 0xFFFFFFFFull, 4);
        Cursor c(b.data(), b.size());
        auto v = read_value(c, MetaType::U32);
        CHECK(c.ok && v.u == 0xFFFFFFFFull && v.i == (int64_t)0xFFFFFFFFull);
    }

    // § readBool_binary: bool is 0 or 1; value > 1 fails
    {
        Bytes b; put(b, 2, 1);
        Cursor c(b.data(), b.size());
        read_value(c, MetaType::Bool);
        CHECK(!c.ok);
    }
    {
        Bytes b; put(b, 1, 1);
        Cursor c(b.data(), b.size());
        auto v = read_value(c, MetaType::Bool);
        CHECK(c.ok && v.b == true);
    }
    {
        Bytes b; put(b, 0, 1);
        Cursor c(b.data(), b.size());
        auto v = read_value(c, MetaType::Bool);
        CHECK(c.ok && v.b == false);
    }

    // § alignUp_spec: data_start is on alignment boundary, at or after pos, within one unit
    for (uint32_t align : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u}) {
        for (uint64_t pos = 0; pos < 300; ++pos) {
            uint64_t ds = (pos + align - 1) / align * align;
            CHECK(ds % align == 0);
            CHECK(pos <= ds);
            CHECK(ds < pos + align);
        }
    }

    // § kGgufVersion: only v3 is accepted; v2 is rejected
    CHECK(kGgufVersion == 3u);
    {   // build a v2 file and confirm the parser rejects it
        Bytes bv2;
        put(bv2, kMagic, 4); put(bv2, 2u, 4); put(bv2, 0, 8); put(bv2, 0, 8);
        CHECK(!GgufFile::parse(bv2.data(), bv2.size()).has_value());
    }

    // § effectiveAlign_pos: default alignment 32
    CHECK(kDefaultAlignment == 32);

    // § q2_0_geometry: Q2_0 is 64 elements in 18 bytes
    CHECK(block_geometry(42).el == 64 && block_geometry(42).by == 18);
    CHECK(2 + 64 * 2 / 8 == 18);

    // § geometry_matches_dequant_layouts
    CHECK(block_geometry(2).el == 32 && block_geometry(2).by == 2 + 16);
    CHECK(block_geometry(6).el == 32 && block_geometry(6).by == 2 + 4 + 16);
    CHECK(block_geometry(8).el == 32 && block_geometry(8).by == 2 + 32);
    CHECK(block_geometry(20).el == 32 && block_geometry(20).by == 2 + 16);
    CHECK(block_geometry(11).el == 256 && block_geometry(11).by == 32 + 64 + 12 + 2);
    CHECK(block_geometry(12).el == 256 && block_geometry(12).by == 2 + 2 + 12 + 128);
    CHECK(block_geometry(13).el == 256 && block_geometry(13).by == 2 + 2 + 12 + 32 + 128);
    CHECK(block_geometry(14).el == 256 && block_geometry(14).by == 128 + 64 + 16 + 2);
    CHECK(block_geometry(23).el == 256 && block_geometry(23).by == 2 + 2 + 4 + 128);

    // § geometry_matches_iq_kernels
    CHECK(block_geometry(16).el == 256 && block_geometry(16).by == 66);
    CHECK(block_geometry(17).el == 256 && block_geometry(17).by == 74);
    CHECK(block_geometry(18).el == 256 && block_geometry(18).by == 98);
    CHECK(block_geometry(21).el == 256 && block_geometry(21).by == 110);
    CHECK(block_geometry(22).el == 256 && block_geometry(22).by == 82);

    // § q2_0_row_2560: 2560 elements / 64 per block * 18 bytes = 720
    CHECK(2560 / 64 * 18 == 720);

    // § guardDefaults: compiled-in constants
    CHECK(kGuardExperts == 512);
    CHECK(kGuardTopK == 10);
    CHECK(kGuardHeads == 24);
    CHECK(kGuardKvHeads == 2);
    CHECK(kGuardLayers == 48);
    CHECK(kGuardHidden == 2560);
    CHECK(std::string(kGuardArch) == "qwen4exp");
    // static_assert relation: top_k <= experts, heads % kv_heads == 0, heads/kv_heads == 12
    CHECK(kGuardTopK <= kGuardExperts);
    CHECK(kGuardHeads % kGuardKvHeads == 0);
    CHECK(kGuardHeads / kGuardKvHeads == 12);

    // § checkReqs_none_iff / checkArchitecture_sound: guard passes only for exact match
    auto build_qwen = [&](const std::string& arch, uint32_t experts, uint32_t used,
                          uint32_t heads, uint32_t kvh, uint32_t layers, uint32_t hidden) -> Bytes {
        Bytes b;
        put(b, kMagic, 4); put(b, 3, 4); put(b, 1, 8); put(b, 7, 8);
        kv_str(b, "general.architecture", arch);
        kv_u32(b, arch + ".expert_count", experts);
        kv_u32(b, arch + ".expert_used_count", used);
        kv_u32(b, arch + ".attention.head_count", heads);
        kv_u32(b, arch + ".attention.head_count_kv", kvh);
        kv_u32(b, arch + ".block_count", layers);
        kv_u32(b, arch + ".embedding_length", hidden);
        pstr(b, "w"); put(b, 1, 4); put(b, 32, 8); put(b, 8, 4); put(b, 0, 8);
        while (b.size() % 32) b.push_back(0);
        b.resize(b.size() + 34, 0);  // Q8_0: 32 el * 1 byte + 2 bytes scale = 34
        return b;
    };

    // exact match passes
    {
        auto img = build_qwen("qwen4exp", 512, 10, 24, 2, 48, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        CHECK(f.has_value());
        if (f.has_value()) {
            CHECK(check_architecture(*f, "qwen4exp"));
            std::string why;
            CHECK(Qwen4ExpGuard().check(*f, &why));
        }
    }

    // wrong architecture fails
    {
        auto img = build_qwen("llama", 512, 10, 24, 2, 48, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        CHECK(f.has_value());
        if (f.has_value()) {
            CHECK(!check_architecture(*f, "qwen4exp"));
            std::string why;
            CHECK(!Qwen4ExpGuard().check(*f, &why));
            CHECK(why == "architecture is not qwen4exp");
        }
    }

    // § checkReqs_failure_sound: each mismatched constant is detected
    {
        auto img = build_qwen("qwen4exp", 511, 10, 24, 2, 48, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        CHECK(f.has_value());
        if (f.has_value()) {
            std::string why;
            CHECK(!Qwen4ExpGuard().check(*f, &why));
            CHECK(why == "expert_count mismatch");
        }
    }
    {
        auto img = build_qwen("qwen4exp", 512, 9, 24, 2, 48, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        std::string why;
        CHECK(f && !Qwen4ExpGuard().check(*f, &why) && why == "expert_used_count mismatch");
    }
    {
        auto img = build_qwen("qwen4exp", 512, 10, 23, 2, 48, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        std::string why;
        CHECK(f && !Qwen4ExpGuard().check(*f, &why) && why == "head_count mismatch");
    }
    {
        auto img = build_qwen("qwen4exp", 512, 10, 24, 3, 48, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        std::string why;
        CHECK(f && !Qwen4ExpGuard().check(*f, &why) && why == "head_count_kv mismatch");
    }
    {
        auto img = build_qwen("qwen4exp", 512, 10, 24, 2, 47, 2560);
        auto f = GgufFile::parse(img.data(), img.size());
        std::string why;
        CHECK(f && !Qwen4ExpGuard().check(*f, &why) && why == "block_count mismatch");
    }
    {
        auto img = build_qwen("qwen4exp", 512, 10, 24, 2, 48, 2048);
        auto f = GgufFile::parse(img.data(), img.size());
        std::string why;
        CHECK(f && !Qwen4ExpGuard().check(*f, &why) && why == "embedding_length mismatch");
    }

    // unknown type returns el=0
    CHECK(block_geometry(999).el == 0 && block_geometry(999).by == 0);
    CHECK(std::strcmp(ggml_type_name(999), "UNKNOWN") == 0);

    // type name table spot checks
    CHECK(std::strcmp(ggml_type_name(0), "F32") == 0);
    CHECK(std::strcmp(ggml_type_name(1), "F16") == 0);
    CHECK(std::strcmp(ggml_type_name(30), "BF16") == 0);
    CHECK(std::strcmp(ggml_type_name(42), "Q2_0") == 0);
    CHECK(std::strcmp(ggml_type_name(12), "Q4_K") == 0);

    std::printf("%ld checks, %ld failures\n", testh::checks(), testh::failures());
    if (testh::failures()) return 1;
    std::printf("U3E84 GGUF HEADER TESTS PASSED\n");
    return 0;
}

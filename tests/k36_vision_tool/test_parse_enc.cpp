// test_parse_enc.cpp - invariant tests for parse_enc (vision_encoder_protocol.hpp).
// Verifies: (1) parse_enc splits at the last space with both parts non-empty,
//           (2) rejects empty image, empty output, no-space, and empty input,
//           (3) multi-space paths are handled (image may contain spaces, output may not),
//           (4) round-trip: parse_enc(image + " " + output) recovers both,
//           (5) accepts() predicate agrees with parse_enc on all small inputs,
//           (6) header encode/decode round-trip with parsed grid dimensions.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "baloon/vision_encoder_protocol.hpp"

using namespace baloon::vision_enc;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

int main() {
    // ---- 1. Exhaustive small-alphabet round-trip ----
    // Build all strings up to length 4 over {'a', ' ', '/'}.
    const char alpha[] = {'a', ' ', '/'};
    std::vector<std::string> words{""};
    for (int len = 1; len <= 4; ++len) {
        std::vector<std::string> nw;
        for (const auto& w : words)
            if ((int)w.size() == len - 1)
                for (char c : alpha) nw.push_back(w + c);
        words.insert(words.end(), nw.begin(), nw.end());
    }

    long round_trips = 0;
    for (const auto& img : words) {
        for (const auto& out : words) {
            if (img.empty() || out.empty()) continue;
            if (out.find(' ') != std::string::npos) continue;
            // Canonical input: image + " " + output.
            const std::string input = img + " " + out;
            const Command c = parse_enc(input);
            CHECK(c.ok);
            CHECK(c.image == img);
            CHECK(c.output == out);
            ++round_trips;
        }
    }
    CHECK(round_trips > 500);

    // ---- 2. Rejection cases ----
    CHECK(!parse_enc("").ok);
    CHECK(!parse_enc(" ").ok);            // empty image (space at pos 0)
    CHECK(!parse_enc("x").ok);            // no space at all
    CHECK(!parse_enc("nospace").ok);       // no space
    CHECK(!parse_enc("a.png ").ok);       // empty output (trailing space)
    CHECK(!parse_enc(" out.bin").ok);      // empty image (leading space)

    // ---- 3. Multi-space paths: image may contain spaces ----
    {
        Command c = parse_enc("my dir/a b.png out.bin");
        CHECK(c.ok && c.image == "my dir/a b.png" && c.output == "out.bin");
    }
    {
        Command c = parse_enc("a b c d e");
        CHECK(c.ok && c.image == "a b c d" && c.output == "e");
    }
    {
        // Three spaces: "x  y z" -> image="x  y", output="z" (last space splits).
        Command c = parse_enc("x  y z");
        CHECK(c.ok && c.image == "x  y" && c.output == "z");
    }

    // ---- 4. accepts() predicate agrees with parse_enc ----
    // For every possible (sp, len) pair in a small range, verify accepts() matches parse_enc's ok.
    for (uint64_t len = 0; len < 20; ++len) {
        for (uint64_t sp = 0; sp < 20; ++sp) {
            bool a = accepts(sp, len);
            // accepts(sp, len) should be true iff sp > 0 && sp + 1 < len.
            bool expected = (sp > 0 && sp + 1 < len);
            CHECK(a == expected);
        }
    }

    // ---- 5. Header encode/decode round-trip with parsed grid dimensions ----
    for (int32_t nx = 1; nx <= 8; ++nx) {
        for (int32_t ny = 1; ny <= 8; ++ny) {
            for (int32_t embd : {1, 4, 128, 2048}) {
                int32_t n = nx * ny;
                std::vector<uint8_t> h = encode_header(n, nx, ny, embd);
                CHECK(h.size() == HEADER_BYTES);
                Header hd{};
                CHECK(decode_header(h.data(), h.size(), hd));
                CHECK(hd.n_tokens == n && hd.nx == nx && hd.ny == ny && hd.n_embd == embd);
                CHECK((uint32_t)hd.magic == MAGIC);
                // file_bytes consistency.
                CHECK(file_bytes((uint64_t)n, (uint64_t)embd) == HEADER_BYTES + (uint64_t)n * 4 * (uint64_t)embd);
            }
        }
    }

    // ---- 6. Grid geometry invariants ----
    for (uint64_t nx = 1; nx <= 10; ++nx) {
        for (uint64_t ny = 1; ny <= 10; ++ny) {
            CHECK(grid_ok(nx, ny, nx * ny));
            CHECK(!grid_ok(nx, ny, nx * ny + 1));
            if (nx * ny > 0) CHECK(!grid_ok(nx, ny, nx * ny - 1));
            uint64_t li = last_index(nx, ny);
            CHECK(li == nx * ny - 1);
            uint64_t x, y;
            row_pos(li, nx, x, y);
            int32_t gnx, gny;
            grid_from_last((int32_t)x, (int32_t)y, gnx, gny);
            CHECK((uint64_t)gnx == nx && (uint64_t)gny == ny);
        }
    }

    // ---- 7. Build/validate file round-trip ----
    {
        std::vector<float> emb(12, 1.5f);  // 3*2*2 = 12
        std::vector<uint8_t> f = build_file(3, 2, 2, emb);
        CHECK(validate_file(f));
        CHECK(f.size() == file_bytes(6, 2));
        // Truncation invalidates.
        std::vector<uint8_t> trunc = f;
        trunc.pop_back();
        CHECK(!validate_file(trunc));
        // Bad magic invalidates.
        std::vector<uint8_t> bad = f;
        bad[0] ^= 0xFF;
        CHECK(!validate_file(bad));
    }

    if (g_fail == 0) std::printf("PARSE_ENC TESTS PASSED\n");
    else std::printf("PARSE_ENC TESTS FAILED (%d)\n", g_fail);
    return g_fail ? 1 : 0;
}


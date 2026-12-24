// PleReader stress tests against the reference contract: a prefill-sized chunk (16 x N rows) with many pages kept at
// most max_inflight deep, several tickets outstanding at once and collected out of order, a producer thread issuing
// while another collects, and close() with reads still in flight. Rows are compared byte-for-byte with the file.
#include <unistd.h>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "baloon/ple_reader.hpp"
#include "check.hpp"
using namespace baloon::pler;

static std::vector<uint8_t> make_file(const char* path, size_t size) {
    std::vector<uint8_t> v(size);
    th::Rng r(77);
    for (auto& b : v) b = (uint8_t)r.below(256);
    FILE* f = std::fopen(path, "wb");
    std::fwrite(v.data(), 1, v.size(), f);
    std::fclose(f);
    return v;
}

static void test_reader(bool thr) {
    const char* path = "/tmp/pk3_ple_reader.bin";
    const uint64_t TOFF = 8192 + 333, ROWS = 20000;
    const std::vector<uint8_t> f = make_file(path, TOFF + ROWS * ROW_BYTES);
    auto same = [&](const uint8_t* got, uint32_t r) { return std::memcmp(got, &f[TOFF + (uint64_t)r * ROW_BYTES], ROW_BYTES) == 0; };
    th::Rng rng(5);
    std::string err;
    PleReader rd;
    CHECK(rd.open(path, TOFF, ROWS, 4, 1024, err, thr));
    // a prefill chunk: 16 x 64 rows, far more pages than slots
    std::vector<uint32_t> chunk(16 * 64);
    for (auto& r : chunk) r = (uint32_t)rng.below(ROWS);
    std::vector<uint8_t> out(chunk.size() * ROW_BYTES);
    PleReader::Ticket t = rd.issue(chunk.data(), chunk.size(), out.data());
    CHECK(rd.collect(t, err));
    int bad = 0; for (size_t i = 0; i < chunk.size(); ++i) bad += !same(&out[i * ROW_BYTES], chunk[i]);
    CHECK(bad == 0);
    CHECK(rd.stats().requests == chunk.size() && rd.stats().reads + rd.stats().dedup_rows + rd.stats().cache_hits == chunk.size());
    // several tickets outstanding, collected in reverse order
    std::vector<std::vector<uint32_t>> rows(6); std::vector<std::vector<uint8_t>> outs(6); std::vector<PleReader::Ticket> ts;
    for (int k = 0; k < 6; ++k) {
        for (int i = 0; i < 16; ++i) rows[k].push_back((uint32_t)rng.below(ROWS));
        outs[k].assign(16 * ROW_BYTES, 0);
        ts.push_back(rd.issue(rows[k].data(), 16, outs[k].data()));
    }
    for (int k = 5; k >= 0; --k) {
        CHECK(rd.collect(ts[k], err));
        for (int i = 0; i < 16; ++i) CHECK(same(&outs[k][i * ROW_BYTES], rows[k][i]));
    }
    // close with reads in flight, then reopen and read again
    std::vector<uint8_t> drop(chunk.size() * ROW_BYTES);
    (void)rd.issue(chunk.data(), chunk.size(), drop.data());
    rd.close(); CHECK(!rd.is_open());
    CHECK(rd.open(path, TOFF, ROWS, 2, 0, err, thr));
    uint32_t r0 = 1234; uint8_t o[ROW_BYTES];
    t = rd.issue(&r0, 1, o); CHECK(rd.collect(t, err) && same(o, r0));
    rd.close();
    ::unlink(path);
}

// One thread issues and collects tokens back to back (the decode pattern) while the worker serves them.
static void test_decode_loop() {
    const char* path = "/tmp/pk3_ple_decode.bin";
    const uint64_t TOFF = 64, ROWS = 50000;
    const std::vector<uint8_t> f = make_file(path, TOFF + ROWS * ROW_BYTES);
    std::string err; PleReader rd;
    CHECK(rd.open(path, TOFF, ROWS, 16, 4096, err));
    int bad = 0;
    std::thread prod([&] {
        th::Rng rng(9); std::string e;
        for (int tok = 0; tok < 300; ++tok) {
            uint32_t rows[16]; uint8_t out[16 * ROW_BYTES];
            for (auto& r : rows) r = (uint32_t)rng.below(ROWS);
            PleReader::Ticket t = rd.issue(rows, 16, out);
            if (!rd.collect(t, e)) { ++bad; continue; }
            for (int i = 0; i < 16; ++i) bad += std::memcmp(out + i * ROW_BYTES, &f[TOFF + (uint64_t)rows[i] * ROW_BYTES], ROW_BYTES) != 0;
        }
    });
    prod.join();
    CHECK(bad == 0);
    CHECK(rd.stats().requests == 300 * 16);
    rd.close(); ::unlink(path);
}

int main() {
    test_reader(true);
    test_reader(false);
    test_decode_loop();
    std::printf("ple_reader checks=%ld failures=%ld\n", th::checks(), th::fails());
    if (th::fails()) { std::printf("PLE READER TESTS FAILED\n"); return 1; }
    std::printf("PLE READER TESTS PASSED\n");
    return 0;
}

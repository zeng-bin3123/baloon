// Unit 21/34: the PLE direct reader against the reference contract (ngram/ple_reader.hpp/.cpp), stated with LITERAL
// numbers (4096-byte page, 90-byte row, 8 ways, 65536 latency samples, max_inflight 1..1024) so that changing a constant
// or a rule in the port makes this test fail. Every scenario runs in both modes: io_thread (worker) and caller-thread.
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "baloon/ple_reader.hpp"
using namespace baloon::pler;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::vector<uint8_t> g_file;
static std::string g_path;
static const uint64_t TOFF = 4096 + 17, ROWS = 3000;
static const uint8_t* want(uint32_t r) { return &g_file[TOFF + (uint64_t)r * 90]; }

static void make_file() {
    char path[] = "/tmp/ple21_XXXXXX"; int fd = mkstemp(path); CHECK(fd >= 0);
    g_file.resize(TOFF + ROWS * 90 + 100); uint64_t x = 88172645463325252ull;
    for (auto& b : g_file) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; b = (uint8_t)x; }
    CHECK(::write(fd, g_file.data(), g_file.size()) == (ssize_t)g_file.size()); ::close(fd);
    g_path = path;
}

// ReaderStats::percentile: element min(n-1, (size_t)(q*(n-1)+0.5)) of the sorted samples; 0 when empty.
static void percentile_rule() {
    CHECK(ROW_BYTES == 90u && PAGE == 4096u);
    ReaderStats s; CHECK(s.percentile(0.5) == 0.0);
    s.read_us = {50, 10, 40, 20, 30};
    CHECK(s.percentile(0.0) == 10); CHECK(s.percentile(1.0) == 50); CHECK(s.percentile(0.5) == 30);
    CHECK(s.percentile(0.25) == 20);   // 0.25*4+0.5 = 1.5 -> 1
    CHECK(s.percentile(0.375) == 30);  // 2.0 -> 2
    CHECK(s.percentile(0.1) == 10);    // 0.9 -> 0 (truncation, not rounding to nearest of 0.4)
    CHECK(s.percentile(0.125) == 20);  // 1.0 -> 1 (llround(0.5)=1 too, but floor would give 0)
    CHECK(s.percentile(0.12) == 10);   // 0.98 -> 0
    CHECK(s.percentile(2.0) == 50);    // clamped to n-1
    s.read_us = {7}; CHECK(s.percentile(0.0) == 7 && s.percentile(1.0) == 7);
}

static void open_rules(bool thr) {
    std::string err;
    PleReader rd;
    CHECK(!rd.is_open());
    CHECK(!rd.open(g_path, TOFF, ROWS + 2, 64, 128, err, thr) && err.find("past the end") != std::string::npos);
    CHECK(rd.open(g_path, TOFF, ROWS + 1, 64, 128, err, thr));  // the 100 trailing bytes hold one more row
    CHECK(!rd.open(g_path, TOFF, ROWS, 0, 128, err, thr) && err.find("1..1024") != std::string::npos);
    CHECK(!rd.open(g_path, TOFF, ROWS, 1025, 128, err, thr));
    CHECK(rd.open(g_path, TOFF, ROWS, 1024, 128, err, thr));
    CHECK(!rd.open("/nonexistent/ple21", 0, 1, 8, 16, err, thr) && !rd.is_open());
    CHECK(rd.open(g_path, TOFF, ROWS, 3, 128, err, thr) && rd.is_open());
    CHECK(rd.cache_capacity() == 128 && rd.cache_size() == 0);
    CHECK(rd.open(g_path, TOFF, ROWS, 3, 130, err, thr) && rd.cache_capacity() == 128);  // whole sets of 8
    CHECK(rd.open(g_path, TOFF, ROWS, 3, 7, err, thr) && rd.cache_capacity() == 0);
    rd.close(); CHECK(!rd.is_open() && rd.cache_capacity() == 0);
}

static void end_to_end(bool thr) {
    std::string err;
    PleReader rd;
    CHECK(rd.open(g_path, TOFF, ROWS, 3, 128, err, thr));
    std::vector<uint32_t> rows; for (int i = 0; i < 700; ++i) rows.push_back((uint32_t)((i * 37 + 3) % ROWS));
    std::vector<uint8_t> out(rows.size() * 90, 0xEE);
    PleReader::Ticket t = rd.issue(rows.data(), rows.size(), out.data());
    CHECK(t.id != 0);
    CHECK(rd.collect(t, err));
    CHECK(!rd.collect(t, err) && err == "PleReader: unknown ticket");  // a ticket is collected once
    int bad = 0; for (size_t i = 0; i < rows.size(); ++i) bad += std::memcmp(&out[i * 90], want(rows[i]), 90) != 0;
    CHECK(bad == 0);
    // pages are deduplicated within a ticket: reads == distinct pages, the rest counted as dedup_rows
    std::vector<uint64_t> pages;
    for (uint32_t r : rows) pages.push_back((TOFF + (uint64_t)r * 90) / 4096);
    std::sort(pages.begin(), pages.end()); pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    const ReaderStats& s = rd.stats();
    CHECK(s.requests == 700 && s.cache_hits == 0);
    CHECK(s.reads == pages.size() && s.dedup_rows == 700 - pages.size());
    CHECK(s.read_us.size() == s.reads && s.bytes >= s.reads * 4096 && s.bytes <= s.reads * 8192);
    CHECK(s.read_us_sum >= 0 && s.wait_us >= 0 && s.late_injected == 0);
    CHECK(rd.cache_size() > 0 && rd.cache_size() <= 128);
    // tickets count up from 1
    uint32_t one_row = 5; uint8_t one[90];
    PleReader::Ticket t2 = rd.issue(&one_row, 1, one); CHECK(t2.id == t.id + 1); CHECK(rd.collect(t2, err));
    CHECK(std::memcmp(one, want(5), 90) == 0);
    // out-of-range rows produce 90 zero bytes, no read
    rd.reset_stats(); CHECK(rd.stats().requests == 0 && rd.stats().read_us.empty());
    uint32_t oob[2] = {(uint32_t)ROWS, 0xFFFFFFFFu}; uint8_t z[180]; std::memset(z, 0x77, sizeof z);
    PleReader::Ticket tz = rd.issue(oob, 2, z); CHECK(rd.collect(tz, err));
    bool zero = true; for (uint8_t b : z) zero &= b == 0;
    CHECK(zero && rd.stats().requests == 2 && rd.stats().reads == 0);
    // an empty request is a valid ticket
    PleReader::Ticket te = rd.issue(nullptr, 0, nullptr); CHECK(te.id != 0 && rd.collect(te, err));
    // row cache: a row fetched once is served from the cache the second time (no read)
    rd.reset_stats();
    uint32_t r7 = 7; uint8_t a[90], b[90];
    PleReader::Ticket ta = rd.issue(&r7, 1, a); CHECK(rd.collect(ta, err));
    PleReader::Ticket tb = rd.issue(&r7, 1, b); CHECK(rd.collect(tb, err));
    CHECK(rd.stats().reads == 1 && rd.stats().cache_hits == 1 && std::memcmp(a, b, 90) == 0 && std::memcmp(a, want(7), 90) == 0);
    // a row straddling a page boundary (needs a 2-page read) and the last row of the table
    uint32_t strad = 0; for (uint32_t r = 0; r < ROWS; ++r) { const uint64_t at = TOFF + (uint64_t)r * 90; if (at % 4096 + 90 > 4096) { strad = r; break; } }
    uint32_t edge[2] = {strad, (uint32_t)ROWS - 1}; uint8_t e2[180];
    PleReader::Ticket tg = rd.issue(edge, 2, e2); CHECK(rd.collect(tg, err));
    CHECK(std::memcmp(e2, want(strad), 90) == 0 && std::memcmp(e2 + 90, want(ROWS - 1), 90) == 0);
    // unknown ticket
    CHECK(!rd.collect(PleReader::Ticket{0xDEADBEEFu}, err) && err == "PleReader: unknown ticket");
    rd.close(); CHECK(!rd.is_open());
}

static void no_cache(bool thr) {
    std::string err; PleReader rd;
    CHECK(rd.open(g_path, TOFF, ROWS, 2, 0, err, thr) && rd.cache_capacity() == 0);
    uint32_t r = 11; uint8_t o[90];
    for (int i = 0; i < 3; ++i) { PleReader::Ticket t = rd.issue(&r, 1, o); CHECK(rd.collect(t, err)); }
    CHECK(rd.stats().reads == 3 && rd.stats().cache_hits == 0 && rd.cache_size() == 0);
}

// Cache replacement: round robin inside a set, never above capacity; with 8 rows of capacity (one set) the 9th
// distinct row evicts the first one inserted.
static void eviction(bool thr) {
    std::string err; PleReader rd;
    CHECK(rd.open(g_path, TOFF, ROWS, 4, 8, err, thr) && rd.cache_capacity() == 8);
    uint8_t o[90];
    for (uint32_t r = 0; r < 9; ++r) { PleReader::Ticket t = rd.issue(&r, 1, o); CHECK(rd.collect(t, err)); CHECK(rd.cache_size() == std::min<uint32_t>(r + 1, 8)); }
    rd.reset_stats();
    uint32_t r0 = 0, r1 = 1, r8 = 8;
    PleReader::Ticket t = rd.issue(&r1, 1, o); CHECK(rd.collect(t, err) && rd.stats().cache_hits == 1);
    t = rd.issue(&r8, 1, o); CHECK(rd.collect(t, err) && rd.stats().cache_hits == 2);
    t = rd.issue(&r0, 1, o); CHECK(rd.collect(t, err) && rd.stats().cache_hits == 2 && rd.stats().reads == 1);
    CHECK(std::memcmp(o, want(0), 90) == 0);
}

// Fault injection: every read completes no earlier than delay_us after it was issued, and is counted late.
static void injected_delay(bool thr) {
    std::string err; PleReader rd;
    CHECK(rd.open(g_path, TOFF, ROWS, 2, 0, err, thr));
    rd.set_injected_delay_us(3000);
    uint32_t rows[3] = {100, 1500, 2900}; uint8_t o[270];
    PleReader::Ticket t = rd.issue(rows, 3, o); CHECK(rd.collect(t, err));
    const ReaderStats& s = rd.stats();
    CHECK(s.reads == 3 && s.late_injected == 3);
    for (float us : s.read_us) CHECK(us >= 3000.0f);
    CHECK(s.percentile(0.0) >= 3000.0);
    for (int i = 0; i < 3; ++i) CHECK(std::memcmp(o + 90 * i, want(rows[i]), 90) == 0);
    rd.set_injected_delay_us(-5); rd.reset_stats();
    t = rd.issue(rows, 1, o); CHECK(rd.collect(t, err) && rd.stats().late_injected == 0);
}

// The latency ring keeps the last 65536 samples.
static void latency_ring() {
    std::string err; PleReader rd;
    CHECK(rd.open(g_path, TOFF, ROWS, 1, 0, err, false));
    uint32_t r = 3; uint8_t o[90];
    for (int i = 0; i < 65536 + 40; ++i) { PleReader::Ticket t = rd.issue(&r, 1, o); if (!rd.collect(t, err)) { CHECK(false); break; } }
    CHECK(rd.stats().reads == 65536 + 40 && rd.stats().read_us.size() == 65536);
}

int main() {
    make_file();
    percentile_rule();
    for (bool thr : {true, false}) { open_rules(thr); end_to_end(thr); no_cache(thr); eviction(thr); injected_delay(thr); }
    latency_ring();
    ::unlink(g_path.c_str());
    if (g_fail) { std::printf("UNIT 21 TESTS FAILED (%d)\n", g_fail); return 1; }
    std::printf("UNIT 21 TESTS PASSED\n"); return 0;
}

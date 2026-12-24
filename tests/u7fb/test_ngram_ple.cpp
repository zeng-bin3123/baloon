// test_ngram_ple.cpp - unit u7fb2c42158, host side of NgramHashPleTable.lean: constants, hash, IQ4_NL row decode,
// head-slowest gather, exact-fill open check, and the PleIoOptions contract (Direct default, 64 in flight, 2^20-row
// cache, worker thread) measured on a real file. Exit 0 only if every check passes.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#include "baloon/ple_ngram_kernels.hpp"

using namespace baloon;
static int g_fail = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)
static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main() {
    // geometry and artifact constants
    CHECK(NG_N_EMBD == 2560 && PLE_HEAD_DIM == 160 && NGRAM_SIZE == 3 && HEADS_PER_NGRAM == 8 && PLE_N_HEADS == 16);
    CHECK(PLE_CONV_KERNEL == 4 && NG_HC == 4 && NG_HC_DIM == 10240 && NG_HIST == 9 && TOKEN_NULL == -1);
    CHECK(PLE_EOS_TOKEN_ID == 248044 && PLE_TABLE_ROWS == 320001536ull && PLE_ROW_BYTES == 90);
    CHECK(PLE_N_HEADS * PLE_HEAD_DIM == NG_N_EMBD);
    const PleConsts c = ple_artifact_consts();
    CHECK(c.mult[0] == 23703573157769ull && c.mult[1] == 20109073645365ull && c.mult[2] == 8052911324071ull);
    CHECK(c.head_offsets[0] == 0);
    for (int h = 0; h + 1 < PLE_N_HEADS; ++h) CHECK(c.head_offsets[h + 1] == c.head_offsets[h] + c.head_vocab_sizes[h]);  // running sum
    CHECK(c.head_vocab_sizes[1] - c.head_vocab_sizes[0] == 20 && c.head_vocab_sizes[2] - c.head_vocab_sizes[1] == 10);   // not arithmetic

    // hash: XOR of ctx[i]*m[i] in uint64 (equal tokens with equal multipliers would cancel), row = offset + mixed % vocab
    const int64_t ctx[3] = {11, 7, -1};
    const uint64_t m3 = ngram_mixed(ctx, 3);
    CHECK(m3 == ((uint64_t)11 * c.mult[0] ^ (uint64_t)7 * c.mult[1] ^ (uint64_t)(int64_t)-1 * c.mult[2]));
    CHECK(ngram_mixed(ctx, 2) == ((uint64_t)11 * c.mult[0] ^ (uint64_t)7 * c.mult[1]));
    uint64_t rows[PLE_N_HEADS];
    const int64_t win[3] = {5, 7, 11};   // oldest first: token 11, predecessors 7 then 5
    ngram_rows(win, 3, PLE_EOS_TOKEN_ID, rows);
    const int64_t c3[3] = {11, 7, 5};
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        const uint64_t mixed = ngram_mixed(c3, h < HEADS_PER_NGRAM ? 2 : 3);   // bigram heads use a prefix of the window
        CHECK(rows[h] == c.head_offsets[h] + mixed % c.head_vocab_sizes[h]);  // '%', not a mask
        CHECK(rows[h] >= c.head_offsets[h] && rows[h] < c.head_offsets[h] + c.head_vocab_sizes[h]);
    }
    const int64_t win0[3] = {0, 0, 11}, winn[3] = {TOKEN_NULL, TOKEN_NULL, 11};   // token id 0 is a real token
    uint64_t r0[PLE_N_HEADS], rn[PLE_N_HEADS]; ngram_rows(win0, 3, PLE_EOS_TOKEN_ID, r0); ngram_rows(winn, 3, PLE_EOS_TOKEN_ID, rn);
    CHECK(std::memcmp(r0, rn, sizeof r0) != 0);
    const int64_t wown[3] = {5, 7, PLE_EOS_TOKEN_ID}, wref[3] = {5, 7, PLE_EOS_TOKEN_ID};   // own EOS keeps its context
    uint64_t ro[PLE_N_HEADS]; ngram_rows(wown, 3, PLE_EOS_TOKEN_ID, ro);
    const int64_t cown[3] = {PLE_EOS_TOKEN_ID, 7, 5}; (void)wref;
    CHECK(ro[HEADS_PER_NGRAM] == c.head_offsets[HEADS_PER_NGRAM] + ngram_mixed(cown, 3) % c.head_vocab_sizes[HEADS_PER_NGRAM]);

    // IQ4_NL: codebook without -8, value = cb[code]*d, byte j carries elements j (low) and j+16 (high)
    const int cb[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int i = 0; i < 16; ++i) CHECK(iq4nl_code(i) == cb[i]);
    uint8_t row[PLE_ROW_BYTES]; std::memset(row, 0, sizeof row);
    for (int b = 0; b < 5; ++b) { row[b * 18] = 0x00; row[b * 18 + 1] = 0x40; for (int j = 0; j < 16; ++j) row[b * 18 + 2 + j] = (uint8_t)(((15 - j) << 4) | j); }  // d = 2.0
    float deq[PLE_HEAD_DIM]; iq4nl_dequant_row(row, deq);
    for (int b = 0; b < 5; ++b) for (int j = 0; j < 16; ++j) { CHECK(deq[b * 32 + j] == 2.f * cb[j]); CHECK(deq[b * 32 + j + 16] == 2.f * cb[15 - j]); }

    // a real table file: 192-byte header, rows that exactly fill the rest; row r holds bytes (r*7 + k) & 255
    const uint64_t kRows = 4096, kStart = 192;
    char path[] = "/tmp/u7fb_ple_XXXXXX"; const int fd = mkstemp(path); CHECK(fd >= 0);
    std::vector<uint8_t> file(kStart + kRows * PLE_ROW_BYTES, 0xEE);
    for (uint64_t r = 0; r < kRows; ++r) for (int k = 0; k < PLE_ROW_BYTES; ++k) file[kStart + r * PLE_ROW_BYTES + k] = (uint8_t)((r * 7 + k) & 255);
    CHECK(write(fd, file.data(), file.size()) == (ssize_t)file.size()); close(fd);
    auto expect_row = [&](uint64_t r, const uint8_t* p) { for (int k = 0; k < PLE_ROW_BYTES; ++k) if (p[k] != (uint8_t)((r * 7 + k) & 255)) return false; return true; };

    const PleIoOptions def;   // defaults: Direct, 64 in flight, 2^20-row cache, worker thread
    CHECK(def.direct && def.max_inflight == 64 && def.cache_rows == (1ull << 20) && def.io_thread && def.max_inflight >= (uint64_t)PLE_N_HEADS);
    {
        PleTable t;
        CHECK(!t.open(path, kStart, kRows - 1) && !t.open(path, 0, kRows) && !t.open(path, kStart + 1, kRows));  // must fill exactly
        CHECK(t.open(path, kStart, kRows));
        std::printf("default open mode on /tmp: %s\n", t.mode());
        CHECK(std::strcmp(t.mode(), "direct") == 0 || std::strcmp(t.mode(), "buffered") == 0);   // direct unless the fs refuses
        // head-slowest gather: head h's row lands at out[h*90, (h+1)*90)
        uint64_t r16[PLE_N_HEADS]; for (int h = 0; h < PLE_N_HEADS; ++h) r16[h] = (uint64_t)(h * 251 + 3) % kRows;
        std::vector<uint8_t> g(PLE_N_HEADS * PLE_ROW_BYTES);
        CHECK(t.gather(r16, g.data()));
        for (int h = 0; h < PLE_N_HEADS; ++h) CHECK(expect_row(r16[h], g.data() + h * PLE_ROW_BYTES));
        const uint64_t b1 = t.bytes_read();
        CHECK(b1 == PLE_N_HEADS * PLE_ROW_BYTES);
        // the cache serves a repeated token without touching the file
        std::vector<uint8_t> g2(g.size());
        CHECK(t.gather(r16, g2.data()) && g2 == g && t.bytes_read() == b1);
        CHECK(t.io_report().find("hits=16") != std::string::npos);
    }
    {   // 64 in flight: 16 reads with an injected 30 ms latency overlap instead of queueing (serial would be 480 ms)
        PleIoOptions o; o.cache_rows = 0; o.io_thread = false;
        PleTable t; CHECK(t.open(path, kStart, kRows, o)); t.set_injected_delay_us(30000);
        uint64_t r16[PLE_N_HEADS]; for (int h = 0; h < PLE_N_HEADS; ++h) r16[h] = (uint64_t)h * 97;
        std::vector<uint8_t> g(PLE_N_HEADS * PLE_ROW_BYTES);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(t.gather(r16, g.data()));
        const double ms = ms_since(t0);
        std::printf("16 rows at 30 ms each, max_inflight 64: %.1f ms\n", ms);
        CHECK(ms < 240.0);
        for (int h = 0; h < PLE_N_HEADS; ++h) CHECK(expect_row(r16[h], g.data() + h * PLE_ROW_BYTES));
        CHECK(t.bytes_read() == PLE_N_HEADS * PLE_ROW_BYTES);   // every concurrent read counted
        o.max_inflight = 1; PleTable s; CHECK(s.open(path, kStart, kRows, o)); s.set_injected_delay_us(30000);
        const auto t1 = std::chrono::steady_clock::now();
        CHECK(s.gather(r16, g.data()));
        CHECK(ms_since(t1) >= 16 * 30.0 * 0.9);   // one in flight queues them (the contrast the option exists for)
    }
    {   // worker thread: issue() returns before the reads finish, collect() waits and delivers them
        PleIoOptions o; o.cache_rows = 0;
        PleTable t; CHECK(t.open(path, kStart, kRows, o)); t.set_injected_delay_us(50000);
        uint64_t r16[PLE_N_HEADS]; for (int h = 0; h < PLE_N_HEADS; ++h) r16[h] = (uint64_t)h * 13 + 1;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(t.issue(r16));
        const double issue_ms = ms_since(t0);
        std::vector<uint8_t> out(PLE_N_HEADS * PLE_ROW_BYTES);
        CHECK(t.collect(out.data()));
        std::printf("issue returned after %.2f ms, reads take >= 50 ms\n", issue_ms);
        CHECK(issue_ms < 25.0);
        for (int h = 0; h < PLE_N_HEADS; ++h) CHECK(expect_row(r16[h], out.data() + h * PLE_ROW_BYTES));
    }
    unlink(path);
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}


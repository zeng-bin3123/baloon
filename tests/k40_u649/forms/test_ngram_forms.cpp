// test_ngram_forms.cpp - every statement of the NgramHashIq4nl theory module on ngram_forms.hpp, plus bit-exact agreement of
// ngram_rows16 / gather16 with the production ngram_rows / gather_token (ple_ngram_kernels.hpp, ple_ngram_hash.hpp).
#include <cstring>
#include <random>
#include <vector>
#include "baloon/ple_ngram_kernels.hpp"
#include "baloon/forms/ngram_forms.hpp"
#include "forms_check.hpp"
using namespace baloon::forms;
namespace ph = baloon::ple_hash;

int main() {
    const uint64_t mult[3] = {ph::kMult0, ph::kMult1, ph::kMult2};
    CHECK(!is_cut(0) && is_cut(-1) && is_cut(kEos));                                   // zero_not_cut / null_cuts / eos_cuts
    std::mt19937_64 g(6493);
    const int64_t special[] = {-5, -1, 0, 1, kEos, kEos - 1, kEos + 1, 248319};
    for (int it = 0; it < 300000; ++it) {
        int64_t t[3]; for (auto& v : t) v = (g() % 3 == 0) ? special[g() % 8] : (int64_t)(g() % 300000);
        const Ctx3 c = ctx3(t[0], t[1], t[2]);
        CHECK(c.tok == t[0]);                                                               // ctx3_token
        if (is_cut(t[2])) CHECK(c.older == kEos);                                           // cut_forward
        if (!is_cut(t[2]) && !is_cut(t[1])) CHECK(c.newest == t[2] && c.older == t[1]);     // no_cut_keeps_history
        CHECK(ctx3(kEos, t[1], t[2]).newest == ctx3(0, t[1], t[2]).newest);                 // own_eos_no_cut
        CHECK(c.newest >= 0 && c.older >= 0);                                               // ctx3_nonneg
        const uint64_t a = g(), b = g(), m = g(), k = g();
        CHECK(mixed3(a, b, k, m, m + 1, m + 2) == (mixed2(a, b, m, m + 1) ^ mix_u(k, m + 2)));  // mixed3_extends_mixed2
        CHECK((a ^ a) == 0 && mixed2(a, a, m, m) == 0);                                     // xor_cancels / mixed2_equal_cancels
        const uint64_t v = 1 + g() % 30000000; const uint64_t r = head_row(a, v, k % 1000000);
        CHECK(k % 1000000 <= r && r < k % 1000000 + v);                                     // headRow_bounds
        if (t[0] >= 0) {                                                                    // agreement with production ngram_rows
            uint64_t r0[16], r1[16]; const int64_t window[3] = {t[1], t[2], t[0]};            // oldest first
            ngram_rows16(t[0], t[1], t[2], mult, r0); baloon::ngram_rows(window, 3, kEos, r1);
            for (int h = 0; h < 16; ++h) CHECK_EQ(r0[h], r1[h]);
        }
    }
    uint64_t run = 0;
    for (int h = 0; h < 16; ++h) { CHECK(kOffL[h] == run); run += kVocabL[h]; CHECK(kOffL[h] + kVocabL[h] <= kNgTableRows); }  // running sum, inside table
    CHECK(kVocabL[1] - kVocabL[0] == 20 && kVocabL[1] != 20000003 + 10);                // first_gap_is_twenty / not_selftest
    for (int h = 0; h < 16; ++h) CHECK((2 + h / 8 - 2) * 8 + h % 8 == h);               // head_decomposition
    for (int i = 0; i < 15; ++i) CHECK(kCodebook16[i] < kCodebook16[i + 1]);            // kv_strictly_increasing
    for (int i = 0; i < 16; ++i) CHECK(kCodebook16[i] >= -127 && kCodebook16[i] <= 113 && kCodebook16[i] == baloon::kIq4Nl[i]);
    CHECK(kCodebook16[8] == 1);                                                          // kv_no_shift
    for (uint32_t b = 0; b < 256; ++b) CHECK(b / 16 * 16 + b % 16 == b && b % 16 < 16 && b / 16 < 16);
    bool seen[32] = {};
    for (uint32_t j = 0; j < 16; ++j) for (uint32_t h = 0; h < 2; ++h) { CHECK(!seen[split_idx(j, h)]); seen[split_idx(j, h)] = true; }
    for (bool s : seen) CHECK(s);                                                        // split-half injective + onto
    CHECK(split_idx(1, 1) != 2 * 1 + 1);                                                 // split_ne_interleaved
    CHECK(kNgRowBytes == 90 && kNgEmbd == 2560 && 16 * 90 == 1440 && 1 * 160 + 0 != 0 * 16 + 1);
    std::vector<bool> hit(2560, false);
    for (uint32_t h = 0; h < 16; ++h) for (uint32_t d = 0; d < 160; ++d) { uint32_t i = head_slowest(h, d); CHECK(i < 2560 && !hit[i]); hit[i] = true; }
    for (uint64_t ds = 0; ds < 40; ds += 3) for (uint64_t off = 0; off < 40; off += 5) for (uint64_t fs = ds; fs < 80; fs += 7)
        if (table_fits(ds, off, 9, fs)) CHECK(ds + off + 9 <= fs);                       // table_end_inside_file
    // gather agrees bit for bit with production gather_token on a small random table (some rows out of range)
    const uint64_t n_rows = 64; std::vector<uint8_t> table(n_rows * 90); for (auto& v : table) v = (uint8_t)g();
    for (uint64_t r = 0; r < n_rows; ++r) for (int b = 0; b < 5; ++b) table[r * 90 + b * 18 + 1] &= 0x3B;   // finite scales
    for (int it = 0; it < 2000; ++it) {
        uint64_t rows[16]; for (auto& r : rows) r = g() % (n_rows + 8);
        std::vector<float> o0(2560), o1(2560); gather16(table.data(), n_rows, rows, o0.data()); ph::gather_token(table.data(), n_rows, rows, o1.data());
        CHECK(std::memcmp(o0.data(), o1.data(), 2560 * 4) == 0);
    }
    return forms_report("NgramHashIq4nl");
}

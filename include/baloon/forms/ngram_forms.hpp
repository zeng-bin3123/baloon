// ngram_forms.hpp - the NgramHashIq4nl theory module (include/ref/kernels/ngram.hpp, src/kernels/ngram.cpp) as code. Form
// identifiers: ngram_rows -> ctx3 / head_row; ngram_mixed -> mixed2 / mixed3; PLE_EOS_TOKEN_ID -> kEos; TOKEN_NULL -> -1;
// head_vocab_sizes -> kVocabL; head_offsets -> kOffL; kvalues_iq4nl -> kCodebook16; iq4nl_dequant_row -> split_idx;
// PLE_ROW_BYTES -> 90; gather -> head_slowest. The 64-bit multipliers are parameters of the model (taken from ple_ngram_hash).
#pragma once
#include <cstdint>
#include "baloon/forms/scalar_dequant_forms.hpp"

namespace baloon {
namespace forms {

constexpr int64_t kEos = 248044, kTokenNull = -1;
constexpr int kNgHeads = 16, kNgHeadsPerOrder = 8, kNgRowValues = 160, kNgRowBlocks = 5, kNgBlockBytes = 18;
constexpr int kNgRowBytes = kNgRowBlocks * kNgBlockBytes, kNgEmbd = kNgHeads * kNgRowValues;   // 90 bytes, 2560 floats
constexpr uint64_t kNgTableRows = 320001536ull;
constexpr uint64_t kVocabL[kNgHeads] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                                        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
constexpr uint64_t kOffL[kNgHeads] = {0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                                      160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};

// § context: a null (< 0) or EOS predecessor cuts the context; it and every older position become EOS. The token's own
// EOS never cuts its own context, and token id 0 is a real token.
inline bool is_cut(int64_t t) { return t < 0 || t == kEos; }
struct Ctx3 { int64_t tok, newest, older; };
inline Ctx3 ctx3(int64_t tok, int64_t p_older, int64_t p_newest) {
    const bool cut1 = is_cut(p_newest), cut2 = cut1 || is_cut(p_older);
    return Ctx3{tok, cut1 ? kEos : p_newest, cut2 ? kEos : p_older};
}

// § mixing: XOR of wrapping 64-bit products; the trigram mix is the bigram mix plus one XOR term
inline uint64_t mix_u(uint64_t a, uint64_t b) { return a * b; }
inline uint64_t mixed2(uint64_t c0, uint64_t c1, uint64_t m0, uint64_t m1) { return mix_u(c0, m0) ^ mix_u(c1, m1); }
inline uint64_t mixed3(uint64_t c0, uint64_t c1, uint64_t c2, uint64_t m0, uint64_t m1, uint64_t m2) {
    return mixed2(c0, c1, m0, m1) ^ mix_u(c2, m2);
}

// § head rows: row = mixed % vocab[h] + offset[h]; heads 0..7 bigram, 8..15 trigram
inline uint64_t head_row(uint64_t mixed, uint64_t vocab, uint64_t off) { return mixed % vocab + off; }
inline void ngram_rows16(int64_t tok, int64_t p_older, int64_t p_newest, const uint64_t mult[3], uint64_t rows[kNgHeads]) {
    const Ctx3 c = ctx3(tok, p_older, p_newest);                 // every entry >= 0 after the cut: the casts are safe
    const uint64_t m2 = mixed2((uint64_t)c.tok, (uint64_t)c.newest, mult[0], mult[1]);
    const uint64_t m3 = mixed3((uint64_t)c.tok, (uint64_t)c.newest, (uint64_t)c.older, mult[0], mult[1], mult[2]);
    for (int h = 0; h < kNgHeads; ++h) rows[h] = head_row(h < kNgHeadsPerOrder ? m2 : m3, kVocabL[h], kOffL[h]);
}

// § IQ4_NL: split-half (byte j carries elements j and j+16), no -8 shift; a row is 5 blocks of 18 bytes
inline uint32_t split_idx(uint32_t j, uint32_t half) { return j + 16u * half; }
inline void iq4nl_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < kNgRowBlocks; ++b) {
        const uint8_t* blk = row + b * kNgBlockBytes; const float d = half_widen(le_u16(blk));
        for (uint32_t j = 0; j < 16; ++j)
            for (uint32_t half = 0; half < 2; ++half)
                out160[b * 32 + split_idx(j, half)] = d * (float)kCodebook16[half ? nib_hi(blk[2 + j]) : nib_lo(blk[2 + j])];
    }
}
// § gather: head-slowest flatten of the 16 rows into 2560 floats; rows past the table read as zeros
inline uint32_t head_slowest(uint32_t h, uint32_t d) { return h * (uint32_t)kNgRowValues + d; }
inline void gather16(const uint8_t* table, uint64_t n_rows, const uint64_t rows[kNgHeads], float* out2560) {
    for (uint32_t h = 0; h < (uint32_t)kNgHeads; ++h) {
        float tmp[kNgRowValues];
        if (rows[h] < n_rows) iq4nl_row(table + rows[h] * kNgRowBytes, tmp); else for (float& v : tmp) v = 0.f;
        for (uint32_t d = 0; d < (uint32_t)kNgRowValues; ++d) out2560[head_slowest(h, d)] = tmp[d];
    }
}
// table_end_inside_file: the table must end inside the data section
inline bool table_fits(uint64_t data_start, uint64_t off, uint64_t need, uint64_t file_size) {
    return data_start <= file_size && off + need <= file_size - data_start;
}

}  // namespace forms
}  // namespace baloon

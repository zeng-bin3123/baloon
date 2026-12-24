// cpu_native_vec_dot.hpp - the portable per-(row, token) dot products of the native CPU expert path: the counterpart
// of ggml-cpu's type_traits[type].vec_dot that the reference falls back to whenever the AVX-512 multi-token kernel is
// not taken (one token, REF_NO_IQ512, no AVX-512, unsupported type) and that it always uses for the down rows.
//
// Plain C++ (no intrinsics), so it runs on every x86 CPU:
//   Q2_0  x Q8_1x32: per 64-value block  d_w * sum_c s_c * (sum_i code_i * q_i - hx_c)   (hx_c = integer sum of q)
//   i-quant x Q8_K : per 256-value block d_w * d_a * (K/8) * sum_g scale_g * sum_i sign_i * mag_i * q_i
// with K/8 = 1/8 (IQ2_XXS, IQ2_XS, IQ2_S), 1/4 (IQ3_XXS), 1 (IQ3_S); integer sums are exact (int32).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "baloon/f16_conversion.hpp"
#include "baloon/kern_cpu_iq.hpp"

namespace baloon {
namespace native_vec {

inline uint16_t ld16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline bool sign_of(uint32_t idx7, uint32_t bit) {          // 7 explicit sign bits + even-parity 8th bit
    const uint32_t s = idx7 | ((uint32_t)(__builtin_popcount(idx7) & 1) << 7);
    return (s >> bit) & 1u;
}

// One Q2_0 row (n values, n % 64 == 0) against one Q8_1x32 token: q[n], d[n/32], hx[n/32].
inline float q2_0_vec_dot(const uint8_t* row, uint32_t n, const int8_t* q, const float* d, const int32_t* hx) {
    float acc = 0.f;
    for (uint32_t b = 0; b < n / 64; ++b) {
        const uint8_t* blk = row + 18 * (size_t)b;
        const float dw = f16::half_to_float(ld16(blk));
        float s = 0.f;
        for (uint32_t c = 0; c < 2; ++c) {
            int32_t ci = 0;
            for (uint32_t i = 32 * c; i < 32 * c + 32; ++i) ci += (int32_t)((blk[2 + i / 4] >> (2 * (i % 4))) & 3) * q[64 * b + i];
            // code c stands for the value c - 1, and hx is the chunk's integer sum of q: sum (c - 1) q = sum c q - hx
            s += d[2 * b + c] * (float)(ci - hx[2 * b + c]);
        }
        acc += dw * s;
    }
    return acc;
}

// Decoded 64-value chunk j (0..3) of a 256-value i-quant block: magnitudes, sign bits, odd scale per 16 values.
struct Chunk { uint8_t mag[64]; uint64_t neg; uint32_t scale[4]; };

inline bool decode_chunk(int type, const uint8_t* blk, uint32_t j, const kern::IqTables& t, Chunk& c) {
    c.neg = 0;
    for (uint32_t k = 0; k < 2; ++k) {
        const uint32_t base = 32 * k;
        switch (type) {
            case 16: {   // IQ2_XXS
                const uint8_t* p = blk + 2 + 16 * j + 8 * k;
                const uint32_t a = ld32(p + 4);
                for (uint32_t l = 0; l < 4; ++l) {
                    std::memcpy(c.mag + base + 8 * l, &t.iq2xxs_grid[p[l]], 8);
                    for (uint32_t i = 0; i < 8; ++i) if (sign_of((a >> (7 * l)) & 127u, i)) c.neg |= 1ull << (base + 8 * l + i);
                }
                c.scale[2 * k] = c.scale[2 * k + 1] = 2 * (a >> 28) + 1;
                break;
            }
            case 17: {   // IQ2_XS
                const uint8_t* p = blk + 2 + 16 * j + 8 * k;
                const uint8_t sc = blk[66 + 2 * j + k];
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint16_t w = ld16(p + 2 * l);
                    std::memcpy(c.mag + base + 8 * l, &t.iq2xs_grid[w & 511u], 8);
                    for (uint32_t i = 0; i < 8; ++i) if (sign_of(w >> 9, i)) c.neg |= 1ull << (base + 8 * l + i);
                }
                c.scale[2 * k] = 2 * (sc & 0xFu) + 1;
                c.scale[2 * k + 1] = 2 * (sc >> 4) + 1;
                break;
            }
            case 18: {   // IQ3_XXS
                const uint8_t* p = blk + 2 + 16 * j + 8 * k;
                const uint32_t a = ld32(blk + 66 + 8 * j + 4 * k);
                for (uint32_t l = 0; l < 4; ++l) {
                    std::memcpy(c.mag + base + 8 * l, &t.iq3xxs_grid[p[2 * l]], 4);
                    std::memcpy(c.mag + base + 8 * l + 4, &t.iq3xxs_grid[p[2 * l + 1]], 4);
                    for (uint32_t i = 0; i < 8; ++i) if (sign_of((a >> (7 * l)) & 127u, i)) c.neg |= 1ull << (base + 8 * l + i);
                }
                c.scale[2 * k] = c.scale[2 * k + 1] = 2 * (a >> 28) + 1;
                break;
            }
            case 21: {   // IQ3_S
                const uint8_t sc = blk[106 + j];
                const uint8_t* qs = blk + 2 + 16 * j + 8 * k;
                const uint32_t qh = blk[66 + 2 * j + k];
                const uint8_t* sg = blk + 74 + 8 * j + 4 * k;
                for (uint32_t l = 0; l < 4; ++l) {
                    std::memcpy(c.mag + base + 8 * l, &t.iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256u)], 4);
                    std::memcpy(c.mag + base + 8 * l + 4, &t.iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)], 4);
                    c.neg |= (uint64_t)sg[l] << (base + 8 * l);
                }
                c.scale[2 * k] = c.scale[2 * k + 1] = 2 * (k == 0 ? (sc & 0xFu) : (sc >> 4)) + 1;
                break;
            }
            case 22: {   // IQ2_S
                const uint8_t* qs = blk + 2 + 8 * j + 4 * k;
                const uint8_t* sg = blk + 2 + 32 + 8 * j + 4 * k;
                const uint32_t qh = blk[66 + 2 * j + k];
                const uint8_t sc = blk[74 + 2 * j + k];
                for (uint32_t l = 0; l < 4; ++l) {
                    std::memcpy(c.mag + base + 8 * l, &t.iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300u)], 8);
                    c.neg |= (uint64_t)sg[l] << (base + 8 * l);
                }
                c.scale[2 * k] = 2 * (sc & 0xFu) + 1;
                c.scale[2 * k + 1] = 2 * (sc >> 4) + 1;
                break;
            }
            default: return false;
        }
    }
    return true;
}

inline uint32_t iq_k(int type) { return type == 21 ? 8u : type == 18 ? 2u : 1u; }
inline uint32_t iq_block_bytes(int type) {
    switch (type) { case 16: return 66; case 17: return 74; case 18: return 98; case 21: return 110; case 22: return 82; default: return 0; }
}
inline bool iq_tables_ok(int type, const kern::IqTables& t) {
    switch (type) {
        case 16: return t.iq2xxs_grid != nullptr; case 17: return t.iq2xs_grid != nullptr; case 18: return t.iq3xxs_grid != nullptr;
        case 21: return t.iq3s_grid != nullptr;   case 22: return t.iq2s_grid != nullptr;  default: return false;
    }
}

// One i-quant row of nb 256-value blocks against one token's nb Q8_K blocks. The caller has checked iq_tables_ok.
inline float iq_vec_dot(int type, const uint8_t* row, uint32_t nb, const kern::Q8KBlock* a, const kern::IqTables& t) {
    const uint32_t bb = iq_block_bytes(type);
    float total = 0.f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * bb;
        int32_t isum = 0;
        for (uint32_t j = 0; j < 4; ++j) {
            Chunk c;
            decode_chunk(type, blk, j, t, c);
            for (uint32_t g = 0; g < 4; ++g) {
                int32_t s = 0;
                for (uint32_t i = 16 * g; i < 16 * g + 16; ++i) {
                    const int32_t y = a[b].qs[64 * j + i];
                    s += (int32_t)c.mag[i] * (((c.neg >> i) & 1u) ? -y : y);
                }
                isum += (int32_t)c.scale[g] * s;
            }
        }
        total += f16::half_to_float(ld16(blk)) * a[b].d * (float)isum;
    }
    return total * ((float)iq_k(type) / 8.f);
}

}  // namespace native_vec
}  // namespace baloon


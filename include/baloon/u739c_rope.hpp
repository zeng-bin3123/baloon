// rope.hpp — reference specification: NeoX-style rotary position embedding.
// Pair (i, i + half) for i < half = n_rot/2; build cos/sin table once per max_pos.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstddef>

#define REF_ROPE_HD 128

namespace baloon {
namespace rope {

// Build the cos/sin table: table[2*(p*half + i)] = cos, table[2*(p*half + i)+1] = sin.
inline void build_rope_table(float* table, int max_pos, int half, float theta) {
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            float freq = powf(theta, -2.0f * (float)i / (float)(2 * half));
            float ang = (float)p * freq;
            int off = 2 * (p * half + i);
            table[off]     = cosf(ang);
            table[off + 1] = sinf(ang);
        }
    }
}

// Rotate the NeoX pair (x[i], x[i+half]) by (cos, sin).
inline void rope_neox_pair(float* x, int i, int half, float c, float s) {
    float a = x[i], b = x[i + half];
    x[i]        = a * c - b * s;
    x[i + half] = a * s + b * c;
}

// Apply NeoX RoPE to x[n_tok][n_heads][head_dim] using the prebuilt table.
inline void rope_neox_apply(float* x, const float* table, const int32_t* pos,
                            int n_tok, int n_heads, int head_dim, int n_rot) {
    int half = n_rot / 2;
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float* row = x + ((int64_t)t * n_heads + h) * head_dim;
            int p = pos[t];
            for (int i = 0; i < half; ++i) {
                int off = 2 * (p * half + i);
                rope_neox_pair(row, i, half, table[off], table[off + 1]);
            }
        }
    }
}

}  // namespace rope
}  // namespace baloon

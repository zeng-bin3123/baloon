#pragma once
#include <cstdint>
#define REF_ROPE_HD 256
namespace ref { namespace kern {
void build_rope_table(float* table, int max_pos, int half, float theta);
int rope_neox_apply(float* x, const int32_t* pos, const float* tbl, int n_tok, int n_heads, int head_dim, int n_rot, void* stream);
inline void rope_neox_pair(float* row, const float* c, const float* s, int i, int half) {
    float a = row[i], b = row[i + half];
    row[i] = a * c[i] - b * s[i];
    row[i + half] = a * s[i] + b * c[i];
}
}}

// [unit u739c93b0c3] rope.cu — NeoX rotary position embedding for ivcore10.
// Pair (i, i+half), rotate by cos/sin from a prebuilt table indexed by (pos, pair).
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace baloon {
namespace kern {
namespace {

// cos/sin table: table[2*(p*half + i) + 0] = cos, [+1] = sin.
static float* g_rope_table = nullptr;
static int g_rope_max_pos = 0;
static int g_rope_half = 0;

__global__ void rope_neox_kernel(float* __restrict__ x, const int32_t* __restrict__ pos,
                                 const float* __restrict__ tbl,
                                 int n_tok, int n_heads, int head_dim, int half) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n_tok * n_heads * half;
    if (idx >= total) return;
    int i = (int)(idx % half);
    int64_t th = idx / half;
    int t = (int)(th / n_heads);
    int h = (int)(th % n_heads);
    int p = pos[t];
    int toff = 2 * (p * half + i);
    float c = tbl[toff], s = tbl[toff + 1];
    float* row = x + ((int64_t)t * n_heads + h) * head_dim;
    float a = row[i], b = row[i + half];
    row[i]        = a * c - b * s;
    row[i + half] = a * s + b * c;
}

}  // anonymous namespace

void build_rope_table(float* table, int max_pos, int half, float theta) {
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            float freq = powf(theta, -2.0f * (float)i / (float)(2 * half));
            float ang = (float)p * freq;
            int off = 2 * (p * half + i);
            table[off]     = cosf(ang);
            table[off + 1] = sinf(ang);
        }
    }
    g_rope_table = table;
    g_rope_max_pos = max_pos;
    g_rope_half = half;
}

cudaError_t rope_neox_apply(float* x, const int32_t* pos, const float* tbl,
                            int n_tok, int n_heads, int head_dim, int n_rot, cudaStream_t s) {
    if (!x || !pos || !tbl || n_tok <= 0 || n_heads <= 0 || n_rot <= 0 || (n_rot & 1))
        return cudaErrorInvalidValue;
    int half = n_rot / 2;
    int64_t total = (int64_t)n_tok * n_heads * half;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    rope_neox_kernel<<<blocks, threads, 0, s>>>(x, pos, tbl, n_tok, n_heads, head_dim, half);
    return cudaGetLastError();
}

}  // namespace kern
}  // namespace baloon

// Unit u34082f3355 GPU test (opens /dev/iluvatar* through the runtime):
//  1. HalfPrecisionBitConversion on the device: f16/bf16 decode of all 65536 patterns and f16/bf16 encode of 2^20 floats
//     give the host's bits exactly (f16bits is BALOON_BITS_HD, so the same code runs on both sides).
//  2. src/kernels/cuda/kv_q8.cu: append quantizes each 64-group with the stored fp16 scale amax/127, codes in [-127,127];
//     gather reproduces code*scale, writes zeros for unmapped pages; the launch helpers reject bad geometry.
//  3. src/kernels/gpu/shared_expert_k.cu: shared_expert against a double host oracle (f16 rounding of h, scalar sigmoid gate);
//     moe_combine adds the shared output plain; argument validation.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "baloon/f16_bits.hpp"
#include "baloon/kv_q8_kernels.hpp"
#include "baloon/kg_kernels.hpp"

using namespace baloon;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 25) { std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

template <class T> struct Dev {
    T* p = nullptr; size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CU(cudaMalloc(&p, n * sizeof(T) + 16)); CU(cudaMemset(p, 0, n * sizeof(T) + 16)); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { CU(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~Dev() { cudaFree(p); }
    std::vector<T> get() const { std::vector<T> v(n); CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
    operator T*() const { return p; }
};

__global__ void decode_all(uint32_t* f16_out, uint32_t* bf16_out) {
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= 65536) return;
    f16_out[h] = f16bits::bits_of(f16bits::f32_from_f16((uint16_t)h));
    bf16_out[h] = f16bits::bits_of(f16bits::bf16_bits_to_f32((uint16_t)h));
}
__global__ void encode_all(const uint32_t* in, uint16_t* f16_out, uint16_t* bf16_out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = f16bits::float_of(in[i]);
    f16_out[i] = f16bits::f16_from_f32(f);
    bf16_out[i] = f16bits::round_f32_to_bf16_bits(f);
}

static void conversions() {
    Dev<uint32_t> a(65536), b(65536);
    decode_all<<<256, 256>>>(a, b); CU(cudaDeviceSynchronize());
    const auto ha = a.get(), hb = b.get();
    for (uint32_t h = 0; h < 65536; ++h) {
        CHECK(ha[h] == f16bits::bits_of(f16bits::f32_from_f16((uint16_t)h)), "device f16 decode %u", h);
        CHECK(hb[h] == (h << 16), "device bf16 decode %u", h);
    }
    std::mt19937 rng(3);
    const int n = 1 << 20;
    std::vector<uint32_t> in(n);
    for (auto& x : in) x = rng();
    in[0] = 0x3F801000u; in[1] = 0x3F808000u; in[2] = 0x7F800001u; in[3] = 0x477FF000u; in[4] = 0x00000001u;  // ties, NaN, 65520, tiny
    Dev<uint32_t> din(in); Dev<uint16_t> f(n), g(n);
    encode_all<<<(n + 255) / 256, 256>>>(din, f, g, n); CU(cudaDeviceSynchronize());
    const auto hf = f.get(), hg = g.get();
    for (int i = 0; i < n; ++i) {
        const float x = f16bits::float_of(in[i]);
        CHECK(hf[i] == f16bits::f16_from_f32(x), "device f16 encode %08x", in[i]);
        CHECK(hg[i] == f16bits::round_f32_to_bf16_bits(x), "device bf16 encode %08x", in[i]);
    }
    CHECK(hf[3] == 0x7C00, "65520 overflows to inf on the device");
    CHECK(hf[0] == 0x3C00 && hg[1] == 0x3F80, "ties round to even on the device");
}

static void kv_q8() {
    const int kv_heads = 2, head_dim = 128, page_size = 4, groups = head_dim / 64;
    const int64_t table_len = 3, pool_rows = 4 * kv_heads * page_size;    // pool holds 4 pages
    const std::vector<int32_t> table = {2, 0, -1};                        // page 2 unmapped
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 2.f);
    Dev<int32_t> dt(table);
    Dev<int8_t> codes(pool_rows * head_dim); Dev<uint16_t> scales(pool_rows * groups);
    std::vector<std::vector<float>> src(8, std::vector<float>(kv_heads * head_dim));
    for (int pos = 0; pos < 8; ++pos) {
        for (auto& x : src[pos]) x = nd(rng);
        if (pos == 5) for (int j = 0; j < 64; ++j) src[pos][j] = 0.f;     // all-zero group: scale 0, codes 0
        // subnormal-scale group: amax/127 = 1.4 * 2^-24 is stored as 2^-24, so |x/scale| reaches ~178 and the [-127,127] clamp acts
        if (pos == 6) { const float A = 127.f * 1.4f * 0x1p-24f; for (int j = 0; j < 64; ++j) src[pos][64 + j] = A * (float)(j - 32) / 32.f; }
        Dev<float> ds(src[pos]);
        CHECK(kv_q8_dev::kv_append_q8_step(ds, codes, scales, dt, table_len, pos, kv_heads, head_dim, page_size, pool_rows, nullptr) == 0, "append pos %d", pos);
    }
    CU(cudaDeviceSynchronize());
    const std::vector<int32_t> ids = {0, 3, 4, 5, 6, 7, 9, -1};          // 6 has the subnormal-scale/clamped group; 9 unmapped; -1 invalid
    Dev<int32_t> di(ids); Dev<float> out(ids.size() * kv_heads * head_dim);
    CU(cudaMemset(out.p, 0xFF, out.n * sizeof(float)));                  // NaN sentinel: unmapped rows must be overwritten with 0
    CHECK(kv_q8_dev::kv_gather_q8_step(codes, scales, dt, table_len, di, (int)ids.size(), kv_heads, head_dim, page_size, pool_rows, out, nullptr) == 0, "gather");
    CU(cudaDeviceSynchronize());
    const auto o = out.get(); const auto hc = codes.get(); const auto hs = scales.get();
    for (size_t k = 0; k < ids.size(); ++k) for (int h = 0; h < kv_heads; ++h) for (int g = 0; g < groups; ++g) {
        const int pos = ids[k];
        const float* got = &o[(k * kv_heads + h) * head_dim + g * 64];
        if (pos < 0 || pos >= 8) { for (int j = 0; j < 64; ++j) CHECK(got[j] == 0.f, "unmapped -> 0 (id %d)", pos); continue; }
        const float* x = &src[pos][h * head_dim + g * 64];
        float amax = 0.f; for (int j = 0; j < 64; ++j) amax = std::fmax(amax, std::fabs(x[j]));
        const uint16_t sb = f16bits::f16_from_f32(amax / 127.f);
        const float sc = f16bits::f32_from_f16(sb);
        const int64_t row = ((int64_t)table[pos / page_size] * kv_heads + h) * page_size + pos % page_size;
        CHECK(hs[row * groups + g] == sb, "stored scale pos %d h %d g %d", pos, h, g);
        for (int j = 0; j < 64; ++j) {
            int q = sc > 0.f ? (int)std::nearbyint(x[j] / sc) : 0; q = q < -127 ? -127 : (q > 127 ? 127 : q);
            CHECK(hc[row * head_dim + g * 64 + j] == q, "code pos %d j %d: %d vs %d", pos, j, hc[row * head_dim + g * 64 + j], q);
            CHECK(got[j] == (float)q * sc, "gather pos %d j %d", pos, j);
            if (sc <= 0.f) {                                             // zero scale: all codes must be 0, outputs 0
                CHECK(hc[row * head_dim + g * 64 + j] == 0, "zero-sc code pos %d j %d", pos, j);
                CHECK(got[j] == 0.f, "zero-sc output pos %d j %d", pos, j);
            } else if (std::fabs(x[j] / sc) <= 127.f) {
                CHECK(std::fabs(got[j] - x[j]) <= sc * 0.5f + 1e-6f, "quant error pos %d j %d", pos, j);
            } else {
                // device must clamp to +-127; read the stored code back, never check the host's q
                const int8_t exp_code = (int8_t)(x[j] < 0.f ? -127 : 127);
                CHECK(hc[row * head_dim + g * 64 + j] == exp_code, "clamped code pos %d j %d: got %d want %d", pos, j, (int)hc[row * head_dim + g * 64 + j], (int)exp_code);
                CHECK(got[j] == (float)exp_code * sc, "clamped output pos %d j %d", pos, j);
            }
        }
    }
    // validate(): head_dim must be a multiple of 64, pos must map into the table, pointers non-null
    Dev<float> ds(src[0]);
    CHECK(kv_q8_dev::kv_append_q8_step(ds, codes, scales, dt, table_len, 0, kv_heads, 96, page_size, pool_rows, nullptr) != 0, "reject head_dim 96");
    CHECK(kv_q8_dev::kv_append_q8_step(ds, codes, scales, dt, table_len, 12, kv_heads, head_dim, page_size, pool_rows, nullptr) != 0, "reject pos past table");
    CHECK(kv_q8_dev::kv_append_q8_step(nullptr, codes, scales, dt, table_len, 0, kv_heads, head_dim, page_size, pool_rows, nullptr) != 0, "reject null src");
    CHECK(kv_q8_dev::kv_gather_q8_step(codes, scales, dt, table_len, di, 0, kv_heads, head_dim, page_size, pool_rows, out, nullptr) != 0, "reject n_ids 0");
}

static float bf(uint16_t h) { return f16bits::bf16_bits_to_f32(h); }

static void shared() {
    using namespace baloon::kg;
    const int n = 256, ff = 192;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<float> x(n); for (auto& v : x) v = u(rng);
    auto mk = [&](size_t m) { std::vector<uint16_t> w(m); for (auto& v : w) v = f16bits::round_f32_to_bf16_bits(u(rng) * 0.2f); return w; };
    const auto gw = mk((size_t)ff * n), uw = mk((size_t)ff * n), dw = mk((size_t)n * ff), sw = mk(n);
    // host oracle (default mode): h = f16(silu(g)*u), y = down h, out = y * sigmoid(x . sw)
    std::vector<double> h(ff);
    for (int r = 0; r < ff; ++r) {
        double g = 0, up = 0;
        for (int c = 0; c < n; ++c) { g += (double)bf(gw[(size_t)r * n + c]) * x[c]; up += (double)bf(uw[(size_t)r * n + c]) * x[c]; }
        const float hv = (float)((g / (1.0 + std::exp(-g))) * up);
        h[r] = f16bits::f32_from_f16(f16bits::f16_from_f32(hv));
    }
    double gs = 0; for (int c = 0; c < n; ++c) gs += (double)bf(sw[c]) * x[c];
    const double gate = 1.0 / (1.0 + std::exp(-gs));
    Dev<float> dx(x), out(n); Dev<uint16_t> dg(gw), du(uw), dd(dw), ds(sw);
    const size_t sb = shared_expert_scratch_bytes(1, n, ff);
    CHECK(sb > 0 && shared_expert_scratch_bytes(0, n, ff) == 0, "scratch bytes");
    Dev<uint8_t> scr(sb);
    shared_expert_set_native_bf16(false);
    CHECK(shared_expert(dx, n, ff, dg, du, dd, ds, out, scr, sb, 0) == cudaSuccess, "shared_expert launch");
    CU(cudaDeviceSynchronize());
    const auto o = out.get();
    for (int r = 0; r < n; ++r) {
        double y = 0; for (int c = 0; c < ff; ++c) y += (double)bf(dw[(size_t)r * ff + c]) * h[c];
        const double want = y * gate;
        CHECK(std::fabs(o[r] - want) <= 2e-3 * std::fabs(want) + 2e-4, "shared_expert row %d: %g vs %g", r, o[r], (float)want);
    }
    CHECK(shared_expert(dx, n, ff, dg, du, dd, ds, out, scr, 16, 0) != cudaSuccess, "rejects small scratch");
    CHECK(shared_expert_multi(dx, 9, n, ff, dg, du, dd, ds, out, scr, sb, 0) != cudaSuccess, "rejects 9 tokens");
    // exact check of the f16 rounding of h: down = identity on the first ff rows, gate weights 0 -> sigmoid(0) = 0.5 exactly,
    // so out[r] = h16[r] / 2 with no other rounding; 2*out[r] must be representable in f16 and match the oracle h
    {
        std::vector<uint16_t> eye((size_t)n * ff, 0), zero(n, 0);
        for (int r = 0; r < ff; ++r) eye[(size_t)r * ff + r] = 0x3F80;   // bf16 1.0
        Dev<uint16_t> de(eye), dz(zero); Dev<float> o2(n);
        CHECK(shared_expert(dx, n, ff, dg, du, de, dz, o2, scr, sb, 0) == cudaSuccess, "shared_expert identity launch");
        CU(cudaDeviceSynchronize());
        const auto v2 = o2.get();
        for (int r = 0; r < n; ++r) {
            const float v = 2.f * v2[r];
            if (r >= ff) { CHECK(v == 0.f, "identity row %d beyond ff is 0", r); continue; }
            CHECK(f16bits::f32_from_f16(f16bits::f16_from_f32(v)) == v, "h[%d] = %a is rounded to f16 precision", r, v);
            CHECK(std::fabs(v - h[r]) <= 1e-3 * std::fabs(h[r]) + 1e-7, "h[%d]: %g vs %g", r, v, (float)h[r]);
        }
    }
    // moe_combine: y = sum_e w_e parts_e (+ shared plain)
    const int k = 4;
    std::vector<float> parts((size_t)k * n), w = {0.4f, 0.3f, 0.2f, 0.1f}, sh(n);
    for (auto& v : parts) v = u(rng); for (auto& v : sh) v = u(rng);
    Dev<float> dp(parts), dwt(w), dsh(sh), y1(n), y0(n);
    CHECK(moe_combine(dp, dwt, dsh, y1, n, k, 1) == cudaSuccess && moe_combine(dp, dwt, nullptr, y0, n, k, 0) == cudaSuccess, "combine launch");
    CU(cudaDeviceSynchronize());
    const auto a1 = y1.get(), a0 = y0.get();
    for (int j = 0; j < n; ++j) {
        double s = 0; for (int e = 0; e < k; ++e) s += (double)w[e] * parts[(size_t)e * n + j];
        CHECK(std::fabs(a0[j] - s) <= 1e-5, "combine no shared %d", j);
        CHECK(std::fabs(a1[j] - (s + sh[j])) <= 1e-5, "combine shared plain %d", j);
    }
    CHECK(moe_combine(dp, dwt, nullptr, y1, n, k, 1) != cudaSuccess, "combine rejects missing shared");
    CHECK(moe_combine(dp, dwt, dsh, y1, n, 0, 1) != cudaSuccess, "combine rejects k=0");
}

int main() {
    int ndev = 0;
    CU(cudaGetDeviceCount(&ndev));
    cudaDeviceProp p; CU(cudaGetDeviceProperties(&p, 0));
    std::printf("device 0 of %d: %s\n", ndev, p.name);
    conversions();
    kv_q8();
    shared();
    if (fails) { std::printf("u3408 gpu: %d FAILURES\n", fails); return 1; }
    std::printf("U3408 GPU TESTS PASSED\n");
    return 0;
}

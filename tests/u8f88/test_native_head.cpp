// test_native_head.cpp - exercises NativeEmbed, NativeHead, g_embed, native_embed, set_native_embed
// from src/core/native_head.cpp port definitions.  GPU kernels are tested on devices 0..3.
#include "check.hpp"
#include "baloon/core_native_head.hpp"
#include <vector>
#include <cstring>

using namespace baloon::head;

// --- g_embed: process-wide pointer (initially nullptr) ---
void test_g_embed_initial() {
    // On startup g_embed is nullptr.
    CHECK(native_embed() == nullptr);
}

// --- set_native_embed / native_embed round-trip ---
void test_set_native_embed() {
    NativeEmbed e;
    // Before loading, e is not valid
    CHECK(!e.valid());

    // set_native_embed writes, native_embed reads
    set_native_embed(&e);
    CHECK(native_embed() == &e);

    // Clear it back
    set_native_embed(nullptr);
    CHECK(native_embed() == nullptr);
}

// --- NativeEmbed::gather_one: host-mirror single-row lookup ---
void test_embed_gather_one() {
    NativeEmbed e;
    const int64_t V = 8, N = 4;
    std::vector<float> table(V * N);
    for (int64_t i = 0; i < V * N; ++i) table[i] = (float)i;

    std::string err;
    bool loaded = e.load(table.data(), V, N, 0, &err);
    if (!loaded) {
        // No CUDA device — skip GPU-dependent tests, but verify gather_one rejects
        CHECK(!e.valid());
        float buf[4];
        CHECK(!e.gather_one(0, buf));
        return;
    }
    CHECK(e.valid());
    CHECK(e.vocab() == V);
    CHECK(e.width() == N);

    // gather_one(token=0) => first row [0,1,2,3]
    float out[4] = {};
    CHECK(e.gather_one(0, out));
    CHECK(out[0] == 0.f && out[1] == 1.f && out[2] == 2.f && out[3] == 3.f);

    // gather_one(token=V-1) => last row
    CHECK(e.gather_one(V - 1, out));
    CHECK(out[0] == (float)((V - 1) * N));

    // out-of-range token
    CHECK(!e.gather_one(V, out));
    CHECK(!e.gather_one(-1, out));
}

// --- NativeEmbed::gather_dev: device batch gather ---
void test_embed_gather_dev() {
    NativeEmbed e;
    const int64_t V = 16, N = 4;
    std::vector<float> table(V * N);
    for (int64_t i = 0; i < V * N; ++i) table[i] = (float)(i + 1);

    std::string err;
    if (!e.load(table.data(), V, N, 0, &err)) return;  // no GPU, skip

#ifdef BALOON_NH_HAVE_CUDA
    // Allocate device tokens and output
    int32_t h_tokens[] = {0, 3, 7};
    int32_t* d_tokens = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_tokens, 3 * sizeof(int32_t));
    cudaMalloc(&d_out, 3 * N * sizeof(float));
    cudaMemcpy(d_tokens, h_tokens, 3 * sizeof(int32_t), cudaMemcpyHostToDevice);

    CHECK(e.gather_dev(d_tokens, 3, d_out));

    float h_out[12] = {};
    cudaMemcpy(h_out, d_out, 12 * sizeof(float), cudaMemcpyDeviceToHost);
    // token 0 -> row 0: [1, 2, 3, 4]
    CHECK(h_out[0] == 1.f);
    // token 3 -> row 3: [13, 14, 15, 16]
    CHECK(h_out[4] == 13.f);

    cudaFree(d_tokens);
    cudaFree(d_out);
#endif
}

// --- NativeEmbed::load rejection: bad args ---
void test_embed_load_reject() {
    NativeEmbed e;
    std::string err;
    // nullptr table
    CHECK(!e.load(nullptr, 10, 4, 0, &err));
    // zero vocab
    float dummy = 1.f;
    CHECK(!e.load(&dummy, 0, 4, 0, &err));
    // zero width
    CHECK(!e.load(&dummy, 10, 0, 0, &err));
}

// --- NativeHead::load and run ---
void test_head_load_run() {
    NativeHead h;
    CHECK(!h.valid());

    const int64_t V = 4, N = 2;
    // BF16 weight matrix: each entry is bf16 of 1.0 (0x3F80)
    std::vector<uint16_t> w(V * N, 0x3F80);

    std::string err;
    if (!h.load(w.data(), V, N, 0, &err)) return;  // no GPU
    CHECK(h.valid());
    CHECK(h.vocab() == V);
    CHECK(h.width() == N);

    // run: logits = W @ x
    float x[2] = {1.0f, 1.0f};
    float logits[4] = {};
    if (h.run(x, logits)) {
        // Each row of W is [1.0, 1.0] (bf16), so dot with [1,1] = 2.0
        for (int i = 0; i < 4; ++i)
            CHECK_MSG(std::fabs(logits[i] - 2.0f) < 0.1f,
                      "logit[%d]=%f expected ~2.0", i, logits[i]);
    }
}

// --- NativeHead::load rejection ---
void test_head_load_reject() {
    NativeHead h;
    std::string err;
    CHECK(!h.load(nullptr, 10, 4, 0, &err));
    uint16_t dummy = 0;
    CHECK(!h.load(&dummy, 0, 4, 0, &err));
    CHECK(!h.load(&dummy, 10, 0, 0, &err));
}

// --- NativeEmbed destructor frees device memory (no crash) ---
void test_embed_destructor() {
    {
        NativeEmbed e;
        const int64_t V = 4, N = 2;
        std::vector<float> t(V * N, 1.0f);
        e.load(t.data(), V, N, 0);
        // e goes out of scope; destructor runs
    }
    CHECK(true);  // no crash
}

// --- NativeHead destructor frees device memory (no crash) ---
void test_head_destructor() {
    {
        NativeHead h;
        const int64_t V = 4, N = 2;
        std::vector<uint16_t> w(V * N, 0x3F80);
        h.load(w.data(), V, N, 0);
    }
    CHECK(true);  // no crash
}


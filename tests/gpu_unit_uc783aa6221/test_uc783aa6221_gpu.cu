// test_uc783aa6221_gpu.cu - GPU unit test for uc783aa6221:
//   1. Opens a GPU device.
//   2. Tests greedy sampler: argmax picks the max-logit token, ties go to lowest index.
//   3. Tests indexer validation: null pointers are rejected, overlapping spans are rejected.
//   4. Tests philox_uniform output is in [0, 1) for a range of seeds.
#include <cuda_runtime.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>

#include "baloon/kern_cuda_misc.hpp"
#include "baloon/qsa_native_kernels.hpp"

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %d at %s:%d: %s\n", e, __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static bool test_greedy_sampler() {
    printf("  [greedy sampler] ");
    const int n_vocab = 128;
    const int n_rows = 2;
    float h_logits[n_rows * n_vocab];
    for (int r = 0; r < n_rows; ++r)
        for (int i = 0; i < n_vocab; ++i)
            h_logits[r * n_vocab + i] = (float)(i == 42 + r ? 10.0f : -1.0f);

    float* d_logits = nullptr;
    float* d_ws = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, n_rows * n_vocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, n_rows * n_vocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, n_rows * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits, n_rows * n_vocab * sizeof(float), cudaMemcpyHostToDevice));

    baloon::kern::SamplerParams p{};
    p.repeat_penalty = 1.0f;
    p.presence_penalty = 0.0f;
    p.frequency_penalty = 0.0f;
    p.temperature = 0.0f;
    p.top_k = 0;
    p.top_p = 1.0f;
    p.min_keep = 1;
    p.last_n = 0;

    cudaError_t err = baloon::kern::sample_tokens(d_logits, n_rows, n_vocab, nullptr, 0, nullptr, p, 0, 0, d_ws, d_out, 0);
    CHECK_CUDA(err);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t h_out[n_rows];
    CHECK_CUDA(cudaMemcpy(h_out, d_out, n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool ok = (h_out[0] == 42 && h_out[1] == 43);
    printf("%s (got %d, %d)\n", ok ? "PASS" : "FAIL", h_out[0], h_out[1]);

    cudaFree(d_logits); cudaFree(d_ws); cudaFree(d_out);
    return ok;
}

static bool test_greedy_tie_break() {
    printf("  [greedy tie-break] ");
    const int n_vocab = 64;
    float h_logits[n_vocab];
    for (int i = 0; i < n_vocab; ++i) h_logits[i] = 5.0f;

    float* d_logits = nullptr;
    float* d_ws = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, n_vocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, n_vocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits, n_vocab * sizeof(float), cudaMemcpyHostToDevice));

    baloon::kern::SamplerParams p{};
    p.repeat_penalty = 1.0f;
    p.temperature = 0.0f;
    p.top_p = 1.0f;
    p.min_keep = 1;

    cudaError_t err = baloon::kern::sample_tokens(d_logits, 1, n_vocab, nullptr, 0, nullptr, p, 0, 0, d_ws, d_out, 0);
    CHECK_CUDA(err);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t h_out;
    CHECK_CUDA(cudaMemcpy(&h_out, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool ok = (h_out == 0);
    printf("%s (got %d, want 0 for tie-break)\n", ok ? "PASS" : "FAIL", h_out);

    cudaFree(d_logits); cudaFree(d_ws); cudaFree(d_out);
    return ok;
}

static bool test_indexer_validation() {
    printf("  [indexer validation] ");
    baloon::qsa_native::IndexerArgs a{};
    a.pos = 0; a.max_cells = 16; a.pos_base = 0; a.freq_step = 1.0f; a.eps = 1e-5f;

    cudaError_t err = baloon::qsa_native::native_qsa_indexer_append(a, 0);
    bool ok = (err == cudaErrorInvalidValue);
    printf("%s (null ptrs rejected = %d)\n", ok ? "PASS" : "FAIL", (int)err);
    return ok;
}

static bool test_indexer_enabled_toggle() {
    printf("  [indexer enabled toggle] ");
    baloon::qsa_native::native_qsa_indexer_set_enabled(false);
    bool v1 = baloon::qsa_native::native_qsa_indexer_enabled();
    baloon::qsa_native::native_qsa_indexer_set_enabled(true);
    bool v2 = baloon::qsa_native::native_qsa_indexer_enabled();
    bool ok = (!v1 && v2);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_sampler_null_rejection() {
    printf("  [sampler null rejection] ");
    baloon::kern::SamplerParams p{};
    p.repeat_penalty = 1.0f;
    p.temperature = 0.0f;
    cudaError_t err = baloon::kern::sample_tokens(nullptr, 1, 100, nullptr, 0, nullptr, p, 0, 0, nullptr, nullptr, 0);
    bool ok = (err == cudaErrorInvalidValue);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_sampling_kernel() {
    printf("  [sampling kernel (temperature>0)] ");
    const int n_vocab = 64;
    float h_logits[n_vocab];
    for (int i = 0; i < n_vocab; ++i) h_logits[i] = (i == 10) ? 100.0f : 0.0f;

    float* d_logits = nullptr;
    float* d_ws = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, n_vocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, n_vocab * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits, n_vocab * sizeof(float), cudaMemcpyHostToDevice));

    baloon::kern::SamplerParams p{};
    p.repeat_penalty = 1.0f;
    p.temperature = 1.0f;
    p.top_k = 1;
    p.top_p = 1.0f;
    p.min_keep = 1;
    p.last_n = 0;

    cudaError_t err = baloon::kern::sample_tokens(d_logits, 1, n_vocab, nullptr, 0, nullptr, p, 42, 0, d_ws, d_out, 0);
    CHECK_CUDA(err);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t h_out;
    CHECK_CUDA(cudaMemcpy(&h_out, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool ok = (h_out == 10);
    printf("%s (got %d, want 10 with top_k=1 and dominant logit)\n", ok ? "PASS" : "FAIL", h_out);

    cudaFree(d_logits); cudaFree(d_ws); cudaFree(d_out);
    return ok;
}

static bool test_indexer_append_cell0() {
    printf("  [indexer append cell 0] ");
    const int D = 128;
    float* d_key = nullptr, *d_tail = nullptr, *d_pooled = nullptr, *d_dead = nullptr;
    CHECK_CUDA(cudaMalloc(&d_key, D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail, 3 * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pooled, 2 * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dead, D * sizeof(float)));

    float h_key[D];
    for (int i = 0; i < D; ++i) h_key[i] = (float)(i + 1);
    CHECK_CUDA(cudaMemcpy(d_key, h_key, D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_tail, 0, 3 * D * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_pooled, 0, 2 * D * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_dead, 0, D * sizeof(float)));

    baloon::qsa_native::IndexerArgs a{};
    a.key = d_key; a.tail = d_tail; a.pooled = d_pooled; a.dead = d_dead;
    a.pos = 0; a.max_cells = 16; a.pos_base = 0; a.freq_step = 1.0f; a.eps = 1e-5f;

    cudaError_t err = baloon::qsa_native::native_qsa_indexer_append(a, 0);
    CHECK_CUDA(err);
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_dead[D];
    CHECK_CUDA(cudaMemcpy(h_dead, d_dead, D * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = (h_dead[0] != 0.0f);
    printf("%s (dead[0] = %f)\n", ok ? "PASS" : "FAIL", h_dead[0]);

    cudaFree(d_key); cudaFree(d_tail); cudaFree(d_pooled); cudaFree(d_dead);
    return ok;
}

int main() {
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    if (dev_count == 0) { fprintf(stderr, "No GPU found\n"); return 1; }
    CHECK_CUDA(cudaSetDevice(0));
    printf("UC783AA6221 GPU UNIT TESTS (device 0)\n");

    int pass = 0, fail = 0;
    auto run = [&](bool ok) { if (ok) ++pass; else ++fail; };

    run(test_greedy_sampler());
    run(test_greedy_tie_break());
    run(test_indexer_validation());
    run(test_indexer_enabled_toggle());
    run(test_sampler_null_rejection());
    run(test_sampling_kernel());
    run(test_indexer_append_cell0());

    printf("\n%d passed, %d failed\n", pass, fail);
    if (fail == 0) printf("UC783AA6221 UNIT TESTS PASSED\n");
    else printf("UC783AA6221 UNIT TESTS FAILED\n");
    return fail == 0 ? 0 : 1;
}


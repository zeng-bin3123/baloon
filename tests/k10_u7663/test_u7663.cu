// test_u7663.cu - smoke test for unit 10: router, MoE combine, grouped expert, native GDN.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define CHECK(e) do { auto _e = (e); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); return 1; } } while(0)
namespace baloon { namespace kg {
cudaError_t router_top10(const float* logits, int n_tokens, int n_expert, int k, int32_t* ids, float* weights, cudaStream_t s);
bool native_router_enabled();
void native_router_set_enabled(bool on);
cudaError_t native_router_top10(const float* logits, int n_tokens, int n_expert, int k, int32_t* ids, float* weights, cudaStream_t s);
bool native_moe_combine_enabled();
void native_moe_combine_set_enabled(bool on);
cudaError_t native_moe_combine(const float* parts, const float* weights, const float* shared, float* y, int n_embd, int k, int has_shared, cudaStream_t s);
}}
namespace baloon { namespace kern {
size_t moe_hit_grouped_scratch_bytes(int n_tok, int K);
cudaError_t moe_hit_select(const int32_t* ids, const int32_t* slot_of_expert, int K, int32_t* hit_slot, int32_t* hit_dst, int32_t* n_hit, cudaStream_t st);
}}
namespace baloon { namespace ilu_nat {
bool native_gdn_enabled();
void native_gdn_set_enabled(bool on);
int native_gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* o, int S, int h_k, int h_v, void* stream);
}}
static int test_router() {
    printf("== test_router ==\n");
    const int NE = 64, K = 4, NT = 2;
    std::vector<float> h_logits(NT * NE);
    for (int i = 0; i < NT * NE; ++i) h_logits[i] = (float)(i % NE) * 0.01f;
    float *d_logits, *d_weights; int32_t *d_ids;
    CHECK(cudaMalloc(&d_logits, NT * NE * sizeof(float)));
    CHECK(cudaMalloc(&d_ids, NT * K * sizeof(int32_t)));
    CHECK(cudaMalloc(&d_weights, NT * K * sizeof(float)));
    CHECK(cudaMemcpy(d_logits, h_logits.data(), NT * NE * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(baloon::kg::router_top10(d_logits, NT, NE, K, d_ids, d_weights, 0));
    CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> h_ids(NT * K); std::vector<float> h_w(NT * K);
    CHECK(cudaMemcpy(h_ids.data(), d_ids, NT * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_w.data(), d_weights, NT * K * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_ids[0] != 63) { printf("FAIL: top expert %d != 63\n", h_ids[0]); return 1; }
    float wsum = 0; for (int i = 0; i < K; ++i) wsum += h_w[i];
    if (fabsf(wsum - 1.0f) > 0.01f) { printf("FAIL: weight sum %.6f\n", wsum); return 1; }
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_weights);
    printf("router: ok\n"); return 0;
}
static int test_native_router() {
    printf("== test_native_router ==\n");
    if (!baloon::kg::native_router_enabled()) { printf("SKIP: disabled\n"); return 0; }
    const int NE = 64, K = 4;
    std::vector<float> h_logits(NE);
    for (int i = 0; i < NE; ++i) h_logits[i] = (float)i * 0.1f;
    float *d_logits, *d_weights; int32_t *d_ids;
    CHECK(cudaMalloc(&d_logits, NE * sizeof(float)));
    CHECK(cudaMalloc(&d_ids, K * sizeof(int32_t)));
    CHECK(cudaMalloc(&d_weights, K * sizeof(float)));
    CHECK(cudaMemcpy(d_logits, h_logits.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(baloon::kg::native_router_top10(d_logits, 1, NE, K, d_ids, d_weights, 0));
    CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> h_ids(K);
    CHECK(cudaMemcpy(h_ids.data(), d_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (h_ids[0] != 63) { printf("FAIL: native top %d != 63\n", h_ids[0]); return 1; }
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_weights);
    printf("native_router: ok\n"); return 0;
}
static int test_moe_combine() {
    printf("== test_moe_combine ==\n");
    const int N = 128, K = 2;
    std::vector<float> h_parts(K * N, 1.0f), h_w = {0.6f, 0.4f}, h_shared(N, 0.5f);
    float *d_parts, *d_w, *d_shared, *d_y;
    CHECK(cudaMalloc(&d_parts, K * N * 4)); CHECK(cudaMalloc(&d_w, K * 4));
    CHECK(cudaMalloc(&d_shared, N * 4)); CHECK(cudaMalloc(&d_y, N * 4));
    CHECK(cudaMemcpy(d_parts, h_parts.data(), K * N * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_w, h_w.data(), K * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_shared, h_shared.data(), N * 4, cudaMemcpyHostToDevice));
    CHECK(baloon::kg::native_moe_combine(d_parts, d_w, d_shared, d_y, N, K, 1, 0));
    CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y(N);
    CHECK(cudaMemcpy(h_y.data(), d_y, N * 4, cudaMemcpyDeviceToHost));
    if (fabsf(h_y[0] - 1.5f) > 0.001f) { printf("FAIL: y[0]=%.6f\n", h_y[0]); return 1; }
    cudaFree(d_parts); cudaFree(d_w); cudaFree(d_shared); cudaFree(d_y);
    printf("moe_combine: ok\n"); return 0;
}
static int test_hit_select() {
    printf("== test_hit_select ==\n");
    const int K = 4;
    int32_t h_ids[4] = {5, 10, 20, 30};
    int32_t h_slot[512]; memset(h_slot, -1, sizeof(h_slot));
    h_slot[10] = 2; h_slot[20] = 3;
    int32_t *d_ids, *d_slot, *d_hs, *d_hd, *d_nh;
    CHECK(cudaMalloc(&d_ids, K * 4)); CHECK(cudaMalloc(&d_slot, 512 * 4));
    CHECK(cudaMalloc(&d_hs, K * 4)); CHECK(cudaMalloc(&d_hd, K * 4)); CHECK(cudaMalloc(&d_nh, 4));
    CHECK(cudaMemcpy(d_ids, h_ids, K * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_slot, h_slot, 512 * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_nh, 0, 4));
    CHECK(baloon::kern::moe_hit_select(d_ids, d_slot, K, d_hs, d_hd, d_nh, 0));
    CHECK(cudaDeviceSynchronize());
    int32_t n_hit = 0;
    CHECK(cudaMemcpy(&n_hit, d_nh, 4, cudaMemcpyDeviceToHost));
    if (n_hit != 2) { printf("FAIL: n_hit=%d\n", n_hit); return 1; }
    cudaFree(d_ids); cudaFree(d_slot); cudaFree(d_hs); cudaFree(d_hd); cudaFree(d_nh);
    printf("hit_select: ok (n_hit=%d)\n", n_hit); return 0;
}
static int test_scratch() {
    printf("== test_scratch ==\n");
    size_t s = baloon::kern::moe_hit_grouped_scratch_bytes(1, 10);
    if (s == 0) { printf("FAIL: 0\n"); return 1; }
    printf("scratch(1,10)=%zu: ok\n", s); return 0;
}
static int test_gdn() {
    printf("== test_gdn ==\n");
    if (!baloon::ilu_nat::native_gdn_enabled()) { printf("SKIP\n"); return 0; }
    const int S = 128, HK = 1, HV = 1;
    float *d_state, *d_q, *d_k, *d_v, *d_gate, *d_beta, *d_o;
    CHECK(cudaMalloc(&d_state, S*S*HV*4)); CHECK(cudaMalloc(&d_q, S*HK*4));
    CHECK(cudaMalloc(&d_k, S*HK*4)); CHECK(cudaMalloc(&d_v, S*HV*4));
    CHECK(cudaMalloc(&d_gate, HV*4)); CHECK(cudaMalloc(&d_beta, HV*4)); CHECK(cudaMalloc(&d_o, S*HV*4));
    CHECK(cudaMemset(d_state, 0, S*S*HV*4));
    std::vector<float> ones(S, 1.0f);
    CHECK(cudaMemcpy(d_q, ones.data(), S*4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_k, ones.data(), S*4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_v, ones.data(), S*4, cudaMemcpyHostToDevice));
    float h_g = -1.0f, h_b = 0.5f;
    CHECK(cudaMemcpy(d_gate, &h_g, 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_beta, &h_b, 4, cudaMemcpyHostToDevice));
    cudaStream_t stream; CHECK(cudaStreamCreate(&stream));
    int rc = baloon::ilu_nat::native_gdn_step(d_state, d_q, d_k, d_v, d_gate, d_beta, d_o, S, HK, HV, stream);
    CHECK(cudaStreamSynchronize(stream));
    if (rc != 0) { printf("FAIL: rc=%d\n", rc); return 1; }
    std::vector<float> h_o(S);
    CHECK(cudaMemcpy(h_o.data(), d_o, S*4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < S; ++i) if (!std::isfinite(h_o[i])) { printf("FAIL: o[%d]\n", i); return 1; }
    cudaStreamDestroy(stream);
    cudaFree(d_state); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_o);
    printf("gdn: ok\n"); return 0;
}
int main() {
    int dev = 0;
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) { fprintf(stderr, "No GPU: %s\n", cudaGetErrorString(e)); return 1; }
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU %d: %s\n", dev, prop.name);
    int rc = 0;
    rc |= test_router(); rc |= test_native_router(); rc |= test_moe_combine();
    rc |= test_hit_select(); rc |= test_scratch(); rc |= test_gdn();
    printf(rc == 0 ? "ALL PASSED\n" : "SOME TESTS FAILED\n");
    return rc;
}

// test_ue2db_gpu.cu - GPU smoke tests for unit ued2beb8a35: GDN kernels (step, conv, gates, fused ab),
// native GDN preprocessing, and verify window helpers (broadcast, dense steps).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

namespace baloon { namespace kg {
cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* o, int S, int h_k, int h_v, cudaStream_t s);
cudaError_t gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int channels, int d_conv, cudaStream_t s);
cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s);
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s);
cudaError_t fused_gdn_ab(const float* a, const float* b, const float* a_log, const float* dt_bias,
                         float* beta, float* g, int n, cudaStream_t s);
cudaError_t native_gdn_beta_gate(float* beta, int n, cudaStream_t s);
cudaError_t native_gdn_conv_silu(float* conv_state, const float* x, const float* kW, float* out, int C, int dc, cudaStream_t s);
}}

namespace baloon { namespace vwin {
int broadcast_streams(const float* x, float* R, int T, int n, int hc, void* stream);
int dense_steps(int32_t* steps, int c0, int T, void* stream);
}}

static float cpu_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main() {
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev == 0) { fprintf(stderr, "no GPU\n"); return 1; }
    cudaSetDevice(0);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // TEST 1: gdn_beta_gate — sigmoid in-place
    {
        const int N = 64;
        float h_in[64], h_out[64];
        float* d_b;
        cudaMalloc(&d_b, N * sizeof(float));
        for (int i = 0; i < N; ++i) h_in[i] = -3.0f + 0.1f * (float)i;
        cudaMemcpy(d_b, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
        baloon::kg::gdn_beta_gate(d_b, N, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_out, d_b, N * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < N; ++i) {
            float expected = cpu_sigmoid(h_in[i]);
            if (fabsf(h_out[i] - expected) > 1e-5f) {
                fprintf(stderr, "gdn_beta_gate mismatch at %d: gpu=%f cpu=%f\n", i, h_out[i], expected);
                return 1;
            }
        }
        cudaFree(d_b);
    }

    // TEST 2: native_gdn_beta_gate — sigmoid in-place (span-validated)
    {
        const int N = 32;
        float h_in[32], h_out[32];
        float* d_b;
        cudaMalloc(&d_b, N * sizeof(float));
        for (int i = 0; i < N; ++i) h_in[i] = -2.0f + 0.2f * (float)i;
        cudaMemcpy(d_b, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
        baloon::kg::native_gdn_beta_gate(d_b, N, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_out, d_b, N * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < N; ++i) {
            float expected = cpu_sigmoid(h_in[i]);
            if (fabsf(h_out[i] - expected) > 1e-5f) {
                fprintf(stderr, "native_gdn_beta_gate mismatch at %d\n", i);
                return 1;
            }
        }
        cudaFree(d_b);
    }

    // TEST 3: fused_gdn_ab — alpha/beta from precomputed a, b
    {
        const int N = 16;
        float h_a[16], h_b[16], h_alog[16], h_dt[16], h_beta[16], h_g[16];
        for (int i = 0; i < N; ++i) {
            h_a[i] = 0.1f * (float)i; h_b[i] = -1.0f + 0.2f * (float)i;
            h_alog[i] = -1.0f; h_dt[i] = 0.5f;
        }
        float *d_a, *d_b, *d_al, *d_dt, *d_beta, *d_g;
        cudaMalloc(&d_a, N * sizeof(float)); cudaMalloc(&d_b, N * sizeof(float));
        cudaMalloc(&d_al, N * sizeof(float)); cudaMalloc(&d_dt, N * sizeof(float));
        cudaMalloc(&d_beta, N * sizeof(float)); cudaMalloc(&d_g, N * sizeof(float));
        cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_al, h_alog, N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_dt, h_dt, N * sizeof(float), cudaMemcpyHostToDevice);
        baloon::kg::fused_gdn_ab(d_a, d_b, d_al, d_dt, d_beta, d_g, N, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_beta, d_beta, N * sizeof(float), cudaMemcpyDeviceToHost);
        for (int i = 0; i < N; ++i) {
            float expected_beta = cpu_sigmoid(h_b[i]);
            if (fabsf(h_beta[i] - expected_beta) > 1e-4f) {
                fprintf(stderr, "fused_ab beta mismatch at %d\n", i);
                return 1;
            }
        }
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_beta); cudaFree(d_g);
    }

    // TEST 4: gdn_step — basic recurrence on small state
    {
        const int S = 4, hk = 1, hv = 1;
        const int state_sz = S * hv * S;
        float* d_state; float* d_q; float* d_k; float* d_v; float* d_gate; float* d_beta; float* d_o;
        cudaMalloc(&d_state, state_sz * sizeof(float));
        cudaMalloc(&d_q, hk * S * sizeof(float));
        cudaMalloc(&d_k, hk * S * sizeof(float));
        cudaMalloc(&d_v, hv * S * sizeof(float));
        cudaMalloc(&d_gate, hv * sizeof(float));
        cudaMalloc(&d_beta, hv * sizeof(float));
        cudaMalloc(&d_o, hv * S * sizeof(float));
        cudaMemset(d_state, 0, state_sz * sizeof(float));
        float ones[4]; for (int i = 0; i < S; ++i) ones[i] = 1.0f;
        cudaMemcpy(d_q, ones, S * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, ones, S * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, ones, S * sizeof(float), cudaMemcpyHostToDevice);
        float zero = 0.0f, one = 1.0f;
        cudaMemcpy(d_gate, &zero, sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_beta, &one, sizeof(float), cudaMemcpyHostToDevice);
        baloon::kg::gdn_step(d_state, d_q, d_k, d_v, d_gate, d_beta, d_o, S, hk, hv, stream);
        cudaStreamSynchronize(stream);
        float h_o[4];
        cudaMemcpy(h_o, d_o, S * sizeof(float), cudaMemcpyDeviceToHost);
        for (int j = 0; j < S; ++j) {
            if (fabsf(h_o[j] - (float)S) > 1e-2f) {
                fprintf(stderr, "gdn_step mismatch at j=%d: %f vs %f\n", j, h_o[j], (float)S);
                return 1;
            }
        }
        cudaFree(d_state); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_o);
    }

    // TEST 5: gdn_conv_step — 4-tap causal conv
    {
        const int C = 128, dc = 4;
        float h_state[128 * 3], h_x[128], h_w[128 * 4], h_out[128];
        for (int c = 0; c < C; ++c) {
            for (int i = 0; i < 3; ++i) h_state[c * 3 + i] = 0.0f;
            h_x[c] = 1.0f;
            for (int i = 0; i < 4; ++i) h_w[c * 4 + i] = (i == 3) ? 1.0f : 0.0f;
        }
        float *d_st, *d_x, *d_w, *d_out;
        cudaMalloc(&d_st, C * 3 * sizeof(float)); cudaMalloc(&d_x, C * sizeof(float));
        cudaMalloc(&d_w, C * 4 * sizeof(float)); cudaMalloc(&d_out, C * sizeof(float));
        cudaMemcpy(d_st, h_state, C * 3 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x, C * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w, C * 4 * sizeof(float), cudaMemcpyHostToDevice);
        baloon::kg::gdn_conv_step(d_st, d_x, d_w, d_out, C, dc, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_out, d_out, C * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < C; ++c) {
            if (fabsf(h_out[c] - 1.0f) > 1e-5f) {
                fprintf(stderr, "gdn_conv mismatch at %d\n", c);
                return 1;
            }
        }
        cudaFree(d_st); cudaFree(d_x); cudaFree(d_w); cudaFree(d_out);
    }

    // TEST 6: broadcast_streams — tile x into R
    {
        const int T = 1, n = 4, hc = 3;
        float h_x[4] = {1, 2, 3, 4};
        float h_R[12] = {};
        float *d_x, *d_R;
        cudaMalloc(&d_x, n * sizeof(float)); cudaMalloc(&d_R, T * n * hc * sizeof(float));
        cudaMemcpy(d_x, h_x, n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_R, 0, T * n * hc * sizeof(float));
        baloon::vwin::broadcast_streams(d_x, d_R, T, n, hc, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_R, d_R, T * n * hc * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < hc; ++c)
            for (int d = 0; d < n; ++d)
                if (fabsf(h_R[c * n + d] - h_x[d]) > 1e-6f) {
                    fprintf(stderr, "broadcast mismatch at [%d][%d]\n", c, d);
                    return 1;
                }
        cudaFree(d_x); cudaFree(d_R);
    }

    // TEST 7: dense_steps — step row builder
    {
        const int T = 2;
        int32_t h_steps[8] = {};
        int32_t *d_steps;
        cudaMalloc(&d_steps, 4 * T * sizeof(int32_t));
        baloon::vwin::dense_steps(d_steps, 5, T, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_steps, d_steps, 4 * T * sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (h_steps[0] != 5 || h_steps[1] != 6 || h_steps[2] != 1 || h_steps[3] != 6) {
            fprintf(stderr, "dense_steps mismatch at t=0: [%d %d %d %d]\n",
                    h_steps[0], h_steps[1], h_steps[2], h_steps[3]);
            return 1;
        }
        cudaFree(d_steps);
    }

    cudaStreamDestroy(stream);
    printf("smoke: ok\n");
    return 0;
}


// test_u3c54_gpu.cu — GPU smoke test for unit u3c54588b18.
// Exercises gdn_step, gdn_conv_step, gdn_l2_norm, gdn_beta_gate, gdn_out_norm (GatedDeltaNet),
// gr_workspace_bytes, gr_workspace_init, gr_read, gr_write, gr_set_fp32_activations, gr_set_native_mmvf (GrHyperConnection),
// ple_block_available, ple_block_scratch_bytes, ple_history_advance, ple_set_native_bf16, ple_set_native_postops,
// ple_native_postops_enabled (PleBlock).
// Opens the GPU device and runs small-geometry correctness checks.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

// ---- GDN declarations (from kern_gdn.hpp) ----
namespace baloon { namespace kern {
struct GdnShapes { int S = 128; int h_k = 16; int h_v = 48; };
cudaError_t gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* o,
                     int S, int h_k, int h_v, cudaStream_t s = nullptr);
cudaError_t gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out,
                           int channels, int d_conv, cudaStream_t s = nullptr);
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s = nullptr);
cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s = nullptr);
cudaError_t gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y,
                          int h_v, int S, float eps, cudaStream_t s = nullptr);
}}

// ---- GR declarations ----
namespace baloon { namespace kern {
void gr_set_fp32_activations(bool on);
void gr_set_native_mmvf(bool on);
cudaError_t gr_read(const float* R, const void* w_down, const void* w_gate,
                    const void* w_up, const void* w_inject, const float* gamma,
                    float* mixed, float* inject_out, void* workspace, uint64_t ws_bytes,
                    int n, int hc, int hc_lr, float eps, cudaStream_t s);
cudaError_t gr_write(const float* R, const float* block_out, const float* inject,
                     float* out, int n, int hc, cudaStream_t s);
uint64_t gr_workspace_bytes(int n, int hc, int hc_lr);
struct GrWorkspaceDesc { uint64_t off[5]; uint64_t sz[5]; uint64_t total; };
void gr_workspace_init(GrWorkspaceDesc& w, int hc_dim, int hc_lr);
}}

// ---- PLE declarations ----
namespace baloon { namespace kern {
struct PleWeights {
    const uint8_t* key_codes = nullptr; const float* key_scales = nullptr;
    const uint16_t* key_bf16 = nullptr; const void* key_native = nullptr;
    int key_native_type = 0; void* key_native_q8 = nullptr;
    const uint16_t* value_bf16 = nullptr;
    const float* key_norm = nullptr; const float* query_norm = nullptr;
    const float* conv_norm = nullptr; const float* conv_w = nullptr;
    const float* norm_w = nullptr; const uint16_t* gate_w = nullptr; const uint16_t* proj_w = nullptr;
};
struct PleOut {
    float* result = nullptr; float* key = nullptr; float* value = nullptr;
    float* gate = nullptr; float* gated = nullptr; float* normalized = nullptr;
    float* conv = nullptr; float* out = nullptr;
};
bool ple_block_available();
size_t ple_block_scratch_bytes();
cudaError_t ple_history_advance(float* history, const float* new_row, cudaStream_t stream);
void ple_set_native_bf16(bool on);
void ple_set_native_postops(bool on);
bool ple_native_postops_enabled();
}}

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } \
} while(0)

static int tests_passed = 0;
static int tests_total = 0;
#define ASSERT_TRUE(cond, msg) do { ++tests_total; if (!(cond)) { fprintf(stderr, "FAIL: %s\n", msg); return 1; } ++tests_passed; } while(0)

int main() {
    // Open GPU device
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    ASSERT_TRUE(dev_count > 0, "no GPU devices");
    CHECK_CUDA(cudaSetDevice(0));

    printf("=== u3c54588b18 GPU smoke tests ===\n");

    // ---- GDN: gdn_step with tiny geometry S=2, h_k=1, h_v=1 ----
    {
        const int S = 2, hk = 1, hv = 1;
        float h_state[4] = {1,1,1,1};  // 2x1x2 = S*hv*S
        float h_q[2] = {1,1}, h_k_arr[2] = {1,1}, h_v_arr[2] = {3,3};
        float h_gate[1] = {0.0f};  // exp(0)=1
        float h_beta[1] = {1.0f};  // raw beta (not sigmoided by this call)
        float h_o[2] = {0,0};
        float *d_st, *d_q, *d_k, *d_v, *d_gate, *d_beta, *d_o;
        CHECK_CUDA(cudaMalloc(&d_st, sizeof(h_state)));
        CHECK_CUDA(cudaMalloc(&d_q, sizeof(h_q)));
        CHECK_CUDA(cudaMalloc(&d_k, sizeof(h_k_arr)));
        CHECK_CUDA(cudaMalloc(&d_v, sizeof(h_v_arr)));
        CHECK_CUDA(cudaMalloc(&d_gate, sizeof(h_gate)));
        CHECK_CUDA(cudaMalloc(&d_beta, sizeof(h_beta)));
        CHECK_CUDA(cudaMalloc(&d_o, sizeof(h_o)));
        CHECK_CUDA(cudaMemcpy(d_st, h_state, sizeof(h_state), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, h_q, sizeof(h_q), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k, h_k_arr, sizeof(h_k_arr), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v_arr, sizeof(h_v_arr), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gate, h_gate, sizeof(h_gate), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_beta, h_beta, sizeof(h_beta), cudaMemcpyHostToDevice));
        cudaError_t e = baloon::kern::gdn_step(d_st, d_q, d_k, d_v, d_gate, d_beta, d_o, S, hk, hv, 0);
        ASSERT_TRUE(e == cudaSuccess, "gdn_step launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_o, d_o, sizeof(h_o), cudaMemcpyDeviceToHost));
        // After decay(*1) + rank-1: state was [1,1;1,1], decay=1, sk=1+1=2, d=(3-2)*1=1
        // new state: [1+1*1, 1+1*1; 1+1*1, 1+1*1] = [2,2;2,2]
        // out[j] = sum_i new_st[i,0,j]*q[0,i] = new_st[0,0,j]*1 + new_st[1,0,j]*1 = 2+2 = 4
        ASSERT_TRUE(fabsf(h_o[0] - 4.0f) < 0.01f, "gdn_step output[0]");
        ASSERT_TRUE(fabsf(h_o[1] - 4.0f) < 0.01f, "gdn_step output[1]");
        printf("[PASS] gdn_step\n");
        cudaFree(d_st); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_o);
    }

    // ---- GDN: gdn_conv_step with channels=2, d_conv=2 ----
    {
        const int ch = 2, dc = 2;
        float h_cs[2] = {10, 20};  // conv_state: 1 row of 2 channels (d_conv-1 = 1)
        float h_x[2] = {3, 4};
        float h_kw[4] = {1,0,  0,1};  // kW[c*dc+i]: c=0:[1,0], c=1:[0,1] → out[0]=cs[0]*1+x[0]*0=10, out[1]=cs[1]*0+x[1]*1=4
        float h_out[2] = {0,0};
        float *d_cs, *d_x, *d_kw, *d_out;
        CHECK_CUDA(cudaMalloc(&d_cs, sizeof(h_cs)));
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(h_x)));
        CHECK_CUDA(cudaMalloc(&d_kw, sizeof(h_kw)));
        CHECK_CUDA(cudaMalloc(&d_out, sizeof(h_out)));
        CHECK_CUDA(cudaMemcpy(d_cs, h_cs, sizeof(h_cs), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kw, h_kw, sizeof(h_kw), cudaMemcpyHostToDevice));
        ASSERT_TRUE(baloon::kern::gdn_conv_step(d_cs, d_x, d_kw, d_out, ch, dc, 0) == cudaSuccess, "gdn_conv_step launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(fabsf(h_out[0] - 10.0f) < 0.01f, "gdn_conv_step out[0]");
        ASSERT_TRUE(fabsf(h_out[1] - 4.0f) < 0.01f, "gdn_conv_step out[1]");
        printf("[PASS] gdn_conv_step\n");
        cudaFree(d_cs); cudaFree(d_x); cudaFree(d_kw); cudaFree(d_out);
    }

    // ---- GDN: gdn_l2_norm ----
    {
        float h_x[4] = {3,4, 0,0};  // 2 rows of 2: row 0 norm = sqrt(25+eps) ≈ 5
        float *d_x;
        CHECK_CUDA(cudaMalloc(&d_x, sizeof(h_x)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
        ASSERT_TRUE(baloon::kern::gdn_l2_norm(d_x, 2, 2, 1e-6f, 0) == cudaSuccess, "gdn_l2_norm launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_x, d_x, sizeof(h_x), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(fabsf(h_x[0] - 3.0f/5.0f) < 0.01f, "gdn_l2_norm row0[0]");
        ASSERT_TRUE(fabsf(h_x[1] - 4.0f/5.0f) < 0.01f, "gdn_l2_norm row0[1]");
        printf("[PASS] gdn_l2_norm\n");
        cudaFree(d_x);
    }

    // ---- GDN: gdn_beta_gate ----
    {
        float h_b[2] = {0.0f, 100.0f};  // sigmoid(0)=0.5, sigmoid(100)≈1
        float *d_b;
        CHECK_CUDA(cudaMalloc(&d_b, sizeof(h_b)));
        CHECK_CUDA(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice));
        ASSERT_TRUE(baloon::kern::gdn_beta_gate(d_b, 2, 0) == cudaSuccess, "gdn_beta_gate launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_b, d_b, sizeof(h_b), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(fabsf(h_b[0] - 0.5f) < 0.01f, "gdn_beta_gate sigmoid(0)");
        ASSERT_TRUE(h_b[1] > 0.99f, "gdn_beta_gate sigmoid(100)");
        printf("[PASS] gdn_beta_gate\n");
        cudaFree(d_b);
    }

    // ---- GDN: gdn_out_norm ----
    {
        const int hv = 1, S = 2;
        float h_o[2] = {3, 4};
        float h_z[2] = {0, 0};  // sigmoid(0)=0.5
        float h_sn[2] = {1, 1};
        float h_y[2] = {0, 0};
        float *d_o, *d_z, *d_sn, *d_y;
        CHECK_CUDA(cudaMalloc(&d_o, sizeof(h_o)));
        CHECK_CUDA(cudaMalloc(&d_z, sizeof(h_z)));
        CHECK_CUDA(cudaMalloc(&d_sn, sizeof(h_sn)));
        CHECK_CUDA(cudaMalloc(&d_y, sizeof(h_y)));
        CHECK_CUDA(cudaMemcpy(d_o, h_o, sizeof(h_o), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_z, h_z, sizeof(h_z), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sn, h_sn, sizeof(h_sn), cudaMemcpyHostToDevice));
        ASSERT_TRUE(baloon::kern::gdn_out_norm(d_o, d_z, d_sn, d_y, hv, S, 1e-6f, 0) == cudaSuccess, "gdn_out_norm launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_y, d_y, sizeof(h_y), cudaMemcpyDeviceToHost));
        // RMS over the head's S values (mean square): inv = 1/sqrt((9+16)/2 + eps); y = 3*inv*1*sigmoid(0)
        float l2 = sqrtf(25.0f / 2.0f + 1e-6f);
        ASSERT_TRUE(fabsf(h_y[0] - 3.0f/l2*0.5f) < 0.05f, "gdn_out_norm y[0]");
        printf("[PASS] gdn_out_norm\n");
        cudaFree(d_o); cudaFree(d_z); cudaFree(d_sn); cudaFree(d_y);
    }

    // ---- GR: workspace bytes and init ----
    {
        uint64_t wb = baloon::kern::gr_workspace_bytes(2560, 4, 320);
        ASSERT_TRUE(wb > 0, "gr_workspace_bytes > 0");
        baloon::kern::GrWorkspaceDesc w;
        baloon::kern::gr_workspace_init(w, 2560*4, 320);
        ASSERT_TRUE(w.total == wb, "gr_workspace_init total matches gr_workspace_bytes");
        ASSERT_TRUE(w.off[0] == 0, "gr workspace first region at 0");
        printf("[PASS] gr_workspace_bytes / gr_workspace_init (total=%lu)\n", (unsigned long)wb);
    }

    // ---- GR: set flags (no crash) ----
    {
        baloon::kern::gr_set_fp32_activations(true);
        baloon::kern::gr_set_fp32_activations(false);
        baloon::kern::gr_set_native_mmvf(false);
        printf("[PASS] gr_set_fp32_activations / gr_set_native_mmvf\n");
        ++tests_passed; ++tests_total;
    }

    // ---- GR: gr_read null check, gr_write small test ----
    {
        ASSERT_TRUE(baloon::kern::gr_read(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, 0, 2560, 4, 320, 1e-5f, 0) != cudaSuccess,
                    "gr_read rejects null R");
        // gr_write: 2 elements, 1 stream
        float h_R[2] = {10, 20};
        float h_bo[2] = {1, 2};
        float h_inj[1] = {0.0f};  // 2*sigmoid(0/1) = 1 → out = R + bo*1
        float h_out[2] = {0, 0};
        float *d_R, *d_bo, *d_inj, *d_out;
        CHECK_CUDA(cudaMalloc(&d_R, sizeof(h_R)));
        CHECK_CUDA(cudaMalloc(&d_bo, sizeof(h_bo)));
        CHECK_CUDA(cudaMalloc(&d_inj, sizeof(h_inj)));
        CHECK_CUDA(cudaMalloc(&d_out, sizeof(h_out)));
        CHECK_CUDA(cudaMemcpy(d_R, h_R, sizeof(h_R), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bo, h_bo, sizeof(h_bo), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_inj, h_inj, sizeof(h_inj), cudaMemcpyHostToDevice));
        ASSERT_TRUE(baloon::kern::gr_write(d_R, d_bo, d_inj, d_out, 2, 1, 0) == cudaSuccess, "gr_write launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        ASSERT_TRUE(fabsf(h_out[0] - 11.0f) < 0.01f, "gr_write out[0] = R+bo*1");
        ASSERT_TRUE(fabsf(h_out[1] - 22.0f) < 0.01f, "gr_write out[1] = R+bo*1");
        printf("[PASS] gr_read null check / gr_write\n");
        cudaFree(d_R); cudaFree(d_bo); cudaFree(d_inj); cudaFree(d_out);
    }

    // ---- PLE: availability and scratch ----
    {
        ASSERT_TRUE(baloon::kern::ple_block_available(), "ple_block_available");
        size_t sb = baloon::kern::ple_block_scratch_bytes();
        ASSERT_TRUE(sb > 200000, "ple_block_scratch_bytes reasonable");
        printf("[PASS] ple_block_available / ple_block_scratch_bytes (sb=%zu)\n", sb);
    }

    // ---- PLE: flags ----
    {
        baloon::kern::ple_set_native_bf16(false);
        baloon::kern::ple_set_native_postops(true);
        ASSERT_TRUE(baloon::kern::ple_native_postops_enabled(), "ple_native_postops_enabled after set true");
        baloon::kern::ple_set_native_postops(false);
        ASSERT_TRUE(!baloon::kern::ple_native_postops_enabled(), "ple_native_postops_enabled after set false");
        printf("[PASS] ple_set_native_bf16 / ple_set_native_postops / ple_native_postops_enabled\n");
        ++tests_passed; ++tests_total;
    }

    // ---- PLE: ple_history_advance (must use full HCD=10240 channels) ----
    {
        const int nhist = 9, hcd = 10240;
        const size_t histsz = (size_t)nhist * hcd * sizeof(float);
        const size_t newsz = (size_t)hcd * sizeof(float);
        float *d_hist, *d_new;
        CHECK_CUDA(cudaMalloc(&d_hist, histsz));
        CHECK_CUDA(cudaMalloc(&d_new, newsz));
        // Initialize: hist[r + 9*c] = 100*c + r for channel c, row r
        float* h_hist = (float*)malloc(histsz);
        float* h_new = (float*)malloc(newsz);
        for (int c = 0; c < hcd; ++c) {
            for (int r = 0; r < nhist; ++r)
                h_hist[r + nhist * c] = (float)(100 * c + r);
            h_new[c] = (float)(50000 + c);
        }
        CHECK_CUDA(cudaMemcpy(d_hist, h_hist, histsz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_new, h_new, newsz, cudaMemcpyHostToDevice));
        ASSERT_TRUE(baloon::kern::ple_history_advance(d_hist, d_new, 0) == cudaSuccess, "ple_history_advance launch");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_hist, d_hist, histsz, cudaMemcpyDeviceToHost));
        // Channel 0: old=[0,1,..,8] → new=[1,2,..,8,50000]; check row 0 and row 8
        ASSERT_TRUE(fabsf(h_hist[0 + 9*0] - 1.0f) < 0.01f, "history_advance shift c0 r0");
        ASSERT_TRUE(fabsf(h_hist[8 + 9*0] - 50000.0f) < 0.01f, "history_advance append c0 r8");
        // Channel 1: last row should be 50001
        ASSERT_TRUE(fabsf(h_hist[8 + 9*1] - 50001.0f) < 0.01f, "history_advance append c1 r8");
        printf("[PASS] ple_history_advance\n");
        free(h_hist); free(h_new);
        cudaFree(d_hist); cudaFree(d_new);
    }

    printf("\n=== %d / %d tests passed ===\n", tests_passed, tests_total);
    return (tests_passed == tests_total) ? 0 : 1;
}

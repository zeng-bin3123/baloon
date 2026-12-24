// test_u855f_gpu.cu — unit u855ff13cb9 GPU smoke test.
// Verifies computed outputs of shared_expert and moe_combine against CPU reference,
// so stubs replacing kernel bodies with early returns will produce wrong answers.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "baloon/qsa_cache_step.hpp"
#include "baloon/qsa_step_kernels.hpp"
#include "baloon/port_kernels_ref.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/shared_expert_layout.hpp"
#include "baloon/f16_bits.hpp"

static int ok = 0, fail = 0;
#define CHK(c, m) do { if (c) { ++ok; } else { ++fail; fprintf(stderr,"FAIL: %s\n",m); } } while(0)
#define CUDA_CHK(e, m) CHK((e) == cudaSuccess, m)

// CPU helpers matching the GPU kernel arithmetic.
static float bf16_to_f(uint16_t b) { return baloon::f16bits::bf16_bits_to_f32(b); }
static uint16_t f32_to_f16(float f) { return baloon::f16bits::f16_from_f32(f); }
static float f16_to_f32(uint16_t h) { return baloon::f16bits::f32_from_f16(h); }
static float silu_f(float x) { return x / (1.0f + expf(-x)); }
static float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// § header-only definitions
static void test_headers() {
    auto s = baloon::qsa_cs::qsa_real_shapes();
    CHK(s.n_head == 24, "n_head=24");
    CHK(s.n_head_kv == 2, "n_head_kv=2");
    CHK(s.head_dim == 256, "head_dim=256");
    CHK(baloon::qsa_cs::kTopkMaxCells == 32768, "kTopkMaxCells");
    CHK(baloon::qsa_cs::qsa_step_bytes() == 16, "step_bytes=16");
    CHK(baloon::qsa_cs::qsa_selection_width(100, 2048, 4) == 100, "sel identity");
    CHK(baloon::qsa_cs::qsa_selection_width(3000, 2048, 4) == 2051, "sel saturate");
    auto st = baloon::qsa_cs::step_fill_host(7);
    CHK(st.pos==7 && st.n_kv==8 && st.n_bid==2 && st.width==8, "step_fill pos=7");
    auto b = baloon::qsa_cs::indexer_buffers(32768);
    CHK(b.rows == 8193, "indexer rows");
    baloon::refk::Codebook cb; CHK(cb.bits==2, "Codebook bits=2");
    CHK((int)baloon::refk::SForm::S2==2, "SForm S2");
    CHK(baloon::shared_expert::kMaxTokens==8, "kMaxTokens");
}

// § moe_combine: check computed output against CPU reference
// — moe_combine_kernel stub gives y=0, real kernel gives y≈1.9
static void test_moe_combine() {
    const int N = 128, K = 2;
    float h_parts[K*N], h_w[K], h_sh[N];
    for (int i = 0; i < N; ++i) { h_parts[i]=1.0f; h_parts[N+i]=2.0f; h_sh[i]=0.5f; }
    h_w[0]=0.6f; h_w[1]=0.4f;
    // CPU reference: y[i] = 0.6*1 + 0.4*2 + 0.5 = 1.9
    float y_ref = 0.6f*1.0f + 0.4f*2.0f + 0.5f;

    float *dp, *dw, *ds, *dy;
    CUDA_CHK(cudaMalloc(&dp, K*N*sizeof(float)), "moe parts malloc");
    CUDA_CHK(cudaMalloc(&dw, K*sizeof(float)),   "moe w malloc");
    CUDA_CHK(cudaMalloc(&ds, N*sizeof(float)),    "moe shared malloc");
    CUDA_CHK(cudaMalloc(&dy, N*sizeof(float)),    "moe y malloc");
    cudaMemcpy(dp, h_parts, K*N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_w,     K*sizeof(float),   cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_sh,    N*sizeof(float),   cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, N*sizeof(float));
    // launches moe_combine_kernel
    CUDA_CHK(baloon::kg::moe_combine(dp, dw, ds, dy, N, K, 1, 0), "moe_combine");
    CUDA_CHK(cudaDeviceSynchronize(), "moe sync");
    float h_y[N]; cudaMemcpy(h_y, dy, N*sizeof(float), cudaMemcpyDeviceToHost);
    bool match = true;
    for (int i = 0; i < N; ++i) if (fabsf(h_y[i] - y_ref) > 0.01f) { match=false; break; }
    CHK(match, "moe_combine output matches ref 1.9");
    cudaFree(dp); cudaFree(dw); cudaFree(ds); cudaFree(dy);
}

// § shared_expert: check output against CPU reference
// swiglu_kernel stub leaves gt=gate_gemv output (not silu'd), gives wrong result
// scale_rows_kernel stub leaves out unscaled by g, gives wrong result
// scalar_gate_kernel stub leaves g=0, scale_rows_kernel then gives out=0
static void test_shared_expert_result() {
    const int E = 32, FF = 32;
    // Weights: gate_w[0,0]=bf16(2.0), up_w[0,0]=bf16(1.0), down_w[0,0]=bf16(1.0), all others 0
    // gate_scalar_w = all 0  →  g = sigmoid(0) = 0.5
    uint16_t h_gw[FF*E], h_uw[FF*E], h_dw[E*FF], h_gsw[E];
    memset(h_gw, 0, sizeof(h_gw)); memset(h_uw, 0, sizeof(h_uw));
    memset(h_dw, 0, sizeof(h_dw)); memset(h_gsw, 0, sizeof(h_gsw));
    h_gw[0] = 0x4000u;  // bf16(2.0)
    h_uw[0] = 0x3F80u;  // bf16(1.0)
    h_dw[0] = 0x42C8u;  // bf16(100.0) — amplifies f16 rounding error ×100
    // Input x[0]=1, rest 0
    float h_x[E]; memset(h_x, 0, sizeof(h_x)); h_x[0] = 1.0f;

    // GPU alloc
    size_t sb = baloon::kg::shared_expert_scratch_bytes(1, E, FF);
    CHK(sb > 0, "scratch > 0");
    float *dx, *dout; uint16_t *dgw, *duw, *ddw, *dgsw; void *dscr;
    CUDA_CHK(cudaMalloc(&dx,   E*sizeof(float)),           "se x malloc");
    CUDA_CHK(cudaMalloc(&dout, E*sizeof(float)),           "se out malloc");
    CUDA_CHK(cudaMalloc(&dscr, sb),                        "se scr malloc");
    CUDA_CHK(cudaMalloc(&dgw,  FF*E*sizeof(uint16_t)),     "se gw malloc");
    CUDA_CHK(cudaMalloc(&duw,  FF*E*sizeof(uint16_t)),     "se uw malloc");
    CUDA_CHK(cudaMalloc(&ddw,  E*FF*sizeof(uint16_t)),     "se dw malloc");
    CUDA_CHK(cudaMalloc(&dgsw, E*sizeof(uint16_t)),        "se gsw malloc");
    cudaMemcpy(dx,   h_x,   E*sizeof(float),       cudaMemcpyHostToDevice);
    cudaMemcpy(dgw,  h_gw,  FF*E*sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(duw,  h_uw,  FF*E*sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ddw,  h_dw,  E*FF*sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dgsw, h_gsw, E*sizeof(uint16_t),    cudaMemcpyHostToDevice);
    cudaMemset(dout, 0, E*sizeof(float));
    cudaMemset(dscr, 0, sb);

    // launches swiglu_kernel, to_f16_kernel, scalar_gate_kernel, scale_rows_kernel
    CUDA_CHK(baloon::kg::shared_expert(dx, E, FF, dgw, duw, ddw, dgsw, dout, dscr, sb, 0),
             "shared_expert launch");
    CUDA_CHK(cudaDeviceSynchronize(), "se sync");
    float h_out[E]; cudaMemcpy(h_out, dout, E*sizeof(float), cudaMemcpyDeviceToHost);

    // CPU reference
    // gt[0] = bf16(2.0)*x[0] = 2.0 ;  up[0] = bf16(1.0)*x[0] = 1.0
    float gt0 = bf16_to_f(0x4000u) * h_x[0]; // 2.0
    float up0 = bf16_to_f(0x3F80u) * h_x[0]; // 1.0
    // swiglu + f16 roundtrip
    float h0_exact = silu_f(gt0) * up0;
    float h0_ref   = f16_to_f32(f32_to_f16(h0_exact));
    // down projection: out[0] = bf16(100.0) * h0_ref
    // bf16(100.0) = 0x42C8 = exactly 100.0 (1.5625 * 2^6)
    float down_w0 = bf16_to_f(0x42C8u);  // 100.0 exactly
    float out0_raw = down_w0 * h0_ref;
    // scalar gate: g = sigmoid(0) = 0.5
    float g = sigmoid_f(0.0f);
    float out0_expected = out0_raw * g;  // ≈ 88.086 with f16 roundtrip

    // Without to_f16_kernel: h0 stays in f32 (not f16-rounded)
    // f16 error on silu(2.0) ≈ 0.000125 → ×100 × 0.5 = 0.00625 absolute shift
    // Tolerance 0.003 < 0.006 catches stub but accepts real kernel.
    CHK(out0_expected > 80.0f, "ref out[0] > 80 (sanity: ≈88.09)");
    CHK(fabsf(h_out[0] - out0_expected) < 0.003f, "shared_expert out[0] matches f16-rounded ref");
    // Other elements should be ~0 (threshold relative to signal ≈88)
    bool rest_zero = true;
    for (int i = 1; i < E; ++i) if (fabsf(h_out[i]) > 1.0f) { rest_zero=false; break; }
    CHK(rest_zero, "shared_expert out[1..] ≈ 0");

    cudaFree(dx); cudaFree(dout); cudaFree(dscr);
    cudaFree(dgw); cudaFree(duw); cudaFree(ddw); cudaFree(dgsw);
}

int main() {
    printf("== u855ff13cb9 GPU smoke test ==\n");
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt == 0) {
        fprintf(stderr,"FAIL: no GPU\n"); return 1;
    }
    cudaSetDevice(0);
    test_headers();
    test_moe_combine();
    test_shared_expert_result();
    printf("passed %d / %d\n", ok, ok+fail);
    return fail > 0 ? 1 : 0;
}

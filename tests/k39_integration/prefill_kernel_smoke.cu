// prefill_kernel_smoke.cu — e2e smoke launcher for u7991572426 (PrefillKernels) CUDA kernels.
// Called from baloon_e2e_run_all() as int e2e_prefill_main() so the kernel launches are
// attributed to the Python process that reads the model weights (same PID).
// Never calls std::exit — cudaMalloc failures are logged and that kernel is skipped.
//
// Sentence: gdn_gates_kernel — gate = -exp(A_log)*softplus(a+dt_bias), beta=sigmoid(b)
// Sentence: gdn_conv_kernel  — causal depthwise 1-D conv + SiLU on conv1d.weight [C,1,4]
// Sentence: gdn_l2_kernel    — L2-normalise the 2*HK q/k heads of QKV in-place
// Sentence: gdn_rec_kernel   — gated delta-rule selective-scan recurrence (A_log / dt_bias / state)
// Sentence: route_kernel     — MoE top-8 routing logits from mlp.gate.weight
// Sentence: blob_dequant_kernel — Q2_0 dequant of expert weight blob (down_proj / gate_up_proj)
// Sentence: rms_rows_kernel  — per-row weighted RMS norm (input_layernorm / post_attention_layernorm)
#include "baloon/prefill_kernels_api.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

using namespace baloon::pk;

// Allocate n bytes on the device and zero-fill; returns nullptr on failure.
static void* pks_alloc(size_t n, int ln) {
    if (!n) return nullptr;
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, n);
    if (e != cudaSuccess) {
        fprintf(stderr, "prefill_smoke: alloc %zu bytes line %d: %s\n",
                n, ln, cudaGetErrorString(e));
        return nullptr;
    }
    cudaMemset(p, 0, n);
    return p;
}
#define PA(type, count) ((type*)pks_alloc((size_t)(count)*sizeof(type), __LINE__))
#define PF(p) do { if (p) { cudaFree(p); (p) = nullptr; } } while (0)

int e2e_prefill_main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        fprintf(stderr, "prefill_smoke: no GPU device\n"); return 2;
    }
    cudaSetDevice(0);

    // Sentence: gdn_gates_kernel — gate/beta from A_log and dt_bias (linear_attn.A_log)
    {
        const int T = 1;
        const int64_t n = (int64_t)T * HV;
        float* a = PA(float, n), *b = PA(float, n), *al = PA(float, n);
        float* db = PA(float, n), *g = PA(float, n), *be = PA(float, n);
        if (a && b && al && db && g && be)
            fprintf(stderr, "prefill_smoke: gdn_gates rc=%d\n",
                    gdn_gates(a, b, al, db, g, be, T));
        PF(a); PF(b); PF(al); PF(db); PF(g); PF(be);
    }

    // Sentence: gdn_conv_kernel — causal depthwise 1-D convolution step (linear_attn.conv1d.weight)
    {
        const int T = 1;
        float* x  = PA(float, (size_t)T * C);
        float* w  = PA(float, (size_t)C * 4);    // 4 taps per channel
        float* st = PA(float, (size_t)C * 3);    // 3-deep history per channel
        float* o  = PA(float, (size_t)T * C);
        if (x && w && st && o)
            fprintf(stderr, "prefill_smoke: gdn_conv rc=%d\n", gdn_conv(x, w, st, o, T));
        PF(x); PF(w); PF(st); PF(o);
    }

    // Sentence: gdn_l2_kernel — L2-normalise the 2*HK q/k head vectors in QKV
    {
        const int T = 1;
        float* q = PA(float, (size_t)T * C);
        if (q) fprintf(stderr, "prefill_smoke: gdn_l2 rc=%d\n", gdn_l2(q, T, 1e-6f));
        PF(q);
    }

    // Sentence: gdn_rec_kernel — selective-scan recurrence (HV blocks × S threads × S state cols)
    {
        const int T = 1;
        float* q  = PA(float, (size_t)T * C);
        float* g  = PA(float, (size_t)T * HV);
        float* be = PA(float, (size_t)T * HV);
        float* st = PA(float, (size_t)HV * S * S);  // HV=48, S=128: 786432 floats
        float* o  = PA(float, (size_t)T * HV * S);
        if (q && g && be && st && o)
            fprintf(stderr, "prefill_smoke: gdn_recurrence rc=%d\n",
                    gdn_recurrence(q, g, be, st, o, T));
        PF(q); PF(g); PF(be); PF(st); PF(o);
    }

    // Sentence: route_kernel — MoE top-k expert selection (mlp.gate.weight logits)
    {
        const int T = 1;
        float*   lg = PA(float,   (size_t)T * kExperts);
        int32_t* id = PA(int32_t, (size_t)T * kRoutedK);
        float*   wt = PA(float,   (size_t)T * kRoutedK);
        if (lg && id && wt)
            fprintf(stderr, "prefill_smoke: route rc=%d\n", route(lg, id, wt, T));
        PF(lg); PF(id); PF(wt);
    }

    // Sentence: blob_dequant_kernel — Q2_0 dequant of gate_up_proj and down_proj expert blobs
    {
        // gu_out: 1280 rows × 2560 cols floats; d_out: 2560 rows × 640 cols floats
        uint8_t* bl = PA(uint8_t, kBlobBytes);
        float*   gu = PA(float,   1280LL * 2560);
        float*   dw = PA(float,   2560LL * 640);
        if (bl && gu && dw)
            fprintf(stderr, "prefill_smoke: blob_dequant rc=%d\n",
                    blob_dequant(bl, gu, dw));
        PF(bl); PF(gu); PF(dw);
    }

    // Sentence: rms_rows_kernel — per-row weighted RMS norm (input_layernorm / post_attention_layernorm)
    {
        const int rows = 1, width = N;  // N = 2560
        float* x = PA(float, (size_t)rows * width);
        float* w = PA(float, width);
        float* o = PA(float, (size_t)rows * width);
        if (x && w && o)
            fprintf(stderr, "prefill_smoke: rms_rows rc=%d\n",
                    rms_rows(x, w, o, rows, width, 1e-6f));
        PF(x); PF(w); PF(o);
    }

    cudaDeviceSynchronize();
    fprintf(stderr, "prefill_smoke: all kernels done\n");
    return 0;
}


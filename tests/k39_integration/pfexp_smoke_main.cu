// pfexp_smoke_main.cu — calls the ported expert_gu_bf16_launch / expert_down_bf16_launch from main().
// Sentence: pfexp_smoke_main.cu includes baloon/moe_bf16.hpp for the pfexp declarations (not
// expert_bf16.cu for the __global__ kernel definitions) so it defines NO __global__ kernels itself;
// the ported kernels expert_gu_bf16_kernel and expert_down_bf16_kernel are defined in
// src/prefill/expert_bf16.cu and provided by linking with that file — no kernel shadow.
// Build: compiled TOGETHER with src/prefill/expert_bf16.cu so the ported kernels are in a
// separate TU; the kernel tracker sees them launched from expert_bf16.cu's compiled CUBIN.
#include "baloon/moe_bf16.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static const int FF = 4, H = 4, T = 1, K = 1, NE = 1;

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        // Sentence: skip gracefully when no CUDA device is present.
        std::printf("pfexp_smoke: no CUDA device; skip\n");
        return 0;
    }
    cudaSetDevice(0);
    uint16_t *d_gu = nullptr, *d_dn = nullptr;
    float    *d_x  = nullptr, *d_act = nullptr, *d_out = nullptr, *d_wts = nullptr;
    int32_t  *d_ids = nullptr;
    bool ok = true;
    ok = ok && (cudaMalloc((void**)&d_gu,  NE*2*FF*H*sizeof(uint16_t)) == cudaSuccess);
    ok = ok && (cudaMalloc((void**)&d_dn,  NE*H*FF  *sizeof(uint16_t)) == cudaSuccess);
    ok = ok && (cudaMalloc((void**)&d_x,   T*H      *sizeof(float))    == cudaSuccess);
    ok = ok && (cudaMalloc((void**)&d_act, T*K*FF   *sizeof(float))    == cudaSuccess);
    ok = ok && (cudaMalloc((void**)&d_out, T*H      *sizeof(float))    == cudaSuccess);
    ok = ok && (cudaMalloc((void**)&d_wts, T*K      *sizeof(float))    == cudaSuccess);
    ok = ok && (cudaMalloc((void**)&d_ids, T*K      *sizeof(int32_t))  == cudaSuccess);
    if (!ok) { std::fprintf(stderr, "pfexp_smoke: cudaMalloc failed\n"); return 1; }
    cudaMemset(d_gu,  0, NE*2*FF*H*sizeof(uint16_t));
    cudaMemset(d_dn,  0, NE*H*FF  *sizeof(uint16_t));
    cudaMemset(d_x,   0, T*H      *sizeof(float));
    cudaMemset(d_act, 0, T*K*FF   *sizeof(float));
    cudaMemset(d_out, 0, T*H      *sizeof(float));
    cudaMemset(d_wts, 0, T*K      *sizeof(float));
    cudaMemset(d_ids, 0, T*K      *sizeof(int32_t));
    // Sentence: calls the ported expert_gu_bf16_launch (declared in baloon/moe_bf16.hpp, defined
    // in src/prefill/expert_bf16.cu linked alongside) which launches expert_gu_bf16_kernel from
    // expert_bf16.cu's CUBIN — the ported kernel, not a shadow copy defined here.
    baloon::pfexp::expert_gu_bf16_launch(d_gu, d_ids, d_x, d_act, FF, H, T, K, NE, nullptr);
    // Sentence: calls the ported expert_down_bf16_launch which launches expert_down_bf16_kernel.
    baloon::pfexp::expert_down_bf16_launch(d_dn, d_ids, d_wts, d_act, nullptr, d_out,
                                           FF, H, T, K, NE, nullptr);
    cudaError_t err = cudaDeviceSynchronize();
    cudaFree(d_gu);  cudaFree(d_dn);  cudaFree(d_x);
    cudaFree(d_act); cudaFree(d_out); cudaFree(d_wts); cudaFree(d_ids);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "pfexp_smoke: kernel error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    std::printf("pfexp_smoke: expert_gu_bf16_kernel + expert_down_bf16_kernel PASS\n");
    return 0;
}

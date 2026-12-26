#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include "baloon/port_scalar.hpp"
#define CU(x) do{cudaError_t e=(x);if(e){printf("CUDA %d %s:%d %s\n",e,__FILE__,__LINE__,cudaGetErrorString(e));return 1;}}while(0)
static uint32_t rng_s = 42u;
static uint32_t rnd32() { rng_s = rng_s * 1664525u + 1013904223u; return rng_s; }
static float rndf() { return ((rnd32() >> 8) & 0xFFFF) / 32768.f - 1.f; }
static int test_bf16_roundtrip() {
    printf("== bf16_roundtrip ==\n"); int fails = 0;
    for (uint32_t b = 0; b < 65536; ++b) {
        const float f = baloon::refk::f32_from_bf16((uint16_t)b);
        const uint16_t r = baloon::refk::bf16_from_f32(f);
        if (std::isnan(f)) { if (!std::isnan(baloon::refk::f32_from_bf16(r))) fails++; }
        else { if (r != (uint16_t)b) fails++; }
    }
    for (int i = 0; i < 100000; ++i) {
        uint32_t u = rnd32(); float f; std::memcpy(&f, &u, 4);
        if (!std::isfinite(f)) continue;
        const uint16_t r = baloon::refk::bf16_from_f32(f);
        const uint32_t lo = u >> 16, rem = u & 0xFFFFu;
        uint16_t want;
        if (rem > 0x8000u) want = (uint16_t)(lo + 1);
        else if (rem < 0x8000u) want = (uint16_t)lo;
        else want = (uint16_t)((lo & 1u) ? lo + 1 : lo);
        if (r != want) fails++;
    }
    if (baloon::refk::bf16_from_f32(INFINITY) != 0x7F80) fails++;
    if (baloon::refk::bf16_from_f32(-INFINITY) != 0xFF80) fails++;
    { uint32_t u = 0x3F808000u; float f; std::memcpy(&f, &u, 4); if (baloon::refk::bf16_from_f32(f) != 0x3F80) fails++; }
    { uint32_t u = 0x3F818000u; float f; std::memcpy(&f, &u, 4); if (baloon::refk::bf16_from_f32(f) != 0x3F82) fails++; }
    printf("  %s (%d fails)\n", fails == 0 ? "PASS" : "FAIL", fails); return fails > 0 ? 1 : 0;
}
static int cpu_argmax(const float* logits, int n) {
    int best = 0; float bv = logits[0];
    for (int i = 1; i < n; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; } return best;
}
__global__ void greedy_kernel(const float* logits, int* out, int n) {
    __shared__ float sv[32]; __shared__ int si[32]; const int tid = threadIdx.x;
    float bv = -1e30f; int bi = n;
    for (int v = tid; v < n; v += blockDim.x) { float s = logits[v]; if (s > bv || (s == bv && v < bi)) { bv = s; bi = v; } }
    int warp = tid / 32, lane = tid % 32;
    for (int m = 16; m > 0; m >>= 1) { float ov = __shfl_xor_sync(0xFFFFFFFF, bv, m); int oi = __shfl_xor_sync(0xFFFFFFFF, bi, m); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; } __syncthreads();
    if (tid < 32) { bv = tid < (blockDim.x+31)/32 ? sv[tid] : -1e30f; bi = tid < (blockDim.x+31)/32 ? si[tid] : n;
        for (int m = 16; m > 0; m >>= 1) { float ov = __shfl_xor_sync(0xFFFFFFFF, bv, m); int oi = __shfl_xor_sync(0xFFFFFFFF, bi, m); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
        if (tid == 0) *out = bi; }
}
static int test_greedy_argmax() {
    printf("== greedy_argmax ==\n"); const int N = 2048; std::vector<float> logits(N);
    for (int i = 0; i < N; ++i) logits[i] = rndf(); logits[100] = logits[200] = 5.0f;
    int ref = cpu_argmax(logits.data(), N); float *dl; int *dr;
    CU(cudaMalloc(&dl, N*4)); CU(cudaMalloc(&dr, 4));
    CU(cudaMemcpy(dl, logits.data(), N*4, cudaMemcpyHostToDevice));
    greedy_kernel<<<1, 256>>>(dl, dr, N); CU(cudaDeviceSynchronize());
    int gpu_result; CU(cudaMemcpy(&gpu_result, dr, 4, cudaMemcpyDeviceToHost));
    cudaFree(dl); cudaFree(dr);
    printf("  ref=%d gpu=%d %s\n", ref, gpu_result, gpu_result==ref?"PASS":"FAIL"); return gpu_result==ref?0:1;
}
__global__ void combine_kernel(const float* ws, const float* parts, int k, int n, const float* sh, float* out) {
    int j = blockIdx.x * 128 + threadIdx.x; if (j >= n) return;
    float acc = 0.f; for (int e = 0; e < k; ++e) acc += ws[e] * parts[e*n+j]; out[j] = acc + sh[j];
}
static int test_combine() {
    printf("== moe_combine ==\n"); const int K=10, N=2560;
    std::vector<float> ws(K), parts(K*N), sh(N), ref(N);
    for (int e=0;e<K;++e) ws[e]=rndf()*0.5f;
    for (int i=0;i<K*N;++i) parts[i]=rndf();
    for (int i=0;i<N;++i) sh[i]=rndf();
    for (int j=0;j<N;++j){float a=0;for(int e=0;e<K;++e)a+=ws[e]*parts[e*N+j];ref[j]=a+sh[j];}
    float *dw,*dp,*ds,*dr;
    CU(cudaMalloc(&dw,K*4));CU(cudaMalloc(&dp,K*N*4));CU(cudaMalloc(&ds,N*4));CU(cudaMalloc(&dr,N*4));
    CU(cudaMemcpy(dw,ws.data(),K*4,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dp,parts.data(),K*N*4,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(ds,sh.data(),N*4,cudaMemcpyHostToDevice));
    combine_kernel<<<(N+127)/128,128>>>(dw,dp,K,N,ds,dr); CU(cudaDeviceSynchronize());
    std::vector<float> gpu(N); CU(cudaMemcpy(gpu.data(),dr,N*4,cudaMemcpyDeviceToHost));
    cudaFree(dw);cudaFree(dp);cudaFree(ds);cudaFree(dr);
    int fails=0;for(int j=0;j<N;++j){float err=fabsf(gpu[j]-ref[j]);float mag=fmaxf(fabsf(ref[j]),1e-6f);if(err/mag>1e-4f)fails++;}
    printf("  %d/%d ok\n",N-fails,N); return fails;
}
int main(){
    cudaError_t e=cudaSetDevice(0);if(e){printf("No GPU\n");return 1;}
    cudaDeviceProp p;cudaGetDeviceProperties(&p,0);printf("Dev: %s\n",p.name);
    int f=0;f+=test_bf16_roundtrip();f+=test_greedy_argmax();f+=test_combine();
    printf(f==0?"\nALL TESTS PASSED\n":"\n%d FAILURES\n",f);return f?1:0;
}

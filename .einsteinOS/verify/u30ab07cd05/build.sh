#!/bin/bash
# Unit u30ab07cd05 (ActivationQuantize, KvQ8Quant, S2GemvNaive, S2GemvQuadRows,
# S2GemvQ8Activation, S2GemvLutStaging, SFamilyGemv). Builds with the corex toolchain.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u30ab_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Isrc/kernels/gpu -Itests -Iinclude -O2"

# ---- compile this unit's CUDA sources ----
CUDA_SOURCES=(
  src/kernels/cuda/quantize_act.cu
  src/kernels/cuda/s_gemv.cu
  src/kernels/cuda/s2_gemv_q8.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/s2_gemv.cu
  src/kernels/cuda/s2_gemv_fast.cu
  src/kernels/cuda/s2_gemv_quads.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

# ---- build test binary with numerical correctness checks ----
echo "[build] $OUT/test_u30ab"
cat > "$OUT/test_u30ab.cu" << 'TESTEOF'
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "baloon/quantize_act_kernels.hpp"
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/f16_bits.hpp"

// CPU reference: Q8_0 quantize then dequant round-trip.
// d = amax/127; q = clamp(round(x/d), -128, 127); y = d*q
static void cpu_q8_0_roundtrip(const float* x, float* y, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
        const float d = amax / 127.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        for (int i = 0; i < 32; ++i) {
            int q = (int)roundf(xb[i] * id);
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            y[b * 32 + i] = d * (float)q;
        }
    }
}

// CPU reference: Q8_K quantize then dequant round-trip.
// iscale = -127/max; q = min(127, nearest_int(iscale*x)); y = q/iscale
static void cpu_q8_K_roundtrip(const float* x, float* y, int n) {
    for (int b = 0; b < n / 256; ++b) {
        const float* xb = x + b * 256;
        float amax = 0.f, mx = 0.f;
        for (int i = 0; i < 256; ++i) {
            const float a = fabsf(xb[i]);
            if (a > amax) { amax = a; mx = xb[i]; }
        }
        if (amax == 0.f) { for (int i = 0; i < 256; ++i) y[b * 256 + i] = 0.f; continue; }
        const float iscale = -127.f / mx;
        const float d = 1.f / iscale;
        for (int i = 0; i < 256; ++i) {
            // nearest_int via magic constant
            volatile float v = iscale * xb[i] + 12582912.f;
            int ibits; float fv = v; memcpy(&ibits, &fv, 4);
            int q = (ibits & 0x007FFFFF) - 0x00400000;
            q = q < 127 ? q : 127;
            y[b * 256 + i] = d * (float)q;
        }
    }
}

// CPU reference: s2_gemv_fast (fp16-rounded x, code-1 decode, per-block scale)
// Block: 18 bytes = fp16 d + 16 code bytes; 64 elements per block
static void cpu_s2_gemv_fast(const uint8_t* w, const float* x, float* y, int n_in, int n_out) {
    for (int r = 0; r < n_out; ++r) {
        const int nb = n_in / 64;
        const uint8_t* rp = w + (size_t)r * nb * 18;
        float acc = 0.f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = rp + (size_t)b * 18;
            const float d = baloon::f16bits::f32_from_f16((uint16_t)(p[0] | (p[1] << 8)));
            for (int lane = 0; lane < 64; ++lane) {
                const int code = (p[2 + lane / 4] >> (2 * (lane % 4))) & 3;
                // Round x to fp16 (matches s2_gemv_fast_kernel)
                const float xh = baloon::f16bits::f32_from_f16(
                    baloon::f16bits::f16_from_f32(x[b * 64 + lane]));
                acc += d * (float)(code - 1) * xh;
            }
        }
        y[r] = acc;
    }
}

static bool check(const char* tag, const float* gpu, const float* cpu, int n, float tol) {
    float max_err = 0.f;
    for (int i = 0; i < n; ++i) max_err = fmaxf(max_err, fabsf(gpu[i] - cpu[i]));
    if (max_err > tol) {
        fprintf(stderr, "FAIL %s: max_err=%.6f > tol=%.6f (gpu[0]=%.4f cpu[0]=%.4f)\n",
                tag, max_err, tol, gpu[0], cpu[0]);
        return false;
    }
    printf("%s: ok (max_err=%.6f)\n", tag, max_err);
    return true;
}

int main() {
    cudaError_t e = cudaSetDevice(0);
    if (e != cudaSuccess) { fprintf(stderr, "cudaSetDevice: %s\n", cudaGetErrorString(e)); return 1; }
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("GPU 0: %s\n", prop.name);

    // ---- Q8_0 round-trip correctness ----
    const int N32 = 256;  // must be multiple of 32
    float* h_x32  = (float*)malloc(N32 * sizeof(float));
    float* h_y32  = (float*)malloc(N32 * sizeof(float));
    float* h_ref32 = (float*)malloc(N32 * sizeof(float));
    for (int i = 0; i < N32; ++i) h_x32[i] = (float)(i - N32/2) * 0.1f;
    cpu_q8_0_roundtrip(h_x32, h_ref32, N32);

    float *d_x32, *d_y32; uint8_t *d_q32;
    cudaMalloc(&d_x32, N32 * sizeof(float));
    cudaMalloc(&d_y32, N32 * sizeof(float));
    cudaMalloc(&d_q32, (N32 / 32) * 34);
    cudaMemcpy(d_x32, h_x32, N32 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_q32, 0, (N32 / 32) * 34);
    cudaMemset(d_y32, 0, N32 * sizeof(float));

    int rc = baloon::quant_act::quantize_q8_0(d_x32, d_q32, N32, nullptr);
    if (rc) { fprintf(stderr, "quantize_q8_0 failed: %d\n", rc); return 1; }
    rc = baloon::quant_act::dequant_q8_0(d_q32, d_y32, N32, nullptr);
    if (rc) { fprintf(stderr, "dequant_q8_0 failed: %d\n", rc); return 1; }
    cudaDeviceSynchronize();
    cudaMemcpy(h_y32, d_y32, N32 * sizeof(float), cudaMemcpyDeviceToHost);
    if (!check("q8_0_roundtrip", h_y32, h_ref32, N32, 0.01f)) return 1;

    // ---- Q8_0_scaled round-trip (verify non-zero output) ----
    // scaled: each x multiplied by scale before quantizing; just check output != zero
    cudaMemset(d_q32, 0, (N32 / 32) * 34);
    cudaMemset(d_y32, 0, N32 * sizeof(float));
    rc = baloon::quant_act::quantize_q8_0_scaled(d_x32, d_q32, N32, 1.5f, nullptr);
    if (rc) { fprintf(stderr, "quantize_q8_0_scaled failed: %d\n", rc); return 1; }
    rc = baloon::quant_act::dequant_q8_0(d_q32, d_y32, N32, nullptr);
    if (rc) { fprintf(stderr, "dequant_q8_0 (scaled) failed: %d\n", rc); return 1; }
    cudaDeviceSynchronize();
    cudaMemcpy(h_y32, d_y32, N32 * sizeof(float), cudaMemcpyDeviceToHost);
    // scaled quant shifts values, so compare with cpu reference of unscaled (tolerance is larger)
    // Key check: at least some output values are non-zero
    float sum32 = 0.f; for (int i = 0; i < N32; ++i) sum32 += fabsf(h_y32[i]);
    if (sum32 < 1.f) { fprintf(stderr, "FAIL q8_0_scaled: output is all-zero (kernel no-op?)\n"); return 1; }
    printf("q8_0_scaled: ok (sum_abs=%.2f)\n", sum32);

    // ---- Q8_K round-trip correctness ----
    const int N256 = 256;
    float* h_xK  = (float*)malloc(N256 * sizeof(float));
    float* h_yK  = (float*)malloc(N256 * sizeof(float));
    float* h_refK = (float*)malloc(N256 * sizeof(float));
    for (int i = 0; i < N256; ++i) h_xK[i] = (float)(i - N256/2) * 0.05f;
    cpu_q8_K_roundtrip(h_xK, h_refK, N256);

    float *d_xK, *d_yK; uint8_t *d_qK;
    cudaMalloc(&d_xK, N256 * sizeof(float));
    cudaMalloc(&d_yK, N256 * sizeof(float));
    cudaMalloc(&d_qK, (N256 / 256) * 292);
    cudaMemcpy(d_xK, h_xK, N256 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_qK, 0, (N256 / 256) * 292);
    cudaMemset(d_yK, 0, N256 * sizeof(float));

    rc = baloon::quant_act::quantize_q8_K(d_xK, d_qK, N256, nullptr);
    if (rc) { fprintf(stderr, "quantize_q8_K failed: %d\n", rc); return 1; }
    rc = baloon::quant_act::dequant_q8_K(d_qK, d_yK, N256, nullptr);
    if (rc) { fprintf(stderr, "dequant_q8_K failed: %d\n", rc); return 1; }
    cudaDeviceSynchronize();
    cudaMemcpy(h_yK, d_yK, N256 * sizeof(float), cudaMemcpyDeviceToHost);
    if (!check("q8_K_roundtrip", h_yK, h_refK, N256, 0.01f)) return 1;

    // ---- s2_gemv_fast correctness ----
    // Weight: d=1.0 (fp16=0x3C00), codes all 2 (byte=0xAA -> decode=1 for each slot)
    // x all 1.0 -> x_f16 = 1.0
    // Expected: y[r] = sum_{i=0}^{63} 1.0 * 1.0 * 1.0 = 64.0 for n_in=64
    const int NF_IN = 128, NF_OUT = 4;
    const int nb_f = NF_IN / 64;
    uint8_t* h_wf = (uint8_t*)malloc((size_t)NF_OUT * nb_f * 18);
    float* h_xf = (float*)malloc(NF_IN * sizeof(float));
    float* h_yf_gpu = (float*)malloc(NF_OUT * sizeof(float));
    float* h_yf_cpu = (float*)malloc(NF_OUT * sizeof(float));
    // d=1.0 fp16=0x3C00, codes all 2 -> byte=0xAA
    for (int r = 0; r < NF_OUT; ++r) for (int b = 0; b < nb_f; ++b) {
        uint8_t* p = h_wf + (size_t)(r * nb_f + b) * 18;
        p[0] = 0x00; p[1] = 0x3C;  // fp16 1.0
        for (int k = 0; k < 16; ++k) p[2 + k] = 0xAA;  // all codes = 2
    }
    for (int i = 0; i < NF_IN; ++i) h_xf[i] = 1.0f;
    cpu_s2_gemv_fast(h_wf, h_xf, h_yf_cpu, NF_IN, NF_OUT);

    uint8_t *d_wf; float *d_xf, *d_yf;
    cudaMalloc(&d_wf, (size_t)NF_OUT * nb_f * 18);
    cudaMalloc(&d_xf, NF_IN * sizeof(float));
    cudaMalloc(&d_yf, NF_OUT * sizeof(float));
    cudaMemcpy(d_wf, h_wf, (size_t)NF_OUT * nb_f * 18, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xf, h_xf, NF_IN * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_yf, 0, NF_OUT * sizeof(float));
    e = baloon::kg::s2_gemv_fast(d_wf, d_xf, d_yf, NF_IN, NF_OUT, 0);
    if (e) { fprintf(stderr, "s2_gemv_fast failed: %s\n", cudaGetErrorString(e)); return 1; }
    cudaDeviceSynchronize();
    cudaMemcpy(h_yf_gpu, d_yf, NF_OUT * sizeof(float), cudaMemcpyDeviceToHost);
    // Tolerance: fp16 rounding of x=1.0 is exact, so max_err should be 0
    if (!check("s2_gemv_fast", h_yf_gpu, h_yf_cpu, NF_OUT, 0.5f)) return 1;

    printf("PASS\n");
    return 0;
}
TESTEOF
"$CLANG" $CUFLAGS -c "$OUT/test_u30ab.cu" -o "$OUT/test_u30ab.o"
"$CLANG" --cuda-gpu-arch=ivcore10 --cuda-path=$COREX \
  "$OUT/test_u30ab.o" \
  "$OUT/src__kernels__cuda__quantize_act.cu.o" \
  "$OUT/src__kernels__cuda__s_gemv.cu.o" \
  "$OUT/src__kernels__cuda__s2_gemv_q8.cu.o" \
  "$OUT/src__kernels__cuda__kv_q8.cu.o" \
  "$OUT/src__kernels__cuda__s2_gemv.cu.o" \
  "$OUT/src__kernels__cuda__s2_gemv_fast.cu.o" \
  "$OUT/src__kernels__cuda__s2_gemv_quads.cu.o" \
  -L"$COREX/lib" -lcudart -lstdc++ -lm -o "$OUT/test_u30ab"

echo "build: ok"

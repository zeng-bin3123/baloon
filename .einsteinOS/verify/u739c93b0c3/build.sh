#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u739c_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests -O2 -ffp-contract=off"
LDF="-L$COREX/lib64 -L$COREX/lib -lcudart -lpthread -lstdc++ -lm"
obj() { echo "$OUT/$(echo "$1" | sed 's#/#__#g').o"; }

echo "== lean modules =="
for m in ElementwiseGlueKernels FusedGatedResidual GatedResidualKernels \
         NativeGatedResidualPostops NativeWeightedRmsNorm RopeNeoxPairing; do
  f="lean/u739c/$m.lean"
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
  if grep -qwE 'sorry|native_decide|admit' "$f"; then echo "unproved step in $f"; exit 1; fi
done

echo "== CUDA sources =="
CUDA_SOURCES=(
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/gr.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/u739c_ple_bridge.cu
)
for f in "${CUDA_SOURCES[@]}"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUF -c "$f" -o "$(obj "$f")"
done

echo "== host =="
HOSTCXX="$CLANG"
for c in g++ clang++ c++; do if command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi; done
HF="-std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Isrc"
for f in src/core/layer.cpp src/core/mtp.cpp src/core/verify.cpp; do
  echo "[host] $f"; "$HOSTCXX" $HF -c "$f" -o "$(obj "$f")"
done

echo "== test source =="
cat > "$OUT/test_u739c_gpu.cu" << 'TESTCU'
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace baloon { namespace kern {
__global__ void scale_kernel(float* __restrict__ x, float s, int64_t n);
__global__ void add_kernel(float* __restrict__ a, const float* __restrict__ b, int64_t n);
__global__ void silu_kernel(float* __restrict__ x, int64_t n);
__global__ void rms_norm_weighted_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                          float* __restrict__ out, int rows, int cols, float eps);
__global__ void to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int64_t n);
}}

static float cpu_silu(float x) { return x / (1.0f + expf(-x)); }

int main() {
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev == 0) { fprintf(stderr, "no GPU\n"); return 1; }
    cudaSetDevice(0);

    const int N = 256;
    float *d_a, *d_b, *d_g, *d_out;
    uint16_t *d_bf16;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_g, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMalloc(&d_bf16, N * sizeof(uint16_t));

    float h_in[N], h_gamma[N], h_result[N];
    uint16_t h_bf16[N];
    for (int i = 0; i < N; ++i) { h_in[i] = 0.1f * (float)(i + 1); h_gamma[i] = 1.0f; }

    // === TEST silu_kernel ===
    cudaMemcpy(d_a, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
    baloon::kern::silu_kernel<<<1, 256>>>(d_a, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_result, d_a, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        float expected = cpu_silu(h_in[i]);
        if (fabsf(h_result[i] - expected) > 1e-4f) {
            fprintf(stderr, "silu mismatch at %d: gpu=%f cpu=%f\n", i, h_result[i], expected);
            return 1;
        }
    }

    // === TEST rms_norm_weighted_kernel (2 rows of 32 cols) ===
    const int ROWS = 2, COLS = 32;
    float h_norm_in[ROWS * COLS], h_norm_gamma[COLS], h_norm_out[ROWS * COLS];
    for (int i = 0; i < ROWS * COLS; ++i) h_norm_in[i] = 0.5f * (float)(i + 1);
    for (int i = 0; i < COLS; ++i) h_norm_gamma[i] = 1.0f;
    cudaMemcpy(d_a, h_norm_in, ROWS * COLS * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_norm_gamma, COLS * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, ROWS * COLS * sizeof(float));
    baloon::kern::rms_norm_weighted_kernel<<<1, 128>>>(d_a, d_g, d_out, ROWS, COLS, 1e-5f);
    cudaDeviceSynchronize();
    cudaMemcpy(h_norm_out, d_out, ROWS * COLS * sizeof(float), cudaMemcpyDeviceToHost);
    for (int r = 0; r < ROWS; ++r) {
        float ss = 0.0f;
        for (int c = 0; c < COLS; ++c) { float v = h_norm_in[r * COLS + c]; ss += v * v; }
        float scale = 1.0f / sqrtf(ss / (float)COLS + 1e-5f);
        for (int c = 0; c < COLS; ++c) {
            float expected = h_norm_in[r * COLS + c] * scale * h_norm_gamma[c];
            if (fabsf(h_norm_out[r * COLS + c] - expected) > 1e-2f) {
                fprintf(stderr, "rms_norm mismatch at [%d][%d]: gpu=%f cpu=%f\n",
                        r, c, h_norm_out[r * COLS + c], expected);
                return 1;
            }
        }
    }

    // === TEST to_bf16_kernel ===
    cudaMemcpy(d_a, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_bf16, 0, N * sizeof(uint16_t));
    baloon::kern::to_bf16_kernel<<<1, 256>>>(d_a, d_bf16, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_bf16, d_bf16, N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        uint32_t bits;
        memcpy(&bits, &h_in[i], 4);
        uint16_t expected_bf16 = (uint16_t)((bits + ((bits >> 16) & 1) + 0x7FFF) >> 16);
        if (h_bf16[i] != expected_bf16) {
            fprintf(stderr, "to_bf16 mismatch at %d: gpu=0x%04x cpu=0x%04x\n", i, h_bf16[i], expected_bf16);
            return 1;
        }
    }

    // === TEST scale_kernel + add_kernel (combined) ===
    cudaMemcpy(d_a, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
    baloon::kern::scale_kernel<<<1, 256>>>(d_a, 3.0f, N);
    baloon::kern::add_kernel<<<1, 256>>>(d_a, d_b, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_result, d_a, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        float expected = h_in[i] * 3.0f + h_in[i];
        if (fabsf(h_result[i] - expected) > 1e-4f) {
            fprintf(stderr, "scale+add mismatch at %d: gpu=%f cpu=%f\n", i, h_result[i], expected);
            return 1;
        }
    }

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_g); cudaFree(d_out); cudaFree(d_bf16);
    printf("smoke: ok\n");
    return 0;
}
TESTCU
echo "[cuda] test_u739c_gpu.cu"
"$CLANG" $CUF -c "$OUT/test_u739c_gpu.cu" -o "$(obj test_u739c_gpu.cu)"
echo "[link] test_u739c_gpu"
"$CLANG" "$(obj test_u739c_gpu.cu)" "$(obj src/kernels/cuda/elementwise.cu)" \
  -o "$OUT/test_u739c_gpu" -rdynamic $LDF

echo "build: ok"

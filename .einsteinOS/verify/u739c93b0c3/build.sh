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

// Declare the actual kernels from elementwise.cu (namespace baloon::kern)
namespace baloon { namespace kern {
__global__ void scale_kernel(float* __restrict__ x, float s, int64_t n);
__global__ void add_kernel(float* __restrict__ a, const float* __restrict__ b, int64_t n);
__global__ void silu_kernel(float* __restrict__ x, int64_t n);
__global__ void rms_norm_weighted_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                          float* __restrict__ out, int rows, int cols, float eps);
__global__ void to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int64_t n);
}}

int main() {
    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev == 0) { fprintf(stderr, "no GPU\n"); return 1; }
    printf("GPU devices: %d\n", ndev);
    cudaSetDevice(0);

    const int N = 256;
    float *d_a = nullptr, *d_b = nullptr, *d_g = nullptr, *d_out = nullptr;
    uint16_t *d_bf16 = nullptr;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_g, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMalloc(&d_bf16, N * sizeof(uint16_t));

    float h[N], g[N];
    for (int i = 0; i < N; ++i) { h[i] = (float)(i + 1); g[i] = 1.0f; }
    cudaMemcpy(d_a, h, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, g, N * sizeof(float), cudaMemcpyHostToDevice);

    // Launch actual unit kernels
    baloon::kern::scale_kernel<<<1, 256>>>(d_a, 2.0f, N);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "scale_kernel: %s\n", cudaGetErrorString(e)); return 1; }

    baloon::kern::add_kernel<<<1, 256>>>(d_a, d_b, N);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "add_kernel: %s\n", cudaGetErrorString(e)); return 1; }

    baloon::kern::silu_kernel<<<1, 256>>>(d_b, N);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "silu_kernel: %s\n", cudaGetErrorString(e)); return 1; }

    baloon::kern::rms_norm_weighted_kernel<<<1, 128>>>(d_b, d_g, d_out, 4, 64, 1e-5f);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "rms_norm: %s\n", cudaGetErrorString(e)); return 1; }

    baloon::kern::to_bf16_kernel<<<1, 256>>>(d_a, d_bf16, N);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "to_bf16: %s\n", cudaGetErrorString(e)); return 1; }

    // Verify scale+add: d_a[i] = (i+1)*2 + (i+1) = 3*(i+1)
    float result[N];
    cudaMemcpy(result, d_a, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) {
        float expected = 3.0f * (float)(i + 1);
        if (fabsf(result[i] - expected) > 0.01f) {
            fprintf(stderr, "mismatch at %d: got %f expected %f\n", i, result[i], expected);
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

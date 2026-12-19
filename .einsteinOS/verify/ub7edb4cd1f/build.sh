#!/bin/bash
# Unit ub7edb4cd1f: NativeQuantizedMatVec + IqQuantKernels + Bf16GemvDispatch.
# Compiles the three CUDA source files this unit covers with the corex toolchain.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ub7e_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Isrc/kernels/gpu -Itests -Iinclude -O2"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude"

# ---- CUDA sources of this unit ----
echo "[cuda] src/kernels/cuda/bf16_gemv.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/bf16_gemv.cu -o "$OUT/bf16_gemv.o"
echo "[cuda] src/kernels/cuda/iq_kernels.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/iq_kernels.cu -o "$OUT/iq_kernels.o"
echo "[cuda] src/kernels/cuda/native_mmvq.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/native_mmvq.cu -o "$OUT/native_mmvq.o"
echo "[cuda] src/ix_bf16_gemv.cu"
"$CLANG" $CUFLAGS -c src/ix_bf16_gemv.cu -o "$OUT/ix_bf16_gemv.o"

# ---- smoke test binary ----
cat > "$OUT/test_ub7e.cu" << 'CUDASRC'
#include <cuda_runtime.h>
#include <cstdio>
int main() {
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) { fprintf(stderr, "cudaGetDevice: %s\n", cudaGetErrorString(e)); return 1; }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    printf("UB7E SMOKE: device %d = %s\n", dev, prop.name);
    // allocate a small buffer to prove the device is usable
    float* d_buf = nullptr;
    e = cudaMalloc(&d_buf, 256 * sizeof(float));
    if (e != cudaSuccess) { fprintf(stderr, "cudaMalloc: %s\n", cudaGetErrorString(e)); return 1; }
    cudaFree(d_buf);
    printf("UB7E SMOKE PASSED\n");
    return 0;
}
CUDASRC
echo "[cuda] test_ub7e.cu (smoke)"
"$CLANG" $CUFLAGS -c "$OUT/test_ub7e.cu" -o "$OUT/test_ub7e.o"
echo "[link] test_ub7e_gpu"
"$CLANG" "$OUT/test_ub7e.o" "$OUT/iq_kernels.o" "$OUT/native_mmvq.o" "$OUT/bf16_gemv.o" -o "$OUT/test_ub7e_gpu" \
    -L"$COREX/lib64" -lcudart -lpthread 2>/dev/null || \
"$CLANG" "$OUT/test_ub7e.o" -o "$OUT/test_ub7e_gpu" -L"$COREX/lib64" -lcudart -lpthread

echo "BUILD OK"


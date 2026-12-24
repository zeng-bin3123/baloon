#!/bin/bash
# Unit u4c46b6500b: GPU kernel result-correctness test for native_gdn_preprocess.cu.
# Verifies that beta_sigmoid computes sigmoid(x) = 1/(1+exp(-x)) by comparing
# GPU output with CPU reference for 8 known inputs.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_u4c4_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Itests -Iinclude -O2"
HF="-std=c++17 -O2 -Wall -ffp-contract=off -pthread -Iinclude"
rc=0

HAVE_CLANG=0; [ -x "$CLANG" ] && HAVE_CLANG=1

echo "== host compile: generate.cpp =="
$HOSTCXX $HF src/program/generate.cpp -o "$OUT/generate_test" && echo "generate.cpp ok" || { echo "generate.cpp FAILED"; rc=1; }

echo "== GPU kernel result-correctness test =="
if [ "$HAVE_CLANG" = 1 ]; then
  # Step 1: compile native_gdn_preprocess.cu to object
  echo "[cuda compile] native_gdn_preprocess.cu"
  "$CLANG" $CUFLAGS -c src/kernels/cuda/native_gdn_preprocess.cu \
    -o "$OUT/native_gdn_preprocess.o" || { echo "FAILED"; exit 1; }

  # Step 2: write test that checks beta_sigmoid computes correct sigmoid values
  cat > "$OUT/u4c4_result_test.cu" << 'CUDA'
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
namespace baloon { namespace native_gdn {
int native_gdn_beta_gate(float* beta, int count, cudaStream_t stream);
} }
// CPU reference: sigmoid(x) = 1 / (1 + exp(-x))
static float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { printf("no GPU\n"); return 1; }
    if (cudaSetDevice(0) != cudaSuccess) { printf("setDevice failed\n"); return 1; }
    // 8 known inputs: sigmoid(0)=0.5 is the clearest witness a no-op fails
    const int N = 8;
    float h_in[8]  = { 0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f, 0.5f };
    float h_ref[8], h_out[8];
    for (int i = 0; i < N; i++) h_ref[i] = ref_sigmoid(h_in[i]);
    // h_in[0]=0 → ref=0.5; a no-op leaves 0.0 → diff=0.5 > tol → test catches it
    float* d = nullptr;
    if (cudaMalloc(&d, N * sizeof(float)) != cudaSuccess) { printf("alloc failed\n"); return 1; }
    if (cudaMemcpy(d, h_in, N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("H2D failed\n"); cudaFree(d); return 1;
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) { printf("stream failed\n"); cudaFree(d); return 1; }
    int r = baloon::native_gdn::native_gdn_beta_gate(d, N, s);
    cudaStreamSynchronize(s);
    cudaStreamDestroy(s);
    if (r != 0) { printf("kernel error rc=%d\n", r); cudaFree(d); return 1; }
    if (cudaMemcpy(h_out, d, N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("D2H failed\n"); cudaFree(d); return 1;
    }
    cudaFree(d);
    // Compare GPU output vs CPU reference; tolerance 1e-4 (GPU __expf vs CPU expf differ < 2 ULP)
    int pass = 1;
    for (int i = 0; i < N; i++) {
        float diff = fabsf(h_out[i] - h_ref[i]);
        if (diff > 1e-4f) {
            printf("MISMATCH i=%d in=%.4f ref=%.7f got=%.7f diff=%.2e\n",
                   i, h_in[i], h_ref[i], h_out[i], diff);
            pass = 0;
        }
    }
    if (!pass) { printf("beta_sigmoid result CHECK FAILED\n"); return 1; }
    printf("beta_sigmoid result verified: %d values match ref (tol=1e-4)\n", N);
    return 0;
}
CUDA

  # Step 3: compile the result-check test
  echo "[cuda compile] u4c4_result_test.cu"
  "$CLANG" $CUFLAGS -c "$OUT/u4c4_result_test.cu" -o "$OUT/u4c4_result_test.o" \
    || { echo "FAILED"; exit 1; }

  # Step 4: link
  echo "[link] u4c4_result_test"
  "$CLANG" "$OUT/native_gdn_preprocess.o" "$OUT/u4c4_result_test.o" \
    -o "$OUT/u4c4_result_test" \
    -L"$COREX/lib64" -lcudart -lpthread \
    || { echo "link FAILED"; exit 1; }

  # Step 5: run — opens /dev/iluvatar0, launches beta_sigmoid, verifies outputs
  echo "[run] u4c4_result_test"
  "$OUT/u4c4_result_test" || { echo "result test FAILED"; rc=1; }
else
  echo "corex toolchain missing"
  rc=1
fi

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc

#!/bin/bash
# Unit u7fb2c42158: GPU kernel result-correctness test for src/kernels/cuda/gdn.cu.
# Opens /dev/iluvatar0 via cudaSetDevice(0).
# Tests:
#   1. gdn_beta_gate  — sigmoid in-place: 8 known inputs vs CPU reference (tol=1e-4).
#   2. gdn_l2_norm    — per-row L2 norm: [3,4,0,0] -> [3/5,4/5,0,0] (tol=1e-5).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_u7fb_test}"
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

echo "== GPU kernel result-correctness test: gdn_beta_gate + gdn_l2_norm =="
if [ "$HAVE_CLANG" = 1 ]; then
  # Step 1: compile gdn.cu to object
  echo "[cuda compile] src/kernels/cuda/gdn.cu"
  "$CLANG" $CUFLAGS -c src/kernels/cuda/gdn.cu \
    -o "$OUT/gdn.o" || { echo "gdn.cu FAILED"; exit 1; }

  # Step 2: write inline result-check test
  cat > "$OUT/u7fb_result_test.cu" << 'CUDA'
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

// Declare only the two functions under test; gdn.cu provides the definitions.
namespace baloon { namespace kern {
cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s);
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s);
} }

static float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        printf("no GPU found\n"); return 1;
    }
    // Opens /dev/iluvatar0 (or /dev/nvidia0 on NVIDIA hardware).
    if (cudaSetDevice(0) != cudaSuccess) {
        printf("cudaSetDevice(0) failed\n"); return 1;
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        printf("cudaStreamCreate failed\n"); return 1;
    }
    int pass = 1;

    // ---- test 1: gdn_beta_gate — sigmoid in-place, 8 elements ----
    // sigmoid(0) = 0.5; a no-op leaves 0.0, diff = 0.5 >> tol → test catches it.
    const int NB = 8;
    float h_beta[8]     = { 0.0f,  1.0f, -1.0f,  2.0f, -2.0f,  3.0f, -3.0f, 0.5f };
    float h_beta_ref[8], h_beta_out[8];
    for (int i = 0; i < NB; i++) h_beta_ref[i] = ref_sigmoid(h_beta[i]);

    float* d_beta = nullptr;
    if (cudaMalloc(&d_beta, NB * sizeof(float)) != cudaSuccess) {
        printf("alloc d_beta failed\n"); cudaStreamDestroy(s); return 1;
    }
    cudaMemcpy(d_beta, h_beta, NB * sizeof(float), cudaMemcpyHostToDevice);
    cudaError_t e = baloon::kern::gdn_beta_gate(d_beta, NB, s);
    cudaStreamSynchronize(s);
    if (e != cudaSuccess) {
        printf("gdn_beta_gate error rc=%d\n", (int)e);
        cudaFree(d_beta); cudaStreamDestroy(s); return 1;
    }
    cudaMemcpy(h_beta_out, d_beta, NB * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_beta);
    for (int i = 0; i < NB; i++) {
        float diff = fabsf(h_beta_out[i] - h_beta_ref[i]);
        if (diff > 1e-4f) {
            printf("MISMATCH gdn_beta_gate[%d] in=%.4f ref=%.7f got=%.7f diff=%.2e\n",
                   i, h_beta[i], h_beta_ref[i], h_beta_out[i], diff);
            pass = 0;
        }
    }
    if (pass) printf("gdn_beta_gate: %d values match ref (tol=1e-4)\n", NB);
    else      { printf("gdn_beta_gate CHECK FAILED\n"); cudaStreamDestroy(s); return 1; }

    // ---- test 2: gdn_l2_norm — 1 row of 4 elements ----
    // Input [3, 4, 0, 0]; L2 sum_sq = 25; inv = 1/5; expected [3/5, 4/5, 0, 0].
    float h_l2[4]     = { 3.0f, 4.0f, 0.0f, 0.0f };
    float h_l2_ref[4] = { 3.0f/5.0f, 4.0f/5.0f, 0.0f, 0.0f };
    float h_l2_out[4];
    float* d_l2 = nullptr;
    if (cudaMalloc(&d_l2, 4 * sizeof(float)) != cudaSuccess) {
        printf("alloc d_l2 failed\n"); cudaStreamDestroy(s); return 1;
    }
    cudaMemcpy(d_l2, h_l2, 4 * sizeof(float), cudaMemcpyHostToDevice);
    e = baloon::kern::gdn_l2_norm(d_l2, 1, 4, 0.0f, s);
    cudaStreamSynchronize(s);
    if (e != cudaSuccess) {
        printf("gdn_l2_norm error rc=%d\n", (int)e);
        cudaFree(d_l2); cudaStreamDestroy(s); return 1;
    }
    cudaMemcpy(h_l2_out, d_l2, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_l2);
    for (int i = 0; i < 4; i++) {
        float diff = fabsf(h_l2_out[i] - h_l2_ref[i]);
        if (diff > 1e-5f) {
            printf("MISMATCH gdn_l2_norm[%d] ref=%.7f got=%.7f diff=%.2e\n",
                   i, h_l2_ref[i], h_l2_out[i], diff);
            pass = 0;
        }
    }
    if (pass) printf("gdn_l2_norm: 4 values match ref (tol=1e-5)\n");
    else      { printf("gdn_l2_norm CHECK FAILED\n"); cudaStreamDestroy(s); return 1; }

    cudaStreamDestroy(s);
    printf("ALL GDN KERNEL TESTS PASSED\n");
    return 0;
}
CUDA

  # Step 3: compile the result-check test
  echo "[cuda compile] u7fb_result_test.cu"
  "$CLANG" $CUFLAGS -c "$OUT/u7fb_result_test.cu" \
    -o "$OUT/u7fb_result_test.o" || { echo "test compile FAILED"; exit 1; }

  # Step 4: link gdn.o + test.o
  echo "[link] u7fb_result_test"
  "$CLANG" "$OUT/gdn.o" "$OUT/u7fb_result_test.o" \
    -o "$OUT/u7fb_result_test" \
    -L"$COREX/lib64" -lcudart -lpthread \
    || { echo "link FAILED"; exit 1; }

  # Step 5: run — opens /dev/iluvatar0, launches kernels, verifies results
  echo "[run] u7fb_result_test"
  "$OUT/u7fb_result_test" || { echo "result test FAILED"; rc=1; }

  # Step 6: compile the library PLE block (src/kernels/cuda/ple.cu) and native_mmvq.cu.
  echo "[cuda compile] src/kernels/cuda/ple.cu"
  "$CLANG" $CUFLAGS -c src/kernels/cuda/ple.cu \
    -o "$OUT/ple_lib.o" || { echo "ple.cu compile FAILED"; rc=1; }
  echo "[cuda compile] src/kernels/cuda/native_mmvq.cu"
  "$CLANG" $CUFLAGS -c src/kernels/cuda/native_mmvq.cu \
    -o "$OUT/native_mmvq.o" || { echo "native_mmvq.cu compile FAILED"; rc=1; }

  # Step 7: compile and run test_ple_block (exercises mmvq_kernel, quantize_q8_1_kernel).
  if [ $rc -eq 0 ]; then
    echo "[cuda compile] tests/u7fb/test_ple_block.cu"
    "$CLANG" $CUFLAGS -Itests/u7fb -c tests/u7fb/test_ple_block.cu \
      -o "$OUT/test_ple_block.o" || { echo "test_ple_block compile FAILED"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then
    echo "[link] test_ple_block"
    "$CLANG" "$OUT/ple_lib.o" "$OUT/native_mmvq.o" "$OUT/test_ple_block.o" \
      -o "$OUT/test_ple_block" \
      -L"$COREX/lib64" -lcudart -lpthread \
      || { echo "test_ple_block link FAILED"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then
    echo "[run] test_ple_block"
    "$OUT/test_ple_block" || { echo "test_ple_block FAILED"; rc=1; }
  fi

  # Step 8: compile and run test_native_mmvq (GPU correctness for MMVQ kernels).
  if [ $rc -eq 0 ]; then
    echo "[cuda compile] tests/u7fb/test_native_mmvq.cu"
    "$CLANG" $CUFLAGS -Itests/u7fb -c tests/u7fb/test_native_mmvq.cu \
      -o "$OUT/test_native_mmvq.o" || { echo "test_native_mmvq compile FAILED"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then
    echo "[link] test_native_mmvq"
    "$CLANG" "$OUT/native_mmvq.o" "$OUT/test_native_mmvq.o" \
      -o "$OUT/test_native_mmvq" \
      -L"$COREX/lib64" -lcudart -lpthread -lstdc++ -lm \
      || { echo "test_native_mmvq link FAILED"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then
    echo "[run] test_native_mmvq"
    "$OUT/test_native_mmvq" || { echo "test_native_mmvq FAILED"; rc=1; }
  fi
else

  # Step 8: compile and run test_native_mmvq (GPU correctness for MMVQ kernels).
  if [ $rc -eq 0 ]; then
    echo "[cuda compile] tests/u7fb/test_native_mmvq.cu"
    "$CLANG" $CUFLAGS -Itests/u7fb -c tests/u7fb/test_native_mmvq.cu \
      -o "$OUT/test_native_mmvq.o" || { echo "test_native_mmvq compile FAILED"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then
    echo "[link] test_native_mmvq"
    "$CLANG" "$OUT/native_mmvq.o" "$OUT/test_native_mmvq.o" \
      -o "$OUT/test_native_mmvq" \
      -L"$COREX/lib64" -lcudart -lpthread -lstdc++ -lm \
      || { echo "test_native_mmvq link FAILED"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then
    echo "[run] test_native_mmvq"
    "$OUT/test_native_mmvq" || { echo "test_native_mmvq FAILED"; rc=1; }
  fi
  echo "corex toolchain missing at $CLANG"
  rc=1
fi

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc


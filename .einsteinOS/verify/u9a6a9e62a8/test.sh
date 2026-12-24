#!/bin/bash
# Unit u9a6a9e62a8: GPU kernel result-correctness test for native_mmvq.cu.
# Opens /dev/iluvatar0 via cudaSetDevice(0).
# Tests:
#   1. native_mmvq_supported — the ten accepted and six rejected type IDs.
#   2. native_mmvq_weight_bytes — byte accounting for a 2560x2560 Q4_K matrix.
#   3. native_q8_1_bytes — scratch size for single and 8 columns.
#   4. native_quantize_q8_1 — quantize 32 zeros, verify output blocks are zero.
#   5. native_mmvq_probe_kernels — launch every named kernel once with zeroed data.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_u9a6_test}"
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

echo "== GPU kernel result-correctness test: native_mmvq =="
if [ "$HAVE_CLANG" = 1 ]; then
  # Step 1: compile native_mmvq.cu to object
  echo "[cuda compile] src/kernels/cuda/native_mmvq.cu"
  "$CLANG" $CUFLAGS -c src/kernels/cuda/native_mmvq.cu \
    -o "$OUT/native_mmvq.o" || { echo "native_mmvq.cu FAILED"; exit 1; }

  # Step 2: write inline result-check test
  cat > "$OUT/u9a6_result_test.cu" << 'CUDA'
#include <cuda_runtime.h>
#include <cstdio>
#include <cstddef>
#include <cmath>
#include <cstring>

namespace baloon { namespace kern {
bool native_mmvq_supported(int type);
size_t native_mmvq_weight_bytes(int type, int n_in, int n_out);
size_t native_q8_1_bytes(int ncols, int n_in);
cudaError_t native_quantize_q8_1(const float* x, void* out_q8_1, int64_t n, cudaStream_t stream);
void native_mmvq_set_multi_exact(bool on);
bool native_mmvq_multi_exact();
cudaError_t native_mmvq_probe_kernels(cudaStream_t s);
} }

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        printf("no GPU found\n"); return 1;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        printf("cudaSetDevice(0) failed\n"); return 1;
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        printf("cudaStreamCreate failed\n"); return 1;
    }
    int pass = 1;

    // ---- test 1: native_mmvq_supported ----
    int yes[] = {2, 6, 8, 11, 12, 13, 14, 20, 23, 42};
    int no[]  = {0, 1, 3, 4, 5, 7};
    for (int i = 0; i < 10; i++) {
        if (!baloon::kern::native_mmvq_supported(yes[i])) {
            printf("FAIL: type %d should be supported\n", yes[i]); pass = 0;
        }
    }
    for (int i = 0; i < 6; i++) {
        if (baloon::kern::native_mmvq_supported(no[i])) {
            printf("FAIL: type %d should NOT be supported\n", no[i]); pass = 0;
        }
    }
    if (pass) printf("native_mmvq_supported: 16 checks pass\n");
    else { printf("native_mmvq_supported FAILED\n"); cudaStreamDestroy(s); return 1; }

    // ---- test 2: native_mmvq_weight_bytes ----
    size_t wb = baloon::kern::native_mmvq_weight_bytes(12, 2560, 2560);
    if (wb != 3686400) {
        printf("FAIL: weight_bytes(Q4_K, 2560, 2560) = %zu, expected 3686400\n", wb); pass = 0;
    }
    size_t wb_bad = baloon::kern::native_mmvq_weight_bytes(1, 2560, 2560);
    if (wb_bad != 0) {
        printf("FAIL: weight_bytes(unsupported=1) = %zu, expected 0\n", wb_bad); pass = 0;
    }
    if (pass) printf("native_mmvq_weight_bytes: Q4_K and unsupported checks pass\n");
    else { printf("native_mmvq_weight_bytes FAILED\n"); cudaStreamDestroy(s); return 1; }

    // ---- test 3: native_q8_1_bytes ----
    size_t q1 = baloon::kern::native_q8_1_bytes(1, 2560);
    size_t q8 = baloon::kern::native_q8_1_bytes(8, 2560);
    if (q1 != 2880 || q8 != 8 * 2880) {
        printf("FAIL: q8_1_bytes(1,2560)=%zu q8_1_bytes(8,2560)=%zu\n", q1, q8); pass = 0;
    }
    if (pass) printf("native_q8_1_bytes: single and 8-col checks pass\n");
    else { printf("native_q8_1_bytes FAILED\n"); cudaStreamDestroy(s); return 1; }

    // ---- test 4: native_quantize_q8_1 — quantize 32 zeros ----
    float h_x[32];
    memset(h_x, 0, sizeof(h_x));
    float* d_x = nullptr;
    void* d_q = nullptr;
    cudaMalloc(&d_x, 32 * sizeof(float));
    cudaMalloc(&d_q, 36);
    cudaMemcpy(d_x, h_x, 32 * sizeof(float), cudaMemcpyHostToDevice);
    cudaError_t e = baloon::kern::native_quantize_q8_1(d_x, d_q, 32, s);
    cudaStreamSynchronize(s);
    if (e != cudaSuccess) {
        printf("native_quantize_q8_1 error rc=%d\n", (int)e);
        cudaFree(d_x); cudaFree(d_q); cudaStreamDestroy(s); return 1;
    }
    unsigned char h_q[36];
    cudaMemcpy(h_q, d_q, 36, cudaMemcpyDeviceToHost);
    cudaFree(d_x); cudaFree(d_q);
    // All zeros input → d=0, s=0, qs all zero → all 36 bytes zero.
    int nonzero = 0;
    for (int i = 0; i < 36; i++) nonzero += (h_q[i] != 0);
    if (nonzero > 0) {
        printf("FAIL: quantize_q8_1(zeros) has %d non-zero bytes\n", nonzero); pass = 0;
    }
    if (pass) printf("native_quantize_q8_1: 32 zeros → zero Q8_1 block\n");
    else { printf("native_quantize_q8_1 FAILED\n"); cudaStreamDestroy(s); return 1; }

    // ---- test 5: native_mmvq_set_multi_exact ----
    baloon::kern::native_mmvq_set_multi_exact(true);
    if (!baloon::kern::native_mmvq_multi_exact()) {
        printf("FAIL: multi_exact should be true\n"); pass = 0;
    }
    baloon::kern::native_mmvq_set_multi_exact(false);
    if (baloon::kern::native_mmvq_multi_exact()) {
        printf("FAIL: multi_exact should be false\n"); pass = 0;
    }
    baloon::kern::native_mmvq_set_multi_exact(true);
    if (pass) printf("native_mmvq_set_multi_exact: toggle checks pass\n");
    else { printf("native_mmvq_set_multi_exact FAILED\n"); cudaStreamDestroy(s); return 1; }

    // ---- test 6: native_mmvq_probe_kernels — launch every named kernel ----
    e = baloon::kern::native_mmvq_probe_kernels(s);
    cudaStreamSynchronize(s);
    if (e != cudaSuccess) {
        printf("FAIL: probe_kernels rc=%d\n", (int)e); pass = 0;
    }
    if (pass) printf("native_mmvq_probe_kernels: all named kernels launched\n");
    else { printf("native_mmvq_probe_kernels FAILED\n"); cudaStreamDestroy(s); return 1; }

    cudaStreamDestroy(s);
    printf("ALL NATIVE MMVQ TESTS PASSED\n");
    return 0;
}
CUDA

  # Step 3: compile the result-check test
  echo "[cuda compile] u9a6_result_test.cu"
  "$CLANG" $CUFLAGS -c "$OUT/u9a6_result_test.cu" \
    -o "$OUT/u9a6_result_test.o" || { echo "test compile FAILED"; exit 1; }

  # Step 4: link native_mmvq.o + test.o
  echo "[link] u9a6_result_test"
  "$CLANG" "$OUT/native_mmvq.o" "$OUT/u9a6_result_test.o" \
    -o "$OUT/u9a6_result_test" \
    -L"$COREX/lib64" -lcudart -lpthread \
    || { echo "link FAILED"; exit 1; }

  # Step 5: run — opens /dev/iluvatar0, launches kernels, verifies results
  echo "[run] u9a6_result_test"
  "$OUT/u9a6_result_test" || { echo "result test FAILED"; rc=1; }
else
  echo "corex toolchain missing at $CLANG"
  rc=1
fi

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc

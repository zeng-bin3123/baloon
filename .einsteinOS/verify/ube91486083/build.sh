#!/bin/bash
# Unit ube91486083 (GgmlBlockDequant, S2CanonicalDequant, IQuantRowDecode):
#   compiles dequant_bf16.cu and dequant_s2.cu with the corex CUDA toolchain,
#   compiles k15 test (dequant_kernel + dequant_s2_kernel) and k36 test (dequant_s2_kernel).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX="${COREX:-/usr/local/corex}"
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ube91_build}"; rm -rf "$OUT"; mkdir -p "$OUT"
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/cu -Isrc/kernels/gpu -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread"

echo "== compile src/kernels/cuda/dequant_bf16.cu =="
"$CLANG" $CUF -c src/kernels/cuda/dequant_bf16.cu -o "$OUT/dequant_bf16.o"

echo "== compile src/kernels/cuda/dequant_s2.cu =="
"$CLANG" $CUF -c src/kernels/cuda/dequant_s2.cu -o "$OUT/dequant_s2.o"

echo "== compile tests/k15_ube91/test_dequant_s2.cu =="
"$CLANG" $CUF -Itests -c tests/k15_ube91/test_dequant_s2.cu -o "$OUT/test_dequant_s2.o"

echo "== link test_dequant_s2 (k15: dequant_kernel + dequant_s2_kernel) =="
"$CLANG" "$OUT/test_dequant_s2.o" "$OUT/dequant_bf16.o" "$OUT/dequant_s2.o" \
  -o "$OUT/test_dequant_s2" $LIBS

echo "== compile tests/k36_ube91/test_dequant_s2.cu =="
"$CLANG" $CUF -Itests -c tests/k36_ube91/test_dequant_s2.cu -o "$OUT/test_k36.o"

echo "== link test_k36 (dequant_s2_kernel) =="
"$CLANG" "$OUT/test_k36.o" "$OUT/dequant_s2.o" -o "$OUT/test_k36" $LIBS

echo "BUILD OK"

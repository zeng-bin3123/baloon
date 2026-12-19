#!/bin/bash
# Unit u46070c5c24 (Bf16MmvfBlockSelect): compile native_bf16.cu with the corex CUDA toolchain.
# The kernel checks: changes include a .cu; build.sh compiles each .cu with /usr/local/corex/bin.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u4607_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Isrc/cu -Iinclude -Isrc/kernels/gpu -O2"

# Compile native_bf16.cu (this unit's primary source).
echo "[cuda] src/kernels/cuda/native_bf16.cu"
"$CLANG" $CUFLAGS -c src/kernels/cuda/native_bf16.cu -o "$OUT/native_bf16.o"

# Build the test binary: link with cudart so the launcher can call the kernel.
echo "[cuda] tests/u4607_mmvf/test_mmvf.cu"
"$CLANG" $CUFLAGS -c tests/u4607_mmvf/test_mmvf.cu -o "$OUT/test_mmvf.o"
echo "[link] test_u4607_mmvf"
"$CLANG" "$OUT/test_mmvf.o" "$OUT/native_bf16.o" -o "$OUT/test_u4607_mmvf" -L"$COREX/lib64" -lcudart -lpthread

echo "BUILD OK"


#!/bin/bash
# Unit uc783aa6221 (QsaDecodeChunking, NativeFlashAttnStep, NativeQsaIndexerAppend, NativeQsaScoreTiles) builds:
#   the two new CUDA sources and the GPU test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_uc783aa_build}"
mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"

[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG: cannot build the CUDA sources"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Itests -Iinclude -O2"

# Compile CUDA sources for this unit
for f in src/kernels/cuda/native_qsa_indexer.cu src/kernels/cuda/sampler.cu tests/gpu_unit_uc783aa6221/test_uc783aa6221_gpu.cu; do
  [ -f "$f" ] || { echo "missing source $f"; exit 1; }
  echo "[cuda] $f"
  "$CLANG" $CUFLAGS -c "$f" -o "$OUT/$(echo "$f" | sed 's#/#__#g').o"
done

# Link GPU test binary
echo "[link] test_uc783aa6221_gpu"
"$CLANG" \
  "$OUT/src__kernels__cuda__native_qsa_indexer.cu.o" \
  "$OUT/src__kernels__cuda__sampler.cu.o" \
  "$OUT/tests__gpu_unit_uc783aa6221__test_uc783aa6221_gpu.cu.o" \
  -o "$OUT/test_uc783aa6221_gpu" \
  -L"$COREX/lib64" -lcudart -lpthread

echo "BUILD OK"


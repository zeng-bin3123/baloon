#!/bin/bash
# Unit u8f88bbe0ea (LayerComposition, LayerShapeChecks, ExpertArenaLoadTool, MtpDraftLayer,
# NativeDenseLoader, NativeHeadEmbed, StreamOverlapProbe).
# Compiles the unit's C++/CUDA sources with the corex toolchain, then links the test binary
# and the overlap benchmark.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u8f88_build}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

# Common flags for host C++17 compilation
CXX="$CLANG -std=c++17 -Iinclude -Isrc -O2 -Wall -Wextra -Wno-unused-parameter"
# CUDA flags for files with device code (native_head.cpp has __global__ kernels)
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -O2 -ffp-contract=off"

# --- Compile library sources ---

echo "[c++] src/core/mtp.cpp"
$CXX -c src/core/mtp.cpp -o "$OUT/mtp.o"

echo "[cuda] src/core/native_head.cpp"
"$CLANG" $CUF -c src/core/native_head.cpp -o "$OUT/native_head.o"

echo "[c++] src/core/native_dense.cpp"
$CXX -I"$COREX/include" -c src/core/native_dense.cpp -o "$OUT/native_dense.o"

echo "[cuda] src/core/overlap_main.cpp"
"$CLANG" $CUF -c src/core/overlap_main.cpp -o "$OUT/overlap_main.o"

# --- Link overlap benchmark ---
echo "[link] overlap_main"
"$CLANG" "$OUT/overlap_main.o" -o "$OUT/overlap_main" -L$COREX/lib64 -lcudart -lpthread -Wl,-rpath,$COREX/lib64

# --- Compile test sources ---
echo "[c++] tests/u8f88/test_main.cpp"
$CXX -Itests/u8f88 -c tests/u8f88/test_main.cpp -o "$OUT/test_main.o"

echo "[c++] tests/u8f88/test_mtp_core.cpp"
$CXX -Itests/u8f88 -c tests/u8f88/test_mtp_core.cpp -o "$OUT/test_mtp_core.o"

echo "[cuda] tests/u8f88/test_native_head.cpp"
"$CLANG" $CUF -Itests/u8f88 -c tests/u8f88/test_native_head.cpp -o "$OUT/test_native_head.o"

echo "[c++] tests/u8f88/test_native_dense.cpp"
$CXX -I"$COREX/include" -Itests/u8f88 -c tests/u8f88/test_native_dense.cpp -o "$OUT/test_native_dense.o"

echo "[c++] tests/u8f88/test_overlap.cpp"
$CXX -Itests/u8f88 -c tests/u8f88/test_overlap.cpp -o "$OUT/test_overlap.o"

# --- Link test binary ---
echo "[link] test_u8f88"
"$CLANG" "$OUT/test_main.o" "$OUT/test_mtp_core.o" "$OUT/test_native_head.o" \
         "$OUT/test_native_dense.o" "$OUT/test_overlap.o" \
         "$OUT/mtp.o" "$OUT/native_head.o" "$OUT/native_dense.o" \
         -o "$OUT/test_u8f88" \
         -L$COREX/lib64 -lcudart -lpthread -lstdc++ -Wl,-rpath,$COREX/lib64

echo "build ok: $OUT/test_u8f88"
echo "build ok: $OUT/overlap_main"

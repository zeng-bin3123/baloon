#!/bin/bash
# Unit uc6b177ad17: (1) whole-project build via previous unit's script; (2) compile the 3 .cu files this
# unit writes (fused_gdn.cu, native_flash_attn.cu, s2_expert_grouped.cu) with the corex clang toolchain;
# (3) compile layer.cpp as host C++ (for block_layer/moe_layer tests); (4) link the unit's GPU test.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ \
  -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }

echo "== unit CUDA sources (files this unit writes) =="
cu src/kernels/cuda/fused_gdn.cu          "$OBJ/fused_gdn.o"
cu src/kernels/cuda/native_flash_attn.cu  "$OBJ/native_flash_attn.o"
cu src/kernels/cuda/s2_expert_grouped.cu  "$OBJ/s2_expert_grouped.o"

echo "== host sources (layer.cpp for block_layer/moe_layer tests) =="
CXX="$CLANG"
CXXF="-std=c++17 -Iinclude -Isrc -O2"
echo "[cxx] src/core/layer.cpp"
"$CXX" $CXXF -c src/core/layer.cpp -o "$OBJ/layer.o"

echo "== unit GPU test =="
cu tests/uc6b177ad17/test_uc6b.cu "$OBJ/test_uc6b.o"
echo "[link] $OUT/test_uc6b"
"$CLANG" "$OBJ/test_uc6b.o" "$OBJ/fused_gdn.o" "$OBJ/native_flash_attn.o" \
  "$OBJ/s2_expert_grouped.o" "$OBJ/layer.o" -o "$OUT/test_uc6b" $LIBS -lstdc++
echo "build ok"

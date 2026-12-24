#!/bin/bash
# Unit uc6b177ad17: (1) whole-project build via previous unit's script; (2) compile the 3 .cu files this
# unit writes (fused_gdn.cu, native_flash_attn.cu, s2_expert_grouped.cu) with the corex clang toolchain;
# (3) link the unit's GPU test. iq_kernels.cu and layer.cpp are NOT compiled here (not this unit's files).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
PREV=.einsteinOS/verify/uintegration07b4a6263ab9/build.sh
if [ -f "$PREV" ]; then echo "== whole-project build =="; bash "$PREV"; fi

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

echo "== unit GPU test =="
cu tests/uc6b177ad17/test_uc6b.cu "$OBJ/test_uc6b.o"
echo "[link] $OUT/test_uc6b"
"$CLANG" "$OBJ/test_uc6b.o" "$OBJ/fused_gdn.o" "$OBJ/native_flash_attn.o" \
  "$OBJ/s2_expert_grouped.o" -o "$OUT/test_uc6b" $LIBS
echo "build ok"

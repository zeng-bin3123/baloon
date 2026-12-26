#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread -lstdc++ -lm"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }
cu src/kernels/cuda/gdn.cu "$OBJ/gdn.o"
cu src/kernels/gpu/s2_gemv.cu "$OBJ/s2_gemv.o"
cu tests/uca47bef68d_gpu/test_uca47bef68d.cu "$OBJ/test.o"
echo "[link] test_uca47bef68d"
"$CLANG" "$OBJ/test.o" "$OBJ/gdn.o" "$OBJ/s2_gemv.o" -o "$OUT/test_uca47bef68d" $LIBS
echo "BUILD OK"

#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Itests -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread -lstdc++ -lm"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }
cu tests/ufa9597749c_gpu/test_ufa9597749c.cu "$OBJ/test.o"
echo "[link] test_ufa9597749c"
"$CLANG" "$OBJ/test.o" -o "$OUT/test_ufa9597749c" $LIBS
echo "BUILD OK"

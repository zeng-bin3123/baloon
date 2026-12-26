#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ missing"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -O2"
LIBS="-L$COREX/lib64 -lcudart -lpthread -lstdc++ -lm"
echo "== compiling rope.cu =="
"$CLANG" $CUF -c src/kernels/cuda/rope.cu -o "$OBJ/rope.o"
echo "== compiling rope_neox_parity.cu =="
"$CLANG" $CUF -c tests/ufa1e6/rope_neox_parity.cu -o "$OBJ/parity.o"
echo "== linking =="
"$CLANG" "$OBJ/rope.o" "$OBJ/parity.o" $LIBS -o "$OUT/rope_neox_parity"
echo "build OK"

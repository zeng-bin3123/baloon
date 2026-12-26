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
echo "[cu] src/prefill_port/chunked_prefill.cpp -> .cu"
cp src/prefill_port/chunked_prefill.cpp "$OBJ/chunked_prefill.cu"
"$CLANG" $CUF -c "$OBJ/chunked_prefill.cu" -o "$OBJ/chunked_prefill.o"
echo "[cu] tests/u3d2568fbd6_gpu/test_u3d2568fbd6.cu"
"$CLANG" $CUF -c tests/u3d2568fbd6_gpu/test_u3d2568fbd6.cu -o "$OBJ/test.o"
echo "[link] test_u3d2568fbd6"
"$CLANG" "$OBJ/chunked_prefill.o" "$OBJ/test.o" -o "$OUT/test_u3d2568fbd6" $LIBS
echo "BUILD OK"

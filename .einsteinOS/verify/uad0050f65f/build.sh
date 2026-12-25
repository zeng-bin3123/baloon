#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="$ROOT/build/uad"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/cuda -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread"
echo "[cuda] uad_qsa_quant_parity.cu"
"$CLANG" $CUF -c src/kernels/cuda/uad_qsa_quant_parity.cu -o "$OBJ/uad_qsa_quant_parity.o"
echo "[cuda] uad_parity_main.cu"
"$CLANG" $CUF -c src/kernels/cuda/uad_parity_main.cu -o "$OBJ/uad_parity_main.o"
echo "[cuda] rope.cu"
"$CLANG" $CUF -c src/kernels/cuda/rope.cu -o "$OBJ/rope.o"
echo "[link]"
"$CLANG" "$OBJ/uad_parity_main.o" "$OBJ/uad_qsa_quant_parity.o" "$OBJ/rope.o" -o "$OUT/uad_parity" $LIBS
echo "build.sh: OK"

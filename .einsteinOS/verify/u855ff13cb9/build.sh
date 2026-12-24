#!/bin/bash
# Unit u855ff13cb9 build: compile shared_expert (port of src/kernels/cuda/shared_expert.cu),
# bf16 gemv dependency, and the GPU test; link test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT

CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ \
     -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu \
     -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }
link() { local o="$1"; shift; echo "[link] $o"; "$CLANG" "$@" -o "$o" $LIBS; }

echo "== compile shared_expert (port of src/kernels/cuda/shared_expert.cu) =="
cu src/kernels/gpu/shared_expert_k.cu  "$OBJ/shared_expert_k.o"

echo "== compile bf16 gemv (dependency of shared_expert_multi) =="
cu src/kernels/gpu/bf16_native.cu      "$OBJ/bf16_native.o"

echo "== compile GPU test =="
cu tests/u855f_gpu/test_u855f_gpu.cu   "$OBJ/t_u855f.o"

echo "== link test binary =="
link "$OUT/test_u855ff13cb9" \
     "$OBJ/t_u855f.o" \
     "$OBJ/shared_expert_k.o" \
     "$OBJ/bf16_native.o"

echo "BUILD OK"

#!/bin/bash
# Unit u71ef63b603 build: compile QSA CUDA sources (qsa.cu, qsa_decode_attn.cu) and link the GPU test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT

CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ \
     -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -Itests \
     -Itests/gpu_unit_qsa_cache_step -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }
link() { local o="$1"; shift; echo "[link] $o"; "$CLANG" "$@" -o "$o" $LIBS; }

echo "== compile QSA CUDA sources =="
cu src/kernels/cuda/qsa.cu               "$OBJ/qsa.o"
cu src/kernels/cuda/qsa_decode_attn.cu   "$OBJ/qsa_decode_attn.o"
cu src/kernels/cuda/native_qsa_score.cu  "$OBJ/native_qsa_score.o"
cu src/kernels/cuda/qsa_select.cu        "$OBJ/qsa_select.o"

echo "== compile test =="
cu tests/gpu_unit_qsa_cache_step/test_qsa_cache_step_gpu.cu "$OBJ/t_qsa.o"

echo "== compile supporting ilu_qsa objects =="
cu src/ilu_qsa_geometry.cu    "$OBJ/ilu_qsa_geometry.o"
cu src/ilu_qsa_select.cu      "$OBJ/ilu_qsa_select.o"
cu src/ilu_qsa_score.cu       "$OBJ/ilu_qsa_score.o"
cu src/ilu_qsa_append.cu      "$OBJ/ilu_qsa_append.o"

echo "== link test binary =="
link "$OUT/test_u71ef63b603" \
     "$OBJ/t_qsa.o" \
     "$OBJ/qsa.o" \
     "$OBJ/native_qsa_score.o" \
     "$OBJ/qsa_decode_attn.o" \
     "$OBJ/qsa_select.o" \
     "$OBJ/ilu_qsa_geometry.o" \
     "$OBJ/ilu_qsa_select.o" \
     "$OBJ/ilu_qsa_score.o" \
     "$OBJ/ilu_qsa_append.o"

echo "BUILD OK"

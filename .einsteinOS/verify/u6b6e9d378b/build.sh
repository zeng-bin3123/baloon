#!/bin/bash
# Unit u6b6e9d378b build: compile the 4 QSA CUDA source files (native_qsa_score, qsa, qsa_decode_attn,
# qsa_select) and link the GPU test binary against the new objects.
# qsa.cu replaces ilu_qsa_step.cu for the qsa_step:: namespace — do NOT link both.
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
cu src/kernels/cuda/native_qsa_score.cu  "$OBJ/native_qsa_score.o"
cu src/kernels/cuda/qsa.cu               "$OBJ/qsa.o"
cu src/kernels/cuda/qsa_decode_attn.cu   "$OBJ/qsa_decode_attn.o"
cu src/kernels/cuda/qsa_select.cu        "$OBJ/qsa_select.o"

echo "== compile test =="
cu tests/gpu_unit_qsa_cache_step/test_qsa_cache_step_gpu.cu "$OBJ/t_qsa.o"

echo "== link supporting ilu_qsa objects (geometry, score, select, append) =="
cu src/ilu_qsa_geometry.cu    "$OBJ/ilu_qsa_geometry.o"
cu src/ilu_qsa_select.cu      "$OBJ/ilu_qsa_select.o"
cu src/ilu_qsa_score.cu       "$OBJ/ilu_qsa_score.o"
cu src/ilu_qsa_append.cu      "$OBJ/ilu_qsa_append.o"

echo "== link test binary =="
link "$OUT/test_u6b6e9d378b" \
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

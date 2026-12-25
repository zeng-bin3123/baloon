#!/bin/bash
# Unit u3c54588b18 build: compile gdn.cu, gr.cu, ple.cu and their GPU test harness.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }

OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT

CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ \
     -D__ILUVATAR_WORKAROUND__ -D__ILUVATAR_DIAG__ \
     -I$COREX/include -Iinclude -Isrc -Isrc/cu -Isrc/kernels/gpu \
     -O2 -ffp-contract=off"
LIBS="-L$COREX/lib64 -lcudart -lpthread"
cu() { echo "[cuda] $1"; "$CLANG" $CUF -c "$1" -o "$2"; }
link() { local o="$1"; shift; echo "[link] $o"; "$CLANG" "$@" -o "$o" $LIBS; }

echo "== compile gdn.cu (recurrence, conv, l2, beta, out_norm) =="
cu src/kernels/cuda/gdn.cu  "$OBJ/gdn.o"

echo "== compile gr.cu (workspace, gr_read, gr_write) =="
cu src/kernels/cuda/gr.cu   "$OBJ/gr.o"

echo "== compile ple.cu (ple_block, history_advance) =="
cu src/kernels/cuda/ple.cu  "$OBJ/ple.o"

echo "== compile native_mmvq.cu (Q2_0 f32 dependency of ple_block) =="
cu src/kernels/cuda/native_mmvq.cu  "$OBJ/native_mmvq.o"

echo "== compile GPU test =="
cu tests/u3c54_gpu/test_u3c54_gpu.cu  "$OBJ/t_u3c54.o"

echo "== link test binary =="
link "$OUT/test_u3c54588b18" \
     "$OBJ/t_u3c54.o" \
     "$OBJ/gdn.o" \
     "$OBJ/gr.o" \
     "$OBJ/ple.o" \
     "$OBJ/native_mmvq.o"

echo "BUILD OK"

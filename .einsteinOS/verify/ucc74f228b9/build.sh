#!/bin/bash
# Unit ucc74f228b9 (NativeFlashAttnShort, QsaCacheIndexAttend, QsaBlockSelect, NativeQsaIndexerAppend).
# Whole-project build via the previous unit's script, then this unit's GPU test binary.
# Adds: lean/ucc7/*.lean, tests/kucc7_u4/test_ucc7.cu.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
PREV=.einsteinOS/verify/uf9f69c2c43/build.sh
echo "== whole-project build ($PREV) =="
bash "$PREV"
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
echo "== unit ucc74f228b9 test build =="
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/gpu -O2 -ffp-contract=off"
OBJS=""
for f in src/native_flash_attn.cu src/kernels/gpu/flash_short.cu src/kernels/gpu/qsa_indexer_native.cu src/kernels/gpu/qsa_score_native.cu src/kernels/gpu/qsa_select_native.cu src/ilu_qsa_step.cu src/kernels/cuda/ucc7_geometry.cu; do
  o="$OBJ/$(echo "$f" | tr '/' '_').o"; "$CLANG" $CUF -c "$f" -o "$o"; OBJS="$OBJS $o"
done
"$CLANG" $CUF -c tests/kucc7_u4/test_ucc7.cu -o "$OBJ/test.o"
"$CLANG" "$OBJ/test.o" $OBJS -o "$OUT/test_ucc7" -rdynamic -L$COREX/lib64 -lcudart -lpthread
# the four Lean modules must exist and contain no sorry
for m in NativeFlashAttnShort QsaCacheIndexAttend QsaBlockSelect NativeQsaIndexerAppend; do
  [ -s "lean/ucc7/$m.lean" ] || { echo "missing lean/ucc7/$m.lean"; exit 1; }
  if grep -qw sorry "lean/ucc7/$m.lean"; then echo "sorry in $m"; exit 1; fi
done
echo "build ok"

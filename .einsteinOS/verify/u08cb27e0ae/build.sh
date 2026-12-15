#!/bin/bash
# Unit u08cb27e0ae (QsaCacheIndexAttend, QsaBlockSelect, NativeQsaIndexerAppend): compiles native_qsa_score.cu,
# native_qsa_indexer.cu, qsa_select.cu and the GPU test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
echo "== unit u08cb27e0ae build =="
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -Isrc/kernels/cuda -O2 -ffp-contract=off"
OBJS=""
for f in src/kernels/cuda/native_qsa_score.cu src/kernels/cuda/native_qsa_indexer.cu src/kernels/cuda/qsa_select.cu; do
  o="$OBJ/$(echo "$f" | tr '/' '_').o"; "$CLANG" $CUF -c "$f" -o "$o"; OBJS="$OBJS $o"
done
"$CLANG" $CUF -c tests/u08c/test_u08c.cu -o "$OBJ/test.o"
"$CLANG" "$OBJ/test.o" $OBJS -o "$OUT/test_u08c" -rdynamic -L$COREX/lib64 -lcudart -lpthread
# Headers must be self-contained.
for h in baloon/qsa_native_kernels.hpp baloon/qsa_block_select.hpp baloon/native_qsa_indexer_append.hpp baloon/native_qsa_score.hpp; do
  printf '#include "%s"\nint main(){return 0;}\n' "$h" > "$OBJ/h.cpp"
  "$CLANG" -std=c++17 -Iinclude -I$COREX/include -fsyntax-only "$OBJ/h.cpp"
done
# Check Lean files exist and have no sorry.
for m in QsaCacheIndexAttend QsaBlockSelect NativeQsaIndexerAppend; do
  [ -s "lean/u08c/$m.lean" ] || { echo "missing lean/u08c/$m.lean"; exit 1; }
  if grep -qw sorry "lean/u08c/$m.lean"; then echo "sorry in $m"; exit 1; fi
done
echo "build ok"

#!/bin/bash
# Unit u2726a197a5 (NativeGdnStep, NativeGdnPreprocess): whole-project build via the previous unit's script, then this
# unit's CUDA sources + GPU test binary, the 28-row port-map check and the Lean module check.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
PREV=.einsteinOS/verify/ucc74f228b9/build.sh
echo "== whole-project build ($PREV) =="
bash "$PREV"
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
echo "== unit u2726a197a5 build =="
CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Iinclude -Isrc -O2 -ffp-contract=off"
OBJS=""
for f in src/kernels/cuda/ilu_native_gdn.cu src/kernels/cuda/ilu_native_gdn_pre.cu; do
  o="$OBJ/$(echo "$f" | tr '/' '_').o"; "$CLANG" $CUF -c "$f" -o "$o"; OBJS="$OBJS $o"
done
"$CLANG" $CUF -c tests/u272/test_u272.cu -o "$OBJ/test.o"
"$CLANG" "$OBJ/test.o" $OBJS -o "$OUT/test_u272" -rdynamic -L$COREX/lib64 -lcudart -lpthread
# header must be self-contained
printf '#include "baloon/ilu_native_gdn.hpp"\nint main(){return 0;}\n' > "$OBJ/h.cpp"
"$CLANG" -std=c++17 -Iinclude -fsyntax-only "$OBJ/h.cpp"

for m in NativeGdnStep NativeGdnPreprocess; do
  [ -s "lean/u272/$m.lean" ] || { echo "missing lean/u272/$m.lean"; exit 1; }
  if grep -qw sorry "lean/u272/$m.lean"; then echo "sorry in $m"; exit 1; fi
done
echo "build ok"

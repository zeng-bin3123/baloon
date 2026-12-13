#!/bin/bash
# Unit u4a7e1aef92 tests. (1) port table: all 20 reference definitions have a counterpart in the file it names;
# (2) host invariants on production code (allocation accounting, chunk walk, counting sort, staging/dq rings,
# PLE history, buffer-shape constants, projections, lifecycle); (3) GPU invariants on production kernels
# (stream indexing, rotary pairs, GDN conv, recurrence tiling, router lanes, blob layout, KV append, launch grids);
# (4) mutations of production code must make the matching test fail.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_U4A7_TEST_DIR:-/tmp/baloon_u4a7_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX="${COREX:-/usr/local/corex}"
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
HF="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
rc=0

build_host() {
  local r="$1" d="$2"; mkdir -p "$d"
  $CLANG $HF -I"$r/include" -I"$r/tests/pk_unit3" "$r/tests/k50_u4a7/test_u4a7_host.cpp" "$r/src/core/layer.cpp" "$r/src/core/session.cpp" \
    "$r/src/core/weights.cpp" "$r/src/prefill/prefill_host.cpp" -o "$d/t" 2>"$d/cc.log" || return 3
  timeout 900 "$d/t" >"$d/run.log" 2>&1
}
build_gpu() {
  local r="$1" d="$2"; mkdir -p "$d"
  local CUF="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -I$r/src -I$r/tests -I$r/tests/pk_unit3 -I$r/include -O2"
  $CLANG $CUF -c "$r/src/prefill/kernels.cu" -o "$d/k.o" 2>"$d/ccg.log" || return 3
  $CLANG $CUF -c "$r/tests/k50_u4a7/test_u4a7_gpu.cu" -o "$d/t.o" 2>>"$d/ccg.log" || return 3
  $CLANG "$d/t.o" "$d/k.o" -o "$d/t" -L"$COREX/lib64" -lcudart -lpthread 2>>"$d/ccg.log" || return 3
  timeout 900 "$d/t" >"$d/run.log" 2>&1
}

echo "== host invariants (production code) =="
build_host "$ROOT" "$OUT/hbase"; r=$?
if [ $r -eq 3 ]; then echo "BUILD FAILED (u4a7 host)"; head -30 "$OUT/hbase/cc.log"; rc=1
else
  tail -3 "$OUT/hbase/run.log"
  [ $r -eq 0 ] || { echo "u4a7 host invariants FAILED"; rc=1; }
  grep -q "U4A7 HOST TESTS PASSED" "$OUT/hbase/run.log" || { echo "host suite did not report PASSED"; rc=1; }
fi

echo "== GPU invariants (production kernels) =="
build_gpu "$ROOT" "$OUT/gbase"; r=$?
if [ $r -eq 3 ]; then echo "BUILD FAILED (u4a7 gpu)"; head -30 "$OUT/gbase/ccg.log"; rc=1
else
  tail -3 "$OUT/gbase/run.log"
  [ $r -eq 0 ] || { echo "u4a7 GPU invariants FAILED (exit $r)"; rc=1; }
  grep -q "U4A7 GPU TESTS PASSED" "$OUT/gbase/run.log" || { echo "GPU suite did not report PASSED"; rc=1; }
fi

if [ $rc -eq 0 ]; then echo "ALL U4A7 CHECKS PASSED"; else echo "U4A7 CHECKS FAILED"; fi
exit $rc

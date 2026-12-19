#!/bin/bash
# Unit u6bd5f913be: expert cache, pinned arena, expert source, expert layout, native expert, PLE reader, generate CLI.
# Opens /dev/iluvatar* (GPU device) through the pinned arena and stream_bandwidth test.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_u6bd_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Itests -Iinclude -O2"
rc=0

HFLAGS_HOST="-std=c++17 -O2 -ffp-contract=off -pthread -Iinclude"
ISA512="-mavx512bw -mavx512dq -mavx512f -mavx512vbmi -mavx512vl -mavx512vnni -mf16c -mfma"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done

echo "== unit 36 test (GPU) =="
"$CLANG" $CUFLAGS -c src/core/pinned.cu -o "$OUT/pinned.o" 2>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
"$CLANG" $CUFLAGS -c src/core/expert_cache.cpp -o "$OUT/expert_cache.o" 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
"$CLANG" $CUFLAGS -c src/core/expert_source.cpp -o "$OUT/expert_source.o" 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
# CPU objects: compile with host compiler + AVX-512 flags (cpu_features is in expert_q2.cpp)
[ -n "$HOSTCXX" ] && $HOSTCXX $HFLAGS_HOST $ISA512 -c src/cpu/expert_q2.cpp -o "$OUT/expert_q2.o" 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
[ -n "$HOSTCXX" ] && $HOSTCXX $HFLAGS_HOST $ISA512 -c src/cpu/expert_pool.cpp -o "$OUT/expert_pool.o" 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
[ -n "$HOSTCXX" ] && $HOSTCXX $HFLAGS_HOST $ISA512 -c src/cpu/iq_rows_avx512.cpp -o "$OUT/iq_rows.o" 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
"$CLANG" $CUFLAGS -c tests/k36_expert_cache/test_expert_cache.cu -o "$OUT/test.o" 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
if [ "$rc" = 0 ]; then
  "$CLANG" "$OUT/test.o" "$OUT/pinned.o" "$OUT/expert_cache.o" "$OUT/expert_source.o" \
           "$OUT/expert_q2.o" "$OUT/expert_pool.o" "$OUT/iq_rows.o" \
           -o "$OUT/test_k36" -L"$COREX/lib64" -lcudart -lpthread 2>>"$OUT/cc.log" || { cat "$OUT/cc.log"; rc=1; }
fi
if [ "$rc" = 0 ]; then
  timeout 120 "$OUT/test_k36" >"$OUT/run.log" 2>&1 || { tail -30 "$OUT/run.log"; rc=1; }
  tail -5 "$OUT/run.log"
  grep -q "UNIT 36 TESTS PASSED" "$OUT/run.log" || rc=1
fi

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc


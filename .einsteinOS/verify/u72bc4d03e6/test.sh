#!/bin/bash
# Unit u72bc4d03e6: run the concurrent_main GPU bandwidth probe, expert_cache + expert_source host tests,
# and the generate.cpp compilation test.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
B="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u72bc_build}"
rc=0
run() { local name="$1"; shift; echo "== $name"; "$@" || { echo "$name FAILED"; rc=1; }; }

# host compile: generate.cpp
echo "== host compile: generate.cpp =="
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
HF="-std=c++17 -O2 -Wall -ffp-contract=off -pthread -Iinclude"
$HOSTCXX $HF src/program/generate.cpp -o "$B/generate_test" && echo "generate.cpp ok" || { echo "generate.cpp FAILED"; rc=1; }

# concurrent_main
if [ -x "$B/concurrent_main" ]; then
  run "concurrent bandwidth probe (GPU)" "$B/concurrent_main"
fi

# unit18 suite (cache + source + layer + session + weights + prefill)
if [ -x "$B/test_unit18" ]; then
  run "unit18 suite (host)" "$B/test_unit18"
fi

# graph test
if [ -x "$B/test_graph" ]; then
  run "graph registry (GPU)" "$B/test_graph"
fi

[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc


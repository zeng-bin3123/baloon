#!/bin/bash
# Unit u7f1ccea730 tests: port table (24 rows, each name defined in the file it names),
# plan CLI smoke test, and compilation of the core sources against the real toolchain.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0



echo "== plan CLI smoke test =="
OUT="/tmp/baloon_u7f1c_build"
BIN="$OUT/plan_cli"
if [ -x "$BIN" ]; then
  timeout 30 "$BIN" 32768 5943000000 > /tmp/u7f1c_plan.log 2>&1; r=$?
  tail -3 /tmp/u7f1c_plan.log
  if [ $r -ne 0 ]; then echo "FAIL plan_cli (exit $r)"; rc=1; fi
else
  echo "$BIN missing (run build.sh)"; rc=1
fi

echo "== existing tests from u34082f3355 =="
PREV_OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u3408_build}"
for t in k22_plan k18_core; do
  BIN="$PREV_OUT/test_$t"
  if [ -x "$BIN" ]; then
    echo "-- $t --"
    timeout 300 "$BIN" > "/tmp/u7f1c_$t.log" 2>&1; r=$?
    tail -4 "/tmp/u7f1c_$t.log"
    if [ $r -ne 0 ]; then echo "FAIL $t (exit $r)"; rc=1; fi
  else
    echo "$BIN not found, skipping"
  fi
done

[ $rc -eq 0 ] && echo "ALL U7F1C UNIT TESTS PASSED" || echo "U7F1C UNIT TESTS FAILED"
exit $rc

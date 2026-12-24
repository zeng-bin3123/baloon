#!/bin/bash
# Unit u855ff13cb9 tests: run the GPU smoke test.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0

echo "== GPU test =="
BIN="$ROOT/build/test_u855ff13cb9"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; }
if [ -x "$BIN" ]; then
    timeout 600 "$BIN" > /tmp/u855ff13cb9.log 2>&1; r=$?
    tail -6 /tmp/u855ff13cb9.log
    if [ $r -ne 0 ]; then echo "FAIL test_u855ff13cb9 (exit $r)"; rc=1; fi
fi
[ $rc -eq 0 ] && echo "ALL U855FF13CB9 TESTS PASSED" || echo "U855FF13CB9 TESTS FAILED"
exit $rc


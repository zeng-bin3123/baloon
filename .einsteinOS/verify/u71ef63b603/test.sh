#!/bin/bash
# Unit u71ef63b603 tests: run the QSA cache-step GPU test suite.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0

echo "== GPU test =="
BIN="$ROOT/build/test_u71ef63b603"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; }
if [ -x "$BIN" ]; then
    timeout 600 "$BIN" > /tmp/u71ef63b603.log 2>&1; r=$?
    tail -6 /tmp/u71ef63b603.log
    if [ $r -ne 0 ]; then echo "FAIL test_u71ef63b603 (exit $r)"; rc=1; fi
fi
[ $rc -eq 0 ] && echo "ALL U71EF63B603 TESTS PASSED" || echo "U71EF63B603 TESTS FAILED"
exit $rc

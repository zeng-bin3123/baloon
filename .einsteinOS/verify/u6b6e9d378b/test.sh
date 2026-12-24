#!/bin/bash
# Unit u6b6e9d378b tests: run the QSA cache-step GPU test suite.
# The port-table check is handled by the kernel; this script only exercises the code.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0

echo "== GPU test =="
BIN="$ROOT/build/test_u6b6e9d378b"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; rc=1; }
if [ -x "$BIN" ]; then
    timeout 600 "$BIN" > /tmp/u6b6e9d378b.log 2>&1; r=$?
    tail -6 /tmp/u6b6e9d378b.log
    if [ $r -ne 0 ]; then echo "FAIL test_u6b6e9d378b (exit $r)"; rc=1; fi
fi
[ $rc -eq 0 ] && echo "ALL U6B6E9D378B TESTS PASSED" || echo "U6B6E9D378B TESTS FAILED"
exit $rc

#!/bin/bash
# Unit p7a60e039c0 tests. Exits non-zero if any check fails.
#  1. port table: 96 rows, each reference file/name pair required by the unit is present, and each counterpart name is defined
#     (as a definition, not just mentioned) in the repo file it names;
#  2. the GPU invariant suite (opens a GPU device), including mrope_table_set rejecting negative sections.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0
cd "$ROOT/build" 2>/dev/null || { echo "build dir missing (run build.sh)"; exit 2; }
BIN="$ROOT/build/test_p7a6"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; exit 1; }
echo "== test_p7a6 =="
timeout 600 "$BIN" > /tmp/p7a6.log 2>&1; r=$?
tail -15 /tmp/p7a6.log
[ $r -eq 0 ] || { echo "FAIL test_p7a6 (exit $r)"; rc=1; }
grep -q "P7A6 UNIT TESTS PASSED" /tmp/p7a6.log || { echo "suite did not report PASSED"; rc=1; }
[ $rc -eq 0 ] && echo "ALL P7A6 UNIT TESTS PASSED" || echo "P7A6 UNIT TESTS FAILED"
exit $rc

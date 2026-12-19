#!/bin/bash
# Unit u00b8180aa2 smoke test: runs the AVX2 Q2_0 test binary.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
rc=0

echo "== Q2 AVX2 unit test =="
OUT="/tmp/baloon_u00b8_build"
BIN="$OUT/test_u00b8_q2_avx2"
[ -x "$BIN" ] || { echo "$BIN missing (run build.sh)"; exit 2; }
timeout 120 "$BIN" > /tmp/u00b8_q2.log 2>&1; r=$?
tail -8 /tmp/u00b8_q2.log
[ $r -eq 0 ] || { echo "FAIL (exit $r)"; rc=1; }
grep -q "U00B8 Q2 AVX2 UNIT TESTS PASSED" /tmp/u00b8_q2.log || { echo "suite did not report PASSED"; rc=1; }

[ $rc -eq 0 ] && echo "ALL U00B8 UNIT TESTS PASSED" || echo "U00B8 UNIT TESTS FAILED"
exit $rc


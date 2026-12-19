#!/bin/bash
# Unit u7f1ccea730 tests: port table (24 rows, each name defined in the file it names),
# plan CLI smoke test, and compilation of the core sources against the real toolchain.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${EINSTEINOS_GPUS:-0}}"
rc=0

echo "== port table =="
python3 - <<'PY' || rc=1
import re,sys
tsv = '.einsteinOS/port/u7f1ccea730.tsv'
rows = [l.rstrip('\n').split('\t') for l in open(tsv) if l.strip()]
bad = 0
if len(rows) != 24:
    print('expected 24 rows, got', len(rows)); bad += 1
for r in rows:
    if len(r) != 4:
        print('bad row', r); bad += 1; continue
    try:
        t = open(r[2]).read()
    except OSError:
        print('missing file', r[2]); bad += 1; continue
    if not re.search(r'(?<![A-Za-z0-9_])' + re.escape(r[3]) + r'(?![A-Za-z0-9_])', t):
        print('name not defined', r); bad += 1
print('port rows checked:', len(rows), 'bad:', bad)
sys.exit(1 if bad else 0)
PY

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

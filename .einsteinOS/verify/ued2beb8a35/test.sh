#!/bin/bash
# Unit ued2beb8a35 smoke test: device test on the first visible GPU.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ue2db_build}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/corex/lib64:/usr/local/corex/lib"
rc=0
run() {
  local name="$1" bin="$OUT/$1"
  [ -x "$bin" ] || { echo "missing $bin (run build.sh first)"; rc=1; return; }
  echo "== $name =="
  timeout 120 "$bin" > "$OUT/$name.log" 2>&1; local r=$?
  tail -n 4 "$OUT/$name.log"
  [ $r -eq 0 ] || { echo "$name FAILED (exit $r)"; grep -m 20 FAIL "$OUT/$name.log"; rc=1; }
}
run test_ue2db_gpu
[ $rc -eq 0 ] && echo "smoke: ok" || echo "smoke: FAILED"
exit $rc


#!/bin/bash
# Unit u656867c84d smoke test: every GdnLayerComposition theorem against src/core/layer.cpp, plus the activation-contract regression.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_u6568_build}"
rc=0
run() {
  local name="$1" bin="$OUT/$1"
  [ -x "$bin" ] || { echo "missing $bin (run build.sh first)"; rc=1; return; }
  echo "== $name =="
  timeout 120 "$bin" > "$OUT/$name.log" 2>&1; local r=$?
  tail -n 2 "$OUT/$name.log"
  [ $r -eq 0 ] || { echo "$name FAILED (exit $r)"; grep -m 20 FAIL "$OUT/$name.log"; rc=1; }
}
run test_u6568_layer
run test_u649_activation
[ $rc -eq 0 ] && echo "smoke: ok" || echo "smoke: FAILED"
exit $rc

#!/bin/bash
# Unit ua1c077067b smoke test: host invariants, then the four device tests on the first visible GPU.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-/tmp/baloon_unit_ua1c_build}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/corex/lib64:/usr/local/corex/lib"
rc=0
run() {
  local name="$1" bin="$OUT/$1"
  [ -x "$bin" ] || { echo "missing $bin (run build.sh first)"; rc=1; return; }
  echo "== $name =="
  timeout 1200 "$bin" > "$OUT/$name.log" 2>&1; local r=$?
  tail -n 4 "$OUT/$name.log"
  [ $r -eq 0 ] || { echo "$name FAILED (exit $r)"; grep -m 20 FAIL "$OUT/$name.log"; rc=1; }
}
for t in t_unit18 t_unit7 t_unit_qsa_cache_step; do run "$t"; done
for t in test_native_qsa_gpu test_qsa_cache_step_gpu test_verify_attn_gpu test_ucc7; do run "$t"; done
[ $rc -eq 0 ] && echo "smoke: ok" || echo "smoke: FAILED"
exit $rc

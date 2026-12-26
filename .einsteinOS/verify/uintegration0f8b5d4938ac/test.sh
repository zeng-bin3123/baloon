#!/bin/bash
# test.sh: run qwen35_attn_selftest on the first visible Iluvatar device.
# Passes when the binary exits 0 (all LAYER-1 stages pass vs double-precision host reference).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_BUILD_DIR:-$ROOT/build/u0f8b}"
[ -x "$OUT/qwen35_attn_selftest" ] || {
  echo "qwen35_attn_selftest not found; running build.sh"
  bash .einsteinOS/verify/uintegration0f8b5d4938ac/build.sh
}
export LD_LIBRARY_PATH="/usr/local/corex/lib64:${LD_LIBRARY_PATH:-}"
echo "== qwen35_attn_selftest =="
"$OUT/qwen35_attn_selftest"
rc=$?
[ "$rc" -eq 0 ] && echo "TEST OK" || { echo "FAIL qwen35_attn_selftest (exit $rc)"; exit 1; }
